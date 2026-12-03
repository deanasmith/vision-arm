import math
import unittest

import numpy as np

from stereo.geometry import parallel_camera_calibration, project_points, rig_frame_from_calibration
from stereo.hand_tracker import (
    HAND_WRIST,
    INDEX_MCP,
    INDEX_PIP,
    INDEX_TIP,
    MIDDLE_MCP,
    MIDDLE_PIP,
    MIDDLE_TIP,
    PINKY_MCP,
    PINKY_PIP,
    PINKY_TIP,
    RING_MCP,
    RING_PIP,
    RING_TIP,
    THUMB_TIP,
    HandObservation,
    StabilizedHandROI,
    StereoHandTracker,
    compute_hand_open_deg,
    compute_hand_roi,
    compute_stereo_wrist_roll_rel_deg,
    compute_wrist_roll_deg,
    extract_hand_in_roi,
    fuse_forearm_dir_rig,
)


def _make_hand_world(
    *,
    curl: float = 0.0,
    pinch: float = 0.0,
    roll_deg: float = 0.0,
    side_sign: float = -1.0,
    forearm_dir: np.ndarray | None = None,
    scale: float = 1.0,
) -> np.ndarray:
    """Synthesize 21 3D hand world landmarks with exact roll_deg, curl [0..1], and pinch [0..1].

    forearm_dir defaults to (0, 0, -1) (pointing straight toward camera).
    roll_deg: 0 = palm down (pronated), 90 = thumb up, 180 = palm up (supinated).
    """
    u_f = np.array([0.0, 0.0, -1.0] if forearm_dir is None else forearm_dir, dtype=np.float64)
    u_f /= np.linalg.norm(u_f)
    world_up = np.array([0.0, -1.0, 0.0], dtype=np.float64)
    u_up = world_up - np.dot(world_up, u_f) * u_f
    u_up /= np.linalg.norm(u_up)
    u_in = -side_sign * np.cross(u_up, u_f)
    u_in /= np.linalg.norm(u_in)

    rad = math.radians(roll_deg)
    # Knuckle axis points from pinky MCP -> index MCP
    k_dir = math.cos(rad) * u_in + math.sin(rad) * u_up
    # Palm normal (points out of palm, away from back of hand)
    palm_down = -math.sin(rad) * u_in + math.cos(rad) * u_up
    # Wait: at roll=0 (palm down), palm faces -u_up (downward); at roll=90 (thumb up), palm faces +u_in (inward).
    palm_out = -math.cos(rad) * u_up + math.sin(rad) * u_in

    pts = np.zeros((21, 3), dtype=np.float64)
    pts[HAND_WRIST] = np.zeros(3)

    # 4 fingers spaced evenly across the knuckle line (index=+0.035 .. pinky=-0.035)
    finger_defs = [
        (INDEX_MCP, INDEX_PIP, INDEX_TIP, +0.035, 0.090),
        (MIDDLE_MCP, MIDDLE_PIP, MIDDLE_TIP, +0.012, 0.095),
        (RING_MCP, RING_PIP, RING_TIP, -0.012, 0.090),
        (PINKY_MCP, PINKY_PIP, PINKY_TIP, -0.035, 0.080),
    ]
    for mcp_i, pip_i, tip_i, lateral, palm_len in finger_defs:
        mcp = (palm_len * u_f + lateral * k_dir) * scale
        if curl <= 0.0:
            pip = mcp + 0.045 * scale * u_f
            tip = mcp + 0.090 * scale * u_f
        elif curl >= 1.0:
            # Fully curled fist: PIP slightly forward, TIP folded back toward palm
            pip = mcp + 0.035 * scale * u_f + 0.020 * scale * palm_out
            tip = mcp - 0.015 * scale * u_f + 0.040 * scale * palm_out
        else:
            # Interpolate smoothly between open and fist
            pip = mcp + ((1.0 - curl) * 0.045 + curl * 0.035) * scale * u_f + (curl * 0.020) * scale * palm_out
            tip = mcp + ((1.0 - curl) * 0.090 - curl * 0.015) * scale * u_f + (curl * 0.040) * scale * palm_out
        pts[mcp_i] = mcp
        pts[pip_i] = pip
        pts[tip_i] = tip

    # Thumb tip: far from index tip when open (pinch=0), touching index tip when pinched (pinch=1)
    open_thumb = (0.11 * u_f + 0.13 * k_dir) * scale
    pts[THUMB_TIP] = (1.0 - pinch) * open_thumb + pinch * (pts[INDEX_TIP] + 0.008 * scale * k_dir)
    return pts


class HandTrackerTests(unittest.TestCase):
    def test_hand_open_close_and_pinch_and_scale_invariance(self):
        open_deg = compute_hand_open_deg(_make_hand_world(curl=0.0, pinch=0.0))
        relaxed_open_deg = compute_hand_open_deg(_make_hand_world(curl=0.22, pinch=0.20))
        fist_deg = compute_hand_open_deg(_make_hand_world(curl=1.0, pinch=0.8))
        pinch_deg = compute_hand_open_deg(_make_hand_world(curl=0.1, pinch=1.0))
        half_deg = compute_hand_open_deg(_make_hand_world(curl=0.55, pinch=0.40))
        small_open = compute_hand_open_deg(_make_hand_world(curl=0.0, pinch=0.0, scale=0.6))

        self.assertGreater(open_deg, 178.0)
        self.assertGreater(relaxed_open_deg, 160.0)
        self.assertLess(fist_deg, 10.0)
        self.assertLess(pinch_deg, 10.0)
        self.assertGreater(half_deg, 45.0)
        self.assertLess(half_deg, 165.0)
        self.assertAlmostEqual(open_deg, small_open, places=3)

    def test_wrist_roll_right_and_left_arms_across_orientations(self):
        eye = np.eye(3)
        for side_sign in (-1.0, 1.0):
            for forearm in (np.array([0.0, 0.0, -1.0]), np.array([side_sign, 0.0, 0.0])):
                for target_roll in (0.0, 45.0, 90.0, 135.0, 180.0):
                    for curl in (0.0, 1.0):
                        pts = _make_hand_world(
                            curl=curl,
                            roll_deg=target_roll,
                            side_sign=side_sign,
                            forearm_dir=forearm,
                        )
                        got = compute_wrist_roll_deg(
                            pts,
                            eye,
                            forearm_dir_rig=forearm,
                            side_sign=side_sign,
                        )
                        self.assertIsNotNone(got)
                        self.assertAlmostEqual(got, target_roll, delta=1.5)

    def test_stereo_hand_tracker_fuses_two_cameras_and_holds_brief_dropout(self):
        calib = parallel_camera_calibration((1280, 720), (1280, 720), baseline_m=0.36)
        rig = rig_frame_from_calibration(calib)
        tracker = StereoHandTracker(calib, rig, hold_max_s=0.35)

        pts_rig = _make_hand_world(curl=0.0, roll_deg=120.0, side_sign=-1.0)
        # Convert rig-aligned world_pts into cam1 and cam2 frames
        pts_cam1 = pts_rig @ rig.R_cam1_to_rig
        pts_cam2 = pts_cam1 @ calib.R.T
        obs0 = HandObservation(camera_num=1, world_pts=pts_cam1, image_xy=np.zeros((21, 2)), score=1.0)
        obs1 = HandObservation(camera_num=2, world_pts=pts_cam2, image_xy=np.zeros((21, 2)), score=1.0)

        m = tracker.update(obs0, obs1, forearm_dir_rig=np.array([0.0, 0.0, -1.0]), arm="right", timestamp=1.0, use_filter=False)
        self.assertEqual(m.source, "hands-2")
        self.assertAlmostEqual(m.wrist_roll_deg, 120.0, delta=1.5)
        self.assertGreater(m.hand_open_deg, 170.0)

        # Single-camera handover when cam0 loses sight of the hand
        m1 = tracker.update(None, obs1, forearm_dir_rig=np.array([0.0, 0.0, -1.0]), arm="right", timestamp=1.1, use_filter=False)
        self.assertEqual(m1.source, "hands-1")
        self.assertAlmostEqual(m1.wrist_roll_deg, 120.0, delta=1.5)

        # Brief 0.2s dropout holds smoothly
        mh = tracker.update(None, None, forearm_dir_rig=np.array([0.0, 0.0, -1.0]), arm="right", timestamp=1.3, use_filter=False)
        self.assertEqual(mh.source, "hold")
        self.assertAlmostEqual(mh.wrist_roll_deg, 120.0, delta=1.5)

        # Longer dropout clears cleanly
        me = tracker.update(None, None, forearm_dir_rig=np.array([0.0, 0.0, -1.0]), arm="right", timestamp=2.0, use_filter=False)
        self.assertEqual(me.source, "none")
        self.assertIsNone(me.wrist_roll_deg)
        self.assertIsNone(me.hand_open_deg)

    def test_compute_hand_roi_clamps_to_frame(self):
        obs = {14: (100.0, 200.0, 0.9), 16: (30.0, 40.0, 0.9)}
        roi = compute_hand_roi(obs, (720, 1280), arm="right")
        self.assertIsNotNone(roi)
        x0, y0, x1, y1 = roi
        self.assertGreaterEqual(x0, 0)
        self.assertGreaterEqual(y0, 0)
        self.assertLessEqual(x1, 1280)
        self.assertLessEqual(y1, 720)
        self.assertGreater(x1 - x0, 100)

    def test_wrist_roll_stays_stable_across_full_elbow_flexion_at_angled_torso(self):
        eye = np.eye(3)
        for torso_yaw in (-45.0, 0.0, 45.0):
            cy, sy = math.cos(math.radians(torso_yaw)), math.sin(math.radians(torso_yaw))
            R_torso = np.array([[cy, 0.0, sy], [0.0, 1.0, 0.0], [-sy, 0.0, cy]])
            shoulder_line = R_torso @ np.array([0.38, 0.0, 0.0])

            for side_sign in (-1.0, 1.0):
                u_inward_true = -side_sign * (R_torso @ np.array([1.0, 0.0, 0.0]))
                for flex in range(0, 180, 15):
                    rad = math.radians(flex)
                    u_f = R_torso @ np.array([0.0, math.cos(rad), -math.sin(rad)])
                    u_plane_up = -side_sign * np.cross(u_f, u_inward_true)
                    for target_roll in (0.0, 45.0, 90.0, 135.0, 180.0):
                        rr = math.radians(target_roll)
                        k = math.cos(rr) * u_inward_true + math.sin(rr) * u_plane_up
                        pts = np.zeros((21, 3), dtype=np.float64)
                        pts[HAND_WRIST] = np.zeros(3)
                        pts[INDEX_MCP] = 0.08 * u_f + 0.035 * k
                        pts[MIDDLE_MCP] = 0.08 * u_f + 0.012 * k
                        pts[RING_MCP] = 0.08 * u_f - 0.012 * k
                        pts[PINKY_MCP] = 0.08 * u_f - 0.035 * k
                        got = compute_wrist_roll_deg(
                            pts,
                            eye,
                            forearm_dir_rig=u_f,
                            side_sign=side_sign,
                            shoulder_line_rig=shoulder_line,
                        )
                        self.assertIsNotNone(got)
                        self.assertAlmostEqual(
                            got,
                            target_roll,
                            delta=1.5,
                            msg=f"torso={torso_yaw} side={side_sign} flex={flex} roll={target_roll}",
                        )

    def test_stereo_triangulated_knuckles_beat_corrupted_monocular_z(self):
        calib = parallel_camera_calibration((1280, 720), (1280, 720), baseline_m=0.25)
        rig = rig_frame_from_calibration(calib)
        tracker = StereoHandTracker(calib, rig)

        forearm = np.array([0.0, 0.0, -1.0])
        hand_origin_rig = np.array([-0.15, 0.05, 1.10])
        for target_roll in (10.0, 55.0, 90.0, 140.0, 175.0):
            pts_rig = _make_hand_world(curl=0.5, roll_deg=target_roll, side_sign=-1.0, forearm_dir=forearm)
            pts_world_rig = pts_rig + hand_origin_rig[None, :]
            pts_cam1 = rig.to_cam1(pts_world_rig)
            px1 = project_points(calib, pts_cam1, 1)
            px2 = project_points(calib, pts_cam1, 2)

            # Intentionally corrupt monocular world_pts with a completely wrong roll (180 - target)
            bad_world = _make_hand_world(curl=0.5, roll_deg=180.0 - target_roll, side_sign=-1.0, forearm_dir=forearm)
            obs0 = HandObservation(camera_num=1, world_pts=bad_world, image_xy=px1, score=1.0)
            obs1 = HandObservation(camera_num=2, world_pts=bad_world, image_xy=px2, score=1.0)

            m = tracker.update(
                obs0,
                obs1,
                forearm_dir_rig=forearm,
                arm="right",
                timestamp=float(target_roll),
                use_filter=False,
            )
            self.assertEqual(m.source, "hands-stereo")
            self.assertAlmostEqual(m.wrist_roll_deg, target_roll, delta=1.5)

    def test_extract_hand_in_roi_picks_hand_near_pose_wrist(self):
        class _Lm:
            def __init__(self, x, y, z=0.0):
                self.x, self.y, self.z = x, y, z

        class _HandList:
            def __init__(self, wx, wy):
                self.landmark = [_Lm(wx, wy, 0.0) for _ in range(21)]
                self.landmark[MIDDLE_MCP] = _Lm(wx, wy - 0.2, 0.0)

        class _FakeHands:
            def __init__(self, hands):
                self._hands = hands

            def process(self, rgb):
                class _Res:
                    pass

                r = _Res()
                r.multi_hand_landmarks = self._hands
                r.multi_hand_world_landmarks = self._hands
                r.multi_handedness = None
                return r

        frame = np.zeros((400, 400, 3), dtype=np.uint8)
        roi = (100, 100, 300, 300)  # 200x200 crop; center is (200, 200)
        # Hand 0 is far away at (110, 110); Hand 1 is right on Pose wrist (205, 202)
        fake = _FakeHands([_HandList(0.05, 0.05), _HandList(0.525, 0.51)])
        obs = extract_hand_in_roi(fake, frame, roi, 1, pose_wrist_xy=(200.0, 200.0))
        self.assertIsNotNone(obs)
        self.assertAlmostEqual(obs.image_xy[HAND_WRIST, 0], 205.0, delta=1.0)

        # If only a far-away hand exists, reject it cleanly
        fake_far = _FakeHands([_HandList(0.02, 0.02)])
        obs_far = extract_hand_in_roi(fake_far, frame, roi, 1, pose_wrist_xy=(250.0, 250.0))
        self.assertIsNone(obs_far)

    def test_narrow_baseline_far_stereo_knuckles_are_gated_by_cramer_rao(self):
        # 21.4 cm baseline at 2.4 m with arm pointing sideways: Z-noise on 7 cm knuckles is ~80 deg,
        # so stereo triangulation must be gated out and fall back to dual-cam world_pts.
        calib = parallel_camera_calibration((1280, 720), (1280, 720), baseline_m=0.214)
        rig = rig_frame_from_calibration(calib)
        tracker = StereoHandTracker(calib, rig)

        forearm = np.array([-1.0, 0.0, 0.0])  # sideways arm -> roll depends on Z depth
        hand_origin_rig = np.array([-0.20, 0.05, 2.40])
        pts_rig = _make_hand_world(curl=0.5, roll_deg=130.0, side_sign=-1.0, forearm_dir=forearm)
        pts_cam1 = rig.to_cam1(pts_rig + hand_origin_rig[None, :])
        px1 = project_points(calib, pts_cam1, 1)
        px2 = project_points(calib, pts_cam1, 2)
        # Add realistic 2.5 px disparity jitter to stereo pixels
        px2_noisy = px2.copy()
        px2_noisy[INDEX_MCP, 0] += 2.5
        px2_noisy[PINKY_MCP, 0] -= 2.5

        obs0 = HandObservation(camera_num=1, world_pts=pts_rig @ rig.R_cam1_to_rig, image_xy=px1, score=1.0)
        obs1 = HandObservation(camera_num=2, world_pts=(pts_rig @ rig.R_cam1_to_rig) @ calib.R.T, image_xy=px2_noisy, score=1.0)

        self.assertIsNone(
            compute_stereo_wrist_roll_rel_deg(
                calib, rig, obs0, obs1, forearm_dir_rig=forearm, side_sign=-1.0
            )
        )
        m = tracker.update(obs0, obs1, forearm_dir_rig=forearm, arm="right", timestamp=1.0, use_filter=False)
        self.assertEqual(m.source, "hands-2")
        self.assertAlmostEqual(m.wrist_roll_deg, 130.0, delta=2.0)

    def test_swing_twist_alignment_ignores_wrist_flexion_and_deviation(self):
        eye = np.eye(3)
        forearm = np.array([0.0, 0.0, -1.0])
        # Build neutral thumb-up hand (roll=90 deg), then apply pure swing bends (flexion,
        # extension, radial/ulnar deviation, and diagonal bends) around axes perpendicular to forearm.
        base = _make_hand_world(curl=0.0, roll_deg=90.0, side_sign=-1.0, forearm_dir=forearm)
        for axis_xy, deg in (
            ((1.0, 0.0), 40.0),
            ((1.0, 0.0), -40.0),
            ((0.0, 1.0), 35.0),
            ((0.0, 1.0), -35.0),
            ((1.0, 1.0), 35.0),
        ):
            a = np.array([axis_xy[0], axis_xy[1], 0.0], dtype=np.float64)
            a /= np.linalg.norm(a)
            rad = math.radians(deg)
            c, s = math.cos(rad), math.sin(rad)
            K = np.array([[0.0, -a[2], a[1]], [a[2], 0.0, -a[0]], [-a[1], a[0], 0.0]])
            R = np.eye(3) + s * K + (1.0 - c) * (K @ K)
            bent = base @ R.T
            got = compute_wrist_roll_deg(bent, eye, forearm_dir_rig=forearm, side_sign=-1.0)
            self.assertIsNotNone(got)
            self.assertAlmostEqual(got, 90.0, delta=1.0, msg=f"axis={axis_xy} deg={deg}")

    def test_handedness_preference_flip_rejection_and_branch_cut_pinning(self):
        calib = parallel_camera_calibration((1280, 720), (1280, 720), baseline_m=0.214)
        rig = rig_frame_from_calibration(calib)
        tracker = StereoHandTracker(calib, rig)
        forearm = np.array([0.0, 0.0, -1.0])

        # Establish steady roll near 15 deg (pronated, rel = -75 deg)
        pts_15 = _make_hand_world(curl=0.0, roll_deg=15.0, side_sign=-1.0, forearm_dir=forearm)
        pts_15_c1 = pts_15 @ rig.R_cam1_to_rig
        pts_15_c2 = pts_15_c1 @ calib.R.T
        obs0_good = HandObservation(
            camera_num=1, world_pts=pts_15_c1, image_xy=np.zeros((21, 2)), score=1.0,
            handedness_label="Left", handedness_match=True,
        )
        obs1_good = HandObservation(
            camera_num=2, world_pts=pts_15_c2, image_xy=np.zeros((21, 2)), score=1.0,
            handedness_label="Left", handedness_match=True,
        )
        m0 = tracker.update(obs0_good, obs1_good, forearm_dir_rig=forearm, arm="right", timestamp=1.0, use_filter=False)
        self.assertAlmostEqual(m0.wrist_roll_deg, 15.0, delta=2.0)

        # Cam1 flips handedness (180 deg inverted roll -> 165 deg): tracker must keep cam0 (~15 deg)
        pts_flip = _make_hand_world(curl=0.0, roll_deg=165.0, side_sign=-1.0, forearm_dir=forearm)
        obs1_flip = HandObservation(
            camera_num=2, world_pts=(pts_flip @ rig.R_cam1_to_rig) @ calib.R.T,
            image_xy=np.zeros((21, 2)), score=0.3, handedness_label="Right", handedness_match=False,
        )
        m1 = tracker.update(obs0_good, obs1_flip, forearm_dir_rig=forearm, arm="right", timestamp=1.05, use_filter=False)
        self.assertAlmostEqual(m1.wrist_roll_deg, 15.0, delta=2.5)

        # Past-pronation wrap across -180/+180 (rel = +170 deg) must stay pinned at 0 deg, not whip to 180!
        pts_wrap = _make_hand_world(curl=0.0, roll_deg=260.0, side_sign=-1.0, forearm_dir=forearm)
        obs0_wrap = HandObservation(
            camera_num=1, world_pts=pts_wrap @ rig.R_cam1_to_rig, image_xy=np.zeros((21, 2)), score=1.0,
            handedness_label="Left", handedness_match=True,
        )
        m2 = tracker.update(obs0_wrap, None, forearm_dir_rig=forearm, arm="right", timestamp=1.10, use_filter=True)
        self.assertLess(m2.wrist_roll_deg, 25.0)

    def test_stabilized_hand_roi_deadband_and_snap(self):
        stab = StabilizedHandROI(deadband_frac=0.20, snap_frac=0.70)
        obs_a = {14: (500.0, 400.0, 0.9), 16: (520.0, 300.0, 0.9)}
        box1 = stab.update(obs_a, (720, 1280), 0.0, arm="right")
        self.assertIsNotNone(box1)
        # Small 8 px Pose jitter stays inside deadband -> identical crop box!
        obs_jitter = {14: (505.0, 404.0, 0.9), 16: (526.0, 305.0, 0.9)}
        box2 = stab.update(obs_jitter, (720, 1280), 0.04, arm="right")
        self.assertEqual(box1, box2)
        # Large 250 px arm swing snaps immediately
        obs_far = {14: (750.0, 400.0, 0.9), 16: (770.0, 300.0, 0.9)}
        box3 = stab.update(obs_far, (720, 1280), 0.08, arm="right")
        self.assertGreater(box3[0], box1[0] + 150)

    def test_fuse_forearm_dir_rig_falls_back_to_world_when_stereo_missing(self):
        calib = parallel_camera_calibration((1280, 720), (1280, 720), baseline_m=0.214)
        rig = rig_frame_from_calibration(calib)
        w0 = np.full((33, 3), np.nan)
        w0[14] = np.array([0.0, 0.0, 0.0])
        w0[16] = np.array([0.0, 0.0, -0.25])  # pointing toward camera
        obs0 = {14: (500.0, 300.0, 0.95), 16: (500.0, 300.0, 0.95)}
        u = fuse_forearm_dir_rig(
            calib, rig,
            stereo_el_rig=None, stereo_wr_rig=None,
            world_cam0=w0, world_cam1=None,
            obs_cam0=obs0, obs_cam1={},
            arm="right",
        )
        self.assertIsNotNone(u)
        self.assertAlmostEqual(float(u[2]), -1.0, delta=0.05)


if __name__ == "__main__":
    unittest.main()
