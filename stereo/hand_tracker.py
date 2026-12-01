"""Dedicated MediaPipe Hands ROI tracker for crisp 3D wrist roll and hand open/close."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any

import cv2
import numpy as np

from stereo.filters import OneEuro1D
from stereo.geometry import RigFrame, StereoCalibration, triangulate_with_diagnostics
from stereo.kinematics import calculate_3d_angle

# MediaPipe Hand landmark indices
HAND_WRIST = 0
THUMB_TIP = 4
INDEX_MCP, INDEX_PIP, INDEX_TIP = 5, 6, 8
MIDDLE_MCP, MIDDLE_PIP, MIDDLE_TIP = 9, 10, 12
RING_MCP, RING_PIP, RING_TIP = 13, 14, 16
PINKY_MCP, PINKY_PIP, PINKY_TIP = 17, 18, 20

_FINGERS = (
    (INDEX_MCP, INDEX_PIP, INDEX_TIP),
    (MIDDLE_MCP, MIDDLE_PIP, MIDDLE_TIP),
    (RING_MCP, RING_PIP, RING_TIP),
    (PINKY_MCP, PINKY_PIP, PINKY_TIP),
)

_PALM_STEREO_INDICES = (HAND_WRIST, INDEX_MCP, MIDDLE_MCP, RING_MCP, PINKY_MCP)

# MediaPipe Pose indices used to locate the active hand ROI
_POSE_ARM_INDICES = {
    "left": (13, 15, 19, 17, 21),   # elbow, wrist, index, pinky, thumb
    "right": (14, 16, 20, 18, 22),
}

HAND_SKELETON_EDGES: tuple[tuple[int, int], ...] = (
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (0, 9), (9, 10), (10, 11), (11, 12),
    (0, 13), (13, 14), (14, 15), (15, 16),
    (0, 17), (17, 18), (18, 19), (19, 20),
    (5, 9), (9, 13), (13, 17),
)


@dataclass(frozen=True)
class HandObservation:
    camera_num: int  # 1 (cam0) or 2 (cam1)
    world_pts: np.ndarray  # (21, 3) meters in camera-aligned frame (+X right, +Y down, +Z away)
    image_xy: np.ndarray   # (21, 2) full-frame pixel coordinates
    score: float


@dataclass(frozen=True)
class HandMetrics:
    wrist_roll_deg: float | None = None
    hand_open_deg: float | None = None
    cam0_xy: np.ndarray | None = None
    cam1_xy: np.ndarray | None = None
    source: str = "none"  # "hands-stereo", "hands-2", "hands-1", "hold", or "none"


def _wrap_deg_180(angle_deg: float) -> float:
    return ((float(angle_deg) + 180.0) % 360.0) - 180.0


def compute_hand_roi(
    pose_obs: dict[int, tuple[float, float, float]],
    frame_shape: tuple[int, int],
    *,
    arm: str = "right",
    min_vis: float = 0.25,
) -> tuple[int, int, int, int] | None:
    """Compute a padded square pixel crop (x0, y0, x1, y1) around the active hand."""
    h, w = frame_shape
    el_idx, wr_idx, idx_idx, pnk_idx, thm_idx = _POSE_ARM_INDICES["left" if arm == "left" else "right"]
    wr = pose_obs.get(wr_idx)
    if wr is None or wr[2] < min_vis:
        return None
    wx, wy = float(wr[0]), float(wr[1])
    if not (0.0 <= wx <= w and 0.0 <= wy <= h):
        return None

    # Estimate palm center slightly past wrist using visible Pose hand hints or forearm direction.
    tip_pts = [
        (float(pose_obs[i][0]), float(pose_obs[i][1]))
        for i in (idx_idx, pnk_idx, thm_idx)
        if i in pose_obs and pose_obs[i][2] >= min_vis
    ]
    el = pose_obs.get(el_idx)
    forearm_px = 0.0
    if el is not None and el[2] >= min_vis:
        forearm_px = math.hypot(wx - float(el[0]), wy - float(el[1]))

    palm_px = 0.0
    if tip_pts:
        mx = float(np.mean([p[0] for p in tip_pts]))
        my = float(np.mean([p[1] for p in tip_pts]))
        cx = 0.35 * wx + 0.65 * mx
        cy = 0.35 * wy + 0.65 * my
        palm_px = max(math.hypot(p[0] - wx, p[1] - wy) for p in tip_pts)
    elif el is not None and el[2] >= min_vis and forearm_px >= 20.0:
        cx = wx + 0.28 * (wx - float(el[0]))
        cy = wy + 0.28 * (wy - float(el[1]))
    else:
        cx, cy = wx, wy

    # Keep the crop tight enough that a ~40 px hand fills MediaPipe's input well
    # while leaving comfortable padding around extended fingers.
    half = int(round(max(95.0, 0.55 * forearm_px, 2.2 * palm_px)))
    half = max(95, min(220, half))

    x0 = max(0, int(round(cx)) - half)
    y0 = max(0, int(round(cy)) - half)
    x1 = min(w, int(round(cx)) + half)
    y1 = min(h, int(round(cy)) + half)
    if (x1 - x0) < 48 or (y1 - y0) < 48:
        return None
    return (x0, y0, x1, y1)


def extract_hand_in_roi(
    hands_model: Any,
    frame_bgr: np.ndarray,
    roi: tuple[int, int, int, int] | None,
    camera_num: int,
    *,
    pose_wrist_xy: tuple[float, float] | None = None,
    max_wrist_dist_px: float | None = None,
) -> HandObservation | None:
    """Run MediaPipe Hands on a cropped ROI and map landmarks back to full-frame pixels."""
    if roi is None:
        return None
    x0, y0, x1, y1 = roi
    crop = frame_bgr[y0:y1, x0:x1]
    if crop.size == 0:
        return None

    rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
    rgb.flags.writeable = False
    res = hands_model.process(rgb)
    if not res.multi_hand_landmarks or not res.multi_hand_world_landmarks:
        return None

    cw = float(x1 - x0)
    ch = float(y1 - y0)
    dist_limit = (
        float(max_wrist_dist_px)
        if max_wrist_dist_px is not None
        else max(75.0, 0.45 * max(cw, ch))
    )

    best_obs: HandObservation | None = None
    best_dist = float("inf")
    n_hands = min(len(res.multi_hand_landmarks), len(res.multi_hand_world_landmarks))
    for k in range(n_hands):
        img_lms = res.multi_hand_landmarks[k].landmark
        wld_lms = res.multi_hand_world_landmarks[k].landmark
        image_xy = np.array(
            [[x0 + float(lm.x) * cw, y0 + float(lm.y) * ch] for lm in img_lms],
            dtype=np.float64,
        )
        wrist_dist = 0.0
        if pose_wrist_xy is not None:
            wrist_dist = math.hypot(
                float(image_xy[HAND_WRIST, 0]) - float(pose_wrist_xy[0]),
                float(image_xy[HAND_WRIST, 1]) - float(pose_wrist_xy[1]),
            )
            if wrist_dist > dist_limit:
                continue

        world_pts = np.array(
            [[float(lm.x), float(lm.y), float(lm.z)] for lm in wld_lms],
            dtype=np.float64,
        )
        conf = 1.0
        if res.multi_handedness and k < len(res.multi_handedness):
            try:
                conf = float(res.multi_handedness[k].classification[0].score)
            except Exception:
                conf = 1.0

        palm_span_px = float(np.linalg.norm(image_xy[MIDDLE_MCP] - image_xy[HAND_WRIST]))
        score = max(0.05, conf * min(2.0, palm_span_px / 60.0))
        if wrist_dist < best_dist:
            best_dist = wrist_dist
            best_obs = HandObservation(
                camera_num=camera_num,
                world_pts=world_pts,
                image_xy=image_xy,
                score=score,
            )

    return best_obs


def compute_hand_open_deg(world_pts: np.ndarray) -> float:
    """Map 21 3D hand world landmarks to gripper openness: 0 deg closed -> 180 deg wide open."""
    wrist = world_pts[HAND_WRIST]
    finger_scores: list[float] = []
    for mcp_i, pip_i, tip_i in _FINGERS:
        mcp = world_pts[mcp_i]
        pip = world_pts[pip_i]
        tip = world_pts[tip_i]
        mcp_d = max(float(np.linalg.norm(mcp - wrist)), 0.03)
        tip_d = float(np.linalg.norm(tip - wrist))
        ratio = tip_d / mcp_d
        # Relaxed open fingers sit near ratio ~1.60-1.65 and PIP ~145-155 deg;
        # saturate there so the gripper opens fully without hyper-extending fingers.
        ext = float(np.clip((ratio - 1.05) / 0.58, 0.0, 1.0))

        pip_deg = calculate_3d_angle(mcp, pip, tip)
        ang = float(np.clip((pip_deg - 80.0) / 70.0, 0.0, 1.0))
        finger_scores.append(0.55 * ext + 0.45 * ang)

    four_finger = float(np.median(finger_scores))

    palm_scale = max(float(np.linalg.norm(world_pts[MIDDLE_MCP] - wrist)), 0.04)
    pinch_ratio = float(np.linalg.norm(world_pts[THUMB_TIP] - world_pts[INDEX_TIP])) / palm_scale
    pinch_open = float(np.clip((pinch_ratio - 0.30) / 0.65, 0.0, 1.0))

    # Both a full fist and a deliberate thumb-index pinch close smoothly to 0 deg;
    # opening the hand biases toward full 180 deg travel for the mechanical gripper.
    base = min(four_finger, 0.75 * four_finger + 0.25 * pinch_open)
    w_pinch = float(np.clip((0.40 - pinch_open) / 0.25, 0.0, 1.0))
    raw_open = (1.0 - w_pinch) * base + w_pinch * min(base, pinch_open)
    rescaled = float(np.clip((raw_open - 0.05) / 0.78, 0.0, 1.0)) ** 0.75
    return float(np.clip(rescaled * 180.0, 0.0, 180.0))


def _forearm_roll_basis(
    u_forearm: np.ndarray,
    *,
    side_sign: float,
    shoulder_line_rig: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray] | None:
    """Build a gimbal-lock-free (u_inward, u_plane_up) basis perpendicular to u_forearm.

    In rig coordinates (+X person's left, +Y down, +Z away from cameras):
    - When the forearm is near vertical (hanging down or flexed up toward face),
      the horizontal shoulder line (`LEFT_SHOULDER - RIGHT_SHOULDER`) defines the
      inward axis with zero vertical gimbal lock and zero sign flip across vertical.
    - When the forearm is horizontal (including sideways T-pose reaches), world_up
      smoothly defines the inward axis so palm-down = 0 deg everywhere.
    """
    world_up = np.array([0.0, -1.0, 0.0], dtype=np.float64)

    u_sh_left = np.array([1.0, 0.0, 0.0], dtype=np.float64)
    if shoulder_line_rig is not None:
        sh_h = np.array([float(shoulder_line_rig[0]), 0.0, float(shoulder_line_rig[2])], dtype=np.float64)
        sh_n = float(np.linalg.norm(sh_h))
        if sh_n >= 0.12:
            u_sh_left = sh_h / sh_n

    u_sh_inward = -side_sign * u_sh_left
    u_torso_fwd = np.cross(u_sh_left, world_up)
    tf_n = float(np.linalg.norm(u_torso_fwd))
    if tf_n > 1e-6:
        u_torso_fwd /= tf_n

    # Candidate 1: torso shoulder line projected perpendicular to forearm (best for sagittal/vertical).
    t_proj = u_sh_inward - float(np.dot(u_sh_inward, u_forearm)) * u_forearm
    t_norm = float(np.linalg.norm(t_proj))
    u_in_torso = (t_proj / t_norm) if t_norm > 0.10 else None

    # Candidate 2: world_up crossed with forearm (best for horizontal/sideways reaches).
    w_raw = -side_sign * np.cross(world_up, u_forearm)
    w_norm = float(np.linalg.norm(w_raw))
    u_in_world = (w_raw / w_norm) if w_norm > 0.10 else None

    if u_in_torso is None and u_in_world is None:
        return None

    if u_in_torso is None:
        u_inward = u_in_world
    elif u_in_world is None:
        u_inward = u_in_torso
    else:
        w_horiz = float(np.clip((0.75 - abs(float(u_forearm[1]))) / 0.35, 0.0, 1.0))
        fwd_dot = float(np.dot(u_forearm, u_torso_fwd))
        w_fwd = float(np.clip((fwd_dot + 0.15) / 0.35, 0.0, 1.0))
        same_hemi = float(np.dot(u_in_world, u_in_torso)) >= 0.0
        if t_norm < 0.35:
            # Arm pointing sideways along shoulder line -> rely on world_up basis.
            w_world = 1.0
        elif not same_hemi:
            # Forearm behind torso plane -> keep torso inward axis to prevent 180 deg flip.
            w_world = 0.0
        else:
            w_world = w_horiz * w_fwd

        blended = w_world * u_in_world + (1.0 - w_world) * u_in_torso
        bn = float(np.linalg.norm(blended))
        if bn < 1e-6:
            u_inward = u_in_torso
        else:
            u_inward = blended / bn

    u_plane_up = -side_sign * np.cross(u_forearm, u_inward)
    un = float(np.linalg.norm(u_plane_up))
    if un < 1e-6:
        return None
    u_plane_up /= un
    return u_inward, u_plane_up


def _knuckle_vector_to_roll_rel_deg(
    v_knuckle_rig: np.ndarray,
    u_forearm: np.ndarray,
    *,
    side_sign: float,
    shoulder_line_rig: np.ndarray | None = None,
) -> float | None:
    """Return signed roll offset rel in (-180, 180] deg around neutral thumb-up (0 deg).

    Mapping to servo [0, 180] deg is `90 + rel`:
    - rel = -90 deg -> 0 deg (palm down / pronated)
    - rel =   0 deg -> 90 deg (thumb up / neutral)
    - rel = +90 deg -> 180 deg (palm up / supinated)
    """
    k_perp = v_knuckle_rig - float(np.dot(v_knuckle_rig, u_forearm)) * u_forearm
    kn = float(np.linalg.norm(k_perp))
    if kn < 0.01:
        return None
    k_hat = k_perp / kn

    basis = _forearm_roll_basis(
        u_forearm,
        side_sign=side_sign,
        shoulder_line_rig=shoulder_line_rig,
    )
    if basis is None:
        return None
    u_inward, u_plane_up = basis

    cos_r = float(np.dot(k_hat, u_inward))
    sin_r = float(np.dot(k_hat, u_plane_up))
    theta_deg = float(np.degrees(math.atan2(sin_r, cos_r)))
    return _wrap_deg_180(theta_deg - 90.0)


def _knuckle_vec_from_palm_pts(
    index_mcp: np.ndarray,
    middle_mcp: np.ndarray | None,
    ring_mcp: np.ndarray | None,
    pinky_mcp: np.ndarray,
) -> np.ndarray:
    """Fit a low-noise knuckle direction from pinky MCP toward index MCP."""
    v_outer = index_mcp - pinky_mcp
    if middle_mcp is not None and ring_mcp is not None:
        # OLS slope across evenly spaced knuckles [1.5, 0.5, -0.5, -1.5]
        return 0.75 * v_outer + 0.25 * (middle_mcp - ring_mcp)
    return v_outer


def compute_wrist_roll_rel_deg(
    world_pts: np.ndarray,
    R_cam_to_rig: np.ndarray,
    *,
    forearm_dir_rig: np.ndarray | None,
    side_sign: float,
    shoulder_line_rig: np.ndarray | None = None,
) -> float | None:
    """Compute signed wrist roll relative to neutral thumb-up (0 deg) from one camera's world_pts."""
    pts_rig = world_pts @ R_cam_to_rig.T
    v_knuckle = _knuckle_vec_from_palm_pts(
        pts_rig[INDEX_MCP],
        pts_rig[MIDDLE_MCP],
        pts_rig[RING_MCP],
        pts_rig[PINKY_MCP],
    )
    if float(np.linalg.norm(v_knuckle)) < 0.015:
        return None

    if forearm_dir_rig is not None and float(np.linalg.norm(forearm_dir_rig)) >= 0.05:
        u_forearm = forearm_dir_rig / float(np.linalg.norm(forearm_dir_rig))
    else:
        v_palm = pts_rig[MIDDLE_MCP] - pts_rig[HAND_WRIST]
        vn = float(np.linalg.norm(v_palm))
        if vn < 0.02:
            return None
        u_forearm = v_palm / vn

    return _knuckle_vector_to_roll_rel_deg(
        v_knuckle,
        u_forearm,
        side_sign=side_sign,
        shoulder_line_rig=shoulder_line_rig,
    )


def compute_wrist_roll_deg(
    world_pts: np.ndarray,
    R_cam_to_rig: np.ndarray,
    *,
    forearm_dir_rig: np.ndarray | None,
    side_sign: float,
    shoulder_line_rig: np.ndarray | None = None,
) -> float | None:
    """Compute wrist pronation/supination roll around the forearm axis in [0, 180] deg.

    Uses the rigid knuckle line (pinky MCP -> index MCP) so opening or closing the
    fingers does not couple into wrist roll.

    Convention (symmetric for both arms):
    - 0 deg: palm facing down / pronated
    - 90 deg: thumb facing up / neutral handshake
    - 180 deg: palm facing up / supinated
    """
    rel = compute_wrist_roll_rel_deg(
        world_pts,
        R_cam_to_rig,
        forearm_dir_rig=forearm_dir_rig,
        side_sign=side_sign,
        shoulder_line_rig=shoulder_line_rig,
    )
    if rel is None:
        return None
    return float(np.clip(90.0 + rel, 0.0, 180.0))


def compute_stereo_wrist_roll_rel_deg(
    calib: StereoCalibration,
    rig: RigFrame,
    obs_cam0: HandObservation,
    obs_cam1: HandObservation,
    *,
    forearm_dir_rig: np.ndarray | None,
    side_sign: float,
    shoulder_line_rig: np.ndarray | None = None,
    max_sampson_px: float = 15.0,
) -> float | None:
    """Triangulate the rigid MCP knuckles in true stereo 3D to avoid monocular Z flips."""
    pts1 = np.asarray([obs_cam0.image_xy[i] for i in _PALM_STEREO_INDICES], dtype=np.float64)
    pts2 = np.asarray([obs_cam1.image_xy[i] for i in _PALM_STEREO_INDICES], dtype=np.float64)
    if float(np.linalg.norm(pts1[1] - pts1[4])) < 5.0 or float(np.linalg.norm(pts2[1] - pts2[4])) < 5.0:
        return None

    tri = triangulate_with_diagnostics(calib, pts1, pts2)
    pts_rig = rig.to_rig(tri.xyz_cam1)

    # Indices inside _PALM_STEREO_INDICES: 0=WRIST, 1=INDEX_MCP, 2=MIDDLE_MCP, 3=RING_MCP, 4=PINKY_MCP
    def _ok(k: int) -> bool:
        return (
            bool(tri.in_front[k])
            and float(tri.sampson_px[k]) <= max_sampson_px
            and 0.30 <= float(pts_rig[k, 2]) <= 3.20
        )

    if not (_ok(1) and _ok(4)):
        return None

    span_m = float(np.linalg.norm(pts_rig[1] - pts_rig[4]))
    # Real adult knuckle span (index MCP -> pinky MCP) is ~6-9 cm; gate out bad matches.
    if not (0.035 <= span_m <= 0.135):
        return None

    mid_pt = pts_rig[2] if _ok(2) else None
    ring_pt = pts_rig[3] if _ok(3) else None
    v_knuckle = _knuckle_vec_from_palm_pts(pts_rig[1], mid_pt, ring_pt, pts_rig[4])

    if forearm_dir_rig is not None and float(np.linalg.norm(forearm_dir_rig)) >= 0.05:
        u_forearm = forearm_dir_rig / float(np.linalg.norm(forearm_dir_rig))
    elif _ok(0) and _ok(2):
        v_palm = pts_rig[2] - pts_rig[0]
        vn = float(np.linalg.norm(v_palm))
        if vn < 0.03:
            return None
        u_forearm = v_palm / vn
    else:
        return None

    return _knuckle_vector_to_roll_rel_deg(
        v_knuckle,
        u_forearm,
        side_sign=side_sign,
        shoulder_line_rig=shoulder_line_rig,
    )


def _circular_weighted_mean_deg(samples: list[tuple[float, float]]) -> float | None:
    if not samples:
        return None
    s = sum(w * math.sin(math.radians(v)) for v, w in samples)
    c = sum(w * math.cos(math.radians(v)) for v, w in samples)
    if math.hypot(s, c) < 1e-6:
        return None
    return float(np.degrees(math.atan2(s, c)))


class StereoHandTracker:
    """Fuses stereo/monocular MediaPipe Hands detections with smooth filtering."""

    def __init__(
        self,
        calib: StereoCalibration,
        rig: RigFrame,
        *,
        hold_max_s: float = 0.35,
        wrist_sign: float = 1.0,
    ) -> None:
        self.calib = calib
        self.rig = rig
        self.R_cam1_to_rig = np.asarray(rig.R_cam1_to_rig, dtype=np.float64)
        self.R_cam2_to_rig = self.R_cam1_to_rig @ np.asarray(calib.R, dtype=np.float64).T
        self.hold_max_s = float(hold_max_s)
        self._wrist_sign = float(wrist_sign)

        self._roll_filter = OneEuro1D(min_cutoff=1.6, beta=0.04, d_cutoff=1.2, max_jump=140.0, max_gap_s=0.5)
        self._open_filter = OneEuro1D(min_cutoff=2.2, beta=0.08, d_cutoff=1.2)
        self._last_rel_roll: float | None = None
        self._roll_spike_streak: int = 0
        self._last_roll: float | None = None
        self._last_open: float | None = None
        self._last_ts: float = -1e9

    def update(
        self,
        obs_cam0: HandObservation | None,
        obs_cam1: HandObservation | None,
        *,
        forearm_dir_rig: np.ndarray | None,
        arm: str,
        timestamp: float,
        shoulder_line_rig: np.ndarray | None = None,
        use_filter: bool = True,
    ) -> HandMetrics:
        side_sign = 1.0 if arm == "left" else -1.0
        opens: list[tuple[float, float]] = []
        for obs in (obs_cam0, obs_cam1):
            if obs is not None:
                opens.append((compute_hand_open_deg(obs.world_pts), obs.score))

        n_views = (1 if obs_cam0 is not None else 0) + (1 if obs_cam1 is not None else 0)
        if n_views > 0:
            raw_rel: float | None = None
            source = "hands-2" if n_views == 2 else "hands-1"

            # Prefer true stereo 3D triangulation of the rigid knuckles when both cameras see the hand.
            if obs_cam0 is not None and obs_cam1 is not None:
                stereo_rel = compute_stereo_wrist_roll_rel_deg(
                    self.calib,
                    self.rig,
                    obs_cam0,
                    obs_cam1,
                    forearm_dir_rig=forearm_dir_rig,
                    side_sign=side_sign,
                    shoulder_line_rig=shoulder_line_rig,
                )
                if stereo_rel is not None:
                    raw_rel = stereo_rel
                    source = "hands-stereo"

            if raw_rel is None:
                rels: list[tuple[float, float]] = []
                for obs, R_c2r in ((obs_cam0, self.R_cam1_to_rig), (obs_cam1, self.R_cam2_to_rig)):
                    if obs is None:
                        continue
                    r_rel = compute_wrist_roll_rel_deg(
                        obs.world_pts,
                        R_c2r,
                        forearm_dir_rig=forearm_dir_rig,
                        side_sign=side_sign,
                        shoulder_line_rig=shoulder_line_rig,
                    )
                    if r_rel is not None:
                        rels.append((r_rel, obs.score))
                raw_rel = _circular_weighted_mean_deg(rels)

            raw_open = (
                sum(v * w for v, w in opens) / sum(w for _, w in opens)
                if opens
                else None
            )

            # Reject brief 1-2 frame >70 deg occlusion/flip spikes on roll before filtering.
            gated_rel = raw_rel
            if raw_rel is not None and self._last_rel_roll is not None:
                dt = timestamp - self._last_ts
                step = _wrap_deg_180(raw_rel - self._last_rel_roll)
                if dt < 0.30 and abs(step) > 70.0 and self._roll_spike_streak < 2:
                    self._roll_spike_streak += 1
                    gated_rel = self._last_rel_roll
                else:
                    self._roll_spike_streak = 0
            elif raw_rel is not None:
                self._roll_spike_streak = 0

            if use_filter:
                if gated_rel is not None:
                    filt_rel = self._roll_filter.filter(gated_rel, timestamp)
                    self._last_rel_roll = filt_rel
                    roll_out = float(np.clip(90.0 + self._wrist_sign * filt_rel, 0.0, 180.0))
                else:
                    roll_out = self._last_roll
                open_out = (
                    float(np.clip(self._open_filter.filter(raw_open, timestamp), 0.0, 180.0))
                    if raw_open is not None
                    else self._last_open
                )
            else:
                if gated_rel is not None:
                    self._last_rel_roll = gated_rel
                    roll_out = float(np.clip(90.0 + self._wrist_sign * gated_rel, 0.0, 180.0))
                else:
                    roll_out = None
                open_out = raw_open

            if roll_out is not None:
                self._last_roll = roll_out
            if open_out is not None:
                self._last_open = open_out
            self._last_ts = timestamp
            return HandMetrics(
                wrist_roll_deg=roll_out,
                hand_open_deg=open_out,
                cam0_xy=None if obs_cam0 is None else obs_cam0.image_xy,
                cam1_xy=None if obs_cam1 is None else obs_cam1.image_xy,
                source=source,
            )

        if (timestamp - self._last_ts) <= self.hold_max_s and (
            self._last_roll is not None or self._last_open is not None
        ):
            return HandMetrics(
                wrist_roll_deg=self._last_roll,
                hand_open_deg=self._last_open,
                source="hold",
            )

        self._roll_filter.reset()
        self._open_filter.reset()
        self._last_rel_roll = None
        self._roll_spike_streak = 0
        return HandMetrics()
