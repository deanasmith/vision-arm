"""Reusable dual-camera 3D stereo pose + hand tracking pipeline.

Shared by both the OpenCV 3D dashboard (`stereo_pose.py`) and the PySide6
control panel (`vision_worker.py` / `gui_main.py`) so both interfaces produce
identical 3D kinematics, wrist roll, hand openness, and 5-joint UART commands.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, replace
import threading
from typing import Any

import cv2
import mediapipe as mp
import numpy as np

from arm.protocol import Joint
from stereo.config import StereoConfig
from stereo.geometry import RigFrame, StereoCalibration
from stereo.hand_tracker import (
    HandMetrics,
    StabilizedHandROI,
    StereoHandTracker,
    extract_hand_in_roi,
    fuse_forearm_dir_rig,
)
from stereo.recorder import NUM_POSE_LANDMARKS
from stereo.tracker import (
    ArmKinematics,
    LEFT_ELBOW,
    LEFT_SHOULDER,
    LEFT_WRIST,
    RIGHT_ELBOW,
    RIGHT_SHOULDER,
    RIGHT_WRIST,
    StereoFrame,
    StereoPoseTracker,
    UPPER_BODY_INDICES,
)
from stereo.viewer3d import (
    DashboardState,
    VIEW3D_H,
    VIEW3D_W,
    draw_camera_panel,
    render_3d_viewport,
)


def extract_pose(
    pose_model: Any,
    frame: np.ndarray,
) -> tuple[dict[int, tuple[float, float, float]], np.ndarray, np.ndarray]:
    """Run MediaPipe Pose and return (upper-body obs map, full 33x3 xyv, full 33x3 world)."""
    h, w = frame.shape[:2]
    results = pose_model.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))

    xyv = np.full((NUM_POSE_LANDMARKS, 3), np.nan, dtype=np.float32)
    world = np.full((NUM_POSE_LANDMARKS, 3), np.nan, dtype=np.float32)
    obs: dict[int, tuple[float, float, float]] = {}

    if results.pose_landmarks is not None:
        for i, lm in enumerate(results.pose_landmarks.landmark):
            x, y, v = float(lm.x * w), float(lm.y * h), float(getattr(lm, "visibility", 1.0))
            xyv[i] = (x, y, v)
            if i in UPPER_BODY_INDICES and v >= 0.10:
                obs[i] = (x, y, v)

    if results.pose_world_landmarks is not None:
        for i, lm in enumerate(results.pose_world_landmarks.landmark):
            world[i] = (float(lm.x), float(lm.y), float(lm.z))

    return obs, xyv, world


@dataclass(frozen=True)
class StereoStepResult:
    """Outputs of one synchronized dual-camera tracking step."""

    stereo: StereoFrame
    hand_metrics: HandMetrics
    active_arm: ArmKinematics
    uart_angles: dict[Joint, float]
    obs0: dict[int, tuple[float, float, float]]
    obs1: dict[int, tuple[float, float, float]]
    xyv0: np.ndarray
    xyv1: np.ndarray
    world0: np.ndarray
    world1: np.ndarray
    xy0_draw: dict[int, tuple[float, float]]
    xy1_draw: dict[int, tuple[float, float]]

    @property
    def tracking_mode(self) -> str:
        if not self.stereo.joints:
            return "NO POSE"
        if any(j.source == "ray+bone" for j in self.stereo.joints.values()):
            return "1-CAM"
        return "STEREO"


class StereoPipeline:
    """End-to-end dual-camera pose + hand tracker producing 5-joint UART angles."""

    def __init__(
        self,
        calib: StereoCalibration,
        config: StereoConfig | None = None,
        *,
        arm: str = "right",
        model_complexity: int = 2,
        hip_gain: float = 1.0,
        flip_hip: bool = False,
        flip_wrist: bool = False,
        pose_models: tuple[Any, Any] | None = None,
        hand_models: tuple[Any, Any] | None = None,
    ) -> None:
        if arm not in ("right", "left"):
            raise ValueError(f"arm must be 'right' or 'left', got {arm!r}")
        self.calib = calib
        self.config = config or StereoConfig()
        self.arm = arm
        self.arm_sh, self.arm_el, self.arm_wr = (
            (LEFT_SHOULDER, LEFT_ELBOW, LEFT_WRIST)
            if arm == "left"
            else (RIGHT_SHOULDER, RIGHT_ELBOW, RIGHT_WRIST)
        )

        self.tracker = StereoPoseTracker(
            calib,
            self.config,
            hip_gain=hip_gain,
            hip_sign=-1.0 if flip_hip else 1.0,
        )
        self.hand_tracker = StereoHandTracker(
            calib,
            self.tracker.rig,
            wrist_sign=-1.0 if flip_wrist else 1.0,
        )
        self.roi_stab0 = StabilizedHandROI()
        self.roi_stab1 = StabilizedHandROI()

        self._owns_models = pose_models is None and hand_models is None
        if pose_models is not None:
            self._pose_cam0, self._pose_cam1 = pose_models
        else:
            mp_pose = mp.solutions.pose
            self._pose_cam0 = mp_pose.Pose(
                model_complexity=model_complexity,
                smooth_landmarks=False,
                min_detection_confidence=0.5,
                min_tracking_confidence=0.5,
            )
            self._pose_cam1 = mp_pose.Pose(
                model_complexity=model_complexity,
                smooth_landmarks=False,
                min_detection_confidence=0.5,
                min_tracking_confidence=0.5,
            )

        if hand_models is not None:
            self._hands_cam0, self._hands_cam1 = hand_models
        else:
            mp_hands = mp.solutions.hands
            self._hands_cam0 = mp_hands.Hands(
                static_image_mode=False,
                max_num_hands=2,
                model_complexity=1,
                min_detection_confidence=0.45,
                min_tracking_confidence=0.40,
            )
            self._hands_cam1 = mp_hands.Hands(
                static_image_mode=False,
                max_num_hands=2,
                model_complexity=1,
                min_detection_confidence=0.45,
                min_tracking_confidence=0.40,
            )

        try:
            cur_stack = threading.stack_size()
            if cur_stack == 0 or cur_stack < 8 * 1024 * 1024:
                threading.stack_size(8 * 1024 * 1024)
        except ValueError:
            pass
        self._pool = ThreadPoolExecutor(max_workers=2)
        self._closed = False

    @property
    def rig(self) -> RigFrame:
        return self.tracker.rig

    def zero_torso_yaw(self) -> float | None:
        return self.tracker.zero_torso_yaw()

    def process_frames(
        self,
        frame_l: np.ndarray,
        frame_r: np.ndarray,
        timestamp: float,
        *,
        use_filter: bool = True,
    ) -> StereoStepResult:
        """Run dual-camera Pose + Hands + 3D stereo kinematics for one frame pair."""
        fut0 = self._pool.submit(extract_pose, self._pose_cam0, frame_l)
        fut1 = self._pool.submit(extract_pose, self._pose_cam1, frame_r)
        obs0, xyv0, world0 = fut0.result()
        obs1, xyv1, world1 = fut1.result()

        stereo = self.tracker.process(
            obs0,
            obs1,
            timestamp,
            use_filter=use_filter,
            world_left=world0,
            world_right=world1,
        )

        roi0 = self.roi_stab0.update(obs0, frame_l.shape[:2], timestamp, arm=self.arm)
        roi1 = self.roi_stab1.update(obs1, frame_r.shape[:2], timestamp, arm=self.arm)
        wr_obs0 = obs0.get(self.arm_wr)
        wr_obs1 = obs1.get(self.arm_wr)
        wr_xy0 = (float(wr_obs0[0]), float(wr_obs0[1])) if wr_obs0 is not None else None
        wr_xy1 = (float(wr_obs1[0]), float(wr_obs1[1])) if wr_obs1 is not None else None

        hfut0 = self._pool.submit(
            extract_hand_in_roi,
            self._hands_cam0,
            frame_l,
            roi0,
            1,
            pose_wrist_xy=wr_xy0,
            expected_arm=self.arm,
        )
        hfut1 = self._pool.submit(
            extract_hand_in_roi,
            self._hands_cam1,
            frame_r,
            roi1,
            2,
            pose_wrist_xy=wr_xy1,
            expected_arm=self.arm,
        )
        hand0 = hfut0.result()
        hand1 = hfut1.result()

        el = stereo.joints.get(self.arm_el)
        wr = stereo.joints.get(self.arm_wr)
        forearm_dir = fuse_forearm_dir_rig(
            self.calib,
            self.tracker.rig,
            stereo_el_rig=None if el is None else el.xyz_rig,
            stereo_wr_rig=None if wr is None else wr.xyz_rig,
            world_cam0=world0,
            world_cam1=world1,
            obs_cam0=obs0,
            obs_cam1=obs1,
            arm=self.arm,
            right_swapped=(stereo.hypothesis == "swap"),
        )
        l_sh = stereo.joints.get(LEFT_SHOULDER)
        r_sh = stereo.joints.get(RIGHT_SHOULDER)
        shoulder_line = (
            stereo.torso_shoulder_dir_rig
            if stereo.torso_shoulder_dir_rig is not None
            else (
                (l_sh.xyz_rig - r_sh.xyz_rig)
                if (l_sh is not None and r_sh is not None)
                else None
            )
        )
        hand_metrics = self.hand_tracker.update(
            hand0,
            hand1,
            forearm_dir_rig=forearm_dir,
            arm=self.arm,
            timestamp=timestamp,
            shoulder_line_rig=shoulder_line,
            use_filter=use_filter,
        )

        base_arm = stereo.left_arm if self.arm == "left" else stereo.right_arm
        active_arm = replace(
            base_arm,
            wrist_angle_deg=hand_metrics.wrist_roll_deg,
            hand_open_deg=hand_metrics.hand_open_deg,
        )
        xy0_draw = {i: (v[0], v[1]) for i, v in obs0.items() if v[2] >= 0.45}
        xy1_draw = {i: (v[0], v[1]) for i, v in obs1.items() if v[2] >= 0.45}
        # Keep 3D-locked joints visible on both camera overlays even when raw 2D visibility
        # oscillates around 0.45 (use raw detection when >= 0.25, else 3D reprojection).
        h0, w0 = frame_l.shape[:2]
        h1, w1 = frame_r.shape[:2]
        for idx, joint in stereo.joints.items():
            if idx not in xy0_draw:
                obs_v = obs0.get(idx)
                if obs_v is not None and obs_v[2] >= 0.25:
                    xy0_draw[idx] = (obs_v[0], obs_v[1])
                elif 0.0 <= joint.pt1[0] < w0 and 0.0 <= joint.pt1[1] < h0:
                    xy0_draw[idx] = joint.pt1
            if idx not in xy1_draw:
                obs_v = obs1.get(idx)
                if obs_v is not None and obs_v[2] >= 0.25:
                    xy1_draw[idx] = (obs_v[0], obs_v[1])
                elif 0.0 <= joint.pt2[0] < w1 and 0.0 <= joint.pt2[1] < h1:
                    xy1_draw[idx] = joint.pt2

        return StereoStepResult(
            stereo=stereo,
            hand_metrics=hand_metrics,
            active_arm=active_arm,
            uart_angles=active_arm.to_uart_angles(),
            obs0=obs0,
            obs1=obs1,
            xyv0=xyv0,
            xyv1=xyv1,
            world0=world0,
            world1=world1,
            xy0_draw=xy0_draw,
            xy1_draw=xy1_draw,
        )

    def render_camera_panels(
        self,
        frame_l: np.ndarray,
        frame_r: np.ndarray,
        step: StereoStepResult,
        *,
        debug_overlay: bool = False,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Return (physical_left_panel, physical_right_panel) with 2D stereo overlays."""
        p0 = draw_camera_panel(
            frame_l,
            1,
            "CAM 0 (Left)" if self.rig.cam0_is_physical_left else "CAM 0 (Right)",
            step.xy0_draw,
            step.xy1_draw,
            step.stereo,
            self.calib,
            arm=self.arm,
            hand_xy=step.hand_metrics.cam0_xy,
            debug_overlay=debug_overlay,
        )
        p1 = draw_camera_panel(
            frame_r,
            2,
            "CAM 1 (Right)" if self.rig.cam0_is_physical_left else "CAM 1 (Left)",
            step.xy1_draw,
            step.xy0_draw,
            step.stereo,
            self.calib,
            arm=self.arm,
            hand_xy=step.hand_metrics.cam1_xy,
            debug_overlay=debug_overlay,
        )
        return (p0, p1) if self.rig.cam0_is_physical_left else (p1, p0)

    def render_3d_panel(
        self,
        step: StereoStepResult,
        state: DashboardState,
        *,
        fps: float,
        uart_label: str = "",
        width: int = VIEW3D_W,
        height: int = VIEW3D_H,
        footer_text: str | None = None,
    ) -> np.ndarray:
        """Return interactive 3D orbit viewport rendered from the latest stereo step."""
        return render_3d_viewport(
            self.rig,
            step.stereo,
            state,
            fps=fps,
            hand_metrics=step.hand_metrics,
            uart_label=uart_label,
            width=width,
            height=height,
            footer_text=footer_text,
        )

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        self._pool.shutdown(wait=True)
        for model in (self._pose_cam0, self._pose_cam1, self._hands_cam0, self._hands_cam1):
            close_fn = getattr(model, "close", None)
            if callable(close_fn):
                close_fn()

    def __enter__(self) -> StereoPipeline:
        return self

    def __exit__(self, *exc) -> None:
        self.close()
