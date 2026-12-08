from __future__ import annotations

import datetime
import json
import math
from pathlib import Path
import threading
import time
from typing import Callable, Mapping

import cv2
import mediapipe as mp
import numpy as np
from PySide6.QtCore import QThread, Signal
from PySide6.QtGui import QImage

from angle_sender import JOINT_TO_NAME
from arm.protocol import Joint
from arm.uart import DEFAULT_BAUD, AsyncArmUart, UartSelectionError
from stereo.cameras import DualCameras
from stereo.config import StereoConfig
from stereo.geometry import StereoCalibration
from stereo.overlay import draw_pose_overlay
from stereo.pipeline import StereoPipeline
from stereo.viewer3d import DashboardState, OrbitCamera, VIEW3D_H, VIEW3D_W
from stereo.tracker import (
    LEFT_ELBOW,
    LEFT_INDEX,
    LEFT_PINKY,
    LEFT_SHOULDER,
    LEFT_THUMB,
    LEFT_WRIST,
    RIGHT_ELBOW,
    RIGHT_INDEX,
    RIGHT_PINKY,
    RIGHT_SHOULDER,
    RIGHT_THUMB,
    RIGHT_WRIST,
    compute_arm_kinematics,
)
from stereo_pose import load_or_guess_calibration, setup_uart

# "stereo": two webcams + Charuco calibration (default, uses StereoPipeline)
# "mono": one webcam using MediaPipe pose_world_landmarks (fallback for testing)
CAMERA_MODE = "stereo"
MONO_CAMERA_INDEX = 0
STEREO_CAMERA_INDICES = (0, 1)  # (left, right)

DEFAULT_ARM = "right"
DEFAULT_PORT: str | None = None

_JOINT_NAMES = ("hip", "hand", "elbow", "wrist", "shoulder")
# macOS pthreads default to a 512 KB stack; OpenBLAS dgetrf_parallel (called by
# NumPy linalg inside StereoPoseTracker) overflows that unless >= 8 MB is set.
_WORKER_STACK_BYTES = 8 * 1024 * 1024


def landmark_pixels(landmarks, w: int, h: int, visibility: float) -> dict[int, tuple[float, float]]:
    """Convert MediaPipe landmarks to {index: (x_px, y_px)} filtered by visibility."""
    if landmarks is None:
        return {}
    out: dict[int, tuple[float, float]] = {}
    for i, lm in enumerate(landmarks.landmark):
        if getattr(lm, "visibility", 1.0) >= visibility:
            out[i] = (lm.x * w, lm.y * h)
    return out


def extract_pose_pixels(holistic, frame: np.ndarray, visibility: float):
    """Return (pose pixels for triangulation, overlay pixels, mediapipe results)."""
    h, w = frame.shape[:2]
    results = holistic.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    pose_xy = landmark_pixels(results.pose_landmarks, w, h, visibility)
    draw_xy = dict(pose_xy)
    if results.left_hand_landmarks is not None:
        wrist = results.left_hand_landmarks.landmark[0]
        draw_xy[LEFT_WRIST] = (wrist.x * w, wrist.y * h)
    if results.right_hand_landmarks is not None:
        wrist = results.right_hand_landmarks.landmark[0]
        draw_xy[RIGHT_WRIST] = (wrist.x * w, wrist.y * h)
    return pose_xy, draw_xy, results


def _placeholder_frame(title: str, subtitle: str = "", width: int = 640, height: int = 360) -> np.ndarray:
    canvas = np.full((height, width, 3), (20, 22, 26), dtype=np.uint8)
    cv2.putText(canvas, title, (24, height // 2 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (235, 240, 245), 2, cv2.LINE_AA)
    if subtitle:
        cv2.putText(canvas, subtitle, (24, height // 2 + 26), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (150, 165, 180), 1, cv2.LINE_AA)
    return canvas


class VisionWorker(QThread):
    # Signals to send images and telemetry back to gui_main.py
    left_pixmap_signal = Signal(QImage)
    right_pixmap_signal = Signal(QImage)
    view3d_pixmap_signal = Signal(QImage)
    telemetry_signal = Signal(dict)
    status_signal = Signal(str)
    uart_active_changed = Signal(bool)

    def __init__(
        self,
        port: str | None = DEFAULT_PORT,
        *,
        mode: str = CAMERA_MODE,
        config: StereoConfig | None = None,
        arm: str = DEFAULT_ARM,
        assume_parallel: bool = False,
        model_complexity: int = 2,
        baud: int = DEFAULT_BAUD,
        no_uart: bool = False,
        uart_deadband: float = 1.5,
        uart_smooth: bool = True,
        uart_speed: float = 1.0,
        hip_gain: float = 1.0,
        flip_hip: bool = False,
        flip_wrist: bool = False,
        mono_camera: int = MONO_CAMERA_INDEX,
        uart_factory: Callable[..., AsyncArmUart | None] | None = None,
    ):
        super().__init__()
        self.setStackSize(_WORKER_STACK_BYTES)
        if mode not in ("stereo", "mono"):
            raise ValueError(f"mode must be 'stereo' or 'mono', got {mode!r}")
        if arm not in ("right", "left"):
            raise ValueError(f"arm must be 'right' or 'left', got {arm!r}")

        self._mode = mode
        self._config = config or StereoConfig(
            left_camera=STEREO_CAMERA_INDICES[0],
            right_camera=STEREO_CAMERA_INDICES[1],
        )
        self._arm = arm
        self._assume_parallel = assume_parallel
        self._model_complexity = model_complexity
        self._port = port
        self._baud = baud
        self._no_uart = no_uart
        self._uart_deadband = uart_deadband
        self._uart_smooth = uart_smooth
        self._uart_speed = uart_speed
        self._hip_gain = hip_gain
        self._flip_hip = flip_hip
        self._flip_wrist = flip_wrist
        self._mono_camera = mono_camera
        self._uart_factory = uart_factory or setup_uart

        self._lock = threading.Lock()
        self._run_flag = True
        self._is_recording = False
        self._live_send_en = False
        self._use_filter = True
        self._recorded_frames: list[dict[str, object]] = []
        self._zero_hip_requested = False
        self._hip_zeroed = False
        self._orbit = OrbitCamera()
        self._debug_overlay = False
        self._show_cameras = True
        self._show_3d = True
        self._view3d_size: tuple[int, int] = (VIEW3D_W, VIEW3D_H)

        # Keep serial port closed until Live Mode is toggled ON so Playback can use it freely.
        self.sender: AsyncArmUart | None = None

        # Last known finite angles per joint (held for telemetry/recording when briefly occluded).
        self._angles: dict[str, float | None] = {name: None for name in _JOINT_NAMES}

    # --- GUI control methods ------------------------------------------------
    def live_streaming(self, enabled: bool) -> bool:
        """Toggle live smoothed UART transmission. Returns True if UART is actively connected."""
        if enabled:
            if self._no_uart:
                self._emit_status("Live UART disabled (--no-uart flag set).")
                self.uart_active_changed.emit(False)
                return False

            with self._lock:
                existing = self.sender
            if existing is not None and existing.active:
                with self._lock:
                    self._live_send_en = True
                    existing.reset_deadband()
                    if not self._hip_zeroed:
                        self._zero_hip_requested = True
                self.uart_active_changed.emit(True)
                return True

            if existing is not None:
                existing.close()

            try:
                uart = self._uart_factory(
                    self._port,
                    self._baud,
                    no_uart=False,
                    deadband_deg=self._uart_deadband,
                    smooth=self._uart_smooth,
                    speed_scale=self._uart_speed,
                )
            except UartSelectionError as exc:
                self._emit_status(str(exc))
                with self._lock:
                    self.sender = None
                    self._live_send_en = False
                self.uart_active_changed.emit(False)
                return False

            if uart is None or not uart.active:
                with self._lock:
                    self.sender = None
                    self._live_send_en = False
                self._emit_status("UART not connected: plug in USB-UART adapter (or pass --port) and click LIVE.")
                self.uart_active_changed.emit(False)
                return False

            with self._lock:
                self.sender = uart
                self._live_send_en = True
                uart.reset_deadband()
                if not self._hip_zeroed:
                    self._zero_hip_requested = True
            self._emit_status(f"Live UART active on {uart.port} @ {uart.baud} 8N1")
            self.uart_active_changed.emit(True)
            return True

        with self._lock:
            self._live_send_en = False
            uart = self.sender
            self.sender = None
        if uart is not None:
            uart.close()
        self._emit_status("Live UART disconnected.")
        self.uart_active_changed.emit(False)
        return False

    def zero_hip(self) -> None:
        """Request torso-twist hip zeroing (current facing orientation -> 90 deg)."""
        with self._lock:
            self._zero_hip_requested = True

    def set_view_visibility(self, *, show_cameras: bool, show_3d: bool) -> None:
        """Control which visual streams are rendered and emitted to the GUI."""
        with self._lock:
            self._show_cameras = bool(show_cameras)
            self._show_3d = bool(show_3d)

    def set_view3d_aspect(self, widget_width: int, widget_height: int) -> None:
        """Match 3D viewport render height to the live widget aspect ratio (fixed 1280px HUD width)."""
        if widget_width <= 0 or widget_height <= 0:
            return
        target_h = int(round(VIEW3D_W * (float(widget_height) / float(widget_width))))
        target_h = max(320, min(900, target_h))
        with self._lock:
            self._view3d_size = (VIEW3D_W, target_h)

    def orbit_3d(self, dx_px: float, dy_px: float) -> None:
        with self._lock:
            self._orbit.orbit(dx_px, dy_px)

    def pan_3d(self, dx_px: float, dy_px: float) -> None:
        with self._lock:
            self._orbit.pan(dx_px, dy_px)

    def zoom_3d(self, factor: float) -> None:
        with self._lock:
            self._orbit.zoom(factor)

    def set_3d_preset(self, preset: int) -> None:
        with self._lock:
            self._orbit.set_preset(preset)

    def set_debug_overlay(self, enabled: bool) -> None:
        with self._lock:
            self._debug_overlay = bool(enabled)

    def _snapshot_view_state(self) -> tuple[bool, bool, bool, OrbitCamera, tuple[int, int]]:
        with self._lock:
            orbit_copy = OrbitCamera(
                target=self._orbit.target.copy(),
                yaw_deg=self._orbit.yaw_deg,
                pitch_deg=self._orbit.pitch_deg,
                distance=self._orbit.distance,
                fov_deg=self._orbit.fov_deg,
                preset_name=self._orbit.preset_name,
            )
            return self._show_cameras, self._show_3d, self._debug_overlay, orbit_copy, self._view3d_size

    def start_recording(self) -> None:
        with self._lock:
            self._recorded_frames = []
            self._is_recording = True

    def stop_recording(self) -> None:
        with self._lock:
            self._is_recording = False

    def clear_recorded_frames(self) -> None:
        with self._lock:
            self._recorded_frames.clear()

    def save_data(self, filename: str) -> bool:
        """Save the recorded frames to the JSON file chosen in the GUI."""
        with self._lock:
            if not self._recorded_frames:
                self._emit_status("No tracked frames were recorded — nothing saved.")
                return False
            frames_copy = list(self._recorded_frames)
            self._recorded_frames.clear()
        with open(filename, "w", encoding="utf-8") as f:
            json.dump(frames_copy, f, indent=4)
        self._emit_status(f"Saved {len(frames_copy)} frames to {filename}")
        return True

    def stop(self) -> None:
        self._run_flag = False
        self.live_streaming(False)
        if self.isRunning():
            self.wait()

    def current_angles(self) -> dict[str, float | None]:
        with self._lock:
            return dict(self._angles)

    # --- Internal helpers ---------------------------------------------------
    def _emit_status(self, message: str) -> None:
        print(message)
        self.status_signal.emit(message)

    def _apply_uart_angles(
        self,
        uart_angles: Mapping[Joint, float],
        *,
        timestamp_iso: str | None = None,
    ) -> dict[str, float | None]:
        """Update cached angles, submit live UART commands, and append recording frame."""
        dropped_uart: AsyncArmUart | None = None
        with self._lock:
            for joint, val in uart_angles.items():
                name = JOINT_TO_NAME.get(Joint(int(joint)))
                if name is not None and val is not None and math.isfinite(float(val)):
                    self._angles[name] = float(np.clip(float(val), 0.0, 180.0))

            uart = self.sender
            if uart is not None and not uart.active:
                dropped_uart = uart
                self.sender = None
                self._live_send_en = False
            elif self._live_send_en and uart is not None and uart.active and uart_angles:
                uart.submit(uart_angles)

            if self._is_recording:
                frame_entry: dict[str, object] = {
                    "time": timestamp_iso or datetime.datetime.now().isoformat(),
                }
                for name in _JOINT_NAMES:
                    val = self._angles[name]
                    if val is not None:
                        frame_entry[name] = round(val, 2)
                if len(frame_entry) > 1:
                    self._recorded_frames.append(frame_entry)

            snapshot = dict(self._angles)

        if dropped_uart is not None:
            dropped_uart.close()
            self._emit_status("UART link dropped — Live Mode disabled.")
            self.uart_active_changed.emit(False)

        return snapshot

    def _uart_status_label(self) -> str:
        with self._lock:
            uart = self.sender
            live = self._live_send_en
        if self._no_uart:
            return "DISABLED"
        if live and uart is not None and uart.active:
            return f"LIVE ({Path(uart.port).name})"
        return "OFF"

    def _emit_telemetry(self, angles: dict[str, float | None], fps: float, tracking_mode: str) -> None:
        with self._lock:
            hip_zeroed = self._hip_zeroed
        self.telemetry_signal.emit(
            {
                "angles": angles,
                "fps": fps,
                "mode": tracking_mode,
                "arm": self._arm,
                "uart": self._uart_status_label(),
                "hip_zeroed": hip_zeroed,
            }
        )

    # --- Main QThread loop --------------------------------------------------
    def run(self) -> None:
        if self._mode == "stereo":
            self._run_stereo()
        else:
            self._run_mono()

    def _run_stereo(self) -> None:
        calib_path = Path(self._config.calibration_path)
        req_w, req_h = None, None
        preloaded_calib: StereoCalibration | None = None
        if calib_path.exists():
            try:
                preloaded_calib = StereoCalibration.load(calib_path)
                req_w, req_h = preloaded_calib.image_size1
                self._emit_status(f"Loaded stereo calibration: {calib_path} ({req_w}x{req_h})")
            except Exception as exc:
                self._emit_status(f"Failed to load {calib_path}: {exc}")

        try:
            cams = DualCameras(
                self._config.left_camera,
                self._config.right_camera,
                width=req_w,
                height=req_h,
                threaded=True,
            )
        except Exception as exc:
            self._emit_status(f"Stereo camera error: {exc}")
            err_frame = _placeholder_frame("Stereo cameras unavailable", str(exc))
            self._emit_frame(err_frame, self.left_pixmap_signal)
            self._emit_frame(err_frame, self.right_pixmap_signal)
            self._emit_frame(
                _placeholder_frame("3D Stereo View unavailable", str(exc), width=VIEW3D_W, height=VIEW3D_H),
                self.view3d_pixmap_signal,
            )
            return

        try:
            sizes = cams.image_sizes()
            if preloaded_calib is not None:
                calib = preloaded_calib
                if sizes[0] != calib.image_size1 or sizes[1] != calib.image_size2:
                    self._emit_status(
                        f"Warning: camera sizes {sizes} differ from calibration "
                        f"{(calib.image_size1, calib.image_size2)}"
                    )
            else:
                try:
                    calib = load_or_guess_calibration(self._config, self._assume_parallel, sizes)
                except FileNotFoundError as exc:
                    self._emit_status(str(exc))
                    err_frame = _placeholder_frame("Missing calibration/stereo.npz", "Run calibrate or pass --assume-parallel")
                    self._emit_frame(err_frame, self.left_pixmap_signal)
                    self._emit_frame(err_frame, self.right_pixmap_signal)
                    self._emit_frame(
                        _placeholder_frame(
                            "3D Stereo View waiting for calibration/stereo.npz",
                            "Run calibrate or pass --assume-parallel",
                            width=VIEW3D_W,
                            height=VIEW3D_H,
                        ),
                        self.view3d_pixmap_signal,
                    )
                    return

            with StereoPipeline(
                calib,
                self._config,
                arm=self._arm,
                model_complexity=self._model_complexity,
                hip_gain=self._hip_gain,
                flip_hip=self._flip_hip,
                flip_wrist=self._flip_wrist,
            ) as pipeline:
                started = time.perf_counter()
                last_frame_t = started
                fps = 0.0

                while self._run_flag:
                    frame_l, frame_r, _skew_ms = cams.read_synced()
                    if frame_l is None or frame_r is None:
                        time.sleep(0.01)
                        continue

                    now = time.perf_counter()
                    dt = now - last_frame_t
                    last_frame_t = now
                    if dt > 1e-4:
                        inst_fps = 1.0 / dt
                        fps = inst_fps if fps == 0.0 else 0.85 * fps + 0.15 * inst_fps

                    t_rel = now - started
                    step = pipeline.process_frames(
                        frame_l,
                        frame_r,
                        t_rel,
                        use_filter=self._use_filter,
                    )

                    # Handle any pending hip zero request on the tracker thread.
                    do_zero = False
                    with self._lock:
                        if self._zero_hip_requested:
                            self._zero_hip_requested = False
                            do_zero = True
                    if do_zero:
                        neutral = pipeline.zero_torso_yaw()
                        if neutral is not None:
                            with self._lock:
                                self._hip_zeroed = True
                            self._emit_status(f"Torso hip zeroed at {neutral:.1f} deg -> 90 deg")
                        else:
                            self._emit_status("Hip zero skipped: shoulders not visible yet.")

                    angles = self._apply_uart_angles(step.uart_angles)
                    show_cams, show_3d, debug_overlay, orbit_snap, (v3_w, v3_h) = self._snapshot_view_state()
                    if show_cams:
                        left_tile, right_tile = pipeline.render_camera_panels(
                            frame_l,
                            frame_r,
                            step,
                            debug_overlay=debug_overlay,
                        )
                        self._emit_frame(left_tile, self.left_pixmap_signal)
                        self._emit_frame(right_tile, self.right_pixmap_signal)
                    if show_3d:
                        dash_state = DashboardState(
                            orbit=orbit_snap,
                            arm=self._arm,
                            debug_overlay=debug_overlay,
                            use_filter=self._use_filter,
                        )
                        view3d = pipeline.render_3d_panel(
                            step,
                            dash_state,
                            fps=fps,
                            uart_label=f"UART: {self._uart_status_label()}",
                            width=v3_w,
                            height=v3_h,
                            footer_text=(
                                "Drag: Orbit  |  Shift/Right-Drag: Pan  |  Scroll: Zoom  |  "
                                "1-4/R: Views  |  Z: Zero Hip  |  U: Live  |  D: Debug"
                            ),
                        )
                        self._emit_frame(view3d, self.view3d_pixmap_signal)
                    self._emit_telemetry(angles, fps, step.tracking_mode)
        finally:
            cams.release()

    def _run_mono(self) -> None:
        cap = cv2.VideoCapture(self._mono_camera)
        if not cap.isOpened():
            self._emit_status(f"Could not open mono camera index {self._mono_camera}")
            err_frame = _placeholder_frame("Mono camera unavailable", f"Index {self._mono_camera}")
            self._emit_frame(err_frame, self.left_pixmap_signal)
            self._emit_frame(err_frame, self.right_pixmap_signal)
            return

        pose = mp.solutions.pose.Pose(
            model_complexity=min(self._model_complexity, 1),
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5,
        )
        started = time.perf_counter()
        last_frame_t = started
        fps = 0.0
        mono_hip_neutral: float | None = None
        mono_3d_placeholder = _placeholder_frame(
            "3D Stereo Visualization requires stereo mode",
            "Run with dual cameras (--mode stereo) to view the 3D orbit rig",
            width=VIEW3D_W,
            height=VIEW3D_H,
        )
        self._emit_frame(mono_3d_placeholder, self.view3d_pixmap_signal)
        try:
            while self._run_flag:
                ret, frame = cap.read()
                if not ret:
                    time.sleep(0.01)
                    continue

                now = time.perf_counter()
                dt = now - last_frame_t
                last_frame_t = now
                if dt > 1e-4:
                    inst_fps = 1.0 / dt
                    fps = inst_fps if fps == 0.0 else 0.85 * fps + 0.15 * inst_fps

                h, w = frame.shape[:2]
                results = pose.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
                draw_xy = landmark_pixels(results.pose_landmarks, w, h, self._config.visibility)
                points_3d: dict[int, np.ndarray] = {}
                if results.pose_world_landmarks is not None:
                    for i, lm in enumerate(results.pose_world_landmarks.landmark):
                        if lm.visibility >= self._config.visibility:
                            points_3d[i] = np.array([lm.x, lm.y, lm.z], dtype=np.float64)

                if self._arm == "left":
                    arm_kin = compute_arm_kinematics(
                        points_3d,
                        LEFT_SHOULDER,
                        LEFT_ELBOW,
                        LEFT_WRIST,
                        side_sign=1.0,
                        opp_shoulder_idx=RIGHT_SHOULDER,
                        index_idx=LEFT_INDEX,
                        pinky_idx=LEFT_PINKY,
                        thumb_idx=LEFT_THUMB,
                    )
                else:
                    arm_kin = compute_arm_kinematics(
                        points_3d,
                        RIGHT_SHOULDER,
                        RIGHT_ELBOW,
                        RIGHT_WRIST,
                        side_sign=-1.0,
                        opp_shoulder_idx=LEFT_SHOULDER,
                        index_idx=RIGHT_INDEX,
                        pinky_idx=RIGHT_PINKY,
                        thumb_idx=RIGHT_THUMB,
                    )

                uart_angles = arm_kin.to_uart_angles()
                raw_hip = uart_angles.get(Joint.HIP)

                do_zero = False
                with self._lock:
                    if self._zero_hip_requested:
                        self._zero_hip_requested = False
                        do_zero = True
                if do_zero:
                    if raw_hip is not None:
                        mono_hip_neutral = raw_hip
                        with self._lock:
                            self._hip_zeroed = True
                        self._emit_status(f"Torso hip zeroed at {raw_hip:.1f} deg -> 90 deg")
                    else:
                        self._emit_status("Hip zero skipped: shoulders not visible yet.")

                if raw_hip is not None and mono_hip_neutral is not None:
                    hip_sign = -1.0 if self._flip_hip else 1.0
                    uart_angles[Joint.HIP] = float(
                        np.clip(90.0 + hip_sign * self._hip_gain * (raw_hip - mono_hip_neutral), 0.0, 180.0)
                    )

                angles = self._apply_uart_angles(uart_angles)
                vis = draw_pose_overlay(frame, draw_xy, points_3d)
                vis = self._draw_extra_overlay(vis, draw_xy)
                self._emit_frame(vis, self.left_pixmap_signal)
                self._emit_frame(self._draw_angles(frame.copy(), angles), self.right_pixmap_signal)
                self._emit_telemetry(angles, fps, "MONO" if points_3d else "NO POSE")
        finally:
            pose.close()
            cap.release()

    def _draw_angles(self, frame: np.ndarray, angles: dict[str, float | None] | None = None) -> np.ndarray:
        """Right panel in mono mode: live angle read-out."""
        with self._lock:
            is_rec = self._is_recording
            is_live = self._live_send_en
            shown = dict(self._angles) if angles is None else angles

        y = 40
        if is_rec and is_live:
            label, color = "LIVE + REC", (0, 0, 255)
        elif is_rec:
            label, color = "REC", (0, 0, 255)
        elif is_live:
            label, color = "LIVE", (0, 200, 0)
        else:
            label, color = "IDLE", (200, 200, 200)

        cv2.putText(frame, label, (20, y), cv2.FONT_HERSHEY_SIMPLEX, 0.9, color, 2)
        for name in _JOINT_NAMES:
            val = shown.get(name)
            y += 40
            text = f"{name:9s} {'--':>6s}" if val is None else f"{name:9s} {val:6.1f} deg"
            cv2.putText(frame, text, (20, y), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2)
        return frame

    def _emit_frame(self, frame: np.ndarray, signal) -> None:
        """Convert BGR OpenCV image to a detached PySide6 QImage."""
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        h, w, ch = rgb.shape
        signal.emit(QImage(rgb.data, w, h, ch * w, QImage.Format_RGB888).copy())
