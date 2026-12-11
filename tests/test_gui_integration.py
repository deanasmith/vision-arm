import json
import os
import subprocess
import sys
import tempfile
import time
import types
import unittest
from pathlib import Path

import numpy as np

from angle_sender import AngleSender, JOINT_IDS, JOINT_TO_NAME, NAME_TO_JOINT
from arm.motion import JointMotionSmoother
from arm.protocol import Joint, angle_to_ccr, encode_joint_command
from arm.uart import ArmUart, AsyncArmUart
from stereo.geometry import parallel_camera_calibration, project_points, rig_frame_from_calibration
from stereo.pipeline import StereoPipeline
from stereo.tracker import (
    LEFT_ELBOW,
    LEFT_HIP,
    LEFT_INDEX,
    LEFT_PINKY,
    LEFT_SHOULDER,
    LEFT_THUMB,
    LEFT_WRIST,
    RIGHT_ELBOW,
    RIGHT_HIP,
    RIGHT_INDEX,
    RIGHT_PINKY,
    RIGHT_SHOULDER,
    RIGHT_THUMB,
    RIGHT_WRIST,
)
from stereo.viewer3d import CAM_H, CAM_W, DashboardState, VIEW3D_H, VIEW3D_W


class _FakeSerial:
    def __init__(self, *, auto_ack: bool = False) -> None:
        self.written = bytearray()
        self._rx = bytearray()
        self.is_open = True
        self.closed = False
        self.timeout = 0.01
        self.port = "/dev/cu.fake-usbserial"
        self._auto_ack = auto_ack

    def write(self, data: bytes) -> int:
        raw = bytes(data)
        self.written.extend(raw)
        if self._auto_ack and len(raw) == 3:
            joint_id = raw[0]
            ccr = (raw[1] << 8) | raw[2]
            self._rx.extend(f"Joint ID is '{joint_id}'\nSetting CCR to '{ccr}'\n".encode("ascii"))
        return len(raw)

    @property
    def in_waiting(self) -> int:
        return len(self._rx)

    def read(self, size: int = 1) -> bytes:
        if size <= 0 or not self._rx:
            return b""
        chunk = bytes(self._rx[:size])
        del self._rx[:size]
        return chunk

    def reset_input_buffer(self) -> None:
        self._rx.clear()

    def close(self) -> None:
        self.is_open = False
        self.closed = True


class _StubPoseModel:
    """Deterministic MediaPipe Pose stand-in driven by synthetic pixel/world landmarks."""

    def __init__(self, pixels: dict[int, tuple[float, float, float]], w: int, h: int) -> None:
        self._pixels = pixels
        self._w = float(w)
        self._h = float(h)
        self.closed = False

    def process(self, _rgb):
        lms = []
        for idx in range(33):
            if idx in self._pixels:
                x, y, vis = self._pixels[idx]
                lms.append(types.SimpleNamespace(x=x / self._w, y=y / self._h, z=0.0, visibility=vis))
            else:
                lms.append(types.SimpleNamespace(x=0.0, y=0.0, z=0.0, visibility=0.0))
        return types.SimpleNamespace(
            pose_landmarks=types.SimpleNamespace(landmark=lms),
            pose_world_landmarks=None,
        )

    def close(self) -> None:
        self.closed = True


class _StubHandsModel:
    """Deterministic MediaPipe Hands stand-in returning an open right hand in the ROI."""

    def __init__(self, *, open_hand: bool = True, handedness: str = "Right") -> None:
        self._open_hand = open_hand
        self._handedness = handedness
        self.closed = False

    def process(self, _rgb):
        # 21 synthetic hand landmarks in world coordinates (meters) & normalized ROI image coords.
        pts = np.zeros((21, 3), dtype=np.float64)
        # Palm: wrist at origin, fingers extending upward (-Y), index on +X, pinky on -X.
        pts[0] = [0.0, 0.0, 0.0]
        pts[1] = [0.03, -0.02, 0.0]
        pts[2] = [0.05, -0.05, 0.0]
        pts[3] = [0.07, -0.08, 0.0]
        pts[4] = [0.09, -0.10, 0.0] if self._open_hand else [0.02, -0.06, 0.0]
        for base, x_off in ((5, 0.03), (9, 0.01), (13, -0.01), (17, -0.03)):
            pts[base] = [x_off, -0.08, 0.0]
            if self._open_hand:
                pts[base + 1] = [x_off, -0.11, 0.0]
                pts[base + 2] = [x_off, -0.14, 0.0]
                pts[base + 3] = [x_off, -0.17, 0.0]
            else:
                pts[base + 1] = [x_off, -0.09, -0.02]
                pts[base + 2] = [x_off, -0.06, -0.03]
                pts[base + 3] = [x_off, -0.04, -0.02]

        img_lms = [
            types.SimpleNamespace(x=0.5 + float(p[0]) * 2.0, y=0.6 + float(p[1]) * 2.0, z=float(p[2]))
            for p in pts
        ]
        world_lms = [
            types.SimpleNamespace(x=float(p[0]), y=float(p[1]), z=float(p[2]))
            for p in pts
        ]
        cls = types.SimpleNamespace(label=self._handedness, score=0.98)
        return types.SimpleNamespace(
            multi_hand_landmarks=[types.SimpleNamespace(landmark=img_lms)],
            multi_hand_world_landmarks=[types.SimpleNamespace(landmark=world_lms)],
            multi_handedness=[types.SimpleNamespace(classification=[cls])],
        )

    def close(self) -> None:
        self.closed = True


class AngleSenderProtocolTests(unittest.TestCase):
    def test_angle_to_ccr_matches_stm32_protocol(self):
        for angle in (-10.0, 0.0, 9.0, 45.0, 90.0, 135.0, 180.0, 250.0):
            self.assertEqual(AngleSender.angle_to_ccr(angle), angle_to_ccr(angle))
        self.assertEqual(AngleSender.angle_to_ccr(0.0), 8000)
        self.assertEqual(AngleSender.angle_to_ccr(180.0), 1600)

    def test_joint_id_maps_swap_wrist_and_elbow_while_preserving_names(self):
        self.assertEqual(
            JOINT_IDS,
            {"hip": 0, "hand": 1, "wrist": 2, "elbow": 3, "shoulder": 4},
        )
        self.assertEqual(NAME_TO_JOINT["elbow"], Joint.ELBOW)
        self.assertEqual(NAME_TO_JOINT["wrist"], Joint.WRIST)
        self.assertEqual(JOINT_TO_NAME[Joint.ELBOW], "elbow")
        self.assertEqual(JOINT_TO_NAME[Joint.WRIST], "wrist")

    def test_send_joint_writes_exact_stm32_frame_and_confirms_ack(self):
        fake = _FakeSerial(auto_ack=True)
        sender = AngleSender(debug=False, serial_port=fake)
        try:
            ok = sender.send_joint("shoulder", 0.0)
            self.assertTrue(ok)
            ok2 = sender.send_joint("elbow", 180.0)
            self.assertTrue(ok2)
            ok3 = sender.send_joint("wrist", 90.0)
            self.assertTrue(ok3)
            self.assertEqual(
                bytes(fake.written),
                bytes((0x04, 0x1F, 0x40, 0x03, 0x06, 0x40, 0x02, 0x12, 0xC0)),
            )
            self.assertEqual(
                bytes(fake.written),
                encode_joint_command(Joint.SHOULDER, 0.0)
                + encode_joint_command(Joint.ELBOW, 180.0)
                + encode_joint_command(Joint.WRIST, 90.0),
            )
            self.assertEqual(sender.stats["ok"], 3)
            self.assertEqual(sender.stats["mismatch"], 0)
            self.assertEqual(sender.stats["no_reply"], 0)
        finally:
            sender.close()
        self.assertTrue(fake.closed)


class StereoPipelineTests(unittest.TestCase):
    def setUp(self):
        self.w, self.h = 1280, 720
        self.calib = parallel_camera_calibration((self.w, self.h), (self.w, self.h), baseline_m=0.36)
        self.rig = rig_frame_from_calibration(self.calib)

    def _project(self, pts_rig: dict[int, np.ndarray], camera: int) -> dict[int, tuple[float, float, float]]:
        out = {}
        for idx, pt_rig in pts_rig.items():
            pt_cam1 = self.rig.to_cam1(pt_rig)
            xy = project_points(self.calib, pt_cam1.reshape(1, 3), camera)[0]
            out[idx] = (float(xy[0]), float(xy[1]), 0.98)
        return out

    def test_pipeline_computes_five_uart_angles_and_renders_panels(self):
        pts_rig = {
            LEFT_SHOULDER: np.array([0.18, -0.10, 1.50]),
            RIGHT_SHOULDER: np.array([-0.18, -0.10, 1.50]),
            LEFT_HIP: np.array([0.14, 0.35, 1.50]),
            RIGHT_HIP: np.array([-0.14, 0.35, 1.50]),
            RIGHT_ELBOW: np.array([-0.18, -0.10, 1.20]),
            RIGHT_WRIST: np.array([-0.18, -0.35, 1.20]),
            RIGHT_INDEX: np.array([-0.18, -0.45, 1.20]),
            RIGHT_PINKY: np.array([-0.14, -0.44, 1.20]),
            RIGHT_THUMB: np.array([-0.25, -0.41, 1.20]),
            LEFT_ELBOW: np.array([0.22, 0.20, 1.50]),
            LEFT_WRIST: np.array([0.22, 0.45, 1.50]),
        }
        pose0 = _StubPoseModel(self._project(pts_rig, 1), self.w, self.h)
        pose1 = _StubPoseModel(self._project(pts_rig, 2), self.w, self.h)
        hand0, hand1 = _StubHandsModel(), _StubHandsModel()

        frame_l = np.zeros((self.h, self.w, 3), dtype=np.uint8)
        frame_r = np.zeros((self.h, self.w, 3), dtype=np.uint8)

        with StereoPipeline(
            self.calib,
            arm="right",
            pose_models=(pose0, pose1),
            hand_models=(hand0, hand1),
        ) as pipeline:
            step = pipeline.process_frames(frame_l, frame_r, timestamp=0.1, use_filter=False)
            self.assertEqual(step.tracking_mode, "STEREO")
            self.assertEqual(
                set(step.uart_angles.keys()),
                {Joint.HIP, Joint.HAND, Joint.ELBOW, Joint.WRIST, Joint.SHOULDER},
            )
            self.assertAlmostEqual(step.uart_angles[Joint.HIP], 90.0, delta=2.0)
            self.assertAlmostEqual(step.uart_angles[Joint.SHOULDER], 90.0, delta=2.0)
            self.assertAlmostEqual(step.uart_angles[Joint.ELBOW], 90.0, delta=2.0)

            neutral = pipeline.zero_torso_yaw()
            self.assertIsNotNone(neutral)

            left_tile, right_tile = pipeline.render_camera_panels(frame_l, frame_r, step)
            self.assertEqual(left_tile.shape, (CAM_H, CAM_W, 3))
            self.assertEqual(right_tile.shape, (CAM_H, CAM_W, 3))

            view3d = pipeline.render_3d_panel(step, DashboardState(arm="right"), fps=30.0)
            self.assertEqual(view3d.shape, (VIEW3D_H, VIEW3D_W, 3))

        self.assertTrue(pose0.closed and pose1.closed and hand0.closed and hand1.closed)

    def test_pipeline_draw_overlay_does_not_flicker_when_3d_locked_joint_dips_below_045(self):
        pts_rig = {
            LEFT_SHOULDER: np.array([0.18, -0.10, 1.50]),
            RIGHT_SHOULDER: np.array([-0.18, -0.10, 1.50]),
            RIGHT_ELBOW: np.array([-0.18, -0.10, 1.20]),
            RIGHT_WRIST: np.array([-0.18, -0.35, 1.20]),
        }
        p0 = self._project(pts_rig, 1)
        p1 = self._project(pts_rig, 2)
        # Simulate elbow visibility dipping below 0.45 in cam1 while still locked in 3D stereo.
        p1[RIGHT_ELBOW] = (p1[RIGHT_ELBOW][0], p1[RIGHT_ELBOW][1], 0.36)
        pose0 = _StubPoseModel(p0, self.w, self.h)
        pose1 = _StubPoseModel(p1, self.w, self.h)
        frame_l = np.zeros((self.h, self.w, 3), dtype=np.uint8)
        frame_r = np.zeros((self.h, self.w, 3), dtype=np.uint8)

        with StereoPipeline(
            self.calib,
            arm="right",
            pose_models=(pose0, pose1),
            hand_models=(_StubHandsModel(), _StubHandsModel()),
        ) as pipeline:
            step = pipeline.process_frames(frame_l, frame_r, timestamp=0.1, use_filter=False)
            self.assertIn(RIGHT_ELBOW, step.stereo.joints)
            self.assertIn(RIGHT_ELBOW, step.xy0_draw)
            self.assertIn(RIGHT_ELBOW, step.xy1_draw)


class VisionWorkerAndPlaybackTests(unittest.TestCase):
    def test_vision_worker_live_uart_and_recording(self):
        from vision_worker import VisionWorker

        fake = _FakeSerial(auto_ack=True)

        def make_uart(port, baud, **kwargs):
            link = ArmUart(port=fake.port, baud=baud, timeout=0.01, serial_port=fake)
            smoother = JointMotionSmoother(speed_scale=kwargs.get("speed_scale", 1.0)) if kwargs.get("smooth") else None
            return AsyncArmUart(link, deadband_deg=kwargs.get("deadband_deg", 1.5), smoother=smoother)

        worker = VisionWorker(mode="stereo", arm="right", uart_factory=make_uart)

        # Toggle LIVE on -> opens AsyncArmUart and schedules auto-zero hip.
        self.assertTrue(worker.live_streaming(True))
        self.assertIsNotNone(worker.sender)

        worker.start_recording()
        sample = {
            Joint.HIP: 90.0,
            Joint.HAND: 120.0,
            Joint.ELBOW: 60.0,
            Joint.WRIST: 95.0,
            Joint.SHOULDER: 45.0,
        }
        worker._apply_uart_angles(sample, timestamp_iso="2026-12-08T00:00:00")
        worker.stop_recording()

        # Wait briefly for AsyncArmUart background thread to transmit the 5 joints.
        deadline = time.monotonic() + 1.0
        while worker.sender.sent_packets < 5 and time.monotonic() < deadline:
            time.sleep(0.01)
        self.assertGreaterEqual(worker.sender.sent_packets, 5)

        # Toggle LIVE off -> releases serial port cleanly.
        self.assertFalse(worker.live_streaming(False))
        self.assertIsNone(worker.sender)
        self.assertTrue(fake.closed)

        # Verify live UART transmitted logical elbow on wire ID 3 and logical wrist on wire ID 2.
        frames = [
            (fake.written[i], (fake.written[i + 1] << 8) | fake.written[i + 2])
            for i in range(0, len(fake.written), 3)
        ]
        wire_by_id = dict(frames)
        self.assertEqual(wire_by_id[3], angle_to_ccr(60.0))
        self.assertEqual(wire_by_id[2], angle_to_ccr(95.0))

        # Saved JSON contains all 5 joints in the expected PlaybackWorker schema with logical names.
        with tempfile.TemporaryDirectory() as tmp:
            out_path = os.path.join(tmp, "recorded.json")
            self.assertTrue(worker.save_data(out_path))
            with open(out_path, "r", encoding="utf-8") as f:
                saved = json.load(f)
            self.assertEqual(len(saved), 1)
            for key in ("time", "hip", "hand", "elbow", "wrist", "shoulder"):
                self.assertIn(key, saved[0])
            self.assertAlmostEqual(saved[0]["shoulder"], 45.0, places=2)
            self.assertAlmostEqual(saved[0]["elbow"], 60.0, places=2)
            self.assertAlmostEqual(saved[0]["wrist"], 95.0, places=2)

    def test_vision_worker_no_uart_refuses_live(self):
        from vision_worker import VisionWorker

        worker = VisionWorker(mode="stereo", no_uart=True)
        self.assertFalse(worker.live_streaming(True))
        self.assertIsNone(worker.sender)

    def test_playback_worker_skips_missing_joints_and_uses_stm32_ccr(self):
        from gui_main import PlaybackWorker

        fake = _FakeSerial(auto_ack=True)

        def make_sender(port=None, baudrate=115200, debug=False):
            return AngleSender(port=port, baudrate=baudrate, debug=debug, serial_port=fake)

        with tempfile.TemporaryDirectory() as tmp:
            motion_path = os.path.join(tmp, "legacy.json")
            # Partial legacy recording: only shoulder and elbow present (no hip/hand/wrist).
            with open(motion_path, "w", encoding="utf-8") as f:
                json.dump(
                    [
                        {"time": "2026-12-08T00:00:00.000000", "shoulder": 0.0, "elbow": 180.0},
                        {"time": "2026-12-08T00:00:00.010000", "shoulder": 90.0, "elbow": 180.0},
                    ],
                    f,
                )

            player = PlaybackWorker(motion_path, sender_factory=make_sender)
            player.run()

        expected = (
            encode_joint_command(Joint.SHOULDER, 0.0)
            + encode_joint_command(Joint.ELBOW, 180.0)
            + encode_joint_command(Joint.SHOULDER, 90.0)
        )
        self.assertEqual(bytes(fake.written), expected)
        self.assertTrue(fake.closed)

    def test_playback_worker_swaps_wrist_and_elbow_wire_ids(self):
        from gui_main import PlaybackWorker

        fake = _FakeSerial(auto_ack=True)

        def make_sender(port=None, baudrate=115200, debug=False):
            return AngleSender(port=port, baudrate=baudrate, debug=debug, serial_port=fake)

        with tempfile.TemporaryDirectory() as tmp:
            motion_path = os.path.join(tmp, "elbow_wrist.json")
            with open(motion_path, "w", encoding="utf-8") as f:
                json.dump(
                    [{"time": "2026-12-08T00:00:00.000000", "elbow": 60.0, "wrist": 135.0}],
                    f,
                )

            player = PlaybackWorker(motion_path, sender_factory=make_sender)
            player.run()

        frames = [
            (fake.written[i], (fake.written[i + 1] << 8) | fake.written[i + 2])
            for i in range(0, len(fake.written), 3)
        ]
        self.assertEqual(
            dict(frames),
            {
                3: angle_to_ccr(60.0),   # logical elbow -> wire ID 3
                2: angle_to_ccr(135.0),  # logical wrist -> wire ID 2
            },
        )
        self.assertTrue(fake.closed)

    def test_playback_worker_skips_immediately_when_no_uart_connected(self):
        from gui_main import PlaybackWorker

        class _DisconnectedSender:
            is_connected = False

            def __init__(self, **_kwargs):
                self.closed = False

            def close(self):
                self.closed = True

        messages = []
        with tempfile.TemporaryDirectory() as tmp:
            motion_path = os.path.join(tmp, "long_motion.json")
            with open(motion_path, "w", encoding="utf-8") as f:
                json.dump(
                    [
                        {"time": "2026-12-08T00:00:00.000000", "shoulder": 10.0},
                        {"time": "2026-12-08T00:00:10.000000", "shoulder": 90.0},
                    ],
                    f,
                )
            player = PlaybackWorker(motion_path, sender_factory=_DisconnectedSender)
            player.finished_signal.connect(messages.append)
            t0 = time.monotonic()
            player.run()
            elapsed = time.monotonic() - t0

        self.assertLess(elapsed, 0.5)
        self.assertEqual(len(messages), 1)
        self.assertIn("Playback skipped", messages[0])
        self.assertNotIn("PASS", messages[0])

    def test_playback_worker_stop_interrupts_long_sleep_promptly(self):
        import threading
        from PySide6.QtCore import Qt
        from gui_main import PlaybackWorker

        fake = _FakeSerial(auto_ack=True)

        def make_sender(port=None, baudrate=115200, debug=False):
            return AngleSender(port=port, baudrate=baudrate, debug=debug, serial_port=fake)

        messages = []
        with tempfile.TemporaryDirectory() as tmp:
            motion_path = os.path.join(tmp, "slow_gap.json")
            with open(motion_path, "w", encoding="utf-8") as f:
                json.dump(
                    [
                        {"time": "2026-12-08T00:00:00.000000", "shoulder": 10.0},
                        {"time": "2026-12-08T00:00:05.000000", "shoulder": 90.0},
                    ],
                    f,
                )
            player = PlaybackWorker(motion_path, sender_factory=make_sender)
            player.finished_signal.connect(messages.append, Qt.DirectConnection)
            t = threading.Thread(target=player.run, daemon=True)
            t0 = time.monotonic()
            t.start()
            time.sleep(0.15)
            player.stop()
            t.join(timeout=1.0)
            elapsed = time.monotonic() - t0

        self.assertFalse(t.is_alive())
        self.assertLess(elapsed, 1.0)
        self.assertTrue(any("PLAYBACK STOPPED" in m for m in messages), messages)

    def test_gui_arg_parser_and_main_dispatch(self):
        from gui_main import build_arg_parser

        args = build_arg_parser().parse_args([])
        self.assertEqual(args.mode, "stereo")
        self.assertEqual(args.view, "split")
        self.assertFalse(args.fullscreen)
        self.assertEqual(args.arm, "right")
        self.assertIsNone(args.port)
        self.assertEqual(args.baud, 115200)
        self.assertFalse(args.no_uart)
        self.assertFalse(args.no_uart_smooth)

        args_fs = build_arg_parser().parse_args(["--view", "3d", "--fullscreen"])
        self.assertEqual(args_fs.view, "3d")
        self.assertTrue(args_fs.fullscreen)

        repo_root = Path(__file__).resolve().parents[1]
        proc = subprocess.run(
            [sys.executable, str(repo_root / "main.py"), "gui", "--help"],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertIn("--mode", proc.stdout)
        self.assertIn("--view", proc.stdout)
        self.assertIn("--fullscreen", proc.stdout)
        self.assertIn("--arm", proc.stdout)
        self.assertIn("--port", proc.stdout)

    def test_gui_window_instantiates_offscreen_and_exercises_all_controls(self):
        repo_root = Path(__file__).resolve().parents[1]
        code = (
            "import os, tempfile\n"
            "from PySide6.QtGui import QFontDatabase, QPixmap\n"
            "from PySide6.QtWidgets import QApplication\n"
            "from gui_main import VisionControlPanel, _asset\n"
            "app = QApplication([])\n"
            "font_id = QFontDatabase.addApplicationFont(_asset('Doto-Regular.ttf'))\n"
            "assert font_id != -1, 'Doto-Regular.ttf failed to load'\n"
            "for png in ('Idle.png', 'Recording.png', 'Replaying.png', 'Saving.png', 'recordB.png', 'saveB.png'):\n"
            "    assert not QPixmap(_asset(png)).isNull(), f'{png} failed to load'\n"
            "win = VisionControlPanel(start_worker=False, no_uart=True, worker_kwargs={'no_uart': True})\n"
            "win.show()\n"
            "app.processEvents()\n"
            "# Resizable & full-screenable (not fixed-size)\n"
            "assert win.maximumWidth() > 2000 and win.maximumHeight() > 2000\n"
            "# Default split view shows BOTH cameras and 3D visualization simultaneously\n"
            "assert win.view_mode == 'split'\n"
            "assert win.cameras_container.isVisible() and win.view3d_label.isVisible()\n"
            "assert win.worker._show_cameras and win.worker._show_3d\n"
            "# Switch top tabs: Cameras only -> 3D only -> Split\n"
            "win.btn_view_cameras.click()\n"
            "assert win.view_mode == 'cameras' and win.cameras_container.isVisible() and not win.view3d_label.isVisible()\n"
            "assert win.worker._show_cameras and not win.worker._show_3d\n"
            "assert not win.btn_preset_top.isEnabled()\n"
            "win.btn_view_3d.click()\n"
            "assert win.view_mode == '3d' and not win.cameras_container.isVisible() and win.view3d_label.isVisible()\n"
            "assert not win.worker._show_cameras and win.worker._show_3d\n"
            "assert win.btn_preset_top.isEnabled()\n"
            "win.btn_view_split.click()\n"
            "assert win.view_mode == 'split' and win.cameras_container.isVisible() and win.view3d_label.isVisible()\n"
            "# 3D orbit controls, presets, debug overlay, and image slots\n"
            "win.btn_preset_top.click()\n"
            "assert win.worker._orbit.preset_name == 'Top'\n"
            "win.view3d_label.orbit_drag.emit(20.0, -10.0)\n"
            "assert win.worker._orbit.preset_name == 'Orbit'\n"
            "d0 = win.worker._orbit.distance\n"
            "win.view3d_label.zoom_scroll.emit(0.90)\n"
            "assert win.worker._orbit.distance < d0\n"
            "win.view3d_label.reset_view.emit()\n"
            "assert win.worker._orbit.preset_name == '3/4'\n"
            "win.btn_debug_overlay.click()\n"
            "assert win.worker._debug_overlay\n"
            "from PySide6.QtGui import QImage\n"
            "img = QImage(320, 180, QImage.Format_RGB888)\n"
            "img.fill(0)\n"
            "win.update_left_image(img)\n"
            "win.update_right_image(img)\n"
            "win.update_view3d_image(img)\n"
            "win.toggle_fullscreen()\n"
            "app.processEvents()\n"
            "win.toggle_fullscreen()\n"
            "app.processEvents()\n"
            "win.update_telemetry({\n"
            "    'angles': {'hip': 90.0, 'shoulder': 45.0, 'elbow': 60.0, 'wrist': 110.0, 'hand': 180.0},\n"
            "    'fps': 24.5, 'mode': 'STEREO', 'arm': 'right', 'uart': 'OFF', 'hip_zeroed': True,\n"
            "})\n"
            "text = win.telemetry_label.text()\n"
            "assert 'HIP  90' in text and 'SHD  45' in text and 'STEREO (R)' in text, text\n"
            "win.live_mode(True)\n"
            "assert not win.btn_live.isChecked()\n"
            "from PySide6.QtGui import QKeySequence\n"
            "assert win._live_shortcut.key() == QKeySequence('U')\n"
            "win.status_message_label.setText('')\n"
            "win._live_shortcut.activated.emit()\n"
            "assert 'disabled' in win.status_message_label.text().lower()\n"
            "win.btn_zero_hip.click()\n"
            "assert win.worker._zero_hip_requested\n"
            "win.start_recording()\n"
            "assert not win.btn_start.isEnabled() and win.btn_stop.isEnabled()\n"
            "with tempfile.TemporaryDirectory() as tmp:\n"
            "    p = os.path.join(tmp, 'wave.json')\n"
            "    with open(p, 'w') as f: f.write('[{\"shoulder\": 45.0}]')\n"
            "    win.add_motion_button(p)\n"
            "    item = win.library_list.item(win.library_list.count() - 1)\n"
            "    assert item.text() == 'wave'\n"
            "    win.play_motion_from_list(item)\n"
            "    assert 'disabled' in win.status_message_label.text().lower()\n"
            "    win.delete_motion(item)\n"
            "    assert not os.path.exists(p)\n"
            "win.close()\n"
        )
        env = dict(os.environ, QT_QPA_PLATFORM="offscreen")
        proc = subprocess.run(
            [sys.executable, "-c", code],
            cwd=str(repo_root),
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, f"stdout={proc.stdout}\nstderr={proc.stderr}")

    def test_vision_worker_qthread_stack_handles_openblas_and_stereo_tracker(self):
        # Regression test for macOS arm64 SIGBUS (512 KB default QThread stack overflowed by OpenBLAS dgetrf_parallel).
        repo_root = Path(__file__).resolve().parents[1]
        code = (
            "import numpy as np\n"
            "from vision_worker import VisionWorker\n"
            "from stereo.geometry import parallel_camera_calibration, project_points, rig_frame_from_calibration\n"
            "from stereo.tracker import StereoPoseTracker, LEFT_SHOULDER, RIGHT_SHOULDER, RIGHT_ELBOW, RIGHT_WRIST\n"
            "calib = parallel_camera_calibration((1280, 720), (1280, 720), baseline_m=0.36)\n"
            "rig = rig_frame_from_calibration(calib)\n"
            "pts_rig = {\n"
            "    LEFT_SHOULDER: np.array([0.18, -0.10, 1.50]),\n"
            "    RIGHT_SHOULDER: np.array([-0.18, -0.10, 1.50]),\n"
            "    RIGHT_ELBOW: np.array([-0.18, -0.10, 1.20]),\n"
            "    RIGHT_WRIST: np.array([-0.18, -0.35, 1.20]),\n"
            "}\n"
            "obs0 = {k: (*project_points(calib, rig.to_cam1(v).reshape(1, 3), 1)[0], 0.98) for k, v in pts_rig.items()}\n"
            "obs1 = {k: (*project_points(calib, rig.to_cam1(v).reshape(1, 3), 2)[0], 0.98) for k, v in pts_rig.items()}\n"
            "errors = []\n"
            "class _Worker(VisionWorker):\n"
            "    def run(self):\n"
            "        try:\n"
            "            tracker = StereoPoseTracker(calib)\n"
            "            for i in range(5):\n"
            "                res = tracker.process(obs0, obs1, timestamp=i * 0.05)\n"
            "                assert res.right_arm.elevation_deg is not None\n"
            "            _ = np.linalg.inv(np.eye(3))\n"
            "        except Exception as exc:\n"
            "            errors.append(exc)\n"
            "w = _Worker(no_uart=True)\n"
            "assert w.stackSize() >= 8 * 1024 * 1024\n"
            "w.start()\n"
            "w.wait()\n"
            "assert not errors, errors\n"
        )
        env = dict(os.environ, QT_QPA_PLATFORM="offscreen")
        proc = subprocess.run(
            [sys.executable, "-c", code],
            cwd=str(repo_root),
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, f"rc={proc.returncode} stdout={proc.stdout}\nstderr={proc.stderr}")


if __name__ == "__main__":
    unittest.main()
