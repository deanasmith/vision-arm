#!/usr/bin/env python3
"""Dual-camera 3D stereo pose tracker with interactive 3D orbit view and session logging."""

from __future__ import annotations

import argparse
import csv
import math
from pathlib import Path
import sys
import time

import cv2

from arm.motion import JointMotionSmoother
from arm.protocol import Joint
from arm.uart import DEFAULT_BAUD, ArmUart, AsyncArmUart, UartSelectionError, resolve_uart_port
from stereo.cameras import DualCameras
from stereo.config import StereoConfig
from stereo.geometry import StereoCalibration, parallel_camera_calibration
from stereo.pipeline import StereoPipeline, extract_pose as _extract_pose
from stereo.recorder import SessionRecorder
from stereo.viewer3d import DASH_H, DASH_W, DashboardState, compose_dashboard

WINDOW_NAME = "Stereo 3D Pose"

NO_ADAPTER_WARNING = (
    "UART disabled: No USB-UART adapter found. "
    "Looked for /dev/cu.usb* and /dev/cu.wchusbserial*. "
    "Plug in the adapter or pass --port. "
    "Stereo tracking will keep running."
)


def setup_uart(
    port: str | None,
    baud: int = DEFAULT_BAUD,
    *,
    no_uart: bool = False,
    deadband_deg: float = 1.5,
    smooth: bool = True,
    speed_scale: float = 1.0,
    platform: str | None = None,
    directory: str = "/dev",
) -> AsyncArmUart | None:
    """Open the background UART sender, or return None when UART should stay off."""
    if no_uart:
        return None
    try:
        chosen = resolve_uart_port(port, platform=platform, directory=directory)
    except UartSelectionError as exc:
        print(exc, file=sys.stderr)
        raise
    if chosen is None:
        print(NO_ADAPTER_WARNING, file=sys.stderr)
        return None
    try:
        link = ArmUart(chosen, baud)
    except (OSError, ValueError) as exc:
        print(
            f"UART disabled: could not open {chosen} ({exc}). "
            "Pass --port to select the adapter. Stereo tracking will keep running.",
            file=sys.stderr,
        )
        return None
    smoother = JointMotionSmoother(speed_scale=speed_scale) if smooth else None
    mode_tag = f"smoothed x{speed_scale:.2g}" if smooth else "raw"
    print(
        f"UART connected: {chosen} @ {baud} 8N1 ({mode_tag}, all 5 joints: "
        f"HIP={int(Joint.HIP)}, HAND={int(Joint.HAND)}, ELBOW={int(Joint.ELBOW)}, "
        f"WRIST={int(Joint.WRIST)}, SHOULDER={int(Joint.SHOULDER)}) — press U to start sending",
        file=sys.stderr,
    )
    return AsyncArmUart(link, deadband_deg=deadband_deg, smoother=smoother)


def reconnect_uart_live(
    current: AsyncArmUart | None,
    port: str | None,
    baud: int = DEFAULT_BAUD,
    *,
    deadband_deg: float = 1.5,
    smooth: bool = True,
    speed_scale: float = 1.0,
    platform: str | None = None,
    directory: str = "/dev",
) -> AsyncArmUart | None:
    """Close any previous UART link and attempt a fresh connection while tracking runs."""
    if current is not None:
        current.close()
    try:
        return setup_uart(
            port,
            baud,
            no_uart=False,
            deadband_deg=deadband_deg,
            smooth=smooth,
            speed_scale=speed_scale,
            platform=platform,
            directory=directory,
        )
    except UartSelectionError:
        return None


def load_or_guess_calibration(config: StereoConfig, assume_parallel: bool, sizes) -> StereoCalibration:
    path = Path(config.calibration_path)
    if path.exists():
        return StereoCalibration.load(path)
    if assume_parallel:
        print("No calibration file found; using parallel-camera approximation", file=sys.stderr)
        return parallel_camera_calibration(sizes[0], sizes[1], config.baseline_m)
    raise FileNotFoundError(
        f"Missing {path}. Run `uv run python main.py calibrate` to capture stereo pairs."
    )


def _fmt(val: float | None, spec: str = ".1f") -> str:
    if val is None or not math.isfinite(val):
        return ""
    return format(val, spec)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Interactive stereo 3D pose tracker")
    StereoConfig.add_args(parser)
    parser.add_argument(
        "--assume-parallel",
        action="store_true",
        help="Skip Charuco calibration and assume parallel cameras separated by --baseline",
    )
    parser.add_argument(
        "--model-complexity",
        type=int,
        choices=(0, 1, 2),
        default=2,
        help="MediaPipe Pose complexity (2=most accurate, 1=faster)",
    )
    parser.add_argument(
        "--no-record",
        action="store_true",
        help="Disable saving raw dual-camera session logs under logs/",
    )
    parser.add_argument(
        "--port",
        default=None,
        help=(
            "Serial device wired to STM32 USART3. "
            "Default: the only /dev/cu.usb* or /dev/cu.wchusbserial* adapter on macOS "
            "(UART stays off when none are listed), "
            "or the only /dev/ttyUSB* device on Linux (/dev/ttyUSB0 when none are listed)."
        ),
    )
    parser.add_argument(
        "--baud",
        type=int,
        default=DEFAULT_BAUD,
        help=f"UART baud rate, 8N1 (default: {DEFAULT_BAUD}, matching the firmware)",
    )
    parser.add_argument(
        "--no-uart",
        action="store_true",
        help="Disable UART output even when a USB-UART adapter is connected",
    )
    parser.add_argument(
        "--arm",
        choices=("right", "left"),
        default="right",
        help="Which arm to highlight, log, and transmit over UART (default: right)",
    )
    parser.add_argument(
        "--uart-deadband",
        type=float,
        default=1.5,
        help="Minimum joint angle change in degrees before transmitting a new UART frame (default: 1.5)",
    )
    parser.add_argument(
        "--uart-speed",
        type=float,
        default=1.0,
        help="Multiplier for UART motion smoother speed/acceleration limits (default: 1.0; e.g. 0.7 gentler, 1.4 snappier)",
    )
    parser.add_argument(
        "--hip-gain",
        type=float,
        default=1.0,
        help="Scale factor for torso-twist to Joint.HIP angle (default: 1.0 = 1:1, +-90 deg -> 0..180)",
    )
    parser.add_argument(
        "--flip-hip",
        action="store_true",
        help="Invert torso-twist direction sent on Joint.HIP",
    )
    parser.add_argument(
        "--flip-wrist",
        action="store_true",
        help="Invert wrist-roll direction sent on Joint.WRIST",
    )
    parser.add_argument(
        "--no-uart-smooth",
        action="store_true",
        help="Disable velocity/acceleration-limited UART motion smoothing and send raw angles directly",
    )
    args = parser.parse_args(argv)
    config = StereoConfig.from_args(args)

    try:
        uart = setup_uart(
            args.port,
            args.baud,
            no_uart=args.no_uart,
            deadband_deg=args.uart_deadband,
            smooth=not args.no_uart_smooth,
            speed_scale=args.uart_speed,
        )
    except UartSelectionError:
        return 1

    calib_path = Path(config.calibration_path)
    req_w, req_h = None, None
    preloaded_calib: StereoCalibration | None = None
    if calib_path.exists():
        preloaded_calib = StereoCalibration.load(calib_path)
        req_w, req_h = preloaded_calib.image_size1

    try:
        with DualCameras(
            config.left_camera,
            config.right_camera,
            width=req_w,
            height=req_h,
            threaded=True,
        ) as cams:
            sizes = cams.image_sizes()
            if preloaded_calib is not None:
                calib = preloaded_calib
                if sizes[0] != calib.image_size1 or sizes[1] != calib.image_size2:
                    print(
                        f"Warning: camera sizes {sizes} differ from calibration "
                        f"{(calib.image_size1, calib.image_size2)}",
                        file=sys.stderr,
                    )
            else:
                try:
                    calib = load_or_guess_calibration(config, args.assume_parallel, sizes)
                except FileNotFoundError as exc:
                    print(exc, file=sys.stderr)
                    return 1

            state = DashboardState(arm=args.arm)
            hip_zeroed = False
            recorder = None if args.no_record else SessionRecorder(calib, log_dir="logs")
            log_label = f"REC {recorder.path.name}" if recorder is not None else ""

            cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_NORMAL)
            cv2.resizeWindow(WINDOW_NAME, DASH_W, DASH_H)
            cv2.setMouseCallback(WINDOW_NAME, state.handle_mouse)

            log_path = Path("/tmp/joint_motion.csv")
            log_file = log_path.open("w", newline="")
            log = csv.writer(log_file)
            log.writerow(
                [
                    "t",
                    "l_upper_cm",
                    "l_forearm_cm",
                    "l_hip_yaw",
                    "l_sh_elev",
                    "l_sh_fwd",
                    "l_sh_side",
                    "l_elbow_int",
                    "l_elbow_bend",
                    "l_wrist",
                    "l_hand",
                    "l_sh_x",
                    "l_sh_y",
                    "l_sh_z",
                    "l_el_x",
                    "l_el_y",
                    "l_el_z",
                    "l_wr_x",
                    "l_wr_y",
                    "l_wr_z",
                    "l_el_src",
                    "l_wr_src",
                    "ray_gap_mm",
                    "reproj_px",
                    "sampson_px",
                    "hypothesis",
                    "hip_src",
                    "hand_src",
                ]
            )

            started = time.perf_counter()
            fps = 0.0
            last_frame_t = started

            with StereoPipeline(
                calib,
                config,
                arm=args.arm,
                model_complexity=args.model_complexity,
                hip_gain=args.hip_gain,
                flip_hip=args.flip_hip,
                flip_wrist=args.flip_wrist,
            ) as pipeline:
                try:
                    while True:
                        frame_l, frame_r, skew_ms = cams.read_synced()
                        if frame_l is None or frame_r is None:
                            print("Failed to read from one or both cameras", file=sys.stderr)
                            return 1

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
                            use_filter=state.use_filter,
                        )
                        stereo = step.stereo
                        hand_metrics = step.hand_metrics
                        active_arm = step.active_arm
                        sh = stereo.joints.get(pipeline.arm_sh)
                        el = stereo.joints.get(pipeline.arm_el)
                        wr = stereo.joints.get(pipeline.arm_wr)

                        if uart is not None and not uart.active:
                            uart.close()
                            uart = None
                            state.uart_enabled = False

                        if uart is not None and uart.active and state.uart_enabled:
                            uart.submit(step.uart_angles)

                        if recorder is not None:
                            recorder.append(
                                t_rel, skew_ms, step.xyv0, step.xyv1, step.world0, step.world1, stereo
                            )

                        log.writerow(
                            [
                                f"{t_rel:.3f}",
                                _fmt(active_arm.upper_arm_cm, ".2f"),
                                _fmt(active_arm.forearm_cm, ".2f"),
                                _fmt(active_arm.hip_yaw_deg, ".1f"),
                                _fmt(active_arm.elevation_deg, ".1f"),
                                _fmt(active_arm.forward_pitch_deg, ".1f"),
                                _fmt(active_arm.side_abduction_deg, ".1f"),
                                _fmt(active_arm.elbow_interior_deg, ".1f"),
                                _fmt(active_arm.elbow_flexion_deg, ".1f"),
                                _fmt(active_arm.wrist_angle_deg, ".1f"),
                                _fmt(active_arm.hand_open_deg, ".1f"),
                                _fmt(None if sh is None else float(sh.xyz_rig[0]), ".3f"),
                                _fmt(None if sh is None else float(sh.xyz_rig[1]), ".3f"),
                                _fmt(None if sh is None else float(sh.xyz_rig[2]), ".3f"),
                                _fmt(None if el is None else float(el.xyz_rig[0]), ".3f"),
                                _fmt(None if el is None else float(el.xyz_rig[1]), ".3f"),
                                _fmt(None if el is None else float(el.xyz_rig[2]), ".3f"),
                                _fmt(None if wr is None else float(wr.xyz_rig[0]), ".3f"),
                                _fmt(None if wr is None else float(wr.xyz_rig[1]), ".3f"),
                                _fmt(None if wr is None else float(wr.xyz_rig[2]), ".3f"),
                                "" if el is None else el.source,
                                "" if wr is None else wr.source,
                                _fmt(stereo.median_ray_gap_mm, ".2f"),
                                _fmt(stereo.median_reproj_px, ".2f"),
                                _fmt(stereo.median_sampson_px, ".2f"),
                                stereo.hypothesis,
                                stereo.torso_yaw_source,
                                hand_metrics.source,
                            ]
                        )
                        log_file.flush()

                        if uart is None or not uart.active:
                            uart_label = "UART off (I: connect)"
                        elif not state.uart_enabled:
                            uart_label = f"UART READY {Path(uart.port).name}"
                        else:
                            uart_label = f"UART TX {Path(uart.port).name}"

                        dashboard = compose_dashboard(
                            frame_l,
                            frame_r,
                            step.xy0_draw,
                            step.xy1_draw,
                            stereo,
                            calib,
                            pipeline.rig,
                            state,
                            fps=fps,
                            hand_metrics=hand_metrics,
                            log_label=log_label,
                            uart_label=uart_label,
                        )
                        cv2.imshow(WINDOW_NAME, dashboard)

                        key = cv2.waitKey(1) & 0xFF
                        if key != 255:
                            prev_uart_enabled = state.uart_enabled
                            if state.handle_key(key):
                                break
                            if state.uart_connect_requested:
                                state.uart_connect_requested = False
                                state.uart_enabled = False
                                uart = reconnect_uart_live(
                                    uart,
                                    args.port,
                                    args.baud,
                                    deadband_deg=args.uart_deadband,
                                    smooth=not args.no_uart_smooth,
                                    speed_scale=args.uart_speed,
                                )
                            elif state.zero_hip_requested:
                                state.zero_hip_requested = False
                                neutral = pipeline.zero_torso_yaw()
                                if neutral is not None:
                                    hip_zeroed = True
                                    print(f"Torso hip zeroed at {neutral:.1f}° -> 90°", file=sys.stderr)
                                else:
                                    print("Torso hip zero skipped: shoulders not visible yet.", file=sys.stderr)
                            elif state.uart_enabled != prev_uart_enabled:
                                if uart is None or not uart.active:
                                    state.uart_enabled = False
                                    print("UART not connected — plug in cable and press I first.", file=sys.stderr)
                                elif state.uart_enabled:
                                    if not hip_zeroed:
                                        neutral = pipeline.zero_torso_yaw()
                                        if neutral is not None:
                                            hip_zeroed = True
                                            print(f"Auto-zeroed torso hip at {neutral:.1f}° -> 90°", file=sys.stderr)
                                    uart.reset_deadband()
                                    print(f"UART TX enabled on {uart.port}", file=sys.stderr)
                                else:
                                    print(f"UART TX disabled on {uart.port}", file=sys.stderr)
                finally:
                    if recorder is not None:
                        saved = recorder.save()
                        if saved is not None:
                            print(f"Saved stereo session log to {saved}", file=sys.stderr)
                    log_file.close()
    finally:
        if uart is not None:
            uart.close()

    cv2.destroyAllWindows()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
