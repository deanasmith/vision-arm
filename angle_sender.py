import re
import time
import serial

from arm.protocol import Joint, angle_to_ccr as protocol_angle_to_ccr
from arm.uart import DEFAULT_BAUD, UartSelectionError, resolve_uart_port

JOINT_IDS = {
    "shoulder": int(Joint.SHOULDER),
    "wrist": int(Joint.WRIST),
    "elbow": int(Joint.ELBOW),
    "hand": int(Joint.HAND),
    "hip": int(Joint.HIP),
}

NAME_TO_JOINT: dict[str, Joint] = {
    "hip": Joint.HIP,
    "hand": Joint.HAND,
    "elbow": Joint.ELBOW,
    "wrist": Joint.WRIST,
    "shoulder": Joint.SHOULDER,
}

JOINT_TO_NAME: dict[Joint, str] = {joint: name for name, joint in NAME_TO_JOINT.items()}

# How long to wait for the STM32 to confirm one joint before giving up.
# STM prints its debug lines after every 3-byte frame and is NOT
# listening while it prints, so we wait for that reply before sending the next frame.
REPLY_TIMEOUT_S = 0.15

# Slow-mode pacing for STM32 firmware (~1 command every 2 s)
SLOW_MODE = False
SLOW_GAP_S = 2.0  # seconds of time gap between any UART packets
SLOW_MIN_CHANGE = 20.0  # minimum degree change before sending in slow mode

RE_JOINT = re.compile(rb"Joint ID is '(\d+)'")
RE_CCR = re.compile(rb"Setting CCR to '(\d+)'")


class AngleSender:
    def __init__(
        self,
        port: str | None = None,
        baudrate: int = DEFAULT_BAUD,
        debug: bool = True,
        *,
        serial_port=None,
    ):
        self.ser = None
        self.port: str | None = None
        self.debug = debug
        self._last_ccr: dict[str, int] = {}
        self._last_angle: dict[str, float] = {}
        self._last_send_time = 0.0
        self.stats = {"sent": 0, "ok": 0, "mismatch": 0, "no_reply": 0}

        if serial_port is not None:
            self.ser = serial_port
            self.port = port or getattr(serial_port, "port", "<injected>")
            return

        try:
            chosen = resolve_uart_port(port)
        except UartSelectionError as exc:
            print(f"Error: {exc}")
            return

        if chosen is None:
            print("Error: STM32 not found (no USB-UART adapter detected).")
            return

        try:
            self.ser = serial.Serial(chosen, baudrate, timeout=0.01, write_timeout=0.5)
            self.port = chosen
            time.sleep(0.2)
            self.ser.reset_input_buffer()
            print(f"Successfully connected to STM32 on {chosen}.")
        except (serial.SerialException, OSError) as exc:
            print(f"Error: STM32 not found on {chosen} ({exc}).")

    @property
    def is_connected(self) -> bool:
        return bool(self.ser is not None and getattr(self.ser, "is_open", True))

    @staticmethod
    def angle_to_ccr(angle: float) -> int:
        """Convert an angle in degrees [0, 180] to a timer CCR matching stm32/Core/Inc/main.h."""
        return protocol_angle_to_ccr(angle)

    def joint_frame(self, joint_id: int, ccr: int) -> bytes:
        return bytes([int(joint_id), (ccr >> 8) & 0xFF, ccr & 0xFF])

    def send_joint(self, name: str, angle: float, timeout: float = REPLY_TIMEOUT_S) -> bool:
        """Send one joint and wait for the STM32 to confirm it. Returns True if confirmed."""
        joint_id = JOINT_IDS[name]
        ccr = AngleSender.angle_to_ccr(angle)
        print(f"[PLAYBACK] {name:8s} -> {angle:6.1f} deg (CCR {ccr})")

        if not self.is_connected:
            if self.debug:
                print(f"NO UART: would send {name} -> {angle:.1f} deg")
            return False

        try:
            self.ser.write(self.joint_frame(joint_id, ccr))
        except (serial.SerialException, OSError) as exc:
            print(f"UART write error on {name}: {exc}")
            return False

        self.stats["sent"] += 1

        buf = b""
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            try:
                waiting = getattr(self.ser, "in_waiting", 0)
                chunk = self.ser.read(waiting or 1)
            except (serial.SerialException, OSError):
                break
            if not chunk:
                continue
            buf += chunk
            j, c = RE_JOINT.search(buf), RE_CCR.search(buf)
            if j and c:
                time.sleep(0.005)  # let STM finish its print
                try:
                    rem = getattr(self.ser, "in_waiting", 0)
                    if rem:
                        self.ser.read(rem)
                except (serial.SerialException, OSError):
                    pass
                rj, rc = int(j.group(1)), int(c.group(1))
                if rj == joint_id and rc == ccr:
                    self.stats["ok"] += 1
                    if self.debug:
                        print(f"STM32 OK: {name:8s} CCR {ccr}")
                    return True
                self.stats["mismatch"] += 1
                print(f"STM32 MISMATCH: sent {name} CCR {ccr}, board said joint {rj} CCR {rc}")
                return False

        self.stats["no_reply"] += 1
        print(f"STM32 NO REPLY: {name} CCR {ccr} (board may be stuck - press reset)")
        return False

    def stream_joint_fast(self, name: str, angle: float) -> None:
        """Send one joint immediately without waiting for a reply."""
        ccr = AngleSender.angle_to_ccr(angle)
        if self._last_ccr.get(name) == ccr:
            return  # skip redundant frames when joint hasn't moved

        print(f"[LIVE]     {name:8s} -> {angle:6.1f} deg (CCR {ccr})")

        if not self.is_connected:
            self._last_ccr[name] = ccr
            return

        joint_id = JOINT_IDS[name]
        try:
            if getattr(self.ser, "in_waiting", 0):
                self.ser.reset_input_buffer()
            self.ser.write(self.joint_frame(joint_id, ccr))
            self._last_ccr[name] = ccr
            self.stats["sent"] += 1
        except (serial.SerialException, OSError) as exc:
            print(f"Live stream UART error on {name}: {exc}")

    def sending_angles(self, shoulder: float, wrist: float, elbow: float, hand: float, hip: float) -> None:
        """Send all 5 joints with receipt verification."""
        angles = {"shoulder": shoulder, "wrist": wrist, "elbow": elbow, "hand": hand, "hip": hip}

        if not self.is_connected:
            pack = b"".join(
                self.joint_frame(JOINT_IDS[j], AngleSender.angle_to_ccr(a))
                for j, a in angles.items()
            )
            print(f"NO UART: STREAM -> {' '.join(f'{b:02X}' for b in pack)}")
            return

        for name, angle in angles.items():
            ccr = AngleSender.angle_to_ccr(angle)
            if self._last_ccr.get(name) == ccr:
                continue
            if self.send_joint(name, angle):
                self._last_ccr[name] = ccr
            else:
                self._last_ccr.pop(name, None)

    def send_live(self, shoulder: float, wrist: float, elbow: float, hand: float, hip: float) -> None:
        """Stream live angles. 1 command per SLOW_GAP_S when SLOW_MODE is True."""
        angles = {"shoulder": shoulder, "wrist": wrist, "elbow": elbow, "hand": hand, "hip": hip}

        if not SLOW_MODE:
            for name, angle in angles.items():
                self.stream_joint_fast(name, angle)
            return

        now = time.monotonic()
        if now - self._last_send_time < SLOW_GAP_S:
            return

        best_joint, best_angle, best_diff = None, None, 0.0
        for name, angle in angles.items():
            prev = self._last_angle.get(name)
            diff = abs(angle - prev) if prev is not None else float("inf")
            if diff >= SLOW_MIN_CHANGE and diff > best_diff:
                best_joint, best_angle, best_diff = name, angle, diff

        if best_joint is not None:
            self.stream_joint_fast(best_joint, best_angle)
            self._last_angle[best_joint] = best_angle
            self._last_send_time = now

    def summary(self) -> str:
        s = self.stats
        verdict = "PASS" if s["mismatch"] == 0 and s["no_reply"] == 0 else "FAIL"
        return (
            f"{verdict}: sent {s['sent']}, confirmed {s['ok']}, "
            f"mismatched {s['mismatch']}, no reply {s['no_reply']}"
        )

    def close(self) -> None:
        if self.is_connected:
            self.ser.close()
