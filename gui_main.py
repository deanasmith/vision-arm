import argparse
import glob
import json
import math
import os
from pathlib import Path
import sys
import time
from datetime import datetime

from PySide6.QtCore import QEvent, QPointF, QRect, QSize, Qt, QThread, Signal, Slot
from PySide6.QtGui import (
    QAction,
    QColor,
    QFontDatabase,
    QIcon,
    QImage,
    QKeySequence,
    QPainter,
    QPixmap,
    QShortcut,
)
from PySide6.QtWidgets import (
    QApplication,
    QButtonGroup,
    QFileDialog,
    QGraphicsDropShadowEffect,
    QHBoxLayout,
    QLabel,
    QListWidget,
    QListWidgetItem,
    QMainWindow,
    QMenu,
    QPushButton,
    QSizePolicy,
    QSplitter,
    QVBoxLayout,
    QWidget,
)

from angle_sender import (
    AngleSender,
    JOINT_IDS,
    REPLY_TIMEOUT_S,
    SLOW_GAP_S,
    SLOW_MIN_CHANGE,
    SLOW_MODE,
)
from arm.uart import DEFAULT_BAUD
from motion_store import MotionStore
from stereo.config import StereoConfig
from vision_worker import CAMERA_MODE, DEFAULT_ARM, MONO_CAMERA_INDEX, VisionWorker

SCRIPT_DIR = Path(__file__).resolve().parent
DEFAULT_PORT: str | None = None
VIEW_MODES = ("split", "cameras", "3d")


def _asset(name: str) -> str:
    return str(SCRIPT_DIR / name)


def _finite_frame_angle(frame: dict, name: str) -> float | None:
    if name not in frame or frame[name] is None:
        return None
    try:
        val = float(frame[name])
    except (TypeError, ValueError):
        return None
    if not math.isfinite(val):
        return None
    return val


class ScaledPixmapLabel(QLabel):
    """Aspect-ratio-preserving video/canvas widget that resizes cleanly inside splitters and fullscreen."""

    def __init__(
        self,
        placeholder: str = "",
        parent: QWidget | None = None,
        *,
        horizontal_align: Qt.AlignmentFlag = Qt.AlignHCenter,
    ):
        super().__init__(parent)
        self._placeholder = placeholder
        self._horizontal_align = horizontal_align
        self._frame_pixmap: QPixmap | None = None
        self.setAlignment(Qt.AlignCenter)
        self.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Ignored)
        self.setMinimumSize(160, 100)

    def set_frame_pixmap(self, pixmap: QPixmap) -> None:
        self._frame_pixmap = pixmap
        self.update()

    def setPixmap(self, pixmap: QPixmap) -> None:  # noqa: N802 (Qt override)
        self.set_frame_pixmap(pixmap)

    def paintEvent(self, event) -> None:  # noqa: N802 (Qt override)
        painter = QPainter(self)
        painter.fillRect(self.rect(), QColor(18, 20, 24))
        if self._frame_pixmap is not None and not self._frame_pixmap.isNull():
            painter.setRenderHint(QPainter.SmoothPixmapTransform, True)
            scaled_size = self._frame_pixmap.size().scaled(self.size(), Qt.KeepAspectRatio)
            if self._horizontal_align == Qt.AlignRight:
                x = self.width() - scaled_size.width()
            elif self._horizontal_align == Qt.AlignLeft:
                x = 0
            else:
                x = (self.width() - scaled_size.width()) // 2
            y = (self.height() - scaled_size.height()) // 2
            painter.drawPixmap(QRect(x, y, scaled_size.width(), scaled_size.height()), self._frame_pixmap)
        elif self._placeholder:
            painter.setPen(QColor(150, 162, 178))
            painter.drawText(self.rect(), Qt.AlignCenter, self._placeholder)
        painter.end()


class OrbitViewportLabel(ScaledPixmapLabel):
    """Interactive 3D orbit viewport supporting drag-orbit, shift/right-drag pan, scroll zoom, and double-click reset."""

    orbit_drag = Signal(float, float)
    pan_drag = Signal(float, float)
    zoom_scroll = Signal(float)
    reset_view = Signal()
    viewport_resized = Signal(int, int)

    def __init__(self, placeholder: str = "3D Stereo Visualization", parent: QWidget | None = None):
        super().__init__(placeholder, parent)
        self._drag_mode: str | None = None
        self._last_pos: QPointF | None = None
        self.setCursor(Qt.OpenHandCursor)

    def resizeEvent(self, event) -> None:  # noqa: N802
        super().resizeEvent(event)
        self.viewport_resized.emit(self.width(), self.height())

    def mousePressEvent(self, event) -> None:  # noqa: N802
        if event.button() == Qt.LeftButton:
            self._drag_mode = "pan" if (event.modifiers() & Qt.ShiftModifier) else "orbit"
            self._last_pos = event.position()
            self.setCursor(Qt.ClosedHandCursor)
            event.accept()
            return
        if event.button() in (Qt.RightButton, Qt.MiddleButton):
            self._drag_mode = "pan"
            self._last_pos = event.position()
            self.setCursor(Qt.ClosedHandCursor)
            event.accept()
            return
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event) -> None:  # noqa: N802
        if self._drag_mode is not None and self._last_pos is not None:
            pos = event.position()
            dx = float(pos.x() - self._last_pos.x())
            dy = float(pos.y() - self._last_pos.y())
            self._last_pos = pos
            if self._drag_mode == "orbit":
                self.orbit_drag.emit(dx, dy)
            else:
                self.pan_drag.emit(dx, dy)
            event.accept()
            return
        super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event) -> None:  # noqa: N802
        if self._drag_mode is not None:
            self._drag_mode = None
            self._last_pos = None
            self.setCursor(Qt.OpenHandCursor)
            event.accept()
            return
        super().mouseReleaseEvent(event)

    def mouseDoubleClickEvent(self, event) -> None:  # noqa: N802
        if event.button() == Qt.LeftButton:
            self.reset_view.emit()
            event.accept()
            return
        super().mouseDoubleClickEvent(event)

    def wheelEvent(self, event) -> None:  # noqa: N802
        delta = event.angleDelta().y()
        if delta > 0:
            self.zoom_scroll.emit(0.90)
            event.accept()
        elif delta < 0:
            self.zoom_scroll.emit(1.11)
            event.accept()
        else:
            super().wheelEvent(event)


class PlaybackWorker(QThread):
    log_signal = Signal(str)
    finished_signal = Signal(str)

    def __init__(
        self,
        json_file: str,
        port: str | None = DEFAULT_PORT,
        baud: int = DEFAULT_BAUD,
        *,
        store: MotionStore | None = None,
        sender_factory=None,
    ):
        super().__init__()
        self.setStackSize(8 * 1024 * 1024)
        self.json_file = json_file
        self.store = store
        self.port = port
        self.baud = baud
        self._sender_factory = sender_factory or AngleSender
        self._run_flag = True

    def _sleep_interruptible(self, seconds: float) -> None:
        end = time.monotonic() + seconds
        while self._run_flag:
            remaining = end - time.monotonic()
            if remaining <= 0:
                return
            time.sleep(min(remaining, 0.05))

    def run(self):
        self.log_signal.emit(f"Loading {self.json_file}...")
        try:
            with open(self.json_file, "r", encoding="utf-8") as f:
                frames = json.load(f)
        except Exception as exc:
            self.finished_signal.emit(f"Failed to load file: {exc}")
            return

        if not frames:
            self.finished_signal.emit("File is empty.")
            return

        sender = self._sender_factory(port=self.port, baudrate=self.baud, debug=False)
        if not sender.is_connected:
            sender.close()
            self.finished_signal.emit(
                "Playback skipped: no USB-UART adapter connected (plug in cable or pass --port)."
            )
            return

        try:
            start_time = time.monotonic()

            if SLOW_MODE:
                events = []
                last_angle: dict[str, float] = {}
                for frame in frames:
                    for name in JOINT_IDS:
                        angle = _finite_frame_angle(frame, name)
                        if angle is None:
                            continue
                        if name not in last_angle or abs(angle - last_angle[name]) >= SLOW_MIN_CHANGE:
                            last_angle[name] = angle
                            events.append((len(events) * SLOW_GAP_S, name, angle))

                for name in JOINT_IDS:
                    angle = _finite_frame_angle(frames[-1], name)
                    if angle is None:
                        continue
                    if name not in last_angle or abs(angle - last_angle[name]) >= 1.0:
                        events.append((len(events) * SLOW_GAP_S, name, angle))

                self.log_signal.emit(
                    f"SLOW playback: {len(frames)} frames -> {len(events)} key commands "
                    f"(~{events[-1][0] if events else 0:.0f} s)"
                )

                reply_timeout = max(REPLY_TIMEOUT_S, SLOW_GAP_S * 0.9)
                for t, name, angle in events:
                    if not self._run_flag:
                        break
                    delay = t - (time.monotonic() - start_time)
                    if delay > 0:
                        self._sleep_interruptible(delay)
                    if not self._run_flag:
                        break
                    sender.send_joint(name, angle, timeout=reply_timeout)
            else:
                t0 = None
                if "time" in frames[0]:
                    try:
                        t0 = datetime.fromisoformat(frames[0]["time"]).timestamp()
                    except ValueError:
                        t0 = None

                last_ccr: dict[str, int] = {}
                for i, frame in enumerate(frames):
                    if not self._run_flag:
                        break

                    if t0 is not None and "time" in frame:
                        try:
                            frame_t = datetime.fromisoformat(frame["time"]).timestamp()
                            delay = (frame_t - t0) - (time.monotonic() - start_time)
                        except ValueError:
                            delay = 0.033
                    else:
                        delay = (i * 0.033) - (time.monotonic() - start_time)

                    if delay > 0:
                        self._sleep_interruptible(delay)
                    if not self._run_flag:
                        break

                    for name in JOINT_IDS:
                        if not self._run_flag:
                            break
                        angle = _finite_frame_angle(frame, name)
                        if angle is None:
                            continue
                        ccr = AngleSender.angle_to_ccr(angle)
                        if last_ccr.get(name) != ccr:
                            if sender.send_joint(name, angle):
                                last_ccr[name] = ccr
                            else:
                                last_ccr.pop(name, None)

            summary = sender.summary()
            prefix = "PLAYBACK COMPLETE" if self._run_flag else "PLAYBACK STOPPED"
            self.finished_signal.emit(f"{prefix} - {summary}")
        except Exception as exc:
            self.finished_signal.emit(f"Playback Error: {exc}")
        finally:
            sender.close()

    def stop(self):
        self._run_flag = False


class VisionControlPanel(QMainWindow):
    def __init__(
        self,
        *,
        port: str | None = DEFAULT_PORT,
        baud: int = DEFAULT_BAUD,
        no_uart: bool = False,
        initial_view: str = "split",
        worker: VisionWorker | None = None,
        worker_kwargs: dict | None = None,
        start_worker: bool = True,
        store: MotionStore | None = None,
    ):
        super().__init__()
        if initial_view not in VIEW_MODES:
            raise ValueError(f"initial_view must be one of {VIEW_MODES}, got {initial_view!r}")

        self.setWindowTitle("Vision Arm")
        self.setMinimumSize(1024, 680)
        self.resize(1440, 900)
        self._port = port
        self._baud = baud
        self._no_uart = no_uart
        self._view_mode = initial_view
        self.store = store or MotionStore()
        self.playback_thread: PlaybackWorker | None = None

        # --- Top View Bar (Tabs + 3D View Presets + Fullscreen) -------------
        self.view_bar = QWidget()
        self.view_bar.setFixedHeight(40)
        self.view_bar.setStyleSheet(
            "background-color: #141820; border-radius: 6px; color: #dbe4ee;"
        )

        tab_style = """
            QPushButton {
                background-color: transparent;
                border: 1px solid transparent;
                border-radius: 4px;
                color: #9aa8ba;
                font-size: 12px;
                font-weight: bold;
                padding: 4px 12px;
            }
            QPushButton:hover {
                background-color: #1f2733;
                color: #eaf0f7;
            }
            QPushButton:checked {
                background-color: #2c4a75;
                border: 1px solid #4f83cc;
                color: #ffffff;
            }
        """
        tool_btn_style = """
            QPushButton {
                background-color: #202834;
                border: 1px solid #354357;
                border-radius: 4px;
                color: #cfd9e6;
                font-size: 11px;
                font-weight: bold;
                padding: 4px 9px;
            }
            QPushButton:hover {
                background-color: #2b3647;
                color: #ffffff;
            }
            QPushButton:checked {
                background-color: #2c5a44;
                border: 1px solid #52b886;
                color: #ffffff;
            }
            QPushButton:disabled {
                color: #5a6675;
                background-color: #181e27;
                border-color: #252d38;
            }
        """

        self.btn_view_split = QPushButton("Split (Cameras + 3D)")
        self.btn_view_cameras = QPushButton("Cameras")
        self.btn_view_3d = QPushButton("3D View")
        self.view_tab_group = QButtonGroup(self)
        self.view_tab_group.setExclusive(True)
        for btn in (self.btn_view_split, self.btn_view_cameras, self.btn_view_3d):
            btn.setCheckable(True)
            btn.setFixedHeight(28)
            btn.setStyleSheet(tab_style)
            self.view_tab_group.addButton(btn)

        self.btn_preset_34 = QPushButton("3/4")
        self.btn_preset_top = QPushButton("Top")
        self.btn_preset_side = QPushButton("Side")
        self.btn_preset_front = QPushButton("Front")
        self.btn_preset_reset = QPushButton("Reset")
        self.preset_buttons = (
            (1, self.btn_preset_34),
            (2, self.btn_preset_top),
            (3, self.btn_preset_side),
            (4, self.btn_preset_front),
        )
        for _preset, btn in self.preset_buttons:
            btn.setFixedHeight(26)
            btn.setStyleSheet(tool_btn_style)
        self.btn_preset_reset.setFixedHeight(26)
        self.btn_preset_reset.setStyleSheet(tool_btn_style)

        self.btn_debug_overlay = QPushButton("Debug (D)")
        self.btn_debug_overlay.setCheckable(True)
        self.btn_debug_overlay.setFixedHeight(26)
        self.btn_debug_overlay.setStyleSheet(tool_btn_style)

        self.btn_fullscreen = QPushButton("Fullscreen (F11)")
        self.btn_fullscreen.setCheckable(True)
        self.btn_fullscreen.setFixedHeight(28)
        self.btn_fullscreen.setStyleSheet(tool_btn_style)

        view_bar_layout = QHBoxLayout(self.view_bar)
        view_bar_layout.setContentsMargins(8, 0, 8, 0)
        view_bar_layout.setSpacing(6)
        view_bar_layout.addWidget(self.btn_view_split)
        view_bar_layout.addWidget(self.btn_view_cameras)
        view_bar_layout.addWidget(self.btn_view_3d)
        view_bar_layout.addSpacing(12)
        for _preset, btn in self.preset_buttons:
            view_bar_layout.addWidget(btn)
        view_bar_layout.addWidget(self.btn_preset_reset)
        view_bar_layout.addWidget(self.btn_debug_overlay)
        view_bar_layout.addStretch(1)
        view_bar_layout.addWidget(self.btn_fullscreen)

        # --- Center Visualization Workspace (Cameras + 3D Orbit View) -------
        self.left_label = ScaledPixmapLabel("Left Camera", horizontal_align=Qt.AlignRight)
        self.right_label = ScaledPixmapLabel("Right Camera", horizontal_align=Qt.AlignLeft)

        self.cameras_container = QWidget()
        self.cameras_container.setStyleSheet("background-color: #121418; border-radius: 4px;")
        cam_layout = QHBoxLayout(self.cameras_container)
        cam_layout.setContentsMargins(0, 0, 0, 0)
        cam_layout.setSpacing(6)
        cam_layout.addWidget(self.left_label, stretch=1)
        cam_layout.addWidget(self.right_label, stretch=1)

        self.view3d_label = OrbitViewportLabel("3D Stereo Visualization")

        self.view_splitter = QSplitter(Qt.Vertical)
        self.view_splitter.setChildrenCollapsible(False)
        self.view_splitter.setHandleWidth(6)
        self.view_splitter.setStyleSheet(
            """
            QSplitter::handle {
                background-color: #262e3a;
                border-radius: 2px;
            }
            QSplitter::handle:hover {
                background-color: #4a86e8;
            }
            """
        )
        self.view_splitter.addWidget(self.cameras_container)
        self.view_splitter.addWidget(self.view3d_label)
        self.view_splitter.setStretchFactor(0, 44)
        self.view_splitter.setStretchFactor(1, 56)

        # --- Live Stereo Telemetry Bar --------------------------------------
        self.telemetry_bar = QWidget()
        self.telemetry_bar.setFixedHeight(34)
        self.telemetry_bar.setStyleSheet(
            "background-color: #141820; border-radius: 4px; color: #dbe4ee;"
        )

        self.telemetry_label = QLabel(
            "HIP  --  |  SHD  --  |  ELB  --  |  WRT  --  |  HND  --    •    INIT    •    UART: OFF"
        )
        self.telemetry_label.setStyleSheet(
            "font-family: Menlo, Consolas, monospace; font-size: 13px; color: #dbe4ee; padding-left: 10px;"
        )

        self.btn_zero_hip = QPushButton("ZERO HIP (Z)")
        self.btn_zero_hip.setFixedHeight(26)
        self.btn_zero_hip.setStyleSheet(
            """
            QPushButton {
                background-color: #243040;
                border: 1px solid #455a75;
                border-radius: 4px;
                color: #dbe4ee;
                font-size: 12px;
                font-weight: bold;
                padding: 0 10px;
            }
            QPushButton:hover { background-color: #304156; }
            """
        )

        telemetry_layout = QHBoxLayout(self.telemetry_bar)
        telemetry_layout.setContentsMargins(6, 0, 8, 0)
        telemetry_layout.addWidget(self.telemetry_label, stretch=1)
        telemetry_layout.addWidget(self.btn_zero_hip)

        # --- Bottom Dock (Compact so cameras + 3D get full room) ------------
        self.logo_label = QLabel("Vision Arm")
        self.logo_label.setStyleSheet(
            "font-size: 40px; letter-spacing: 8px; font-weight: bold; "
            "color: black; font-family: 'Doto';"
        )

        self.lib_header = QLabel("SAVED MOTION LIBRARY")
        self.lib_header.setStyleSheet("color: black; font-size: 12px; font-weight: bold; margin-top: 2px;")

        self.library_list = QListWidget()
        self.library_list.setMinimumHeight(88)
        self.library_list.setStyleSheet(
            """
            QListWidget {
                border: 1px solid #4a86e8;
                border-radius: 3px;
                font-size: 13px;
                color: #444;
                background-color: white;
            }
            QListWidget::item {
                border-bottom: 1px solid #d4e3fc;
                padding: 6px 8px;
            }
            QListWidget::item:selected {
                background-color: #f0f5ff;
                color: black;
                font-weight: bold;
            }
            """
        )
        self.library_list.itemClicked.connect(self.play_motion_from_list)
        self.library_list.setContextMenuPolicy(Qt.CustomContextMenu)
        self.library_list.customContextMenuRequested.connect(self.show_context_menu)

        bottom_left_layout = QVBoxLayout()
        bottom_left_layout.setContentsMargins(0, 0, 0, 0)
        bottom_left_layout.setSpacing(4)
        bottom_left_layout.addWidget(self.logo_label)
        bottom_left_layout.addWidget(self.lib_header)
        bottom_left_layout.addWidget(self.library_list, stretch=1)

        welcome_text = (
            "Welcome to { Vision-Arm } — select a saved motion to replay, toggle LIVE for "
            "real-time stereo arm control, or Record & Save your own sequence."
        )
        self.desc_label = QLabel(welcome_text)
        self.desc_label.setWordWrap(True)
        self.desc_label.setStyleSheet("font-size: 13px; color: #555;")

        self.status_message_label = QLabel("")
        self.status_message_label.setWordWrap(True)
        self.status_message_label.setStyleSheet("font-size: 12px; color: #3b5998;")

        self.status_box = QWidget()
        self.status_box.setFixedSize(180, 86)
        self.status_box.setStyleSheet("background-color: #afd9e4; border-radius: 6px;")

        self.status_icon = QLabel()
        self.status_icon.setAlignment(Qt.AlignCenter)
        self._set_status_icon("Idle.png")

        status_layout = QVBoxLayout(self.status_box)
        status_layout.setContentsMargins(4, 4, 4, 4)
        status_layout.addWidget(self.status_icon)
        status_layout.setAlignment(Qt.AlignCenter)

        self.btn_style = """
            QPushButton {
                background-color: white;
                border: 1px solid #ddd;
                border-radius: 8px;
                color: #555;
                font-size: 15px;
                font-weight: bold;
            }
            QPushButton:hover { background-color: #f9f9f9; }
            QPushButton:disabled { color: #ccc; }
        """

        self.btn_live = QPushButton("LIVE (U)")
        self.btn_live.setToolTip("Toggle live UART streaming (U)")
        self.btn_live.setFixedSize(94, 76)
        self.btn_live.setCheckable(True)
        self.btn_live.setStyleSheet(self.btn_style)

        self.btn_start = QPushButton()
        self.btn_start.setFixedSize(94, 76)
        self.btn_start.setStyleSheet(self.btn_style)
        self.btn_start.setIcon(QIcon(_asset("recordB.png")))
        self.btn_start.setIconSize(QSize(88, 88))

        self.btn_stop = QPushButton()
        self.btn_stop.setFixedSize(94, 76)
        self.btn_stop.setStyleSheet(self.btn_style)
        self.btn_stop.setEnabled(False)
        self.btn_stop.setIcon(QIcon(_asset("saveB.png")))
        self.btn_stop.setIconSize(QSize(70, 70))

        self.btn_start.setGraphicsEffect(self._shadow())
        self.btn_stop.setGraphicsEffect(self._shadow())
        self.btn_live.setGraphicsEffect(self._shadow())

        controls_layout = QHBoxLayout()
        controls_layout.setSpacing(10)
        controls_layout.addWidget(self.btn_live)
        controls_layout.addWidget(self.btn_start)
        controls_layout.addWidget(self.btn_stop)

        dashboard_layout = QHBoxLayout()
        dashboard_layout.addWidget(self.status_box)
        dashboard_layout.addStretch(1)
        dashboard_layout.addLayout(controls_layout)

        bottom_right_layout = QVBoxLayout()
        bottom_right_layout.setContentsMargins(0, 0, 0, 0)
        bottom_right_layout.setSpacing(6)
        bottom_right_layout.addWidget(self.desc_label)
        bottom_right_layout.addWidget(self.status_message_label)
        bottom_right_layout.addStretch(1)
        bottom_right_layout.addLayout(dashboard_layout)

        self.bottom_dock = QWidget()
        self.bottom_dock.setFixedHeight(196)
        bottom_layout = QHBoxLayout(self.bottom_dock)
        bottom_layout.setContentsMargins(0, 0, 0, 0)
        bottom_layout.setSpacing(28)
        bottom_layout.addLayout(bottom_left_layout, stretch=1)
        bottom_layout.addLayout(bottom_right_layout, stretch=1)

        # --- Main Layout Assembly -------------------------------------------
        main_layout = QVBoxLayout()
        main_layout.setContentsMargins(16, 12, 16, 12)
        main_layout.setSpacing(8)
        main_layout.addWidget(self.view_bar)
        main_layout.addWidget(self.view_splitter, stretch=1)
        main_layout.addWidget(self.telemetry_bar)
        main_layout.addWidget(self.bottom_dock)

        central_widget = QWidget()
        central_widget.setLayout(main_layout)
        self.setCentralWidget(central_widget)

        # --- Worker Thread Setup --------------------------------------------
        if worker is not None:
            self.worker = worker
        else:
            kwargs = dict(worker_kwargs or {})
            kwargs.setdefault("port", self._port)
            kwargs.setdefault("baud", self._baud)
            self.worker = VisionWorker(**kwargs)

        self.worker.left_pixmap_signal.connect(self.update_left_image)
        self.worker.right_pixmap_signal.connect(self.update_right_image)
        self.worker.view3d_pixmap_signal.connect(self.update_view3d_image)
        self.worker.telemetry_signal.connect(self.update_telemetry)
        self.worker.status_signal.connect(self.update_status_message)
        self.worker.uart_active_changed.connect(self.sync_live_button)

        # Interactive 3D viewport bindings
        self.view3d_label.orbit_drag.connect(self.worker.orbit_3d)
        self.view3d_label.pan_drag.connect(self.worker.pan_3d)
        self.view3d_label.zoom_scroll.connect(self.worker.zoom_3d)
        self.view3d_label.reset_view.connect(lambda: self.worker.set_3d_preset(1))
        self.view3d_label.viewport_resized.connect(self.worker.set_view3d_aspect)

        # Top bar actions
        self.btn_view_split.clicked.connect(lambda: self.set_view_mode("split"))
        self.btn_view_cameras.clicked.connect(lambda: self.set_view_mode("cameras"))
        self.btn_view_3d.clicked.connect(lambda: self.set_view_mode("3d"))
        for preset, btn in self.preset_buttons:
            btn.clicked.connect(lambda _checked=False, p=preset: self.worker.set_3d_preset(p))
        self.btn_preset_reset.clicked.connect(lambda: self.worker.set_3d_preset(1))
        self.btn_debug_overlay.toggled.connect(self.worker.set_debug_overlay)
        self.btn_fullscreen.clicked.connect(self.toggle_fullscreen)

        # Bottom actions
        self.btn_live.clicked.connect(self.live_mode)
        self.btn_start.clicked.connect(self.start_recording)
        self.btn_stop.clicked.connect(self.stop_recording)
        self.btn_zero_hip.clicked.connect(self.zero_hip)

        # Keyboard shortcuts
        self._live_shortcut = QShortcut(QKeySequence("U"), self)
        self._live_shortcut.activated.connect(self.btn_live.click)
        self._zero_shortcut = QShortcut(QKeySequence("Z"), self)
        self._zero_shortcut.activated.connect(self.zero_hip)
        self._fullscreen_shortcut = QShortcut(QKeySequence("F11"), self)
        self._fullscreen_shortcut.activated.connect(self.toggle_fullscreen)
        self._esc_shortcut = QShortcut(QKeySequence("Escape"), self)
        self._esc_shortcut.activated.connect(self._exit_fullscreen_if_active)
        self._debug_shortcut = QShortcut(QKeySequence("D"), self)
        self._debug_shortcut.activated.connect(self.btn_debug_overlay.toggle)
        self._reset_3d_shortcut = QShortcut(QKeySequence("R"), self)
        self._reset_3d_shortcut.activated.connect(lambda: self.worker.set_3d_preset(1))
        self._preset_shortcuts = []
        for preset in (1, 2, 3, 4):
            sc = QShortcut(QKeySequence(str(preset)), self)
            sc.activated.connect(lambda p=preset: self.worker.set_3d_preset(p))
            self._preset_shortcuts.append(sc)

        self.set_view_mode(initial_view)

        if start_worker:
            self.worker.start()
        self.load_existing_motions()

    @property
    def view_mode(self) -> str:
        return self._view_mode

    def set_view_mode(self, mode: str) -> None:
        if mode not in VIEW_MODES:
            raise ValueError(f"Unknown view mode {mode!r}; expected one of {VIEW_MODES}")
        self._view_mode = mode
        show_cameras = mode in ("split", "cameras")
        show_3d = mode in ("split", "3d")

        btn_map = {
            "split": self.btn_view_split,
            "cameras": self.btn_view_cameras,
            "3d": self.btn_view_3d,
        }
        for key, btn in btn_map.items():
            btn.blockSignals(True)
            btn.setChecked(key == mode)
            btn.blockSignals(False)

        self.cameras_container.setVisible(show_cameras)
        self.view3d_label.setVisible(show_3d)
        if mode == "split":
            total = max(self.view_splitter.height(), 600)
            self.view_splitter.setSizes([int(total * 0.44), int(total * 0.56)])

        for _preset, btn in self.preset_buttons:
            btn.setEnabled(show_3d)
        self.btn_preset_reset.setEnabled(show_3d)

        self.worker.set_view_visibility(show_cameras=show_cameras, show_3d=show_3d)

    def toggle_fullscreen(self) -> None:
        if self.isFullScreen():
            self.showNormal()
        else:
            self.showFullScreen()
        self._sync_fullscreen_button()

    def _exit_fullscreen_if_active(self) -> None:
        if self.isFullScreen():
            self.showNormal()
            self._sync_fullscreen_button()

    def _sync_fullscreen_button(self) -> None:
        is_fs = self.isFullScreen()
        self.btn_fullscreen.blockSignals(True)
        self.btn_fullscreen.setChecked(is_fs)
        self.btn_fullscreen.setText("Exit Fullscreen (F11)" if is_fs else "Fullscreen (F11)")
        self.btn_fullscreen.blockSignals(False)

    def changeEvent(self, event) -> None:  # noqa: N802 (Qt override)
        if event.type() == QEvent.WindowStateChange:
            self._sync_fullscreen_button()
        super().changeEvent(event)

    def _shadow(self):
        shadow = QGraphicsDropShadowEffect(self)
        shadow.setBlurRadius(12)
        shadow.setColor(Qt.lightGray)
        shadow.setOffset(0, 3)
        return shadow

    def _set_status_icon(self, filename: str):
        pixmap = QPixmap(_asset(filename))
        if not pixmap.isNull():
            scaled = pixmap.scaled(96, 96, Qt.KeepAspectRatio, Qt.SmoothTransformation)
            self.status_icon.setPixmap(scaled)

    # --- Signal Slots -------------------------------------------------------
    @Slot(QImage)
    def update_left_image(self, image: QImage):
        self.left_label.set_frame_pixmap(QPixmap.fromImage(image))

    @Slot(QImage)
    def update_right_image(self, image: QImage):
        self.right_label.set_frame_pixmap(QPixmap.fromImage(image))

    @Slot(QImage)
    def update_view3d_image(self, image: QImage):
        self.view3d_label.set_frame_pixmap(QPixmap.fromImage(image))

    @Slot(dict)
    def update_telemetry(self, payload: dict):
        angles = payload.get("angles", {})

        def fmt(name: str) -> str:
            val = angles.get(name)
            if val is None or not math.isfinite(float(val)):
                return " --"
            return f"{float(val):3.0f}"

        arm_tag = "L" if payload.get("arm") == "left" else "R"
        mode = payload.get("mode", "INIT")
        fps = float(payload.get("fps", 0.0))
        uart = payload.get("uart", "OFF")
        self.telemetry_label.setText(
            f"HIP {fmt('hip')}°  |  SHD {fmt('shoulder')}°  |  ELB {fmt('elbow')}°  |  "
            f"WRT {fmt('wrist')}°  |  HND {fmt('hand')}°    •    "
            f"{mode} ({arm_tag})  {fps:4.1f} fps    •    UART: {uart}"
        )

    @Slot(str)
    def update_status_message(self, message: str):
        self.status_message_label.setText(message)

    @Slot(bool)
    def sync_live_button(self, active: bool):
        self.btn_live.blockSignals(True)
        self.btn_live.setChecked(active)
        self.btn_live.blockSignals(False)
        if active:
            self.btn_live.setStyleSheet(
                "background-color: #ffcccc; border: 2px solid red; "
                "border-radius: 8px; color: #900; font-size: 15px; font-weight: bold;"
            )
        else:
            self.btn_live.setStyleSheet(self.btn_style)

    # --- Button Actions -----------------------------------------------------
    def live_mode(self, checked: bool):
        if checked:
            # Stop any running playback first so both threads don't fight over UART
            if self.playback_thread and self.playback_thread.isRunning():
                print("Stopping playback to enable Live Mode...")
                self.playback_thread.stop()
                self.playback_thread.wait()
                time.sleep(0.2)

        connected = self.worker.live_streaming(checked)
        self.sync_live_button(connected)

    def zero_hip(self):
        self.worker.zero_hip()

    def start_recording(self):
        self.worker.start_recording()
        self._set_status_icon("Recording.png")
        self.btn_start.setEnabled(False)
        self.btn_stop.setEnabled(True)

    def stop_recording(self):
        self.worker.stop_recording()
        print("Recording stopped. Opening save window...")
        self._set_status_icon("Saving.png")

        filename, _ = QFileDialog.getSaveFileName(
            self,
            "Save Motion Sequence",
            self.store.default_save_path(),
            "JSON Files (*.json);;All Files (*)",
        )

        if filename:
            if not filename.endswith(".json"):
                filename += ".json"
            if self.worker.save_data(filename):
                self.add_motion_button(filename)
        else:
            print("Save cancelled. Data was deleted.")
            self.worker.clear_recorded_frames()

        self._set_status_icon("Idle.png")
        self.btn_start.setEnabled(True)
        self.btn_stop.setEnabled(False)

    # --- Library & Playback -------------------------------------------------
    def load_existing_motions(self):
        self.library_list.clear()
        for filepath in self.store.list_motions():
            self.add_motion_button(str(filepath))

    def add_motion_button(self, filepath: str):
        display_name = Path(filepath).stem

        for i in range(self.library_list.count()):
            existing = self.library_list.item(i)
            if existing.text() == display_name:
                existing.setData(Qt.UserRole, filepath)
                return

        item = QListWidgetItem(display_name)
        item.setData(Qt.UserRole, filepath)
        self.library_list.addItem(item)

    def play_motion_from_list(self, item: QListWidgetItem):
        filepath = item.data(Qt.UserRole)

        if self._no_uart:
            self.update_status_message("Playback disabled (--no-uart flag set).")
            self.library_list.clearSelection()
            return

        if self.btn_stop.isEnabled():
            self.update_status_message("Stop recording before playing back a motion.")
            self.library_list.clearSelection()
            return

        if self.playback_thread and self.playback_thread.isRunning():
            msg = "Playback already running - wait for it to finish."
            print(msg)
            self.update_status_message(msg)
            return

        if self.btn_live.isChecked():
            print("Disabling Live Mode for playback...")
            self.live_mode(False)
            time.sleep(0.2)  # let OS release the serial port

        self._set_status_icon("Replaying.png")

        self.playback_thread = PlaybackWorker(filepath, port=self._port, baud=self._baud)
        self.playback_thread.log_signal.connect(self.update_status_message)
        self.playback_thread.finished_signal.connect(self.update_status_message)
        self.playback_thread.log_signal.connect(print)
        self.playback_thread.finished_signal.connect(print)
        self.playback_thread.finished.connect(self.reset_status)
        self.playback_thread.start()

    def reset_status(self):
        self._set_status_icon("Recording.png" if self.btn_stop.isEnabled() else "Idle.png")
        self.library_list.clearSelection()

    def show_context_menu(self, pos):
        item = self.library_list.itemAt(pos)
        if item:
            menu = QMenu()
            delete_action = QAction("Delete Motion", self)
            delete_action.triggered.connect(
                lambda checked=False, i=item: self.delete_motion(i)
            )
            menu.addAction(delete_action)
            menu.exec(self.library_list.mapToGlobal(pos))

    def delete_motion(self, item: QListWidgetItem):
        filepath = item.data(Qt.UserRole)
        if os.path.exists(filepath):
            os.remove(filepath)
            msg = f"Deleted {os.path.basename(filepath)}"
            print(msg)
            self.update_status_message(msg)
        self.library_list.takeItem(self.library_list.row(item))

    # --- Cleanup ------------------------------------------------------------
    def closeEvent(self, event):
        self.worker.stop()
        if self.playback_thread and self.playback_thread.isRunning():
            print("Stopping playback before closing...")
            self.playback_thread.stop()
            self.playback_thread.wait()
        event.accept()


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Vision Arm PySide6 GUI with 3D stereo pose tracking, live UART, and motion playback",
    )
    StereoConfig.add_args(parser)
    parser.add_argument(
        "--mode",
        choices=("stereo", "mono"),
        default=CAMERA_MODE,
        help="Camera tracking mode (default: stereo)",
    )
    parser.add_argument(
        "--view",
        choices=VIEW_MODES,
        default="split",
        help="Initial viewport tab: split (cameras + 3D), cameras, or 3d (default: split)",
    )
    parser.add_argument(
        "--fullscreen",
        action="store_true",
        help="Start the GUI window in fullscreen mode",
    )
    parser.add_argument(
        "--mono-camera",
        type=int,
        default=MONO_CAMERA_INDEX,
        help="Camera index used when --mode mono is selected (default: 0)",
    )
    parser.add_argument(
        "--assume-parallel",
        action="store_true",
        help="Fall back to parallel-camera approximation if calibration/stereo.npz is missing",
    )
    parser.add_argument(
        "--model-complexity",
        type=int,
        choices=(0, 1, 2),
        default=2,
        help="MediaPipe Pose complexity in stereo mode (2=most accurate, 1=faster)",
    )
    parser.add_argument(
        "--arm",
        choices=("right", "left"),
        default=DEFAULT_ARM,
        help="Which arm to track, record, and transmit over UART (default: right)",
    )
    parser.add_argument(
        "--port",
        default=None,
        help="Serial device wired to STM32 USART3 (default: auto-discover /dev/cu.usb* on macOS)",
    )
    parser.add_argument(
        "--baud",
        type=int,
        default=DEFAULT_BAUD,
        help=f"UART baud rate, 8N1 (default: {DEFAULT_BAUD})",
    )
    parser.add_argument(
        "--no-uart",
        action="store_true",
        help="Disable Live UART output even when a USB-UART adapter is connected",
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
        help="Multiplier for UART motion smoother speed/acceleration limits (default: 1.0)",
    )
    parser.add_argument(
        "--no-uart-smooth",
        action="store_true",
        help="Disable velocity/acceleration-limited UART motion smoothing in Live Mode",
    )
    parser.add_argument(
        "--hip-gain",
        type=float,
        default=1.0,
        help="Scale factor for torso-twist to Joint.HIP angle (default: 1.0)",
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
    return parser


def main(argv=None):
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    config = StereoConfig.from_args(args)

    app = QApplication(sys.argv[:1])

    font_path = _asset("Doto-Regular.ttf")
    font_id = QFontDatabase.addApplicationFont(font_path)
    if font_id == -1:
        print("Error: could not load Doto font.")
    else:
        family_name = QFontDatabase.applicationFontFamilies(font_id)[0]
        print(f"Successfully loaded custom font: {family_name}")

    window = VisionControlPanel(
        port=args.port,
        baud=args.baud,
        no_uart=args.no_uart,
        initial_view=args.view,
        worker_kwargs={
            "mode": args.mode,
            "config": config,
            "arm": args.arm,
            "assume_parallel": args.assume_parallel,
            "model_complexity": args.model_complexity,
            "port": args.port,
            "baud": args.baud,
            "no_uart": args.no_uart,
            "uart_deadband": args.uart_deadband,
            "uart_smooth": not args.no_uart_smooth,
            "uart_speed": args.uart_speed,
            "hip_gain": args.hip_gain,
            "flip_hip": args.flip_hip,
            "flip_wrist": args.flip_wrist,
            "mono_camera": args.mono_camera,
        },
    )
    if args.fullscreen:
        window.showFullScreen()
    else:
        window.show()
    return app.exec()


if __name__ == "__main__":
    sys.exit(main())
