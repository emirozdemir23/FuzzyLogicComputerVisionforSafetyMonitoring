"""
main_dashboard.py — PyQt6 GUI front-end ("Project Shield") for the OHS risk system.

Runs the serial reader + Mamdani FIS on a SensorWorker QThread so the GUI thread
is never blocked. Worker signals reach GUI slots via Qt queued connections, so no
manual locking is needed in any slot. update_camera_frame() is the YOLOv8 frame
injection point.
"""

from __future__ import annotations

import argparse
import html as _html_lib
import sys
import time
from typing import Optional

import cv2

from PyQt6.QtCore import Qt, QThread, QTimer, pyqtSignal, pyqtSlot
from PyQt6.QtGui import QFont, QImage, QPixmap, QTextCursor
from PyQt6.QtWidgets import (
    QApplication, QComboBox, QFrame, QHBoxLayout, QLabel,
    QMainWindow, QProgressBar, QPushButton, QSizePolicy,
    QSplitter, QTextEdit, QVBoxLayout, QWidget,
)

try:
    from serial_reader import ConnectionStatus, ESP32SerialReader
except ImportError as _e:
    sys.exit(
        f"\n[Dashboard] Cannot import serial_reader.py: {_e}\n"
        "  → Ensure serial_reader.py is in the same directory.\n"
    )

try:
    from fuzzy_engine import RiskAssessmentSystem
except ImportError as _e:
    sys.exit(
        f"\n[Dashboard] Cannot import fuzzy_engine.py: {_e}\n"
        "  → Ensure fuzzy_engine.py is in the same directory.\n"
    )

try:
    from vision_module import VisionWorker
    _HAS_VISION = True
except ImportError as _e:
    _HAS_VISION = False
    VisionWorker = None  # type: ignore[assignment, misc]
    print(
        f"\n[Dashboard] vision_module not found ({_e})\n"
        "  → Camera feed and PPE detection will be disabled.\n"
    )


# ── Colour palette — single source of truth (propagates to stylesheet+widgets) ──
_SAFE      = "#28A745"   # green  — Safe / OK
_WARN      = "#FD7E14"   # orange — Warning
_CRIT      = "#DC3545"   # red    — Critical
_BG_MAIN   = "#F5F6F8"
_BG_PANEL  = "#FFFFFF"
_BG_CARD   = "#FFFFFF"
_BORDER    = "#CCCCCC"
_TEXT_PRI  = "#1A1A1A"
_TEXT_SEC  = "#5A6470"
_ACCENT    = "#0066CC"

_BG_TINT = {
    "Safe":     "#E6F4EA",
    "Warning":  "#FFF3E0",
    "Critical": "#FDECEA",
}

LEVEL_COLORS: dict[str, str] = {
    "Safe":     _SAFE,
    "Warning":  _WARN,
    "Critical": _CRIT,
}


# Per-metric colour helpers — thresholds align with the FIS MF transition zones,
# colouring each bar independently of the holistic risk score.

def _gas_color(ppm: float) -> str:
    if ppm < 600:   return _SAFE
    if ppm < 1200:  return _WARN
    return _CRIT


def _temp_color(c: float) -> str:
    if c < 30.0:  return _SAFE
    if c < 40.0:  return _WARN
    return _CRIT


def _hum_color(pct: float) -> str:
    if pct < 60.0:  return _SAFE
    if pct < 80.0:  return _WARN
    return _CRIT


def _hi_color(hi: float) -> str:
    if hi < 30.0:  return _SAFE
    if hi < 36.0:  return _WARN
    return _CRIT


def _ppe_color(minutes: float) -> str:
    if minutes < 15.0:  return _SAFE
    if minutes < 35.0:  return _WARN
    return _CRIT


def _risk_to_hardware(score: float) -> tuple[int, int, int, int]:
    """
    Map risk score [0,100] → (buzzer, r, g, b). Boundaries match
    fuzzy_engine._score_to_level (Safe<=40, Warning<=70, else Critical) so the
    LED/buzzer can never disagree with the on-screen Risk Card, even at the edges.
        <=40 → green, buzzer off | <=70 → orange, beep | >70 → red, siren
    """
    if score <= 40.0:
        return (0, 0, 255, 0)
    if score <= 70.0:
        return (1, 255, 100, 0)
    return (2, 255, 0, 0)


# Application-wide dark stylesheet (Qt StyleSheet syntax — CSS-like, not identical).
DARK_STYLESHEET = f"""

/* ── Global defaults ──────────────────────────────────────────────── */
QMainWindow, QWidget {{
    background-color: {_BG_MAIN};
    color: {_TEXT_PRI};
    font-family: "Consolas", "Courier New", monospace;
    font-size: 11px;
}}

/* ── Named panel frames ───────────────────────────────────────────── */
QFrame#panel {{
    background-color: {_BG_PANEL};
    border: 1px solid {_BORDER};
    border-radius: 4px;
}}

/* ── Panel section title labels ───────────────────────────────────── */
QLabel#panel_title {{
    color: {_ACCENT};
    font-size: 10px;
    font-weight: bold;
    letter-spacing: 3px;
    border-left: 3px solid {_ACCENT};
    padding: 4px 0px 4px 10px;
    background-color: transparent;
    min-height: 20px;
}}

/* ── Camera placeholder label ─────────────────────────────────────── */
QLabel#camera_label {{
    background-color: #ECEFF1;
    color: #90A4AE;
    border: 1px solid {_BORDER};
    font-size: 13px;
    letter-spacing: 1px;
}}

/* ── Progress bars ────────────────────────────────────────────────── */
QProgressBar {{
    border: 1px solid {_BORDER};
    border-radius: 3px;
    background-color: #E9ECEF;
    min-height: 28px;
    font-size: 12pt;
    font-weight: bold;
    text-align: center;
    /* text hidden — value is shown in an external QLabel */
    color: transparent;
}}
QProgressBar::chunk {{
    background-color: {_SAFE};
    border-radius: 2px;
}}

/* ── Push buttons (default = blue outline) ────────────────────────── */
QPushButton {{
    background-color: #FFFFFF;
    color: {_ACCENT};
    border: 1px solid {_ACCENT};
    border-radius: 3px;
    padding: 6px 20px;
    font-weight: bold;
    letter-spacing: 1px;
}}
QPushButton:hover   {{ background-color: #E7F1FB; }}
QPushButton:pressed {{ background-color: #D0E3F7; }}

/* Danger variant — applied dynamically when worker is running */
QPushButton#btn_danger {{
    color: {_CRIT};
    border-color: {_CRIT};
}}
QPushButton#btn_danger:hover {{ background-color: #FDECEA; }}

/* ── ComboBox ─────────────────────────────────────────────────────── */
QComboBox {{
    background-color: #FFFFFF;
    color: {_TEXT_PRI};
    border: 1px solid {_BORDER};
    border-radius: 3px;
    padding: 4px 8px;
    min-width: 90px;
}}
QComboBox::drop-down {{
    border: none;
    background: #E9ECEF;
    width: 16px;
}}
QComboBox QAbstractItemView {{
    background-color: #FFFFFF;
    color: {_TEXT_PRI};
    selection-background-color: #E7F1FB;
    selection-color: {_ACCENT};
    border: 1px solid {_BORDER};
}}

/* ── Log terminal ─────────────────────────────────────────────────── */
QTextEdit#log_terminal {{
    background-color: #FFFFFF;
    color: {_TEXT_PRI};
    border: 1px solid {_BORDER};
    border-radius: 2px;
    font-family: "Consolas", "Courier New", monospace;
    font-size: 10px;
    padding: 4px;
}}

/* ── Vertical scroll bars ─────────────────────────────────────────── */
QScrollBar:vertical {{
    background: {_BG_MAIN};
    width: 7px;
    margin: 0;
}}
QScrollBar::handle:vertical {{
    background: #B0B8C1;
    border-radius: 3px;
    min-height: 20px;
}}
QScrollBar::add-line:vertical,
QScrollBar::sub-line:vertical {{ height: 0; border: none; }}

/* ── Splitter drag handle ─────────────────────────────────────────── */
QSplitter::handle               {{ background-color: {_BORDER}; width: 2px; }}
QSplitter::handle:hover         {{ background-color: #9AA5B1; }}

/* ── Status bar ───────────────────────────────────────────────────── */
QStatusBar {{
    background-color: #ECEFF1;
    color: {_TEXT_SEC};
    border-top: 1px solid {_BORDER};
    font-size: 10px;
}}

/* ── Menu bar ─────────────────────────────────────────────────────── */
QMenuBar {{
    background-color: #ECEFF1;
    color: {_TEXT_SEC};
    border-bottom: 1px solid {_BORDER};
}}
QMenuBar::item:selected {{ background: #D0E3F7; color: {_TEXT_PRI}; }}
QMenu {{
    background: #FFFFFF;
    color: {_TEXT_PRI};
    border: 1px solid {_BORDER};
}}
QMenu::item:selected {{ background: #E7F1FB; color: {_ACCENT}; }}

/* ── Horizontal separator lines ───────────────────────────────────── */
QFrame[frameShape="4"] {{
    background-color: {_BORDER};
    border: none;
    max-height: 1px;
}}
"""


class TelemetryWidget(QFrame):
    """
    One sensor metric row:  [ NAME ] [████░░░░] [ 950.0 PPM ]. The bar chunk is
    coloured per-metric so an elevated sensor is visible even when the holistic
    risk is at a different level. The bar uses a 0–1000 range for fine movement.
    """

    def __init__(
        self,
        name:      str,
        unit:      str,
        range_min: float,
        range_max: float,
        parent:    Optional[QWidget] = None,
    ) -> None:
        super().__init__(parent)
        self._unit      = unit
        self._range_min = range_min
        self._range_max = range_max

        self.setObjectName("panel")

        row = QHBoxLayout(self)
        row.setContentsMargins(10, 7, 10, 7)
        row.setSpacing(10)

        self._name_lbl = QLabel(name)
        self._name_lbl.setFixedWidth(72)
        self._name_lbl.setStyleSheet(
            f"color: {_TEXT_SEC}; font-size: 10px; letter-spacing: 1px;"
        )

        self._bar = QProgressBar()
        self._bar.setRange(0, 1000)
        self._bar.setFixedHeight(10)
        self._bar.setValue(0)

        # Fixed-width value label prevents layout jitter as numbers change.
        self._val_lbl = QLabel(f"0.0 {unit}")
        self._val_lbl.setFixedWidth(88)
        self._val_lbl.setAlignment(
            Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter
        )
        self._val_lbl.setStyleSheet(
            f"color: {_SAFE}; font-size: 10px; font-weight: bold;"
        )

        row.addWidget(self._name_lbl)
        row.addWidget(self._bar, 1)
        row.addWidget(self._val_lbl)

    def set_value(
        self,
        value: float,
        color: str = _SAFE,
        display_text: Optional[str] = None,
    ) -> None:
        """
        Update bar fill and label. value is clamped to range before computing the
        bar ratio; the raw value is still shown in the label (unless display_text
        is given, e.g. an MM:SS string).
        """
        span    = self._range_max - self._range_min
        clamped = max(self._range_min, min(self._range_max, value))
        ratio   = (clamped - self._range_min) / span if span else 0.0

        self._bar.setValue(int(ratio * 1000))
        self._val_lbl.setText(
            display_text if display_text is not None
            else f"{value:.1f} {self._unit}"
        )
        self._val_lbl.setStyleSheet(
            f"color: {color}; font-size: 10px; font-weight: bold;"
        )
        self._bar.setStyleSheet(
            f"QProgressBar::chunk {{ background-color: {color}; border-radius: 1px; }}"
        )


class RiskScoreWidget(QFrame):
    """Prominent risk-score card: large number + accent bar + level badge, with a
    level-coloured background tint legible from across the room."""

    def __init__(self, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self.setObjectName("panel")

        vbox = QVBoxLayout(self)
        vbox.setContentsMargins(16, 14, 16, 14)
        vbox.setSpacing(8)

        title = QLabel("RISK SCORE")
        title.setAlignment(Qt.AlignmentFlag.AlignCenter)
        title.setStyleSheet(
            f"color: {_TEXT_SEC}; font-size: 10px; letter-spacing: 4px;"
        )

        self._score_lbl = QLabel("--.-")
        self._score_lbl.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._score_lbl.setFont(QFont("Consolas", 72, QFont.Weight.Bold))
        self._score_lbl.setStyleSheet(f"color: {_TEXT_SEC};")

        self._bar = QProgressBar()
        self._bar.setRange(0, 100)
        self._bar.setFixedHeight(6)
        self._bar.setValue(0)
        self._bar.setTextVisible(False)
        self._bar.setStyleSheet(
            f"QProgressBar {{ background: #E9ECEF; border: none; }}"
            f"QProgressBar::chunk {{ background-color: {_TEXT_SEC}; }}"
        )

        self._level_lbl = QLabel("OFFLINE")
        self._level_lbl.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._level_lbl.setStyleSheet(
            f"color: {_TEXT_SEC}; font-size: 15px; "
            f"font-weight: bold; letter-spacing: 5px;"
        )

        vbox.addWidget(title)
        vbox.addWidget(self._score_lbl, 1)
        vbox.addWidget(self._bar)
        vbox.addWidget(self._level_lbl)

    def update_risk(self, score: float, level: str) -> None:
        """Refresh number colour, level badge, bar fill, and card tint in one call."""
        color = LEVEL_COLORS.get(level, _TEXT_SEC)
        tint  = _BG_TINT.get(level, _BG_PANEL)
        icon  = {"Safe": "✓", "Warning": "⚠", "Critical": "✖"}.get(level, "")

        self._score_lbl.setText(f"{score:.1f}")
        self._score_lbl.setStyleSheet(
            f"color: {color}; font-size: 72px; font-weight: bold;"
        )

        self._level_lbl.setText(f"{icon}  {level.upper()}")
        self._level_lbl.setStyleSheet(
            f"color: {color}; font-size: 15px; "
            f"font-weight: bold; letter-spacing: 5px;"
        )

        self._bar.setValue(int(score))
        self._bar.setStyleSheet(
            f"QProgressBar {{ background: #E9ECEF; border: none; border-radius: 2px; }}"
            f"QProgressBar::chunk {{ background-color: {color}; border-radius: 2px; }}"
        )

        self.setStyleSheet(
            f"QFrame#panel {{"
            f"  background-color: {tint};"
            f"  border: 1px solid {color};"
            f"  border-radius: 4px;"
            f"}}"
        )

    def reset(self) -> None:
        """Revert to the neutral offline appearance."""
        self._score_lbl.setText("--.-")
        self._score_lbl.setStyleSheet(f"color: {_TEXT_SEC};")
        self._level_lbl.setText("OFFLINE")
        self._level_lbl.setStyleSheet(
            f"color: {_TEXT_SEC}; font-size: 15px; font-weight: bold; letter-spacing: 5px;"
        )
        self._bar.setValue(0)
        self._bar.setStyleSheet(
            f"QProgressBar {{ background: #E9ECEF; border: none; }}"
            f"QProgressBar::chunk {{ background-color: {_TEXT_SEC}; }}"
        )
        self.setStyleSheet("")   # revert to global QFrame#panel rule


class SensorWorker(QThread):
    """
    Drives the sensor → FIS pipeline on a dedicated thread. QThread is used so its
    signals route through Qt's event loop (queued connections to GUI slots).

    Signals:
      telemetry_ready(gas, hi, ppe, score, level)  — per FIS cycle
      connection_changed(status)                   — only on actual transitions
      log_message(level, message)                  — plain text, formatted by GUI
    """

    telemetry_ready    = pyqtSignal(float, float, float, float, str)
    connection_changed = pyqtSignal(str)
    log_message        = pyqtSignal(str, str)

    def __init__(
        self,
        reader:  ESP32SerialReader,
        parent:  Optional[QWidget] = None,
    ) -> None:
        super().__init__(parent)
        # The reader is owned by the dashboard; the worker only borrows it as the
        # FIS data source. Its start()/stop() lifecycle is managed by the dashboard.
        self._reader   = reader
        self._running  = False

        # Set externally by the YOLO module; float writes are atomic in CPython.
        self._ppe_min: float = 0.0

        # Built inside run() so its 200–500 ms construction cost lands on this
        # thread, not the GUI thread at window startup.
        self._fis: Optional[RiskAssessmentSystem] = None

    def run(self) -> None:
        """Qt entry point on the new thread. Never call directly — use start()."""
        self.log_message.emit("INFO", "Building Fuzzy Inference Engine…")
        self._fis     = RiskAssessmentSystem()
        self._running = True
        self.log_message.emit("INFO", "FIS ready — 27 rules, CoA defuzzification.")

        last_snap_ts = 0.0
        last_status  = ""

        try:
            while self._running and not self.isInterruptionRequested():
                snap = self._reader.get_data()

                # Emit connection state only on transitions (avoid 20 Hz repaints).
                status_val = snap.status.value
                if status_val != last_status:
                    self.connection_changed.emit(status_val)
                    last_status = status_val

                # Run FIS only when a new frame arrived (timestamp advances per frame).
                if snap.frame_count > 0 and snap.timestamp > last_snap_ts:
                    last_snap_ts = snap.timestamp
                    self._run_fis_cycle(snap)

                self.msleep(50)   # 20 Hz poll

        finally:
            self.log_message.emit("INFO", "FIS pipeline stopped.")

    def _run_fis_cycle(self, snap) -> None:
        """Compute one FIS evaluation, drive the actuators, and emit the result."""
        try:
            result = self._fis.compute_risk(
                temp_c  = snap.temp_c,
                hum_pct = snap.humidity_pct,
                gas_ppm = snap.gas_ppm,
                ppe_min = self._ppe_min,
                heat_index_override = snap.heat_index_c,   # reuse reader's HI
            )

            # Feedback loop on the worker thread (serial write never blocks the GUI).
            # Issued every cycle so the ESP32 re-syncs after any reset.
            buzzer, r, g, b = _risk_to_hardware(result.risk_score)
            self._reader.send_hardware_commands(buzzer, r, g, b)

            self.telemetry_ready.emit(
                snap.gas_ppm,
                snap.heat_index_c,
                self._ppe_min,
                result.risk_score,
                result.risk_level,
            )

            self.log_message.emit(
                result.risk_level.upper(),
                (
                    f"Score: {result.risk_score:>5.1f}  "
                    f"GAS: {snap.gas_ppm:>7.1f} PPM  "
                    f"HI: {snap.heat_index_c:>5.1f}°C  "
                    f"PPE: {self._ppe_min:>5.1f} min  "
                    f"#frame={snap.frame_count}"
                ),
            )

        except Exception as exc:
            self.log_message.emit("ERR", f"FIS cycle exception: {exc}")

    def stop(self) -> None:
        """Signal run() to exit and block until the thread finishes."""
        self._running = False
        self.requestInterruption()
        self.quit()
        if not self.wait(3000):
            self.terminate()        # last resort — avoid a hung thread on close
            self.wait()

    def set_ppe_duration(self, minutes: float) -> None:
        """Inject the current non-PPE duration (min) from the YOLO module."""
        self._ppe_min = max(0.0, min(60.0, float(minutes)))


class MainDashboard(QMainWindow):
    """
    Project Shield main window. All Qt widget mutations happen on the GUI thread
    via @pyqtSlot methods; SensorWorker signals arrive through queued connections,
    so no manual synchronisation is needed in any slot.
    """

    def __init__(self, simulate: bool = False) -> None:
        super().__init__()
        title = "Project Shield  ·  OHS Risk Monitor  v1.0"
        if simulate:
            title += "   [SIMULATION MODE]"
        self.setWindowTitle(title)
        self.resize(1280, 820)
        self.setMinimumSize(940, 620)

        # When True, _connect() runs the reader with simulate=True (synthetic frames).
        self._simulate = simulate

        self._worker: Optional[SensorWorker] = None
        self._vision_worker: Optional[VisionWorker] = None  # type: ignore[type-arg]
        # Owned directly so the dashboard can bind per-channel signals and push
        # actuator commands; the worker only borrows it.
        self.serial_reader: Optional[ESP32SerialReader] = None

        # Helmet-compliance tracking from the vision worker's no-helmet timer.
        # Guilty-until-proven-innocent: violation_active flips True on the first
        # 'head' detection and clears only when the timer returns to zero.
        self._ppe_state: dict = {
            "compliant":         True,
            "violation_active":  False,
            "violation_seconds": 0,
            "violation_events":  0,
        }
        # Last rendered banner (state, text) — skip redundant restyles.
        self._ppe_banner_last: Optional[tuple] = None

        # Apply the stylesheet before building widgets so all inherit the theme.
        self.setStyleSheet(DARK_STYLESHEET)

        self._build_ui()
        self._build_menu()
        self._build_status_bar()

    # ── UI construction ───────────────────────────────────────────────

    def _build_ui(self) -> None:
        root = QWidget()
        self.setCentralWidget(root)

        root_vbox = QVBoxLayout(root)
        root_vbox.setContentsMargins(8, 6, 8, 6)
        root_vbox.setSpacing(6)

        root_vbox.addWidget(self._make_top_bar())
        root_vbox.addWidget(self._make_ppe_banner())

        sep = QFrame()
        sep.setFrameShape(QFrame.Shape.HLine)
        root_vbox.addWidget(sep)

        # Horizontal splitter: camera ~62 %, telemetry ~38 %.
        splitter = QSplitter(Qt.Orientation.Horizontal)
        splitter.addWidget(self._make_camera_panel())
        splitter.addWidget(self._make_telemetry_panel())
        splitter.setSizes([790, 470])
        splitter.setChildrenCollapsible(False)
        root_vbox.addWidget(splitter, 1)

        root_vbox.addWidget(self._make_log_terminal())

    def _make_top_bar(self) -> QFrame:
        """Top control strip: branding left, connection controls right."""
        bar = QFrame()
        bar.setObjectName("panel")
        hbox = QHBoxLayout(bar)
        hbox.setContentsMargins(14, 8, 14, 8)
        hbox.setSpacing(12)

        title = QLabel("⬡  OCCUPATIONAL HEALTH AND SAFETY RISK ANALYSIS SYSTEM")
        title.setStyleSheet(
            f"color: {_ACCENT}; font-size: 18px; "
            f"font-weight: bold; letter-spacing: 4px;"
        )

        hbox.addWidget(title)
        hbox.addStretch(1)

        self._status_dot = QLabel("●")
        self._status_dot.setFixedWidth(18)
        self._status_dot.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._status_dot.setStyleSheet(f"color: {_TEXT_SEC}; font-size: 16px;")
        self._status_dot.setToolTip("Serial connection status")

        port_lbl = QLabel("PORT")
        port_lbl.setStyleSheet(f"color: {_TEXT_SEC}; font-size: 10px;")

        self._port_combo = QComboBox()
        self._port_combo.setEditable(True)
        self._port_combo.setFixedWidth(120)
        self._port_combo.setToolTip("Serial port of the ESP32 (e.g. COM3)")
        ports = ESP32SerialReader.list_ports()
        self._port_combo.addItems(ports if ports else ["COM3", "/dev/ttyUSB0", "/dev/ttyACM0"])

        self._connect_btn = QPushButton("CONNECT")
        self._connect_btn.setFixedWidth(118)
        self._connect_btn.clicked.connect(self._on_connect_toggle)

        hbox.addWidget(self._status_dot)
        hbox.addWidget(port_lbl)
        hbox.addWidget(self._port_combo)
        hbox.addWidget(self._connect_btn)

        return bar

    def _make_ppe_banner(self) -> QLabel:
        """Full-width helmet-compliance banner (helmet is the only tracked PPE class)."""
        banner = QLabel()
        banner.setObjectName("ppe_banner")
        banner.setAlignment(Qt.AlignmentFlag.AlignCenter)
        banner.setMinimumHeight(34)
        self._ppe_banner = banner
        self._set_ppe_banner("offline")
        return banner

    def _make_camera_panel(self) -> QFrame:
        """Left panel — the video feed QLabel (painted by update_camera_frame)."""
        panel = QFrame()
        panel.setObjectName("panel")
        vbox = QVBoxLayout(panel)
        vbox.setContentsMargins(8, 8, 8, 8)
        vbox.setSpacing(6)

        title = QLabel("▶  PPE DETECTION")
        title.setObjectName("panel_title")
        vbox.addWidget(title)

        self._camera_label = QLabel()
        self._camera_label.setObjectName("camera_label")
        self._camera_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._camera_label.setText(
            "◉  CAMERA OFFLINE\n\n"
            "YOLOv8 PPE Detection feed will appear here.\n\n"
            "Connect the ESP32 and start the\n"
            "YOLO inference module to begin monitoring."
        )
        self._camera_label.setSizePolicy(
            QSizePolicy.Policy.Expanding,
            QSizePolicy.Policy.Expanding,
        )
        self._camera_label.setMinimumHeight(360)

        vbox.addWidget(self._camera_label, 1)
        return panel

    def _make_telemetry_panel(self) -> QFrame:
        """Right panel — sensor bars + risk card. Ranges mirror the FIS universes."""
        panel = QFrame()
        panel.setObjectName("panel")
        vbox = QVBoxLayout(panel)
        vbox.setContentsMargins(8, 8, 8, 8)
        vbox.setSpacing(8)

        title = QLabel("◈  LIVE SENSOR DATA")
        title.setObjectName("panel_title")
        vbox.addWidget(title)

        self._gas_w = TelemetryWidget(name="GAS", unit="PPM", range_min=0.0, range_max=2500.0)
        self._temp_w = TelemetryWidget(name="TEMP", unit="°C", range_min=0.0, range_max=50.0)
        self._hum_w = TelemetryWidget(name="HUMIDITY", unit="%", range_min=0.0, range_max=100.0)
        self._hi_w = TelemetryWidget(name="HEAT IDX", unit="°C", range_min=20.0, range_max=50.0)
        self._ppe_w = TelemetryWidget(name="PPE DUR", unit="min", range_min=0.0, range_max=60.0)

        vbox.addWidget(self._gas_w)
        vbox.addWidget(self._temp_w)
        vbox.addWidget(self._hum_w)
        vbox.addWidget(self._hi_w)
        vbox.addWidget(self._ppe_w)

        sep = QFrame()
        sep.setFrameShape(QFrame.Shape.HLine)
        vbox.addWidget(sep)

        self._risk_w = RiskScoreWidget()
        vbox.addWidget(self._risk_w, 1)

        return panel

    def _make_log_terminal(self) -> QTextEdit:
        """Fixed-height rolling HTML event log; colours mirror the backend loggers."""
        term = QTextEdit()
        term.setObjectName("log_terminal")
        term.setReadOnly(True)
        term.setMinimumHeight(120)
        term.setMaximumHeight(175)
        term.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOn)
        self._log_terminal = term
        return term

    # ── Menu bar ──────────────────────────────────────────────────────

    def _build_menu(self) -> None:
        mb = self.menuBar()

        file_m = mb.addMenu("File")
        file_m.addAction("Connect / Disconnect", self._on_connect_toggle)
        file_m.addAction("Clear Log",            self._clear_log)
        file_m.addSeparator()
        file_m.addAction("Exit", self.close)

        view_m = mb.addMenu("View")
        view_m.addAction("Show MF Plots…", self._on_show_mf_plots)

        help_m = mb.addMenu("Help")
        help_m.addAction("About Project Shield", self._on_about)

    # ── Status bar ────────────────────────────────────────────────────

    def _build_status_bar(self) -> None:
        self._sb_score = QLabel("Score: --.-")
        self._sb_score.setStyleSheet(f"color: {_TEXT_SEC}; padding-right: 12px;")

        self._sb_conn = QLabel("● OFFLINE")
        self._sb_conn.setStyleSheet(f"color: {_CRIT}; padding-right: 12px;")

        self._sb_clock = QLabel("")
        self._sb_clock.setStyleSheet(f"color: {_TEXT_SEC}; padding-right: 6px;")

        # Persistent simulation badge — stays visible as showMessage() text changes.
        if self._simulate:
            self._sb_sim = QLabel("  ⚙ [SIMULATION MODE]  ")
            self._sb_sim.setStyleSheet(
                f"color: {_WARN}; font-weight: bold; padding-right: 12px;"
            )
            self.statusBar().addWidget(self._sb_sim)

        self.statusBar().addPermanentWidget(self._sb_score)
        self.statusBar().addPermanentWidget(self._sb_conn)
        self.statusBar().addPermanentWidget(self._sb_clock)
        if self._simulate:
            self.statusBar().showMessage(
                "  [SIMULATION MODE] active — press CONNECT to start the "
                "hardware-free mock data loop."
            )
        else:
            self.statusBar().showMessage(
                "  System ready.  Select a serial port and press CONNECT."
            )

        self._clock_timer = QTimer(self)
        self._clock_timer.timeout.connect(self._tick_clock)
        self._clock_timer.start(1000)
        self._tick_clock()

    # ── Qt slots — per-channel sensor values from the reader thread ────
    # Each owns its raw-sensor bar; Heat Index / PPE / risk are owned by
    # _on_telemetry_ready so no widget has two competing writers.

    @pyqtSlot(float)
    def _on_gas_updated(self, gas_ppm: float) -> None:
        self._gas_w.set_value(gas_ppm, _gas_color(gas_ppm))

    @pyqtSlot(float)
    def _on_temp_updated(self, temp_c: float) -> None:
        self._temp_w.set_value(temp_c, _temp_color(temp_c))

    @pyqtSlot(float)
    def _on_hum_updated(self, hum_pct: float) -> None:
        self._hum_w.set_value(hum_pct, _hum_color(hum_pct))

    # ── Qt slots — results from SensorWorker ──────────────────────────

    @pyqtSlot(float, float, float, float, str)
    def _on_telemetry_ready(
        self,
        gas_ppm: float,
        hi_c:    float,
        ppe_min: float,
        score:   float,
        level:   str,
    ) -> None:
        """
        Receive one FIS result. GAS/TEMP/HUMIDITY bars are driven by the reader's
        per-channel signals; here we own the derived Heat Index, PPE, and risk card.
        """
        self._hi_w.set_value(hi_c, _hi_color(hi_c))
        ppe_total = int(ppe_min * 60)
        self._ppe_w.set_value(
            ppe_min, _ppe_color(ppe_min),
            f"{ppe_total // 60:02d}:{ppe_total % 60:02d}",
        )
        self._risk_w.update_risk(score, level)
        self._sb_score.setText(f"Score: {score:.1f}")
        self._sb_score.setStyleSheet(
            f"color: {LEVEL_COLORS.get(level, _TEXT_SEC)}; padding-right: 12px;"
        )

    @pyqtSlot(str)
    def _on_connection_changed(self, status: str) -> None:
        """Update the status dot and status-bar label on state transitions."""
        color_map = {
            "CONNECTED":    _SAFE,
            "STALE":        _WARN,
            "RECONNECTING": _WARN,
            "DISCONNECTED": _CRIT,
        }
        color = color_map.get(status, _TEXT_SEC)

        self._status_dot.setStyleSheet(f"color: {color}; font-size: 16px;")
        self._sb_conn.setStyleSheet(f"color: {color}; padding-right: 12px;")
        self._sb_conn.setText(f"● {status}")

        if status == "CONNECTED":
            self.statusBar().showMessage("  ● Live — receiving sensor data.")
        elif status == "RECONNECTING":
            self.statusBar().showMessage("  ⚠ Serial connection lost — reconnecting…")

    @pyqtSlot(str, str)
    def _on_log_message(self, level: str, message: str) -> None:
        self._append_log(level, message)

    # ── YOLO integration ──────────────────────────────────────────────

    @pyqtSlot(object)
    def update_camera_frame(self, cv_img) -> None:
        """
        Paint a YOLO-annotated BGR frame onto the camera label. Called via a queued
        signal from VisionWorker — never call directly from a non-Qt thread.
        cv_img: numpy.ndarray (H, W, 3) uint8, BGR.
        """
        if cv_img is None:
            return

        rgb = cv2.cvtColor(cv_img, cv2.COLOR_BGR2RGB)

        # QImage borrows the buffer (no copy), so keep `buf` alive until
        # QPixmap.fromImage() below copies from it — otherwise use-after-free.
        h, w, ch = rgb.shape
        buf = rgb.tobytes()
        q_img = QImage(buf, w, h, ch * w, QImage.Format.Format_RGB888)

        # FastTransformation keeps the per-frame GUI cost low on the video hot path.
        pix = QPixmap.fromImage(q_img).scaled(
            self._camera_label.size(),
            Qt.AspectRatioMode.KeepAspectRatio,
            Qt.TransformationMode.FastTransformation,
        )
        self._camera_label.setPixmap(pix)

    @pyqtSlot(float)
    def _on_duration_updated(self, seconds: float) -> None:
        """
        Route the vision worker's no-helmet timer into the FIS pipeline and the
        compliance banner. durationUpdated emits seconds; set_ppe_duration() wants
        minutes. seconds > 0 means a live violation (worker holds a 1.5 s guard).
        """
        minutes = seconds / 60.0
        if self._worker:
            self._worker.set_ppe_duration(minutes)
        total_seconds = int(seconds)
        self._ppe_w.set_value(
            minutes, _ppe_color(minutes),
            f"{total_seconds // 60:02d}:{total_seconds % 60:02d}",
        )
        self._update_ppe_compliance(total_seconds)

    def _update_ppe_compliance(self, seconds: int) -> None:
        """
        Map the no-helmet timer onto the banner + state dict. RED the instant a
        violation appears, GREEN only at zero. Edge transitions logged once.
        """
        violating     = seconds > 0
        was_violating = self._ppe_state["violation_active"]

        self._ppe_state["violation_active"]  = violating
        self._ppe_state["violation_seconds"] = seconds
        self._ppe_state["compliant"]         = not violating

        if violating:
            if not was_violating:
                self._ppe_state["violation_events"] += 1
                self._append_log(
                    "CRITICAL", "PPE VIOLATION — worker without helmet detected."
                )
            mm, ss = divmod(seconds, 60)
            self._set_ppe_banner("violation", f"NO HELMET {mm:02d}:{ss:02d}")
        else:
            if was_violating:
                self._append_log("OK", "PPE compliance restored — helmet detected.")
            self._set_ppe_banner("compliant")

    def _set_ppe_banner(self, state: str, detail: str = "") -> None:
        """
        Render the compliance banner: offline / standby / compliant / violation.
        Skips the restyle when neither state nor text changed.
        """
        spec = {
            "offline":   (_TEXT_SEC, "#ECEFF1", "○  PPE MONITOR OFFLINE"),
            "standby":   (_ACCENT,   "#E7F1FB", "◉  PPE MONITOR ACTIVE — SCANNING…"),
            "compliant": ("#FFFFFF", _SAFE,     "✓  HELMET COMPLIANT — ALL CLEAR"),
            "violation": ("#FFFFFF", _CRIT,     "⚠  NO HELMET — VIOLATION"),
        }
        fg, bg, text = spec.get(state, spec["offline"])
        if detail:
            text = f"{text}   ·   {detail}"

        key = (state, text)
        if key == self._ppe_banner_last:
            return
        self._ppe_banner_last = key

        self._ppe_banner.setText(text)
        self._ppe_banner.setStyleSheet(
            f"background-color: {bg}; color: {fg}; "
            f"font-size: 13px; font-weight: bold; letter-spacing: 3px; "
            f"border-radius: 4px; padding: 6px;"
        )

    # ── Connection management ─────────────────────────────────────────

    def _on_connect_toggle(self) -> None:
        if self._worker and self._worker.isRunning():
            self._disconnect()
        else:
            self._connect()

    def _connect(self) -> None:
        port = self._port_combo.currentText().strip()
        if not port:
            self._append_log("WARN", "No serial port entered.")
            return

        # Own the reader directly so its per-channel signals bind to the GUI and we
        # can push actuator commands on teardown. The SensorWorker borrows it.
        self.serial_reader = ESP32SerialReader(
            port=port, baudrate=115200, simulate=self._simulate
        )
        self.serial_reader.gasUpdated.connect(self._on_gas_updated)
        self.serial_reader.tempUpdated.connect(self._on_temp_updated)
        self.serial_reader.humUpdated.connect(self._on_hum_updated)
        self.serial_reader.start()

        if self._simulate:
            self._append_log(
                "INFO",
                f"SIMULATION MODE — synthetic sensor feed active (port '{port}' "
                "not opened). Telemetry and risk score are mock data.",
            )

        self._worker = SensorWorker(reader=self.serial_reader)
        self._worker.telemetry_ready.connect(self._on_telemetry_ready)
        self._worker.connection_changed.connect(self._on_connection_changed)
        self._worker.log_message.connect(self._on_log_message)
        self._worker.start()

        # Start the vision worker alongside the sensor worker. Isolated in its own
        # try/except: a camera/model failure must not abort the connect or leave
        # the UI half-connected — the FIS pipeline runs sensor-only in that case.
        if _HAS_VISION and VisionWorker is not None:
            try:
                self._vision_worker = VisionWorker(camera_index=0, model_path="best.pt")
                self._vision_worker.frameReady.connect(self.update_camera_frame)
                self._vision_worker.durationUpdated.connect(self._on_duration_updated)
                self._vision_worker.log_message.connect(
                    lambda msg: self._on_log_message("INFO", msg)
                )
                self._vision_worker.start()
                self._set_ppe_banner("standby")
                self._append_log("INFO", "Vision worker started — YOLOv8 helmet detection active.")
            except Exception as exc:
                self._vision_worker = None
                self._set_ppe_banner("offline")
                self._append_log(
                    "WARN", f"Vision worker failed to start ({exc}) — camera feed disabled."
                )
        else:
            self._set_ppe_banner("offline")
            self._append_log("WARN", "vision_module unavailable — camera feed disabled.")

        # Swap button to DISCONNECT style (setObjectName needs an explicit restyle).
        self._connect_btn.setText("DISCONNECT")
        self._connect_btn.setObjectName("btn_danger")
        self._connect_btn.setStyleSheet(
            f"color: {_CRIT}; border: 1px solid {_CRIT}; "
            f"background: #FFFFFF; border-radius: 3px; "
            f"padding: 6px 20px; font-weight: bold; letter-spacing: 1px;"
        )
        self._port_combo.setEnabled(False)
        self._append_log("INFO", f"Connecting to {port} @ 115200 baud…")

    def _disconnect(self) -> None:
        # Stop the vision source first so no durationUpdated reaches the FIS after
        # the sensor worker is torn down.
        if hasattr(self, '_vision_worker') and self._vision_worker is not None:
            for _sig in (self._vision_worker.log_message,
                         self._vision_worker.durationUpdated,
                         self._vision_worker.frameReady):
                try:
                    _sig.disconnect()
                except Exception:
                    pass
            self._vision_worker.stop()
            # A single YOLO inference can outlast the grace period: force-terminate
            # before dropping the ref, else Qt aborts ("destroyed while running").
            if not self._vision_worker.wait(3000):
                self._vision_worker.terminate()
                self._vision_worker.wait()
            self._vision_worker = None

        if self._worker:
            self._append_log("INFO", "Shutting down worker thread…")
            self._worker.stop()
            self._worker = None

        # Tear down the reader. The worker is stopped, so no FIS command can race
        # the safe-off write below.
        if self.serial_reader is not None:
            for _sig in (self.serial_reader.gasUpdated,
                         self.serial_reader.tempUpdated,
                         self.serial_reader.humUpdated):
                try:
                    _sig.disconnect()
                except Exception:
                    pass
            # Fail-safe: silence buzzer + clear LED BEFORE closing the port so a
            # device left mid-CRITICAL doesn't latch its siren on.
            self.serial_reader.send_hardware_commands(0, 0, 0, 0)
            self.serial_reader.stop()
            self.serial_reader = None

        self._connect_btn.setText("CONNECT")
        self._connect_btn.setObjectName("")
        self._connect_btn.setStyleSheet("")
        self._port_combo.setEnabled(True)

        self._risk_w.reset()
        self._ppe_state.update(
            compliant=True, violation_active=False,
            violation_seconds=0, violation_events=0,
        )
        self._set_ppe_banner("offline")
        self._on_connection_changed("DISCONNECTED")
        self.statusBar().showMessage("  Disconnected.  Press CONNECT to reconnect.")
        self._append_log("INFO", "Disconnected.")

    # ── Menu action handlers ──────────────────────────────────────────

    def _clear_log(self) -> None:
        self._log_terminal.clear()
        self._append_log("INFO", "Log cleared.")

    def _on_show_mf_plots(self) -> None:
        """Placeholder for the fuzzy MF visualiser (future task)."""
        self._append_log("INFO", "MF visualiser not yet implemented.")

    def _on_about(self) -> None:
        self._append_log(
            "INFO",
            "Project Shield v1.0  ·  Mamdani FIS + YOLOv8 + ESP32  "
            "·  IoT Occupational Health & Safety Risk Monitor",
        )

    # ── Log terminal ──────────────────────────────────────────────────

    def _append_log(self, level: str, message: str) -> None:
        """
        Append one colour-coded HTML line. message is HTML-escaped (sensor values
        may contain <, >, &). The document is capped at 500 blocks — oldest 50 are
        pruned past that — to keep memory flat during indefinite operation.
        """
        ts = time.strftime("%H:%M:%S")
        lvl_upper = level.upper()

        colour_map = {
            "OK":       _SAFE,
            "SAFE":     _SAFE,
            "INFO":     "#444444",
            "INF":      "#444444",
            "WARNING":  _WARN,
            "WARN":     _WARN,
            "CRITICAL": _CRIT,
            "ERR":      _CRIT,
            "ERROR":    _CRIT,
        }
        lc = colour_map.get(lvl_upper, "#444444")

        safe_msg = _html_lib.escape(message)

        html = (
            f'<span style="color:#252525;">{ts}</span> '
            f'<span style="color:{lc};font-weight:bold;">[{lvl_upper:^8}]</span> '
            f'<span style="color:#888888;">{safe_msg}</span>'
        )

        doc = self._log_terminal.document()
        if doc.blockCount() > 500:
            c = QTextCursor(doc)
            c.movePosition(QTextCursor.MoveOperation.Start)
            c.movePosition(
                QTextCursor.MoveOperation.Down,
                QTextCursor.MoveMode.KeepAnchor,
                50,
            )
            c.removeSelectedText()

        c = self._log_terminal.textCursor()
        c.movePosition(QTextCursor.MoveOperation.End)
        self._log_terminal.setTextCursor(c)
        self._log_terminal.insertHtml(html + "<br>")
        self._log_terminal.ensureCursorVisible()

    # ── Utility / lifecycle ────────────────────────────────────────────

    def _tick_clock(self) -> None:
        self._sb_clock.setText(time.strftime("%Y-%m-%d  %H:%M:%S"))

    def closeEvent(self, event) -> None:
        """Tear down worker threads before Qt destroys widgets (avoids a segfault
        from signals firing at deleted widgets)."""
        self._disconnect()
        event.accept()


# ─────────────────────────────────────────────────────────────────────────────
# Entry point
# ─────────────────────────────────────────────────────────────────────────────

def main() -> None:
    parser = argparse.ArgumentParser(
        prog="main_dashboard.py",
        description="Project Shield — OHS Risk Monitor dashboard.",
    )
    parser.add_argument(
        "--sim", "--simulate",
        dest="simulate",
        action="store_true",
        help="Run without hardware: synthesise sensor data so CONNECT instantly "
             "lights up the telemetry widgets and the Mamdani FIS risk score.",
    )
    # parse_known_args so Qt argv flags (e.g. -platform) still pass through.
    args, _qt_argv = parser.parse_known_args()

    app = QApplication(sys.argv)
    # Fusion gives consistent geometry that stylesheets override cleanly.
    app.setStyle("Fusion")

    preferred = QFont("Consolas", 10)
    if not preferred.exactMatch():
        preferred = QFont("Courier New", 10)
    app.setFont(preferred)

    window = MainDashboard(simulate=args.simulate)
    window.show()

    window._append_log("INFO", "Project Shield OHS Risk Monitor — system initialised.")
    window._append_log(
        "INFO",
        f"Python {sys.version.split()[0]}  ·  PyQt6  "
        f"·  Ports detected: {ESP32SerialReader.list_ports() or ['none']}",
    )
    if args.simulate:
        window._append_log(
            "INFO",
            "Launched with --sim: hardware-free SIMULATION MODE enabled.",
        )

    sys.exit(app.exec())


if __name__ == "__main__":
    main()
