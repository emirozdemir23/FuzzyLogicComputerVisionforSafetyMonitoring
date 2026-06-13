"""
serial_reader.py — UART communication layer for the ESP32 sensor node.

Maintains a persistent, auto-reconnecting serial link, parses
"GAS:950,TEMP:32.5,HUM:70.0" frames into validated immutable SensorSnapshots,
derives the NOAA Heat Index, and emits per-channel PyQt6 signals. Bad/missing
values fall back to the last known good reading (Data Holding). All I/O runs on a
daemon thread; shared state is guarded by locks.

Usage:
    reader = ESP32SerialReader(port="COM3").start()
    snapshot = reader.get_data()      # always a valid SensorSnapshot
    reader.stop()
"""

from __future__ import annotations

import math
import random
import sys
import threading
import time
from collections import deque
from dataclasses import asdict, dataclass, field
from enum import Enum
from typing import Callable, Dict, List, Optional, Tuple

import serial
import serial.tools.list_ports

from PyQt6.QtCore import QObject, pyqtSignal

# Colorama is optional; degrade to plain text if absent.
try:
    import colorama
    from colorama import Fore, Style
    colorama.init(autoreset=True)
    _HAS_COLOR = True
except ImportError:
    _HAS_COLOR = False

    class _Stub:
        def __getattr__(self, _: str) -> str:
            return ""

    Fore = Style = _Stub()  # type: ignore[assignment]


# Exponential back-off (s) for reconnect; index clamps so it retries every 30 s.
_RECONNECT_DELAYS: Tuple[int, ...] = (1, 2, 4, 8, 16, 30)

# Firmware emits one of these when a sensor is missing/faulty.
_NAN_TOKENS = frozenset({"nan", "n/a", "null", "none", "", "inf", "-inf"})

# Physical plausibility bounds (wider than the FIS universe — catch hardware
# faults like a floating ADC pin reading 9999, not valid extremes).
_VALID_RANGES: Dict[str, Tuple[float, float]] = {
    "GAS":  (0.0,   2500.0),
    "TEMP": (0.0,    50.0),
    "HUM":  (0.0,   100.0),
}

# Risk-neutral Data Holding seed before the first valid frame arrives.
_SAFE_DEFAULTS: Dict[str, float] = {"GAS": 0.0, "TEMP": 25.0, "HUM": 50.0}

# A frame older than this is reported STALE even with the port still open.
_STALE_THRESHOLD_S: float = 2.0

# Micro-yield after an empty read — guarantees no busy-spin even if timeout≈0.
_IDLE_SLEEP_S: float = 0.005

# Hardware-free simulation tuning. Risk-neutral baseline + a mean-reverting
# random walk keeps every value (and the risk score) visibly moving without
# tripping a false alarm.
_SIM_BASELINE: Dict[str, float] = {"GAS": 320.0, "TEMP": 26.0, "HUM": 52.0}
_SIM_JITTER: Dict[str, float] = {"GAS": 6.0, "TEMP": 0.25, "HUM": 0.8}
_SIM_REVERSION: float = 0.1
_SIM_INTERVAL_S: float = 0.5


class ConnectionStatus(str, Enum):
    """str subclass → compares equal to literals and serialises to JSON directly."""
    CONNECTED    = "CONNECTED"
    STALE        = "STALE"
    RECONNECTING = "RECONNECTING"
    DISCONNECTED = "DISCONNECTED"


@dataclass(frozen=True)
class SensorSnapshot:
    """
    Immutable record of one validated reading cycle. frozen=True lets callers hold
    references across threads with no defensive copying. Field names match the FIS
    antecedents in fuzzy_engine.py so the engine consumes this with zero translation.
    """
    gas_ppm:      float = 0.0
    temp_c:       float = 25.0
    humidity_pct: float = 50.0
    heat_index_c: float = 25.0
    timestamp:    float = field(default_factory=time.time)
    status:       ConnectionStatus = ConnectionStatus.DISCONNECTED
    frame_count:  int = 0
    error_count:  int = 0

    def to_dict(self) -> Dict:
        d = asdict(self)
        d["status"] = self.status.value   # plain str, not enum
        return d

    def __repr__(self) -> str:
        return (
            f"SensorSnapshot("
            f"gas={self.gas_ppm:.1f}ppm  "
            f"hi={self.heat_index_c:.1f}°C  "
            f"hum={self.humidity_pct:.1f}%  "
            f"status={self.status.value}  "
            f"#frame={self.frame_count})"
        )


class _UARTLogger:
    """Colour-coded [UART] stdout logger (ok/warn/err/info)."""

    _TAG = f"{Fore.CYAN}{Style.BRIGHT}[UART]{Style.RESET_ALL}"

    @staticmethod
    def _ts() -> str:
        return f"{Fore.CYAN}{Style.DIM}{time.strftime('%H:%M:%S')}{Style.RESET_ALL}"

    @staticmethod
    def _safe_print(line: str) -> None:
        """
        Degrade any glyph the console codec can't encode (e.g. '→'/'°' on a legacy
        cp1254 Windows console) instead of raising — logging must never crash the
        reader thread or a send_hardware_commands() caller.
        """
        try:
            print(line)
        except UnicodeEncodeError:
            enc = getattr(sys.stdout, "encoding", None) or "ascii"
            print(line.encode(enc, errors="replace").decode(enc, errors="replace"))

    def ok(self, msg: str) -> None:
        level = f"{Fore.GREEN}{Style.BRIGHT}[OK]  {Style.RESET_ALL}"
        self._safe_print(f"{self._ts()} {self._TAG} {level}{Fore.WHITE}{msg}{Style.RESET_ALL}")

    def warn(self, msg: str) -> None:
        level = f"{Fore.YELLOW}{Style.BRIGHT}[WARN]{Style.RESET_ALL}"
        self._safe_print(f"{self._ts()} {self._TAG} {level}{Fore.YELLOW}{msg}{Style.RESET_ALL}")

    def err(self, msg: str) -> None:
        level = f"{Fore.RED}{Style.BRIGHT}[ERR] {Style.RESET_ALL}"
        self._safe_print(f"{self._ts()} {self._TAG} {level}{Fore.RED}{msg}{Style.RESET_ALL}")

    def info(self, msg: str) -> None:
        level = f"{Fore.CYAN}[INF] {Style.RESET_ALL}"
        self._safe_print(f"{self._ts()} {self._TAG} {level}{Style.DIM}{msg}{Style.RESET_ALL}")

    def ok_data(self, snap: SensorSnapshot) -> None:
        sep  = f"{Style.DIM}{Fore.CYAN}|{Style.RESET_ALL}"
        val  = Style.BRIGHT + Fore.WHITE
        unit = Style.DIM + Fore.WHITE
        rst  = Style.RESET_ALL

        self._safe_print(
            f"{self._ts()} {self._TAG} "
            f"{Fore.GREEN}{Style.BRIGHT}[OK]  {rst}"
            f"GAS: {val}{snap.gas_ppm:>7.1f}{rst}{unit} PPM {rst}{sep} "
            f"TEMP: {val}{snap.temp_c:>5.1f}{rst}{unit}°C {rst}{sep} "
            f"HUM: {val}{snap.humidity_pct:>5.1f}{rst}{unit}% {rst}{sep} "
            f"HI: {val}{snap.heat_index_c:>5.1f}{rst}{unit}°C {rst}{sep} "
            f"{Style.DIM}Frame #{snap.frame_count}{rst}"
        )


class ESP32SerialReader(QObject):
    """
    Non-blocking, auto-reconnecting serial reader for the ESP32 sensor node.

    A daemon reader thread owns the serial handle, parses frames, and updates the
    shared snapshot/history under self._lock. As a QObject it emits per-channel
    signals; Qt marshals them to GUI-thread slots via queued connections. Outbound
    actuator writes are serialised separately under self._write_lock.
    """

    gasUpdated  = pyqtSignal(float)   # PPM
    tempUpdated = pyqtSignal(float)   # °C
    humUpdated  = pyqtSignal(float)   # %

    def __init__(
        self,
        port: str = "COM3",
        baudrate: int = 115200,
        timeout: float = 1.0,
        history_size: int = 200,
        on_update: Optional[Callable[[SensorSnapshot], None]] = None,
        simulate: bool = False,
    ) -> None:
        """
        timeout   : readline() block limit (s). 1 s detects stale links quickly
                    without spinning the CPU on an idle bus.
        on_update : optional callback fired (on the reader thread) per snapshot.
        simulate  : hardware-free demo — synthesises frames through the same
                    pipeline every 500 ms; serial.Serial is never touched.
        """
        super().__init__()

        self.port      = port
        self.baudrate  = baudrate
        self.timeout   = timeout
        self._simulate = simulate
        self._on_update = on_update
        self._log      = _UARTLogger()

        self._lock     = threading.Lock()
        self._write_lock = threading.Lock()   # serialises outbound writes only
        self._snapshot = SensorSnapshot()      # always valid, never None
        self._history: deque[SensorSnapshot] = deque(maxlen=history_size)

        self._last_valid: Dict[str, float] = dict(_SAFE_DEFAULTS)
        self._frame_count = 0
        self._error_count = 0

        self._stop_event = threading.Event()
        self._thread: Optional[threading.Thread] = None
        # Serial handle is created/destroyed entirely inside the reader thread.
        self._serial: Optional[serial.Serial] = None

    # ── Public API ────────────────────────────────────────────────────────

    def start(self) -> "ESP32SerialReader":
        """Spawn the background reader thread. Returns self for chaining."""
        if self._thread and self._thread.is_alive():
            self._log.warn("start() called on an already-running reader — ignored.")
            return self

        self._stop_event.clear()
        # daemon=True: killed automatically on process exit — no zombie threads.
        self._thread = threading.Thread(
            target=self._read_loop, name="ESP32-SerialReader", daemon=True,
        )
        self._thread.start()
        self._log.info(
            f"Reader thread started → port={self.port}  "
            f"baud={self.baudrate}  timeout={self.timeout}s"
        )
        return self

    def stop(self, join_timeout: float = 3.0) -> None:
        """Signal the reader thread to exit and join it. Safe if never started."""
        self._stop_event.set()
        if self._thread and self._thread.is_alive():
            self._thread.join(timeout=join_timeout)
        self._log.info("Reader thread stopped.")

    def get_data(self) -> SensorSnapshot:
        """
        Thread-safe latest snapshot; never None. Stale detection runs here (not in
        the reader thread) so the result reflects the moment of the call.
        """
        with self._lock:
            snap = self._snapshot

        # Upgrade to STALE outside the lock — building a frozen dataclass touches
        # no shared state.
        if (
            snap.status == ConnectionStatus.CONNECTED
            and (time.time() - snap.timestamp) > _STALE_THRESHOLD_S
        ):
            snap = SensorSnapshot(
                gas_ppm      = snap.gas_ppm,
                temp_c       = snap.temp_c,
                humidity_pct = snap.humidity_pct,
                heat_index_c = snap.heat_index_c,
                timestamp    = snap.timestamp,
                status       = ConnectionStatus.STALE,
                frame_count  = snap.frame_count,
                error_count  = snap.error_count,
            )
        return snap

    def get_history(self) -> List[SensorSnapshot]:
        """Thread-safe copy of the rolling snapshot history (for chart widgets)."""
        with self._lock:
            return list(self._history)

    def send_hardware_commands(self, buzzer_state: int, r: int, g: int, b: int) -> bool:
        """
        Transmit an actuator frame  "BUZZ:<0|1|2>,RGB:<r>_<g>_<b>\\n"  to the ESP32.
        buzzer_state: 0 off / 1 intermittent / 2 siren. All args are clamped.

        Callable from any thread: the handle ref is snapshotted under the GIL, an
        in-flight reconnect can only swap it for None/closed (both absorbed), and
        concurrent callers are serialised by _write_lock. Returns False (logged,
        never raised) if the port is unavailable or the write fails.
        """
        buzz = max(0, min(2, int(buzzer_state)))
        r = max(0, min(255, int(r)))
        g = max(0, min(255, int(g)))
        b = max(0, min(255, int(b)))

        command = f"BUZZ:{buzz},RGB:{r}_{g}_{b}\n"

        # Atomic (GIL-protected) read; local ref stays stable even if the reader
        # thread reassigns self._serial mid-call.
        port = self._serial
        if port is None or not port.is_open:
            self._log.warn(f"TX dropped (port not open): {command.strip()}")
            return False

        with self._write_lock:
            try:
                port.write(command.encode("ascii", errors="ignore"))
                port.flush()   # drain immediately — a safety buzzer can't wait
            except (serial.SerialException, OSError, ValueError) as exc:
                # Cable pulled mid-write — the reader loop detects the same fault
                # and reconnects. Do not crash the caller.
                self._log.err(f"TX failed: {exc}  <-  '{command.strip()}'")
                return False

        self._log.info(f"TX -> {command.strip()}")
        return True

    @property
    def is_running(self) -> bool:
        return bool(self._thread and self._thread.is_alive())

    @staticmethod
    def list_ports() -> List[str]:
        """Enumerate available serial ports (for ESP32 auto-detection)."""
        return [p.device for p in serial.tools.list_ports.comports()]

    def __enter__(self) -> "ESP32SerialReader":
        return self.start()

    def __exit__(self, exc_type, exc_val, exc_tb) -> bool:
        self.stop()
        return False    # never suppress caller exceptions

    def __repr__(self) -> str:
        return (
            f"ESP32SerialReader("
            f"port={self.port!r}  baud={self.baudrate}  running={self.is_running})"
        )

    # ── Reader thread ──────────────────────────────────────────────────────

    def _read_loop(self) -> None:
        """
        Outer connect → read → reconnect loop. Exponential back-off on the connect
        level avoids hammering the OS after a disconnect.

        Both phases catch OSError as well as serial.SerialException: on a USB
        unplug the underlying os.read can raise a bare OSError/PermissionError,
        which is NOT a SerialException subclass on every platform — without this,
        the reader thread would die silently and never reconnect.
        """
        if self._simulate:
            self._simulate_loop()
            return

        reconnect_attempt = 0

        while not self._stop_event.is_set():

            # ── Phase 1: establish connection ─────────────────────────────
            try:
                self._serial = serial.Serial(
                    port=self.port, baudrate=self.baudrate, timeout=self.timeout,
                )
                reconnect_attempt = 0
                self._log.ok(f"Connected  {self.port} @ {self.baudrate} baud")
                # Drop any bytes buffered before open so we don't parse a partial frame.
                self._serial.reset_input_buffer()
                self._set_status(ConnectionStatus.CONNECTED)

            except (serial.SerialException, OSError) as exc:
                delay = _RECONNECT_DELAYS[min(reconnect_attempt, len(_RECONNECT_DELAYS) - 1)]
                reconnect_attempt += 1
                self._set_status(ConnectionStatus.RECONNECTING)
                self._log.err(
                    f"Cannot open {self.port}: {exc}  → retry #{reconnect_attempt} in {delay}s"
                )
                # Interruptible sleep: returns True instantly if stop() is called.
                self._stop_event.wait(delay)
                continue

            # ── Phase 2: read frames until an error or stop ───────────────
            try:
                while not self._stop_event.is_set():
                    raw_bytes = self._serial.readline()

                    if not raw_bytes:
                        # Empty read — timeout on a quiet bus. Interruptible micro-
                        # wait so we never busy-spin yet stay responsive to stop().
                        self._stop_event.wait(_IDLE_SLEEP_S)
                        continue

                    raw_line = raw_bytes.decode("utf-8", errors="replace").strip()
                    if raw_line:
                        self._process_line(raw_line)

            except (serial.SerialException, OSError) as exc:
                # Cable pulled, device reset, or USB suspend.
                self._set_status(ConnectionStatus.RECONNECTING)
                self._log.err(f"Serial error during read: {exc}  → reconnecting…")

            finally:
                # Always release the handle so the next Serial() open succeeds.
                if self._serial and self._serial.is_open:
                    self._serial.close()

        self._set_status(ConnectionStatus.DISCONNECTED)

    def _simulate_loop(self) -> None:
        """
        Hardware-free data source: synthesises an ESP32-shaped text frame and
        pushes it through the normal _process_line pipeline every _SIM_INTERVAL_S,
        so the whole FIS → dashboard stack runs live with a dynamic risk score.
        Each channel does a clamped, mean-reverting random walk.
        """
        self._log.ok(
            "SIMULATION MODE — synthesising sensor frames every "
            f"{int(_SIM_INTERVAL_S * 1000)} ms (no hardware required)"
        )
        self._set_status(ConnectionStatus.CONNECTED)

        current: Dict[str, float] = dict(_SIM_BASELINE)

        while not self._stop_event.is_set():
            segments: List[str] = []
            for channel, baseline in _SIM_BASELINE.items():
                lo, hi = _VALID_RANGES[channel]
                step      = random.uniform(-_SIM_JITTER[channel], _SIM_JITTER[channel])
                reversion = (baseline - current[channel]) * _SIM_REVERSION
                value     = max(lo, min(hi, current[channel] + step + reversion))
                current[channel] = value
                segments.append(f"{channel}:{value:.1f}")

            self._process_line(",".join(segments))
            self._stop_event.wait(_SIM_INTERVAL_S)

        self._set_status(ConnectionStatus.DISCONNECTED)

    # ── Frame processing pipeline ─────────────────────────────────────────

    def _process_line(self, raw_line: str) -> None:
        """parse → validate (+ data hold) → heat index → snapshot → signals/callback."""
        try:
            parsed = self._parse_frame(raw_line)
        except ValueError as exc:
            with self._lock:
                self._error_count += 1
                ec = self._error_count
            self._log.warn(f"Parse error (#{ec}): {exc}  ←  '{raw_line[:60]}'")
            return

        validated, held_fields = self._validate_and_hold(parsed)
        if held_fields:
            self._log.warn(
                f"Data hold applied → {', '.join(held_fields)}  (retained last valid readings)"
            )

        heat_index = self._compute_heat_index(validated["TEMP"], validated["HUM"])

        with self._lock:
            self._frame_count += 1
            self._last_valid.update(validated)
            snap = SensorSnapshot(
                gas_ppm      = validated["GAS"],
                temp_c       = validated["TEMP"],
                humidity_pct = validated["HUM"],
                heat_index_c = heat_index,
                timestamp    = time.time(),
                status       = ConnectionStatus.CONNECTED,
                frame_count  = self._frame_count,
                error_count  = self._error_count,
            )
            self._snapshot = snap
            self._history.append(snap)

        # Log/signals/callback outside the lock to avoid deadlocks.
        self._log.ok_data(snap)

        # Qt queues these onto the GUI thread automatically. Wrapped defensively so
        # a directly-connected slot can never kill the reader loop.
        try:
            self.gasUpdated.emit(snap.gas_ppm)
            self.tempUpdated.emit(snap.temp_c)
            self.humUpdated.emit(snap.humidity_pct)
        except Exception as sig_exc:
            self._log.warn(f"Signal emit raised: {sig_exc}")

        if self._on_update and callable(self._on_update):
            try:
                self._on_update(snap)
            except Exception as cb_exc:
                self._log.warn(f"on_update callback raised: {cb_exc}")

    def _parse_frame(self, line: str) -> Dict[str, float]:
        """
        Parse "GAS:950,TEMP:32.5,HUM:70.0" into a dict of floats. NaN-sentinel
        strings become float('nan'); structural problems raise ValueError so
        _process_line can count them.
        """
        result: Dict[str, float] = {}

        for segment in line.split(","):
            segment = segment.strip()
            if not segment:
                continue

            if ":" not in segment:
                raise ValueError(f"Segment '{segment}' missing key:value separator")

            key, _, raw_val = segment.partition(":")
            key     = key.strip().upper()
            raw_val = raw_val.strip()

            if not key:
                raise ValueError(f"Empty key in segment '{segment}'")

            if raw_val.lower() in _NAN_TOKENS:
                result[key] = float("nan")
                continue

            try:
                result[key] = float(raw_val)
            except ValueError:
                raise ValueError(f"Non-numeric value '{raw_val}' for key '{key}'")

        if not result:
            raise ValueError("Frame parsed to empty dict — blank or malformed line")

        return result

    def _validate_and_hold(
        self,
        parsed: Dict[str, float],
    ) -> Tuple[Dict[str, float], List[str]]:
        """
        Per channel: missing / NaN / out-of-plausibility-range → hold the last
        valid value. Returns (validated dict — never NaN, list of held fields).
        """
        validated: Dict[str, float] = {}
        held: List[str] = []

        for channel, (lo, hi) in _VALID_RANGES.items():
            raw = parsed.get(channel)

            if raw is None:
                validated[channel] = self._last_valid[channel]
                held.append(f"{channel}(missing)")
                continue

            if math.isnan(raw):
                validated[channel] = self._last_valid[channel]
                held.append(f"{channel}(NaN)")
                continue

            if not (lo <= raw <= hi):
                validated[channel] = self._last_valid[channel]
                held.append(f"{channel}(out-of-range: {raw:.1f})")
                continue

            validated[channel] = raw

        return validated, held

    @staticmethod
    def _compute_heat_index(temp_c: float, humidity: float) -> float:
        """
        NOAA Heat Index (Steadman/Rothfusz, °C), clamped to the FIS universe
        [20,50]. Below ~27 °C / 40 % RH the effect is negligible → return dry-bulb.
        """
        if temp_c < 27.0 or humidity < 40.0:
            return round(max(20.0, min(50.0, temp_c)), 2)

        T  = temp_c
        RH = humidity
        hi = (
            -8.78469475556
            +  1.61139411    * T
            +  2.33854883889 * RH
            -  0.14611605    * T  * RH
            -  0.012308094   * T  * T
            -  0.0164248277778 * RH * RH
            +  0.002211732   * T  * T  * RH
            +  0.00072546    * T  * RH * RH
            -  0.000003582   * T  * T  * RH * RH
        )
        return round(max(20.0, min(50.0, hi)), 2)

    def _set_status(self, status: ConnectionStatus) -> None:
        """Overwrite only the connection status in the shared snapshot."""
        with self._lock:
            old = self._snapshot
            self._snapshot = SensorSnapshot(
                gas_ppm      = old.gas_ppm,
                temp_c       = old.temp_c,
                humidity_pct = old.humidity_pct,
                heat_index_c = old.heat_index_c,
                timestamp    = old.timestamp,
                status       = status,
                frame_count  = self._frame_count,
                error_count  = self._error_count,
            )


# Standalone smoke-test: `python serial_reader.py [sim|<port>]`
if __name__ == "__main__":
    import sys

    simulate = len(sys.argv) > 1 and sys.argv[1].lower() in {"sim", "simulate"}

    available = ESP32SerialReader.list_ports()
    print(f"Available ports: {available or ['(none detected)']}")

    port = available[0] if available else "COM3"
    if len(sys.argv) > 1 and not simulate:
        port = sys.argv[1]

    if simulate:
        print("Starting in SIMULATION mode …  (Ctrl-C to quit)\n")
    else:
        print(f"Opening {port} …  (Ctrl-C to quit)\n")

    with ESP32SerialReader(port=port, baudrate=115200, simulate=simulate) as reader:
        try:
            while True:
                time.sleep(1.0)
                snap = reader.get_data()
                if snap.status == ConnectionStatus.STALE:
                    print(f"  [stale data] last frame was {time.time() - snap.timestamp:.1f}s ago")
        except KeyboardInterrupt:
            print("\nStopping.")
