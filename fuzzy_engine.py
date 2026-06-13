"""
fuzzy_engine.py — Mamdani Fuzzy Inference Engine for the OHS risk system.

Maps three antecedents (gas, heat_index, ppe_duration) to a single 0–100 risk
consequent via a full 27-rule base and CoA defuzzification. compute_risk() is the
sole entry point; it returns a frozen RiskResult and fails safe to Critical.

Thread safety: compute_risk() guards the stateful ControlSystemSimulation with
_lock — skfuzzy's simulation object is not thread-safe.
"""

from __future__ import annotations

import math
import sys
import threading
import time
from dataclasses import asdict, dataclass, field
from typing import Dict, List, Optional

import numpy as np
import skfuzzy as fuzz
from skfuzzy import control as ctrl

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


# Universe point counts — balance CoA precision against ~100 ms compute latency.
_N_GAS   = 500    # 0–2500 PPM
_N_PPE   = 300    # 0–60 min
_N_HI    = 300    # 20–50 °C
_N_RISK  = 1000   # 0–100  (higher res for CoA accuracy)

# Inputs are clipped to these before entering the FIS; must match the universes.
_BOUNDS: Dict[str, tuple] = {
    "gas":          (0.0,  2500.0),
    "ppe_duration": (0.0,    60.0),
    "heat_index":   (20.0,   50.0),
}

# Linguistic-label thresholds, aligned with the Safe/Critical MF support edges.
_LEVEL_THRESHOLDS = {"Safe": 40.0, "Warning": 70.0}   # > 70 = Critical

# A safety system must fail safe-→-Critical when computation is impossible.
_FAIL_SAFE_SCORE = 100.0


@dataclass(frozen=True)
class RiskResult:
    """Immutable snapshot of one FIS evaluation; safe to share across threads."""
    risk_score:       float
    risk_level:       str                     # "Safe" | "Warning" | "Critical"
    gas_ppm:          float
    heat_index_c:     float
    ppe_duration_min: float
    activations:      Dict[str, float]        # per-MF μ(x), e.g. {"gas_Moderate": 0.85}
    timestamp:        float = field(default_factory=time.time)
    is_clipped:       bool  = False
    error:            Optional[str] = None

    def to_dict(self) -> Dict:
        return asdict(self)

    def __repr__(self) -> str:
        clip_flag = " [CLIPPED]" if self.is_clipped else ""
        err_flag  = f" [ERR: {self.error}]" if self.error else ""
        return (
            f"RiskResult("
            f"score={self.risk_score:.1f}  "
            f"level={self.risk_level}  "
            f"gas={self.gas_ppm:.0f}ppm  "
            f"hi={self.heat_index_c:.1f}°C  "
            f"ppe={self.ppe_duration_min:.1f}min"
            f"{clip_flag}{err_flag})"
        )


class _FISLogger:
    """Colour-coded [FIS] terminal logger."""
    _TAG = f"{Fore.MAGENTA}{Style.BRIGHT}[FIS] {Style.RESET_ALL}"

    @staticmethod
    def _ts() -> str:
        return f"{Fore.CYAN}{Style.DIM}{time.strftime('%H:%M:%S')}{Style.RESET_ALL}"

    @staticmethod
    def _safe_print(line: str) -> None:
        """
        Degrade glyphs the console codec can't encode (e.g. '→'/'°' on a legacy
        cp1254 Windows console) instead of raising. This logger runs on the
        SensorWorker thread, so an unguarded print could break a FIS cycle.
        """
        try:
            print(line)
        except UnicodeEncodeError:
            enc = getattr(sys.stdout, "encoding", None) or "ascii"
            print(line.encode(enc, errors="replace").decode(enc, errors="replace"))

    def info(self, msg: str) -> None:
        self._safe_print(
            f"{self._ts()} {self._TAG}"
            f"{Fore.CYAN}[INF] {Style.RESET_ALL}"
            f"{Style.DIM}{msg}{Style.RESET_ALL}"
        )

    def warn(self, msg: str) -> None:
        self._safe_print(
            f"{self._ts()} {self._TAG}"
            f"{Fore.YELLOW}{Style.BRIGHT}[WARN]{Style.RESET_ALL} "
            f"{Fore.YELLOW}{msg}{Style.RESET_ALL}"
        )

    def err(self, msg: str) -> None:
        self._safe_print(
            f"{self._ts()} {self._TAG}"
            f"{Fore.RED}{Style.BRIGHT}[ERR] {Style.RESET_ALL}"
            f"{Fore.RED}{msg}{Style.RESET_ALL}"
        )

    @staticmethod
    def _level_color(level: str) -> str:
        return {
            "Safe":     Fore.GREEN  + Style.BRIGHT,
            "Warning":  Fore.YELLOW + Style.BRIGHT,
            "Critical": Fore.RED    + Style.BRIGHT,
        }.get(level, Fore.WHITE)

    def result(self, r: RiskResult) -> None:
        lc  = self._level_color(r.risk_level)
        sep = f"{Style.DIM}{Fore.CYAN}|{Style.RESET_ALL}"
        val = Style.BRIGHT + Fore.WHITE
        dim = Style.DIM    + Fore.WHITE
        rst = Style.RESET_ALL
        clip_tag = f" {Fore.YELLOW}[CLIPPED]{rst}" if r.is_clipped else ""

        self._safe_print(
            f"{self._ts()} {self._TAG}"
            f"{Fore.GREEN}{Style.BRIGHT}[OK]  {rst}"
            f"Score: {lc}{r.risk_score:>5.1f}{rst} "
            f"{lc}[{r.risk_level.upper():^8}]{rst}{clip_tag}  {sep}  "
            f"GAS: {val}{r.gas_ppm:>7.1f}{rst}{dim} PPM {rst}{sep}  "
            f"HI: {val}{r.heat_index_c:>5.1f}{rst}{dim}°C {rst}{sep}  "
            f"PPE: {val}{r.ppe_duration_min:>5.1f}{rst}{dim} min{rst}"
        )


class RiskAssessmentSystem:
    """
    Mamdani FIS for occupational-health risk scoring.

    Antecedents: gas [0,2500 PPM], heat_index [20,50 °C], ppe_duration [0,60 min].
    Consequent:  risk [0,100] (CoA defuzzification). 27 rules cover the full space.
    compute_risk() is thread-safe (guarded by _lock).
    """

    def __init__(self) -> None:
        self._log  = _FISLogger()
        self._lock = threading.Lock()

        self._gas:  ctrl.Antecedent
        self._ppe:  ctrl.Antecedent
        self._hi:   ctrl.Antecedent
        self._risk: ctrl.Consequent
        self._control_system: ctrl.ControlSystem
        self._sim: ctrl.ControlSystemSimulation

        self._build()

    def _build(self) -> None:
        self._log.info("Building Mamdani FIS …")
        try:
            self._init_variables()
            rules = self._init_rules()
            self._control_system = ctrl.ControlSystem(rules)
            self._sim = ctrl.ControlSystemSimulation(self._control_system)
            self._log.info(
                f"FIS ready — 3 antecedents, 1 consequent (CoA), {len(rules)} rules."
            )
        except Exception as exc:
            self._log.err(f"FIS build failed: {exc}  → system will return fail-safe scores")
            self._sim = None

    def _init_variables(self) -> None:
        """
        Define universes and MFs. np.linspace (not arange) guarantees exact
        endpoints, so a clipped edge input can never fall outside the universe.
        """
        gas_u  = np.linspace(0.0,  2500.0, _N_GAS)
        ppe_u  = np.linspace(0.0,    60.0, _N_PPE)
        hi_u   = np.linspace(20.0,   50.0, _N_HI)
        risk_u = np.linspace(0.0,   100.0, _N_RISK)

        self._gas  = ctrl.Antecedent(gas_u,  'gas')
        self._ppe  = ctrl.Antecedent(ppe_u,  'ppe_duration')
        self._hi   = ctrl.Antecedent(hi_u,   'heat_index')
        self._risk = ctrl.Consequent(risk_u, 'risk', defuzzify_method='centroid')

        # Gas (MQ-2, PPM)
        self._gas['Low']      = fuzz.trapmf(self._gas.universe, [0, 0, 300, 600])
        self._gas['Moderate'] = fuzz.gaussmf(self._gas.universe, 900, 250)
        self._gas['High']     = fuzz.trapmf(self._gas.universe, [1200, 1600, 2500, 2500])

        # PPE non-compliance duration (min)
        self._ppe['Short']  = fuzz.trapmf(self._ppe.universe, [0, 0, 5, 15])
        self._ppe['Medium'] = fuzz.gaussmf(self._ppe.universe, 25, 8)
        self._ppe['Long']   = fuzz.trapmf(self._ppe.universe, [35, 45, 60, 60])

        # Heat Index (°C) — Caution centred at 33 °C (OSHA threshold)
        self._hi['Normal']   = fuzz.trapmf(self._hi.universe, [20, 20, 26, 30])
        self._hi['Caution']  = fuzz.gaussmf(self._hi.universe, 33, 4)
        self._hi['Extreme']  = fuzz.trapmf(self._hi.universe, [36, 40, 50, 50])

        # Risk score (0–100)
        self._risk['Safe']     = fuzz.trapmf(self._risk.universe, [0, 0, 25, 40])
        self._risk['Warning']  = fuzz.gaussmf(self._risk.universe, 55, 10)
        self._risk['Critical'] = fuzz.trapmf(self._risk.universe, [70, 85, 100, 100])

    def _init_rules(self) -> List[ctrl.Rule]:
        """
        Build the full 27-rule base (3×3×3), so the FIS can never emit NaN for a
        valid clipped input. heat_index modulates a baseline gas×ppe matrix:
          Normal → baseline; Caution → one severity level up (clamped);
          Extreme → floored at Warning (never Safe under extreme heat).
        """
        g, h, p, r = self._gas, self._hi, self._ppe, self._risk

        S, W, C = 'Safe', 'Warning', 'Critical'
        order = [S, W, C]
        gas_terms = ['Low', 'Moderate', 'High']
        ppe_terms = ['Short', 'Medium', 'Long']

        baseline = {
            'Low':      {'Short': S, 'Medium': S, 'Long': W},
            'Moderate': {'Short': W, 'Medium': W, 'Long': C},
            'High':     {'Short': C, 'Medium': C, 'Long': C},
        }
        thermal = {
            'Normal':  lambda lvl: lvl,
            'Caution': lambda lvl: order[min(order.index(lvl) + 1, 2)],
            'Extreme': lambda lvl: order[max(order.index(lvl), 1)],
        }

        rules: List[ctrl.Rule] = []
        for gt in gas_terms:
            for ht, transform in thermal.items():
                for pt in ppe_terms:
                    out = transform(baseline[gt][pt])
                    rules.append(ctrl.Rule(g[gt] & h[ht] & p[pt], r[out]))
        return rules

    @staticmethod
    def calculate_heat_index(temp_c: float, hum_pct: float) -> float:
        """
        NOAA Heat Index (Steadman/Rothfusz regression, °C), clamped to [20,50].
        The polynomial is only valid above ~27 °C / 40 % RH; below that the
        heat-stress effect is negligible, so the dry-bulb temperature is returned.
        """
        if temp_c < 27.0 or hum_pct < 40.0:
            return round(max(20.0, min(50.0, temp_c)), 2)

        T  = temp_c
        RH = hum_pct
        hi = (
            -8.78469475556
            +  1.61139411     * T
            +  2.33854883889  * RH
            -  0.14611605     * T  * RH
            -  0.012308094    * T  * T
            -  0.0164248277778* RH * RH
            +  0.002211732    * T  * T  * RH
            +  0.00072546     * T  * RH * RH
            -  0.000003582    * T  * T  * RH * RH
        )
        return round(max(20.0, min(50.0, hi)), 2)

    def compute_risk(
        self,
        temp_c:   float,
        hum_pct:  float,
        gas_ppm:  float,
        ppe_min:  float,
        *,
        heat_index_override: Optional[float] = None,
    ) -> RiskResult:
        """
        Run one Mamdani inference cycle. Always returns a valid RiskResult; on any
        failure it fails safe (score 100.0 / Critical). Pass heat_index_override
        (e.g. SensorSnapshot.heat_index_c) to reuse an already-computed HI.
        """
        if self._sim is None:
            self._log.err("FIS simulation not initialised — returning fail-safe CRITICAL score.")
            return RiskResult(
                risk_score       = _FAIL_SAFE_SCORE,
                risk_level       = "Critical",
                gas_ppm          = float(gas_ppm),
                heat_index_c     = float(heat_index_override) if heat_index_override is not None else 25.0,
                ppe_duration_min = float(ppe_min),
                activations      = {},
                error            = "FIS not initialised",
            )

        if heat_index_override is not None:
            raw_hi = float(heat_index_override)
        else:
            raw_hi = self.calculate_heat_index(temp_c, hum_pct)

        # Clip to universe bounds so a sensor glitch (e.g. MQ-2 reading 3000 PPM)
        # cannot reach skfuzzy as an out-of-universe ValueError.
        clipped = False

        def _clip(val: float, key: str) -> float:
            nonlocal clipped
            lo, hi = _BOUNDS[key]
            if not (lo <= val <= hi):
                clipped = True
                return float(np.clip(val, lo, hi))
            return float(val)

        gas_c = _clip(gas_ppm, "gas")
        ppe_c = _clip(ppe_min, "ppe_duration")
        hi_c  = _clip(raw_hi,  "heat_index")

        if clipped:
            self._log.warn(
                f"Input(s) clipped to universe bounds — "
                f"GAS:{gas_ppm:.1f}→{gas_c:.1f}  "
                f"HI:{raw_hi:.1f}→{hi_c:.1f}  "
                f"PPE:{ppe_min:.1f}→{ppe_c:.1f}"
            )

        # The lock serialises writes/compute/reads on the stateful _sim object.
        try:
            with self._lock:
                self._sim.input['gas']          = gas_c
                self._sim.input['heat_index']   = hi_c
                self._sim.input['ppe_duration'] = ppe_c
                self._sim.compute()
                raw_score = float(self._sim.output['risk'])

            if math.isnan(raw_score):
                raise ValueError("Defuzzification returned NaN — no rules fired.")

            score = round(raw_score, 1)

        except Exception as exc:
            self._log.err(f"FIS computation failed: {exc}  → fail-safe CRITICAL")
            return RiskResult(
                risk_score       = _FAIL_SAFE_SCORE,
                risk_level       = "Critical",
                gas_ppm          = gas_c,
                heat_index_c     = hi_c,
                ppe_duration_min = ppe_c,
                activations      = {},
                is_clipped       = clipped,
                error            = str(exc),
            )

        # Read-only MF lookups — no _sim state touched, so computed outside the lock.
        activations = self._compute_activations(gas_c, hi_c, ppe_c)
        level = self._score_to_level(score)

        result = RiskResult(
            risk_score       = score,
            risk_level       = level,
            gas_ppm          = gas_c,
            heat_index_c     = hi_c,
            ppe_duration_min = ppe_c,
            activations      = activations,
            is_clipped       = clipped,
        )
        self._log.result(result)
        return result

    def _compute_activations(
        self,
        gas_val: float,
        hi_val:  float,
        ppe_val: float,
    ) -> Dict[str, float]:
        """Evaluate each MF at the crisp inputs; keyed "<variable>_<term>"."""
        def _mu(variable: ctrl.Antecedent, term: str, val: float) -> float:
            return round(
                float(fuzz.interp_membership(variable.universe, variable[term].mf, val)),
                4,
            )

        return {
            "gas_Low":      _mu(self._gas, 'Low',      gas_val),
            "gas_Moderate": _mu(self._gas, 'Moderate', gas_val),
            "gas_High":     _mu(self._gas, 'High',     gas_val),
            "hi_Normal":    _mu(self._hi,  'Normal',   hi_val),
            "hi_Caution":   _mu(self._hi,  'Caution',  hi_val),
            "hi_Extreme":   _mu(self._hi,  'Extreme',  hi_val),
            "ppe_Short":    _mu(self._ppe, 'Short',    ppe_val),
            "ppe_Medium":   _mu(self._ppe, 'Medium',   ppe_val),
            "ppe_Long":     _mu(self._ppe, 'Long',     ppe_val),
        }

    @staticmethod
    def _score_to_level(score: float) -> str:
        if score <= _LEVEL_THRESHOLDS["Safe"]:
            return "Safe"
        if score <= _LEVEL_THRESHOLDS["Warning"]:
            return "Warning"
        return "Critical"

    def __repr__(self) -> str:
        rules_n = (
            sum(1 for _ in self._control_system.rules)
            if hasattr(self, "_control_system")
            else 0
        )
        return (
            f"RiskAssessmentSystem("
            f"rules={rules_n}  defuzz=centroid  "
            f"vars=gas/heat_index/ppe_duration->risk)"
        )


# Standalone smoke-test: `python fuzzy_engine.py`
if __name__ == "__main__":
    fis = RiskAssessmentSystem()
    print()

    test_cases = [
        (25.0,  50.0,    50.0,  2.0,  "Ideal conditions          → expect Safe"),
        (28.0,  55.0,   400.0, 12.0,  "Mild gas, normal heat     → expect Warning"),
        (35.0,  70.0,   900.0, 25.0,  "Moderate gas, caution HI  → expect Warning/Critical"),
        (38.0,  80.0,  1800.0, 40.0,  "High gas, extreme heat    → expect Critical"),
        (24.0,  45.0,  3000.0, 10.0,  "Out-of-range gas (clip)   → expect Critical"),
        (40.0,  90.0,   100.0, 50.0,  "Extreme heat, long PPE    → expect Critical"),
    ]

    for temp, hum, gas, ppe, desc in test_cases:
        result = fis.compute_risk(temp_c=temp, hum_pct=hum, gas_ppm=gas, ppe_min=ppe)
        # Route through the logger's console-safe printer (cp1254-tolerant).
        _FISLogger._safe_print(f"  {desc}")
        _FISLogger._safe_print(f"    -> {result}\n")
