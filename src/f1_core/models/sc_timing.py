"""Real-time Safety Car / VSC timing, lap-profile, and self-exciting (Hawkes) survival model.

Answers four pit-wall questions from any lap t (including Lap 0 pre-race):
1. What is the probability of at least one Safety Car / VSC in the remaining race?
2. What is the probability of a Safety Car / VSC in the next 5 laps?
3. Which future lap is most likely (full first-arrival PMF, mode, median, expected lap)?
4. How do both the remaining-race odds and next-lap profile shift in real time once a
   Safety Car has already occurred (restart bunching / self-excitation decay)?

Trained strictly on 2023-2024 historical races and evaluated out-of-sample on unseen 2025
and 2026 seasons using strictly proper scoring rules (per-lap LogLoss, remaining-race Brier).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import numpy as np
from pydantic import BaseModel, ConfigDict, Field
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from f1_core.core.types import RaceData
from f1_core.metrics import brier_score, log_loss_score
from f1_core.models.sc_hazard import fit_loro_circuit_sc_rates

SC_TIMING_FEATURES: tuple[str, ...] = (
    "is_lap1",
    "is_lap2_3",
    "lap_fraction",
    "is_late_phase",
    "circuit_sc_rate",
    "rainfall",
    "prev_sc_count",
    "restart_excite",
    "pack_tightness",
)

_RESTART_DECAY_TAU = 2.5
DEFAULT_NEURAL_HAWKES_V3_WEIGHTS = (
    Path(__file__).resolve().parents[3] / "outputs" / "neural_hawkes_v3_weights.npz"
)
DEFAULT_NEURAL_HAWKES_V2_WEIGHTS = (
    Path(__file__).resolve().parents[3] / "outputs" / "neural_hawkes_v2_weights.npz"
)


def _sig_np(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -25.0, 25.0)))


def _silu_np(x: np.ndarray) -> np.ndarray:
    return x * _sig_np(x)


@dataclass(frozen=True)
class NeuralHawkesBundle:
    """Zero-dependency pure-NumPy causal GRU residual SC-HAWKES forecaster."""

    xm: np.ndarray
    xs: np.ndarray
    models: tuple[dict[str, np.ndarray], ...]

    @classmethod
    def load(
        cls,
        path: Path | None = None,
    ) -> NeuralHawkesBundle | None:
        cand = path
        if cand is None:
            cand = (
                DEFAULT_NEURAL_HAWKES_V3_WEIGHTS
                if DEFAULT_NEURAL_HAWKES_V3_WEIGHTS.is_file()
                else DEFAULT_NEURAL_HAWKES_V2_WEIGHTS
            )
        if not cand.is_file():
            return None
        with np.load(cand) as raw:
            files = raw.files
            n_m = int(raw["n_models"]) if "n_models" in files else 1
            models: list[dict[str, np.ndarray]] = []
            if "n_models" in files:
                for idx in range(n_m):
                    pfx = f"m{idx}_"
                    models.append(
                        {
                            k[len(pfx) :]: np.array(raw[k], dtype=np.float32)
                            for k in files
                            if k.startswith(pfx)
                        }
                    )
            else:
                models.append(
                    {k[2:]: np.array(raw[k], dtype=np.float32) for k in files if k.startswith("p_")}
                )
            xm = np.array(raw["xm"], dtype=np.float32)
            xs = np.maximum(np.array(raw["xs"], dtype=np.float32), 1e-4)
        return cls(xm=xm, xs=xs, models=tuple(models))

    def _predict_single_probs(
        self,
        p: dict[str, np.ndarray],
        xn: np.ndarray,
        base_logit: np.ndarray,
    ) -> np.ndarray:
        # xn: (B, T, 13), base_logit: (B, T)
        bsz, seq_t, _ = xn.shape
        w_ih = p["gru.weight_ih_l0"]
        w_hh = p["gru.weight_hh_l0"]
        b_ih = p["gru.bias_ih_l0"]
        b_hh = p["gru.bias_hh_l0"]
        hid = w_hh.shape[1]
        h = np.zeros((bsz, hid), dtype=np.float32)
        hs = np.empty((bsz, seq_t, hid), dtype=np.float32)
        x_proj = np.einsum("bti,gi->btg", xn, w_ih) + b_ih[None, None, :]
        for t in range(seq_t):
            h_proj = h @ w_hh.T + b_hh[None, :]
            xr, xz, xn_g = np.split(x_proj[:, t, :], 3, axis=-1)
            hr, hz, hn = np.split(h_proj, 3, axis=-1)
            r = _sig_np(xr + hr)
            z = _sig_np(xz + hz)
            n = np.tanh(xn_g + r * hn)
            h = (1.0 - z) * n + z * h
            hs[:, t, :] = h
        mu = np.mean(hs, axis=-1, keepdims=True)
        var = np.mean((hs - mu) ** 2, axis=-1, keepdims=True)
        hn_ln = ((hs - mu) / np.sqrt(var + 1e-5)) * p["ln.weight"] + p["ln.bias"]
        h1 = _silu_np(hn_ln @ p["head.1.weight"].T + p["head.1.bias"])
        delta = (h1 @ p["head.3.weight"].T + p["head.3.bias"])[..., 0]
        gate = float(np.tanh(float(p["gate"].item())))
        return np.asarray(_sig_np(base_logit + gate * delta), dtype=np.float64)

    def predict_sequence_batch(self, seq_x: np.ndarray, base_logit: np.ndarray) -> np.ndarray:
        """Predict strictly causal per-lap SC probabilities of shape `(B, T)`."""
        xn = ((seq_x.astype(np.float32) - self.xm) / self.xs).astype(np.float32)
        bl = base_logit.astype(np.float32)
        probs = np.zeros_like(bl, dtype=np.float64)
        for m in self.models:
            probs += self._predict_single_probs(m, xn, bl) / float(len(self.models))
        return np.clip(probs, 0.001, 0.65)

    def forecast_future_hazards(
        self,
        base_bundle: SCTimingModelBundle,
        *,
        circuit: str,
        current_lap: int,
        total_laps: int,
        rainfall: int = 0,
        prev_sc_count: int = 0,
        laps_since_last_sc: int | None = None,
        pack_tightness: float = 0.35,
        history_seq: np.ndarray | None = None,
    ) -> list[float]:
        """Project strictly causal per-lap SC odds for laps `current_lap+1 .. total_laps`."""
        n_rem = max(0, total_laps - current_lap)
        if n_rem == 0:
            return []
        c_rate = base_bundle.circuit_sc_rates.get(circuit, base_bundle.global_lap_rate)
        seq_rows: list[np.ndarray] = []
        base_logits: list[float] = []
        if history_seq is not None and len(history_seq) > 0:
            for row in history_seq:
                seq_rows.append(np.asarray(row, dtype=np.float32))
                # Any finite history row uses unit placeholder logit before future slice
                base_logits.append(0.0)
        n_hist = len(seq_rows)
        for idx, lap in enumerate(range(current_lap + 1, total_laps + 1)):
            eff_since = (
                (laps_since_last_sc + idx + 1)
                if (prev_sc_count > 0 and laps_since_last_sc is not None)
                else None
            )
            base_x = _feature_row(
                lap=lap,
                total_laps=total_laps,
                circuit_sc_rate=c_rate,
                rainfall=rainfall,
                prev_sc_count=prev_sc_count,
                laps_since_sc=eff_since,
                pack_tightness=pack_tightness,
            )
            p_base = base_bundle.per_lap_prob(
                lap=lap,
                total_laps=total_laps,
                circuit=circuit,
                rainfall=rainfall,
                prev_sc_count=prev_sc_count,
                laps_since_sc=eff_since,
                pack_tightness=pack_tightness,
            )
            p_clip = float(np.clip(p_base, 1e-5, 1.0 - 1e-5))
            base_logits.append(math.log(p_clip / (1.0 - p_clip)))
            pt = float(np.clip(pack_tightness, 0.0, 1.0))
            seq_rows.append(
                np.concatenate(
                    [base_x.astype(np.float32), np.array([pt, 0.0, 0.0, 0.0], dtype=np.float32)]
                )
            )
        seq_arr = np.stack(seq_rows, axis=0)[None, :, :]
        bl_arr = np.asarray(base_logits, dtype=np.float32)[None, :]
        pred = self.predict_sequence_batch(seq_arr, bl_arr)[0, n_hist:]
        return [float(v) for v in pred]


class LapHazardPoint(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    lap: int = Field(ge=1)
    per_lap_prob: float = Field(ge=0.0, le=1.0)
    first_arrival_prob: float = Field(ge=0.0, le=1.0)
    cum_prob_by_lap: float = Field(ge=0.0, le=1.0)


class SafetyCarForecast(BaseModel):
    """Real-time Safety Car / VSC forecast conditioned on current lap and prior SC state."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    circuit: str
    current_lap: int = Field(ge=0)
    total_laps: int = Field(ge=1)
    prev_sc_count: int = Field(ge=0)
    laps_since_last_sc: int | None = None
    rainfall: int = Field(ge=0, le=1)
    circuit_prior_rate: float = Field(ge=0.0, le=1.0)
    prob_any_remaining: float = Field(ge=0.0, le=1.0)
    prob_next_5_laps: float = Field(ge=0.0, le=1.0)
    expected_remaining_sc: float = Field(ge=0.0)
    most_likely_lap: int | None = None
    median_next_lap: int | None = None
    expected_next_lap: float | None = None
    lap_profile: list[LapHazardPoint]


class SCTimingSplitMetrics(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    split: str
    n_races: int
    n_laps: int
    const_lap_logloss: float
    circuit_lap_logloss: float
    hawkes_lap_logloss: float
    gbdt_lap_logloss: float
    const_rem_brier: float
    hawkes_rem_brier: float
    gbdt_rem_brier: float


class SCTimingBenchmarkReport(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    promoted_model: Literal["SC-HAWKES", "SC-GBDT", "SC-CIRCUIT"]
    verdict: str
    split_2025: SCTimingSplitMetrics
    split_2026: SCTimingSplitMetrics
    summary_note: str


@dataclass(frozen=True)
class _LapSCTarget:
    split: str
    race_label: str
    lap: int
    total_laps: int
    x: np.ndarray
    y_sc_this_lap: int
    y_any_remaining: int


def _feature_row(
    *,
    lap: int,
    total_laps: int,
    circuit_sc_rate: float,
    rainfall: int,
    prev_sc_count: int,
    laps_since_sc: int | None,
    pack_tightness: float = 0.35,
) -> np.ndarray:
    is_lap1 = 1.0 if lap == 1 else 0.0
    is_lap2_3 = 1.0 if lap in (2, 3) else 0.0
    lap_frac = float(np.clip(lap / float(max(total_laps, 1)), 0.0, 1.0))
    is_late = 1.0 if lap_frac >= 0.65 else 0.0
    excite = (
        math.exp(-float(max(1, laps_since_sc)) / _RESTART_DECAY_TAU)
        if (prev_sc_count > 0 and laps_since_sc is not None and laps_since_sc <= 8)
        else 0.0
    )
    return np.array(
        [
            is_lap1,
            is_lap2_3,
            lap_frac,
            is_late,
            float(np.clip(circuit_sc_rate, 0.0, 0.25)),
            1.0 if rainfall > 0 else 0.0,
            float(min(prev_sc_count, 3)),
            excite,
            float(np.clip(pack_tightness, 0.0, 1.0)),
        ],
        dtype=np.float64,
    )


def _extract_sc_lap_intervals(race: RaceData) -> list[tuple[int, int]]:
    leader_ts: dict[int, float] = {}
    for lp in race.laps:
        prev = leader_ts.get(lp.lap_number)
        if prev is None or lp.finish_ts < prev:
            leader_ts[lp.lap_number] = lp.finish_ts
    intervals: list[tuple[int, int]] = []
    for iv in race.neutralized:
        if iv.kind not in ("SC", "VSC"):
            continue
        start_lap = min(
            (lap_num for lap_num, ts in leader_ts.items() if ts >= iv.start_ts),
            default=1,
        )
        end_lap = max(
            (lap_num for lap_num, ts in leader_ts.items() if ts <= iv.end_ts),
            default=start_lap,
        )
        intervals.append((start_lap, max(start_lap, end_lap)))
    intervals.sort()
    return intervals


def _build_lap_targets(
    races: list[RaceData],
    circuit_rates: dict[str, float],
    global_rate: float,
    race_rates: dict[str, float] | None = None,
) -> list[_LapSCTarget]:
    rows: list[_LapSCTarget] = []
    for race in races:
        if race.total_laps < 10 or not race.laps:
            continue
        race_label = f"{race.spec.year}_{race.spec.circuit}"
        c_rate = (
            race_rates.get(race_label, circuit_rates.get(race.circuit, global_rate))
            if race_rates is not None
            else circuit_rates.get(race.circuit, global_rate)
        )
        rain_by_lap: dict[int, int] = {}
        finishes_by_lap: dict[int, list[float]] = {}
        for lp in race.laps:
            if lp.rainfall > 0:
                rain_by_lap[lp.lap_number] = 1
            finishes_by_lap.setdefault(lp.lap_number, []).append(lp.finish_ts)
        pack_by_lap: dict[int, float] = {}
        for lnum, ts_list in finishes_by_lap.items():
            if len(ts_list) >= 4:
                s_ts = sorted(ts_list)
                tight = sum(
                    1 for idx in range(1, len(s_ts)) if 0.0 <= (s_ts[idx] - s_ts[idx - 1]) <= 1.5
                )
                pack_by_lap[lnum] = float(tight / (len(s_ts) - 1))

        sc_intervals = _extract_sc_lap_intervals(race)
        sc_starts = {s for s, _ in sc_intervals}
        active_neut_laps: set[int] = set()
        for s, e in sc_intervals:
            for l_num in range(s + 1, e + 1):
                active_neut_laps.add(l_num)

        prev_sc_count = 0
        last_sc_end: int | None = None
        for lap in range(1, race.total_laps + 1):
            if lap not in active_neut_laps:
                rain_now = rain_by_lap.get(max(1, lap - 1), 0)
                laps_since = (lap - last_sc_end) if last_sc_end is not None else None
                pack_t = 0.65 if lap == 1 else pack_by_lap.get(max(1, lap - 1), 0.35)
                x = _feature_row(
                    lap=lap,
                    total_laps=race.total_laps,
                    circuit_sc_rate=c_rate,
                    rainfall=rain_now,
                    prev_sc_count=prev_sc_count,
                    laps_since_sc=laps_since,
                    pack_tightness=pack_t,
                )
                y_now = 1 if lap in sc_starts else 0
                y_rem = 1 if any(s >= lap for s in sc_starts) else 0
                rows.append(
                    _LapSCTarget(
                        split=race.spec.split,
                        race_label=race_label,
                        lap=lap,
                        total_laps=race.total_laps,
                        x=x,
                        y_sc_this_lap=y_now,
                        y_any_remaining=y_rem,
                    )
                )
            for s, e in sc_intervals:
                if e == lap:
                    prev_sc_count += 1
                    last_sc_end = e
                elif s == lap and e == s:
                    # Single-lap VSC already counted by e == lap above
                    pass
    return rows


class SCTimingModelBundle(BaseModel):
    """Serializable, pure-math Hawkes Safety Car timing model ready for Python & JS/WASM."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    global_lap_rate: float
    circuit_sc_rates: dict[str, float]
    feature_names: tuple[str, ...] = SC_TIMING_FEATURES
    scaler_mean: list[float]
    scaler_scale: list[float]
    coef: list[float]
    intercept: float
    restart_decay_tau: float = _RESTART_DECAY_TAU

    def per_lap_prob(
        self,
        *,
        lap: int,
        total_laps: int,
        circuit: str,
        rainfall: int = 0,
        prev_sc_count: int = 0,
        laps_since_sc: int | None = None,
        pack_tightness: float = 0.35,
    ) -> float:
        c_rate = self.circuit_sc_rates.get(circuit, self.global_lap_rate)
        x = _feature_row(
            lap=lap,
            total_laps=total_laps,
            circuit_sc_rate=c_rate,
            rainfall=rainfall,
            prev_sc_count=prev_sc_count,
            laps_since_sc=laps_since_sc,
            pack_tightness=pack_tightness,
        )
        z = self.intercept
        for i in range(min(len(self.coef), len(x))):
            sc = self.scaler_scale[i] if self.scaler_scale[i] > 1e-9 else 1.0
            z += self.coef[i] * ((float(x[i]) - self.scaler_mean[i]) / sc)
        p = 1.0 / (1.0 + math.exp(-max(-20.0, min(20.0, z))))
        return float(max(0.001, min(0.65, p)))

    def forecast(
        self,
        *,
        circuit: str,
        current_lap: int,
        total_laps: int,
        rainfall: int = 0,
        prev_sc_count: int = 0,
        laps_since_last_sc: int | None = None,
        pack_tightness: float = 0.35,
        neural_hawkes: NeuralHawkesBundle | None = None,
        history_seq: np.ndarray | None = None,
    ) -> SafetyCarForecast:
        """Forecast remaining-race SC odds and lap-by-lap next-SC distribution from current_lap."""
        c_rate = self.circuit_sc_rates.get(circuit, self.global_lap_rate)
        if current_lap >= total_laps:
            return SafetyCarForecast(
                circuit=circuit,
                current_lap=current_lap,
                total_laps=total_laps,
                prev_sc_count=prev_sc_count,
                laps_since_last_sc=laps_since_last_sc,
                rainfall=rainfall,
                circuit_prior_rate=round(c_rate, 5),
                prob_any_remaining=0.0,
                prob_next_5_laps=0.0,
                expected_remaining_sc=0.0,
                most_likely_lap=None,
                median_next_lap=None,
                expected_next_lap=None,
                lap_profile=[],
            )

        surv = 1.0
        surv_5 = 1.0
        exp_count = 0.0
        profile: list[LapHazardPoint] = []
        best_lap: int | None = None
        best_pmf = -1.0
        neural_probs = (
            neural_hawkes.forecast_future_hazards(
                self,
                circuit=circuit,
                current_lap=current_lap,
                total_laps=total_laps,
                rainfall=rainfall,
                prev_sc_count=prev_sc_count,
                laps_since_last_sc=laps_since_last_sc,
                pack_tightness=pack_tightness,
                history_seq=history_seq,
            )
            if neural_hawkes is not None
            else None
        )

        for idx, lap in enumerate(range(current_lap + 1, total_laps + 1)):
            eff_since = (
                (laps_since_last_sc + idx + 1)
                if (prev_sc_count > 0 and laps_since_last_sc is not None)
                else None
            )
            if neural_probs is not None and idx < len(neural_probs):
                h = float(neural_probs[idx])
            else:
                h = self.per_lap_prob(
                    lap=lap,
                    total_laps=total_laps,
                    circuit=circuit,
                    rainfall=rainfall,
                    prev_sc_count=prev_sc_count,
                    laps_since_sc=eff_since,
                    pack_tightness=pack_tightness,
                )
            pmf = surv * h
            surv *= 1.0 - h
            if idx < 5:
                surv_5 *= 1.0 - h
            exp_count += h
            cum_prob = 1.0 - surv
            if pmf > best_pmf:
                best_pmf = pmf
                best_lap = lap
            profile.append(
                LapHazardPoint(
                    lap=lap,
                    per_lap_prob=round(h, 5),
                    first_arrival_prob=round(pmf, 5),
                    cum_prob_by_lap=round(cum_prob, 5),
                )
            )

        prob_any = 1.0 - surv
        prob_5 = 1.0 - surv_5
        median_lap: int | None = None
        expected_lap: float | None = None
        if prob_any > 1e-6:
            half_mass = 0.5 * prob_any
            running = 0.0
            weighted_sum = 0.0
            for pt in profile:
                running += pt.first_arrival_prob
                weighted_sum += pt.lap * pt.first_arrival_prob
                if median_lap is None and running >= half_mass:
                    median_lap = pt.lap
            expected_lap = round(weighted_sum / prob_any, 1)

        return SafetyCarForecast(
            circuit=circuit,
            current_lap=current_lap,
            total_laps=total_laps,
            prev_sc_count=prev_sc_count,
            laps_since_last_sc=laps_since_last_sc,
            rainfall=rainfall,
            circuit_prior_rate=round(c_rate, 5),
            prob_any_remaining=round(prob_any, 4),
            prob_next_5_laps=round(prob_5, 4),
            expected_remaining_sc=round(exp_count, 3),
            most_likely_lap=best_lap,
            median_next_lap=median_lap,
            expected_next_lap=expected_lap,
            lap_profile=profile,
        )


def fit_sc_timing_bundle(
    train_races: list[RaceData],
    *,
    shrink_k: float = 150.0,
    race_weights: dict[int, float] | None = None,
) -> SCTimingModelBundle:
    """Train SC-HAWKES strictly on the given training races (zero holdout access)."""
    loro_rates, full_rates, global_rate = fit_loro_circuit_sc_rates(train_races, shrink_k=shrink_k)
    train_rows = _build_lap_targets(train_races, full_rates, global_rate, race_rates=loro_rates)

    x_train = np.vstack([r.x for r in train_rows])
    y_train = np.array([r.y_sc_this_lap for r in train_rows], dtype=int)
    sample_weight: np.ndarray | None = None
    if race_weights is not None:
        sk_by_label = {f"{r.spec.year}_{r.spec.circuit}": r.spec.session_key for r in train_races}
        sample_weight = np.array(
            [race_weights.get(sk_by_label.get(r.race_label, -1), 1.0) for r in train_rows],
            dtype=float,
        )

    hawkes_pipe = Pipeline(
        [
            ("scale", StandardScaler()),
            ("clf", LogisticRegression(C=0.25, max_iter=500)),
        ]
    )
    if sample_weight is not None:
        hawkes_pipe.fit(x_train, y_train, clf__sample_weight=sample_weight)
    else:
        hawkes_pipe.fit(x_train, y_train)

    scaler = hawkes_pipe.named_steps["scale"]
    clf = hawkes_pipe.named_steps["clf"]
    if not isinstance(scaler, StandardScaler) or not isinstance(clf, LogisticRegression):
        raise TypeError("Unexpected pipeline step types in SC-HAWKES model")
    if scaler.mean_ is None or scaler.scale_ is None:
        raise RuntimeError("StandardScaler was not fitted")
    mean_arr = np.asarray(scaler.mean_, dtype=float)
    scale_arr = np.asarray(scaler.scale_, dtype=float)
    return SCTimingModelBundle(
        global_lap_rate=round(global_rate, 6),
        circuit_sc_rates={k: round(v, 6) for k, v in full_rates.items()},
        scaler_mean=[round(float(v), 6) for v in mean_arr],
        scaler_scale=[round(float(v), 6) for v in scale_arr],
        coef=[round(float(v), 6) for v in clf.coef_[0]],
        intercept=round(float(clf.intercept_[0]), 6),
    )


def fit_and_benchmark_sc_timing(
    races: list[RaceData],
    *,
    shrink_k: float = 150.0,
) -> tuple[SCTimingModelBundle, SCTimingBenchmarkReport]:
    """Train SC-HAWKES strictly on train_2024 and benchmark on unseen 2025 & 2026."""
    train_races = [r for r in races if r.spec.split == "train_2024"]
    races_2025 = [r for r in races if r.spec.split == "holdout_2025"]
    races_2026 = [r for r in races if r.spec.split == "reg_shift_2026"]

    loro_rates, full_rates, global_rate = fit_loro_circuit_sc_rates(train_races, shrink_k=shrink_k)
    train_rows = _build_lap_targets(train_races, full_rates, global_rate, race_rates=loro_rates)
    rows_2025 = _build_lap_targets(races_2025, full_rates, global_rate)
    rows_2026 = _build_lap_targets(races_2026, full_rates, global_rate)

    x_train = np.vstack([r.x for r in train_rows])
    y_train = np.array([r.y_sc_this_lap for r in train_rows], dtype=int)
    const_p = float(np.clip(np.mean(y_train), 1e-4, 0.5))

    hawkes_pipe = Pipeline(
        [
            ("scale", StandardScaler()),
            ("clf", LogisticRegression(C=0.25, max_iter=500)),
        ]
    )
    hawkes_pipe.fit(x_train, y_train)

    gbdt = HistGradientBoostingClassifier(
        max_depth=3,
        min_samples_leaf=25,
        learning_rate=0.03,
        max_iter=80,
        l2_regularization=5.0,
        random_state=42,
    )
    gbdt.fit(x_train, y_train)

    scaler = hawkes_pipe.named_steps["scale"]
    clf = hawkes_pipe.named_steps["clf"]
    if not isinstance(scaler, StandardScaler) or not isinstance(clf, LogisticRegression):
        raise TypeError("Unexpected pipeline step types in SC-HAWKES model")
    if scaler.mean_ is None or scaler.scale_ is None:
        raise RuntimeError("StandardScaler was not fitted")
    mean_arr = np.asarray(scaler.mean_, dtype=float)
    scale_arr = np.asarray(scaler.scale_, dtype=float)
    bundle = SCTimingModelBundle(
        global_lap_rate=round(global_rate, 6),
        circuit_sc_rates={k: round(v, 6) for k, v in full_rates.items()},
        scaler_mean=[round(float(v), 6) for v in mean_arr],
        scaler_scale=[round(float(v), 6) for v in scale_arr],
        coef=[round(float(v), 6) for v in clf.coef_[0]],
        intercept=round(float(clf.intercept_[0]), 6),
    )

    def _eval_split(
        split_name: str, split_races: list[RaceData], split_rows: list[_LapSCTarget]
    ) -> SCTimingSplitMetrics:
        x_ev = np.vstack([r.x for r in split_rows])
        y_lap = np.array([r.y_sc_this_lap for r in split_rows], dtype=float)
        y_rem = np.array([r.y_any_remaining for r in split_rows], dtype=float)

        p_const = np.full_like(y_lap, const_p)
        p_circ = np.clip(x_ev[:, 4], 1e-4, 0.5)
        p_hawkes = np.clip(hawkes_pipe.predict_proba(x_ev)[:, 1], 1e-4, 0.8)
        p_gbdt = np.clip(gbdt.predict_proba(x_ev)[:, 1], 1e-4, 0.8)

        # Remaining-race survival probability for each observation row
        rem_laps = np.array([max(1, r.total_laps - r.lap + 1) for r in split_rows], dtype=float)
        p_rem_const = 1.0 - (1.0 - const_p) ** rem_laps

        # Group by race to compute exact product survival for Hawkes and GBDT
        by_race: dict[str, list[int]] = {}
        for idx, row in enumerate(split_rows):
            by_race.setdefault(row.race_label, []).append(idx)
        p_rem_hawkes = np.zeros_like(y_rem)
        p_rem_gbdt = np.zeros_like(y_rem)
        for idxs in by_race.values():
            s_h = 1.0
            s_g = 1.0
            for idx in reversed(idxs):
                s_h *= 1.0 - float(p_hawkes[idx])
                s_g *= 1.0 - float(p_gbdt[idx])
                p_rem_hawkes[idx] = 1.0 - s_h
                p_rem_gbdt[idx] = 1.0 - s_g

        return SCTimingSplitMetrics(
            split=split_name,
            n_races=len(split_races),
            n_laps=len(split_rows),
            const_lap_logloss=round(log_loss_score(y_lap, p_const), 5),
            circuit_lap_logloss=round(log_loss_score(y_lap, p_circ), 5),
            hawkes_lap_logloss=round(log_loss_score(y_lap, p_hawkes), 5),
            gbdt_lap_logloss=round(log_loss_score(y_lap, p_gbdt), 5),
            const_rem_brier=round(brier_score(y_rem, p_rem_const), 4),
            hawkes_rem_brier=round(brier_score(y_rem, p_rem_hawkes), 4),
            gbdt_rem_brier=round(brier_score(y_rem, p_rem_gbdt), 4),
        )

    m25 = _eval_split("holdout_2025", races_2025, rows_2025)
    m26 = _eval_split("reg_shift_2026", races_2026, rows_2026)

    hawkes_beats_const = (
        m25.hawkes_lap_logloss < m25.const_lap_logloss
        and m26.hawkes_lap_logloss < m26.const_lap_logloss
    )
    hawkes_beats_gbdt = (
        m25.hawkes_lap_logloss <= m25.gbdt_lap_logloss
        and m26.hawkes_lap_logloss <= m26.gbdt_lap_logloss
    )
    promoted: Literal["SC-HAWKES", "SC-GBDT", "SC-CIRCUIT"] = (
        "SC-HAWKES" if hawkes_beats_const and hawkes_beats_gbdt else "SC-CIRCUIT"
    )
    verdict = "PASSED" if promoted == "SC-HAWKES" else "CONDITIONAL"
    report = SCTimingBenchmarkReport(
        promoted_model=promoted,
        verdict=verdict,
        split_2025=m25,
        split_2026=m26,
        summary_note=(
            f"SC-HAWKES lap LogLoss: {m25.hawkes_lap_logloss:.5f} vs const "
            f"{m25.const_lap_logloss:.5f} / GBDT {m25.gbdt_lap_logloss:.5f} in 2025; "
            f"{m26.hawkes_lap_logloss:.5f} vs const {m26.const_lap_logloss:.5f} / "
            f"GBDT {m26.gbdt_lap_logloss:.5f} in 2026."
        ),
    )
    return bundle, report


def save_sc_timing_bundle(bundle: SCTimingModelBundle, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(bundle.model_dump_json(indent=2), encoding="utf-8")


def load_sc_timing_bundle(path: Path) -> SCTimingModelBundle:
    return SCTimingModelBundle.model_validate_json(path.read_text(encoding="utf-8"))
