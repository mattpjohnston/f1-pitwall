"""Strictly causal overtaking probability and blocked-lap traffic-delay ML models."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
from pydantic import BaseModel, ConfigDict, Field
from scipy.optimize import minimize
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from f1_core.core.types import LapRecord, RaceData
from f1_core.metrics import (
    brier_score,
    cluster_bootstrap_binary_diff,
    cluster_bootstrap_regression_diff,
    ece_score,
    log_loss_score,
)
from f1_core.models.pace_bayes import HierarchicalOnlineForecaster, PriorParams

BATTLE_FEATURE_NAMES: tuple[str, ...] = (
    "gap_start_s",
    "clean_pace_delta_s",
    "tyre_age_delta",
    "compound_pace_delta_s",
    "st_speed_delta_kph",
    "defender_in_drs_train",
    "defender_gap_ahead_s",
    "in_drs_range",
    "circuit_overtake_rate",
    "lap_fraction",
    "rainfall",
)

PASS_BASELINE_FEATURES: tuple[str, ...] = (
    "gap_start_s",
    "clean_pace_delta_s",
    "tyre_age_delta",
)

DELAY_BASELINE_FEATURES: tuple[str, ...] = (
    "gap_start_s",
    "clean_pace_delta_s",
)

_PASS_BASELINE_IDX: tuple[int, ...] = tuple(
    BATTLE_FEATURE_NAMES.index(name) for name in PASS_BASELINE_FEATURES
)
_DELAY_BASELINE_IDX: tuple[int, ...] = tuple(
    BATTLE_FEATURE_NAMES.index(name) for name in DELAY_BASELINE_FEATURES
)

DELAY_TRAIN_CLIP_LO = -3.0
DELAY_TRAIN_CLIP_HI = 6.0


class BattleFeatures(BaseModel):
    """Strictly causal pre-lap feature vector for an attacker-defender battle."""

    model_config = ConfigDict(frozen=True, extra="forbid", allow_inf_nan=False)

    gap_start_s: float = Field(ge=0.0, allow_inf_nan=False)
    clean_pace_delta_s: float = Field(allow_inf_nan=False)
    tyre_age_delta: float = Field(allow_inf_nan=False)
    compound_pace_delta_s: float = Field(allow_inf_nan=False)
    st_speed_delta_kph: float = Field(allow_inf_nan=False)
    defender_in_drs_train: float = Field(ge=0.0, le=1.0, allow_inf_nan=False)
    defender_gap_ahead_s: float = Field(ge=0.0, allow_inf_nan=False)
    in_drs_range: float = Field(ge=0.0, le=1.0, allow_inf_nan=False)
    circuit_overtake_rate: float = Field(ge=0.0, le=1.0, allow_inf_nan=False)
    lap_fraction: float = Field(ge=0.0, le=1.0, allow_inf_nan=False)
    rainfall: float = Field(ge=0.0, le=1.0, allow_inf_nan=False)

    def to_array(self) -> np.ndarray:
        """Return feature values ordered by BATTLE_FEATURE_NAMES."""
        dumped = self.model_dump()
        return np.array([float(dumped[name]) for name in BATTLE_FEATURE_NAMES], dtype=float)


class OvertakePrediction(BaseModel):
    """Validated per-lap pass probability and expected blocked-lap delay."""

    model_config = ConfigDict(frozen=True, extra="forbid", allow_inf_nan=False)

    pass_prob: float = Field(ge=0.0, le=1.0, allow_inf_nan=False)
    expected_blocked_delay_s: float = Field(allow_inf_nan=False)


@dataclass(frozen=True)
class BattleObservation:
    race_label: str
    circuit: str
    split: str
    lap_number: int
    attacker_code: str
    defender_code: str
    pair_cluster_key: str
    features: BattleFeatures
    overtook: int
    attacker_delay_s: float


def _is_eligible_battle_lap(lp: LapRecord) -> bool:
    return lp.lap_number >= 3 and not lp.is_pit_in and not lp.is_pit_out and not lp.is_neutralized


def _group_laps_by_number(laps: list[LapRecord]) -> dict[int, list[LapRecord]]:
    by_lap: dict[int, list[LapRecord]] = {}
    for lp in laps:
        by_lap.setdefault(lp.lap_number, []).append(lp)
    return by_lap


def _clean_air_pred_for_lap(
    m1: HierarchicalOnlineForecaster,
    priors: PriorParams,
    driver_number: int,
    target_lap: LapRecord,
    prev_lap: LapRecord | None,
    race_start_temp: float | None,
    last_clean_stint_post: tuple[np.ndarray, str] | None = None,
) -> float | None:
    """Predict clean-air lap duration for target_lap from M1-v2 posterior through lap t-1."""
    if prev_lap is None or prev_lap.stint_number != target_lap.stint_number:
        return None
    lap_delta = target_lap.lap_number - prev_lap.lap_number
    if lap_delta <= 0:
        return None
    est_tyre_age = float(prev_lap.tyre_age + lap_delta)
    t0 = race_start_temp if race_start_temp is not None else prev_lap.track_temp
    temp_term = priors.track_temp_coef * (prev_lap.track_temp - t0)

    anchor = m1.stint_anchor(driver_number)
    if anchor is not None:
        lvl, slope_b, _ = anchor
        return float(
            lvl
            + slope_b * est_tyre_age
            - priors.fuel_burn_s_per_lap * target_lap.lap_number
            + temp_term
        )

    if last_clean_stint_post is None:
        return None
    prev_mean, prev_comp = last_clean_stint_post
    comp_off = priors.compound_pace_offset_vs_medium
    comp_shift = comp_off.get(target_lap.compound, 0.0) - comp_off.get(prev_comp, 0.0)
    pooled_slope = float(priors.global_compound_slope_mean.get(target_lap.compound, 0.06))
    eff_alpha = float(prev_mean[0]) + comp_shift
    return float(
        eff_alpha
        + pooled_slope * est_tyre_age
        - priors.fuel_burn_s_per_lap * target_lap.lap_number
        + temp_term
    )


def fit_circuit_overtake_rates(
    train_races: list[RaceData],
    max_gap_s: float = 2.0,
    shrink_k: float = 25.0,
) -> tuple[dict[str, float], float]:
    """Fit Empirical-Bayes shrunk circuit overtake rates strictly on training races."""
    circuit_totals: dict[str, int] = {}
    circuit_passes: dict[str, int] = {}
    total_battles = 0
    total_passes = 0

    for race in train_races:
        by_lap = _group_laps_by_number(race.laps)
        for lap_num in sorted(by_lap):
            if lap_num < 3:
                continue
            by_start = sorted(by_lap[lap_num], key=lambda lp: (lp.start_ts, lp.driver_number))
            for idx in range(1, len(by_start)):
                defender = by_start[idx - 1]
                attacker = by_start[idx]
                gap_start = attacker.start_ts - defender.start_ts
                if not (0.05 <= gap_start <= max_gap_s):
                    continue
                if not (_is_eligible_battle_lap(defender) and _is_eligible_battle_lap(attacker)):
                    continue
                passed = 1 if attacker.finish_ts < defender.finish_ts else 0
                circuit_totals[race.circuit] = circuit_totals.get(race.circuit, 0) + 1
                circuit_passes[race.circuit] = circuit_passes.get(race.circuit, 0) + passed
                total_battles += 1
                total_passes += passed

    global_rate = float(total_passes / total_battles) if total_battles > 0 else 0.10
    circuit_rates: dict[str, float] = {}
    for circuit, n_total in circuit_totals.items():
        n_pass = circuit_passes.get(circuit, 0)
        shrunk = (float(n_pass) + shrink_k * global_rate) / (float(n_total) + shrink_k)
        circuit_rates[circuit] = float(np.clip(shrunk, 0.0, 1.0))

    return circuit_rates, float(np.clip(global_rate, 0.0, 1.0))


def fit_loro_circuit_overtake_rates(
    train_races: list[RaceData],
    max_gap_s: float = 2.0,
    shrink_k: float = 25.0,
) -> tuple[dict[str, float], dict[str, float], float]:
    """Compute leave-one-race-out circuit overtake rates for leak-free training."""
    full_rates, global_rate = fit_circuit_overtake_rates(
        train_races, max_gap_s=max_gap_s, shrink_k=shrink_k
    )
    per_race_counts: dict[str, tuple[str, int, int]] = {}
    circuit_totals: dict[str, int] = {}
    circuit_passes: dict[str, int] = {}
    total_battles = 0
    total_passes = 0

    for race in train_races:
        race_label = f"{race.spec.year}_{race.spec.circuit}"
        r_battles = 0
        r_passes = 0
        by_lap = _group_laps_by_number(race.laps)
        for lap_num in sorted(by_lap):
            if lap_num < 3:
                continue
            by_start = sorted(by_lap[lap_num], key=lambda lp: (lp.start_ts, lp.driver_number))
            for idx in range(1, len(by_start)):
                defender = by_start[idx - 1]
                attacker = by_start[idx]
                gap_start = attacker.start_ts - defender.start_ts
                if not (0.05 <= gap_start <= max_gap_s):
                    continue
                if not (_is_eligible_battle_lap(defender) and _is_eligible_battle_lap(attacker)):
                    continue
                passed = 1 if attacker.finish_ts < defender.finish_ts else 0
                r_battles += 1
                r_passes += passed
        per_race_counts[race_label] = (race.circuit, r_battles, r_passes)
        circuit_totals[race.circuit] = circuit_totals.get(race.circuit, 0) + r_battles
        circuit_passes[race.circuit] = circuit_passes.get(race.circuit, 0) + r_passes
        total_battles += r_battles
        total_passes += r_passes

    race_to_rate: dict[str, float] = {}
    for race_label, (circuit, r_battles, r_passes) in per_race_counts.items():
        rem_total = total_battles - r_battles
        rem_passes = total_passes - r_passes
        g_loro = float(rem_passes / rem_total) if rem_total > 0 else 0.10
        c_total = circuit_totals[circuit] - r_battles
        c_passes = circuit_passes[circuit] - r_passes
        if c_total > 0:
            shrunk = (float(c_passes) + shrink_k * g_loro) / (float(c_total) + shrink_k)
        else:
            shrunk = g_loro
        race_to_rate[race_label] = float(np.clip(shrunk, 0.0, 1.0))

    return race_to_rate, full_rates, global_rate


def extract_battle_observations(
    races: list[RaceData],
    priors: PriorParams,
    circuit_pass_rates: dict[str, float],
    global_pass_rate: float,
    max_gap_s: float = 2.0,
    race_pass_rates: dict[str, float] | None = None,
) -> list[BattleObservation]:
    """Replay races strictly chronologically by finish_ts and extract causal battle features."""
    observations: list[BattleObservation] = []
    comp_off = priors.compound_pace_offset_vs_medium

    for race in races:
        m1 = HierarchicalOnlineForecaster(priors, pooling_mode="team_adaptive")
        m1.reset(race.circuit)
        race_label = f"{race.spec.year}_{race.spec.circuit}"
        circ_rate = float(
            np.clip(
                race_pass_rates.get(
                    race_label, circuit_pass_rates.get(race.circuit, global_pass_rate)
                )
                if race_pass_rates is not None
                else circuit_pass_rates.get(race.circuit, global_pass_rate),
                0.0,
                1.0,
            )
        )
        sorted_laps = sorted(race.laps, key=lambda x: (x.finish_ts, x.driver_number))
        by_lap = _group_laps_by_number(race.laps)

        candidates: list[tuple[float, int, LapRecord, LapRecord]] = []
        for lap_num in sorted(by_lap):
            lap_records = by_lap[lap_num]
            if lap_num < 3 or len(lap_records) < 2:
                continue
            by_start = sorted(lap_records, key=lambda lp: (lp.start_ts, lp.driver_number))
            for idx in range(1, len(by_start)):
                defender = by_start[idx - 1]
                attacker = by_start[idx]
                gap_start = float(attacker.start_ts - defender.start_ts)
                if not (0.05 <= gap_start <= max_gap_s):
                    continue
                if not (_is_eligible_battle_lap(defender) and _is_eligible_battle_lap(attacker)):
                    continue
                candidates.append((attacker.start_ts, lap_num, defender, attacker))

        candidates.sort(key=lambda item: (item[0], item[1], item[3].driver_number))

        race_start_temp: float | None = None
        last_lap_by_driver: dict[int, LapRecord] = {}
        last_clean_stint_post: dict[int, tuple[np.ndarray, str]] = {}
        st_speeds_by_driver: dict[int, list[float]] = {}
        last_race_rainfall = 0
        lap_cursor = 0
        n_laps_sorted = len(sorted_laps)

        for cutoff_ts, lap_num, defender, attacker in candidates:
            while lap_cursor < n_laps_sorted and sorted_laps[lap_cursor].finish_ts <= cutoff_ts:
                lp = sorted_laps[lap_cursor]
                lap_cursor += 1
                if race_start_temp is None:
                    race_start_temp = lp.track_temp
                m1.observe(lp)
                last_lap_by_driver[lp.driver_number] = lp
                last_race_rainfall = lp.rainfall
                post_obs = m1.posterior(lp.driver_number)
                if post_obs is not None:
                    last_clean_stint_post[lp.driver_number] = (post_obs[0].copy(), lp.compound)
                if (
                    lp.st_speed is not None
                    and lp.st_speed > 0.0
                    and not lp.is_pit_in
                    and not lp.is_pit_out
                    and not lp.is_neutralized
                ):
                    st_speeds_by_driver.setdefault(lp.driver_number, []).append(float(lp.st_speed))

            prev_def = last_lap_by_driver.get(defender.driver_number)
            prev_att = last_lap_by_driver.get(attacker.driver_number)
            def_pred = _clean_air_pred_for_lap(
                m1,
                priors,
                defender.driver_number,
                defender,
                prev_def,
                race_start_temp,
                last_clean_stint_post.get(defender.driver_number),
            )
            att_pred = _clean_air_pred_for_lap(
                m1,
                priors,
                attacker.driver_number,
                attacker,
                prev_att,
                race_start_temp,
                last_clean_stint_post.get(attacker.driver_number),
            )
            if def_pred is None or att_pred is None:
                continue

            gap_start = float(attacker.start_ts - defender.start_ts)
            lap_frac = float(np.clip(lap_num / float(max(race.total_laps, 1)), 0.0, 1.0))

            att_speeds = st_speeds_by_driver.get(attacker.driver_number, [])
            def_speeds = st_speeds_by_driver.get(defender.driver_number, [])
            if att_speeds and def_speeds:
                st_delta = float(np.median(att_speeds) - np.median(def_speeds))
            else:
                st_delta = 0.0

            def_gap_ahead = max(0.0, float(defender.gap_ahead_start))
            def_in_drs = 1.0 if def_gap_ahead < 1.0 else 0.0
            att_in_drs = 1.0 if gap_start < 1.0 else 0.0
            causal_rain = prev_att.rainfall if prev_att is not None else last_race_rainfall

            features = BattleFeatures(
                gap_start_s=gap_start,
                clean_pace_delta_s=float(def_pred - att_pred),
                tyre_age_delta=float(defender.tyre_age - attacker.tyre_age),
                compound_pace_delta_s=float(
                    comp_off.get(defender.compound, 0.0) - comp_off.get(attacker.compound, 0.0)
                ),
                st_speed_delta_kph=st_delta,
                defender_in_drs_train=def_in_drs,
                defender_gap_ahead_s=def_gap_ahead,
                in_drs_range=att_in_drs,
                circuit_overtake_rate=circ_rate,
                lap_fraction=lap_frac,
                rainfall=float(np.clip(causal_rain, 0.0, 1.0)),
            )

            overtook = 1 if attacker.finish_ts < defender.finish_ts else 0
            attacker_delay = float(attacker.lap_duration - att_pred)
            pair_key = f"{race.spec.session_key}_{attacker.driver_number}_{defender.driver_number}"

            observations.append(
                BattleObservation(
                    race_label=race_label,
                    circuit=race.circuit,
                    split=race.spec.split,
                    lap_number=lap_num,
                    attacker_code=attacker.driver_code,
                    defender_code=defender.driver_code,
                    pair_cluster_key=pair_key,
                    features=features,
                    overtook=overtook,
                    attacker_delay_s=attacker_delay,
                )
            )

    return observations


def observations_to_matrix(observations: list[BattleObservation]) -> np.ndarray:
    """Stack BattleFeatures into a 2D (N, 11) float64 feature matrix."""
    if not observations:
        return np.empty((0, len(BATTLE_FEATURE_NAMES)), dtype=float)
    return np.vstack([obs.features.to_array() for obs in observations])


def _apply_platt(probs: np.ndarray, scale: float, bias: float) -> np.ndarray:
    p_clip = np.clip(probs, 1e-6, 1.0 - 1e-6)
    logits = np.log(p_clip / (1.0 - p_clip))
    z = np.clip(scale * logits + bias, -30.0, 30.0)
    return np.asarray(1.0 / (1.0 + np.exp(-z)), dtype=float)


def _fit_overtake_platt_calibrator(
    train_observations: list[BattleObservation],
    *,
    use_baseline: bool = False,
) -> tuple[float, float]:
    """Fit race-grouped out-of-fold Platt (scale, bias) strictly on training races."""
    groups = np.array([obs.race_label for obs in train_observations])
    unique_races = np.unique(groups)
    y_pass = np.array([obs.overtook for obs in train_observations], dtype=int)
    if unique_races.size < 3 or int(np.sum(y_pass)) < 15:
        return (1.0, 0.0)

    x_full = observations_to_matrix(train_observations)
    x_tr = x_full[:, _PASS_BASELINE_IDX] if use_baseline else x_full
    gkf = GroupKFold(n_splits=min(5, int(unique_races.size)))
    oof_probs = np.empty(len(y_pass), dtype=float)
    valid_mask = np.zeros(len(y_pass), dtype=bool)
    pass_min_leaf = min(35, max(5, len(y_pass) // 10))

    for tr_idx, va_idx in gkf.split(x_tr, y_pass, groups):
        if np.unique(y_pass[tr_idx]).size < 2:
            continue
        if use_baseline:
            clf = Pipeline(
                [("scale", StandardScaler()), ("clf", LogisticRegression(C=1.0, max_iter=500))]
            )
            clf.fit(x_tr[tr_idx], y_pass[tr_idx])
            oof_probs[va_idx] = clf.predict_proba(x_tr[va_idx])[:, 1]
        else:
            gb = HistGradientBoostingClassifier(
                max_depth=3,
                min_samples_leaf=pass_min_leaf,
                learning_rate=0.03,
                max_iter=120,
                l2_regularization=5.0,
                random_state=42,
            )
            gb.fit(x_tr[tr_idx], y_pass[tr_idx])
            oof_probs[va_idx] = gb.predict_proba(x_tr[va_idx])[:, 1]
        valid_mask[va_idx] = True

    if int(np.sum(valid_mask)) < 40 or np.unique(y_pass[valid_mask]).size < 2:
        return (1.0, 0.0)

    y_oof = y_pass[valid_mask].astype(float)
    p_oof = np.clip(oof_probs[valid_mask], 1e-6, 1.0 - 1e-6)
    z_oof = np.log(p_oof / (1.0 - p_oof))

    def _nll(params: np.ndarray) -> float:
        z = np.clip(float(params[0]) * z_oof + float(params[1]), -30.0, 30.0)
        p = np.clip(1.0 / (1.0 + np.exp(-z)), 1e-6, 1.0 - 1e-6)
        return float(-np.mean(y_oof * np.log(p) + (1.0 - y_oof) * np.log(1.0 - p)))

    opt = minimize(_nll, x0=np.array([1.0, 0.0], dtype=float), method="BFGS")
    return (
        float(np.clip(opt.x[0], 0.25, 3.0)),
        float(np.clip(opt.x[1], -3.0, 3.0)),
    )


@dataclass(frozen=True)
class OvertakeModelBundle:
    """Fitted pass-probability and blocked-lap traffic-delay models."""

    pass_baseline: Pipeline
    pass_model: HistGradientBoostingClassifier
    delay_baseline: Pipeline
    delay_model: HistGradientBoostingRegressor
    train_pass_rate: float
    train_blocked_delay_mean: float
    circuit_pass_rates: dict[str, float]
    global_pass_rate: float
    pass_logit_scale: float = 1.0
    pass_logit_bias: float = 0.0
    base_logit_scale: float = 1.0
    base_logit_bias: float = 0.0
    pass_cb_model: Any | None = None
    pass_cb_logit_scale: float = 1.0
    pass_cb_logit_bias: float = 0.0
    pass_cb_weight: float = 0.0

    @classmethod
    def fit(
        cls,
        train_observations: list[BattleObservation],
        circuit_pass_rates: dict[str, float] | None = None,
        global_pass_rate: float | None = None,
        label_weights: dict[str, float] | None = None,
        pass_cb_weight: float = 0.0,
    ) -> OvertakeModelBundle:
        """Fit baseline and GBDT overtake and blocked-lap delay models on training observations."""
        if not train_observations:
            raise ValueError("train_observations must not be empty")

        x_full = observations_to_matrix(train_observations)
        y_pass = np.array([obs.overtook for obs in train_observations], dtype=int)
        if np.unique(y_pass).size < 2:
            raise ValueError("train_observations must contain both pass and non-pass outcomes")

        w_pass = (
            np.array(
                [label_weights.get(obs.race_label, 1.0) for obs in train_observations],
                dtype=float,
            )
            if label_weights is not None
            else None
        )

        blocked_obs = [obs for obs in train_observations if obs.overtook == 0]
        if len(blocked_obs) < 2:
            raise ValueError("train_observations must contain at least 2 blocked-lap rows")
        x_blocked_full = observations_to_matrix(blocked_obs)
        y_blocked_raw = np.array([obs.attacker_delay_s for obs in blocked_obs], dtype=float)
        y_blocked_clipped = np.clip(y_blocked_raw, DELAY_TRAIN_CLIP_LO, DELAY_TRAIN_CLIP_HI)
        w_blocked = (
            np.array(
                [label_weights.get(obs.race_label, 1.0) for obs in blocked_obs],
                dtype=float,
            )
            if label_weights is not None
            else None
        )

        x_pass_base = x_full[:, _PASS_BASELINE_IDX]
        x_delay_base = x_blocked_full[:, _DELAY_BASELINE_IDX]

        pass_baseline = Pipeline(
            [
                ("scale", StandardScaler()),
                ("clf", LogisticRegression(C=1.0, max_iter=500)),
            ]
        )
        if w_pass is not None:
            pass_baseline.fit(x_pass_base, y_pass, clf__sample_weight=w_pass)
        else:
            pass_baseline.fit(x_pass_base, y_pass)

        pass_min_leaf = min(35, max(5, len(y_pass) // 10))
        pass_model = HistGradientBoostingClassifier(
            max_depth=3,
            min_samples_leaf=pass_min_leaf,
            learning_rate=0.03,
            max_iter=120,
            l2_regularization=5.0,
            random_state=42,
        )
        pass_model.fit(x_full, y_pass, sample_weight=w_pass)

        delay_baseline = Pipeline(
            [
                ("scale", StandardScaler()),
                ("reg", Ridge(alpha=10.0)),
            ]
        )
        if w_blocked is not None:
            delay_baseline.fit(x_delay_base, y_blocked_clipped, reg__sample_weight=w_blocked)
        else:
            delay_baseline.fit(x_delay_base, y_blocked_clipped)

        delay_min_leaf = min(35, max(5, int(y_blocked_clipped.size) // 10))
        delay_model = HistGradientBoostingRegressor(
            max_depth=3,
            min_samples_leaf=delay_min_leaf,
            learning_rate=0.03,
            max_iter=120,
            l2_regularization=5.0,
            random_state=42,
        )
        delay_model.fit(x_blocked_full, y_blocked_clipped, sample_weight=w_blocked)

        pass_scale, pass_bias = _fit_overtake_platt_calibrator(
            train_observations, use_baseline=False
        )
        base_scale, base_bias = _fit_overtake_platt_calibrator(
            train_observations, use_baseline=True
        )
        all_blocked_raw = np.clip(
            np.array([obs.attacker_delay_s for obs in blocked_obs], dtype=float),
            DELAY_TRAIN_CLIP_LO,
            DELAY_TRAIN_CLIP_HI,
        )
        emp_pass_rate = float(np.mean(y_pass))
        pass_cb: Any | None = None
        pass_cb_sc, pass_cb_bs, eff_cb_w = 1.0, 0.0, 0.0
        if pass_cb_weight > 0.0 and len(train_observations) >= 30:
            try:
                cb_mod = __import__("catboost")
                groups = np.array([obs.race_label for obs in train_observations])
                gkf = GroupKFold(n_splits=min(5, max(2, len(np.unique(groups)))))
                oof_cb = np.full(len(y_pass), emp_pass_rate, dtype=float)
                for tr_i, va_i in gkf.split(x_full, y_pass, groups):
                    if np.unique(y_pass[tr_i]).size < 2:
                        continue
                    mc = cb_mod.CatBoostClassifier(
                        depth=4,
                        l2_leaf_reg=6.0,
                        learning_rate=0.05,
                        iterations=180,
                        random_seed=42,
                        thread_count=4,
                        verbose=0,
                    )
                    mc.fit(
                        x_full[tr_i],
                        y_pass[tr_i],
                        sample_weight=w_pass[tr_i] if w_pass is not None else None,
                    )
                    oof_cb[va_i] = mc.predict_proba(x_full[va_i])[:, 1]
                p_c = np.clip(oof_cb, 1e-6, 1.0 - 1e-6)
                lr = LogisticRegression(C=10.0, max_iter=300)
                lr.fit(np.log(p_c / (1.0 - p_c)).reshape(-1, 1), y_pass)
                pass_cb_sc = float(np.clip(lr.coef_[0, 0], 0.3, 3.0))
                pass_cb_bs = float(np.clip(lr.intercept_[0], -3.0, 3.0))
                pass_cb = cb_mod.CatBoostClassifier(
                    depth=4,
                    l2_leaf_reg=6.0,
                    learning_rate=0.05,
                    iterations=180,
                    random_seed=42,
                    thread_count=4,
                    verbose=0,
                )
                pass_cb.fit(x_full, y_pass, sample_weight=w_pass)
                eff_cb_w = float(np.clip(pass_cb_weight, 0.0, 1.0))
            except ImportError:
                pass

        return cls(
            pass_baseline=pass_baseline,
            pass_model=pass_model,
            delay_baseline=delay_baseline,
            delay_model=delay_model,
            train_pass_rate=emp_pass_rate,
            train_blocked_delay_mean=float(np.mean(all_blocked_raw)),
            circuit_pass_rates=dict(circuit_pass_rates) if circuit_pass_rates is not None else {},
            global_pass_rate=emp_pass_rate if global_pass_rate is None else global_pass_rate,
            pass_logit_scale=pass_scale,
            pass_logit_bias=pass_bias,
            base_logit_scale=base_scale,
            base_logit_bias=base_bias,
            pass_cb_model=pass_cb,
            pass_cb_logit_scale=pass_cb_sc,
            pass_cb_logit_bias=pass_cb_bs,
            pass_cb_weight=eff_cb_w,
        )

    @classmethod
    def fit_from_races(
        cls,
        train_races: list[RaceData],
        priors: PriorParams,
        max_gap_s: float = 2.0,
        shrink_k: float = 25.0,
        race_weights: dict[int, float] | None = None,
        pass_cb_weight: float = 0.0,
    ) -> OvertakeModelBundle:
        """Fit circuit pass rates (LORO on train) and both ML/baseline model pairs."""
        race_rates, circ_rates, global_rate = fit_loro_circuit_overtake_rates(
            train_races, max_gap_s=max_gap_s, shrink_k=shrink_k
        )
        train_obs = extract_battle_observations(
            train_races,
            priors,
            circ_rates,
            global_rate,
            max_gap_s=max_gap_s,
            race_pass_rates=race_rates,
        )
        label_weights = (
            {
                f"{r.spec.year}_{r.spec.circuit}": race_weights.get(r.spec.session_key, 1.0)
                for r in train_races
            }
            if race_weights is not None
            else None
        )
        return cls.fit(
            train_obs,
            circuit_pass_rates=circ_rates,
            global_pass_rate=global_rate,
            label_weights=label_weights,
            pass_cb_weight=pass_cb_weight,
        )

    def predict(self, features: BattleFeatures) -> OvertakePrediction:
        """Predict pass probability and expected blocked-lap delay for one battle."""
        x_row = features.to_array().reshape(1, -1)
        with threadpool_limits(limits=1, user_api="openmp"):
            raw_prob = np.asarray(self.pass_model.predict_proba(x_row)[:, 1], dtype=float)
            delay = float(self.delay_model.predict(x_row)[0])
        prob = float(
            np.clip(
                _apply_platt(raw_prob, self.pass_logit_scale, self.pass_logit_bias)[0], 0.0, 1.0
            )
        )
        return OvertakePrediction(pass_prob=prob, expected_blocked_delay_s=delay)

    def predict_pass_proba_baseline(self, x_full: np.ndarray) -> np.ndarray:
        raw_probs = np.asarray(
            self.pass_baseline.predict_proba(x_full[:, _PASS_BASELINE_IDX])[:, 1], dtype=float
        )
        cal = _apply_platt(raw_probs, self.base_logit_scale, self.base_logit_bias)
        return np.asarray(np.clip(cal, 0.0, 1.0), dtype=float)

    def predict_pass_proba_ml(self, x_full: np.ndarray) -> np.ndarray:
        with threadpool_limits(limits=1, user_api="openmp"):
            raw_probs = np.asarray(self.pass_model.predict_proba(x_full)[:, 1], dtype=float)
        cal = _apply_platt(raw_probs, self.pass_logit_scale, self.pass_logit_bias)
        if self.pass_cb_model is not None and self.pass_cb_weight > 0.0:
            raw_cb = np.asarray(self.pass_cb_model.predict_proba(x_full)[:, 1], dtype=float)
            cal_cb = _apply_platt(raw_cb, self.pass_cb_logit_scale, self.pass_cb_logit_bias)
            w = float(np.clip(self.pass_cb_weight, 0.0, 1.0))
            cal = w * cal_cb + (1.0 - w) * cal
        return np.asarray(np.clip(cal, 0.0, 1.0), dtype=float)

    def predict_delay_baseline(self, x_full: np.ndarray) -> np.ndarray:
        preds = self.delay_baseline.predict(x_full[:, _DELAY_BASELINE_IDX])
        return np.asarray(preds, dtype=float)

    def predict_delay_ml(self, x_full: np.ndarray) -> np.ndarray:
        with threadpool_limits(limits=1, user_api="openmp"):
            preds = self.delay_model.predict(x_full)
        return np.asarray(preds, dtype=float)


def score_pass_predictions(y_true: np.ndarray, probs: np.ndarray) -> dict[str, float]:
    """Compute binary probabilistic and ranking metrics for overtake models."""
    has_both_classes = np.unique(y_true).size >= 2
    pr_auc = float(average_precision_score(y_true, probs)) if has_both_classes else 0.0
    roc_auc = float(roc_auc_score(y_true, probs)) if has_both_classes else 0.5
    return {
        "n": float(len(y_true)),
        "pos_rate": float(np.mean(y_true)) if len(y_true) > 0 else 0.0,
        "brier": brier_score(y_true, probs),
        "logloss": log_loss_score(y_true, probs),
        "ece": ece_score(y_true, probs),
        "pr_auc": pr_auc,
        "roc_auc": roc_auc,
    }


def score_delay_predictions(y_true: np.ndarray, preds: np.ndarray) -> dict[str, float]:
    """Compute MAE and RMSE for blocked-lap delay predictions on unclipped ground truth."""
    err = preds - y_true
    return {
        "n": float(len(y_true)),
        "mean_actual_delay_s": float(np.mean(y_true)) if len(y_true) > 0 else 0.0,
        "mae": float(np.mean(np.abs(err))),
        "rmse": float(np.sqrt(np.mean(err**2))),
    }


def bootstrap_pass_diff(
    observations: list[BattleObservation],
    y_true: np.ndarray,
    p_a: np.ndarray,
    p_b: np.ndarray,
    n_boot: int = 1000,
    seed: int = 19,
) -> dict[str, float]:
    """Race-clustered 95% bootstrap CI for (model_a - model_b) on LogLoss and Brier."""
    return cluster_bootstrap_binary_diff(
        [obs.race_label for obs in observations],
        y_true,
        p_a,
        p_b,
        n_boot=n_boot,
        seed=seed,
    )


def bootstrap_delay_diff(
    observations: list[BattleObservation],
    y_true: np.ndarray,
    pred_a: np.ndarray,
    pred_b: np.ndarray,
    n_boot: int = 1000,
    seed: int = 19,
) -> dict[str, float]:
    """Race-clustered 95% bootstrap CI for (model_a - model_b) on MAE and RMSE."""
    return cluster_bootstrap_regression_diff(
        [obs.race_label for obs in observations],
        y_true,
        pred_a,
        pred_b,
        n_boot=n_boot,
        seed=seed,
    )


def evaluate_overtake_benchmark(
    train_races: list[RaceData],
    eval_splits: dict[str, list[RaceData]],
    priors: PriorParams,
    max_gap_s: float = 2.0,
    shrink_k: float = 25.0,
) -> tuple[OvertakeModelBundle, dict[str, object]]:
    """Train strictly on train_races and evaluate on unseen splits."""
    race_rates, circ_rates, global_rate = fit_loro_circuit_overtake_rates(
        train_races, max_gap_s=max_gap_s, shrink_k=shrink_k
    )
    train_obs = extract_battle_observations(
        train_races,
        priors,
        circ_rates,
        global_rate,
        max_gap_s=max_gap_s,
        race_pass_rates=race_rates,
    )
    bundle = OvertakeModelBundle.fit(
        train_obs, circuit_pass_rates=circ_rates, global_pass_rate=global_rate
    )

    train_blocked = [obs for obs in train_obs if obs.overtook == 0]
    splits_out: dict[str, dict[str, object]] = {}

    for split_name, races in eval_splits.items():
        te_obs = extract_battle_observations(
            races, priors, circ_rates, global_rate, max_gap_s=max_gap_s
        )
        x_te = observations_to_matrix(te_obs)
        y_pass = np.array([obs.overtook for obs in te_obs], dtype=float)

        p_base = np.full_like(y_pass, bundle.train_pass_rate)
        p_ob0 = bundle.predict_pass_proba_baseline(x_te)
        p_om1 = bundle.predict_pass_proba_ml(x_te)

        pass_perm = permutation_importance(
            bundle.pass_model,
            x_te,
            y_pass,
            scoring="average_precision",
            n_repeats=5,
            random_state=42,
        )
        pass_top = sorted(
            zip(BATTLE_FEATURE_NAMES, pass_perm.importances_mean.tolist(), strict=True),
            key=lambda item: item[1],
            reverse=True,
        )

        blocked_obs = [obs for obs in te_obs if obs.overtook == 0]
        blocked_mask = y_pass == 0.0
        x_blk = x_te[blocked_mask]
        y_delay = np.array([obs.attacker_delay_s for obs in blocked_obs], dtype=float)

        d_mean = np.full_like(y_delay, bundle.train_blocked_delay_mean)
        d_db0 = bundle.predict_delay_baseline(x_blk)
        d_dm1 = bundle.predict_delay_ml(x_blk)

        delay_perm = permutation_importance(
            bundle.delay_model,
            x_blk,
            y_delay,
            scoring="neg_mean_absolute_error",
            n_repeats=5,
            random_state=42,
        )
        delay_top = sorted(
            zip(BATTLE_FEATURE_NAMES, delay_perm.importances_mean.tolist(), strict=True),
            key=lambda item: item[1],
            reverse=True,
        )

        splits_out[split_name] = {
            "pass_models": {
                "BaseRate": score_pass_predictions(y_pass, p_base),
                "OB0_SimpleLogistic": score_pass_predictions(y_pass, p_ob0),
                "OM1_OvertakeGBDT": score_pass_predictions(y_pass, p_om1),
            },
            "boot_om1_minus_ob0": bootstrap_pass_diff(te_obs, y_pass, p_om1, p_ob0),
            "boot_om1_minus_base": bootstrap_pass_diff(te_obs, y_pass, p_om1, p_base),
            "pass_permutation_importance": [
                {"feature": name, "pr_auc_drop": round(val, 5)} for name, val in pass_top
            ],
            "delay_models": {
                "MeanDelay": score_delay_predictions(y_delay, d_mean),
                "DB0_LinearDelay": score_delay_predictions(y_delay, d_db0),
                "DM1_TrafficDelayGBDT": score_delay_predictions(y_delay, d_dm1),
            },
            "boot_dm1_minus_db0": bootstrap_delay_diff(blocked_obs, y_delay, d_dm1, d_db0),
            "boot_dm1_minus_mean": bootstrap_delay_diff(blocked_obs, y_delay, d_dm1, d_mean),
            "delay_permutation_importance": [
                {"feature": name, "mae_increase_s": round(val, 5)} for name, val in delay_top
            ],
        }

    report: dict[str, object] = {
        "max_gap_s": max_gap_s,
        "shrink_k": shrink_k,
        "n_train_battles": len(train_obs),
        "n_train_blocked": len(train_blocked),
        "train_pass_rate": bundle.train_pass_rate,
        "train_blocked_delay_mean_s": bundle.train_blocked_delay_mean,
        "global_pass_rate": global_rate,
        "circuit_overtake_rates": circ_rates,
        "splits": splits_out,
    }
    return bundle, report
