"""Discrete-time Survival Model for Tyre Thermal/Wear Cliff Onset (strictly causal).

Compares:
- CLIFF-DS0: Classical regularized discrete-time logistic/Weibull hazard baseline
- CLIFF-GBDT: Gradient-boosted discrete-time survival hazard with out-of-fold Platt calibration

Target (strictly causal person-lap risk set):
  Y = 1 iff the car experiences a tyre cliff within the next 3 clean same-stint laps,
  defined as a fuel-corrected pace drop >= +0.65s above the car's stint-start rolling baseline.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np
from pydantic import BaseModel, ConfigDict
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, log_loss, roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from f1_core.core.types import RaceData
from f1_core.models.pace_bayes import PriorParams
from f1_core.models.pace_hybrid import CausalFeatureStream

CLIFF_THRESHOLD_S: float = 0.65
CLIFF_HORIZON_LAPS: int = 3

CLIFF_FEATURE_NAMES: tuple[str, ...] = (
    "tyre_age",
    "log_tyre_age",
    "stint_lap",
    "compound_soft",
    "compound_medium",
    "compound_hard",
    "track_temp",
    "lap_fraction",
    "m1_slope_mean",
    "last_resid_1",
    "ewma_resid_3",
    "s2_drift",
    "s3_drift",
    "gap_ahead_finish",
    "in_drs",
)


class SurvivalSplitMetrics(BaseModel):
    """Holdout discrimination and proper-scoring calibration metrics for cliff survival."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    split: str
    n_rows: int
    base_rate: float
    ds0_pr_auc: float
    gbdt_pr_auc: float
    ds0_roc_auc: float
    gbdt_roc_auc: float
    ds0_brier: float
    gbdt_brier: float
    ds0_logloss: float
    gbdt_logloss: float


class SurvivalBenchmarkReport(BaseModel):
    """Honest out-of-sample gate comparing CLIFF-GBDT against CLIFF-DS0 baseline."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    promoted_model: str
    verdict: str  # "PASSED" | "NEGATIVE_REJECTED"
    reason: str
    metrics_2025: SurvivalSplitMetrics
    metrics_2026: SurvivalSplitMetrics


@dataclass
class TyreCliffSurvivalBundle:
    """Fitted discrete-time tyre cliff survival models (classical baseline + GBDT/CatBoost)."""

    ds0_model: Pipeline
    gbdt_model: Any
    platt_a: float
    platt_b: float
    promoted: str  # "CLIFF-GBDT" | "CLIFF-DS0"

    def predict_cliff_prob(self, x: np.ndarray) -> np.ndarray:
        """Predict probability of tyre cliff onset within the next 3 laps."""
        if self.promoted == "CLIFF-DS0":
            return self.ds0_model.predict_proba(x)[:, 1]
        raw = np.clip(self.gbdt_model.predict_proba(x)[:, 1], 1e-6, 1.0 - 1e-6)
        logit = np.log(raw / (1.0 - raw))
        z = np.clip(self.platt_a * logit + self.platt_b, -20.0, 20.0)
        return 1.0 / (1.0 + np.exp(-z))


def extract_cliff_risk_dataset(
    races: list[RaceData],
    priors: PriorParams,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build strictly causal person-lap risk set (X, y, race_groups) for tyre cliff onset."""
    xs: list[np.ndarray] = []
    ys: list[int] = []
    groups: list[int] = []

    fuel_rate = priors.fuel_burn_s_per_lap
    for race in races:
        stream = CausalFeatureStream(priors, pooling_mode="team_adaptive")
        stream.reset(race.spec.circuit, race.total_laps)

        # Group laps by (driver, stint) purely to resolve future cliff label after issue lap
        stint_laps: dict[tuple[int, int], list[tuple[int, float]]] = {}
        for lp in race.laps:
            if (
                lp.is_clean
                and not lp.is_pit_in
                and not lp.is_pit_out
                and not lp.is_neutralized
                and lp.lap_number > 1
                and 45.0 <= lp.lap_duration <= 165.0
            ):
                fuel_adj = lp.lap_duration + fuel_rate * lp.lap_number
                stint_laps.setdefault((lp.driver_number, lp.stint_number), []).append(
                    (lp.lap_number, fuel_adj)
                )

        # Replay strictly forward in finish_ts order
        stint_baseline: dict[tuple[int, int], list[float]] = {}
        for lp in sorted(race.laps, key=lambda r: (r.finish_ts, r.driver_number)):
            stream.observe(lp)
            if (
                not lp.is_clean
                or lp.is_pit_in
                or lp.is_pit_out
                or lp.is_neutralized
                or lp.lap_number <= 1
                or lp.compound not in ("SOFT", "MEDIUM", "HARD")
            ):
                continue

            key = (lp.driver_number, lp.stint_number)
            fuel_adj_now = lp.lap_duration + fuel_rate * lp.lap_number
            hist = stint_baseline.setdefault(key, [])
            hist.append(fuel_adj_now)
            if len(hist) < 3:
                continue
            base_pace = float(np.median(hist[: min(5, len(hist))]))

            # Must have at least 1 future clean lap in the same stint to observe outcome
            future = [
                f_adj
                for ln, f_adj in stint_laps.get(key, [])
                if lp.lap_number < ln <= lp.lap_number + CLIFF_HORIZON_LAPS
            ]
            if not future:
                continue

            # Exclude cars already past the cliff before decision time (survival risk-set rule!)
            if fuel_adj_now - base_pace >= CLIFF_THRESHOLD_S:
                continue

            hit_cliff = 1 if max(f_adj - base_pace for f_adj in future) >= CLIFF_THRESHOLD_S else 0
            feat_res = stream.build_features(lp, horizon=1)
            if feat_res is None:
                continue
            fv, _, _ = feat_res
            age = float(lp.tyre_age)
            row = np.array(
                [
                    age,
                    math.log1p(max(age, 0.0)),
                    float(lp.stint_lap),
                    1.0 if lp.compound == "SOFT" else 0.0,
                    1.0 if lp.compound == "MEDIUM" else 0.0,
                    1.0 if lp.compound == "HARD" else 0.0,
                    lp.track_temp,
                    lp.lap_number / max(race.total_laps, 1),
                    float(fv[0]),  # m1_slope_mean
                    float(fv[3]),  # last_resid_1
                    float(fv[5]),  # ewma_resid_3
                    float(fv[8]),  # s2_drift
                    float(fv[9]),  # s3_drift
                    lp.gap_ahead_finish,
                    1.0 if lp.gap_ahead_finish < 1.0 else 0.0,
                ],
                dtype=np.float64,
            )
            xs.append(row)
            ys.append(hit_cliff)
            groups.append(race.spec.session_key)

    if not xs:
        return (
            np.empty((0, len(CLIFF_FEATURE_NAMES)), dtype=np.float64),
            np.empty(0, dtype=np.int64),
            np.empty(0, dtype=np.int64),
        )
    return np.vstack(xs), np.array(ys, dtype=np.int64), np.array(groups, dtype=np.int64)


def _make_cliff_clf(seed: int, prefer_catboost: bool = True) -> Any:  # noqa: ANN401
    if prefer_catboost:
        try:
            cb = __import__("catboost")
            return cb.CatBoostClassifier(
                depth=4,
                l2_leaf_reg=6.0,
                learning_rate=0.05,
                iterations=180,
                random_seed=seed,
                thread_count=4,
                verbose=0,
            )
        except ImportError:
            pass
    return HistGradientBoostingClassifier(
        max_depth=4,
        min_samples_leaf=40,
        learning_rate=0.04,
        max_iter=120,
        l2_regularization=4.0,
        random_state=seed,
    )


def fit_and_benchmark_tyre_cliff(
    train_races: list[RaceData],
    holdout_2025: list[RaceData],
    holdout_2026: list[RaceData],
    priors: PriorParams,
    seed: int = 42,
    race_weights: dict[int, float] | None = None,
    prefer_catboost: bool = True,
) -> tuple[TyreCliffSurvivalBundle, SurvivalBenchmarkReport]:
    """Fit CLIFF-DS0 & CLIFF-GBDT strictly on train_races, gate on unseen 2025 & 2026."""
    x_tr, y_tr, g_tr = extract_cliff_risk_dataset(train_races, priors)
    x_25, y_25, _ = extract_cliff_risk_dataset(holdout_2025, priors)
    x_26, y_26, _ = extract_cliff_risk_dataset(holdout_2026, priors)
    sw = (
        np.array([race_weights.get(int(sk), 1.0) for sk in g_tr], dtype=float)
        if race_weights is not None
        else None
    )

    with threadpool_limits(limits=1):
        ds0 = Pipeline(
            [
                ("scaler", StandardScaler()),
                ("clf", LogisticRegression(C=0.25, max_iter=500)),
            ]
        )
        if sw is not None:
            ds0.fit(x_tr, y_tr, clf__sample_weight=sw)
        else:
            ds0.fit(x_tr, y_tr)

        # Out-of-fold Platt calibration strictly inside training races
        n_splits = min(5, max(2, len(np.unique(g_tr))))
        gkf = GroupKFold(n_splits=n_splits)
        oof_raw = np.zeros(len(y_tr), dtype=np.float64)
        for tr_i, va_i in gkf.split(x_tr, y_tr, g_tr):
            m_cv = _make_cliff_clf(seed, prefer_catboost=prefer_catboost)
            m_cv.fit(x_tr[tr_i], y_tr[tr_i], sample_weight=sw[tr_i] if sw is not None else None)
            oof_raw[va_i] = m_cv.predict_proba(x_tr[va_i])[:, 1]

        oof_clip = np.clip(oof_raw, 1e-6, 1.0 - 1e-6)
        oof_logit = np.log(oof_clip / (1.0 - oof_clip)).reshape(-1, 1)
        platt = LogisticRegression(C=10.0, max_iter=300)
        platt.fit(oof_logit, y_tr)
        platt_a = float(platt.coef_[0, 0])
        platt_b = float(platt.intercept_[0])

        gbdt = _make_cliff_clf(seed, prefer_catboost=prefer_catboost)
        gbdt.fit(x_tr, y_tr, sample_weight=sw)

    def _pred_gbdt(xm: np.ndarray) -> np.ndarray:
        raw = np.clip(gbdt.predict_proba(xm)[:, 1], 1e-6, 1.0 - 1e-6)
        z = np.clip(platt_a * np.log(raw / (1.0 - raw)) + platt_b, -20.0, 20.0)
        return 1.0 / (1.0 + np.exp(-z))

    def _eval_split(name: str, xm: np.ndarray, ym: np.ndarray) -> SurvivalSplitMetrics:
        p0 = np.clip(ds0.predict_proba(xm)[:, 1], 1e-6, 1.0 - 1e-6)
        p1 = np.clip(_pred_gbdt(xm), 1e-6, 1.0 - 1e-6)
        return SurvivalSplitMetrics(
            split=name,
            n_rows=len(ym),
            base_rate=round(float(np.mean(ym)), 4),
            ds0_pr_auc=round(float(average_precision_score(ym, p0)), 4),
            gbdt_pr_auc=round(float(average_precision_score(ym, p1)), 4),
            ds0_roc_auc=round(float(roc_auc_score(ym, p0)), 4),
            gbdt_roc_auc=round(float(roc_auc_score(ym, p1)), 4),
            ds0_brier=round(float(brier_score_loss(ym, p0)), 5),
            gbdt_brier=round(float(brier_score_loss(ym, p1)), 5),
            ds0_logloss=round(float(log_loss(ym, p0)), 4),
            gbdt_logloss=round(float(log_loss(ym, p1)), 4),
        )

    m25 = _eval_split("holdout_2025", x_25, y_25)
    m26 = _eval_split("holdout_2026", x_26, y_26)

    # Strict promotion gate: GBDT must beat DS0 on BOTH PR-AUC and LogLoss on both unseen seasons
    beats_25 = m25.gbdt_pr_auc > m25.ds0_pr_auc and m25.gbdt_logloss < m25.ds0_logloss
    beats_26 = m26.gbdt_pr_auc > m26.ds0_pr_auc and m26.gbdt_logloss < m26.ds0_logloss
    if beats_25 and beats_26:
        promoted = "CLIFF-GBDT"
        verdict = "PASSED"
        reason = (
            f"CLIFF-GBDT beats classical DS0 logistic survival on unseen 2025 "
            f"(PR-AUC {m25.gbdt_pr_auc:.3f} vs {m25.ds0_pr_auc:.3f}, "
            f"LL {m25.gbdt_logloss:.3f} vs {m25.ds0_logloss:.3f}) and 2026 "
            f"(PR-AUC {m26.gbdt_pr_auc:.3f} vs {m26.ds0_pr_auc:.3f}, "
            f"LL {m26.gbdt_logloss:.3f} vs {m26.ds0_logloss:.3f})."
        )
    else:
        promoted = "CLIFF-DS0"
        verdict = "NEGATIVE_REJECTED"
        reason = (
            "CLIFF-GBDT failed to beat classical DS0 survival cleanly across both unseen seasons; "
            "keeping regularized discrete-time logistic hazard CLIFF-DS0."
        )

    bundle = TyreCliffSurvivalBundle(
        ds0_model=ds0,
        gbdt_model=gbdt,
        platt_a=platt_a,
        platt_b=platt_b,
        promoted=promoted,
    )
    report = SurvivalBenchmarkReport(
        promoted_model=promoted,
        verdict=verdict,
        reason=reason,
        metrics_2025=m25,
        metrics_2026=m26,
    )
    return bundle, report
