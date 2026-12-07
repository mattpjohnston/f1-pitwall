"""Frontier Pace Benchmark: Conformalized Quantile Regression (CQR) & Neural Sequence MLP
evaluated strictly head-to-head against promoted ML-1 (Hybrid GBDT + OnlineACI) on unseen 2025/2026.

Uses the exact same strictly causal 24-feature stream (`CausalFeatureStream`) and strict
train (2023-2024) -> unseen holdout (2025, 2026) split with zero leakage.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
from pydantic import BaseModel, ConfigDict
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from f1_core.core.types import RaceData
from f1_core.models.pace_bayes import PriorParams
from f1_core.models.pace_hybrid import (
    CausalFeatureStream,
    HybridPaceBundle,
    OnlineACI,
    fit_hybrid_residual_models,
)


class PaceCandidateSplitMetrics(BaseModel):
    """Proper-scoring & interval sharpness metrics on one unseen season split (h=1 & h=5)."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    split: str
    n_points: int
    ml1_mae_s: float
    ml1_winkler80_s: float
    ml1_cov80: float
    cqr_mae_s: float
    cqr_winkler80_s: float
    cqr_cov80: float
    mlp_mae_s: float
    mlp_winkler80_s: float
    mlp_cov80: float


class FrontierPaceBenchmarkReport(BaseModel):
    """Honest out-of-sample gate comparing CQR & Neural MLP against promoted ML-1."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    horizon: int
    cqr_verdict: str  # "PASSED" | "NEGATIVE_REJECTED"
    mlp_verdict: str  # "PASSED" | "NEGATIVE_REJECTED"
    summary: str
    metrics_2025: PaceCandidateSplitMetrics
    metrics_2026: PaceCandidateSplitMetrics


@dataclass
class FrontierPaceModels:
    """Fitted CQR quantile triplet + Neural Residual MLP for a target horizon."""

    horizon: int
    q10: Any
    q50: Any
    q90: Any
    mlp: Pipeline
    mlp_oof_std: float


def _collect_horizon_dataset(
    races: list[RaceData],
    priors: PriorParams,
    horizon: int = 1,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Extract strictly causal (X, residual_y, m1_mean, m1_std) rows for target horizon."""
    xs: list[np.ndarray] = []
    ys: list[float] = []
    m1_means: list[float] = []
    m1_stds: list[float] = []

    for race in races:
        stream = CausalFeatureStream(priors, pooling_mode="team_adaptive")
        stream.reset(race.spec.circuit, race.total_laps)
        by_key = {(lp.driver_number, lp.stint_number, lp.lap_number): lp for lp in race.laps}
        for lp in sorted(race.laps, key=lambda r: (r.finish_ts, r.driver_number)):
            stream.observe(lp)
            if not lp.is_clean or lp.is_pit_in or lp.is_pit_out or lp.is_neutralized:
                continue
            target = by_key.get((lp.driver_number, lp.stint_number, lp.lap_number + horizon))
            if (
                target is None
                or not target.is_clean
                or target.is_pit_in
                or target.is_pit_out
                or target.is_neutralized
            ):
                continue
            feat_res = stream.build_features(lp, horizon=horizon)
            if feat_res is None:
                continue
            fv, m1_m, m1_s = feat_res
            resid = float(np.clip(target.lap_duration - m1_m, -6.0, 6.0))
            xs.append(fv)
            ys.append(resid)
            m1_means.append(m1_m)
            m1_stds.append(m1_s)

    if not xs:
        return (
            np.empty((0, 24), dtype=np.float64),
            np.empty(0, dtype=np.float64),
            np.empty(0, dtype=np.float64),
            np.empty(0, dtype=np.float64),
        )
    return (
        np.vstack(xs),
        np.array(ys, dtype=np.float64),
        np.array(m1_means, dtype=np.float64),
        np.array(m1_stds, dtype=np.float64),
    )


def _winkler_score(y_true: float, lo: float, hi: float, alpha: float = 0.20) -> float:
    """Proper interval score (lower is better): width + (2/alpha) * miss distance."""
    width = max(hi - lo, 0.0)
    if y_true < lo:
        return width + (2.0 / alpha) * (lo - y_true)
    if y_true > hi:
        return width + (2.0 / alpha) * (y_true - hi)
    return width


def _make_quantile_reg(alpha: float, seed: int, prefer_catboost: bool = True) -> Any:  # noqa: ANN401
    if prefer_catboost:
        try:
            cb = __import__("catboost")
            return cb.CatBoostRegressor(
                loss_function=f"Quantile:alpha={alpha:.2f}",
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
    return HistGradientBoostingRegressor(
        loss="quantile",
        quantile=alpha,
        max_depth=4,
        min_samples_leaf=45,
        learning_rate=0.04,
        max_iter=120,
        l2_regularization=4.0,
        random_state=seed,
    )


def benchmark_frontier_pace_models(
    train_races: list[RaceData],
    holdout_2025: list[RaceData],
    holdout_2026: list[RaceData],
    priors: PriorParams,
    horizon: int = 1,
    seed: int = 42,
    prefer_catboost: bool = True,
) -> tuple[FrontierPaceModels, FrontierPaceBenchmarkReport]:
    """Fit CQR & Neural MLP on train_races and benchmark vs ML-1 on unseen 2025/2026."""
    x_tr, y_tr, _, _ = _collect_horizon_dataset(train_races, priors, horizon=horizon)
    with threadpool_limits(limits=1):
        ml1_bundle: HybridPaceBundle = fit_hybrid_residual_models(train_races, priors)
        q10 = _make_quantile_reg(0.10, seed, prefer_catboost=prefer_catboost).fit(x_tr, y_tr)
        q50 = _make_quantile_reg(0.50, seed, prefer_catboost=prefer_catboost).fit(x_tr, y_tr)
        q90 = _make_quantile_reg(0.90, seed, prefer_catboost=prefer_catboost).fit(x_tr, y_tr)

        mlp = Pipeline(
            [
                ("scaler", StandardScaler()),
                (
                    "net",
                    MLPRegressor(
                        hidden_layer_sizes=(64, 32),
                        activation="relu",
                        alpha=0.15,
                        learning_rate_init=0.002,
                        max_iter=80,
                        early_stopping=True,
                        n_iter_no_change=8,
                        random_state=seed,
                    ),
                ),
            ]
        ).fit(x_tr, y_tr)
        mlp_resid_tr = y_tr - mlp.predict(x_tr)
        mlp_std = float(np.std(mlp_resid_tr)) if len(mlp_resid_tr) > 10 else 0.5

    frontier = FrontierPaceModels(
        horizon=horizon,
        q10=q10,
        q50=q50,
        q90=q90,
        mlp=mlp,
        mlp_oof_std=mlp_std,
    )

    def _eval_split(split_name: str, races: list[RaceData]) -> PaceCandidateSplitMetrics:
        ml1_errs: list[float] = []
        ml1_winks: list[float] = []
        ml1_covs: list[float] = []

        cqr_errs: list[float] = []
        cqr_winks: list[float] = []
        cqr_covs: list[float] = []

        mlp_errs: list[float] = []
        mlp_winks: list[float] = []
        mlp_covs: list[float] = []

        ml1_reg = ml1_bundle.models[horizon]
        ml1_std_floor = ml1_bundle.oof_residual_std.get(horizon, 0.45)

        for race in races:
            stream = CausalFeatureStream(priors, pooling_mode="team_adaptive")
            stream.reset(race.spec.circuit, race.total_laps)
            by_key = {(lp.driver_number, lp.stint_number, lp.lap_number): lp for lp in race.laps}
            ordered_laps = sorted(race.laps, key=lambda r: (r.finish_ts, r.driver_number))

            # Pass 1: strictly causal forward feature collection per race
            race_feats: list[np.ndarray] = []
            # Map ordered_laps index -> (feat_idx, m1_mean, m1_std, target_lap_dur, target_lap_num)
            issue_meta: dict[int, tuple[int, float, float, float, int]] = {}
            for idx_lp, lp in enumerate(ordered_laps):
                stream.observe(lp)
                if not lp.is_clean or lp.is_pit_in or lp.is_pit_out or lp.is_neutralized:
                    continue
                target = by_key.get((lp.driver_number, lp.stint_number, lp.lap_number + horizon))
                if (
                    target is None
                    or not target.is_clean
                    or target.is_pit_in
                    or target.is_pit_out
                    or target.is_neutralized
                ):
                    continue
                feat_res = stream.build_features(lp, horizon=horizon)
                if feat_res is None:
                    continue
                fv, m1_m, m1_s = feat_res
                issue_meta[idx_lp] = (
                    len(race_feats),
                    m1_m,
                    m1_s,
                    target.lap_duration,
                    lp.lap_number + horizon,
                )
                race_feats.append(fv)

            if not race_feats:
                continue

            # Batch-predict stateless models once per race (identical outputs, 200x faster)
            x_race = np.vstack(race_feats)
            pred_ml1_res = ml1_reg.predict(x_race)
            pred_q10_res = q10.predict(x_race)
            pred_q50_res = q50.predict(x_race)
            pred_q90_res = q90.predict(x_race)
            pred_mlp_res = np.clip(mlp.predict(x_race), -4.5, 4.5)

            # Pass 2: strictly causal lap-by-lap delayed-feedback ACI & CQR conformal updates
            aci_ml1 = OnlineACI(alpha=0.20, step_size=0.04, horizon=horizon)
            aci_mlp = OnlineACI(alpha=0.20, step_size=0.04, horizon=horizon)
            cqr_margin = 0.0
            pending_cqr: dict[tuple[int, int, int], tuple[float, float]] = {}

            for idx_lp, lp in enumerate(ordered_laps):
                aci_ml1.resolve_if_present(lp)
                aci_mlp.resolve_if_present(lp)
                cqr_key = (lp.driver_number, lp.stint_number, lp.lap_number)
                prev_bounds = pending_cqr.pop(cqr_key, None)
                if prev_bounds is not None and lp.is_clean:
                    lo_p, hi_p = prev_bounds
                    missed = 1.0 if (lp.lap_duration < lo_p or lp.lap_duration > hi_p) else 0.0
                    cqr_margin = float(
                        np.clip(cqr_margin + (0.04 / horizon) * (missed - 0.20), -0.4, 1.5)
                    )

                meta = issue_meta.get(idx_lp)
                if meta is None:
                    continue
                fi, m1_m, m1_s, y_true, target_ln = meta

                # 1. ML-1 Hybrid + OnlineACI
                p_ml1 = m1_m + float(pred_ml1_res[fi])
                sd_ml1 = max(0.5 * m1_s + 0.5 * ml1_std_floor, 0.20)
                lo_hw, hi_hw = aci_ml1.register_bounds(
                    lp.driver_number,
                    target_ln,
                    p_ml1,
                    sd_ml1,
                    stint_number=lp.stint_number,
                )
                ml1_lo, ml1_hi = p_ml1 - lo_hw, p_ml1 + hi_hw
                ml1_errs.append(abs(y_true - p_ml1))
                ml1_winks.append(_winkler_score(y_true, ml1_lo, ml1_hi))
                ml1_covs.append(1.0 if ml1_lo <= y_true <= ml1_hi else 0.0)

                # 2. CQR Quantile GBDT + Online Conformal Margin
                r10 = float(pred_q10_res[fi])
                r50 = float(pred_q50_res[fi])
                r90 = float(pred_q90_res[fi])
                p_cqr = m1_m + r50
                cqr_lo = min(m1_m + r10, p_cqr - 0.15) - cqr_margin
                cqr_hi = max(m1_m + r90, p_cqr + 0.15) + cqr_margin
                pending_cqr[(lp.driver_number, lp.stint_number, target_ln)] = (cqr_lo, cqr_hi)
                cqr_errs.append(abs(y_true - p_cqr))
                cqr_winks.append(_winkler_score(y_true, cqr_lo, cqr_hi))
                cqr_covs.append(1.0 if cqr_lo <= y_true <= cqr_hi else 0.0)

                # 3. Neural Residual MLP + OnlineACI
                p_mlp = m1_m + float(pred_mlp_res[fi])
                sd_mlp = max(0.5 * m1_s + 0.5 * mlp_std, 0.20)
                m_lo_hw, m_hi_hw = aci_mlp.register_bounds(
                    lp.driver_number,
                    target_ln,
                    p_mlp,
                    sd_mlp,
                    stint_number=lp.stint_number,
                )
                mlp_lo, mlp_hi = p_mlp - m_lo_hw, p_mlp + m_hi_hw
                mlp_errs.append(abs(y_true - p_mlp))
                mlp_winks.append(_winkler_score(y_true, mlp_lo, mlp_hi))
                mlp_covs.append(1.0 if mlp_lo <= y_true <= mlp_hi else 0.0)

        return PaceCandidateSplitMetrics(
            split=split_name,
            n_points=len(ml1_errs),
            ml1_mae_s=round(float(np.mean(ml1_errs)), 4),
            ml1_winkler80_s=round(float(np.mean(ml1_winks)), 4),
            ml1_cov80=round(float(np.mean(ml1_covs)), 4),
            cqr_mae_s=round(float(np.mean(cqr_errs)), 4),
            cqr_winkler80_s=round(float(np.mean(cqr_winks)), 4),
            cqr_cov80=round(float(np.mean(cqr_covs)), 4),
            mlp_mae_s=round(float(np.mean(mlp_errs)), 4),
            mlp_winkler80_s=round(float(np.mean(mlp_winks)), 4),
            mlp_cov80=round(float(np.mean(mlp_covs)), 4),
        )

    m25 = _eval_split("holdout_2025", holdout_2025)
    m26 = _eval_split("holdout_2026", holdout_2026)

    cqr_pass = (
        m25.cqr_winkler80_s < m25.ml1_winkler80_s
        and m26.cqr_winkler80_s < m26.ml1_winkler80_s
        and m25.cqr_cov80 >= 0.77
        and m26.cqr_cov80 >= 0.77
    )
    mlp_pass = (
        m25.mlp_mae_s < m25.ml1_mae_s
        and m26.mlp_mae_s < m26.ml1_mae_s
        and m25.mlp_winkler80_s < m25.ml1_winkler80_s
        and m26.mlp_winkler80_s < m26.ml1_winkler80_s
    )

    cqr_v = "PASSED" if cqr_pass else "NEGATIVE_REJECTED"
    mlp_v = "PASSED" if mlp_pass else "NEGATIVE_REJECTED"
    summary = (
        f"h={horizon} unseen 2025/2026 gate vs ML-1: "
        f"CQR ({cqr_v}, Winkler80 {m25.cqr_winkler80_s:.3f}/{m26.cqr_winkler80_s:.3f} "
        f"vs ML-1 {m25.ml1_winkler80_s:.3f}/{m26.ml1_winkler80_s:.3f}), "
        f"Neural MLP ({mlp_v}, MAE {m25.mlp_mae_s:.3f}/{m26.mlp_mae_s:.3f} "
        f"vs ML-1 {m25.ml1_mae_s:.3f}/{m26.ml1_mae_s:.3f})."
    )
    return frontier, FrontierPaceBenchmarkReport(
        horizon=horizon,
        cqr_verdict=cqr_v,
        mlp_verdict=mlp_v,
        summary=summary,
        metrics_2025=m25,
        metrics_2026=m26,
    )
