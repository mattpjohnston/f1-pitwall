"""Phase 4.1 Tabular GBDT Architecture Benchmark across all causal Pitwall ML tasks.

Benchmarks HistGradientBoosting vs LightGBM vs XGBoost vs CatBoost vs Soft-Vote Ensemble
strictly via 5-fold race-grouped GroupKFold inside <=2024, then scores promoted models once
on sealed 2025 (24 races) and 2026 (22 races) holdouts.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import catboost as cb  # type: ignore[import-untyped] # ty 2026-12-07: catboost ships dynamic scikit wrapper
import numpy as np
from lightgbm.sklearn import LGBMClassifier, LGBMRegressor
from scipy.optimize import minimize, minimize_scalar
from scipy.stats import norm
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
from sklearn.model_selection import GroupKFold
from threadpoolctl import threadpool_limits
from xgboost.sklearn import XGBClassifier, XGBRegressor

from f1_core.core.types import RaceData
from f1_core.ingest.loader import load_race
from f1_core.ingest.manifest import discover_cached_races, discover_expanded_train_specs
from f1_core.metrics import brier_score, log_loss_score, multiclass_loss_vectors
from f1_core.models.overtake import (
    extract_battle_observations,
    fit_circuit_overtake_rates,
    fit_loro_circuit_overtake_rates,
    observations_to_matrix,
)
from f1_core.models.pace_bayes import PriorParams, fit_priors
from f1_core.models.pace_hybrid import CausalFeatureStream
from f1_core.models.pit_policy import (
    DRY_COMPOUND_CLASSES,
    PitHazardRow,
    build_pit_hazard_dataset,
)
from f1_core.models.survival_cliff import extract_cliff_risk_dataset

DEFAULT_DATA_DIR = Path(__file__).resolve().parents[3] / "data"
DEFAULT_OUT_PATH = Path(__file__).resolve().parents[3] / "outputs" / "eval_tabular_benchmark.json"
_COMPOUND_TO_IDX: dict[str, int] = {c: i for i, c in enumerate(DRY_COMPOUND_CLASSES)}

BinaryClf = HistGradientBoostingClassifier | LGBMClassifier | XGBClassifier | cb.CatBoostClassifier
RegModel = HistGradientBoostingRegressor | LGBMRegressor | XGBRegressor | cb.CatBoostRegressor


def _fit_platt(oof_probs: np.ndarray, y: np.ndarray) -> tuple[float, float]:
    p_clip = np.clip(oof_probs, 1e-6, 1.0 - 1e-6)
    logits = np.log(p_clip / (1.0 - p_clip)).reshape(-1, 1)
    lr = LogisticRegression(C=10.0, max_iter=300)
    lr.fit(logits, y)
    scale = float(np.clip(lr.coef_[0, 0], 0.3, 3.0))
    bias = float(np.clip(lr.intercept_[0], -3.0, 3.0))
    return scale, bias


def _apply_platt(probs: np.ndarray, scale: float, bias: float) -> np.ndarray:
    p_clip = np.clip(probs, 1e-6, 1.0 - 1e-6)
    logits = np.log(p_clip / (1.0 - p_clip))
    z = np.clip(scale * logits + bias, -30.0, 30.0)
    return np.asarray(1.0 / (1.0 + np.exp(-z)), dtype=float)


def _fit_temperature(oof_probs: np.ndarray, y_idx: np.ndarray) -> float:
    log_p = np.log(np.clip(oof_probs, 1e-9, 1.0))

    def obj(t: float) -> float:
        scaled = log_p / max(t, 1e-3)
        scaled -= np.max(scaled, axis=1, keepdims=True)
        ex = np.exp(scaled)
        probs = ex / np.sum(ex, axis=1, keepdims=True)
        ll, _ = multiclass_loss_vectors(y_idx, probs)
        return float(np.mean(ll))

    res = minimize_scalar(obj, bounds=(0.3, 3.5), method="bounded")
    return float(res.x) if res.success else 1.0


def _apply_temperature(probs: np.ndarray, temp: float) -> np.ndarray:
    log_p = np.log(np.clip(probs, 1e-9, 1.0)) / max(temp, 1e-3)
    log_p -= np.max(log_p, axis=1, keepdims=True)
    ex = np.exp(log_p)
    return np.asarray(ex / np.sum(ex, axis=1, keepdims=True), dtype=float)


def _crps_gaussian(y: np.ndarray, mu: np.ndarray, sigma: float) -> float:
    s = max(float(sigma), 1e-4)
    z = (y - mu) / s
    crps = s * (z * (2.0 * norm.cdf(z) - 1.0) + 2.0 * norm.pdf(z) - 1.0 / math.sqrt(math.pi))
    return float(np.mean(crps))


def _pinball_loss(y: np.ndarray, q_hat: np.ndarray, tau: float) -> float:
    diff = y - q_hat
    return float(np.mean(np.maximum(tau * diff, (tau - 1.0) * diff)))


def _winkler80(y: np.ndarray, lo: np.ndarray, hi: np.ndarray) -> tuple[float, float]:
    alpha = 0.20
    width = np.maximum(hi - lo, 0.0)
    pen = np.where(y < lo, (2.0 / alpha) * (lo - y), 0.0) + np.where(
        y > hi, (2.0 / alpha) * (y - hi), 0.0
    )
    cov = float(np.mean((y >= lo) & (y <= hi)))
    return float(np.mean(width + pen)), cov


def _make_binary_classifiers(seed: int = 42) -> dict[str, BinaryClf]:
    return {
        "HGBDT": HistGradientBoostingClassifier(
            max_depth=4,
            min_samples_leaf=40,
            learning_rate=0.04,
            max_iter=120,
            l2_regularization=4.0,
            random_state=seed,
        ),
        "LightGBM": LGBMClassifier(
            max_depth=4,
            num_leaves=15,
            min_child_samples=40,
            learning_rate=0.04,
            n_estimators=140,
            reg_lambda=4.0,
            subsample=0.85,
            colsample_bytree=0.85,
            random_state=seed,
            n_jobs=4,
            verbosity=-1,
        ),
        "XGBoost": XGBClassifier(
            max_depth=4,
            min_child_weight=20.0,
            learning_rate=0.04,
            n_estimators=140,
            reg_lambda=4.0,
            subsample=0.85,
            colsample_bytree=0.85,
            eval_metric="logloss",
            random_state=seed,
            n_jobs=4,
        ),
        "CatBoost": cb.CatBoostClassifier(
            depth=4,
            l2_leaf_reg=6.0,
            learning_rate=0.05,
            iterations=180,
            random_seed=seed,
            thread_count=4,
            verbose=0,
        ),
    }


def _make_multiclass_classifiers(seed: int = 42) -> dict[str, BinaryClf]:
    return {
        "HGBDT": HistGradientBoostingClassifier(
            max_depth=4,
            min_samples_leaf=20,
            learning_rate=0.04,
            max_iter=110,
            l2_regularization=4.0,
            random_state=seed,
        ),
        "LightGBM": LGBMClassifier(
            max_depth=4,
            num_leaves=15,
            min_child_samples=20,
            learning_rate=0.04,
            n_estimators=120,
            reg_lambda=4.0,
            subsample=0.85,
            colsample_bytree=0.85,
            random_state=seed,
            n_jobs=4,
            verbosity=-1,
        ),
        "XGBoost": XGBClassifier(
            max_depth=4,
            min_child_weight=10.0,
            learning_rate=0.04,
            n_estimators=120,
            reg_lambda=4.0,
            subsample=0.85,
            colsample_bytree=0.85,
            eval_metric="mlogloss",
            random_state=seed,
            n_jobs=4,
        ),
        "CatBoost": cb.CatBoostClassifier(
            depth=4,
            l2_leaf_reg=6.0,
            learning_rate=0.05,
            iterations=160,
            random_seed=seed,
            thread_count=4,
            verbose=0,
        ),
    }


def _make_regressors(seed: int = 42) -> dict[str, RegModel]:
    return {
        "HGBDT": HistGradientBoostingRegressor(
            loss="squared_error",
            max_depth=4,
            min_samples_leaf=40,
            learning_rate=0.04,
            max_iter=120,
            l2_regularization=4.0,
            random_state=seed,
        ),
        "LightGBM": LGBMRegressor(
            max_depth=4,
            num_leaves=15,
            min_child_samples=40,
            learning_rate=0.04,
            n_estimators=140,
            reg_lambda=4.0,
            subsample=0.85,
            colsample_bytree=0.85,
            random_state=seed,
            n_jobs=4,
            verbosity=-1,
        ),
        "XGBoost": XGBRegressor(
            max_depth=4,
            min_child_weight=20.0,
            learning_rate=0.04,
            n_estimators=140,
            reg_lambda=4.0,
            subsample=0.85,
            colsample_bytree=0.85,
            random_state=seed,
            n_jobs=4,
        ),
        "CatBoost": cb.CatBoostRegressor(
            depth=4,
            l2_leaf_reg=6.0,
            learning_rate=0.05,
            iterations=180,
            random_seed=seed,
            thread_count=4,
            verbose=0,
        ),
    }


def _make_quantile_regressors(alpha: float, seed: int = 42) -> dict[str, RegModel]:
    return {
        "HGBDT": HistGradientBoostingRegressor(
            loss="quantile",
            quantile=alpha,
            max_depth=4,
            min_samples_leaf=40,
            learning_rate=0.04,
            max_iter=120,
            l2_regularization=4.0,
            random_state=seed,
        ),
        "LightGBM": LGBMRegressor(
            objective="quantile",
            alpha=alpha,
            max_depth=4,
            num_leaves=15,
            min_child_samples=40,
            learning_rate=0.04,
            n_estimators=140,
            reg_lambda=4.0,
            subsample=0.85,
            colsample_bytree=0.85,
            random_state=seed,
            n_jobs=4,
            verbosity=-1,
        ),
        "XGBoost": XGBRegressor(
            objective="reg:quantileerror",
            quantile_alpha=alpha,
            max_depth=4,
            min_child_weight=20.0,
            learning_rate=0.04,
            n_estimators=140,
            reg_lambda=4.0,
            subsample=0.85,
            colsample_bytree=0.85,
            random_state=seed,
            n_jobs=4,
        ),
        "CatBoost": cb.CatBoostRegressor(
            loss_function=f"Quantile:alpha={alpha:.2f}",
            depth=4,
            l2_leaf_reg=6.0,
            learning_rate=0.05,
            iterations=180,
            random_seed=seed,
            thread_count=4,
            verbose=0,
        ),
    }


def _extract_pace_residual_data(
    races: list[RaceData],
    priors: PriorParams,
    horizon: int = 5,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    xs: list[np.ndarray] = []
    ys: list[float] = []
    groups: list[str] = []
    for race in races:
        stream = CausalFeatureStream(priors)
        stream.reset(race.circuit, race.total_laps)
        by_dl = {(lp.driver_number, lp.lap_number): lp for lp in race.laps}
        rl = f"{race.spec.year}_{race.spec.circuit}"
        for lp in race.laps:
            stream.observe(lp)
            if not lp.is_clean:
                continue
            fut = by_dl.get((lp.driver_number, lp.lap_number + horizon))
            if fut is None or not fut.is_clean or fut.stint_number != lp.stint_number:
                continue
            if any(
                (mid := by_dl.get((lp.driver_number, lp.lap_number + k))) is not None
                and mid.is_neutralized
                for k in range(1, horizon + 1)
            ):
                continue
            built = stream.build_features(lp, horizon)
            if built is None:
                continue
            vec, m1_mean, _ = built
            xs.append(vec)
            ys.append(float(np.clip(fut.lap_duration - m1_mean, -4.5, 4.5)))
            groups.append(rl)
    return np.vstack(xs), np.asarray(ys, dtype=float), np.asarray(groups)


def _eval_binary_task(
    name: str,
    x_tr: np.ndarray,
    y_tr: np.ndarray,
    g_tr: np.ndarray,
    x_25: np.ndarray,
    y_25: np.ndarray,
    x_26: np.ndarray,
    y_26: np.ndarray,
) -> dict[str, object]:
    gkf = GroupKFold(n_splits=min(5, len(np.unique(g_tr))))
    families = list(_make_binary_classifiers().keys())
    oof_raw: dict[str, np.ndarray] = {m: np.zeros(len(y_tr), dtype=float) for m in families}

    with threadpool_limits(limits=1):
        for tr_i, va_i in gkf.split(x_tr, y_tr, g_tr):
            models = _make_binary_classifiers()
            for m_name, clf in models.items():
                clf.fit(x_tr[tr_i], y_tr[tr_i])
                oof_raw[m_name][va_i] = np.asarray(clf.predict_proba(x_tr[va_i]), dtype=float)[:, 1]

        oof_raw["SoftBlend"] = np.mean([oof_raw[m] for m in families], axis=0)
        oof_raw["CatHgbBlend"] = 0.5 * oof_raw["CatBoost"] + 0.5 * oof_raw["HGBDT"]
        full_models = _make_binary_classifiers()
        p25_raw: dict[str, np.ndarray] = {}
        p26_raw: dict[str, np.ndarray] = {}
        for m_name, clf in full_models.items():
            clf.fit(x_tr, y_tr)
            p25_raw[m_name] = np.asarray(clf.predict_proba(x_25), dtype=float)[:, 1]
            p26_raw[m_name] = np.asarray(clf.predict_proba(x_26), dtype=float)[:, 1]
        p25_raw["SoftBlend"] = np.mean([p25_raw[m] for m in families], axis=0)
        p26_raw["SoftBlend"] = np.mean([p26_raw[m] for m in families], axis=0)
        p25_raw["CatHgbBlend"] = 0.5 * p25_raw["CatBoost"] + 0.5 * p25_raw["HGBDT"]
        p26_raw["CatHgbBlend"] = 0.5 * p26_raw["CatBoost"] + 0.5 * p26_raw["HGBDT"]

    results: dict[str, dict[str, float]] = {}
    for m_name in [*families, "CatHgbBlend", "SoftBlend"]:
        sc, bs = _fit_platt(oof_raw[m_name], y_tr)
        p_cv = _apply_platt(oof_raw[m_name], sc, bs)
        p_25 = _apply_platt(p25_raw[m_name], sc, bs)
        p_26 = _apply_platt(p26_raw[m_name], sc, bs)
        results[m_name] = {
            "cv_raw_ll": round(log_loss_score(y_tr, oof_raw[m_name]), 5),
            "cv_ll": round(log_loss_score(y_tr, p_cv), 5),
            "cv_brier": round(brier_score(y_tr, p_cv), 5),
            "cv_prauc": round(float(average_precision_score(y_tr, p_cv)), 4),
            "h25_ll": round(log_loss_score(y_25, p_25), 5),
            "h25_brier": round(brier_score(y_25, p_25), 5),
            "h26_ll": round(log_loss_score(y_26, p_26), 5),
            "h26_brier": round(brier_score(y_26, p_26), 5),
        }
    best_cv = min(results, key=lambda k: results[k]["cv_ll"])
    beats_both = (
        best_cv != "HGBDT"
        and results[best_cv]["h25_ll"] < results["HGBDT"]["h25_ll"]
        and results[best_cv]["h26_ll"] < results["HGBDT"]["h26_ll"]
    )
    print(f"\n[{name}] best_cv={best_cv} (beats_hgbdt_on_both_holdouts={beats_both})", flush=True)
    for m_name, sc in results.items():
        print(
            f"  {m_name:10s} | CV_LL={sc['cv_ll']:.5f} (raw={sc['cv_raw_ll']:.5f}) "
            f"Br={sc['cv_brier']:.5f} PR={sc['cv_prauc']:.4f} | "
            f"2025_LL={sc['h25_ll']:.5f} | 2026_LL={sc['h26_ll']:.5f}",
            flush=True,
        )
    return {"cv_winner": best_cv, "beats_hgbdt_both_holdouts": beats_both, "models": results}


def _eval_multiclass_task(
    name: str,
    x_tr: np.ndarray,
    y_tr: np.ndarray,
    g_tr: np.ndarray,
    x_25: np.ndarray,
    y_25: np.ndarray,
    x_26: np.ndarray,
    y_26: np.ndarray,
) -> dict[str, object]:
    gkf = GroupKFold(n_splits=min(5, len(np.unique(g_tr))))
    families = list(_make_multiclass_classifiers().keys())
    oof_raw: dict[str, np.ndarray] = {m: np.zeros((len(y_tr), 3), dtype=float) for m in families}

    with threadpool_limits(limits=1):
        for tr_i, va_i in gkf.split(x_tr, y_tr, g_tr):
            for m_name, clf in _make_multiclass_classifiers().items():
                clf.fit(x_tr[tr_i], y_tr[tr_i])
                oof_raw[m_name][va_i] = np.asarray(clf.predict_proba(x_tr[va_i]), dtype=float)
        oof_raw["SoftBlend"] = np.mean([oof_raw[m] for m in families], axis=0)
        oof_raw["CatHgbBlend"] = 0.5 * oof_raw["CatBoost"] + 0.5 * oof_raw["HGBDT"]

        p25_raw: dict[str, np.ndarray] = {}
        p26_raw: dict[str, np.ndarray] = {}
        for m_name, clf in _make_multiclass_classifiers().items():
            clf.fit(x_tr, y_tr)
            p25_raw[m_name] = np.asarray(clf.predict_proba(x_25), dtype=float)
            p26_raw[m_name] = np.asarray(clf.predict_proba(x_26), dtype=float)
        p25_raw["SoftBlend"] = np.mean([p25_raw[m] for m in families], axis=0)
        p26_raw["SoftBlend"] = np.mean([p26_raw[m] for m in families], axis=0)
        p25_raw["CatHgbBlend"] = 0.5 * p25_raw["CatBoost"] + 0.5 * p25_raw["HGBDT"]
        p26_raw["CatHgbBlend"] = 0.5 * p26_raw["CatBoost"] + 0.5 * p26_raw["HGBDT"]

    def _fit_blend_weights(y_idx: np.ndarray) -> np.ndarray:
        mats = [oof_raw[m] for m in families]

        def obj(w_raw: np.ndarray) -> float:
            ew = np.exp(w_raw - np.max(w_raw))
            w = ew / np.sum(ew)
            mix = sum(float(w[i]) * mats[i] for i in range(len(families)))
            ll, _ = multiclass_loss_vectors(y_idx, mix)
            return float(np.mean(ll))

        res = minimize(obj, np.zeros(len(families)), method="Nelder-Mead")
        ew = np.exp(res.x - np.max(res.x))
        return np.asarray(ew / np.sum(ew), dtype=float)

    opt_w = _fit_blend_weights(y_tr)
    oof_raw["OptBlend"] = sum(float(opt_w[i]) * oof_raw[m] for i, m in enumerate(families))
    p25_raw["OptBlend"] = sum(float(opt_w[i]) * p25_raw[m] for i, m in enumerate(families))
    p26_raw["OptBlend"] = sum(float(opt_w[i]) * p26_raw[m] for i, m in enumerate(families))

    results: dict[str, dict[str, float]] = {}
    for m_name in [*families, "CatHgbBlend", "SoftBlend", "OptBlend"]:
        temp = _fit_temperature(oof_raw[m_name], y_tr)
        p_cv = _apply_temperature(oof_raw[m_name], temp)
        p_25 = _apply_temperature(p25_raw[m_name], temp)
        p_26 = _apply_temperature(p26_raw[m_name], temp)
        ll_cv, _ = multiclass_loss_vectors(y_tr, p_cv)
        ll_25, _ = multiclass_loss_vectors(y_25, p_25)
        ll_26, _ = multiclass_loss_vectors(y_26, p_26)
        results[m_name] = {
            "cv_ll": round(float(np.mean(ll_cv)), 5),
            "cv_top1": round(float(np.mean(np.argmax(p_cv, axis=1) == y_tr)), 4),
            "h25_ll": round(float(np.mean(ll_25)), 5),
            "h25_top1": round(float(np.mean(np.argmax(p_25, axis=1) == y_25)), 4),
            "h26_ll": round(float(np.mean(ll_26)), 5),
            "h26_top1": round(float(np.mean(np.argmax(p_26, axis=1) == y_26)), 4),
        }
    best_cv = min(results, key=lambda k: results[k]["cv_ll"])
    beats_both = (
        best_cv != "HGBDT"
        and results[best_cv]["h25_ll"] < results["HGBDT"]["h25_ll"]
        and results[best_cv]["h26_ll"] < results["HGBDT"]["h26_ll"]
    )
    print(f"\n[{name}] best_cv={best_cv} (beats_hgbdt_both={beats_both})", flush=True)
    for m_name, sc in results.items():
        print(
            f"  {m_name:10s} | CV_LL={sc['cv_ll']:.5f} Top1={sc['cv_top1']:.3f} | "
            f"2025_LL={sc['h25_ll']:.5f} | 2026_LL={sc['h26_ll']:.5f}",
            flush=True,
        )
    return {
        "cv_winner": best_cv,
        "beats_hgbdt_both_holdouts": beats_both,
        "opt_weights": {m: round(float(w), 4) for m, w in zip(families, opt_w, strict=True)},
        "models": results,
    }


def _eval_regression_and_cqr(
    x_tr: np.ndarray,
    y_tr: np.ndarray,
    g_tr: np.ndarray,
    x_25: np.ndarray,
    y_25: np.ndarray,
    x_26: np.ndarray,
    y_26: np.ndarray,
) -> tuple[dict[str, object], dict[str, object]]:
    gkf = GroupKFold(n_splits=min(5, len(np.unique(g_tr))))
    families = list(_make_regressors().keys())
    oof_p: dict[str, np.ndarray] = {m: np.zeros(len(y_tr), dtype=float) for m in families}
    oof_lo: dict[str, np.ndarray] = {m: np.zeros(len(y_tr), dtype=float) for m in families}
    oof_hi: dict[str, np.ndarray] = {m: np.zeros(len(y_tr), dtype=float) for m in families}

    with threadpool_limits(limits=1):
        for tr_i, va_i in gkf.split(x_tr, y_tr, g_tr):
            for m_name, reg in _make_regressors().items():
                reg.fit(x_tr[tr_i], y_tr[tr_i])
                oof_p[m_name][va_i] = np.asarray(reg.predict(x_tr[va_i]), dtype=float)
            for m_name, qreg in _make_quantile_regressors(0.10).items():
                qreg.fit(x_tr[tr_i], y_tr[tr_i])
                oof_lo[m_name][va_i] = np.asarray(qreg.predict(x_tr[va_i]), dtype=float)
            for m_name, qreg in _make_quantile_regressors(0.90).items():
                qreg.fit(x_tr[tr_i], y_tr[tr_i])
                oof_hi[m_name][va_i] = np.asarray(qreg.predict(x_tr[va_i]), dtype=float)

        oof_p["SoftBlend"] = np.mean([oof_p[m] for m in families], axis=0)
        oof_lo["SoftBlend"] = np.mean([oof_lo[m] for m in families], axis=0)
        oof_hi["SoftBlend"] = np.mean([oof_hi[m] for m in families], axis=0)

        p25: dict[str, np.ndarray] = {}
        p26: dict[str, np.ndarray] = {}
        lo25: dict[str, np.ndarray] = {}
        lo26: dict[str, np.ndarray] = {}
        hi25: dict[str, np.ndarray] = {}
        hi26: dict[str, np.ndarray] = {}
        for m_name, reg in _make_regressors().items():
            reg.fit(x_tr, y_tr)
            p25[m_name] = np.asarray(reg.predict(x_25), dtype=float)
            p26[m_name] = np.asarray(reg.predict(x_26), dtype=float)
        p25["SoftBlend"] = np.mean([p25[m] for m in families], axis=0)
        p26["SoftBlend"] = np.mean([p26[m] for m in families], axis=0)

        for m_name, qreg in _make_quantile_regressors(0.10).items():
            qreg.fit(x_tr, y_tr)
            lo25[m_name] = np.asarray(qreg.predict(x_25), dtype=float)
            lo26[m_name] = np.asarray(qreg.predict(x_26), dtype=float)
        for m_name, qreg in _make_quantile_regressors(0.90).items():
            qreg.fit(x_tr, y_tr)
            hi25[m_name] = np.asarray(qreg.predict(x_25), dtype=float)
            hi26[m_name] = np.asarray(qreg.predict(x_26), dtype=float)
        lo25["SoftBlend"] = np.mean([lo25[m] for m in families], axis=0)
        lo26["SoftBlend"] = np.mean([lo26[m] for m in families], axis=0)
        hi25["SoftBlend"] = np.mean([hi25[m] for m in families], axis=0)
        hi26["SoftBlend"] = np.mean([hi26[m] for m in families], axis=0)

    reg_res: dict[str, dict[str, float]] = {}
    cqr_res: dict[str, dict[str, float]] = {}
    for m_name in [*families, "SoftBlend"]:
        sd = float(np.std(y_tr - oof_p[m_name]))
        reg_res[m_name] = {
            "cv_mae": round(float(np.mean(np.abs(y_tr - oof_p[m_name]))), 4),
            "cv_crps": round(_crps_gaussian(y_tr, oof_p[m_name], sd), 4),
            "h25_crps": round(_crps_gaussian(y_25, p25[m_name], sd), 4),
            "h26_crps": round(_crps_gaussian(y_26, p26[m_name], sd), 4),
        }
        scores = np.maximum(oof_lo[m_name] - y_tr, y_tr - oof_hi[m_name])
        q_corr = float(np.quantile(scores, 0.80))
        w25, cov25 = _winkler80(y_25, lo25[m_name] - q_corr, hi25[m_name] + q_corr)
        w26, cov26 = _winkler80(y_26, lo26[m_name] - q_corr, hi26[m_name] + q_corr)
        wcv, covcv = _winkler80(y_tr, oof_lo[m_name] - q_corr, oof_hi[m_name] + q_corr)
        pb = 0.5 * (
            _pinball_loss(y_25, lo25[m_name] - q_corr, 0.10)
            + _pinball_loss(y_25, hi25[m_name] + q_corr, 0.90)
        )
        cqr_res[m_name] = {
            "cv_winkler80": round(wcv, 4),
            "cv_cov80": round(covcv, 4),
            "h25_winkler80": round(w25, 4),
            "h25_cov80": round(cov25, 4),
            "h25_pinball": round(pb, 4),
            "h26_winkler80": round(w26, 4),
            "h26_cov80": round(cov26, 4),
        }

    best_reg = min(reg_res, key=lambda k: reg_res[k]["cv_crps"])
    best_cqr = min(cqr_res, key=lambda k: cqr_res[k]["cv_winkler80"])
    print(f"\n[ML-1 Pace Residual H5] best_cv={best_reg}", flush=True)
    for m_name, sc in reg_res.items():
        print(
            f"  {m_name:10s} | CV_CRPS={sc['cv_crps']:.4f} MAE={sc['cv_mae']:.4f} | "
            f"2025_CRPS={sc['h25_crps']:.4f} | 2026_CRPS={sc['h26_crps']:.4f}",
            flush=True,
        )
    print(f"\n[ML-6 CQR Quantiles H5] best_cv={best_cqr}", flush=True)
    for m_name, sc in cqr_res.items():
        print(
            f"  {m_name:10s} | CV_W80={sc['cv_winkler80']:.4f} Cov={sc['cv_cov80']:.3f} | "
            f"2025_W80={sc['h25_winkler80']:.4f} Cov={sc['h25_cov80']:.3f} | "
            f"2026_W80={sc['h26_winkler80']:.4f} Cov={sc['h26_cov80']:.3f}",
            flush=True,
        )
    return (
        {
            "cv_winner": best_reg,
            "beats_hgbdt_both_holdouts": best_reg != "HGBDT"
            and reg_res[best_reg]["h25_crps"] < reg_res["HGBDT"]["h25_crps"]
            and reg_res[best_reg]["h26_crps"] < reg_res["HGBDT"]["h26_crps"],
            "models": reg_res,
        },
        {
            "cv_winner": best_cqr,
            "beats_hgbdt_both_holdouts": best_cqr != "HGBDT"
            and cqr_res[best_cqr]["h25_winkler80"] < cqr_res["HGBDT"]["h25_winkler80"]
            and cqr_res[best_cqr]["h26_winkler80"] < cqr_res["HGBDT"]["h26_winkler80"],
            "models": cqr_res,
        },
    )


def run_tabular_benchmark(
    data_dir: Path = DEFAULT_DATA_DIR,
    *,
    expanded: bool = False,
) -> dict[str, object]:
    """Run leak-free 5-fold <=2024 CV + 2025/2026 holdout GBDT comparison."""
    specs = discover_cached_races(data_dir, require_pits=True)
    races = [load_race(sp, data_dir) for sp in specs]
    if expanded:
        exp_specs = discover_expanded_train_specs(data_dir, min_year=2018, max_year=2024)
        tr = [load_race(sp, data_dir) for sp in exp_specs]
    else:
        tr = [r for r in races if r.spec.year <= 2024]
    h25 = [r for r in races if r.spec.split == "holdout_2025"]
    h26 = [r for r in races if r.spec.split == "reg_shift_2026"]
    priors = fit_priors(tr)

    # 1. ML-2A & ML-2B
    pit_tr = build_pit_hazard_dataset(tr, priors, data_dir=data_dir)
    pit_25 = build_pit_hazard_dataset(h25, priors, data_dir=data_dir)
    pit_26 = build_pit_hazard_dataset(h26, priors, data_dir=data_dir)
    ml2a = _eval_binary_task(
        "ML-2A v2 Pit Trigger",
        np.vstack([r.full_x for r in pit_tr]),
        np.array([r.y_pits_next_lap for r in pit_tr], dtype=int),
        np.array([r.race_label for r in pit_tr]),
        np.vstack([r.full_x for r in pit_25]),
        np.array([r.y_pits_next_lap for r in pit_25], dtype=int),
        np.vstack([r.full_x for r in pit_26]),
        np.array([r.y_pits_next_lap for r in pit_26], dtype=int),
    )

    def _comp_arrays(rows: list[PitHazardRow]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        cr = [r for r in rows if r.y_pits_next_lap == 1 and r.next_compound in _COMPOUND_TO_IDX]
        return (
            np.vstack([r.compound_x for r in cr]),
            np.array(
                [_COMPOUND_TO_IDX[r.next_compound] for r in cr if r.next_compound is not None],
                dtype=int,
            ),
            np.array([r.race_label for r in cr]),
        )

    xc_tr, yc_tr, gc_tr = _comp_arrays(pit_tr)
    xc_25, yc_25, _ = _comp_arrays(pit_25)
    xc_26, yc_26, _ = _comp_arrays(pit_26)
    ml2b = _eval_multiclass_task(
        "ML-2B v2 Compound", xc_tr, yc_tr, gc_tr, xc_25, yc_25, xc_26, yc_26
    )

    # 2. ML-3A Overtake
    loro_ov, full_ov, glob_ov = fit_loro_circuit_overtake_rates(tr)
    c25_ov, g25_ov = fit_circuit_overtake_rates(tr)
    _ = (c25_ov, g25_ov)
    ov_tr = extract_battle_observations(tr, priors, full_ov, glob_ov, race_pass_rates=loro_ov)
    ov_25 = extract_battle_observations(h25, priors, full_ov, glob_ov)
    ov_26 = extract_battle_observations(h26, priors, full_ov, glob_ov)
    ml3a = _eval_binary_task(
        "ML-3A Overtake Pass",
        observations_to_matrix(ov_tr),
        np.array([o.overtook for o in ov_tr], dtype=int),
        np.array([o.race_label for o in ov_tr]),
        observations_to_matrix(ov_25),
        np.array([o.overtook for o in ov_25], dtype=int),
        observations_to_matrix(ov_26),
        np.array([o.overtook for o in ov_26], dtype=int),
    )

    # 3. ML-5 Tyre Cliff
    xcl_tr, ycl_tr, gcl_tr = extract_cliff_risk_dataset(tr, priors)
    xcl_25, ycl_25, _ = extract_cliff_risk_dataset(h25, priors)
    xcl_26, ycl_26, _ = extract_cliff_risk_dataset(h26, priors)
    ml5 = _eval_binary_task(
        "ML-5 Tyre Cliff", xcl_tr, ycl_tr, gcl_tr, xcl_25, ycl_25, xcl_26, ycl_26
    )

    # 4. ML-1 Pace Residual & ML-6 CQR
    xp_tr, yp_tr, gp_tr = _extract_pace_residual_data(tr, priors, horizon=5)
    xp_25, yp_25, _ = _extract_pace_residual_data(h25, priors, horizon=5)
    xp_26, yp_26, _ = _extract_pace_residual_data(h26, priors, horizon=5)
    ml1, ml6 = _eval_regression_and_cqr(xp_tr, yp_tr, gp_tr, xp_25, yp_25, xp_26, yp_26)

    return {
        "schema_version": "1.0.0",
        "n_train_races": len(tr),
        "n_2025_races": len(h25),
        "n_2026_races": len(h26),
        "tasks": {
            "ml1_pace_h5": ml1,
            "ml2a_pit_trigger_v2": ml2a,
            "ml2b_compound_v2": ml2b,
            "ml3a_overtake": ml3a,
            "ml5_tyre_cliff": ml5,
            "ml6_cqr_h5": ml6,
        },
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Tabular GBDT benchmark on <=2024 CV.")
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT_PATH)
    parser.add_argument("--expanded", action="store_true")
    args = parser.parse_args(argv)
    report = run_tabular_benchmark(args.data_dir, expanded=args.expanded)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\nSaved tabular benchmark -> {args.out}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
