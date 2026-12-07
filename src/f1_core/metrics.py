"""Pure probabilistic scoring metrics and clustered bootstrap confidence intervals.

Zero internal dependencies so all models, simulators, and evaluation runners can share
one single source of truth for proper scoring rules and uncertainty intervals.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal

import numpy as np
from scipy.stats import norm

HORIZONS: tuple[int, ...] = (1, 3, 5, 10)
_VALID_CONTINUOUS_METRICS = frozenset({"mae", "crps", "nll"})


@dataclass
class ScoredPoint:
    race_label: str
    circuit: str
    year: int
    split: str
    driver_code: str
    compound: str
    stint_lap: int
    stint_key: str
    horizon: int
    actual: float
    pred_mean: float
    pred_std: float
    has_rain: bool
    is_dry_compound: bool


def _validate_same_length_finite(
    y_true: np.ndarray,
    preds: np.ndarray,
    extra: np.ndarray | None = None,
    cluster_keys: Sequence[str] | None = None,
) -> None:
    n = len(y_true)
    if len(preds) != n or (extra is not None and len(extra) != n):
        raise ValueError("Metric inputs must share the same length.")
    if cluster_keys is not None and len(cluster_keys) != n:
        raise ValueError("cluster_keys length must match target arrays.")
    if not (np.all(np.isfinite(y_true)) and np.all(np.isfinite(preds))):
        raise ValueError("Metric inputs contain NaN or Inf.")
    if extra is not None and not np.all(np.isfinite(extra)):
        raise ValueError("Metric comparison inputs contain NaN or Inf.")


def gaussian_crps(y: np.ndarray, mu: np.ndarray, sigma: np.ndarray) -> np.ndarray:
    """Closed-form Continuous Ranked Probability Score for Gaussian forecasts."""
    s = np.maximum(sigma, 1e-6)
    z = (y - mu) / s
    return s * (z * (2.0 * norm.cdf(z) - 1.0) + 2.0 * norm.pdf(z) - 1.0 / np.sqrt(np.pi))


def gaussian_nll(y: np.ndarray, mu: np.ndarray, sigma: np.ndarray) -> np.ndarray:
    """Gaussian negative log-likelihood per observation."""
    s = np.maximum(sigma, 1e-6)
    return 0.5 * np.log(2.0 * np.pi * s * s) + 0.5 * ((y - mu) / s) ** 2


def brier_score(y_true: np.ndarray, probs: np.ndarray) -> float:
    """Mean squared error for binary probability forecasts clipped to [0, 1]."""
    _validate_same_length_finite(y_true, probs)
    p = np.clip(probs, 0.0, 1.0)
    return float(np.mean((p - y_true) ** 2))


def log_loss_score(y_true: np.ndarray, probs: np.ndarray) -> float:
    """Clipped binary cross-entropy (LogLoss)."""
    _validate_same_length_finite(y_true, probs)
    p = np.clip(probs, 1e-6, 1.0 - 1e-6)
    return float(-np.mean(y_true * np.log(p) + (1.0 - y_true) * np.log(1.0 - p)))


def ece_score(y_true: np.ndarray, probs: np.ndarray, n_bins: int = 10) -> float:
    """Expected Calibration Error across equal-width probability bins on [0, 1]."""
    if n_bins < 1:
        raise ValueError(f"n_bins must be >= 1, got {n_bins}")
    _validate_same_length_finite(y_true, probs)
    n = len(y_true)
    if n == 0:
        return 0.0
    p = np.clip(probs, 0.0, 1.0)
    y = np.asarray(y_true, dtype=float)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for b in range(n_bins):
        lo = edges[b]
        hi = edges[b + 1]
        in_bin = (p >= lo) & (p <= hi if b == n_bins - 1 else p < hi)
        cnt = int(np.sum(in_bin))
        if cnt > 0:
            ece += (cnt / n) * abs(float(np.mean(p[in_bin])) - float(np.mean(y[in_bin])))
    return float(ece)


def multiclass_loss_vectors(
    y_true: np.ndarray,
    probs: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Per-row multi-class LogLoss and Brier score vectors."""
    if len(y_true) != len(probs):
        raise ValueError("y_true and probs must share row count.")
    if not np.all(np.isfinite(probs)):
        raise ValueError("Multi-class probabilities contain NaN or Inf.")
    probs_c = np.clip(probs, 1e-6, 1.0 - 1e-6)
    probs_c = probs_c / probs_c.sum(axis=1, keepdims=True)
    n = len(y_true)
    row_idx = np.arange(n)
    ll_vec = -np.log(probs_c[row_idx, y_true])
    one_hot = np.zeros_like(probs_c)
    one_hot[row_idx, y_true] = 1.0
    brier_vec = np.sum((probs_c - one_hot) ** 2, axis=1)
    return ll_vec, brier_vec


def summarize_points(pts: list[ScoredPoint]) -> dict[str, float]:
    """Summarize Gaussian forecast accuracy, proper scores, and nominal coverage."""
    if not pts:
        return {"n": 0.0}
    y = np.array([p.actual for p in pts], dtype=float)
    mu = np.array([p.pred_mean for p in pts], dtype=float)
    sd = np.array([p.pred_std for p in pts], dtype=float)
    err = y - mu
    abs_err = np.abs(err)
    return {
        "n": float(len(pts)),
        "mae": float(np.mean(abs_err)),
        "rmse": float(np.sqrt(np.mean(err * err))),
        "bias": float(np.mean(err)),
        "crps": float(np.mean(gaussian_crps(y, mu, sd))),
        "nll": float(np.mean(gaussian_nll(y, mu, sd))),
        "cov80": float(np.mean(abs_err <= 1.28155 * sd)),
        "cov90": float(np.mean(abs_err <= 1.64485 * sd)),
        "mean_std": float(np.mean(sd)),
    }


def cluster_bootstrap_diff(
    pts_a: list[ScoredPoint],
    pts_b: list[ScoredPoint],
    metric: str = "mae",
    n_boot: int = 1000,
    seed: int = 7,
    cluster_by: Literal["race", "stint"] = "race",
) -> dict[str, float]:
    """Clustered paired bootstrap CI for (model_a - model_b); negative = model_a better."""
    if metric not in _VALID_CONTINUOUS_METRICS:
        raise ValueError(
            f"Unsupported bootstrap metric {metric!r}; expected one of mae, crps, nll."
        )
    map_b = {(p.race_label, p.driver_code, p.stint_key, p.stint_lap, p.horizon): p for p in pts_b}
    by_cluster: dict[str, list[float]] = {}
    n_paired = 0
    for pa in pts_a:
        key = (pa.race_label, pa.driver_code, pa.stint_key, pa.stint_lap, pa.horizon)
        pb = map_b.get(key)
        if pb is None:
            continue
        n_paired += 1
        if metric == "mae":
            diff = abs(pa.actual - pa.pred_mean) - abs(pb.actual - pb.pred_mean)
        elif metric == "crps":
            ca = float(
                gaussian_crps(
                    np.array([pa.actual]), np.array([pa.pred_mean]), np.array([pa.pred_std])
                )[0]
            )
            cb = float(
                gaussian_crps(
                    np.array([pb.actual]), np.array([pb.pred_mean]), np.array([pb.pred_std])
                )[0]
            )
            diff = ca - cb
        else:
            na = float(
                gaussian_nll(
                    np.array([pa.actual]), np.array([pa.pred_mean]), np.array([pa.pred_std])
                )[0]
            )
            nb = float(
                gaussian_nll(
                    np.array([pb.actual]), np.array([pb.pred_mean]), np.array([pb.pred_std])
                )[0]
            )
            diff = na - nb
        c_key = pa.race_label if cluster_by == "race" else pa.stint_key
        by_cluster.setdefault(c_key, []).append(diff)

    clusters = list(by_cluster.values())
    if not clusters:
        return {
            "mean_diff": 0.0,
            "ci95_lo": 0.0,
            "ci95_hi": 0.0,
            "n_clusters": 0.0,
            "n_paired": 0.0,
        }

    rng = np.random.default_rng(seed)
    c_sums = np.array([sum(c) for c in clusters], dtype=float)
    c_lens = np.array([len(c) for c in clusters], dtype=float)
    obs = float(c_sums.sum() / c_lens.sum())
    boots = np.empty(n_boot, dtype=float)
    m = len(clusters)
    for b in range(n_boot):
        idx = rng.integers(0, m, size=m)
        boots[b] = float(c_sums[idx].sum() / c_lens[idx].sum())
    return {
        "mean_diff": obs,
        "ci95_lo": float(np.percentile(boots, 2.5)),
        "ci95_hi": float(np.percentile(boots, 97.5)),
        "n_clusters": float(m),
        "n_paired": float(n_paired),
    }


def _group_cluster_indices(cluster_keys: Sequence[str]) -> list[list[int]]:
    clusters: dict[str, list[int]] = {}
    for idx, key in enumerate(cluster_keys):
        clusters.setdefault(key, []).append(idx)
    return list(clusters.values())


def cluster_bootstrap_binary_diff(
    cluster_keys: Sequence[str],
    y_true: np.ndarray,
    p_a: np.ndarray,
    p_b: np.ndarray,
    n_boot: int = 1000,
    seed: int = 19,
) -> dict[str, float]:
    """Clustered 95% bootstrap CI for (model_a - model_b) on binary LogLoss and Brier."""
    _validate_same_length_finite(y_true, p_a, extra=p_b, cluster_keys=cluster_keys)
    c_indices = _group_cluster_indices(cluster_keys)
    m = len(c_indices)
    if m == 0:
        return {
            "logloss_diff": 0.0,
            "logloss_ci95_lo": 0.0,
            "logloss_ci95_hi": 0.0,
            "brier_diff": 0.0,
            "brier_ci95_lo": 0.0,
            "brier_ci95_hi": 0.0,
            "n_clusters": 0.0,
        }

    rng = np.random.default_rng(seed)
    pa_ll = np.clip(p_a, 1e-6, 1.0 - 1e-6)
    pb_ll = np.clip(p_b, 1e-6, 1.0 - 1e-6)
    pa_br = np.clip(p_a, 0.0, 1.0)
    pb_br = np.clip(p_b, 0.0, 1.0)
    ll_diff = -(y_true * np.log(pa_ll) + (1.0 - y_true) * np.log(1.0 - pa_ll)) + (
        y_true * np.log(pb_ll) + (1.0 - y_true) * np.log(1.0 - pb_ll)
    )
    br_diff = (pa_br - y_true) ** 2 - (pb_br - y_true) ** 2

    c_ll = np.array([float(np.sum(ll_diff[ix])) for ix in c_indices], dtype=float)
    c_br = np.array([float(np.sum(br_diff[ix])) for ix in c_indices], dtype=float)
    c_n = np.array([float(len(ix)) for ix in c_indices], dtype=float)

    ll_boots = np.empty(n_boot, dtype=float)
    br_boots = np.empty(n_boot, dtype=float)
    for b in range(n_boot):
        draw = rng.integers(0, m, size=m)
        denom = float(np.sum(c_n[draw]))
        ll_boots[b] = float(np.sum(c_ll[draw]) / denom)
        br_boots[b] = float(np.sum(c_br[draw]) / denom)

    return {
        "logloss_diff": float(np.mean(ll_diff)),
        "logloss_ci95_lo": float(np.percentile(ll_boots, 2.5)),
        "logloss_ci95_hi": float(np.percentile(ll_boots, 97.5)),
        "brier_diff": float(np.mean(br_diff)),
        "brier_ci95_lo": float(np.percentile(br_boots, 2.5)),
        "brier_ci95_hi": float(np.percentile(br_boots, 97.5)),
        "n_clusters": float(m),
    }


def cluster_bootstrap_multiclass_diff(
    cluster_keys: Sequence[str],
    y_true: np.ndarray,
    probs_a: np.ndarray,
    probs_b: np.ndarray,
    n_boot: int = 1000,
    seed: int = 19,
) -> dict[str, float]:
    """Clustered 95% bootstrap CI for (model_a - model_b) on multi-class LogLoss and Brier."""
    if len(cluster_keys) != len(y_true):
        raise ValueError("cluster_keys length must match y_true.")
    c_indices = _group_cluster_indices(cluster_keys)
    m = len(c_indices)
    if m == 0:
        return {
            "logloss_diff": 0.0,
            "logloss_ci95_lo": 0.0,
            "logloss_ci95_hi": 0.0,
            "brier_diff": 0.0,
            "brier_ci95_lo": 0.0,
            "brier_ci95_hi": 0.0,
            "n_clusters": 0.0,
        }

    rng = np.random.default_rng(seed)
    ll_a, br_a = multiclass_loss_vectors(y_true, probs_a)
    ll_b, br_b = multiclass_loss_vectors(y_true, probs_b)
    ll_diff = ll_a - ll_b
    br_diff = br_a - br_b

    c_ll = np.array([float(np.sum(ll_diff[ix])) for ix in c_indices], dtype=float)
    c_br = np.array([float(np.sum(br_diff[ix])) for ix in c_indices], dtype=float)
    c_n = np.array([float(len(ix)) for ix in c_indices], dtype=float)

    ll_boots = np.empty(n_boot, dtype=float)
    br_boots = np.empty(n_boot, dtype=float)
    for b in range(n_boot):
        draw = rng.integers(0, m, size=m)
        denom = float(np.sum(c_n[draw]))
        ll_boots[b] = float(np.sum(c_ll[draw]) / denom)
        br_boots[b] = float(np.sum(c_br[draw]) / denom)

    return {
        "logloss_diff": float(np.mean(ll_diff)),
        "logloss_ci95_lo": float(np.percentile(ll_boots, 2.5)),
        "logloss_ci95_hi": float(np.percentile(ll_boots, 97.5)),
        "brier_diff": float(np.mean(br_diff)),
        "brier_ci95_lo": float(np.percentile(br_boots, 2.5)),
        "brier_ci95_hi": float(np.percentile(br_boots, 97.5)),
        "n_clusters": float(m),
    }


def cluster_bootstrap_regression_diff(
    cluster_keys: Sequence[str],
    y_true: np.ndarray,
    pred_a: np.ndarray,
    pred_b: np.ndarray,
    n_boot: int = 1000,
    seed: int = 19,
) -> dict[str, float]:
    """Clustered 95% bootstrap CI for (model_a - model_b) on MAE and RMSE."""
    _validate_same_length_finite(y_true, pred_a, extra=pred_b, cluster_keys=cluster_keys)
    c_indices = _group_cluster_indices(cluster_keys)
    m = len(c_indices)
    if m == 0:
        return {
            "mae_diff": 0.0,
            "mae_ci95_lo": 0.0,
            "mae_ci95_hi": 0.0,
            "rmse_diff": 0.0,
            "rmse_ci95_lo": 0.0,
            "rmse_ci95_hi": 0.0,
            "n_clusters": 0.0,
        }

    rng = np.random.default_rng(seed)
    ae_diff = np.abs(pred_a - y_true) - np.abs(pred_b - y_true)
    se_a = (pred_a - y_true) ** 2
    se_b = (pred_b - y_true) ** 2

    c_ae = np.array([float(np.sum(ae_diff[ix])) for ix in c_indices], dtype=float)
    c_sea = np.array([float(np.sum(se_a[ix])) for ix in c_indices], dtype=float)
    c_seb = np.array([float(np.sum(se_b[ix])) for ix in c_indices], dtype=float)
    c_n = np.array([float(len(ix)) for ix in c_indices], dtype=float)

    mae_boots = np.empty(n_boot, dtype=float)
    rmse_boots = np.empty(n_boot, dtype=float)
    for b in range(n_boot):
        draw = rng.integers(0, m, size=m)
        denom = float(np.sum(c_n[draw]))
        mae_boots[b] = float(np.sum(c_ae[draw]) / denom)
        rmse_a_b = float(np.sqrt(np.sum(c_sea[draw]) / denom))
        rmse_b_b = float(np.sqrt(np.sum(c_seb[draw]) / denom))
        rmse_boots[b] = rmse_a_b - rmse_b_b

    return {
        "mae_diff": float(np.mean(ae_diff)),
        "mae_ci95_lo": float(np.percentile(mae_boots, 2.5)),
        "mae_ci95_hi": float(np.percentile(mae_boots, 97.5)),
        "rmse_diff": float(np.sqrt(np.mean(se_a)) - np.sqrt(np.mean(se_b))),
        "rmse_ci95_lo": float(np.percentile(rmse_boots, 2.5)),
        "rmse_ci95_hi": float(np.percentile(rmse_boots, 97.5)),
        "n_clusters": float(m),
    }
