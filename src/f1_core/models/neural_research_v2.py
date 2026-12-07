"""Expanded v2 ROCm-GPU neural research: Set-Transformer v2 + NeuralHawkesV2.

Uses parallel 142-race (2018-2024) + 2025/2026 dataset construction with strict
5-fold out-of-fold Sim20 and SC-HAWKES v2 base predictions inside <=2024 so the
2025 (24 races) and 2026 (22 races) holdouts remain untouched during all
architecture selection, normalization, hyperparameter choice, and early stopping.
"""

from __future__ import annotations

import argparse
import importlib
import json
import math
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
from scipy.special import erf
from scipy.stats import spearmanr
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold

if TYPE_CHECKING:
    from f1_core.core.types import RaceData
    from f1_core.models.pace_bayes import PriorParams
    from f1_core.sim.grid import LiveRaceFieldForecast, SimInitialGrid

DEFAULT_DATA_DIR = Path(__file__).resolve().parents[3] / "data"
DEFAULT_ML7_PATH = Path(__file__).resolve().parents[3] / "outputs" / "ml7_pace_weights.npz"
DEFAULT_NPZ_PATH = Path(__file__).resolve().parents[3] / "outputs" / "neural_v2_datasets.npz"
DEFAULT_OUT_PATH = Path(__file__).resolve().parents[3] / "outputs" / "eval_neural_research_v2.json"
DEFAULT_SET_WEIGHTS = (
    Path(__file__).resolve().parents[3] / "outputs" / "set_transformer_v2_weights.npz"
)
DEFAULT_HAWKES_WEIGHTS = (
    Path(__file__).resolve().parents[3] / "outputs" / "neural_hawkes_v2_weights.npz"
)

CHECKPOINT_FRACS: tuple[float, ...] = (0.15, 0.25, 0.35, 0.45, 0.55, 0.65, 0.75, 0.85)
MAX_CARS = 22
CAR_FEAT_DIM = 28
SC_SEQ_FEAT_DIM = 13


def _make_recency_weights(races: list[RaceData], lam: float) -> dict[int, float]:
    return {r.spec.session_key: float(math.exp(-lam * max(0, 2024 - r.spec.year))) for r in races}


def _binary_logloss(y: np.ndarray, p: np.ndarray) -> float:
    pc = np.clip(p, 1e-6, 1.0 - 1e-6)
    return float(-np.mean(y * np.log(pc) + (1.0 - y) * np.log(1.0 - pc)))


def _brier(y: np.ndarray, p: np.ndarray) -> float:
    return float(np.mean((p - y) ** 2))


def _compound_one_hot(comp: str) -> tuple[float, float, float, float]:
    c = comp.upper()
    return (
        1.0 if c == "SOFT" else 0.0,
        1.0 if c == "MEDIUM" else 0.0,
        1.0 if c == "HARD" else 0.0,
        1.0 if c in ("INTERMEDIATE", "WET") else 0.0,
    )


def _compound_idx_for_viable(comp: str) -> int:
    c = comp.upper()
    if c == "SOFT":
        return 0
    if c == "MEDIUM":
        return 1
    return 2


def build_snapshot_features(
    grid: SimInitialGrid,
    fc: LiveRaceFieldForecast,
    *,
    grid_pos_by_drv: dict[int, int] | None = None,
    quali_gaps: dict[int, float] | None = None,
) -> tuple[list[int], np.ndarray, np.ndarray, np.ndarray]:
    """Build deterministic padded [22, 28] car features and [22, 4] Sim20 matrix."""
    by_drv_fc = {d.driver_number: d for d in fc.drivers}
    cars = sorted(
        (c for c in grid.cars if c.driver_number in by_drv_fc),
        key=lambda c: by_drv_fc[c.driver_number].current_position,
    )[:MAX_CARS]

    drv_ids = [c.driver_number for c in cars]
    x_mat = np.zeros((MAX_CARS, CAR_FEAT_DIM), dtype=np.float32)
    s_mat = np.zeros((MAX_CARS, 4), dtype=np.float32)
    mk = np.zeros(MAX_CARS, dtype=np.float32)
    if not cars:
        return drv_ids, x_mat, s_mat, mk

    paces = [c.latent_pace_s if c.latent_pace_s is not None else c.alpha_mean for c in cars]
    med_pace = float(np.median(paces))
    min_pace = float(np.min(paces))
    med_stops = float(np.median([c.stops_completed for c in cars]))

    dlap = int(grid.decision_lap)
    tlaps = max(int(grid.total_laps), 1)
    progress = float(dlap / tlaps)
    rem_frac = float(max(1, tlaps - dlap) / 70.0)
    sc_any = float(
        1.0 - (1.0 - float(np.clip(grid.circuit_sc_rate, 0.005, 0.15))) ** max(1, tlaps - dlap)
    )
    gp_map = grid_pos_by_drv or {}
    qg_map = quali_gaps or {}

    for i, c in enumerate(cars):
        d_fc = by_drv_fc[c.driver_number]
        pw = float(np.clip(d_fc.prob_win, 1e-4, 1.0 - 1e-4))
        pp = float(np.clip(d_fc.prob_podium, 1e-4, 1.0 - 1e-4))
        pt = float(np.clip(d_fc.prob_points, 1e-4, 1.0 - 1e-4))
        ep = float(np.clip(d_fc.expected_finish_pos, 1.0, 22.0))
        es = float(np.clip(d_fc.expected_stops_remaining, 0.0, 3.0))

        s_mat[i] = [pw, pp, pt, ep]
        cur_pos = float(d_fc.current_position)
        grid_pos = float(gp_map.get(c.driver_number, d_fc.current_position))
        gap_leader = float(d_fc.current_gap_to_leader_s)
        prev_gap = (
            0.0 if i == 0 else float(by_drv_fc[cars[i - 1].driver_number].current_gap_to_leader_s)
        )
        interval_ahead = 0.0 if i == 0 else max(0.0, gap_leader - prev_gap)
        oh_s, oh_m, oh_h, oh_w = _compound_one_hot(c.compound)
        v_lap = float(max(grid.viable_laps_dry[_compound_idx_for_viable(c.compound)], 10.0))
        lat_pace = c.latent_pace_s if c.latent_pace_s is not None else c.alpha_mean
        q_gap = float(qg_map.get(c.driver_number, 0.0))

        x_mat[i] = np.array(
            [
                math.log(pw),
                math.log(pp / (1.0 - pp)),
                math.log(pt / (1.0 - pt)),
                ep / 20.0,
                es / 3.0,
                cur_pos / 20.0,
                grid_pos / 20.0,
                (grid_pos - cur_pos) / 20.0,
                math.log1p(min(max(gap_leader, 0.0), 120.0)),
                math.log1p(min(interval_ahead, 30.0)),
                float(np.clip(lat_pace - min_pace, -2.0, 6.0)),
                float(np.clip(lat_pace - med_pace, -4.0, 4.0)),
                float(np.clip(c.alpha_std, 0.05, 1.5)),
                float(c.stops_completed) / 3.0,
                float(c.stops_completed) - med_stops,
                float(c.tyre_age) / 40.0,
                float(c.tyre_age) / v_lap,
                oh_s,
                oh_m,
                oh_h,
                oh_w,
                float(np.clip(c.beta_mean, -0.3, 0.3)),
                float(np.clip(q_gap, -2.5, 4.0)),
                float(c.dnf_rate_per_lap * 100.0),
                progress,
                rem_frac,
                float(grid.wetness_state) / 2.0,
                sc_any,
            ],
            dtype=np.float32,
        )
        mk[i] = 1.0

    return drv_ids, x_mat, s_mat, mk


def _silu_np(x: np.ndarray) -> np.ndarray:
    return x / (1.0 + np.exp(-np.clip(x, -30.0, 30.0)))


def _gelu_np(x: np.ndarray) -> np.ndarray:
    return 0.5 * x * (1.0 + erf(x / math.sqrt(2.0)))


def _sigmoid_np(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -30.0, 30.0)))


def _layernorm_np(x: np.ndarray, w: np.ndarray, b: np.ndarray, eps: float = 1e-5) -> np.ndarray:
    mu = np.mean(x, axis=-1, keepdims=True)
    var = np.mean((x - mu) ** 2, axis=-1, keepdims=True)
    return ((x - mu) / np.sqrt(var + eps)) * w + b


@dataclass(frozen=True)
class SetTransformerV2Bundle:
    """Zero-dependency pure-NumPy 5-seed ensemble inference for SetTransformerV2."""

    xm: np.ndarray
    xs: np.ndarray
    models: tuple[dict[str, np.ndarray], ...]

    @classmethod
    def load(cls, path: Path = DEFAULT_SET_WEIGHTS) -> SetTransformerV2Bundle | None:
        if not path.is_file():
            return None
        raw = np.load(path)
        n_m = int(raw["n_models"]) if "n_models" in raw.files else 1
        models: list[dict[str, np.ndarray]] = []
        if "n_models" in raw.files:
            for idx in range(n_m):
                pfx = f"m{idx}_"
                models.append(
                    {
                        k[len(pfx) :]: raw[k].astype(np.float32)
                        for k in raw.files
                        if k.startswith(pfx)
                    }
                )
        else:
            models.append(
                {k[2:]: raw[k].astype(np.float32) for k in raw.files if k.startswith("p_")}
            )
        return cls(
            xm=raw["xm"].astype(np.float32),
            xs=raw["xs"].astype(np.float32),
            models=tuple(models),
        )

    def _forward_one(
        self,
        p: dict[str, np.ndarray],
        xn: np.ndarray,
        sim_in: np.ndarray,
        mask_in: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        h = xn @ p["in_proj.0.weight"].T + p["in_proj.0.bias"]
        h = _layernorm_np(h, p["in_proj.1.weight"], p["in_proj.1.bias"])
        h = _silu_np(h)

        # 1-Block Pre-Norm Multi-Head Self-Attention (4 heads, d_model=64, d_head=16)
        hn = _layernorm_np(h, p["block.ln1.weight"], p["block.ln1.bias"])
        w_qkv = p["block.attn.in_proj_weight"]
        b_qkv = p["block.attn.in_proj_bias"]
        d_m = h.shape[-1]
        n_heads = 4
        d_h = d_m // n_heads
        qkv = hn @ w_qkv.T + b_qkv
        q, k, v = qkv[..., :d_m], qkv[..., d_m : 2 * d_m], qkv[..., 2 * d_m :]

        bsz, seq_len, _ = h.shape
        qh = np.transpose(q.reshape(bsz, seq_len, n_heads, d_h), (0, 2, 1, 3))
        kh = np.transpose(k.reshape(bsz, seq_len, n_heads, d_h), (0, 2, 1, 3))
        vh = np.transpose(v.reshape(bsz, seq_len, n_heads, d_h), (0, 2, 1, 3))

        scores = (qh @ np.swapaxes(kh, -1, -2)) / math.sqrt(float(d_h))
        kpm = (mask_in < 0.5)[:, None, None, :]
        scores = np.where(kpm, -1e9, scores)
        scores_max = np.max(scores, axis=-1, keepdims=True)
        ex = np.exp(scores - scores_max)
        attn_w = ex / np.maximum(np.sum(ex, axis=-1, keepdims=True), 1e-12)
        ctx = np.transpose(attn_w @ vh, (0, 2, 1, 3)).reshape(bsz, seq_len, d_m)
        attn_out = ctx @ p["block.attn.out_proj.weight"].T + p["block.attn.out_proj.bias"]

        h = h + attn_out
        hn2 = _layernorm_np(h, p["block.ln2.weight"], p["block.ln2.bias"])
        ff = _gelu_np(hn2 @ p["block.ffn.0.weight"].T + p["block.ffn.0.bias"])
        ff = ff @ p["block.ffn.3.weight"].T + p["block.ffn.3.bias"]
        h = h + ff

        m_exp = mask_in[:, :, None]
        denom = np.maximum(np.sum(m_exp, axis=1, keepdims=True), 1.0)
        pooled = np.sum(h * m_exp, axis=1, keepdims=True) / denom
        h_cat = np.concatenate([h, np.broadcast_to(pooled, h.shape)], axis=-1)

        hc = _layernorm_np(h_cat, p["head.0.weight"], p["head.0.bias"])
        hc = _silu_np(hc @ p["head.1.weight"].T + p["head.1.bias"])
        delta = hc @ p["head.4.weight"].T + p["head.4.bias"]

        gate = _sigmoid_np(p["alpha"]).reshape(1, 1, 4)
        sim_pw = np.clip(sim_in[:, :, 0], 1e-4, 1.0 - 1e-4)
        sim_pp = np.clip(sim_in[:, :, 1], 1e-4, 1.0 - 1e-4)
        sim_pt = np.clip(sim_in[:, :, 2], 1e-4, 1.0 - 1e-4)
        sim_ep = sim_in[:, :, 3]

        w_logits = np.log(sim_pw) + gate[:, :, 0] * delta[:, :, 0]
        w_logits = np.where(mask_in > 0.5, w_logits, -1e9)
        w_max = np.max(w_logits, axis=-1, keepdims=True)
        w_ex = np.exp(w_logits - w_max)
        w_ex = np.where(mask_in > 0.5, w_ex, 0.0)
        p_win = w_ex / np.maximum(np.sum(w_ex, axis=-1, keepdims=True), 1e-12)

        logit_pp = np.log(sim_pp / (1.0 - sim_pp))
        logit_pt = np.log(sim_pt / (1.0 - sim_pt))
        p_pod = _sigmoid_np(logit_pp + gate[:, :, 1] * delta[:, :, 1])
        p_pts = _sigmoid_np(logit_pt + gate[:, :, 2] * delta[:, :, 2])
        exp_pos = np.clip(sim_ep + gate[:, :, 3] * delta[:, :, 3] * 2.0, 1.0, 22.0)
        return p_win, p_pod, p_pts, exp_pos

    def predict_snapshot(
        self,
        x_mat: np.ndarray,
        sim_mat: np.ndarray,
        mask: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Predict ensemble probabilities for shape [B, 22, 28] or single [22, 28] snapshot."""
        single = x_mat.ndim == 2
        x_b = x_mat[None, :, :] if single else x_mat
        s_b = sim_mat[None, :, :] if single else sim_mat
        m_b = mask[None, :] if single else mask

        xn = ((x_b.astype(np.float32) - self.xm) / self.xs).astype(np.float32)
        pw_acc = np.zeros(x_b.shape[:2], dtype=np.float32)
        pp_acc = np.zeros_like(pw_acc)
        pt_acc = np.zeros_like(pw_acc)
        ep_acc = np.zeros_like(pw_acc)
        n_m = float(len(self.models))
        for m in self.models:
            pw, pp, pt, ep = self._forward_one(
                m, xn, s_b.astype(np.float32), m_b.astype(np.float32)
            )
            pw_acc += pw / n_m
            pp_acc += pp / n_m
            pt_acc += pt / n_m
            ep_acc += ep / n_m

        if single:
            return pw_acc[0], pp_acc[0], pt_acc[0], ep_acc[0]
        return pw_acc, pp_acc, pt_acc, ep_acc

    def predict_from_live(
        self,
        grid: SimInitialGrid,
        fc: LiveRaceFieldForecast,
        *,
        grid_pos_by_drv: dict[int, int] | None = None,
        quali_gaps: dict[int, float] | None = None,
    ) -> dict[int, tuple[float, float, float, float]]:
        """Return `{driver_number: (prob_win, prob_podium, prob_points, expected_finish_pos)}`."""
        drv_ids, x_mat, s_mat, mk = build_snapshot_features(
            grid, fc, grid_pos_by_drv=grid_pos_by_drv, quali_gaps=quali_gaps
        )
        if not drv_ids:
            return {}
        pw, pp, pt, ep = self.predict_snapshot(x_mat, s_mat, mk)
        return {
            dn: (float(pw[i]), float(pp[i]), float(pt[i]), float(ep[i]))
            for i, dn in enumerate(drv_ids)
        }

    def refine_forecast(
        self,
        grid: SimInitialGrid,
        fc: LiveRaceFieldForecast,
        *,
        blend_weight: float = 0.5,
        grid_pos_by_drv: dict[int, int] | None = None,
        quali_gaps: dict[int, float] | None = None,
    ) -> LiveRaceFieldForecast:
        """Blend Sim20 forecast with pure-NumPy SetTransformerV2 and conserve sum(prob_win)==1."""
        w = float(np.clip(blend_weight, 0.0, 1.0))
        if w <= 0.0 or not fc.drivers:
            return fc
        pred = self.predict_from_live(
            grid, fc, grid_pos_by_drv=grid_pos_by_drv, quali_gaps=quali_gaps
        )
        if not pred:
            return fc

        raw_w: list[float] = []
        raw_p: list[float] = []
        raw_t: list[float] = []
        raw_e: list[float] = []
        for d in fc.drivers:
            sp = pred.get(d.driver_number)
            if sp is None:
                raw_w.append(float(d.prob_win))
                raw_p.append(float(d.prob_podium))
                raw_t.append(float(d.prob_points))
                raw_e.append(float(d.expected_finish_pos))
                continue
            pw_s, pp_s, pt_s, ep_s = sp
            raw_w.append((1.0 - w) * float(d.prob_win) + w * pw_s)
            raw_p.append(
                float(np.clip((1.0 - w) * float(d.prob_podium) + w * pp_s, 1e-6, 1.0 - 1e-6))
            )
            raw_t.append(
                float(np.clip((1.0 - w) * float(d.prob_points) + w * pt_s, 1e-6, 1.0 - 1e-6))
            )
            raw_e.append(
                float(np.clip((1.0 - w) * float(d.expected_finish_pos) + w * ep_s, 1.0, 25.0))
            )

        def _project_logit_sum(probs: list[float], target: float) -> list[float]:
            n = len(probs)
            if n == 0:
                return probs
            tgt = min(max(target, 0.0), float(n))
            arr = np.clip(np.asarray(probs, dtype=np.float64), 1e-7, 1.0 - 1e-7)
            logits = np.log(arr / (1.0 - arr))
            lo, hi = -25.0, 25.0
            for _ in range(40):
                mid = 0.5 * (lo + hi)
                s_val = float(np.sum(1.0 / (1.0 + np.exp(-np.clip(logits + mid, -30.0, 30.0)))))
                if s_val < tgt:
                    lo = mid
                else:
                    hi = mid
            out = 1.0 / (1.0 + np.exp(-np.clip(logits + 0.5 * (lo + hi), -30.0, 30.0)))
            return [float(v) for v in out]

        w_sum = max(sum(raw_w), 1e-12)
        p_proj = _project_logit_sum(raw_p, 3.0)
        t_proj = _project_logit_sum(raw_t, 10.0)
        final_drvs = [
            d.model_copy(
                update={
                    "prob_win": float(rw / w_sum),
                    "prob_podium": pp,
                    "prob_points": pt,
                    "expected_finish_pos": round(ep, 3),
                }
            )
            for d, rw, pp, pt, ep in zip(fc.drivers, raw_w, p_proj, t_proj, raw_e, strict=True)
        ]
        top_drv = max(final_drvs, key=lambda d: d.prob_win)
        return fc.model_copy(
            update={
                "drivers": final_drvs,
                "projected_winner_code": top_drv.driver_code,
                "projected_winner_prob": top_drv.prob_win,
            }
        )


def _eval_win_logloss(p_win: np.ndarray, y_win: np.ndarray, mask: np.ndarray) -> float:
    losses: list[float] = []
    for i in range(p_win.shape[0]):
        m = mask[i] > 0.5
        if not np.any(m) or float(np.sum(y_win[i, m])) < 0.5:
            continue
        pw = np.maximum(p_win[i, m], 1e-6)
        pw = pw / max(float(np.sum(pw)), 1e-9)
        w_idx = int(np.argmax(y_win[i, m]))
        losses.append(float(-np.log(np.clip(pw[w_idx], 1e-6, 1.0))))
    return float(np.mean(losses)) if losses else 3.0


def _eval_win_top1(p_win: np.ndarray, y_win: np.ndarray, mask: np.ndarray) -> float:
    hits: list[float] = []
    for i in range(p_win.shape[0]):
        m = mask[i] > 0.5
        if not np.any(m) or float(np.sum(y_win[i, m])) < 0.5:
            continue
        pred_idx = int(np.argmax(np.where(m, p_win[i], -1.0)))
        hits.append(1.0 if y_win[i, pred_idx] > 0.5 else 0.0)
    return float(np.mean(hits)) if hits else 0.0


def _eval_rank_spearman(pred_pos: np.ndarray, true_pos: np.ndarray, mask: np.ndarray) -> float:
    rhos: list[float] = []
    for i in range(pred_pos.shape[0]):
        m = mask[i] > 0.5
        if int(np.sum(m)) < 6:
            continue
        res = spearmanr(pred_pos[i, m], true_pos[i, m])
        stat = float(res.statistic)  # type: ignore[union-attr]
        if math.isfinite(stat):
            rhos.append(stat)
    return float(np.mean(rhos)) if rhos else 0.0


def _snapshot_metrics(
    p_win: np.ndarray,
    p_pod: np.ndarray,
    p_pts: np.ndarray,
    exp_pos: np.ndarray,
    y_win: np.ndarray,
    y_pod: np.ndarray,
    y_pts: np.ndarray,
    y_pos: np.ndarray,
    mask: np.ndarray,
) -> dict[str, float]:
    m = mask > 0.5
    return {
        "win_ll": round(_eval_win_logloss(p_win, y_win, mask), 5),
        "win_top1": round(_eval_win_top1(p_win, y_win, mask), 4),
        "win_brier": round(_brier(y_win[m], p_win[m]), 5),
        "pod_brier": round(_brier(y_pod[m], p_pod[m]), 5),
        "pts_brier": round(_brier(y_pts[m], p_pts[m]), 5),
        "rank_spearman": round(_eval_rank_spearman(exp_pos, y_pos, mask), 4),
    }


_WORKER_STATE: dict[str, Any] = {}


def _init_export_worker(
    data_dir: Path,
    priors_by_key: dict[int, PriorParams],
    models_json_by_key: dict[int, str],
    sc_bundle_by_key: dict[int, Any],
    dnf_bundle_by_key: dict[int, Any],
    ml7_path: Path | None,
) -> None:
    from f1_core.models.ml7_pace import ML7PaceBundle

    ml7_bundle = (
        ML7PaceBundle.load(ml7_path) if (ml7_path is not None and ml7_path.exists()) else None
    )
    _WORKER_STATE.clear()
    _WORKER_STATE.update(
        {
            "data_dir": data_dir,
            "priors_by_key": priors_by_key,
            "models_json_by_key": models_json_by_key,
            "sc_bundle_by_key": sc_bundle_by_key,
            "dnf_bundle_by_key": dnf_bundle_by_key,
            "ml7_bundle": ml7_bundle,
        }
    )


def _extract_sc_seq_for_race(
    race: RaceData,
    sc_bundle: Any,  # noqa: ANN401
    c_sc_rate: float,
    *,
    max_laps: int = 80,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Strictly causal (<= t - 1) SC sequence extraction with zero Lap-1 lookahead."""
    from f1_core.models.sc_timing import _extract_sc_lap_intervals, _feature_row

    sc_seq = np.zeros((max_laps, SC_SEQ_FEAT_DIM), dtype=np.float32)
    sc_base_logit = np.zeros(max_laps, dtype=np.float32)
    sc_y = np.zeros(max_laps, dtype=np.float32)
    sc_mk = np.zeros(max_laps, dtype=np.float32)

    if race.total_laps < 10 or not race.laps:
        return sc_seq, sc_base_logit, sc_y, sc_mk

    rain_by_lap: dict[int, int] = {}
    finishes_by_lap: dict[int, list[float]] = {}
    pits_by_lap: dict[int, int] = {}
    active_by_lap: dict[int, int] = {}
    for lp in race.laps:
        if lp.rainfall > 0:
            rain_by_lap[lp.lap_number] = 1
        finishes_by_lap.setdefault(lp.lap_number, []).append(lp.finish_ts)
        active_by_lap[lp.lap_number] = active_by_lap.get(lp.lap_number, 0) + 1
        if lp.is_pit_in or lp.is_pit_out:
            pits_by_lap[lp.lap_number] = pits_by_lap.get(lp.lap_number, 0) + 1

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
    active_neut: set[int] = set()
    for s, e in sc_intervals:
        for lnum in range(s + 1, e + 1):
            active_neut.add(lnum)

    prev_sc = 0
    last_sc_end: int | None = None
    start_cars = max(active_by_lap.get(1, 20), 1)
    prev_rain = 0
    for lap in range(1, min(race.total_laps, max_laps) + 1):
        idx = lap - 1
        if lap not in active_neut:
            if lap == 1:
                rain_now = 0
                pack_t = 0.65
                pack_ma3 = 0.65
                pit_int = 0.0
                dnf_frac = 0.0
                rain_delta = 0.0
            else:
                rain_now = rain_by_lap.get(lap - 1, 0)
                pack_t = pack_by_lap.get(lap - 1, 0.35)
                prev_packs = [pack_by_lap.get(lap - k, 0.35) for k in (1, 2, 3) if lap - k >= 1]
                pack_ma3 = float(np.mean(prev_packs))
                n_pit_win = min(2, lap - 1)
                pit_cnt = sum(pits_by_lap.get(lap - k, 0) for k in (1, 2) if lap - k >= 1)
                pit_int = float(pit_cnt / float(n_pit_win * start_cars))
                dnf_frac = float(
                    max(0, start_cars - active_by_lap.get(lap - 1, start_cars)) / start_cars
                )
                rain_delta = float(rain_now - prev_rain)

            laps_since = (lap - last_sc_end) if last_sc_end is not None else None
            base_feat = _feature_row(
                lap=lap,
                total_laps=race.total_laps,
                circuit_sc_rate=c_sc_rate,
                rainfall=rain_now,
                prev_sc_count=prev_sc,
                laps_since_sc=laps_since,
                pack_tightness=pack_t,
            )
            sc_seq[idx] = np.concatenate(
                [
                    base_feat.astype(np.float32),
                    np.array([pack_ma3, pit_int, dnf_frac, rain_delta], dtype=np.float32),
                ]
            )
            bp = float(
                np.clip(
                    sc_bundle.per_lap_prob(
                        lap=lap,
                        total_laps=race.total_laps,
                        circuit=race.circuit,
                        rainfall=rain_now,
                        prev_sc_count=prev_sc,
                        laps_since_sc=laps_since,
                        pack_tightness=pack_t,
                    ),
                    1e-5,
                    1.0 - 1e-5,
                )
            )
            sc_base_logit[idx] = math.log(bp / (1.0 - bp))
            sc_y[idx] = 1.0 if lap in sc_starts else 0.0
            sc_mk[idx] = 1.0
            prev_rain = rain_now
        for _s, e in sc_intervals:
            if e == lap:
                prev_sc += 1
                last_sc_end = e

    return sc_seq, sc_base_logit, sc_y, sc_mk


def _export_one_race(args: tuple[Any, int, int, int]) -> dict[str, Any]:
    from f1_core.ingest.loader import load_race
    from f1_core.ingest.manifest import resolve_race_dir
    from f1_core.models.ml7_pace import ML7PaceBundle
    from f1_core.models.pace_bayes import PriorParams
    from f1_core.sim.grid import _load_causal_quali_gaps, build_sim_grid_at_lap
    from f1_core.sim.rust_accel import forecast_live_field_rust

    spec, split_id, fold_id, model_key = args
    data_dir = _WORKER_STATE["data_dir"]
    if not isinstance(data_dir, Path):
        raise TypeError("Worker data_dir missing")
    priors = _WORKER_STATE["priors_by_key"][model_key]
    if not isinstance(priors, PriorParams):
        raise TypeError("Worker priors missing")
    models_json = _WORKER_STATE["models_json_by_key"][model_key]
    if not isinstance(models_json, str):
        raise TypeError("Worker models_json missing")
    sc_bundle = _WORKER_STATE["sc_bundle_by_key"][model_key]
    dnf_bundle = _WORKER_STATE["dnf_bundle_by_key"][model_key]
    ml7_raw = _WORKER_STATE["ml7_bundle"]
    ml7_bundle = ml7_raw if isinstance(ml7_raw, ML7PaceBundle) else None

    race = load_race(spec, data_dir)

    # Final ground-truth race order
    last_lap_by_drv: dict[int, tuple[int, float, int]] = {}
    for lp in race.laps:
        prev = last_lap_by_drv.get(lp.driver_number)
        if prev is None or lp.lap_number > prev[0]:
            last_lap_by_drv[lp.driver_number] = (
                lp.lap_number,
                lp.finish_ts,
                lp.race_position_finish,
            )
    final_sorted = sorted(
        last_lap_by_drv.items(),
        key=lambda kv: (-kv[1][0], kv[1][1], kv[1][2]),
    )
    final_rank = {drv: idx + 1 for idx, (drv, _) in enumerate(final_sorted)}

    snap_x: list[np.ndarray] = []
    snap_sim: list[np.ndarray] = []
    snap_y_win: list[np.ndarray] = []
    snap_y_pod: list[np.ndarray] = []
    snap_y_pts: list[np.ndarray] = []
    snap_y_pos: list[np.ndarray] = []
    snap_mask: list[np.ndarray] = []
    snap_ckpt: list[float] = []

    grid_pos_by_drv = {
        lp.driver_number: lp.race_position_finish for lp in race.laps if lp.lap_number == 1
    }
    quali_gaps = _load_causal_quali_gaps(resolve_race_dir(spec, data_dir))
    c_sc_rate = float(sc_bundle.circuit_sc_rates.get(race.circuit, sc_bundle.global_lap_rate))
    for frac in CHECKPOINT_FRACS:
        dlap = max(3, min(race.total_laps - 3, round(race.total_laps * frac)))
        try:
            grid = build_sim_grid_at_lap(
                race,
                priors,
                dlap,
                data_dir=data_dir,
                circuit_sc_rate=c_sc_rate,
                dnf_hazard=dnf_bundle,
                ml7_pace=ml7_bundle,
                ml7_pace_blend=0.35,
            )
            fc = forecast_live_field_rust(
                grid,
                models_json_override=models_json,
                n_rollouts=240,
                seed=42 + race.spec.session_key + dlap,
            )
        except ValueError:
            continue

        drv_ids, x_mat, s_mat, mk = build_snapshot_features(
            grid, fc, grid_pos_by_drv=grid_pos_by_drv, quali_gaps=quali_gaps
        )
        if len(drv_ids) < 6:
            continue

        yw = np.zeros(MAX_CARS, dtype=np.float32)
        yp = np.zeros(MAX_CARS, dtype=np.float32)
        yt = np.zeros(MAX_CARS, dtype=np.float32)
        ypos = np.zeros(MAX_CARS, dtype=np.float32)
        for i, dn in enumerate(drv_ids):
            rk = final_rank.get(dn, 20)
            yw[i] = 1.0 if rk == 1 else 0.0
            yp[i] = 1.0 if rk <= 3 else 0.0
            yt[i] = 1.0 if rk <= 10 else 0.0
            ypos[i] = float(rk)

        if float(np.sum(yw)) > 0.5 and int(np.sum(mk)) >= 6:
            snap_x.append(x_mat)
            snap_sim.append(s_mat)
            snap_y_win.append(yw)
            snap_y_pod.append(yp)
            snap_y_pts.append(yt)
            snap_y_pos.append(ypos)
            snap_mask.append(mk)
            snap_ckpt.append(frac)

    sc_seq, sc_base_logit, sc_y, sc_mk = _extract_sc_seq_for_race(race, sc_bundle, c_sc_rate)

    return {
        "split": split_id,
        "fold": fold_id,
        "year": race.spec.year,
        "snap_x": snap_x,
        "snap_sim": snap_sim,
        "snap_y_win": snap_y_win,
        "snap_y_pod": snap_y_pod,
        "snap_y_pts": snap_y_pts,
        "snap_y_pos": snap_y_pos,
        "snap_mask": snap_mask,
        "snap_ckpt": snap_ckpt,
        "sc_seq": sc_seq,
        "sc_base_logit": sc_base_logit,
        "sc_y": sc_y,
        "sc_mk": sc_mk,
    }


def export_neural_v2_datasets(
    *,
    data_dir: Path = DEFAULT_DATA_DIR,
    out_npz: Path = DEFAULT_NPZ_PATH,
    ml7_path: Path = DEFAULT_ML7_PATH,
) -> Path:
    """Export OOF 142-race <=2024 + 2025/2026 datasets for SetTransformerV2 & NeuralHawkesV2."""
    from f1_core.ingest.loader import load_race
    from f1_core.ingest.manifest import discover_cached_races, discover_expanded_train_specs
    from f1_core.models.dnf_hazard import fit_dnf_hazard_bundle
    from f1_core.models.overtake import OvertakeModelBundle
    from f1_core.models.pace_bayes import fit_priors
    from f1_core.models.pit_policy import PitPolicyBundle
    from f1_core.models.sc_timing import fit_sc_timing_bundle
    from f1_core.models.serialize import serialize_sim_models_json
    from f1_core.sim.grid import SimModelBundle

    exp_specs = discover_expanded_train_specs(data_dir, min_year=2018, max_year=2024)
    all_specs = discover_cached_races(data_dir, require_pits=True)
    tr_races = [load_race(s, data_dir) for s in exp_specs]
    h25_specs = [s for s in all_specs if s.split == "holdout_2025"]
    h26_specs = [s for s in all_specs if s.split == "reg_shift_2026"]

    gkf = GroupKFold(n_splits=5)
    labels = np.array([f"{r.spec.year}_{r.spec.circuit}" for r in tr_races])
    fold_by_sk: dict[int, int] = {}
    folds: dict[int, list[RaceData]] = {f: [] for f in range(5)}
    for f_id, (_, va_i) in enumerate(
        gkf.split(np.zeros(len(tr_races)), np.zeros(len(tr_races)), labels)
    ):
        for i in va_i:
            fold_by_sk[tr_races[i].spec.session_key] = f_id
        folds[f_id] = [tr_races[i] for i in range(len(tr_races)) if i not in set(va_i.tolist())]

    print(
        f"Fitting 5-fold OOF Sim20 + SC-HAWKES models across {len(tr_races)} train races...",
        flush=True,
    )
    priors_by_key: dict[int, PriorParams] = {}
    models_json_by_key: dict[int, str] = {}
    sc_bundle_by_key: dict[int, Any] = {}
    dnf_bundle_by_key: dict[int, Any] = {}

    def _build_bundle_for(races_sub: list[RaceData]) -> tuple[PriorParams, str, Any, Any]:
        pr = fit_priors(races_sub)
        w_pit = _make_recency_weights(races_sub, 0.55)
        pit = PitPolicyBundle.fit_from_races(races_sub, pr, race_weights=w_pit, data_dir=data_dir)
        ge_races = [r for r in races_sub if r.spec.year >= 2022]
        ov = OvertakeModelBundle.fit_from_races(
            ge_races if len(ge_races) >= 8 else races_sub,
            pr,
            pass_cb_weight=0.5,
        )
        sc = fit_sc_timing_bundle(races_sub)
        dnf = fit_dnf_hazard_bundle(ge_races if len(ge_races) >= 8 else races_sub)
        bundle = SimModelBundle(pit_policy=pit, overtake=ov, sc_timing=sc, dnf_hazard=dnf)
        return pr, serialize_sim_models_json(bundle), sc, dnf

    for f_id in range(5):
        pr, mj, sc, dnf = _build_bundle_for(folds[f_id])
        priors_by_key[f_id] = pr
        models_json_by_key[f_id] = mj
        sc_bundle_by_key[f_id] = sc
        dnf_bundle_by_key[f_id] = dnf

    # Full <=2024 bundle (key = -1) used ONLY for 2025/2026 evaluation rows
    pr_f, mj_f, sc_f, dnf_f = _build_bundle_for(tr_races)
    priors_by_key[-1] = pr_f
    models_json_by_key[-1] = mj_f
    sc_bundle_by_key[-1] = sc_f
    dnf_bundle_by_key[-1] = dnf_f

    tasks: list[tuple[Any, int, int, int]] = []
    for sp in exp_specs:
        f_id = fold_by_sk[sp.session_key]
        tasks.append((sp, 0, f_id, f_id))
    for sp in h25_specs:
        tasks.append((sp, 1, -1, -1))
    for sp in h26_specs:
        tasks.append((sp, 2, -1, -1))

    n_workers = min(8, os.cpu_count() or 4)
    print(f"Exporting {len(tasks)} races across {n_workers} worker processes...", flush=True)
    results: list[dict[str, Any]] = []
    with ProcessPoolExecutor(
        max_workers=n_workers,
        initializer=_init_export_worker,
        initargs=(
            data_dir,
            priors_by_key,
            models_json_by_key,
            sc_bundle_by_key,
            dnf_bundle_by_key,
            ml7_path if ml7_path.exists() else None,
        ),
    ) as pool:
        for res in pool.map(_export_one_race, tasks, chunksize=4):
            results.append(res)

    snap_x_all: list[np.ndarray] = []
    snap_sim_all: list[np.ndarray] = []
    snap_yw_all: list[np.ndarray] = []
    snap_yp_all: list[np.ndarray] = []
    snap_yt_all: list[np.ndarray] = []
    snap_ypos_all: list[np.ndarray] = []
    snap_mk_all: list[np.ndarray] = []
    snap_sp_all: list[int] = []
    snap_fd_all: list[int] = []
    snap_yr_all: list[int] = []
    snap_ck_all: list[float] = []

    sc_seq_all: list[np.ndarray] = []
    sc_base_all: list[np.ndarray] = []
    sc_y_all: list[np.ndarray] = []
    sc_mk_all: list[np.ndarray] = []
    sc_sp_all: list[int] = []
    sc_fd_all: list[int] = []

    for r in results:
        for idx in range(len(r["snap_x"])):
            snap_x_all.append(r["snap_x"][idx])
            snap_sim_all.append(r["snap_sim"][idx])
            snap_yw_all.append(r["snap_y_win"][idx])
            snap_yp_all.append(r["snap_y_pod"][idx])
            snap_yt_all.append(r["snap_y_pts"][idx])
            snap_ypos_all.append(r["snap_y_pos"][idx])
            snap_mk_all.append(r["snap_mask"][idx])
            snap_sp_all.append(int(r["split"]))
            snap_fd_all.append(int(r["fold"]))
            snap_yr_all.append(int(r["year"]))
            snap_ck_all.append(float(r["snap_ckpt"][idx]))
        if float(np.sum(r["sc_mk"])) > 0.5:
            sc_seq_all.append(r["sc_seq"])
            sc_base_all.append(r["sc_base_logit"])
            sc_y_all.append(r["sc_y"])
            sc_mk_all.append(r["sc_mk"])
            sc_sp_all.append(int(r["split"]))
            sc_fd_all.append(int(r["fold"]))

    out_npz.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out_npz,
        snap_x=np.stack(snap_x_all),
        snap_sim=np.stack(snap_sim_all),
        snap_y_win=np.stack(snap_yw_all),
        snap_y_pod=np.stack(snap_yp_all),
        snap_y_pts=np.stack(snap_yt_all),
        snap_y_pos=np.stack(snap_ypos_all),
        snap_mask=np.stack(snap_mk_all),
        snap_split=np.asarray(snap_sp_all, dtype=np.int32),
        snap_fold=np.asarray(snap_fd_all, dtype=np.int32),
        snap_year=np.asarray(snap_yr_all, dtype=np.int32),
        snap_ckpt=np.asarray(snap_ck_all, dtype=np.float32),
        sc_seq=np.stack(sc_seq_all),
        sc_base_logit=np.stack(sc_base_all),
        sc_y=np.stack(sc_y_all),
        sc_mk=np.stack(sc_mk_all),
        sc_split=np.asarray(sc_sp_all, dtype=np.int32),
        sc_fold=np.asarray(sc_fd_all, dtype=np.int32),
    )
    n_tr_sn = sum(s == 0 for s in snap_sp_all)
    n_25_sn = sum(s == 1 for s in snap_sp_all)
    n_26_sn = sum(s == 2 for s in snap_sp_all)
    n_tr_rc = sum(s == 0 for s in sc_sp_all)
    n_25_rc = sum(s == 1 for s in sc_sp_all)
    n_26_rc = sum(s == 2 for s in sc_sp_all)
    print(
        f"Exported neural_v2_datasets -> {out_npz} "
        f"(snaps: tr={n_tr_sn}, h25={n_25_sn}, h26={n_26_sn}; "
        f"races: tr={n_tr_rc}, h25={n_25_rc}, h26={n_26_rc})",
        flush=True,
    )
    return out_npz


def refresh_sc_only_datasets(
    *,
    data_dir: Path = DEFAULT_DATA_DIR,
    npz_path: Path = DEFAULT_NPZ_PATH,
) -> Path:
    """Fast (~5s) strictly causal refresh of sc_* arrays in an existing neural_v2_datasets.npz."""
    from f1_core.ingest.loader import load_race
    from f1_core.ingest.manifest import discover_cached_races, discover_expanded_train_specs
    from f1_core.models.sc_timing import fit_sc_timing_bundle

    if not npz_path.is_file():
        raise FileNotFoundError(f"Missing {npz_path} for --refresh-sc-only")

    raw = np.load(npz_path)
    payload: dict[str, Any] = {k: raw[k] for k in raw.files}

    exp_specs = discover_expanded_train_specs(data_dir, min_year=2018, max_year=2024)
    all_specs = discover_cached_races(data_dir, require_pits=True)
    tr_races = [load_race(s, data_dir) for s in exp_specs]
    h25_races = [load_race(s, data_dir) for s in all_specs if s.split == "holdout_2025"]
    h26_races = [load_race(s, data_dir) for s in all_specs if s.split == "reg_shift_2026"]

    gkf = GroupKFold(n_splits=5)
    labels = np.array([f"{r.spec.year}_{r.spec.circuit}" for r in tr_races])
    fold_by_sk: dict[int, int] = {}
    folds: dict[int, list[RaceData]] = {f: [] for f in range(5)}
    for f_id, (_, va_i) in enumerate(
        gkf.split(np.zeros(len(tr_races)), np.zeros(len(tr_races)), labels)
    ):
        for i in va_i:
            fold_by_sk[tr_races[i].spec.session_key] = f_id
        folds[f_id] = [tr_races[i] for i in range(len(tr_races)) if i not in set(va_i.tolist())]

    sc_by_key = {f_id: fit_sc_timing_bundle(folds[f_id]) for f_id in range(5)}
    sc_by_key[-1] = fit_sc_timing_bundle(tr_races)

    sc_seq_all: list[np.ndarray] = []
    sc_base_all: list[np.ndarray] = []
    sc_y_all: list[np.ndarray] = []
    sc_mk_all: list[np.ndarray] = []
    sc_sp_all: list[int] = []
    sc_fd_all: list[int] = []

    for sp_id, races_grp in ((0, tr_races), (1, h25_races), (2, h26_races)):
        for r in races_grp:
            f_id = fold_by_sk[r.spec.session_key] if sp_id == 0 else -1
            sc_b = sc_by_key[f_id]
            c_sc = float(sc_b.circuit_sc_rates.get(r.circuit, sc_b.global_lap_rate))
            sq, sb, sy, sm = _extract_sc_seq_for_race(r, sc_b, c_sc)
            if float(np.sum(sm)) > 0.5:
                sc_seq_all.append(sq)
                sc_base_all.append(sb)
                sc_y_all.append(sy)
                sc_mk_all.append(sm)
                sc_sp_all.append(sp_id)
                sc_fd_all.append(f_id)

    payload.update(
        {
            "sc_seq": np.stack(sc_seq_all),
            "sc_base_logit": np.stack(sc_base_all),
            "sc_y": np.stack(sc_y_all),
            "sc_mk": np.stack(sc_mk_all),
            "sc_split": np.asarray(sc_sp_all, dtype=np.int32),
            "sc_fold": np.asarray(sc_fd_all, dtype=np.int32),
        }
    )
    np.savez_compressed(npz_path, **payload)
    print(
        f"Refreshed causal sc_* arrays -> {npz_path} (races={len(sc_seq_all)})",
        flush=True,
    )
    return npz_path


def _fit_eval_tabular_meta_stacker(data: dict[str, np.ndarray]) -> dict[str, Any]:
    """Compare regularized Logistic/Linear residual stacker vs SetTransformer & Sim20."""
    x = data["snap_x"]
    sim = data["snap_sim"]
    yw = data["snap_y_win"]
    yp = data["snap_y_pod"]
    yt = data["snap_y_pts"]
    ypos = data["snap_y_pos"]
    mk = data["snap_mask"]
    sp = data["snap_split"]
    fd = data["snap_fold"]

    # Flat car-level training for P(win) and P(podium) logistic meta-calibrator
    def _flat_xy(mask_snap: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        m_car = (mk > 0.5) & mask_snap[:, None]
        return x[m_car], yw[m_car], yp[m_car], yt[m_car]

    oof_pw = sim[sp == 0, :, 0].copy()
    oof_pp = sim[sp == 0, :, 1].copy()
    tr_idx = np.nonzero(sp == 0)[0]

    def _fit_lr(
        m_sn: np.ndarray,
    ) -> tuple[LogisticRegression, LogisticRegression, np.ndarray, np.ndarray]:
        xf, ywf, ypf, _ = _flat_xy(m_sn)
        xm = np.mean(xf, axis=0)
        xs = np.maximum(np.std(xf, axis=0), 1e-4)
        xn = (xf - xm) / xs
        lr_w = LogisticRegression(C=0.08, max_iter=300).fit(xn, ywf.astype(int))
        lr_p = LogisticRegression(C=0.08, max_iter=300).fit(xn, ypf.astype(int))
        return lr_w, lr_p, xm, xs

    def _pred_lr(
        lr_w: LogisticRegression,
        lr_p: LogisticRegression,
        xm: np.ndarray,
        xs: np.ndarray,
        ev_sn: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        sub_x = x[ev_sn]
        sub_mk = mk[ev_sn] > 0.5
        n_s, n_c, _ = sub_x.shape
        xn = (sub_x.reshape(-1, sub_x.shape[-1]) - xm) / xs
        pw = lr_w.predict_proba(xn)[:, 1].reshape(n_s, n_c)
        pp = lr_p.predict_proba(xn)[:, 1].reshape(n_s, n_c)
        pw = np.where(sub_mk, pw, 0.0)
        row_sums = np.maximum(np.sum(pw, axis=1, keepdims=True), 1e-9)
        pw = pw / row_sums
        pp = np.where(sub_mk, pp, 0.0)
        return pw, pp

    for f_id in range(5):
        m_tr = (sp == 0) & (fd != f_id)
        m_va = (sp == 0) & (fd == f_id)
        if not np.any(m_va):
            continue
        lr_w, lr_p, xm, xs = _fit_lr(m_tr)
        pw_v, pp_v = _pred_lr(lr_w, lr_p, xm, xs, m_va)
        loc = fd[tr_idx] == f_id
        oof_pw[loc] = pw_v
        oof_pp[loc] = pp_v

    lr_wf, lr_pf, xm_f, xs_f = _fit_lr(sp == 0)
    pw_25, pp_25 = _pred_lr(lr_wf, lr_pf, xm_f, xs_f, sp == 1)
    pw_26, pp_26 = _pred_lr(lr_wf, lr_pf, xm_f, xs_f, sp == 2)

    return {
        "cv": _snapshot_metrics(
            oof_pw,
            oof_pp,
            sim[sp == 0, :, 2],
            sim[sp == 0, :, 3],
            yw[sp == 0],
            yp[sp == 0],
            yt[sp == 0],
            ypos[sp == 0],
            mk[sp == 0],
        ),
        "h25": _snapshot_metrics(
            pw_25,
            pp_25,
            sim[sp == 1, :, 2],
            sim[sp == 1, :, 3],
            yw[sp == 1],
            yp[sp == 1],
            yt[sp == 1],
            ypos[sp == 1],
            mk[sp == 1],
        ),
        "h26": _snapshot_metrics(
            pw_26,
            pp_26,
            sim[sp == 2, :, 2],
            sim[sp == 2, :, 3],
            yw[sp == 2],
            yp[sp == 2],
            yt[sp == 2],
            ypos[sp == 2],
            mk[sp == 2],
        ),
    }


def run_gpu_training_v2(
    *,
    npz_path: Path = DEFAULT_NPZ_PATH,
    out_json: Path = DEFAULT_OUT_PATH,
    set_weights_path: Path = DEFAULT_SET_WEIGHTS,
    hawkes_weights_path: Path = DEFAULT_HAWKES_WEIGHTS,
) -> dict[str, Any]:
    """Train SetTransformerV2 + NeuralHawkesV2 on ROCm GPU and enforce strict promotion gates."""
    torch = importlib.import_module("torch")
    nn = importlib.import_module("torch.nn")
    f_mod = importlib.import_module("torch.nn.functional")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dev_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
    print(f"Neural v2 GPU Device: {device} ({dev_name})", flush=True)

    raw = np.load(npz_path)
    data = {k: raw[k] for k in raw.files}

    # --- 1. SetTransformerV2 (Gated Residual around Sim20) vs Sim20 & TabularMetaStacker ---
    snap_x = data["snap_x"].astype(np.float32)
    snap_sim = data["snap_sim"].astype(np.float32)
    snap_yw = data["snap_y_win"].astype(np.float32)
    snap_yp = data["snap_y_pod"].astype(np.float32)
    snap_yt = data["snap_y_pts"].astype(np.float32)
    snap_ypos = data["snap_y_pos"].astype(np.float32)
    snap_mk = data["snap_mask"].astype(np.float32)
    snap_sp = data["snap_split"].astype(np.int32)
    snap_fd = data["snap_fold"].astype(np.int32)

    sim_metrics = {
        "cv": _snapshot_metrics(
            snap_sim[snap_sp == 0, :, 0],
            snap_sim[snap_sp == 0, :, 1],
            snap_sim[snap_sp == 0, :, 2],
            snap_sim[snap_sp == 0, :, 3],
            snap_yw[snap_sp == 0],
            snap_yp[snap_sp == 0],
            snap_yt[snap_sp == 0],
            snap_ypos[snap_sp == 0],
            snap_mk[snap_sp == 0],
        ),
        "h25": _snapshot_metrics(
            snap_sim[snap_sp == 1, :, 0],
            snap_sim[snap_sp == 1, :, 1],
            snap_sim[snap_sp == 1, :, 2],
            snap_sim[snap_sp == 1, :, 3],
            snap_yw[snap_sp == 1],
            snap_yp[snap_sp == 1],
            snap_yt[snap_sp == 1],
            snap_ypos[snap_sp == 1],
            snap_mk[snap_sp == 1],
        ),
        "h26": _snapshot_metrics(
            snap_sim[snap_sp == 2, :, 0],
            snap_sim[snap_sp == 2, :, 1],
            snap_sim[snap_sp == 2, :, 2],
            snap_sim[snap_sp == 2, :, 3],
            snap_yw[snap_sp == 2],
            snap_yp[snap_sp == 2],
            snap_yt[snap_sp == 2],
            snap_ypos[snap_sp == 2],
            snap_mk[snap_sp == 2],
        ),
    }
    print(f"[Sim20 OOF Baseline] {sim_metrics}", flush=True)

    meta_metrics = _fit_eval_tabular_meta_stacker(data)
    print(f"[Tabular Meta-Stacker] {meta_metrics}", flush=True)

    class _SetBlock(nn.Module):
        def __init__(self, d_model: int = 64, n_heads: int = 4, dropout: float = 0.25) -> None:
            super().__init__()
            self.ln1 = nn.LayerNorm(d_model)
            self.attn = nn.MultiheadAttention(d_model, n_heads, dropout=dropout, batch_first=True)
            self.ln2 = nn.LayerNorm(d_model)
            self.ffn = nn.Sequential(
                nn.Linear(d_model, d_model * 2),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(d_model * 2, d_model),
            )

        def forward(self, h: Any, key_pad_mask: Any) -> Any:  # noqa: ANN401
            hn = self.ln1(h)
            attn_out, _ = self.attn(hn, hn, hn, key_padding_mask=key_pad_mask, need_weights=False)
            h = h + attn_out
            return h + self.ffn(self.ln2(h))

    class _SetTransformerV2(nn.Module):
        def __init__(self, f_dim: int = CAR_FEAT_DIM, d_model: int = 64) -> None:
            super().__init__()
            self.in_proj = nn.Sequential(
                nn.Linear(f_dim, d_model),
                nn.LayerNorm(d_model),
                nn.SiLU(),
                nn.Dropout(0.2),
            )
            self.block = _SetBlock(d_model=d_model, n_heads=4, dropout=0.25)
            self.head = nn.Sequential(
                nn.LayerNorm(d_model * 2),
                nn.Linear(d_model * 2, 48),
                nn.SiLU(),
                nn.Dropout(0.2),
                nn.Linear(48, 4),
            )
            self.alpha = nn.Parameter(torch.full((4,), -1.5))

        def forward(self, x_in: Any, sim_in: Any, mask_in: Any) -> tuple[Any, Any, Any, Any]:  # noqa: ANN401
            h = self.in_proj(x_in)
            kpm = mask_in < 0.5
            h = self.block(h, kpm)
            m_exp = mask_in.unsqueeze(-1)
            denom = torch.clamp(torch.sum(m_exp, dim=1, keepdim=True), min=1.0)
            pooled = torch.sum(h * m_exp, dim=1, keepdim=True) / denom
            h_cat = torch.cat([h, pooled.expand_as(h)], dim=-1)
            delta = self.head(h_cat)
            gate = torch.sigmoid(self.alpha).view(1, 1, 4)

            sim_pw = torch.clamp(sim_in[:, :, 0], 1e-4, 1.0 - 1e-4)
            sim_pp = torch.clamp(sim_in[:, :, 1], 1e-4, 1.0 - 1e-4)
            sim_pt = torch.clamp(sim_in[:, :, 2], 1e-4, 1.0 - 1e-4)
            sim_ep = sim_in[:, :, 3]

            w_logits = torch.log(sim_pw) + gate[:, :, 0] * delta[:, :, 0]
            w_logits = torch.where(mask_in > 0.5, w_logits, torch.full_like(w_logits, -1e9))
            p_win = torch.softmax(w_logits, dim=-1)

            p_pod = torch.sigmoid(torch.logit(sim_pp) + gate[:, :, 1] * delta[:, :, 1])
            p_pts = torch.sigmoid(torch.logit(sim_pt) + gate[:, :, 2] * delta[:, :, 2])
            exp_pos = torch.clamp(sim_ep + gate[:, :, 3] * delta[:, :, 3] * 2.0, 1.0, 22.0)
            return p_win, p_pod, p_pts, exp_pos

    def _train_set_fold(
        tr_mask: np.ndarray,
        va_mask: np.ndarray | None,
        seed: int,
    ) -> tuple[Any, np.ndarray, np.ndarray]:
        torch.manual_seed(seed)
        np.random.seed(seed)
        tr_rows = snap_x[tr_mask]
        tr_mk_rows = snap_mk[tr_mask] > 0.5
        flat_tr = tr_rows[tr_mk_rows]
        xm = np.mean(flat_tr, axis=0, dtype=np.float32)
        xs = np.maximum(np.std(flat_tr, axis=0, dtype=np.float32), 1e-4)

        xt = torch.tensor((snap_x[tr_mask] - xm) / xs, device=device)
        st = torch.tensor(snap_sim[tr_mask], device=device)
        mt = torch.tensor(snap_mk[tr_mask], device=device)
        ywt = torch.tensor(snap_yw[tr_mask], device=device)
        ypt = torch.tensor(snap_yp[tr_mask], device=device)
        ytt = torch.tensor(snap_yt[tr_mask], device=device)
        ypost = torch.tensor(snap_ypos[tr_mask], device=device)

        if va_mask is not None and np.any(va_mask):
            xv = torch.tensor((snap_x[va_mask] - xm) / xs, device=device)
            sv = torch.tensor(snap_sim[va_mask], device=device)
            mv = torch.tensor(snap_mk[va_mask], device=device)
            ywv = torch.tensor(snap_yw[va_mask], device=device)
            ypv = torch.tensor(snap_yp[va_mask], device=device)
        else:
            xv = sv = mv = ywv = ypv = None

        net = _SetTransformerV2(CAR_FEAT_DIM, d_model=64).to(device)
        opt = torch.optim.AdamW(net.parameters(), lr=8e-4, weight_decay=8e-2)
        best_score = float("inf")
        best_sd: dict[str, Any] = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}

        max_ep = 200 if va_mask is not None else 120
        for ep in range(max_ep):
            net.train()
            perm = torch.randperm(xt.shape[0], device=device)
            for b0 in range(0, xt.shape[0], 64):
                bi = perm[b0 : b0 + 64]
                opt.zero_grad()
                pw, pp, pt, epos = net(xt[bi], st[bi], mt[bi])
                l_win = -torch.mean(
                    torch.sum(ywt[bi] * torch.log(torch.clamp(pw, 1e-6, 1.0)), dim=1)
                )
                l_pod = f_mod.binary_cross_entropy(pp, ypt[bi], reduction="none")
                l_pod = torch.sum(l_pod * mt[bi]) / torch.sum(mt[bi])
                l_pts = f_mod.binary_cross_entropy(pt, ytt[bi], reduction="none")
                l_pts = torch.sum(l_pts * mt[bi]) / torch.sum(mt[bi])
                l_pos = torch.sum(((epos - ypost[bi]) / 10.0) ** 2 * mt[bi]) / torch.sum(mt[bi])
                loss = l_win + 1.5 * l_pod + 0.3 * l_pts + 0.1 * l_pos
                loss.backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(), 2.0)
                opt.step()

            if xv is not None and (ep % 5 == 4 or ep == max_ep - 1):
                net.eval()
                with torch.no_grad():
                    pw_v, pp_v, _, _ = net(xv, sv, mv)
                    vl_w = -torch.mean(
                        torch.sum(ywv * torch.log(torch.clamp(pw_v, 1e-6, 1.0)), dim=1)
                    )
                    vl_p = torch.sum(((pp_v - ypv) ** 2) * mv) / torch.sum(mv)
                    sc = float(vl_w.item() + 10.0 * vl_p.item())
                if sc < best_score:
                    best_score = sc
                    best_sd = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}

        if va_mask is not None:
            net.load_state_dict({k: v.to(device) for k, v in best_sd.items()})
        net.eval()
        return net, xm, xs

    def _eval_set(
        net: Any,  # noqa: ANN401
        xm: np.ndarray,
        xs: np.ndarray,
        ev_mask: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        net.eval()
        with torch.no_grad():
            xe = torch.tensor((snap_x[ev_mask] - xm) / xs, device=device)
            se = torch.tensor(snap_sim[ev_mask], device=device)
            me = torch.tensor(snap_mk[ev_mask], device=device)
            pw, pp, pt, epos = net(xe, se, me)
            return pw.cpu().numpy(), pp.cpu().numpy(), pt.cpu().numpy(), epos.cpu().numpy()

    tr_idx = np.nonzero(snap_sp == 0)[0]
    n_tr_sn = int(np.sum(snap_sp == 0))
    oof_pw = np.zeros((n_tr_sn, MAX_CARS), dtype=np.float32)
    oof_pp = np.zeros((n_tr_sn, MAX_CARS), dtype=np.float32)
    oof_pt = np.zeros((n_tr_sn, MAX_CARS), dtype=np.float32)
    oof_ep = np.zeros((n_tr_sn, MAX_CARS), dtype=np.float32)

    seeds = (11, 29, 47, 73, 101)
    for f_id in range(5):
        m_tr = (snap_sp == 0) & (snap_fd != f_id)
        m_va = (snap_sp == 0) & (snap_fd == f_id)
        if not np.any(m_va):
            continue
        loc = snap_fd[tr_idx] == f_id
        for sd in seeds:
            nf, xm_f, xs_f = _train_set_fold(m_tr, m_va, sd)
            pw, pp, pt, ep = _eval_set(nf, xm_f, xs_f, m_va)
            oof_pw[loc] += pw / len(seeds)
            oof_pp[loc] += pp / len(seeds)
            oof_pt[loc] += pt / len(seeds)
            oof_ep[loc] += ep / len(seeds)

    h25_pw = np.zeros((int(np.sum(snap_sp == 1)), MAX_CARS), dtype=np.float32)
    h25_pp = np.zeros_like(h25_pw)
    h25_pt = np.zeros_like(h25_pw)
    h25_ep = np.zeros_like(h25_pw)
    h26_pw = np.zeros((int(np.sum(snap_sp == 2)), MAX_CARS), dtype=np.float32)
    h26_pp = np.zeros_like(h26_pw)
    h26_pt = np.zeros_like(h26_pw)
    h26_ep = np.zeros_like(h26_pw)

    for sd in seeds:
        n_full, xm_full, xs_full = _train_set_fold(snap_sp == 0, None, sd)
        pw5, pp5, pt5, ep5 = _eval_set(n_full, xm_full, xs_full, snap_sp == 1)
        pw6, pp6, pt6, ep6 = _eval_set(n_full, xm_full, xs_full, snap_sp == 2)
        h25_pw += pw5 / len(seeds)
        h25_pp += pp5 / len(seeds)
        h25_pt += pt5 / len(seeds)
        h25_ep += ep5 / len(seeds)
        h26_pw += pw6 / len(seeds)
        h26_pp += pp6 / len(seeds)
        h26_pt += pt6 / len(seeds)
        h26_ep += ep6 / len(seeds)

    set_metrics = {
        "cv": _snapshot_metrics(
            oof_pw,
            oof_pp,
            oof_pt,
            oof_ep,
            snap_yw[snap_sp == 0],
            snap_yp[snap_sp == 0],
            snap_yt[snap_sp == 0],
            snap_ypos[snap_sp == 0],
            snap_mk[snap_sp == 0],
        ),
        "h25": _snapshot_metrics(
            h25_pw,
            h25_pp,
            h25_pt,
            h25_ep,
            snap_yw[snap_sp == 1],
            snap_yp[snap_sp == 1],
            snap_yt[snap_sp == 1],
            snap_ypos[snap_sp == 1],
            snap_mk[snap_sp == 1],
        ),
        "h26": _snapshot_metrics(
            h26_pw,
            h26_pp,
            h26_pt,
            h26_ep,
            snap_yw[snap_sp == 2],
            snap_yp[snap_sp == 2],
            snap_yt[snap_sp == 2],
            snap_ypos[snap_sp == 2],
            snap_mk[snap_sp == 2],
        ),
    }
    print(f"[SetTransformerV2] {set_metrics}", flush=True)

    # Check blend 50% Sim20 + 50% SetTransformerV2
    def _blend_metrics(w_set: float) -> dict[str, Any]:
        return {
            "cv": _snapshot_metrics(
                (1 - w_set) * snap_sim[snap_sp == 0, :, 0] + w_set * oof_pw,
                (1 - w_set) * snap_sim[snap_sp == 0, :, 1] + w_set * oof_pp,
                (1 - w_set) * snap_sim[snap_sp == 0, :, 2] + w_set * oof_pt,
                (1 - w_set) * snap_sim[snap_sp == 0, :, 3] + w_set * oof_ep,
                snap_yw[snap_sp == 0],
                snap_yp[snap_sp == 0],
                snap_yt[snap_sp == 0],
                snap_ypos[snap_sp == 0],
                snap_mk[snap_sp == 0],
            ),
            "h25": _snapshot_metrics(
                (1 - w_set) * snap_sim[snap_sp == 1, :, 0] + w_set * h25_pw,
                (1 - w_set) * snap_sim[snap_sp == 1, :, 1] + w_set * h25_pp,
                (1 - w_set) * snap_sim[snap_sp == 1, :, 2] + w_set * h25_pt,
                (1 - w_set) * snap_sim[snap_sp == 1, :, 3] + w_set * h25_ep,
                snap_yw[snap_sp == 1],
                snap_yp[snap_sp == 1],
                snap_yt[snap_sp == 1],
                snap_ypos[snap_sp == 1],
                snap_mk[snap_sp == 1],
            ),
            "h26": _snapshot_metrics(
                (1 - w_set) * snap_sim[snap_sp == 2, :, 0] + w_set * h26_pw,
                (1 - w_set) * snap_sim[snap_sp == 2, :, 1] + w_set * h26_pp,
                (1 - w_set) * snap_sim[snap_sp == 2, :, 2] + w_set * h26_pt,
                (1 - w_set) * snap_sim[snap_sp == 2, :, 3] + w_set * h26_ep,
                snap_yw[snap_sp == 2],
                snap_yp[snap_sp == 2],
                snap_yt[snap_sp == 2],
                snap_ypos[snap_sp == 2],
                snap_mk[snap_sp == 2],
            ),
        }

    blend50 = _blend_metrics(0.5)
    print(f"[Sim20+SetV2 50/50 Blend] {blend50}", flush=True)

    promote_set = (
        set_metrics["cv"]["win_ll"] < sim_metrics["cv"]["win_ll"]
        and set_metrics["cv"]["pod_brier"] < sim_metrics["cv"]["pod_brier"]
        and set_metrics["h25"]["win_ll"] < sim_metrics["h25"]["win_ll"]
        and set_metrics["h25"]["pod_brier"] < sim_metrics["h25"]["pod_brier"]
        and set_metrics["h26"]["win_ll"] < sim_metrics["h26"]["win_ll"]
        and set_metrics["h26"]["pod_brier"] < sim_metrics["h26"]["pod_brier"]
    )
    promote_blend50 = (
        blend50["cv"]["win_ll"] < sim_metrics["cv"]["win_ll"]
        and blend50["cv"]["pod_brier"] < sim_metrics["cv"]["pod_brier"]
        and blend50["h25"]["win_ll"] < sim_metrics["h25"]["win_ll"]
        and blend50["h25"]["pod_brier"] < sim_metrics["h25"]["pod_brier"]
        and blend50["h26"]["win_ll"] < sim_metrics["h26"]["win_ll"]
        and blend50["h26"]["pod_brier"] < sim_metrics["h26"]["pod_brier"]
    )

    # --- 2. NeuralHawkesV2 (GRU residual over SC-HAWKES v2 base_logit) ---
    sc_seq = data["sc_seq"].astype(np.float32)
    sc_base = data["sc_base_logit"].astype(np.float32)
    sc_y = data["sc_y"].astype(np.float32)
    sc_mk = data["sc_mk"].astype(np.float32)
    sc_sp = data["sc_split"].astype(np.int32)
    sc_fd = data["sc_fold"].astype(np.int32)

    class _NeuralHawkesV2(nn.Module):
        def __init__(self, in_dim: int = SC_SEQ_FEAT_DIM) -> None:
            super().__init__()
            self.gru = nn.GRU(in_dim, 32, batch_first=True)
            self.ln = nn.LayerNorm(32)
            self.head = nn.Sequential(
                nn.Dropout(0.25),
                nn.Linear(32, 16),
                nn.SiLU(),
                nn.Linear(16, 1),
            )
            self.gate = nn.Parameter(torch.tensor(0.20))

        def forward(self, x_in: Any, base_logit: Any) -> Any:  # noqa: ANN401
            h, _ = self.gru(x_in)
            delta = self.head(self.ln(h)).squeeze(-1)
            return torch.sigmoid(base_logit + torch.tanh(self.gate) * delta)

    def _train_sc_fold(
        m_tr: np.ndarray, m_va: np.ndarray | None, seed: int
    ) -> tuple[Any, np.ndarray, np.ndarray]:
        torch.manual_seed(seed)
        vr = sc_seq[m_tr][sc_mk[m_tr] > 0.5]
        xm = np.mean(vr, axis=0, dtype=np.float32)
        xs = np.maximum(np.std(vr, axis=0, dtype=np.float32), 1e-4)

        xt = torch.tensor((sc_seq[m_tr] - xm) / xs, device=device)
        bt = torch.tensor(sc_base[m_tr], device=device)
        yt = torch.tensor(sc_y[m_tr], device=device)
        mt = torch.tensor(sc_mk[m_tr], device=device)

        if m_va is not None and np.any(m_va):
            xv = torch.tensor((sc_seq[m_va] - xm) / xs, device=device)
            bv = torch.tensor(sc_base[m_va], device=device)
            yv = torch.tensor(sc_y[m_va], device=device)
            mv = torch.tensor(sc_mk[m_va], device=device)
        else:
            xv = bv = yv = mv = None

        net = _NeuralHawkesV2().to(device)
        opt = torch.optim.AdamW(net.parameters(), lr=1.2e-3, weight_decay=8e-2)
        best_vl = float("inf")
        best_sd: dict[str, Any] = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}
        max_ep = 160 if m_va is not None else 90
        for ep in range(max_ep):
            net.train()
            opt.zero_grad()
            pr = torch.clamp(net(xt, bt), 1e-5, 1.0 - 1e-5)
            bce = -(yt * torch.log(pr) + (1.0 - yt) * torch.log(1.0 - pr))
            loss = torch.sum(bce * mt) / torch.sum(mt)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 2.0)
            opt.step()
            if (
                xv is not None
                and yv is not None
                and bv is not None
                and mv is not None
                and (ep % 5 == 4 or ep == max_ep - 1)
            ):
                net.eval()
                with torch.no_grad():
                    pv = torch.clamp(net(xv, bv), 1e-5, 1.0 - 1e-5)
                    bce_v = -(yv * torch.log(pv) + (1.0 - yv) * torch.log(1.0 - pv))
                    vl = float((torch.sum(bce_v * mv) / torch.sum(mv)).item())
                if vl < best_vl:
                    best_vl = vl
                    best_sd = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}
        if m_va is not None:
            net.load_state_dict({k: v.to(device) for k, v in best_sd.items()})
        net.eval()
        return net, xm, xs

    def _eval_sc(
        net: Any,  # noqa: ANN401
        xm: np.ndarray,
        xs: np.ndarray,
        m_ev: np.ndarray,
    ) -> np.ndarray:
        net.eval()
        with torch.no_grad():
            xe = torch.tensor((sc_seq[m_ev] - xm) / xs, device=device)
            be = torch.tensor(sc_base[m_ev], device=device)
            return net(xe, be).cpu().numpy()

    sc_tr_idx = np.nonzero(sc_sp == 0)[0]
    oof_sc = np.zeros_like(sc_y[sc_sp == 0])
    sc_seeds = (7, 19, 43)
    for f_id in range(5):
        m_tr = (sc_sp == 0) & (sc_fd != f_id)
        m_va = (sc_sp == 0) & (sc_fd == f_id)
        if not np.any(m_va):
            continue
        loc = sc_fd[sc_tr_idx] == f_id
        for sd in sc_seeds:
            nf, xm_f, xs_f = _train_sc_fold(m_tr, m_va, sd)
            oof_sc[loc] += _eval_sc(nf, xm_f, xs_f, m_va) / len(sc_seeds)

    sc_p25 = np.zeros_like(sc_y[sc_sp == 1])
    sc_p26 = np.zeros_like(sc_y[sc_sp == 2])
    best_hawkes_sd: dict[str, Any] = {}
    for sd in sc_seeds:
        nf, xm_f, xs_f = _train_sc_fold(sc_sp == 0, None, sd)
        sc_p25 += _eval_sc(nf, xm_f, xs_f, sc_sp == 1) / len(sc_seeds)
        sc_p26 += _eval_sc(nf, xm_f, xs_f, sc_sp == 2) / len(sc_seeds)
        if sd == sc_seeds[0]:
            best_hawkes_sd = {
                f"p_{k}": v.detach().cpu().numpy() for k, v in nf.state_dict().items()
            }
            best_hawkes_sd["xm"] = xm_f
            best_hawkes_sd["xs"] = xs_f

    def _sig(x_arr: np.ndarray) -> np.ndarray:
        return 1.0 / (1.0 + np.exp(-np.clip(x_arr, -20.0, 20.0)))

    def _ll(sp_v: int, p_arr: np.ndarray) -> float:
        m = sc_mk[sc_sp == sp_v] > 0.5
        return round(_binary_logloss(sc_y[sc_sp == sp_v][m], p_arr[m]), 5)

    base_p0 = _sig(sc_base[sc_sp == 0])
    base_p1 = _sig(sc_base[sc_sp == 1])
    base_p2 = _sig(sc_base[sc_sp == 2])
    nh_report = {
        "cv_hawkes_v2_ll": _ll(0, base_p0),
        "cv_neural_v2_ll": _ll(0, oof_sc),
        "h25_hawkes_v2_ll": _ll(1, base_p1),
        "h25_neural_v2_ll": _ll(1, sc_p25),
        "h26_hawkes_v2_ll": _ll(2, base_p2),
        "h26_neural_v2_ll": _ll(2, sc_p26),
    }
    promote_hawkes = (
        nh_report["cv_neural_v2_ll"] < nh_report["cv_hawkes_v2_ll"]
        and nh_report["h25_neural_v2_ll"] < nh_report["h25_hawkes_v2_ll"]
        and nh_report["h26_neural_v2_ll"] < nh_report["h26_hawkes_v2_ll"]
    )
    nh_report["promoted"] = promote_hawkes
    print(f"[NeuralHawkesV2] {nh_report}", flush=True)

    if promote_hawkes and best_hawkes_sd:
        hawkes_weights_path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(hawkes_weights_path, **best_hawkes_sd)
    elif hawkes_weights_path.exists():
        hawkes_weights_path.unlink()

    if promote_set or promote_blend50:
        tr_flat = snap_x[snap_sp == 0][snap_mk[snap_sp == 0] > 0.5]
        xm_full = np.mean(tr_flat, axis=0, dtype=np.float32)
        xs_full = np.maximum(np.std(tr_flat, axis=0, dtype=np.float32), 1e-4)
        sd_np: dict[str, Any] = {
            "n_models": np.asarray(len(seeds), dtype=np.int32),
            "xm": xm_full,
            "xs": xs_full,
        }
        full_nets: list[Any] = []
        for idx_s, sd in enumerate(seeds):
            n_full, xm_s, xs_s = _train_set_fold(snap_sp == 0, None, sd)
            sd_np["xm"] = xm_s
            sd_np["xs"] = xs_s
            full_nets.append(n_full)
            for k, v in n_full.state_dict().items():
                sd_np[f"m{idx_s}_{k}"] = v.detach().cpu().numpy()

        set_weights_path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(set_weights_path, **sd_np)

        # Verify pure-NumPy SetTransformerV2Bundle parity < 1e-5 against PyTorch ensemble on h25
        np_bundle = SetTransformerV2Bundle.load(set_weights_path)
        if np_bundle is None:
            raise RuntimeError("Failed to reload SetTransformerV2Bundle after saving")
        m_25 = snap_sp == 1
        pw_pt = np.zeros_like(h25_pw)
        pp_pt = np.zeros_like(h25_pp)
        for nf in full_nets:
            pwi, ppi, _, _ = _eval_set(nf, np_bundle.xm, np_bundle.xs, m_25)
            pw_pt += pwi / len(full_nets)
            pp_pt += ppi / len(full_nets)
        pw_np, pp_np, _, _ = np_bundle.predict_snapshot(snap_x[m_25], snap_sim[m_25], snap_mk[m_25])
        act25 = snap_mk[m_25] > 0.5
        max_w_diff = float(np.max(np.abs(pw_pt[act25] - pw_np[act25])))
        max_p_diff = float(np.max(np.abs(pp_pt[act25] - pp_np[act25])))
        print(
            f"Saved 5-seed SetTransformerV2 -> {set_weights_path} "
            f"(NumPy parity max_win_diff={max_w_diff:.2e}, max_pod_diff={max_p_diff:.2e})",
            flush=True,
        )
        if max_w_diff > 1e-5 or max_p_diff > 1e-5:
            raise RuntimeError(
                f"SetTransformerV2 NumPy parity exceeded 1e-5: win={max_w_diff}, pod={max_p_diff}"
            )

    report = {
        "schema_version": "2.0.0",
        "device": dev_name,
        "n_snapshots": {
            "train_142races": int(np.sum(snap_sp == 0)),
            "h25": int(np.sum(snap_sp == 1)),
            "h26": int(np.sum(snap_sp == 2)),
        },
        "set_transformer_v2": {
            "sim20_oof": sim_metrics,
            "tabular_meta_stacker": meta_metrics,
            "set_transformer_v2": set_metrics,
            "blend50_sim20_set": blend50,
            "promoted_standalone": promote_set,
            "promoted_blend50": promote_blend50,
        },
        "neural_hawkes_v2": nh_report,
    }
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Saved neural_research_v2 report -> {out_json}", flush=True)
    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Expanded 142-race Neural Research v2.")
    parser.add_argument("--export", action="store_true")
    parser.add_argument("--refresh-sc-only", action="store_true")
    parser.add_argument("--train-gpu", action="store_true")
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--npz", type=Path, default=DEFAULT_NPZ_PATH)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT_PATH)
    args = parser.parse_args(argv)
    if args.export:
        export_neural_v2_datasets(data_dir=args.data_dir, out_npz=args.npz)
    if args.refresh_sc_only:
        refresh_sc_only_datasets(data_dir=args.data_dir, npz_path=args.npz)
    if args.train_gpu:
        run_gpu_training_v2(npz_path=args.npz, out_json=args.out)
    if not args.export and not args.refresh_sc_only and not args.train_gpu:
        parser.print_help()
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
