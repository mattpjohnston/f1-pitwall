"""Phase 4.2 ROCm-GPU / CPU Neural Research Suite & Pure-NumPy Inference Bridge.

Three strictly zero-leakage architectures benchmarked on <=2024 5-fold race-grouped CV and
verified once on sealed 2025 & 2026 holdouts:
  (a) ML-7 v2: Conv1D + GRU stint-sequence residual pace predictor (heteroscedastic Gaussian NLL)
  (b) Multi-Car Set-Transformer: permutation-equivariant self-attention over all 20 cars
      evaluated both Standalone (raw state) and Stacked (Sim20 + raw state)
  (c) Neural Marked-Hawkes: GRU sequence SC/VSC hazard model vs parametric SC-HAWKES v2.

Dataset export (`--export-datasets`) runs in the main `.venv`; training (`--train-gpu`) runs
on `.venv-gpu` with PyTorch ROCm (`HSA_OVERRIDE_GFX_VERSION=10.3.0`) and falls back to CPU.
"""

from __future__ import annotations

import argparse
import importlib
import json
import math
import sys
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast

import numpy as np
from scipy.stats import norm
from sklearn.model_selection import GroupKFold

if TYPE_CHECKING:
    from f1_core.sim.grid import SimInitialGrid

DEFAULT_DATA_DIR = Path(__file__).resolve().parents[3] / "data"
DEFAULT_NPZ_PATH = Path(__file__).resolve().parents[3] / "outputs" / "neural_datasets.npz"
DEFAULT_OUT_PATH = Path(__file__).resolve().parents[3] / "outputs" / "eval_neural_research.json"
DEFAULT_SET_WEIGHTS = (
    Path(__file__).resolve().parents[3] / "outputs" / "set_transformer_weights.npz"
)

SEQ_LEN = 10
MAX_CARS = 20
CHECKPOINTS: tuple[float, ...] = (0.20, 0.40, 0.50, 0.60, 0.75)


def _crps_gaussian(y: np.ndarray, mu: np.ndarray, sigma: np.ndarray) -> float:
    s = np.maximum(sigma, 1e-4)
    z = (y - mu) / s
    crps = s * (z * (2.0 * norm.cdf(z) - 1.0) + 2.0 * norm.pdf(z) - 1.0 / math.sqrt(math.pi))
    return float(np.mean(crps))


def _binary_logloss(y: np.ndarray, p: np.ndarray) -> float:
    pc = np.clip(p, 1e-6, 1.0 - 1e-6)
    return float(-np.mean(y * np.log(pc) + (1.0 - y) * np.log(1.0 - pc)))


def _brier(y: np.ndarray, p: np.ndarray) -> float:
    return float(np.mean((p - y) ** 2))


def _multiclass_race_win_logloss(p_win: np.ndarray, y_win: np.ndarray, mask: np.ndarray) -> float:
    lls: list[float] = []
    for r in range(len(p_win)):
        valid = mask[r] > 0.5
        if not np.any(valid) or float(np.sum(y_win[r, valid])) < 0.5:
            continue
        pw = np.maximum(p_win[r, valid], 1e-7)
        pw = pw / np.sum(pw)
        win_i = int(np.argmax(y_win[r, valid]))
        lls.append(float(-np.log(max(float(pw[win_i]), 1e-6))))
    return float(np.mean(lls)) if lls else 0.0


def build_grid_car_features(grid: SimInitialGrid) -> np.ndarray:
    """Extract deterministic per-car feature matrix (C, 14) from a SimInitialGrid."""
    c_list = grid.cars[:MAX_CARS]
    n_c = len(c_list)
    out = np.zeros((n_c, 14), dtype=np.float32)
    min_t = min(c.cum_time_s for c in c_list) if c_list else 0.0
    alphas = [c.alpha_mean for c in c_list]
    med_a = float(np.median(alphas)) if alphas else 90.0
    lats = [c.latent_pace_s if c.latent_pace_s is not None else c.alpha_mean for c in c_list]
    med_l = float(np.median(lats)) if lats else med_a
    laps_rem = float(max(grid.total_laps - grid.decision_lap, 0)) / 70.0
    for i, car in enumerate(c_list):
        cu = car.compound.upper()
        used_two = (
            int(car.used_soft) + int(car.used_medium) + int(car.used_hard) >= 2
            or car.used_wet_ever
            or grid.rainfall > 0
        )
        lat_v = car.latent_pace_s if car.latent_pace_s is not None else car.alpha_mean
        out[i] = [
            float(np.clip((car.cum_time_s - min_t) / 60.0, 0.0, 3.0)),
            float(np.clip((car.alpha_mean - med_a) / 2.0, -3.0, 3.0)),
            float(np.clip((lat_v - med_l) / 2.0, -3.0, 3.0)),
            float(np.clip(car.beta_mean * 10.0, -1.0, 3.0)),
            float(np.clip(car.tyre_age / 40.0, 0.0, 1.5)),
            float(np.clip(car.stint_number / 4.0, 0.25, 1.5)),
            laps_rem,
            1.0 if cu == "SOFT" else 0.0,
            1.0 if cu == "MEDIUM" else 0.0,
            1.0 if cu == "HARD" else 0.0,
            1.0 if cu in ("INTERMEDIATE", "WET") else 0.0,
            1.0 if used_two else 0.0,
            0.0 if used_two else 1.0,
            float(np.clip(car.dnf_rate_per_lap * 100.0, 0.0, 2.0)),
        ]
    return out


def export_neural_datasets(
    *,
    data_dir: Path = DEFAULT_DATA_DIR,
    out_npz: Path = DEFAULT_NPZ_PATH,
    n_rollouts: int = 300,
) -> Path:
    """Export strictly causal, fold-separated <=2024 CV + 2025/2026 datasets to .npz."""
    from f1_core.eval.race_outcome_bench import (
        extract_actual_finish_order,
    )
    from f1_core.ingest.loader import load_race
    from f1_core.ingest.manifest import discover_cached_races
    from f1_core.models.dnf_hazard import fit_dnf_hazard_bundle
    from f1_core.models.overtake import OvertakeModelBundle
    from f1_core.models.pace_bayes import fit_priors
    from f1_core.models.pace_hybrid import CausalFeatureStream
    from f1_core.models.pit_policy import PitPolicyBundle
    from f1_core.models.sc_hazard import SCHazardModelBundle, fit_loro_circuit_sc_rates
    from f1_core.models.sc_timing import _build_lap_targets, fit_sc_timing_bundle
    from f1_core.models.serialize import serialize_sim_models_json
    from f1_core.sim.grid import SimModelBundle, build_sim_grid_at_lap
    from f1_core.sim.rust_accel import forecast_live_field_rust

    specs = discover_cached_races(data_dir, require_pits=True)
    races = [load_race(s, data_dir) for s in specs]
    tr_races = [r for r in races if r.spec.year <= 2024]
    h25_races = [r for r in races if r.spec.split == "holdout_2025"]
    h26_races = [r for r in races if r.spec.split == "reg_shift_2026"]

    # Map every train race strictly to one of 5 deterministic race-grouped CV folds
    gkf = GroupKFold(n_splits=5)
    tr_labels = np.array([f"{r.spec.year}_{r.spec.circuit}" for r in tr_races])
    fold_by_sk: dict[int, int] = {}
    for f_id, (_, va_i) in enumerate(
        gkf.split(np.zeros(len(tr_races)), np.zeros(len(tr_races)), tr_labels)
    ):
        for idx in va_i:
            fold_by_sk[tr_races[idx].spec.session_key] = f_id

    # --- (a) ML-7 v2 Stint-Sequence Residual Pace Dataset (Horizon 5) ---
    full_priors = fit_priors(tr_races)
    seq_x_list: list[np.ndarray] = []
    seq_ctx_list: list[np.ndarray] = []
    seq_y_list: list[float] = []
    seq_m1_sd_list: list[float] = []
    seq_split_list: list[int] = []
    seq_fold_list: list[int] = []

    comp_map = {"SOFT": 0.0, "MEDIUM": 1.0, "HARD": 2.0, "INTERMEDIATE": 3.0, "WET": 3.0}
    for sp_id, group_races in [(0, tr_races), (1, h25_races), (2, h26_races)]:
        for race in group_races:
            stream = CausalFeatureStream(full_priors)
            stream.reset(race.circuit, race.total_laps)
            by_dl = {(lp.driver_number, lp.lap_number): lp for lp in race.laps}
            clean_med: list[float] = []
            hist_by_stint: dict[tuple[int, int], list[np.ndarray]] = {}
            f_id = fold_by_sk.get(race.spec.session_key, -1)

            for lp in sorted(race.laps, key=lambda x: (x.finish_ts, x.driver_number)):
                stream.observe(lp)
                if not lp.is_clean:
                    continue
                clean_med.append(lp.lap_duration)
                med_now = float(np.median(clean_med[-30:]))
                skey = (lp.driver_number, lp.stint_number)
                step_feat = np.array(
                    [
                        float(np.clip(lp.lap_duration - med_now, -6.0, 6.0)),
                        float(np.clip(lp.tyre_age / 40.0, 0.0, 1.5)),
                        float(np.clip(lp.stint_lap / 40.0, 0.0, 1.5)),
                        comp_map.get(lp.compound.upper(), 1.0) / 3.0,
                        float(np.clip((lp.duration_s1 or 28.0) / 40.0, 0.2, 2.0)),
                        float(np.clip((lp.duration_s2 or 28.0) / 40.0, 0.2, 2.0)),
                        float(np.clip((lp.duration_s3 or 28.0) / 40.0, 0.2, 2.0)),
                        float(np.clip(lp.gap_ahead_finish / 10.0, 0.0, 2.0)),
                        float(np.clip((lp.st_speed or 315.0) / 350.0, 0.4, 1.2)),
                        float(np.clip(lp.track_temp / 50.0, 0.1, 1.5)),
                    ],
                    dtype=np.float32,
                )
                hist = hist_by_stint.setdefault(skey, [])
                hist.append(step_feat)
                if len(hist) < 3:
                    continue
                fut = by_dl.get((lp.driver_number, lp.lap_number + 5))
                if fut is None or not fut.is_clean or fut.stint_number != lp.stint_number:
                    continue
                if any(
                    (mid := by_dl.get((lp.driver_number, lp.lap_number + k))) is not None
                    and mid.is_neutralized
                    for k in range(1, 6)
                ):
                    continue
                built = stream.build_features(lp, 5)
                if built is None:
                    continue
                fv, m1_mean, m1_sd = built
                win = hist[-SEQ_LEN:]
                arr_seq = np.zeros((SEQ_LEN, 10), dtype=np.float32)
                arr_seq[SEQ_LEN - len(win) :] = np.vstack(win)
                ctx = np.array(
                    [
                        float(fv[0]),
                        float(fv[3]),
                        float(fv[5]),
                        float(fv[10]),
                        float(fv[11]),
                        float(m1_mean - med_now),
                        float(m1_sd),
                        float(lp.lap_number / max(race.total_laps, 1)),
                    ],
                    dtype=np.float32,
                )
                seq_x_list.append(arr_seq)
                seq_ctx_list.append(ctx)
                seq_y_list.append(float(np.clip(fut.lap_duration - m1_mean, -4.5, 4.5)))
                seq_m1_sd_list.append(float(m1_sd))
                seq_split_list.append(sp_id)
                seq_fold_list.append(f_id)

    # --- (b) Multi-Car Set-Transformer (5-Fold OOF Sim20 on <=2024 + Holdouts) ---
    fold_bundles: dict[int, tuple[Any, SimModelBundle, str]] = {}
    for f_id in range(5):
        f_train = [r for r in tr_races if fold_by_sk[r.spec.session_key] != f_id]
        pr_f = fit_priors(f_train)
        pit_f = PitPolicyBundle.fit_from_races(f_train, pr_f, data_dir=data_dir)
        ov_f = OvertakeModelBundle.fit_from_races(f_train, pr_f)
        sc_f = SCHazardModelBundle.fit_from_races(f_train, data_dir=data_dir, horizon=5)
        sct_f = fit_sc_timing_bundle(f_train)
        dnf_f = fit_dnf_hazard_bundle(f_train)
        mb_f = SimModelBundle(
            pit_policy=pit_f, overtake=ov_f, sc_hazard=sc_f, sc_timing=sct_f, dnf_hazard=dnf_f
        )
        fold_bundles[f_id] = (pr_f, mb_f, serialize_sim_models_json(mb_f))

    pit_full = PitPolicyBundle.fit_from_races(tr_races, full_priors, data_dir=data_dir)
    ov_full = OvertakeModelBundle.fit_from_races(tr_races, full_priors)
    sc_full = SCHazardModelBundle.fit_from_races(tr_races, data_dir=data_dir, horizon=5)
    sct_full = fit_sc_timing_bundle(tr_races)
    dnf_full = fit_dnf_hazard_bundle(tr_races)
    mb_full = SimModelBundle(
        pit_policy=pit_full,
        overtake=ov_full,
        sc_hazard=sc_full,
        sc_timing=sct_full,
        dnf_hazard=dnf_full,
    )
    js_full = serialize_sim_models_json(mb_full)

    set_raw_list: list[np.ndarray] = []
    set_sim_list: list[np.ndarray] = []
    set_mask_list: list[np.ndarray] = []
    set_y_win: list[np.ndarray] = []
    set_y_pod: list[np.ndarray] = []
    set_y_pts: list[np.ndarray] = []
    set_y_rank: list[np.ndarray] = []
    set_split: list[int] = []
    set_fold: list[int] = []

    for sp_id, group_races in [(0, tr_races), (1, h25_races), (2, h26_races)]:
        for race in group_races:
            actual_order = extract_actual_finish_order(race, data_dir)
            if len(actual_order) < 6:
                continue
            f_id = fold_by_sk.get(race.spec.session_key, -1)
            pr_use, mb_use, js_use = (
                fold_bundles[f_id] if sp_id == 0 else (full_priors, mb_full, js_full)
            )
            if mb_use.overtake is None or mb_use.sc_hazard is None:
                raise RuntimeError("Fold bundle missing overtake or sc_hazard")
            ov_r = mb_use.overtake.circuit_pass_rates.get(
                race.circuit, mb_use.overtake.global_pass_rate
            )
            sc_r = mb_use.sc_hazard.circuit_sc_rates.get(
                race.circuit, mb_use.sc_hazard.global_sc_rate
            )
            for frac in CHECKPOINTS:
                dec_lap = max(2, round(race.total_laps * frac))
                if dec_lap >= race.total_laps - 1:
                    continue
                try:
                    grid = build_sim_grid_at_lap(
                        race,
                        pr_use,
                        decision_lap=dec_lap,
                        data_dir=data_dir,
                        circuit_overtake_rate=ov_r,
                        circuit_sc_rate=sc_r,
                        dnf_hazard=mb_use.dnf_hazard,
                    )
                except ValueError:
                    continue
                if len(grid.cars) < 4:
                    continue
                fc = forecast_live_field_rust(
                    grid, models_json_override=js_use, n_rollouts=n_rollouts, seed=42
                )
                fc_by_dn = {d.driver_number: d for d in fc.drivers}
                raw_mat = build_grid_car_features(grid)
                n_c = len(raw_mat)
                pad_raw = np.zeros((MAX_CARS, 14), dtype=np.float32)
                pad_sim = np.zeros((MAX_CARS, 6), dtype=np.float32)
                pad_mask = np.zeros(MAX_CARS, dtype=np.float32)
                pad_w = np.zeros(MAX_CARS, dtype=np.float32)
                pad_p = np.zeros(MAX_CARS, dtype=np.float32)
                pad_k = np.zeros(MAX_CARS, dtype=np.float32)
                pad_rk = np.zeros(MAX_CARS, dtype=np.float32)

                pad_raw[:n_c] = raw_mat
                pad_mask[:n_c] = 1.0
                for idx, car in enumerate(grid.cars[:MAX_CARS]):
                    df = fc_by_dn[car.driver_number]
                    fin = actual_order.get(car.driver_number, len(actual_order) + 1)
                    pad_sim[idx] = [
                        df.prob_win,
                        df.prob_podium,
                        df.prob_points,
                        df.expected_finish_pos / 20.0,
                        float(np.clip(df.expected_gap_to_winner_s / 60.0, 0.0, 2.5)),
                        float(np.clip(df.expected_stops_remaining / 3.0, 0.0, 1.5)),
                    ]
                    pad_w[idx] = 1.0 if fin == 1 else 0.0
                    pad_p[idx] = 1.0 if fin <= 3 else 0.0
                    pad_k[idx] = 1.0 if fin <= 10 else 0.0
                    pad_rk[idx] = float(fin) / 20.0

                set_raw_list.append(pad_raw)
                set_sim_list.append(pad_sim)
                set_mask_list.append(pad_mask)
                set_y_win.append(pad_w)
                set_y_pod.append(pad_p)
                set_y_pts.append(pad_k)
                set_y_rank.append(pad_rk)
                set_split.append(sp_id)
                set_fold.append(f_id)

    # --- (c) Neural Marked-Hawkes SC Sequence Dataset ---
    loro_sc, full_sc, glob_sc = fit_loro_circuit_sc_rates(tr_races, shrink_k=150.0)
    sc_tr_rows = _build_lap_targets(tr_races, full_sc, glob_sc, race_rates=loro_sc)
    sc_25_rows = _build_lap_targets(h25_races, full_sc, glob_sc)
    sc_26_rows = _build_lap_targets(h26_races, full_sc, glob_sc)

    max_sc_laps = 80
    sc_x_seq: list[np.ndarray] = []
    sc_y_lap: list[np.ndarray] = []
    sc_mask: list[np.ndarray] = []
    sc_base_prob: list[np.ndarray] = []
    sc_split_l: list[int] = []
    sc_fold_l: list[int] = []

    sk_by_label = {f"{r.spec.year}_{r.spec.circuit}": r.spec.session_key for r in tr_races}
    for sp_id, rows in [(0, sc_tr_rows), (1, sc_25_rows), (2, sc_26_rows)]:
        by_lbl: dict[str, list[Any]] = {}
        for row in rows:
            by_lbl.setdefault(row.race_label, []).append(row)
        for lbl, rlist in by_lbl.items():
            f_id = fold_by_sk.get(sk_by_label.get(lbl, -1), -1) if sp_id == 0 else -1
            n_l = min(len(rlist), max_sc_laps)
            x_pad = np.zeros((max_sc_laps, 9), dtype=np.float32)
            y_pad = np.zeros(max_sc_laps, dtype=np.float32)
            m_pad = np.zeros(max_sc_laps, dtype=np.float32)
            p_pad = np.zeros(max_sc_laps, dtype=np.float32)
            for idx in range(n_l):
                x_pad[idx] = rlist[idx].x.astype(np.float32)
                y_pad[idx] = float(rlist[idx].y_sc_this_lap)
                m_pad[idx] = 1.0
                p_pad[idx] = float(
                    sct_full.per_lap_prob(
                        lap=rlist[idx].lap,
                        total_laps=rlist[idx].total_laps,
                        circuit=lbl.split("_", 1)[1],
                        rainfall=int(rlist[idx].x[5]),
                        prev_sc_count=int(rlist[idx].x[6]),
                        laps_since_sc=None,
                        pack_tightness=float(rlist[idx].x[8]),
                    )
                )
            sc_x_seq.append(x_pad)
            sc_y_lap.append(y_pad)
            sc_mask.append(m_pad)
            sc_base_prob.append(p_pad)
            sc_split_l.append(sp_id)
            sc_fold_l.append(f_id)

    out_npz.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out_npz,
        seq_x=np.stack(seq_x_list),
        seq_ctx=np.stack(seq_ctx_list),
        seq_y=np.asarray(seq_y_list, dtype=np.float32),
        seq_m1_sd=np.asarray(seq_m1_sd_list, dtype=np.float32),
        seq_split=np.asarray(seq_split_list, dtype=np.int32),
        seq_fold=np.asarray(seq_fold_list, dtype=np.int32),
        set_raw=np.stack(set_raw_list),
        set_sim=np.stack(set_sim_list),
        set_mask=np.stack(set_mask_list),
        set_y_win=np.stack(set_y_win),
        set_y_pod=np.stack(set_y_pod),
        set_y_pts=np.stack(set_y_pts),
        set_y_rank=np.stack(set_y_rank),
        set_split=np.asarray(set_split, dtype=np.int32),
        set_fold=np.asarray(set_fold, dtype=np.int32),
        sc_x=np.stack(sc_x_seq),
        sc_y=np.stack(sc_y_lap),
        sc_mask=np.stack(sc_mask),
        sc_hawkes_p=np.stack(sc_base_prob),
        sc_split=np.asarray(sc_split_l, dtype=np.int32),
        sc_fold=np.asarray(sc_fold_l, dtype=np.int32),
    )
    print(
        f"Exported neural datasets -> {out_npz} "
        f"(seq={len(seq_y_list)}, set={len(set_split)}, sc={len(sc_split_l)})",
        flush=True,
    )
    return out_npz


def predict_set_transformer_numpy(
    weights_path: Path,
    raw_feats: np.ndarray,
    sim_feats: np.ndarray,
    mask: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Pure-NumPy forward pass for promoted Stacked Sim20 + Set-Transformer."""
    w = np.load(weights_path)
    x = np.concatenate([raw_feats, sim_feats], axis=-1)
    # Normalization + Input MLP
    x = (x - w["in_mean"]) / np.maximum(w["in_std"], 1e-5)
    h = x @ w["in_proj_w"].T + w["in_proj_b"]
    h = np.maximum(h, 0.0)
    # Self-Attention block 1 (pre-norm single merged QKV)
    for blk in ("b1", "b2"):
        hn = (h - np.mean(h, axis=-1, keepdims=True)) / (np.std(h, axis=-1, keepdims=True) + 1e-5)
        hn = hn * w[f"{blk}_ln1_w"] + w[f"{blk}_ln1_b"]
        qkv = hn @ w[f"{blk}_qkv_w"].T + w[f"{blk}_qkv_b"]
        d = h.shape[-1]
        n_heads = 4
        dh = d // n_heads
        q = qkv[..., :d].reshape(*h.shape[:-1], n_heads, dh)
        k = qkv[..., d : 2 * d].reshape(*h.shape[:-1], n_heads, dh)
        v = qkv[..., 2 * d :].reshape(*h.shape[:-1], n_heads, dh)
        att = np.einsum("...ihd,...jhd->...hij", q, k) / math.sqrt(float(dh))
        m_broad = np.broadcast_to(mask[..., None, None, :], att.shape)
        att = np.where(m_broad > 0.5, att, -1e9)
        att -= np.max(att, axis=-1, keepdims=True)
        att_p = np.exp(att)
        att_p = att_p / np.sum(att_p, axis=-1, keepdims=True)
        out_a = np.einsum("...hij,...jhd->...ihd", att_p, v).reshape(*h.shape)
        h = h + (out_a @ w[f"{blk}_o_w"].T + w[f"{blk}_o_b"])
        hn2 = (h - np.mean(h, axis=-1, keepdims=True)) / (np.std(h, axis=-1, keepdims=True) + 1e-5)
        hn2 = hn2 * w[f"{blk}_ln2_w"] + w[f"{blk}_ln2_b"]
        ff = np.maximum(hn2 @ w[f"{blk}_ff1_w"].T + w[f"{blk}_ff1_b"], 0.0)
        h = h + (ff @ w[f"{blk}_ff2_w"].T + w[f"{blk}_ff2_b"])

    head = h @ w["head_w"].T + w["head_b"]
    base_win_log = np.log(np.clip(sim_feats[..., 0], 1e-4, 1.0))
    win_logits = base_win_log + 0.5 * head[..., 0]
    win_logits = np.where(mask > 0.5, win_logits, -1e9)
    win_logits -= np.max(win_logits, axis=-1, keepdims=True)
    ew = np.exp(win_logits) * mask
    p_win = ew / np.maximum(np.sum(ew, axis=-1, keepdims=True), 1e-8)

    pod_logit = (
        np.log(
            np.clip(sim_feats[..., 1], 1e-4, 1.0 - 1e-4)
            / np.clip(1.0 - sim_feats[..., 1], 1e-4, 1.0)
        )
        + 0.5 * head[..., 1]
    )
    p_pod = 1.0 / (1.0 + np.exp(-np.clip(pod_logit, -20.0, 20.0)))
    pts_logit = (
        np.log(
            np.clip(sim_feats[..., 2], 1e-4, 1.0 - 1e-4)
            / np.clip(1.0 - sim_feats[..., 2], 1e-4, 1.0)
        )
        + 0.5 * head[..., 2]
    )
    p_pts = 1.0 / (1.0 + np.exp(-np.clip(pts_logit, -20.0, 20.0)))
    rank_pred = np.clip((sim_feats[..., 3] + 0.1 * head[..., 3]) * 20.0, 1.0, 20.0)
    return p_win, p_pod, p_pts, rank_pred


def run_gpu_training(
    *,
    npz_path: Path = DEFAULT_NPZ_PATH,
    out_json: Path = DEFAULT_OUT_PATH,
    out_weights: Path = DEFAULT_SET_WEIGHTS,
) -> dict[str, object]:
    """Train & benchmark ML-7 v2, Set-Transformer, and Neural Marked-Hawkes on GPU/CPU."""
    torch = importlib.import_module("torch")
    nn = importlib.import_module("torch.nn")
    f_mod = importlib.import_module("torch.nn.functional")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dev_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
    print(f"Neural Research Device: {device} ({dev_name})", flush=True)
    torch.manual_seed(42)
    np_rng = np.random.default_rng(42)
    _ = np_rng

    data = np.load(npz_path)

    # =========================================================================
    # (a) ML-7 v2: Conv1D + GRU Heteroscedastic Residual Pace Model
    # =========================================================================
    class ML7Net(nn.Module):  # type: ignore[misc]
        def __init__(self) -> None:
            super().__init__()
            self.conv = nn.Conv1d(10, 32, kernel_size=3, padding=1)
            self.gru = nn.GRU(32, 32, batch_first=True)
            self.head = nn.Sequential(
                nn.Linear(32 + 8, 48),
                nn.SiLU(),
                nn.Dropout(0.15),
                nn.Linear(48, 2),
            )

        def forward(self, sx: Any, ctx: Any) -> tuple[Any, Any]:  # noqa: ANN401 # dynamic torch tensor
            z = f_mod.silu(self.conv(sx.transpose(1, 2))).transpose(1, 2)
            _, h = self.gru(z)
            out = self.head(torch.cat([h.squeeze(0), ctx], dim=-1))
            mu = out[..., 0]
            sigma = f_mod.softplus(out[..., 1]) + 0.15
            return mu, sigma

    seq_x = data["seq_x"]
    seq_ctx = data["seq_ctx"]
    seq_y = data["seq_y"]
    seq_m1_sd = data["seq_m1_sd"]
    seq_sp = data["seq_split"]
    seq_fd = data["seq_fold"]

    def _fit_ml7(tr_mask: np.ndarray, epochs: int = 16) -> tuple[object, np.ndarray, np.ndarray]:
        mu_c = np.mean(seq_ctx[tr_mask], axis=0, keepdims=True)
        sd_c = np.maximum(np.std(seq_ctx[tr_mask], axis=0, keepdims=True), 1e-4)
        model = ML7Net().to(device)
        opt = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-3)
        x_t = torch.tensor(seq_x[tr_mask], device=device)
        c_t = torch.tensor((seq_ctx[tr_mask] - mu_c) / sd_c, device=device)
        y_t = torch.tensor(seq_y[tr_mask], device=device)
        ds = torch.utils.data.TensorDataset(x_t, c_t, y_t)
        dl = torch.utils.data.DataLoader(ds, batch_size=512, shuffle=True)
        model.train()
        for _ in range(epochs):
            for bx, bc, by in dl:
                opt.zero_grad()
                pmu, psig = model(bx, bc)
                loss = torch.mean(0.5 * torch.log(psig * psig) + 0.5 * ((by - pmu) / psig) ** 2)
                loss.backward()
                opt.step()
        model.eval()
        return model, mu_c, sd_c

    def _eval_ml7(
        model: Any,  # noqa: ANN401 # dynamic torch module
        mu_c: np.ndarray,
        sd_c: np.ndarray,
        mask: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        with torch.no_grad():
            bx = torch.tensor(seq_x[mask], device=device)
            bc = torch.tensor((seq_ctx[mask] - mu_c) / sd_c, device=device)
            pmu, psig = model(bx, bc)
            return pmu.cpu().numpy(), psig.cpu().numpy()

    oof_mu = np.zeros(int(np.sum(seq_sp == 0)), dtype=float)
    oof_sd = np.ones_like(oof_mu)
    tr_idx_all = np.nonzero(seq_sp == 0)[0]
    for f_id in range(5):
        m_tr = (seq_sp == 0) & (seq_fd != f_id)
        m_va = (seq_sp == 0) & (seq_fd == f_id)
        m_net, mc, sc = _fit_ml7(m_tr, epochs=12)
        pmu, psd = _eval_ml7(m_net, mc, sc, m_va)
        local_pos = seq_fd[tr_idx_all] == f_id
        oof_mu[local_pos] = pmu
        oof_sd[local_pos] = psd
    full_ml7, mc_f, sc_f = _fit_ml7(seq_sp == 0, epochs=16)
    mu25, sd25 = _eval_ml7(full_ml7, mc_f, sc_f, seq_sp == 1)
    mu26, sd26 = _eval_ml7(full_ml7, mc_f, sc_f, seq_sp == 2)

    ml7_report = {
        "cv_m1_crps": round(
            _crps_gaussian(seq_y[seq_sp == 0], np.zeros_like(oof_mu), seq_m1_sd[seq_sp == 0]), 4
        ),
        "cv_ml7_crps": round(_crps_gaussian(seq_y[seq_sp == 0], oof_mu, oof_sd), 4),
        "cv_ml7_mae": round(float(np.mean(np.abs(seq_y[seq_sp == 0] - oof_mu))), 4),
        "h25_m1_crps": round(
            _crps_gaussian(seq_y[seq_sp == 1], np.zeros_like(mu25), seq_m1_sd[seq_sp == 1]), 4
        ),
        "h25_ml7_crps": round(_crps_gaussian(seq_y[seq_sp == 1], mu25, sd25), 4),
        "h26_m1_crps": round(
            _crps_gaussian(seq_y[seq_sp == 2], np.zeros_like(mu26), seq_m1_sd[seq_sp == 2]), 4
        ),
        "h26_ml7_crps": round(_crps_gaussian(seq_y[seq_sp == 2], mu26, sd26), 4),
    }
    print(f"\n[ML-7 v2 Conv1D+GRU Pace H5] {ml7_report}", flush=True)

    # =========================================================================
    # (b) Multi-Car Set-Transformer (Standalone & Stacked Sim20 + Set-Attn)
    # =========================================================================
    class SetBlock(nn.Module):  # type: ignore[misc]
        def __init__(self, d_model: int = 64, n_heads: int = 4) -> None:
            super().__init__()
            self.n_heads = n_heads
            self.ln1 = nn.LayerNorm(d_model)
            self.qkv = nn.Linear(d_model, 3 * d_model)
            self.o_proj = nn.Linear(d_model, d_model)
            self.ln2 = nn.LayerNorm(d_model)
            self.ff1 = nn.Linear(d_model, d_model * 2)
            self.ff2 = nn.Linear(d_model * 2, d_model)

        def forward(self, x: Any, mask: Any) -> Any:  # noqa: ANN401 # dynamic torch tensor
            b, n, d = x.shape
            dh = d // self.n_heads
            h = self.ln1(x)
            qkv = self.qkv(h)
            q, k, v = qkv.chunk(3, dim=-1)
            q = q.view(b, n, self.n_heads, dh)
            k = k.view(b, n, self.n_heads, dh)
            v = v.view(b, n, self.n_heads, dh)
            att = torch.einsum("bihd,bjhd->bhij", q, k) / math.sqrt(float(dh))
            att = att.masked_fill(mask[:, None, None, :] < 0.5, -1e9)
            att = torch.softmax(att, dim=-1)
            out = torch.einsum("bhij,bjhd->bihd", att, v).reshape(b, n, d)
            x = x + self.o_proj(out)
            h2 = self.ln2(x)
            return x + self.ff2(f_mod.relu(self.ff1(h2)))

    class RaceSetTransformer(nn.Module):  # type: ignore[misc]
        def __init__(self, in_dim: int, d_model: int = 64, stacked: bool = True) -> None:
            super().__init__()
            self.stacked = stacked
            self.in_proj = nn.Linear(in_dim, d_model)
            self.b1 = SetBlock(d_model, 4)
            self.b2 = SetBlock(d_model, 4)
            self.head = nn.Linear(d_model, 4)

        def forward(self, x_norm: Any, sim_raw: Any, mask: Any) -> tuple[Any, Any, Any, Any]:  # noqa: ANN401 # dynamic torch tensor
            h = f_mod.relu(self.in_proj(x_norm))
            h = self.b1(h, mask)
            h = self.b2(h, mask)
            out = self.head(h)
            if self.stacked:
                base_w = torch.log(torch.clamp(sim_raw[..., 0], 1e-4, 1.0))
                w_log = base_w + 0.5 * out[..., 0]
                sp = torch.clamp(sim_raw[..., 1], 1e-4, 1.0 - 1e-4)
                sk = torch.clamp(sim_raw[..., 2], 1e-4, 1.0 - 1e-4)
                p_log = torch.log(sp / (1.0 - sp)) + 0.5 * out[..., 1]
                k_log = torch.log(sk / (1.0 - sk)) + 0.5 * out[..., 2]
                rk = torch.clamp((sim_raw[..., 3] + 0.1 * out[..., 3]) * 20.0, 1.0, 20.0)
            else:
                w_log = out[..., 0]
                p_log = out[..., 1]
                k_log = out[..., 2]
                rk = torch.clamp(torch.sigmoid(out[..., 3]) * 19.0 + 1.0, 1.0, 20.0)
            w_log = w_log.masked_fill(mask < 0.5, -1e9)
            p_win = torch.softmax(w_log, dim=-1) * mask
            return p_win, torch.sigmoid(p_log), torch.sigmoid(k_log), rk

    s_raw = data["set_raw"]
    s_sim = data["set_sim"]
    s_mask = data["set_mask"]
    s_yw = data["set_y_win"]
    s_yp = data["set_y_pod"]
    s_yk = data["set_y_pts"]
    s_sp = data["set_split"]
    s_fd = data["set_fold"]

    def _run_set_model(*, stacked: bool) -> tuple[dict[str, float], dict[str, np.ndarray]]:
        x_all = np.concatenate([s_raw, s_sim], axis=-1) if stacked else s_raw

        def _fit_one(tr_m: np.ndarray, epochs: int = 120) -> tuple[Any, np.ndarray, np.ndarray]:
            valid_rows = x_all[tr_m][s_mask[tr_m] > 0.5]
            in_m = np.mean(valid_rows, axis=0, dtype=np.float32)
            in_s = np.maximum(np.std(valid_rows, axis=0, dtype=np.float32), 1e-4)
            net = RaceSetTransformer(x_all.shape[-1], d_model=64, stacked=stacked).to(device)
            opt = torch.optim.AdamW(net.parameters(), lr=1.5e-3, weight_decay=2e-2)
            xn = torch.tensor((x_all[tr_m] - in_m) / in_s, device=device)
            sr = torch.tensor(s_sim[tr_m], device=device)
            mk = torch.tensor(s_mask[tr_m], device=device)
            yw = torch.tensor(s_yw[tr_m], device=device)
            yp = torch.tensor(s_yp[tr_m], device=device)
            yk = torch.tensor(s_yk[tr_m], device=device)
            net.train()
            for _ in range(epochs):
                opt.zero_grad()
                pw, pp, pk, _ = net(xn, sr, mk)
                win_loss = -torch.mean(
                    torch.sum(yw * torch.log(torch.clamp(pw, 1e-6, 1.0)), dim=-1)
                )
                pod_loss = torch.sum(((pp - yp) ** 2) * mk) / torch.sum(mk)
                pts_loss = torch.sum(((pk - yk) ** 2) * mk) / torch.sum(mk)
                loss = win_loss + 4.0 * pod_loss + 1.0 * pts_loss
                loss.backward()
                opt.step()
            net.eval()
            return net, in_m, in_s

        def _eval_one(
            net: Any,  # noqa: ANN401 # dynamic torch module
            im: np.ndarray,
            isd: np.ndarray,
            ev_m: np.ndarray,
        ) -> tuple[np.ndarray, np.ndarray]:
            with torch.no_grad():
                xn = torch.tensor((x_all[ev_m] - im) / isd, device=device)
                sr = torch.tensor(s_sim[ev_m], device=device)
                mk = torch.tensor(s_mask[ev_m], device=device)
                pw, pp, _, _ = net(xn, sr, mk)
                return pw.cpu().numpy(), pp.cpu().numpy()

        tr_idx_set = np.nonzero(s_sp == 0)[0]
        oof_pw = np.zeros_like(s_yw[s_sp == 0])
        oof_pp = np.zeros_like(s_yp[s_sp == 0])
        for f_id in range(5):
            m_tr = (s_sp == 0) & (s_fd != f_id)
            m_va = (s_sp == 0) & (s_fd == f_id)
            net_f, im_f, isd_f = _fit_one(m_tr, epochs=110)
            pw_v, pp_v = _eval_one(net_f, im_f, isd_f, m_va)
            loc = s_fd[tr_idx_set] == f_id
            oof_pw[loc] = pw_v
            oof_pp[loc] = pp_v

        full_net, im_full, isd_full = _fit_one(s_sp == 0, epochs=120)
        pw25, pp25 = _eval_one(full_net, im_full, isd_full, s_sp == 1)
        pw26, pp26 = _eval_one(full_net, im_full, isd_full, s_sp == 2)

        def _pod_brier(pp_arr: np.ndarray, sp_val: int) -> float:
            m = s_mask[s_sp == sp_val] > 0.5
            return _brier(s_yp[s_sp == sp_val][m], pp_arr[m])

        metrics = {
            "cv_win_ll": round(
                _multiclass_race_win_logloss(oof_pw, s_yw[s_sp == 0], s_mask[s_sp == 0]), 4
            ),
            "cv_pod_brier": round(_pod_brier(oof_pp, 0), 5),
            "h25_win_ll": round(
                _multiclass_race_win_logloss(pw25, s_yw[s_sp == 1], s_mask[s_sp == 1]), 4
            ),
            "h25_pod_brier": round(_pod_brier(pp25, 1), 5),
            "h26_win_ll": round(
                _multiclass_race_win_logloss(pw26, s_yw[s_sp == 2], s_mask[s_sp == 2]), 4
            ),
            "h26_pod_brier": round(_pod_brier(pp26, 2), 5),
        }
        sd_dict = {k: v.detach().cpu().numpy() for k, v in full_net.state_dict().items()}
        export_dict = {
            "in_mean": im_full,
            "in_std": isd_full,
            "in_proj_w": sd_dict["in_proj.weight"],
            "in_proj_b": sd_dict["in_proj.bias"],
            "b1_ln1_w": sd_dict["b1.ln1.weight"],
            "b1_ln1_b": sd_dict["b1.ln1.bias"],
            "b1_qkv_w": sd_dict["b1.qkv.weight"],
            "b1_qkv_b": sd_dict["b1.qkv.bias"],
            "b1_o_w": sd_dict["b1.o_proj.weight"],
            "b1_o_b": sd_dict["b1.o_proj.bias"],
            "b1_ln2_w": sd_dict["b1.ln2.weight"],
            "b1_ln2_b": sd_dict["b1.ln2.bias"],
            "b1_ff1_w": sd_dict["b1.ff1.weight"],
            "b1_ff1_b": sd_dict["b1.ff1.bias"],
            "b1_ff2_w": sd_dict["b1.ff2.weight"],
            "b1_ff2_b": sd_dict["b1.ff2.bias"],
            "b2_ln1_w": sd_dict["b2.ln1.weight"],
            "b2_ln1_b": sd_dict["b2.ln1.bias"],
            "b2_qkv_w": sd_dict["b2.qkv.weight"],
            "b2_qkv_b": sd_dict["b2.qkv.bias"],
            "b2_o_w": sd_dict["b2.o_proj.weight"],
            "b2_o_b": sd_dict["b2.o_proj.bias"],
            "b2_ln2_w": sd_dict["b2.ln2.weight"],
            "b2_ln2_b": sd_dict["b2.ln2.bias"],
            "b2_ff1_w": sd_dict["b2.ff1.weight"],
            "b2_ff1_b": sd_dict["b2.ff1.bias"],
            "b2_ff2_w": sd_dict["b2.ff2.weight"],
            "b2_ff2_b": sd_dict["b2.ff2.bias"],
            "head_w": sd_dict["head.weight"],
            "head_b": sd_dict["head.bias"],
        }
        return metrics, export_dict

    sim_base_metrics = {
        "cv_win_ll": round(
            _multiclass_race_win_logloss(
                s_sim[s_sp == 0, :, 0], s_yw[s_sp == 0], s_mask[s_sp == 0]
            ),
            4,
        ),
        "cv_pod_brier": round(
            _brier(
                s_yp[s_sp == 0][s_mask[s_sp == 0] > 0.5],
                s_sim[s_sp == 0, :, 1][s_mask[s_sp == 0] > 0.5],
            ),
            5,
        ),
        "h25_win_ll": round(
            _multiclass_race_win_logloss(
                s_sim[s_sp == 1, :, 0], s_yw[s_sp == 1], s_mask[s_sp == 1]
            ),
            4,
        ),
        "h25_pod_brier": round(
            _brier(
                s_yp[s_sp == 1][s_mask[s_sp == 1] > 0.5],
                s_sim[s_sp == 1, :, 1][s_mask[s_sp == 1] > 0.5],
            ),
            5,
        ),
        "h26_win_ll": round(
            _multiclass_race_win_logloss(
                s_sim[s_sp == 2, :, 0], s_yw[s_sp == 2], s_mask[s_sp == 2]
            ),
            4,
        ),
        "h26_pod_brier": round(
            _brier(
                s_yp[s_sp == 2][s_mask[s_sp == 2] > 0.5],
                s_sim[s_sp == 2, :, 1][s_mask[s_sp == 2] > 0.5],
            ),
            5,
        ),
    }
    standalone_m, _ = _run_set_model(stacked=False)
    stacked_m, stacked_weights = _run_set_model(stacked=True)
    promote_stacked = (
        stacked_m["cv_win_ll"] < sim_base_metrics["cv_win_ll"]
        and stacked_m["cv_pod_brier"] < sim_base_metrics["cv_pod_brier"]
        and stacked_m["h25_win_ll"] < sim_base_metrics["h25_win_ll"]
        and stacked_m["h25_pod_brier"] < sim_base_metrics["h25_pod_brier"]
        and stacked_m["h26_win_ll"] < sim_base_metrics["h26_win_ll"]
        and stacked_m["h26_pod_brier"] < sim_base_metrics["h26_pod_brier"]
    )
    if promote_stacked:
        out_weights.parent.mkdir(parents=True, exist_ok=True)
        savez_fn = cast("Any", np.savez)
        savez_fn(out_weights, **stacked_weights)
        print(f"Promoted & saved Stacked Set-Transformer weights -> {out_weights}", flush=True)

    print(f"\n[Set-Transformer] Sim20_Only={sim_base_metrics}", flush=True)
    print(f"  Standalone_Set={standalone_m}", flush=True)
    print(f"  Stacked_Set={stacked_m} (promoted={promote_stacked})", flush=True)

    # =========================================================================
    # (c) Neural Marked-Hawkes vs Parametric SC-HAWKES v2
    # =========================================================================
    class NeuralHawkes(nn.Module):  # type: ignore[misc]
        def __init__(self) -> None:
            super().__init__()
            self.gru = nn.GRU(9, 24, batch_first=True)
            self.head = nn.Linear(24, 1)

        def forward(self, x: Any) -> Any:  # noqa: ANN401 # dynamic torch tensor
            h, _ = self.gru(x)
            return torch.sigmoid(self.head(h).squeeze(-1))

    sc_x = data["sc_x"]
    sc_y = data["sc_y"]
    sc_mk = data["sc_mask"]
    sc_hp = data["sc_hawkes_p"]
    sc_sp = data["sc_split"]
    sc_fd = data["sc_fold"]

    def _fit_sc(tr_m: np.ndarray) -> tuple[Any, np.ndarray, np.ndarray]:
        vr = sc_x[tr_m][sc_mk[tr_m] > 0.5]
        xm = np.mean(vr, axis=0, dtype=np.float32)
        xs = np.maximum(np.std(vr, axis=0, dtype=np.float32), 1e-4)
        net = NeuralHawkes().to(device)
        opt = torch.optim.AdamW(net.parameters(), lr=2e-3, weight_decay=2e-2)
        xt = torch.tensor((sc_x[tr_m] - xm) / xs, device=device)
        yt = torch.tensor(sc_y[tr_m], device=device)
        mt = torch.tensor(sc_mk[tr_m], device=device)
        net.train()
        for _ in range(120):
            opt.zero_grad()
            pr = torch.clamp(net(xt), 1e-5, 1.0 - 1e-5)
            bce = -(yt * torch.log(pr) + (1.0 - yt) * torch.log(1.0 - pr))
            loss = torch.sum(bce * mt) / torch.sum(mt)
            loss.backward()
            opt.step()
        net.eval()
        return net, xm, xs

    def _eval_sc(net: Any, xm: np.ndarray, xs: np.ndarray, ev_m: np.ndarray) -> np.ndarray:  # noqa: ANN401 # dynamic torch module
        with torch.no_grad():
            xt = torch.tensor((sc_x[ev_m] - xm) / xs, device=device)
            return net(xt).cpu().numpy()

    oof_sc = np.zeros_like(sc_y[sc_sp == 0])
    sc_tr_idx = np.nonzero(sc_sp == 0)[0]
    for f_id in range(5):
        m_tr = (sc_sp == 0) & (sc_fd != f_id)
        m_va = (sc_sp == 0) & (sc_fd == f_id)
        if not np.any(m_va):
            continue
        nf, xm_f, xs_f = _fit_sc(m_tr)
        oof_sc[sc_fd[sc_tr_idx] == f_id] = _eval_sc(nf, xm_f, xs_f, m_va)
    full_sc, xm_full, xs_full = _fit_sc(sc_sp == 0)
    sc_p25 = _eval_sc(full_sc, xm_full, xs_full, sc_sp == 1)
    sc_p26 = _eval_sc(full_sc, xm_full, xs_full, sc_sp == 2)

    def _sc_ll(y_arr: np.ndarray, p_arr: np.ndarray, m_arr: np.ndarray) -> float:
        m = m_arr > 0.5
        return round(_binary_logloss(y_arr[m], p_arr[m]), 5)

    nh_report = {
        "cv_hawkes_v2_ll": _sc_ll(sc_y[sc_sp == 0], sc_hp[sc_sp == 0], sc_mk[sc_sp == 0]),
        "cv_neural_ll": _sc_ll(sc_y[sc_sp == 0], oof_sc, sc_mk[sc_sp == 0]),
        "h25_hawkes_v2_ll": _sc_ll(sc_y[sc_sp == 1], sc_hp[sc_sp == 1], sc_mk[sc_sp == 1]),
        "h25_neural_ll": _sc_ll(sc_y[sc_sp == 1], sc_p25, sc_mk[sc_sp == 1]),
        "h26_hawkes_v2_ll": _sc_ll(sc_y[sc_sp == 2], sc_hp[sc_sp == 2], sc_mk[sc_sp == 2]),
        "h26_neural_ll": _sc_ll(sc_y[sc_sp == 2], sc_p26, sc_mk[sc_sp == 2]),
    }
    print(f"\n[Neural Marked-Hawkes] {nh_report}", flush=True)

    report: dict[str, object] = {
        "schema_version": "1.0.0",
        "device": dev_name,
        "ml7_v2": ml7_report,
        "set_transformer": {
            "sim20_only": sim_base_metrics,
            "standalone_set": standalone_m,
            "stacked_sim20_set": stacked_m,
            "promoted": promote_stacked,
        },
        "neural_hawkes": nh_report,
    }
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\nSaved neural research report -> {out_json}", flush=True)
    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="ROCm-GPU / CPU neural research benchmark.")
    parser.add_argument("--export-datasets", action="store_true")
    parser.add_argument("--train-gpu", action="store_true")
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--npz", type=Path, default=DEFAULT_NPZ_PATH)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT_PATH)
    parser.add_argument("--set-weights", type=Path, default=DEFAULT_SET_WEIGHTS)
    args = parser.parse_args(argv)

    if args.export_datasets:
        export_neural_datasets(data_dir=args.data_dir, out_npz=args.npz)
    if args.train_gpu:
        run_gpu_training(npz_path=args.npz, out_json=args.out, out_weights=args.set_weights)
    if not args.export_datasets and not args.train_gpu:
        parser.print_help()
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
