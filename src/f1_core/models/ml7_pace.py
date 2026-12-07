"""ML-7 v3 Multi-Horizon Sequence Pace Forecaster (RX 6800 XT GPU Train + Pure-NumPy Inference).

Models clean same-stint residual pace over horizons h in {1, 3, 5, 10} simultaneously relative
to the causal Kalman baseline (M1-v2), optimized directly against exact analytical Gaussian CRPS.
Exports compact float32 weights to `outputs/ml7_pace_weights.npz` so runtime inference inside
`StrategyEngine` and `build_sim_grid_at_lap` runs in pure NumPy (<0.2ms per grid) with zero
PyTorch runtime dependency.
"""

from __future__ import annotations

import argparse
import importlib
import json
import math
import sys
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, cast

import numpy as np
from scipy.special import erf
from scipy.stats import norm
from sklearn.model_selection import GroupKFold

from f1_core.core.types import LapRecord
from f1_core.ingest.loader import load_race
from f1_core.ingest.manifest import discover_cached_races, discover_expanded_train_specs
from f1_core.models.pace_bayes import PriorParams, fit_priors
from f1_core.models.pace_hybrid import CausalFeatureStream

DEFAULT_DATA_DIR = Path(__file__).resolve().parents[3] / "data"
DEFAULT_NPZ_PATH = Path(__file__).resolve().parents[3] / "outputs" / "ml7_v3_datasets.npz"
DEFAULT_WEIGHTS_PATH = Path(__file__).resolve().parents[3] / "outputs" / "ml7_pace_weights.npz"
DEFAULT_REPORT_PATH = Path(__file__).resolve().parents[3] / "outputs" / "eval_ml7_v3.json"

SEQ_LEN = 12
SEQ_FEAT_DIM = 13
CTX_FEAT_DIM = 12
ML7_HORIZONS: tuple[int, ...] = (1, 3, 5, 10)


def _crps_gaussian_np(y: np.ndarray, mu: np.ndarray, sigma: np.ndarray) -> float:
    s = np.maximum(sigma, 1e-4)
    z = (y - mu) / s
    crps = s * (z * (2.0 * norm.cdf(z) - 1.0) + 2.0 * norm.pdf(z) - 1.0 / math.sqrt(math.pi))
    return float(np.mean(crps))


def _silu_np(x: np.ndarray) -> np.ndarray:
    xc = np.clip(x, -25.0, 25.0)
    return x / (1.0 + np.exp(-xc))


def _sigmoid_np(x: np.ndarray) -> np.ndarray:
    xc = np.clip(x, -25.0, 25.0)
    return 1.0 / (1.0 + np.exp(-xc))


def _softplus_np(x: np.ndarray) -> np.ndarray:
    return np.where(x > 20.0, x, np.log1p(np.exp(np.clip(x, -25.0, 20.0))))


def _gelu_np(x: np.ndarray) -> np.ndarray:
    return 0.5 * x * (1.0 + erf(x / math.sqrt(2.0)))


def _layernorm_np(x: np.ndarray, w: np.ndarray, b: np.ndarray, eps: float = 1e-5) -> np.ndarray:
    mu = np.mean(x, axis=-1, keepdims=True)
    var = np.mean((x - mu) ** 2, axis=-1, keepdims=True)
    return ((x - mu) / np.sqrt(var + eps)) * w + b


@dataclass
class _StintSeqTracker:
    """Strictly causal per-car sliding stint-sequence state synchronized with stream."""

    stream: CausalFeatureStream
    recent_clean: deque[float] = field(default_factory=lambda: deque(maxlen=30))
    recent_s1: deque[float] = field(default_factory=lambda: deque(maxlen=30))
    recent_s2: deque[float] = field(default_factory=lambda: deque(maxlen=30))
    recent_s3: deque[float] = field(default_factory=lambda: deque(maxlen=30))
    hist_by_stint: dict[tuple[int, int], deque[np.ndarray]] = field(default_factory=dict)

    @classmethod
    def for_race(cls, priors: PriorParams, circuit: str, total_laps: int) -> _StintSeqTracker:
        stream = CausalFeatureStream(priors, pooling_mode="team_adaptive")
        stream.reset(circuit, total_laps)
        return cls(stream=stream)

    def observe(self, lp: LapRecord) -> tuple[np.ndarray, np.ndarray, float, float, float] | None:
        """Advance causal state with `lp` and emit `(seq, ctx, m1_h1, m1_h5, m1_sd5)` if ready."""
        self.stream.observe(lp)
        if not lp.is_clean or not (40.0 <= lp.lap_duration <= 180.0):
            return None

        self.recent_clean.append(lp.lap_duration)
        if lp.duration_s1 is not None and 8.0 <= lp.duration_s1 <= 75.0:
            self.recent_s1.append(lp.duration_s1)
        if lp.duration_s2 is not None and 8.0 <= lp.duration_s2 <= 75.0:
            self.recent_s2.append(lp.duration_s2)
        if lp.duration_s3 is not None and 8.0 <= lp.duration_s3 <= 75.0:
            self.recent_s3.append(lp.duration_s3)

        med_now = float(np.median(self.recent_clean))
        s1_med = float(np.median(self.recent_s1)) if self.recent_s1 else 28.0
        s2_med = float(np.median(self.recent_s2)) if self.recent_s2 else 28.0
        s3_med = float(np.median(self.recent_s3)) if self.recent_s3 else 28.0

        cu = lp.compound.upper()
        s1_rel = (
            float(np.clip((lp.duration_s1 - s1_med) / 2.0, -3.0, 3.0))
            if lp.duration_s1 is not None
            else 0.0
        )
        s2_rel = (
            float(np.clip((lp.duration_s2 - s2_med) / 2.0, -3.0, 3.0))
            if lp.duration_s2 is not None
            else 0.0
        )
        s3_rel = (
            float(np.clip((lp.duration_s3 - s3_med) / 2.0, -3.0, 3.0))
            if lp.duration_s3 is not None
            else 0.0
        )
        step = np.array(
            [
                1.0,
                float(np.clip(lp.lap_duration - med_now, -6.0, 6.0)),
                float(np.clip(lp.tyre_age / 40.0, 0.0, 1.5)),
                float(np.clip(lp.stint_lap / 40.0, 0.0, 1.5)),
                1.0 if cu == "SOFT" else 0.0,
                1.0 if cu == "MEDIUM" else 0.0,
                1.0 if cu == "HARD" else 0.0,
                1.0 if cu in ("INTERMEDIATE", "WET") else 0.0,
                s1_rel,
                s2_rel,
                s3_rel,
                float(np.clip(lp.gap_ahead_finish / 10.0, 0.0, 2.0)),
                float(np.clip(lp.track_temp / 50.0, 0.1, 1.5)),
            ],
            dtype=np.float32,
        )
        skey = (lp.driver_number, lp.stint_number)
        hist = self.hist_by_stint.get(skey)
        if hist is None:
            hist = deque(maxlen=SEQ_LEN)
            self.hist_by_stint[skey] = hist
        hist.append(step)
        if len(hist) < 2:
            return None

        b5 = self.stream.build_features(lp, 5)
        b1 = self.stream.build_features(lp, 1)
        if b5 is None or b1 is None:
            return None
        fv, m1_mean5, m1_sd5 = b5
        _, m1_mean1, _ = b1

        arr_seq = np.zeros((SEQ_LEN, SEQ_FEAT_DIM), dtype=np.float32)
        arr_seq[SEQ_LEN - len(hist) :] = np.stack(list(hist), axis=0)

        ctx = np.array(
            [
                float(fv[0]),  # m1_slope_mean
                float(fv[1]),  # m1_slope_std
                float(m1_sd5),
                float(fv[3]),  # last_resid_1
                float(fv[5]),  # ewma_resid_3
                float(fv[11]),  # field_pace_trend
                float(fv[12]),  # field_clean_resid
                float(m1_mean5 - med_now),
                float(fv[15]),  # lap_fraction
                float(fv[18]),  # rainfall
                float(fv[22]),  # gap_ahead_delta
                float(np.clip(lp.stint_lap / 35.0, 0.0, 1.5)),
            ],
            dtype=np.float32,
        )
        return arr_seq, ctx, float(m1_mean1), float(m1_mean5), float(m1_sd5)


class ML7PaceBundle:
    """Pure-NumPy multi-horizon ensemble inference engine for promoted ML-7 v3/v4 weights."""

    def __init__(self, weights_dict: dict[str, np.ndarray]) -> None:
        self.n_models = int(weights_dict["n_models"].item())
        self.ctx_mean = weights_dict["ctx_mean"].astype(np.float32)
        self.ctx_std = np.maximum(weights_dict["ctx_std"].astype(np.float32), 1e-4)
        self.w = dict(weights_dict)
        if "model_weights" in self.w:
            mw = np.asarray(self.w["model_weights"], dtype=np.float32)
            mw_sum = float(np.sum(mw))
            self.model_weights = (
                mw / mw_sum
                if mw_sum > 1e-9
                else np.full(self.n_models, 1.0 / max(self.n_models, 1), dtype=np.float32)
            )
        else:
            self.model_weights = np.full(
                self.n_models, 1.0 / max(self.n_models, 1), dtype=np.float32
            )

    @classmethod
    def load(cls, path: Path = DEFAULT_WEIGHTS_PATH) -> ML7PaceBundle | None:
        if not path.is_file():
            return None
        with np.load(path, allow_pickle=False) as data:
            return cls({k: np.array(data[k]) for k in data.files})

    def _causal_conv1d(
        self, x: np.ndarray, w: np.ndarray, b: np.ndarray, dilation: int
    ) -> np.ndarray:
        """Apply causal left-padded Conv1D over x: (B, T, C_in) -> (B, T, C_out)."""
        # w shape in PyTorch: (C_out, C_in, K=3)
        k = w.shape[2]
        pad = (k - 1) * dilation
        bsz, seq_t, c_in = x.shape
        x_pad = np.zeros((bsz, seq_t + pad, c_in), dtype=np.float32)
        x_pad[:, pad:, :] = x
        # Assemble shifted slices and apply batched linear transform
        out = np.broadcast_to(b[None, None, :], (bsz, seq_t, w.shape[0])).copy()
        for tap in range(k):
            start = pad - (k - 1 - tap) * dilation
            sl = x_pad[:, start : start + seq_t, :]  # (B, T, C_in)
            out += np.einsum("btc,oc->bto", sl, w[:, :, tap])
        return out

    def _gru_layer(
        self,
        x: np.ndarray,
        w_ih: np.ndarray,
        w_hh: np.ndarray,
        b_ih: np.ndarray,
        b_hh: np.ndarray,
    ) -> np.ndarray:
        """Exact PyTorch nn.GRU single-layer forward pass in NumPy."""
        bsz, seq_t, _ = x.shape
        hid = w_hh.shape[1]
        h = np.zeros((bsz, hid), dtype=np.float32)
        hs = np.empty((bsz, seq_t, hid), dtype=np.float32)
        x_proj = np.einsum("bti,gi->btg", x, w_ih) + b_ih[None, None, :]
        for t in range(seq_t):
            h_proj = h @ w_hh.T + b_hh[None, :]
            xr, xz, xn = np.split(x_proj[:, t, :], 3, axis=-1)
            hr, hz, hn = np.split(h_proj, 3, axis=-1)
            r = _sigmoid_np(xr + hr)
            z = _sigmoid_np(xz + hz)
            n = np.tanh(xn + r * hn)
            h = (1.0 - z) * n + z * h
            hs[:, t, :] = h
        return hs

    def _predict_single_gru(
        self, idx: int, seq_x: np.ndarray, ctx: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        p = f"m{idx}_"
        c1 = _silu_np(
            self._causal_conv1d(seq_x, self.w[f"{p}c1_w"], self.w[f"{p}c1_b"], dilation=1)
        )
        c2 = _silu_np(
            self._causal_conv1d(seq_x, self.w[f"{p}c2_w"], self.w[f"{p}c2_b"], dilation=2)
        )
        z = np.concatenate([c1, c2], axis=-1)
        res = z @ self.w[f"{p}proj_w"].T + self.w[f"{p}proj_b"]
        z_in = _layernorm_np(res, self.w[f"{p}ln_w"], self.w[f"{p}ln_b"])

        g1 = self._gru_layer(
            z_in,
            self.w[f"{p}g1_wih"],
            self.w[f"{p}g1_whh"],
            self.w[f"{p}g1_bih"],
            self.w[f"{p}g1_bhh"],
        )
        g2 = self._gru_layer(
            g1,
            self.w[f"{p}g2_wih"],
            self.w[f"{p}g2_whh"],
            self.w[f"{p}g2_bih"],
            self.w[f"{p}g2_bhh"],
        )
        last_h = g2[:, -1, :]
        valid = seq_x[:, :, 0:1]
        denom = np.maximum(np.sum(valid, axis=1), 1.0)
        mean_h = np.sum(g2 * valid, axis=1) / denom

        ctx_norm = (ctx - self.ctx_mean) / self.ctx_std
        feat = np.concatenate([last_h, mean_h, ctx_norm], axis=-1)
        h1 = _silu_np(feat @ self.w[f"{p}fc1_w"].T + self.w[f"{p}fc1_b"])
        h2 = _silu_np(h1 @ self.w[f"{p}fc2_w"].T + self.w[f"{p}fc2_b"]) + h1
        out = h2 @ self.w[f"{p}head_w"].T + self.w[f"{p}head_b"]
        mu = out[:, 0:4]
        sigma = _softplus_np(out[:, 4:8]) + 0.12
        return mu, sigma

    def _predict_single_transformer(
        self, idx: int, seq_x: np.ndarray, ctx: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        p = f"m{idx}_"
        h = seq_x @ self.w[f"{p}in_w"].T + self.w[f"{p}in_b"] + self.w[f"{p}pos"]
        bsz, seq_t, d_m = h.shape
        n_heads = 4
        d_h = d_m // n_heads
        causal_mask = np.triu(np.full((1, 1, seq_t, seq_t), -1e9, dtype=np.float32), k=1)

        n_layers = int(self.w[f"{p}n_layers"].item()) if f"{p}n_layers" in self.w else 2
        for l_idx in range(n_layers):
            lp = f"{p}l{l_idx}_"
            hn = _layernorm_np(h, self.w[f"{lp}ln1_w"], self.w[f"{lp}ln1_b"])
            qkv = hn @ self.w[f"{lp}qkv_w"].T + self.w[f"{lp}qkv_b"]
            q, k, v = qkv[..., :d_m], qkv[..., d_m : 2 * d_m], qkv[..., 2 * d_m :]
            qh = np.transpose(q.reshape(bsz, seq_t, n_heads, d_h), (0, 2, 1, 3))
            kh = np.transpose(k.reshape(bsz, seq_t, n_heads, d_h), (0, 2, 1, 3))
            vh = np.transpose(v.reshape(bsz, seq_t, n_heads, d_h), (0, 2, 1, 3))
            scores = (qh @ np.swapaxes(kh, -1, -2)) / math.sqrt(float(d_h)) + causal_mask
            scores -= np.max(scores, axis=-1, keepdims=True)
            ex = np.exp(scores)
            attn_w = ex / np.maximum(np.sum(ex, axis=-1, keepdims=True), 1e-12)
            ctx_a = np.transpose(attn_w @ vh, (0, 2, 1, 3)).reshape(bsz, seq_t, d_m)
            attn_out = ctx_a @ self.w[f"{lp}out_w"].T + self.w[f"{lp}out_b"]
            h = h + attn_out
            hn2 = _layernorm_np(h, self.w[f"{lp}ln2_w"], self.w[f"{lp}ln2_b"])
            ff1 = _gelu_np(hn2 @ self.w[f"{lp}f1_w"].T + self.w[f"{lp}f1_b"])
            ff2 = ff1 @ self.w[f"{lp}f2_w"].T + self.w[f"{lp}f2_b"]
            h = h + ff2

        valid = seq_x[:, :, 0:1]
        denom = np.maximum(np.sum(valid, axis=1), 1.0)
        mean_h = np.sum(h * valid, axis=1) / denom
        ctx_norm = (ctx - self.ctx_mean) / self.ctx_std
        feat = np.concatenate([h[:, -1, :], mean_h, ctx_norm], axis=-1)
        fc1 = _silu_np(feat @ self.w[f"{p}fc0_w"].T + self.w[f"{p}fc0_b"])
        out = fc1 @ self.w[f"{p}fc3_w"].T + self.w[f"{p}fc3_b"]
        mu = out[:, 0:4]
        sigma = _softplus_np(out[:, 4:8]) + 0.12
        return mu, sigma

    def _predict_single(
        self, idx: int, seq_x: np.ndarray, ctx: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        arch_key = f"m{idx}_is_tr"
        is_tr = int(self.w[arch_key].item()) == 1 if arch_key in self.w else False
        if is_tr:
            return self._predict_single_transformer(idx, seq_x, ctx)
        return self._predict_single_gru(idx, seq_x, ctx)

    def predict_batch(self, seq_x: np.ndarray, ctx: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Return `(mu, sigma)` arrays of shape `(N, 4)` for horizons `(1, 3, 5, 10)`."""
        if len(seq_x) == 0:
            return np.zeros((0, 4), dtype=np.float32), np.ones((0, 4), dtype=np.float32)
        mus: list[np.ndarray] = []
        vars_list: list[np.ndarray] = []
        for idx in range(self.n_models):
            m_i, s_i = self._predict_single(idx, seq_x, ctx)
            mus.append(m_i)
            vars_list.append(s_i * s_i)
        w = self.model_weights[:, None, None]
        mu_stack = np.stack(mus, axis=0)
        var_stack = np.stack(vars_list, axis=0)
        mu_ens = np.sum(w * mu_stack, axis=0)
        # Mixture variance: E[sigma^2 + mu^2] - (E[mu])^2
        var_ens = np.sum(w * (var_stack + mu_stack * mu_stack), axis=0) - mu_ens * mu_ens
        return mu_ens, np.sqrt(np.maximum(var_ens, 0.0144))

    def predict_one(self, seq_x: np.ndarray, ctx: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        mu, sig = self.predict_batch(seq_x[None, ...], ctx[None, ...])
        return mu[0], sig[0]


def export_ml7_v3_datasets(
    *,
    data_dir: Path = DEFAULT_DATA_DIR,
    out_npz: Path = DEFAULT_NPZ_PATH,
) -> Path:
    """Export expanded <=2024 CV + 2025/2026 multi-horizon sequence dataset."""
    exp_specs = discover_expanded_train_specs(data_dir, min_year=2018, max_year=2024)
    all_specs = discover_cached_races(data_dir, require_pits=True)
    tr_races = [load_race(s, data_dir) for s in exp_specs]
    h25_races = [load_race(s, data_dir) for s in all_specs if s.split == "holdout_2025"]
    h26_races = [load_race(s, data_dir) for s in all_specs if s.split == "reg_shift_2026"]

    full_priors = fit_priors(tr_races)

    # Deterministic 5-fold race-grouped splits across all 142 <=2024 races
    gkf = GroupKFold(n_splits=5)
    tr_labels = np.array([f"{r.spec.year}_{r.spec.circuit}" for r in tr_races])
    fold_by_sk: dict[int, int] = {}
    for f_id, (_, va_i) in enumerate(
        gkf.split(np.zeros(len(tr_races)), np.zeros(len(tr_races)), tr_labels)
    ):
        for idx in va_i:
            fold_by_sk[tr_races[idx].spec.session_key] = f_id

    seq_list: list[np.ndarray] = []
    ctx_list: list[np.ndarray] = []
    y_list: list[np.ndarray] = []
    ymask_list: list[np.ndarray] = []
    m1sd5_list: list[float] = []
    split_list: list[int] = []
    fold_list: list[int] = []
    year_list: list[int] = []

    for sp_id, group in ((0, tr_races), (1, h25_races), (2, h26_races)):
        for race in group:
            tracker = _StintSeqTracker.for_race(full_priors, race.circuit, race.total_laps)
            by_dl = {(lp.driver_number, lp.lap_number): lp for lp in race.laps}
            f_id = fold_by_sk.get(race.spec.session_key, -1) if sp_id == 0 else -1

            for lp in sorted(race.laps, key=lambda x: (x.finish_ts, x.driver_number)):
                obs = tracker.observe(lp)
                if obs is None:
                    continue
                arr_seq, ctx, _, _, m1_sd5 = obs
                y_vec = np.zeros(4, dtype=np.float32)
                ym_vec = np.zeros(4, dtype=np.float32)

                for h_idx, h in enumerate(ML7_HORIZONS):
                    fut = by_dl.get((lp.driver_number, lp.lap_number + h))
                    if fut is None or not fut.is_clean or fut.stint_number != lp.stint_number:
                        continue
                    if any(
                        (mid := by_dl.get((lp.driver_number, lp.lap_number + k))) is not None
                        and mid.is_neutralized
                        for k in range(1, h + 1)
                    ):
                        continue
                    b_h = tracker.stream.build_features(lp, h)
                    if b_h is None:
                        continue
                    _, m1_h, _ = b_h
                    y_vec[h_idx] = float(np.clip(fut.lap_duration - m1_h, -4.5, 4.5))
                    ym_vec[h_idx] = 1.0

                # Require at least h=5 target (for exact CRPS parity) OR >=2 horizons present
                if ym_vec[2] < 0.5 and float(np.sum(ym_vec)) < 2.0:
                    continue

                seq_list.append(arr_seq)
                ctx_list.append(ctx)
                y_list.append(y_vec)
                ymask_list.append(ym_vec)
                m1sd5_list.append(m1_sd5)
                split_list.append(sp_id)
                fold_list.append(f_id)
                year_list.append(race.spec.year)

    out_npz.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out_npz,
        seq_x=np.stack(seq_list),
        ctx=np.stack(ctx_list),
        y=np.stack(y_list),
        ymask=np.stack(ymask_list),
        m1_sd5=np.asarray(m1sd5_list, dtype=np.float32),
        split=np.asarray(split_list, dtype=np.int32),
        fold=np.asarray(fold_list, dtype=np.int32),
        year=np.asarray(year_list, dtype=np.int32),
    )
    print(
        f"Exported ML-7 v3 dataset -> {out_npz} "
        f"(tr={sum(s == 0 for s in split_list)}, h25={sum(s == 1 for s in split_list)}, "
        f"h26={sum(s == 2 for s in split_list)})",
        flush=True,
    )
    return out_npz


def run_gpu_training_ml7_v3(
    *,
    npz_path: Path = DEFAULT_NPZ_PATH,
    out_weights: Path = DEFAULT_WEIGHTS_PATH,
    out_report: Path = DEFAULT_REPORT_PATH,
) -> dict[str, object]:
    """Train & benchmark ML-7 v3 candidates on RX 6800 XT ROCm GPU (CPU fallback)."""
    torch = importlib.import_module("torch")
    nn = importlib.import_module("torch.nn")
    f_mod = importlib.import_module("torch.nn.functional")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dev_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
    print(f"ML-7 v3 Device: {device} ({dev_name})", flush=True)

    with np.load(npz_path) as data:
        seq_x = data["seq_x"]
        ctx = data["ctx"]
        y = data["y"]
        ymask = data["ymask"]
        m1_sd5 = data["m1_sd5"]
        sp = data["split"]
        fd = data["fold"]
        yr = data["year"]

    # Analytical Gaussian CRPS + 0.15 NLL proper loss
    norm_c = 1.0 / math.sqrt(2.0)
    inv_sqrt_2pi = 1.0 / math.sqrt(2.0 * math.pi)
    inv_sqrt_pi = 1.0 / math.sqrt(math.pi)

    def crps_gaussian_torch(y_t: Any, mu_t: Any, sig_t: Any, mask_t: Any) -> Any:  # noqa: ANN401
        z = (y_t - mu_t) / sig_t
        cdf = 0.5 * (1.0 + torch.erf(z * norm_c))
        pdf = inv_sqrt_2pi * torch.exp(-0.5 * z * z)
        crps = sig_t * (z * (2.0 * cdf - 1.0) + 2.0 * pdf - inv_sqrt_pi)
        nll = 0.5 * torch.log(sig_t * sig_t) + 0.5 * z * z
        loss_el = (0.85 * crps + 0.15 * nll) * mask_t
        return torch.sum(loss_el) / torch.clamp(torch.sum(mask_t), min=1.0)

    class CausalConv1d(nn.Module):  # type: ignore[misc]
        def __init__(self, in_c: int, out_c: int, k: int, dilation: int) -> None:
            super().__init__()
            self.pad = (k - 1) * dilation
            self.conv = nn.Conv1d(in_c, out_c, kernel_size=k, dilation=dilation)

        def forward(self, x: Any) -> Any:  # noqa: ANN401
            # x: (B, T, C)
            xt = x.transpose(1, 2)
            if self.pad > 0:
                xt = f_mod.pad(xt, (self.pad, 0))
            return self.conv(xt).transpose(1, 2)

    class ML7v3MultiScaleGRU(nn.Module):  # type: ignore[misc]
        def __init__(self, hid: int = 64, conv_c: int = 32) -> None:
            super().__init__()
            self.c1 = CausalConv1d(SEQ_FEAT_DIM, conv_c, k=3, dilation=1)
            self.c2 = CausalConv1d(SEQ_FEAT_DIM, conv_c, k=3, dilation=2)
            self.proj = nn.Linear(conv_c * 2, hid)
            self.ln = nn.LayerNorm(hid)
            self.g1 = nn.GRU(hid, hid, batch_first=True)
            self.g2 = nn.GRU(hid, hid, batch_first=True)
            self.fc1 = nn.Linear(hid * 2 + CTX_FEAT_DIM, 96)
            self.fc2 = nn.Linear(96, 96)
            self.drop = nn.Dropout(0.15)
            self.head = nn.Linear(96, 8)

        def forward(self, sx: Any, c_norm: Any) -> tuple[Any, Any]:  # noqa: ANN401
            z1 = f_mod.silu(self.c1(sx))
            z2 = f_mod.silu(self.c2(sx))
            z = self.ln(self.proj(torch.cat([z1, z2], dim=-1)))
            g1_out, _ = self.g1(z)
            g2_out, _ = self.g2(g1_out)
            last_h = g2_out[:, -1, :]
            valid = sx[:, :, 0:1]
            mean_h = torch.sum(g2_out * valid, dim=1) / torch.clamp(
                torch.sum(valid, dim=1), min=1.0
            )
            feat = torch.cat([last_h, mean_h, c_norm], dim=-1)
            h1 = self.drop(f_mod.silu(self.fc1(feat)))
            h2 = self.drop(f_mod.silu(self.fc2(h1))) + h1
            out = self.head(h2)
            mu = out[:, 0:4]
            sigma = f_mod.softplus(out[:, 4:8]) + 0.12
            return mu, sigma

    class ML7v3Transformer(nn.Module):  # type: ignore[misc]
        def __init__(self, d_model: int = 64, n_heads: int = 4) -> None:
            super().__init__()
            self.in_proj = nn.Linear(SEQ_FEAT_DIM, d_model)
            self.pos = nn.Parameter(torch.zeros(1, SEQ_LEN, d_model))
            enc_layer = nn.TransformerEncoderLayer(
                d_model=d_model,
                nhead=n_heads,
                dim_feedforward=128,
                dropout=0.15,
                activation="gelu",
                batch_first=True,
                norm_first=True,
            )
            self.enc = nn.TransformerEncoder(enc_layer, num_layers=2)
            self.fc = nn.Sequential(
                nn.Linear(d_model * 2 + CTX_FEAT_DIM, 96),
                nn.SiLU(),
                nn.Dropout(0.15),
                nn.Linear(96, 8),
            )

        def forward(self, sx: Any, c_norm: Any) -> tuple[Any, Any]:  # noqa: ANN401
            h = self.in_proj(sx) + self.pos
            c_mask = torch.triu(
                torch.full((SEQ_LEN, SEQ_LEN), float("-inf"), device=sx.device), diagonal=1
            )
            z = self.enc(h, mask=c_mask)
            valid = sx[:, :, 0:1]
            mean_h = torch.sum(z * valid, dim=1) / torch.clamp(torch.sum(valid, dim=1), min=1.0)
            out = self.fc(torch.cat([z[:, -1, :], mean_h, c_norm], dim=-1))
            return out[:, 0:4], f_mod.softplus(out[:, 4:8]) + 0.12

    def _fit_one(
        arch: str,
        tr_mask: np.ndarray,
        seed: int = 42,
        epochs: int = 24,
    ) -> tuple[Any, np.ndarray, np.ndarray]:
        torch.manual_seed(seed)
        c_mu = np.mean(ctx[tr_mask], axis=0, keepdims=True)
        c_sd = np.maximum(np.std(ctx[tr_mask], axis=0, keepdims=True), 1e-4)
        model: Any = (
            ML7v3Transformer().to(device)
            if arch == "Transformer"
            else ML7v3MultiScaleGRU().to(device)
        )
        opt = torch.optim.AdamW(model.parameters(), lr=2.5e-3, weight_decay=2e-3)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-4)

        ds = torch.utils.data.TensorDataset(
            torch.tensor(seq_x[tr_mask], device=device),
            torch.tensor((ctx[tr_mask] - c_mu) / c_sd, device=device),
            torch.tensor(y[tr_mask], device=device),
            torch.tensor(ymask[tr_mask], device=device),
        )
        dl = torch.utils.data.DataLoader(ds, batch_size=1024, shuffle=True)
        model.train()
        for _ in range(epochs):
            for bx, bc, by, bm in dl:
                opt.zero_grad()
                pmu, psig = model(bx, bc)
                loss = crps_gaussian_torch(by, pmu, psig, bm)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                opt.step()
            sched.step()
        model.eval()
        return model, c_mu, c_sd

    def _eval_one(
        model: Any,  # noqa: ANN401
        c_mu: np.ndarray,
        c_sd: np.ndarray,
        ev_mask: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        with torch.no_grad():
            bx = torch.tensor(seq_x[ev_mask], device=device)
            bc = torch.tensor((ctx[ev_mask] - c_mu) / c_sd, device=device)
            pmu_parts: list[np.ndarray] = []
            psd_parts: list[np.ndarray] = []
            for start in range(0, len(bx), 4096):
                mu_p, sd_p = model(bx[start : start + 4096], bc[start : start + 4096])
                pmu_parts.append(mu_p.cpu().numpy())
                psd_parts.append(sd_p.cpu().numpy())
            return np.vstack(pmu_parts), np.vstack(psd_parts)

    def _score_h5(mask: np.ndarray, mu_arr: np.ndarray, sd_arr: np.ndarray) -> dict[str, float]:
        # Evaluate strictly where h=5 target is valid (ymask[:, 2] == 1.0)
        sub = ymask[mask, 2] > 0.5
        yt = y[mask, 2][sub]
        mu5 = mu_arr[:, 2][sub]
        sd5 = sd_arr[:, 2][sub]
        return {
            "crps_h5": round(_crps_gaussian_np(yt, mu5, sd5), 4),
            "mae_h5": round(float(np.mean(np.abs(yt - mu5))), 4),
        }

    # Evaluate on 2023-2024 OOF (so metrics match prior apples-to-apples CV split) + 2025 & 2026
    results: dict[str, Any] = {}
    recent_tr_mask = (sp == 0) & (yr >= 2023)
    m_25 = sp == 1
    m_26 = sp == 2

    m1_report = {
        "cv23_24_crps_h5": round(
            _crps_gaussian_np(
                y[recent_tr_mask & (ymask[:, 2] > 0.5), 2],
                np.zeros(int(np.sum(recent_tr_mask & (ymask[:, 2] > 0.5)))),
                m1_sd5[recent_tr_mask & (ymask[:, 2] > 0.5)],
            ),
            4,
        ),
        "h25_crps_h5": round(
            _crps_gaussian_np(
                y[m_25 & (ymask[:, 2] > 0.5), 2],
                np.zeros(int(np.sum(m_25 & (ymask[:, 2] > 0.5)))),
                m1_sd5[m_25 & (ymask[:, 2] > 0.5)],
            ),
            4,
        ),
        "h26_crps_h5": round(
            _crps_gaussian_np(
                y[m_26 & (ymask[:, 2] > 0.5), 2],
                np.zeros(int(np.sum(m_26 & (ymask[:, 2] > 0.5)))),
                m1_sd5[m_26 & (ymask[:, 2] > 0.5)],
            ),
            4,
        ),
    }

    oof_preds: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    hold_preds: dict[str, dict[str, list[np.ndarray]]] = {}
    trained_full_models: dict[str, list[Any]] = {}
    cm_full_saved = np.zeros((1, CTX_FEAT_DIM), dtype=np.float32)
    cs_full_saved = np.ones((1, CTX_FEAT_DIM), dtype=np.float32)

    for arch in ("MultiScaleGRU", "Transformer"):
        oof_mu = np.zeros_like(y[sp == 0])
        oof_sd = np.ones_like(y[sp == 0])
        tr_indices = np.nonzero(sp == 0)[0]
        for f_id in range(5):
            m_tr = (sp == 0) & (fd != f_id)
            m_va = (sp == 0) & (fd == f_id)
            net_f, cm_f, cs_f = _fit_one(arch, m_tr, seed=42 + f_id, epochs=18)
            mu_v, sd_v = _eval_one(net_f, cm_f, cs_f, m_va)
            loc = fd[tr_indices] == f_id
            oof_mu[loc] = mu_v
            oof_sd[loc] = sd_v
        oof_preds[arch] = (oof_mu, oof_sd)
        rec_loc = yr[tr_indices] >= 2023
        sc_cv_all = _score_h5(sp == 0, oof_mu, oof_sd)
        sub_rec = rec_loc & (ymask[sp == 0, 2] > 0.5)
        crps_2324 = round(
            _crps_gaussian_np(y[sp == 0, 2][sub_rec], oof_mu[sub_rec, 2], oof_sd[sub_rec, 2]),
            4,
        )

        # Fit full <=2024 ensemble: 3-seed MultiScaleGRU + 5-seed Transformer
        seeds = (42, 77, 123) if arch == "MultiScaleGRU" else (42, 77, 123, 256, 512)
        mu25_l, var25_l, mu26_l, var26_l = [], [], [], []
        full_models: list[Any] = []
        cm_full = np.zeros((1, CTX_FEAT_DIM), dtype=np.float32)
        cs_full = np.ones((1, CTX_FEAT_DIM), dtype=np.float32)
        for s_v in seeds:
            net_s, cm_full, cs_full = _fit_one(arch, sp == 0, seed=s_v, epochs=24)
            full_models.append(net_s)
            m25_s, sd25_s = _eval_one(net_s, cm_full, cs_full, m_25)
            m26_s, sd26_s = _eval_one(net_s, cm_full, cs_full, m_26)
            mu25_l.append(m25_s)
            var25_l.append(sd25_s * sd25_s)
            mu26_l.append(m26_s)
            var26_l.append(sd26_s * sd26_s)
        cm_full_saved = cm_full
        cs_full_saved = cs_full
        trained_full_models[arch] = full_models
        mu25_e = np.mean(mu25_l, axis=0)
        sd25_e = np.sqrt(np.mean(var25_l, axis=0) + np.var(mu25_l, axis=0))
        mu26_e = np.mean(mu26_l, axis=0)
        sd26_e = np.sqrt(np.mean(var26_l, axis=0) + np.var(mu26_l, axis=0))
        hold_preds[arch] = {"mu25": mu25_l, "var25": var25_l, "mu26": mu26_l, "var26": var26_l}
        sc_25 = _score_h5(m_25, mu25_e, sd25_e)
        sc_26 = _score_h5(m_26, mu26_e, sd26_e)

        results[arch] = {
            "cv_all_142_crps_h5": sc_cv_all["crps_h5"],
            "cv_all_142_mae_h5": sc_cv_all["mae_h5"],
            "cv23_24_crps_h5": crps_2324,
            "h25_crps_h5": sc_25["crps_h5"],
            "h25_mae_h5": sc_25["mae_h5"],
            "h26_crps_h5": sc_26["crps_h5"],
            "h26_mae_h5": sc_26["mae_h5"],
        }
        print(f"  [{arch}] -> {results[arch]}", flush=True)

    # Select optimal Transformer vs MultiScaleGRU ensemble blend strictly on <=2024 OOF CRPS@5
    gru_mu_oof, gru_sd_oof = oof_preds["MultiScaleGRU"]
    tr_mu_oof, tr_sd_oof = oof_preds["Transformer"]
    best_w_tr = 1.0
    best_oof_crps = float("inf")
    oof_h5_mask = ymask[sp == 0, 2] > 0.5
    for w_tr in (0.0, 0.25, 0.5, 0.65, 0.75, 0.85, 1.0):
        mu_mix = (1.0 - w_tr) * gru_mu_oof + w_tr * tr_mu_oof
        v_mix = (
            (1.0 - w_tr) * (gru_sd_oof**2 + gru_mu_oof**2)
            + w_tr * (tr_sd_oof**2 + tr_mu_oof**2)
            - mu_mix**2
        )
        sd_mix = np.sqrt(np.maximum(v_mix, 0.0144))
        c_val = _crps_gaussian_np(
            y[sp == 0, 2][oof_h5_mask], mu_mix[oof_h5_mask, 2], sd_mix[oof_h5_mask, 2]
        )
        if c_val < best_oof_crps:
            best_oof_crps = c_val
            best_w_tr = w_tr

    mu_oof_b = (1.0 - best_w_tr) * gru_mu_oof + best_w_tr * tr_mu_oof
    sd_oof_b = np.sqrt(
        np.maximum(
            (1.0 - best_w_tr) * (gru_sd_oof**2 + gru_mu_oof**2)
            + best_w_tr * (tr_sd_oof**2 + tr_mu_oof**2)
            - mu_oof_b**2,
            0.0144,
        )
    )
    sc_b_all = _score_h5(sp == 0, mu_oof_b, sd_oof_b)

    # Export selected ensemble weights to pure NumPy
    export_members: list[tuple[str, Any, float]] = []
    gru_models = trained_full_models["MultiScaleGRU"]
    tr_models = trained_full_models["Transformer"]
    if best_w_tr < 0.999:
        per_g = (1.0 - best_w_tr) / float(len(gru_models))
        for m in gru_models:
            export_members.append(("gru", m, per_g))
    if best_w_tr > 0.001:
        per_t = best_w_tr / float(len(tr_models))
        for m in tr_models:
            export_members.append(("transformer", m, per_t))

    export_d: dict[str, np.ndarray] = {
        "n_models": np.array(len(export_members), dtype=np.int32),
        "model_weights": np.array([w for _, _, w in export_members], dtype=np.float32),
        "ctx_mean": cm_full_saved.reshape(-1).astype(np.float32),
        "ctx_std": cs_full_saved.reshape(-1).astype(np.float32),
    }
    for idx_m, (kind, mod, _) in enumerate(export_members):
        sd_m = {k: v.detach().cpu().numpy().astype(np.float32) for k, v in mod.state_dict().items()}
        p = f"m{idx_m}_"
        export_d[f"{p}is_tr"] = np.array(1 if kind == "transformer" else 0, dtype=np.int32)
        if kind == "gru":
            export_d[f"{p}c1_w"] = sd_m["c1.conv.weight"]
            export_d[f"{p}c1_b"] = sd_m["c1.conv.bias"]
            export_d[f"{p}c2_w"] = sd_m["c2.conv.weight"]
            export_d[f"{p}c2_b"] = sd_m["c2.conv.bias"]
            export_d[f"{p}proj_w"] = sd_m["proj.weight"]
            export_d[f"{p}proj_b"] = sd_m["proj.bias"]
            export_d[f"{p}ln_w"] = sd_m["ln.weight"]
            export_d[f"{p}ln_b"] = sd_m["ln.bias"]
            export_d[f"{p}g1_wih"] = sd_m["g1.weight_ih_l0"]
            export_d[f"{p}g1_whh"] = sd_m["g1.weight_hh_l0"]
            export_d[f"{p}g1_bih"] = sd_m["g1.bias_ih_l0"]
            export_d[f"{p}g1_bhh"] = sd_m["g1.bias_hh_l0"]
            export_d[f"{p}g2_wih"] = sd_m["g2.weight_ih_l0"]
            export_d[f"{p}g2_whh"] = sd_m["g2.weight_hh_l0"]
            export_d[f"{p}g2_bih"] = sd_m["g2.bias_ih_l0"]
            export_d[f"{p}g2_bhh"] = sd_m["g2.bias_hh_l0"]
            export_d[f"{p}fc1_w"] = sd_m["fc1.weight"]
            export_d[f"{p}fc1_b"] = sd_m["fc1.bias"]
            export_d[f"{p}fc2_w"] = sd_m["fc2.weight"]
            export_d[f"{p}fc2_b"] = sd_m["fc2.bias"]
            export_d[f"{p}head_w"] = sd_m["head.weight"]
            export_d[f"{p}head_b"] = sd_m["head.bias"]
        else:
            export_d[f"{p}in_w"] = sd_m["in_proj.weight"]
            export_d[f"{p}in_b"] = sd_m["in_proj.bias"]
            export_d[f"{p}pos"] = sd_m["pos"]
            export_d[f"{p}n_layers"] = np.array(2, dtype=np.int32)
            for l_i in range(2):
                lp = f"{p}l{l_i}_"
                spfx = f"enc.layers.{l_i}."
                export_d[f"{lp}ln1_w"] = sd_m[f"{spfx}norm1.weight"]
                export_d[f"{lp}ln1_b"] = sd_m[f"{spfx}norm1.bias"]
                export_d[f"{lp}qkv_w"] = sd_m[f"{spfx}self_attn.in_proj_weight"]
                export_d[f"{lp}qkv_b"] = sd_m[f"{spfx}self_attn.in_proj_bias"]
                export_d[f"{lp}out_w"] = sd_m[f"{spfx}self_attn.out_proj.weight"]
                export_d[f"{lp}out_b"] = sd_m[f"{spfx}self_attn.out_proj.bias"]
                export_d[f"{lp}ln2_w"] = sd_m[f"{spfx}norm2.weight"]
                export_d[f"{lp}ln2_b"] = sd_m[f"{spfx}norm2.bias"]
                export_d[f"{lp}f1_w"] = sd_m[f"{spfx}linear1.weight"]
                export_d[f"{lp}f1_b"] = sd_m[f"{spfx}linear1.bias"]
                export_d[f"{lp}f2_w"] = sd_m[f"{spfx}linear2.weight"]
                export_d[f"{lp}f2_b"] = sd_m[f"{spfx}linear2.bias"]
            export_d[f"{p}fc0_w"] = sd_m["fc.0.weight"]
            export_d[f"{p}fc0_b"] = sd_m["fc.0.bias"]
            export_d[f"{p}fc3_w"] = sd_m["fc.3.weight"]
            export_d[f"{p}fc3_b"] = sd_m["fc.3.bias"]

    out_weights.parent.mkdir(parents=True, exist_ok=True)
    savez_fn = cast("Any", np.savez_compressed)
    savez_fn(out_weights, **export_d)
    bundle = ML7PaceBundle(export_d)
    np_mu25, np_sd25 = bundle.predict_batch(seq_x[m_25], ctx[m_25])
    np_mu26, np_sd26 = bundle.predict_batch(seq_x[m_26], ctx[m_26])
    sc_b_25 = _score_h5(m_25, np_mu25, np_sd25)
    sc_b_26 = _score_h5(m_26, np_mu26, np_sd26)

    # Parity check on first 256 holdout sequences against PyTorch FP32 CPU ensemble
    pt_mus, pt_vars = [], []
    bx25 = torch.tensor(seq_x[m_25][:256], device="cpu")
    bc25 = torch.tensor((ctx[m_25][:256] - cm_full_saved) / cs_full_saved, device="cpu")
    with torch.no_grad():
        for kind, mod, w_m in export_members:
            _ = kind
            mod_cpu = mod.to("cpu")
            mod_cpu.eval()
            pm_t, psd_t = mod_cpu(bx25, bc25)
            pm_s = pm_t.numpy()
            psd_s = psd_t.numpy()
            mod.to(device)
            pt_mus.append(w_m * pm_s)
            pt_vars.append(w_m * (psd_s**2 + pm_s**2))
    pt_mu_ens = np.sum(pt_mus, axis=0)
    pt_sd_ens = np.sqrt(np.maximum(np.sum(pt_vars, axis=0) - pt_mu_ens**2, 0.0144))
    parity_mu = float(np.max(np.abs(np_mu25[:256] - pt_mu_ens)))
    parity_sd = float(np.max(np.abs(np_sd25[:256] - pt_sd_ens)))
    results["Transformer_GRU_Blend"] = {
        "w_transformer_oof": best_w_tr,
        "cv_all_142_crps_h5": sc_b_all["crps_h5"],
        "cv_all_142_mae_h5": sc_b_all["mae_h5"],
        "h25_crps_h5": sc_b_25["crps_h5"],
        "h25_mae_h5": sc_b_25["mae_h5"],
        "h26_crps_h5": sc_b_26["crps_h5"],
        "h26_mae_h5": sc_b_26["mae_h5"],
    }
    print(
        f"Saved ML-7 v4 Ensemble (w_tr={best_w_tr}) -> {out_weights} "
        f"(2025={sc_b_25['crps_h5']}, 2026={sc_b_26['crps_h5']}, "
        f"NumPy parity mu={parity_mu:.2e}, sd={parity_sd:.2e})",
        flush=True,
    )
    if parity_mu > 1e-4 or parity_sd > 1e-4:
        raise RuntimeError(f"ML-7 v4 NumPy parity exceeded 1e-4: mu={parity_mu}, sd={parity_sd}")

    report: dict[str, object] = {
        "schema_version": "3.0.0",
        "device": dev_name,
        "n_train_seq": int(np.sum(sp == 0)),
        "n_2025_seq": int(np.sum(m_25)),
        "n_2026_seq": int(np.sum(m_26)),
        "m1_baseline": m1_report,
        "models": results,
    }
    out_report.parent.mkdir(parents=True, exist_ok=True)
    out_report.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="ML-7 v3 Multi-Horizon GPU Sequence Trainer.")
    parser.add_argument("--export", action="store_true")
    parser.add_argument("--train-gpu", action="store_true")
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--npz", type=Path, default=DEFAULT_NPZ_PATH)
    parser.add_argument("--weights", type=Path, default=DEFAULT_WEIGHTS_PATH)
    parser.add_argument("--report", type=Path, default=DEFAULT_REPORT_PATH)
    args = parser.parse_args(argv)
    if args.export:
        export_ml7_v3_datasets(data_dir=args.data_dir, out_npz=args.npz)
    if args.train_gpu:
        run_gpu_training_ml7_v3(npz_path=args.npz, out_weights=args.weights, out_report=args.report)
    if not args.export and not args.train_gpu:
        parser.print_help()
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
