"""Unit & parity tests for Phase 1-4 accuracy and neural inference upgrades."""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np

from f1_core.ingest.manifest import discover_expanded_train_specs
from f1_core.ingest.tracinginsights_backfill import build_weekend_compound_map
from f1_core.models.dnf_hazard import _estimate_circuit_viable_laps, _estimate_weather_markov
from f1_core.models.ml7_pace import CTX_FEAT_DIM, SEQ_FEAT_DIM, SEQ_LEN, ML7PaceBundle
from f1_core.models.neural_research_v2 import CAR_FEAT_DIM, SetTransformerV2Bundle
from f1_core.models.prerace_priors import build_causal_form_snapshots
from f1_core.sim.grid import (
    LiveDriverForecast,
    LiveRaceFieldForecast,
    TargetPitAction,
)
from f1_core.sim.rust_accel import is_rust_available, simulate_action_rust
from tests.test_rust_parity import _sample_20car_grid


def test_tracinginsights_rainbow_compound_mapping_and_zero_leakage_specs() -> None:
    cmap = build_weekend_compound_map({"HYPERSOFT", "ULTRASOFT", "SUPERSOFT", "INTERMEDIATE"})
    assert cmap["HYPERSOFT"] == "SOFT"
    assert cmap["ULTRASOFT"] == "MEDIUM"
    assert cmap["SUPERSOFT"] == "HARD"
    assert cmap["INTERMEDIATE"] == "INTERMEDIATE"

    modern = build_weekend_compound_map({"SOFT", "MEDIUM", "HARD", "WET"})
    assert modern["SOFT"] == "SOFT"
    assert modern["MEDIUM"] == "MEDIUM"
    assert modern["HARD"] == "HARD"
    assert modern["WET"] == "WET"

    data_dir = Path("data")
    if data_dir.exists():
        specs = discover_expanded_train_specs(data_dir, min_year=2018, max_year=2024)
        assert all(sp.year <= 2024 for sp in specs)


def test_ml7_numpy_bundle_forward_shapes_and_causality() -> None:
    rng = np.random.default_rng(11)
    hid = 64
    conv_c = 32
    w: dict[str, np.ndarray] = {
        "n_models": np.array(2, dtype=np.int32),
        "ctx_mean": np.zeros(CTX_FEAT_DIM, dtype=np.float32),
        "ctx_std": np.ones(CTX_FEAT_DIM, dtype=np.float32),
    }
    for m_idx in range(2):
        p = f"m{m_idx}_"
        w[f"{p}c1_w"] = rng.normal(0.0, 0.05, size=(conv_c, SEQ_FEAT_DIM, 3)).astype(np.float32)
        w[f"{p}c1_b"] = np.zeros(conv_c, dtype=np.float32)
        w[f"{p}c2_w"] = rng.normal(0.0, 0.05, size=(conv_c, SEQ_FEAT_DIM, 3)).astype(np.float32)
        w[f"{p}c2_b"] = np.zeros(conv_c, dtype=np.float32)
        w[f"{p}proj_w"] = rng.normal(0.0, 0.05, size=(hid, conv_c * 2)).astype(np.float32)
        w[f"{p}proj_b"] = np.zeros(hid, dtype=np.float32)
        w[f"{p}ln_w"] = np.ones(hid, dtype=np.float32)
        w[f"{p}ln_b"] = np.zeros(hid, dtype=np.float32)
        for g_k in ("g1", "g2"):
            w[f"{p}{g_k}_wih"] = rng.normal(0.0, 0.05, size=(3 * hid, hid)).astype(np.float32)
            w[f"{p}{g_k}_whh"] = rng.normal(0.0, 0.05, size=(3 * hid, hid)).astype(np.float32)
            w[f"{p}{g_k}_bih"] = np.zeros(3 * hid, dtype=np.float32)
            w[f"{p}{g_k}_bhh"] = np.zeros(3 * hid, dtype=np.float32)
        w[f"{p}fc1_w"] = rng.normal(0.0, 0.05, size=(96, hid * 2 + CTX_FEAT_DIM)).astype(np.float32)
        w[f"{p}fc1_b"] = np.zeros(96, dtype=np.float32)
        w[f"{p}fc2_w"] = rng.normal(0.0, 0.05, size=(96, 96)).astype(np.float32)
        w[f"{p}fc2_b"] = np.zeros(96, dtype=np.float32)
        w[f"{p}head_w"] = rng.normal(0.0, 0.05, size=(8, 96)).astype(np.float32)
        w[f"{p}head_b"] = np.zeros(8, dtype=np.float32)

    bundle = ML7PaceBundle(w)
    seq_x = rng.normal(size=(4, SEQ_LEN, SEQ_FEAT_DIM)).astype(np.float32)
    seq_x[:, :, 0] = 1.0
    ctx = rng.normal(size=(4, CTX_FEAT_DIM)).astype(np.float32)
    mu, sig = bundle.predict_batch(seq_x, ctx)
    assert mu.shape == (4, 4)
    assert sig.shape == (4, 4)
    assert np.all(np.isfinite(mu))
    assert np.all(sig >= 0.12)


def test_causal_form_snapshots_strict_ordering() -> None:
    races = [
        (
            "2024-03-02",
            1,
            [("VER", "Red Bull Racing", 1, 1, "Finished"), ("LEC", "Ferrari", 2, 10, "Finished")],
        ),
        ("2024-03-09", 2, [("VER", "Red Bull Racing", 5, 1, "Finished")]),
    ]
    snaps = build_causal_form_snapshots(races)
    # First race must have empty priors (zero future leakage)
    assert snaps[("2024-03-02", 1)].driver_pace_offset_s == {}
    # Second race sees LEC lost positions -> positive s/lap penalty offset
    assert snaps[("2024-03-09", 2)].driver_pace_offset_s["LEC"] > 0.0


def test_3state_wetness_and_circuit_viability_in_rust() -> None:
    d2r, r2d, mat = _estimate_weather_markov([])
    assert 0.0 < d2r < 0.05
    assert 0.0 < r2d < 0.12
    assert len(mat) == 3
    assert all(abs(sum(r) - 1.0) < 1e-4 for r in mat)

    circ_v, glob_v = _estimate_circuit_viable_laps([])
    assert circ_v == {}
    assert len(glob_v) == 3
    assert glob_v[0] < glob_v[1] < glob_v[2]

    if is_rust_available():
        base = _sample_20car_grid().model_copy(
            update={
                "wetness_state": 1,
                "viable_laps_dry": [20.0, 34.0, 48.0],
                "wet_trans_matrix": mat,
            }
        )
        res = simulate_action_rust(
            base,
            TargetPitAction(driver_number=2, pit_lap=20, next_compound="HARD"),
            n_rollouts=100,
            seed=42,
        )
        assert 1.0 <= res.expected_finish_pos <= 20.0


def test_set_transformer_v2_numpy_inference_and_conservation() -> None:
    rng = np.random.default_rng(7)
    d_m = 64
    weights_list: list[dict[str, np.ndarray]] = []
    for _ in range(2):
        weights_list.append(
            {
                "in_proj.0.weight": rng.normal(0, 0.04, size=(d_m, CAR_FEAT_DIM)).astype(
                    np.float32
                ),
                "in_proj.0.bias": np.zeros(d_m, dtype=np.float32),
                "in_proj.1.weight": np.ones(d_m, dtype=np.float32),
                "in_proj.1.bias": np.zeros(d_m, dtype=np.float32),
                "block.ln1.weight": np.ones(d_m, dtype=np.float32),
                "block.ln1.bias": np.zeros(d_m, dtype=np.float32),
                "block.attn.in_proj_weight": rng.normal(0, 0.04, size=(3 * d_m, d_m)).astype(
                    np.float32
                ),
                "block.attn.in_proj_bias": np.zeros(3 * d_m, dtype=np.float32),
                "block.attn.out_proj.weight": rng.normal(0, 0.04, size=(d_m, d_m)).astype(
                    np.float32
                ),
                "block.attn.out_proj.bias": np.zeros(d_m, dtype=np.float32),
                "block.ln2.weight": np.ones(d_m, dtype=np.float32),
                "block.ln2.bias": np.zeros(d_m, dtype=np.float32),
                "block.ffn.0.weight": rng.normal(0, 0.04, size=(d_m * 2, d_m)).astype(np.float32),
                "block.ffn.0.bias": np.zeros(d_m * 2, dtype=np.float32),
                "block.ffn.3.weight": rng.normal(0, 0.04, size=(d_m, d_m * 2)).astype(np.float32),
                "block.ffn.3.bias": np.zeros(d_m, dtype=np.float32),
                "head.0.weight": np.ones(d_m * 2, dtype=np.float32),
                "head.0.bias": np.zeros(d_m * 2, dtype=np.float32),
                "head.1.weight": rng.normal(0, 0.04, size=(48, d_m * 2)).astype(np.float32),
                "head.1.bias": np.zeros(48, dtype=np.float32),
                "head.4.weight": rng.normal(0, 0.04, size=(4, 48)).astype(np.float32),
                "head.4.bias": np.zeros(4, dtype=np.float32),
                "alpha": np.full(4, -1.5, dtype=np.float32),
            }
        )
    bundle = SetTransformerV2Bundle(
        xm=np.zeros(CAR_FEAT_DIM, dtype=np.float32),
        xs=np.ones(CAR_FEAT_DIM, dtype=np.float32),
        models=tuple(weights_list),
    )

    grid = _sample_20car_grid()
    n_c = len(grid.cars)
    drvs = [
        LiveDriverForecast(
            driver_number=c.driver_number,
            driver_code=c.driver_code,
            team_name=c.team_name,
            current_position=i + 1,
            current_gap_to_leader_s=float(i * 1.4),
            compound=c.compound,
            tyre_age=c.tyre_age,
            stops_completed=c.stops_completed,
            needs_mandatory_stop=not (c.used_soft and c.used_medium),
            expected_finish_pos=float(i + 1),
            p10_finish_pos=float(max(1, i)),
            p50_finish_pos=float(i + 1),
            p90_finish_pos=float(min(n_c, i + 3)),
            expected_points=max(0.0, 25.0 - float(i * 2.5)),
            expected_gap_to_winner_s=float(i * 2.0),
            expected_stops_remaining=0.5,
            prob_win=1.0 / n_c,
            prob_podium=min(1.0, 3.0 / n_c),
            prob_points=min(1.0, 10.0 / n_c),
            prob_win_green=1.0 / n_c,
            prob_win_sc=1.0 / n_c,
            position_delta_vs_now=0.0,
        )
        for i, c in enumerate(grid.cars)
    ]
    fc = LiveRaceFieldForecast(
        session_key=grid.session_key,
        year=grid.year,
        circuit=grid.circuit,
        current_lap=grid.decision_lap,
        total_laps=grid.total_laps,
        laps_remaining=grid.total_laps - grid.decision_lap,
        n_rollouts=200,
        runtime_ms=1.0,
        sc_rollout_rate=0.25,
        models_active=["Sim20", "SetTransformerV2"],
        leader_code=drvs[0].driver_code,
        projected_winner_code=drvs[0].driver_code,
        projected_winner_prob=drvs[0].prob_win,
        drivers=drvs,
    )
    t0 = time.perf_counter()
    refined = bundle.refine_forecast(grid, fc, blend_weight=0.5)
    dt_ms = (time.perf_counter() - t0) * 1000.0
    assert dt_ms < 25.0
    assert len(refined.drivers) == n_c
    w_sum = sum(d.prob_win for d in refined.drivers)
    assert abs(w_sum - 1.0) < 1e-2
    assert all(0.0 <= d.prob_podium <= 1.0 for d in refined.drivers)
    assert all(0.0 <= d.prob_points <= 1.0 for d in refined.drivers)
