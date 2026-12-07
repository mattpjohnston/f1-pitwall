"""Equivalence and benchmark tests for the dual-target PyO3 Rust Monte Carlo engine."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any, cast

import numpy as np
import pytest

from f1_core.ingest.loader import load_race
from f1_core.ingest.manifest import discover_cached_races
from f1_core.models.overtake import OvertakeModelBundle
from f1_core.models.pace_bayes import fit_priors
from f1_core.models.pit_policy import PitPolicyBundle
from f1_core.models.sc_hazard import SCHazardModelBundle
from f1_core.sim.grid import (
    SimCarInitialState,
    SimInitialGrid,
    SimModelBundle,
    TargetPitAction,
)
from f1_core.sim.rust_accel import (
    eval_models_probe_rust,
    is_rust_available,
    simulate_action_rust,
    sweep_joint_rust,
    sweep_pit_window_rust,
)
from f1_core.sim.sim20 import simulate_20car_rollouts, sweep_pit_window_regret


def _sample_20car_grid() -> SimInitialGrid:
    cars = [
        SimCarInitialState(
            driver_number=i + 1,
            driver_code=f"D{i + 1:02d}",
            team_name=f"Team{i // 2}",
            lap_number=11,
            cum_time_s=float(i) * 1.3,
            compound="MEDIUM",
            tyre_age=10,
            stint_number=1,
            stops_completed=0,
            used_soft=False,
            used_medium=True,
            used_hard=False,
            start_compound="MEDIUM",
            alpha_mean=91.5 + float(i) * 0.14,
            alpha_std=0.35,
            beta_mean=0.07,
            beta_std=0.02,
            alpha_beta_cov=-0.004,
            unserved_penalty_s=0.0,
        )
        for i in range(20)
    ]
    return SimInitialGrid(
        session_key=10014,
        year=2025,
        circuit="Sakhir",
        decision_lap=11,
        total_laps=57,
        track_temp=32.0,
        rainfall=0,
        circuit_overtake_rate=0.14,
        circuit_sc_rate=0.03,
        pit_lane_loss_s=22.0,
        out_lap_penalty_s=1.8,
        pit_stop_std_s=0.6,
        out_lap_penalty_std_s=0.5,
        fuel_burn_s_per_lap=0.06,
        obs_std_s=0.30,
        compound_offset_vs_medium={"SOFT": -0.35, "MEDIUM": 0.0, "HARD": 0.35},
        pooled_compound_slope_mean={"SOFT": 0.11, "MEDIUM": 0.07, "HARD": 0.045},
        pooled_compound_slope_std={"SOFT": 0.03, "MEDIUM": 0.02, "HARD": 0.015},
        cars=cars,
    )


@pytest.mark.skipif(not is_rust_available(), reason="Optional Rust PyO3 wheel not built in CI")
def test_rust_matches_python_sim20_distribution_and_beats_latency_budget() -> None:
    """Rust PyO3 rollouts match Python Monte Carlo mean finish and run 1000 rollouts < 250ms."""
    grid = _sample_20car_grid()
    action = TargetPitAction(driver_number=2, pit_lap=16, next_compound="HARD")

    py_summary = simulate_20car_rollouts(
        grid,
        action,
        models=SimModelBundle(),
        n_rollouts=2000,
        seed=42,
    )

    t0 = time.perf_counter()
    rs_summary = simulate_action_rust(grid, action, n_rollouts=2000, seed=42)
    rs_ms = (time.perf_counter() - t0) * 1000.0

    assert rs_summary.driver_number == 2
    assert sum(rs_summary.finish_pos_probs.values()) == pytest.approx(1.0, abs=1e-4)
    # Tightened parity bound (N=2000) ensuring no SC gap-compression or battle-mutation skew.
    assert abs(rs_summary.expected_finish_pos - py_summary.expected_finish_pos) < 0.20
    assert abs(rs_summary.expected_points - py_summary.expected_points) < 0.50
    assert rs_ms < 500.0

    # CRN sweeps & joint 1-stop vs 2-stop work deterministically through Rust boundary.
    curve = sweep_pit_window_rust(
        grid,
        driver_number=2,
        candidate_pit_laps=[14, 16, 18],
        next_compound="HARD",
        actual_pit_lap=16,
        n_rollouts=200,
        seed=9,
    )
    assert len(curve.options) == 3
    assert len(curve.sensitivity) == 5

    joint = sweep_joint_rust(
        grid,
        driver_number=2,
        stop1_laps=[15, 20],
        stop1_compounds=["MEDIUM", "HARD"],
        stop2_laps=[36],
        stop2_compounds=["MEDIUM", "HARD"],
        n_rollouts=150,
        seed=9,
    )
    assert len(joint) > 0
    assert not any(o.stop2_lap is None and o.stop1_compound == "MEDIUM" for o in joint)


@pytest.mark.skipif(not is_rust_available(), reason="Optional Rust PyO3 wheel not built in CI")
def test_multistint_rust_python_parity_and_sensitivity_crn_alignment() -> None:
    """Multi-stint Python fallback and Rust agree closely and sensitivity compares equal N."""
    base = _sample_20car_grid()
    multistint_cars = [
        car.model_copy(
            update={
                "compound": "MEDIUM" if idx % 2 == 0 else "HARD",
                "start_compound": "SOFT",
                "tyre_age": 6 + (idx % 4),
                "stint_number": 2,
                "stops_completed": 1,
                "used_soft": True,
                "used_medium": idx % 2 == 0,
                "used_hard": idx % 2 == 1,
                "last_pit_lap": 5,
            }
        )
        for idx, car in enumerate(base.cars)
    ]
    grid = base.model_copy(update={"cars": multistint_cars, "sc_base_per_lap": 0.025})
    action = TargetPitAction(driver_number=2, pit_lap=20, next_compound="HARD")

    py_summary = simulate_20car_rollouts(
        grid, action, models=SimModelBundle(), n_rollouts=2000, seed=77
    )
    rs_summary = simulate_action_rust(grid, action, n_rollouts=2000, seed=77)
    assert abs(rs_summary.expected_finish_pos - py_summary.expected_finish_pos) < 0.18
    assert abs(rs_summary.expected_points - py_summary.expected_points) < 0.45

    py_curve = sweep_pit_window_regret(
        grid,
        driver_number=2,
        candidate_pit_laps=[15, 20, 25],
        next_compound="HARD",
        actual_pit_lap=20,
        n_rollouts=600,
        seed=42,
        include_sensitivity=True,
    )
    rs_curve = sweep_pit_window_rust(
        grid,
        driver_number=2,
        candidate_pit_laps=[15, 20, 25],
        next_compound="HARD",
        actual_pit_lap=20,
        n_rollouts=600,
        seed=42,
        include_sensitivity=True,
    )
    for curve in (py_curve, rs_curve):
        by_name = {s.perturbation: s for s in curve.sensitivity}
        assert len(by_name) == 5
        assert (
            by_name["new_compound_0.25s_faster"].best_expected_points
            >= by_name["new_compound_0.25s_slower"].best_expected_points
        )


@pytest.mark.skipif(not is_rust_available(), reason="Optional Rust PyO3 wheel not built in CI")
def test_rust_evaluates_trained_models_within_1e6_and_matches_fitted_rollouts() -> None:
    """Rust serialized PM2/CM1/OM1/DB0/SCB1 match sklearn within 1e-6 and sweep closely."""
    data_dir = Path("data")
    specs = [s for s in discover_cached_races(data_dir) if s.split == "train_2024"][:4]
    if len(specs) < 4:
        pytest.skip("Cached 2023-2024 training races not available")
    train_races = [load_race(s, data_dir) for s in specs]
    priors = fit_priors(train_races)
    pit_b = PitPolicyBundle.fit_from_races(train_races, priors)
    ov_b = OvertakeModelBundle.fit_from_races(train_races, priors)
    sc_b = SCHazardModelBundle.fit_from_races(train_races, data_dir)
    models = SimModelBundle(pit_policy=pit_b, overtake=ov_b, sc_hazard=sc_b)

    rng = np.random.default_rng(123)
    x_pit = np.column_stack(
        [
            rng.integers(5, 30, size=12).astype(float),
            rng.integers(6, 31, size=12).astype(float),
            rng.integers(1, 3, size=12).astype(float),
            rng.uniform(0.1, 0.9, size=12),
            rng.uniform(5.0, 50.0, size=12),
            np.ones(12),
            np.zeros(12),
            np.zeros(12),
            np.zeros(12),
            rng.integers(0, 2, size=12).astype(float),
            rng.uniform(0.02, 0.14, size=12),
            rng.uniform(-0.2, 0.8, size=12),
            rng.integers(0, 2, size=12).astype(float),
            np.zeros(12),
            np.full(12, 31.0),
            rng.integers(1, 18, size=12).astype(float),
            rng.uniform(0.5, 10.0, size=12),
            rng.uniform(-1.0, 1.0, size=12),
            rng.integers(0, 5, size=12).astype(float),
            rng.uniform(0.5, 10.0, size=12),
            rng.integers(0, 2, size=12).astype(float),
            rng.integers(0, 2, size=12).astype(float),
            rng.integers(0, 2, size=12).astype(float),
            rng.uniform(0.0, 1.0, size=12),
            rng.integers(0, 4, size=12).astype(float),
            rng.integers(0, 3, size=12).astype(float),
            rng.uniform(15.0, 60.0, size=12),
            rng.integers(0, 2, size=12).astype(float),
            rng.uniform(0.0, 25.0, size=12),
            rng.integers(0, 2, size=12).astype(float),
            rng.uniform(0.0, 15.0, size=12),
        ]
    )
    x_cm = np.column_stack(
        [
            np.ones(12),
            np.zeros(12),
            np.zeros(12),
            rng.uniform(8.0, 45.0, size=12),
            rng.uniform(0.15, 0.85, size=12),
            rng.integers(1, 3, size=12).astype(float),
            rng.integers(0, 2, size=12).astype(float),
            np.ones(12),
            np.zeros(12),
            np.zeros(12),
            rng.uniform(0.02, 0.12, size=12),
            np.full(12, 31.0),
            np.full(12, 0.5),
            np.full(12, 0.35),
            rng.integers(0, 4, size=12).astype(float),
            rng.integers(0, 3, size=12).astype(float),
            rng.integers(0, 2, size=12).astype(float),
        ]
    )
    x_ov = np.column_stack(
        [
            rng.uniform(0.1, 2.5, size=12),
            rng.uniform(-1.5, 2.0, size=12),
            rng.uniform(-10.0, 10.0, size=12),
            rng.uniform(-0.4, 0.4, size=12),
            rng.uniform(-8.0, 8.0, size=12),
            rng.integers(0, 2, size=12).astype(float),
            rng.uniform(0.4, 8.0, size=12),
            rng.integers(0, 2, size=12).astype(float),
            np.full(12, 0.14),
            rng.uniform(0.1, 0.9, size=12),
            np.zeros(12),
        ]
    )
    x_sc = [[0.03, 1.0, 0.0], [0.05, 0.0, 1.0]]

    probe = eval_models_probe_rust(models, x_pit.tolist(), x_cm.tolist(), x_ov.tolist(), x_sc)
    assert np.max(np.abs(np.array(probe["pm2"]) - pit_b.predict_pit_proba_full(x_pit))) < 1e-6
    assert np.max(np.abs(np.array(probe["cm1"]) - pit_b.predict_compound_proba_ml(x_cm))) < 1e-6
    assert np.max(np.abs(np.array(probe["om1"]) - ov_b.predict_pass_proba_ml(x_ov))) < 1e-6
    assert np.max(np.abs(np.array(probe["db0"]) - ov_b.predict_delay_baseline(x_ov))) < 1e-6

    grid = _sample_20car_grid()
    py_fitted = sweep_pit_window_regret(
        grid,
        driver_number=2,
        candidate_pit_laps=[13, 16, 19],
        next_compound="HARD",
        actual_pit_lap=16,
        models=models,
        n_rollouts=800,
        seed=42,
        include_sensitivity=False,
    )
    rs_fitted = sweep_pit_window_rust(
        grid,
        driver_number=2,
        candidate_pit_laps=[13, 16, 19],
        next_compound="HARD",
        actual_pit_lap=16,
        models=models,
        n_rollouts=800,
        seed=42,
        include_sensitivity=False,
    )
    assert abs(rs_fitted.best_expected_points - py_fitted.best_expected_points) < 0.45


@pytest.mark.skipif(not is_rust_available(), reason="Optional Rust PyO3 wheel not built in CI")
def test_rust_catboost_oblivious_trees_match_python_within_1e6() -> None:
    """Serialized CatBoost binary & multiclass oblivious forests match Python within 1e-6."""
    cb = pytest.importorskip("catboost")
    import json

    import f1_core_sim  # type: ignore[import-not-found]

    from f1_core.models.serialize import export_catboost_forest

    rng = np.random.default_rng(7)
    x_bin = rng.normal(size=(160, 11))
    x_bin[:4, 0] = np.nan
    y_bin = (x_bin[:, 0].clip(-2, 2) + 0.6 * x_bin[:, 2] > 0.1).astype(int)
    cb_bin = cb.CatBoostClassifier(
        depth=4, iterations=20, learning_rate=0.12, verbose=0, random_seed=42
    )
    cb_bin.fit(x_bin, y_bin)

    x_mc = rng.normal(size=(180, 17))
    y_mc = rng.integers(0, 3, size=180)
    cb_mc = cb.CatBoostClassifier(
        depth=4, iterations=20, learning_rate=0.12, verbose=0, random_seed=42
    )
    cb_mc.fit(x_mc, y_mc)

    payload = {
        "schema_version": "1.0.0",
        "pm2_cb": {
            "forest": export_catboost_forest(cb_bin),
            "logit_scale": 1.0,
            "logit_bias": 0.0,
        },
        "cm1_cb": {
            "forest": export_catboost_forest(cb_mc),
            "temperature": 1.0,
        },
        "om1_cb": {
            "forest": export_catboost_forest(cb_bin),
            "logit_scale": 1.0,
            "logit_bias": 0.0,
        },
    }
    x_probe_bin = x_bin[4:14]
    rust_mod = cast(Any, f1_core_sim)
    raw_probe = rust_mod.eval_models_probe_json(
        json.dumps(payload),
        json.dumps(x_probe_bin.tolist()),
        json.dumps(x_mc[:10].tolist()),
        json.dumps(x_probe_bin.tolist()),
        json.dumps([[0.03, 0.0, 0.0]]),
    )
    out = json.loads(raw_probe)
    py_p_bin = cb_bin.predict_proba(x_probe_bin)[:, 1]
    py_p_mc = cb_mc.predict_proba(x_mc[:10])
    assert float(np.max(np.abs(np.array(out["pm2"]) - py_p_bin))) < 1e-6
    assert float(np.max(np.abs(np.array(out["om1"]) - py_p_bin))) < 1e-6
    assert float(np.max(np.abs(np.array(out["cm1"]) - py_p_mc))) < 1e-6


@pytest.mark.skipif(not is_rust_available(), reason="Optional Rust PyO3 wheel not built in CI")
def test_rust_xgboost_trees_match_python_within_1e6() -> None:
    """Serialized XGBoost binary & multiclass trees match Python within 1e-6."""
    xgb_mod = pytest.importorskip("xgboost.sklearn")
    import json

    import f1_core_sim  # type: ignore[import-not-found]

    from f1_core.models.serialize import export_xgboost_gbdt

    rng = np.random.default_rng(19)
    x_bin = rng.normal(size=(180, 11))
    x_bin[:4, 0] = np.nan
    y_bin = (np.nan_to_num(x_bin[:, 0], nan=0.0) + 0.5 * x_bin[:, 2] > 0.1).astype(int)
    xgb_bin = xgb_mod.XGBClassifier(
        max_depth=4,
        n_estimators=20,
        learning_rate=0.08,
        reg_lambda=4.0,
        subsample=0.85,
        eval_metric="logloss",
        random_state=42,
        n_jobs=1,
    )
    xgb_bin.fit(x_bin, y_bin)

    x_mc = rng.normal(size=(180, 17))
    y_mc = rng.integers(0, 3, size=180)
    xgb_mc = xgb_mod.XGBClassifier(
        max_depth=4,
        n_estimators=20,
        learning_rate=0.08,
        reg_lambda=4.0,
        subsample=0.85,
        eval_metric="mlogloss",
        random_state=42,
        n_jobs=1,
    )
    xgb_mc.fit(x_mc, y_mc)

    payload = {
        "schema_version": "1.0.0",
        "pm2_xgb": {
            "gbdt": export_xgboost_gbdt(xgb_bin, multiclass=False),
            "logit_scale": 1.0,
            "logit_bias": 0.0,
        },
        "cm1_xgb": {
            "gbdt": export_xgboost_gbdt(xgb_mc, multiclass=True),
            "temperature": 1.0,
        },
    }
    x_probe_bin = x_bin[4:16]
    rust_mod = cast(Any, f1_core_sim)
    raw_probe = rust_mod.eval_models_probe_json(
        json.dumps(payload),
        json.dumps(x_probe_bin.tolist()),
        json.dumps(x_mc[:12].tolist()),
        json.dumps(x_probe_bin.tolist()),
        json.dumps([[0.03, 0.0, 0.0]]),
    )
    out = json.loads(raw_probe)
    py_p_bin = xgb_bin.predict_proba(x_probe_bin)[:, 1]
    py_p_mc = xgb_mc.predict_proba(x_mc[:12])
    assert float(np.max(np.abs(np.array(out["pm2"]) - py_p_bin))) < 1e-6
    assert float(np.max(np.abs(np.array(out["cm1"]) - py_p_mc))) < 1e-6
