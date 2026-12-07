"""Tests for SC-HAWKES Safety Car timing, Pre-Race full GP simulation, and live ML endpoints."""

from __future__ import annotations

from pathlib import Path

from litestar.testing import TestClient

from f1_core.models.sc_timing import NeuralHawkesBundle, load_sc_timing_bundle
from f1_core.server.app import create_app


def test_sc_hawkes_restart_clustering_and_bounds() -> None:
    bundles_dir = Path(__file__).resolve().parents[1] / "web/public/bundles"
    model = load_sc_timing_bundle(bundles_dir / "sc_timing_model.json")

    pre = model.forecast(circuit="Sakhir", current_lap=0, total_laps=57)
    assert 0.25 <= pre.prob_any_remaining <= 0.85
    assert pre.most_likely_lap == 1
    assert len(pre.lap_profile) == 57

    clean_l20 = model.forecast(circuit="Sakhir", current_lap=20, total_laps=57, prev_sc_count=0)
    restart_l20 = model.forecast(
        circuit="Sakhir",
        current_lap=20,
        total_laps=57,
        prev_sc_count=1,
        laps_since_last_sc=1,
    )
    assert restart_l20.prob_next_5_laps > clean_l20.prob_next_5_laps
    assert restart_l20.prob_any_remaining > clean_l20.prob_any_remaining

    wet_l20 = model.forecast(circuit="Sakhir", current_lap=20, total_laps=57, rainfall=1)
    assert wet_l20.prob_any_remaining > clean_l20.prob_any_remaining

    nh = NeuralHawkesBundle.load()
    if nh is not None:
        nh_clean = model.forecast(
            circuit="Sakhir", current_lap=20, total_laps=57, prev_sc_count=0, neural_hawkes=nh
        )
        nh_restart = model.forecast(
            circuit="Sakhir",
            current_lap=20,
            total_laps=57,
            prev_sc_count=1,
            laps_since_last_sc=1,
            neural_hawkes=nh,
        )
        assert 0.05 <= nh_clean.prob_any_remaining <= 0.95
        assert nh_restart.prob_next_5_laps > nh_clean.prob_next_5_laps


def test_server_prerace_and_sc_forecast_endpoints() -> None:
    app = create_app()
    with TestClient(app=app) as client:
        pr = client.get("/api/prerace/2025_sakhir")
        assert pr.status_code == 200
        body = pr.json()
        assert body["slug"] == "2025_sakhir"
        assert len(body["driver_forecasts"]) == 20
        win_sum = sum(row["prob_win"] for row in body["driver_forecasts"])
        assert abs(win_sum - 1.0) < 0.02

        sc = client.get(
            "/api/sc-forecast",
            params={
                "circuit": "Sakhir",
                "current_lap": 20,
                "total_laps": 57,
                "prev_sc_count": 1,
                "laps_since_last_sc": 1,
            },
        )
        assert sc.status_code == 200
        sc_body = sc.json()
        assert sc_body["prev_sc_count"] == 1
        assert len(sc_body["lap_profile"]) == 37

        sim = client.post(
            "/api/prerace/simulate",
            json={
                "slug": "2025_sakhir",
                "start_compound": "SOFT",
                "rainfall": 0,
                "n_rollouts": 100,
            },
        )
        assert sim.status_code == 200
        assert sim.json()["n_rollouts"] == 100

        # During-race full 20-car Grand Prix finish forecast endpoint
        live_fc = client.post(
            "/api/live/forecast",
            json={
                "grid": body["prerace_grid"],
                "sc_hazard_multiplier": 1.25,
                "n_rollouts": 200,
                "seed": 42,
            },
        )
        assert live_fc.status_code == 200
        fc_body = live_fc.json()
        assert len(fc_body["drivers"]) == 20
        assert abs(sum(d["prob_win"] for d in fc_body["drivers"]) - 1.0) < 1e-6
        assert abs(sum(d["prob_podium"] for d in fc_body["drivers"]) - 3.0) < 1e-6
        assert abs(sum(d["prob_points"] for d in fc_body["drivers"]) - 10.0) < 1e-6
        assert fc_body["projected_winner_code"] in {d["driver_code"] for d in fc_body["drivers"]}
        assert "ML-1 Kalman pace" in fc_body["models_active"]
