"""Tests for Qualifying intelligence, 20Hz telemetry, Rust Nash duel, and Copilot API."""

from __future__ import annotations

import json
from pathlib import Path

from litestar.testing import TestClient

from f1_core.ingest.qualifying import load_qualifying_session
from f1_core.models.qualifying import build_qualifying_intelligence
from f1_core.server.app import create_app
from f1_core.sim.grid import SimInitialGrid
from f1_core.sim.rust_accel import solve_nash_pit_duel_rust

REPO_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = REPO_ROOT / "data"
QUALI_DIR = DATA_DIR / "qualifying"
BUNDLES_DIR = REPO_ROOT / "web" / "public" / "bundles"


def test_qualifying_gps_evolution_and_20hz_telemetry() -> None:
    """Real 2025 Sakhir Qualifying produces 160-pt GPS spline, beating naive Q3 RMSE."""
    sess = load_qualifying_session("2025_sakhir", quali_dir=QUALI_DIR)
    intel = build_qualifying_intelligence(sess)
    assert len(intel.gps_spline) == 160
    assert intel.track_evolution.slope_s_per_min < 0.0
    assert intel.track_evolution.holdout_q3_rmse_s < intel.track_evolution.naive_zero_evo_q3_rmse_s
    assert len(intel.release_window.slots) >= 20
    assert len(intel.release_window.rival_bubbles) >= 5
    assert intel.telemetry_comparison is not None
    tc = intel.telemetry_comparison
    assert tc.driver_a_code == "PIA"
    assert tc.driver_b_code == "RUS"
    assert len(tc.mini_sectors) == 24
    assert len(tc.corners) >= 5


def test_rust_nash_pit_duel_on_real_bahrain_grid() -> None:
    """Rust coupled 20-car Nash/Stackelberg solver runs deterministically on 2025 Sakhir."""
    raw = json.loads((BUNDLES_DIR / "case_2025_sakhir.json").read_text(encoding="utf-8"))
    grid = SimInitialGrid.model_validate(raw["sim_grid"])
    cars = sorted(grid.cars, key=lambda c: c.cum_time_s)
    ego = cars[0]
    rival = cars[1]
    cands: list[int | None] = [grid.decision_lap + 1, grid.decision_lap + 3, grid.decision_lap + 5]
    r1 = solve_nash_pit_duel_rust(
        grid, ego.driver_number, rival.driver_number, cands, next_compound="HARD", n_rollouts=80
    )
    r2 = solve_nash_pit_duel_rust(
        grid, ego.driver_number, rival.driver_number, cands, next_compound="HARD", n_rollouts=80
    )
    assert r1 == r2
    assert len(r1.cells) == 9
    assert abs(sum(r1.nash_ego_weights) - 1.0) < 1e-6
    assert abs(sum(r1.nash_rival_weights) - 1.0) < 1e-6


def test_pitwall_server_qualifying_nash_and_copilot_endpoints() -> None:
    """Litestar API serves qualifying intel, Nash duels, and tool-calling copilot briefs."""
    app = create_app(data_dir=DATA_DIR)
    with TestClient(app=app) as client:
        q_list = client.get("/api/qualifying")
        assert q_list.status_code == 200
        assert any(item["slug"] == "2025_sakhir" for item in q_list.json())

        q_detail = client.get("/api/qualifying/2025_sakhir")
        assert q_detail.status_code == 200
        assert len(q_detail.json()["gps_spline"]) == 160

        cop_duel = client.post(
            "/api/copilot/query",
            json={
                "prompt": "If Russell boxes for Hards, what is Piastri Nash undercut response?",
                "case_slug": "2025_sakhir",
                "quali_slug": "2025_sakhir",
                "n_rollouts": 80,
            },
        )
        assert cop_duel.status_code == 200
        body = cop_duel.json()
        assert body["intent"] == "nash_duel"
        assert len(body["tool_receipts"]) == 1
        assert body["tool_receipts"][0]["tool_name"] == "f1_core_sim.solve_nash_pit_duel_rust"

        cop_telem = client.post(
            "/api/copilot/query",
            json={
                "prompt": "Compare braking and apex speed telemetry in Sakhir Q3",
                "case_slug": "2025_sakhir",
                "quali_slug": "2025_sakhir",
                "n_rollouts": 80,
            },
        )
        assert cop_telem.status_code == 200
        assert cop_telem.json()["intent"] == "telemetry_corners"

        cop_quali = client.post(
            "/api/copilot/query",
            json={
                "prompt": "When is the cleanest Q3 garage release window?",
                "case_slug": "2025_sakhir",
                "quali_slug": "2025_sakhir",
                "n_rollouts": 80,
            },
        )
        assert cop_quali.status_code == 200
        assert cop_quali.json()["intent"] == "qualifying_traffic"
