"""Bayesian team-clustered pace pooling and delayed-feedback Online ACI tests."""

from __future__ import annotations

from pathlib import Path

import pytest

from f1_core.core.types import LapRecord
from f1_core.ingest.loader import load_race
from f1_core.ingest.manifest import RACES
from f1_core.models.pace_bayes import (
    FuelPersistenceForecaster,
    HierarchicalOnlineForecaster,
    fit_priors,
)
from f1_core.models.pace_hybrid import OnlineACI

DATA_DIR = Path(__file__).resolve().parents[1] / "data"


@pytest.mark.skipif(
    not (DATA_DIR / "2024_9472_Sakhir" / "laps.json").exists(),
    reason="Local OpenF1 snapshot cache not present in CI",
)
def test_team_clustered_pooling_weights_teammate_above_other_teams() -> None:
    """Teammate slope evidence must pull target car more strongly than an unrelated team."""
    train_races = [load_race(r, DATA_DIR) for r in RACES if r.session_key == 9472]
    priors = fit_priors(train_races)

    m_team = HierarchicalOnlineForecaster(priors, pooling_mode="team_adaptive")
    m_team.reset("TestCircuit")

    for ln in range(2, 12):
        for dn, team, true_deg in ((4, "McLaren", 0.02), (20, "Haas", 0.20)):
            lp = LapRecord(
                session_key=1,
                year=2025,
                circuit="TestCircuit",
                driver_number=dn,
                driver_code=f"D{dn}",
                team_name=team,
                lap_number=ln,
                start_ts=1000.0 + ln * 90.0,
                finish_ts=1090.0 + ln * 90.0,
                lap_duration=92.0 - priors.fuel_burn_s_per_lap * ln + true_deg * (ln - 1),
                stint_number=1,
                compound="HARD",
                stint_lap=ln,
                tyre_age=ln - 1,
                is_pit_in=False,
                is_pit_out=False,
                is_neutralized=False,
                is_clean=True,
                gap_ahead_start=20.0,
                gap_ahead_finish=20.0,
                track_temp=35.0,
                air_temp=22.0,
                rainfall=0,
                race_position_finish=1 if dn == 4 else 2,
            )
            m_team.observe(lp)

    mcl_slope, _ = m_team._pooled_compound_prior("HARD", (81, 1), team_name="McLaren")
    haas_slope, _ = m_team._pooled_compound_prior("HARD", (27, 1), team_name="Haas")
    assert mcl_slope < haas_slope - 0.03


def test_delayed_feedback_aci_scales_step_inversely_with_horizon() -> None:
    aci1 = OnlineACI(alpha=0.20, step_size=0.04, horizon=1)
    aci10 = OnlineACI(alpha=0.20, step_size=0.04, horizon=10)
    assert abs(aci1.step_size - 0.04) < 1e-9
    assert abs(aci10.step_size - 0.004) < 1e-9


def test_aci_wet_regime_adapts_faster_asymmetric_without_changing_dry() -> None:
    """Upper-tail miss widens q_hi faster in wet races without corrupting cross-stint updates."""
    aci_dry = OnlineACI(alpha=0.20, step_size=0.04, horizon=5, wet_step_mult=3.0)
    aci_wet = OnlineACI(alpha=0.20, step_size=0.04, horizon=5, wet_step_mult=3.0)
    q_hi0 = aci_dry.q_hi
    q_lo0 = aci_dry.q_lo

    aci_dry.register_bounds(1, 10, 90.0, 0.5, stint_number=1)
    aci_wet.register_bounds(1, 10, 90.0, 0.5, stint_number=1)

    def _lap(rainfall: int, compound: str, lap_duration: float, stint_number: int = 1) -> LapRecord:
        return LapRecord(
            session_key=1,
            year=2025,
            circuit="TestCircuit",
            driver_number=1,
            driver_code="DRV",
            team_name="TeamA",
            lap_number=10,
            start_ts=1000.0,
            finish_ts=1000.0 + lap_duration,
            lap_duration=lap_duration,
            stint_number=stint_number,
            compound=compound,
            stint_lap=10,
            tyre_age=9,
            is_pit_in=False,
            is_pit_out=False,
            is_neutralized=False,
            is_clean=True,
            gap_ahead_start=20.0,
            gap_ahead_finish=20.0,
            track_temp=22.0,
            air_temp=18.0,
            rainfall=rainfall,
            race_position_finish=1,
        )

    # Cross-stint resolution (driver pitted to stint 2) must be ignored completely.
    aci_cross = OnlineACI(alpha=0.20, step_size=0.04, horizon=5, wet_step_mult=3.0)
    aci_cross.register_bounds(1, 10, 90.0, 0.5, stint_number=1)
    aci_cross.resolve_if_present(
        _lap(rainfall=0, compound="HARD", lap_duration=98.0, stint_number=2)
    )
    assert aci_cross.q_hi == q_hi0
    assert aci_cross.q_lo == q_lo0

    # Same-stint slow miss widens upper bound q_hi by (1 - alpha/2) * step and tightens q_lo
    aci_dry.resolve_if_present(_lap(rainfall=0, compound="MEDIUM", lap_duration=94.0))
    aci_wet.resolve_if_present(_lap(rainfall=1, compound="INTERMEDIATE", lap_duration=94.0))
    assert (aci_dry.q_hi - q_hi0) == pytest.approx(aci_dry.step_size * 0.90)
    assert (aci_wet.q_hi - q_hi0) == pytest.approx(aci_wet.step_size * 3.0 * 0.90)
    assert (q_lo0 - aci_dry.q_lo) == pytest.approx(aci_dry.step_size * 0.10)


@pytest.mark.skipif(
    not (DATA_DIR / "2024_9472_Sakhir" / "laps.json").exists(),
    reason="Local OpenF1 snapshot cache not present in CI",
)
def test_fit_priors_physical_invariants_and_local_level_step() -> None:
    """Verify lag-1 dirty-air decay < 0.92, positive out-lap warmup, and rapid local-level jump."""
    train_races = [load_race(r, DATA_DIR) for r in RACES if r.session_key == 9472]
    priors = fit_priors(train_races)
    assert 0.45 <= priors.dirty_air_decay_rho < 0.92
    assert 0.5 <= priors.out_lap_penalty_s <= 5.0
    assert 0.002 <= priors.drift_var_per_lap <= 0.03

    m1 = HierarchicalOnlineForecaster(priors, pooling_mode="team_adaptive")
    b0 = FuelPersistenceForecaster(priors)
    m1.reset("TestCircuit")
    b0.reset("TestCircuit")

    # Simulate an abrupt 5.0s drying-track pace improvement from L2..3 (98s) to L4..5 (93s)
    for ln, dur in ((2, 98.0), (3, 98.0), (4, 93.0), (5, 93.0)):
        lp = LapRecord(
            session_key=1,
            year=2025,
            circuit="TestCircuit",
            driver_number=1,
            driver_code="VER",
            team_name="Red Bull",
            lap_number=ln,
            start_ts=1000.0 + ln * 95.0,
            finish_ts=1000.0 + ln * 95.0 + dur,
            lap_duration=dur,
            stint_number=1,
            compound="MEDIUM",
            stint_lap=ln,
            tyre_age=ln - 1,
            is_pit_in=False,
            is_pit_out=False,
            is_neutralized=False,
            is_clean=True,
            gap_ahead_start=20.0,
            gap_ahead_finish=20.0,
            track_temp=30.0,
            air_temp=22.0,
            rainfall=0,
            race_position_finish=1,
        )
        m1.observe(lp)
        b0.observe(lp)

    fc = m1.predict(1, 1)
    assert fc is not None
    assert abs(fc.mean - 93.0) < 0.8
