"""Derived replay-bundle export tests: schema validation, ex-ante separation, and round-trip."""

from __future__ import annotations

from dataclasses import replace

from f1_core.core.types import LapRecord, PitStopRecord, RaceData, RaceSpec
from f1_core.eval.export import (
    BUNDLE_SCHEMA_VERSION,
    BenchmarkCardMetric,
    BenchmarkManifestBundle,
    CaseStudyAuditBundle,
    CaseStudyIndexEntry,
    CaseStudySpec,
    export_case_study_bundle,
)
from f1_core.models.pace_bayes import PriorParams


def _dummy_priors() -> PriorParams:
    return PriorParams(
        fuel_burn_s_per_lap=0.06,
        dirty_air_amp_s=0.45,
        dirty_air_tau_s=1.6,
        dirty_air_decay_rho=0.80,
        track_temp_coef=0.01,
        obs_var=0.09,
        traffic_obs_var_extra=0.12,
        drift_var_per_lap=0.02,
        between_car_slope_var=0.001,
        forgetting_lambda=0.95,
        global_compound_slope_mean={"SOFT": 0.11, "MEDIUM": 0.07, "HARD": 0.04},
        global_compound_slope_var={"SOFT": 0.002, "MEDIUM": 0.0015, "HARD": 0.001},
        circuit_compound_slope_mean={},
        circuit_compound_slope_var={},
        compound_pace_offset_vs_medium={"SOFT": -0.35, "MEDIUM": 0.0, "HARD": 0.35},
        b0_horizon_std={1: 0.6, 3: 0.8, 5: 1.0, 10: 1.4},
        b1_horizon_std={1: 0.55, 3: 0.75, 5: 0.95, 10: 1.3},
        pit_lane_median_by_circuit={"TestCircuit": 22.0},
        pit_lane_global_median=22.0,
        pit_stop_std=0.6,
        out_lap_penalty_s=1.8,
        out_lap_penalty_std=0.6,
        sc_hazard_per_lap=0.015,
        vsc_hazard_per_lap=0.015,
    )


def _build_export_race() -> RaceData:
    spec = RaceSpec(
        session_key=9801,
        year=2025,
        circuit="TestCircuit",
        date="2025-07-01",
        split="holdout_2025",
    )
    drivers = [
        (1, "DRV1", "TeamA", "MEDIUM", 1000.0, 90.0),
        (2, "DRV2", "TeamA", "MEDIUM", 1001.2, 90.1),
        (3, "DRV3", "TeamB", "SOFT", 1002.4, 90.3),
        (4, "DRV4", "TeamB", "SOFT", 1003.6, 90.4),
    ]
    pit_plan = {1: (12, "HARD"), 2: (13, "HARD"), 3: (11, "HARD"), 4: (14, "MEDIUM")}
    total_laps = 24
    laps: list[LapRecord] = []
    pits: list[PitStopRecord] = []
    clock = {dn: t0 for dn, _, _, _, t0, _ in drivers}

    for ln in range(1, total_laps + 1):
        lap_entries: list[tuple[float, LapRecord]] = []
        for dn, code, team, start_comp, _, base_alpha in drivers:
            pit_lap, next_comp = pit_plan[dn]
            is_pit_in = ln == pit_lap
            is_pit_out = ln == pit_lap + 1
            if ln > pit_lap:
                stint_num = 2
                comp = next_comp
                stint_lap = ln - pit_lap
                tyre_age = stint_lap - 1
            else:
                stint_num = 1
                comp = start_comp
                stint_lap = ln
                tyre_age = ln - 1
            dur = base_alpha - 0.06 * ln + 0.06 * tyre_age
            if is_pit_in:
                dur += 19.5
            elif is_pit_out:
                dur += 2.5
            start_ts = clock[dn]
            finish_ts = start_ts + dur
            clock[dn] = finish_ts
            if is_pit_in:
                pits.append(
                    PitStopRecord(
                        session_key=9801,
                        year=2025,
                        circuit="TestCircuit",
                        driver_number=dn,
                        driver_code=code,
                        lap_number=ln,
                        pit_ts=finish_ts - 16.0,
                        lane_duration=22.0,
                        stop_duration=2.5,
                        is_neutralized=False,
                        compound_before=start_comp,
                        compound_after=next_comp,
                        tyre_age_before=tyre_age,
                    )
                )
            lap_entries.append(
                (
                    finish_ts,
                    LapRecord(
                        session_key=9801,
                        year=2025,
                        circuit="TestCircuit",
                        driver_number=dn,
                        driver_code=code,
                        team_name=team,
                        lap_number=ln,
                        start_ts=start_ts,
                        finish_ts=finish_ts,
                        lap_duration=dur,
                        stint_number=stint_num,
                        compound=comp,
                        stint_lap=stint_lap,
                        tyre_age=tyre_age,
                        is_pit_in=is_pit_in,
                        is_pit_out=is_pit_out,
                        is_neutralized=False,
                        is_clean=ln >= 2 and not is_pit_in and not is_pit_out,
                        gap_ahead_start=30.0,
                        gap_ahead_finish=30.0,
                        track_temp=35.0,
                        air_temp=24.0,
                        rainfall=0,
                        race_position_finish=1,
                    ),
                )
            )
        lap_entries.sort(key=lambda item: (item[0], item[1].driver_number))
        for pos, (fin_ts, lp) in enumerate(lap_entries, start=1):
            gap_fin = 30.0 if pos == 1 else min(30.0, max(0.0, fin_ts - lap_entries[pos - 2][0]))
            laps.append(
                replace(
                    lp,
                    race_position_finish=pos,
                    gap_ahead_start=gap_fin,
                    gap_ahead_finish=gap_fin,
                )
            )
    laps.sort(key=lambda lp: (lp.finish_ts, lp.driver_number))
    pits.sort(key=lambda p: p.pit_ts)
    return RaceData(spec=spec, total_laps=total_laps, laps=laps, pits=pits)


def test_export_case_study_bundle_validates_and_roundtrips_json() -> None:
    """Exported case-study bundle separates scored actuals from simulated counterfactuals."""
    race = _build_export_race()
    priors = _dummy_priors()
    spec = CaseStudySpec(
        slug="2025_testcircuit",
        title="2025 Test GP",
        subtitle="Synthetic end-to-end replay export check",
        narrative_tag="SYNTHETIC_CHECK",
        session_key=9801,
        target_driver_number=1,
        decision_lap=9,
        actual_pit_lap=12,
        next_compound="HARD",
        candidate_pit_laps=(10, 11, 12, 13, 14),
    )
    bundle = export_case_study_bundle(race, spec, priors, n_rollouts=80, seed=19)

    assert bundle.schema_version == BUNDLE_SCHEMA_VERSION
    assert bundle.scored_section_tag == "SCORED_EX_ANTE_VS_ACTUAL"
    assert bundle.simulated_section_tag == "SIMULATED_COUNTERFACTUAL_NOT_OBSERVED"
    assert len(bundle.lap_timeline) == 24
    # Lap frames are captured at end-of-lap so all lead-lap cars have real gaps (not +90s).
    dec_frame = next(f for f in bundle.lap_timeline if f.lap_number == spec.decision_lap)
    assert dec_frame.cars[0].gap_to_leader_s == 0.0
    assert 0.1 < dec_frame.cars[1].gap_to_leader_s < 30.0
    assert len(bundle.scored_target_h5) >= 4
    assert len(bundle.regret_curve.options) == 5
    assert any(ev.kind == "PIT_STOP" for ev in bundle.key_events)

    raw_json = bundle.model_dump_json()
    reloaded = CaseStudyAuditBundle.model_validate_json(raw_json)
    assert reloaded == bundle

    manifest = BenchmarkManifestBundle(
        n_races_train=40,
        n_races_2025=24,
        n_races_2026=22,
        sim20_1000_rollouts_median_ms=1272.1,
        models=[
            BenchmarkCardMetric(
                model_id="ML-1 Pace+ACI",
                task="H=+5 Lap Pace & 80% Coverage",
                split_2025="CRPS 0.417 (-0.064), Cov80 0.869",
                split_2026="CRPS 0.599 (-0.104), Cov80 0.828",
                verdict="PASSED",
            )
        ],
        case_studies=[
            CaseStudyIndexEntry(
                slug=bundle.slug,
                title=bundle.title,
                subtitle=bundle.subtitle,
                narrative_tag=bundle.narrative_tag,
                filename=f"case_{bundle.slug}.json",
                year=bundle.year,
                circuit=bundle.circuit,
                target_driver_code=bundle.target_driver_code,
            )
        ],
    )
    assert BenchmarkManifestBundle.model_validate_json(manifest.model_dump_json()) == manifest
