"""Causal pit-hazard extraction, FIA two-compound rule, OOF calibration, and edge contracts."""

from __future__ import annotations

import math
from dataclasses import replace

import numpy as np
import pytest
from pydantic import ValidationError

from f1_core.core.types import LapRecord, PitStopRecord, RaceData, RaceSpec
from f1_core.models.pace_bayes import PriorParams
from f1_core.models.pit_policy import (
    ALL_FEATURES,
    COMPOUND_BASELINE_FEATURES,
    COMPOUND_FEATURES,
    DEFAULT_FIELD_HARD_PIT_SHARE,
    DEFAULT_FIELD_MEDIUM_PIT_SHARE,
    OWN_CAR_FEATURES,
    SIMPLE_FEATURES,
    PitHazardRow,
    PitPolicyBundle,
    PitPolicyFeatures,
    PitPolicyPrediction,
    _apply_two_compound_rule,
    build_pit_hazard_dataset,
    evaluate_compound_choice_benchmark,
    evaluate_pit_trigger_benchmark,
)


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
        global_compound_slope_mean={"SOFT": 0.09, "MEDIUM": 0.06, "HARD": 0.04},
        global_compound_slope_var={"SOFT": 0.002, "MEDIUM": 0.0015, "HARD": 0.001},
        circuit_compound_slope_mean={},
        circuit_compound_slope_var={},
        compound_pace_offset_vs_medium={"SOFT": -0.35, "MEDIUM": 0.0, "HARD": 0.35},
        b0_horizon_std={1: 0.6, 3: 0.8, 5: 1.0, 10: 1.4},
        b1_horizon_std={1: 0.55, 3: 0.75, 5: 0.95, 10: 1.3},
        pit_lane_median_by_circuit={"TestCircuit": 22.0},
        pit_lane_global_median=22.0,
        pit_stop_std=0.8,
        out_lap_penalty_s=1.5,
        out_lap_penalty_std=1.0,
        sc_hazard_per_lap=0.02,
        vsc_hazard_per_lap=0.02,
    )


def _sample_features(**overrides: float) -> PitPolicyFeatures:
    payload: dict[str, float] = {
        "tyre_age": 16.0,
        "stint_lap": 16.0,
        "stint_number": 1.0,
        "lap_fraction": 0.70,
        "laps_remaining": 15.0,
        "comp_soft": 0.0,
        "comp_medium": 1.0,
        "comp_hard": 0.0,
        "is_wet_compound": 0.0,
        "used_two_dry_compounds": 0.0,
        "m1_slope_mean": 0.07,
        "pace_drop_last_3": 0.45,
        "is_neutralized_now": 0.0,
        "rainfall": 0.0,
        "track_temp": 36.0,
        "race_position": 5.0,
        "gap_ahead_finish": 1.2,
        "gap_ahead_delta": -0.15,
        "stuck_in_traffic_laps": 3.0,
        "gap_behind_prev_lap": 2.4,
        "rival_ahead_pitted_recent": 0.0,
        "rival_behind_pitted_recent": 1.0,
        "teammate_pitted_recent": 0.0,
        "field_same_comp_pit_frac": 0.40,
        "rejoin_traffic_cars": 1.0,
        "used_soft": 0.0,
        "used_medium": 1.0,
        "used_hard": 0.0,
        "field_hard_pit_share": 0.50,
        "field_medium_pit_share": 0.35,
    }
    payload.update(overrides)
    return PitPolicyFeatures.model_validate(payload)


def _build_synthetic_race(
    session_key: int = 8801,
    split: str = "holdout_2025",
    total_laps: int = 20,
    pit_plan: dict[int, tuple[int, str]] | None = None,
) -> RaceData:
    """Build a deterministic 4-car synthetic race with optional scheduled pit stops.

    pit_plan maps driver_number -> (pit_in_lap, next_compound).
    """
    spec = RaceSpec(
        session_key=session_key,
        year=2025 if split != "train_2024" else 2024,
        circuit="TestCircuit",
        date="2025-06-01",
        split="train_2024" if split == "train_2024" else "holdout_2025",
    )
    plan = pit_plan if pit_plan is not None else {4: (5, "HARD")}
    drivers: list[tuple[int, str, str, str, float]] = [
        (1, "DRV1", "TeamA", "MEDIUM", 1000.0),
        (2, "DRV2", "TeamA", "MEDIUM", 1001.2),
        (3, "DRV3", "TeamB", "SOFT", 1002.6),
        (4, "DRV4", "TeamB", "SOFT", 1004.0),
    ]

    laps: list[LapRecord] = []
    pits: list[PitStopRecord] = []
    clock = {dn: t0 for dn, _, _, _, t0 in drivers}

    for ln in range(1, total_laps + 1):
        lap_entries: list[tuple[float, LapRecord]] = []
        for dn, code, team, start_comp, _ in drivers:
            pit_info = plan.get(dn)
            is_pit_in = pit_info is not None and ln == pit_info[0]
            is_pit_out = pit_info is not None and ln == pit_info[0] + 1
            if pit_info is not None and ln > pit_info[0]:
                stint_num = 2
                comp = pit_info[1]
                stint_lap = ln - pit_info[0]
                tyre_age = stint_lap - 1
            else:
                stint_num = 1
                comp = start_comp
                stint_lap = ln
                tyre_age = ln - 1

            base_dur = 90.0 - 0.06 * ln + 0.055 * tyre_age + 0.04 * dn
            if is_pit_in:
                dur = base_dur + 19.0
            elif is_pit_out:
                dur = base_dur + 3.5
            else:
                dur = base_dur

            start_ts = clock[dn]
            finish_ts = start_ts + dur
            clock[dn] = finish_ts

            if pit_info is not None and ln == pit_info[0]:
                pits.append(
                    PitStopRecord(
                        session_key=session_key,
                        year=spec.year,
                        circuit=spec.circuit,
                        driver_number=dn,
                        driver_code=code,
                        lap_number=ln,
                        pit_ts=finish_ts - 15.0,
                        lane_duration=22.0,
                        stop_duration=2.6,
                        is_neutralized=False,
                        compound_before=start_comp,
                        compound_after=pit_info[1],
                        tyre_age_before=tyre_age,
                    )
                )

            lap_entries.append(
                (
                    finish_ts,
                    LapRecord(
                        session_key=session_key,
                        year=spec.year,
                        circuit=spec.circuit,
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
                        track_temp=34.0 + 0.1 * ln,
                        air_temp=23.0,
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


def test_pit_hazard_dataset_strictly_causal_under_future_mutation() -> None:
    """Mutating lap t+1 pit stops and laps > t leaves lap t PitHazardRow features bit-identical."""
    priors = _dummy_priors()
    cutoff_lap = 10

    race_orig = _build_synthetic_race(
        session_key=8801,
        total_laps=20,
        pit_plan={4: (5, "HARD")},
    )

    mutated_laps: list[LapRecord] = []
    for lp in race_orig.laps:
        if lp.lap_number == cutoff_lap + 1 and lp.driver_number in (1, 2):
            new_dur = lp.lap_duration + 21.0
            mutated_laps.append(
                replace(
                    lp,
                    is_pit_in=True,
                    is_clean=False,
                    lap_duration=new_dur,
                    finish_ts=lp.start_ts + new_dur,
                    track_temp=55.0,
                    rainfall=1,
                    is_neutralized=True,
                )
            )
        elif lp.lap_number >= cutoff_lap + 2 and lp.driver_number in (1, 2):
            fitted = "HARD" if lp.driver_number == 1 else "SOFT"
            stint_lap = lp.lap_number - (cutoff_lap + 1)
            new_dur = lp.lap_duration + (4.0 if stint_lap == 1 else -1.5)
            mutated_laps.append(
                replace(
                    lp,
                    stint_number=2,
                    compound=fitted,
                    stint_lap=stint_lap,
                    tyre_age=stint_lap - 1,
                    is_pit_out=stint_lap == 1,
                    is_clean=stint_lap > 1,
                    start_ts=lp.start_ts + 21.0,
                    lap_duration=new_dur,
                    finish_ts=lp.start_ts + 21.0 + new_dur,
                    track_temp=55.0,
                    rainfall=1,
                )
            )
        elif lp.lap_number > cutoff_lap:
            mutated_laps.append(
                replace(
                    lp,
                    track_temp=58.0,
                    rainfall=1,
                    is_neutralized=True,
                )
            )
        else:
            mutated_laps.append(lp)

    mutated_laps.sort(key=lambda lp: (lp.finish_ts, lp.driver_number))
    mutated_pits = [
        *race_orig.pits,
        PitStopRecord(
            session_key=8801,
            year=2025,
            circuit="TestCircuit",
            driver_number=1,
            driver_code="DRV1",
            lap_number=cutoff_lap + 1,
            pit_ts=2000.0,
            lane_duration=22.0,
            stop_duration=2.5,
            is_neutralized=True,
            compound_before="MEDIUM",
            compound_after="HARD",
            tyre_age_before=cutoff_lap,
        ),
    ]
    race_mut = RaceData(
        spec=race_orig.spec,
        total_laps=race_orig.total_laps,
        laps=mutated_laps,
        pits=mutated_pits,
    )

    rows_orig = build_pit_hazard_dataset([race_orig], priors)
    rows_mut = build_pit_hazard_dataset([race_mut], priors)

    orig_up_to_t = {
        (r.driver_code, r.lap_number): r for r in rows_orig if r.lap_number <= cutoff_lap
    }
    mut_up_to_t = {(r.driver_code, r.lap_number): r for r in rows_mut if r.lap_number <= cutoff_lap}
    assert set(orig_up_to_t.keys()) == set(mut_up_to_t.keys())
    assert len(orig_up_to_t) > 0

    for key, r_orig in orig_up_to_t.items():
        r_mut = mut_up_to_t[key]
        assert r_orig.features == r_mut.features
        np.testing.assert_array_equal(r_orig.simple_x, r_mut.simple_x)
        np.testing.assert_array_equal(r_orig.own_x, r_mut.own_x)
        np.testing.assert_array_equal(r_orig.full_x, r_mut.full_x)
        np.testing.assert_array_equal(r_orig.compound_x, r_mut.compound_x)

    # Confirm default field pit shares apply before lap 6 out-lap finishes, then update to HARD=1.0.
    drv1_lap4 = orig_up_to_t[("DRV1", 4)]
    assert drv1_lap4.features.field_hard_pit_share == pytest.approx(DEFAULT_FIELD_HARD_PIT_SHARE)
    assert drv1_lap4.features.field_medium_pit_share == pytest.approx(
        DEFAULT_FIELD_MEDIUM_PIT_SHARE
    )
    drv1_lap8 = orig_up_to_t[("DRV1", 8)]
    assert drv1_lap8.features.field_hard_pit_share == pytest.approx(1.0)
    assert drv1_lap8.features.field_medium_pit_share == pytest.approx(0.0)

    # Confirm the future mutation actually flipped ground-truth labels at lap t.
    assert orig_up_to_t[("DRV1", cutoff_lap)].y_pits_next_lap == 0
    assert orig_up_to_t[("DRV1", cutoff_lap)].next_compound is None
    assert mut_up_to_t[("DRV1", cutoff_lap)].y_pits_next_lap == 1
    assert mut_up_to_t[("DRV1", cutoff_lap)].next_compound == "HARD"
    assert mut_up_to_t[("DRV2", cutoff_lap)].y_pits_next_lap == 1
    assert mut_up_to_t[("DRV2", cutoff_lap)].next_compound == "SOFT"


def _build_training_rows_for_bundle(seed: int = 11) -> list[PitHazardRow]:
    """Generate deterministic PitHazardRows covering pit/non-pit and all 3 dry next compounds."""
    rng = np.random.default_rng(seed)
    rows: list[PitHazardRow] = []

    for idx in range(240):
        pit_flag = 1 if idx < 120 else 0
        current_comp = ("SOFT", "MEDIUM", "HARD")[idx % 3]
        laps_rem = float(rng.uniform(8.0, 42.0))
        lap_frac = float(np.clip(1.0 - laps_rem / 55.0, 0.05, 0.95))
        used_two = 1.0 if idx % 4 == 0 else 0.0

        next_comp: str | None = None
        if pit_flag == 1:
            # Ensure MEDIUM -> MEDIUM, MEDIUM -> HARD, and MEDIUM -> SOFT all appear in training.
            mod = idx % 6
            if mod in (0, 1):
                next_comp = "MEDIUM"
            elif mod in (2, 3):
                next_comp = "HARD"
            else:
                next_comp = "SOFT"

        feats = _sample_features(
            tyre_age=float(rng.uniform(14.0, 30.0) if pit_flag else rng.uniform(2.0, 14.0)),
            stint_lap=float(rng.uniform(5.0, 25.0)),
            stint_number=1.0 if used_two == 0.0 else 2.0,
            lap_fraction=lap_frac,
            laps_remaining=laps_rem,
            comp_soft=1.0 if current_comp == "SOFT" else 0.0,
            comp_medium=1.0 if current_comp == "MEDIUM" else 0.0,
            comp_hard=1.0 if current_comp == "HARD" else 0.0,
            used_two_dry_compounds=used_two,
            used_soft=1.0 if current_comp == "SOFT" or used_two == 1.0 else 0.0,
            used_medium=1.0 if current_comp == "MEDIUM" else 0.0,
            used_hard=1.0 if current_comp == "HARD" else 0.0,
            m1_slope_mean=float(rng.uniform(0.03, 0.11)),
            track_temp=float(rng.uniform(24.0, 46.0)),
            field_hard_pit_share=float(rng.uniform(0.1, 0.8)),
            field_medium_pit_share=float(rng.uniform(0.1, 0.7)),
        )
        rows.append(
            PitHazardRow(
                race_label="2024_TestCircuit",
                split="train_2024",
                driver_code=f"D{idx % 10}",
                stint_key=f"100_{idx % 20}_{1 + (idx % 2)}",
                lap_number=5 + (idx % 40),
                y_pits_next_lap=pit_flag,
                simple_x=feats.to_simple_array(),
                own_x=feats.to_own_array(),
                full_x=feats.to_full_array(),
                next_compound=next_comp,
                compound_x=feats.to_compound_array(),
                features=feats,
            )
        )
    return rows


def test_two_compound_rule_enforced_by_pit_policy_bundle() -> None:
    """Late stop without two compounds used must zero out current compound and renormalize."""
    train_rows = _build_training_rows_for_bundle(seed=11)
    bundle = PitPolicyBundle.fit(train_rows)

    feats_noncompliant_late = _sample_features(
        used_two_dry_compounds=0.0,
        comp_soft=0.0,
        comp_medium=1.0,
        comp_hard=0.0,
        used_soft=0.0,
        used_medium=1.0,
        used_hard=0.0,
        laps_remaining=15.0,
    )
    assert feats_noncompliant_late.to_simple_array().shape == (len(SIMPLE_FEATURES),)
    assert feats_noncompliant_late.to_own_array().shape == (len(OWN_CAR_FEATURES),)
    assert feats_noncompliant_late.to_full_array().shape == (len(ALL_FEATURES),)
    assert feats_noncompliant_late.to_compound_array().shape == (len(COMPOUND_FEATURES),)
    assert feats_noncompliant_late.to_compound_baseline_array().shape == (
        len(COMPOUND_BASELINE_FEATURES),
    )

    default_pred = bundle.predict(feats_noncompliant_late)
    raw_pred = bundle.predict(feats_noncompliant_late, enforce_two_compound_rule=False)
    enforced_pred = bundle.predict(feats_noncompliant_late, enforce_two_compound_rule=True)

    assert default_pred == raw_pred
    assert isinstance(enforced_pred, PitPolicyPrediction)
    assert 0.0 <= enforced_pred.pit_next_lap_prob <= 1.0
    assert raw_pred.next_compound_probs["MEDIUM"] > 0.0
    assert enforced_pred.next_compound_probs["MEDIUM"] == 0.0
    assert set(enforced_pred.next_compound_probs.keys()) == {"SOFT", "MEDIUM", "HARD"}
    assert sum(enforced_pred.next_compound_probs.values()) == pytest.approx(1.0, abs=1e-9)
    assert enforced_pred.recommended_next_compound in ("SOFT", "HARD")

    # Relative probability ratio between remaining legal compounds is preserved.
    raw_soft_hard = raw_pred.next_compound_probs["SOFT"] + raw_pred.next_compound_probs["HARD"]
    assert enforced_pred.next_compound_probs["SOFT"] == pytest.approx(
        raw_pred.next_compound_probs["SOFT"] / raw_soft_hard, abs=1e-9
    )
    assert enforced_pred.next_compound_probs["HARD"] == pytest.approx(
        raw_pred.next_compound_probs["HARD"] / raw_soft_hard, abs=1e-9
    )

    # Already compliant driver or early stop (> 25 laps remaining) retains MEDIUM probability.
    feats_compliant = _sample_features(
        used_two_dry_compounds=1.0,
        comp_medium=1.0,
        laps_remaining=15.0,
    )
    pred_compliant = bundle.predict(feats_compliant, enforce_two_compound_rule=True)
    assert pred_compliant.next_compound_probs["MEDIUM"] > 0.0

    feats_early = _sample_features(
        used_two_dry_compounds=0.0,
        comp_medium=1.0,
        laps_remaining=35.0,
    )
    pred_early = bundle.predict(feats_early, enforce_two_compound_rule=True)
    assert pred_early.next_compound_probs["MEDIUM"] > 0.0

    # Active rainfall suspends the FIA dry two-compound rule even when enforcement is enabled.
    feats_rain = _sample_features(
        used_two_dry_compounds=0.0,
        comp_medium=1.0,
        laps_remaining=15.0,
        rainfall=1.0,
    )
    pred_rain = bundle.predict(feats_rain, enforce_two_compound_rule=True)
    assert pred_rain.next_compound_probs["MEDIUM"] > 0.0


def test_pydantic_validation_rejects_nan_bad_probs_and_extra_fields() -> None:
    """PitPolicyFeatures and PitPolicyPrediction reject NaN, out-of-range values, and extras."""
    valid_feats = _sample_features()
    base_payload = valid_feats.model_dump()

    with pytest.raises(ValidationError):
        PitPolicyFeatures.model_validate({**base_payload, "m1_slope_mean": math.nan})
    with pytest.raises(ValidationError):
        PitPolicyFeatures.model_validate({**base_payload, "track_temp": math.inf})
    with pytest.raises(ValidationError):
        PitPolicyFeatures.model_validate({**base_payload, "lap_fraction": 1.25})
    with pytest.raises(ValidationError):
        PitPolicyFeatures.model_validate({**base_payload, "field_hard_pit_share": -0.05})
    with pytest.raises(ValidationError):
        PitPolicyFeatures.model_validate({**base_payload, "field_medium_pit_share": 1.1})
    with pytest.raises(ValidationError):
        PitPolicyFeatures.model_validate({**base_payload, "used_soft": 1.5})
    with pytest.raises(ValidationError):
        PitPolicyFeatures.model_validate({**base_payload, "tyre_age": -1.0})
    with pytest.raises(ValidationError):
        PitPolicyFeatures.model_validate({**base_payload, "unexpected_extra": 1.0})
    frozen_field = "tyre_age"
    with pytest.raises(ValidationError):
        setattr(valid_feats, frozen_field, 99.0)

    valid_pred = PitPolicyPrediction(
        pit_next_lap_prob=0.25,
        next_compound_probs={"SOFT": 0.1, "MEDIUM": 0.3, "HARD": 0.6},
        recommended_next_compound="HARD",
    )
    assert valid_pred.recommended_next_compound == "HARD"

    with pytest.raises(ValidationError):
        PitPolicyPrediction(
            pit_next_lap_prob=1.2,
            next_compound_probs={"SOFT": 0.1, "MEDIUM": 0.3, "HARD": 0.6},
            recommended_next_compound="HARD",
        )
    with pytest.raises(ValidationError):
        PitPolicyPrediction(
            pit_next_lap_prob=math.nan,
            next_compound_probs={"SOFT": 0.1, "MEDIUM": 0.3, "HARD": 0.6},
            recommended_next_compound="HARD",
        )
    with pytest.raises(ValidationError):
        PitPolicyPrediction(
            pit_next_lap_prob=0.3,
            next_compound_probs={"SOFT": 0.2, "MEDIUM": 0.2, "HARD": 0.2},
            recommended_next_compound="HARD",
        )
    with pytest.raises(ValidationError):
        PitPolicyPrediction(
            pit_next_lap_prob=0.3,
            next_compound_probs={"SOFT": math.nan, "MEDIUM": 0.5, "HARD": 0.5},
            recommended_next_compound="HARD",
        )
    with pytest.raises(ValidationError):
        PitPolicyPrediction(
            pit_next_lap_prob=0.3,
            next_compound_probs={"SOFT": -0.1, "MEDIUM": 0.5, "HARD": 0.6},
            recommended_next_compound="HARD",
        )
    with pytest.raises(ValidationError):
        PitPolicyPrediction(
            pit_next_lap_prob=0.3,
            next_compound_probs={"SOFT": 0.5, "MEDIUM": 0.5},
            recommended_next_compound="SOFT",
        )
    with pytest.raises(ValidationError):
        PitPolicyPrediction.model_validate(
            {
                "pit_next_lap_prob": 0.3,
                "next_compound_probs": {"SOFT": 0.2, "MEDIUM": 0.3, "HARD": 0.5},
                "recommended_next_compound": "HARD",
                "extra_field": True,
            }
        )


def test_spike_and_compound_benchmark_run_on_synthetic_races() -> None:
    """run_pit_policy_spike and evaluate_compound_choice_benchmark run cleanly end-to-end."""
    priors = _dummy_priors()
    train_races = [
        _build_synthetic_race(
            session_key=8901,
            split="train_2024",
            total_laps=22,
            pit_plan={1: (10, "HARD"), 2: (12, "SOFT"), 3: (9, "MEDIUM"), 4: (14, "HARD")},
        ),
        _build_synthetic_race(
            session_key=8902,
            split="train_2024",
            total_laps=22,
            pit_plan={1: (11, "MEDIUM"), 2: (13, "HARD"), 3: (8, "HARD"), 4: (15, "SOFT")},
        ),
    ]
    eval_races = [
        _build_synthetic_race(
            session_key=8903,
            split="holdout_2025",
            total_laps=22,
            pit_plan={1: (10, "HARD"), 2: (12, "MEDIUM"), 3: (9, "SOFT"), 4: (14, "HARD")},
        )
    ]

    spike_out = evaluate_pit_trigger_benchmark(train_races, {"holdout_2025": eval_races}, priors)
    assert isinstance(spike_out["n_train_car_laps"], int)
    assert isinstance(spike_out["train_pit_rate"], float)
    spike_splits = spike_out["splits"]
    assert isinstance(spike_splits, dict)
    holdout_spike = spike_splits["holdout_2025"]
    for key in (
        "BaseRate",
        "PB0_SimpleLogistic",
        "PM1_OwnCarGBDT",
        "PM2_MultiAgentGBDT",
        "boot_pm2_minus_pb0",
        "boot_pm2_minus_pm1",
        "top_features_pr_auc_drop",
    ):
        assert key in holdout_spike

    comp_out = evaluate_compound_choice_benchmark(train_races, {"holdout_2025": eval_races}, priors)
    assert comp_out["n_train_dry_pits"] == 8
    comp_splits = comp_out["splits"]
    assert isinstance(comp_splits, dict)
    holdout_comp = comp_splits["holdout_2025"]
    assert holdout_comp["n_dry_pits"] == 4
    for model_key in (
        "BaseRate",
        "CB0_CompoundRuleLogistic",
        "CM1_CompoundGBDT",
        "CM1_CompoundGBDT_RuleEnforced",
    ):
        metrics = holdout_comp[model_key]
        assert metrics["logloss"] >= 0.0
        assert 0.0 <= metrics["brier"] <= 2.0
        assert 0.0 <= metrics["top1_accuracy"] <= 1.0

    boot = holdout_comp["boot_cm1_minus_cb0"]
    assert boot["logloss_ci95_lo"] <= boot["logloss_ci95_hi"]
    perm_list = holdout_comp["permutation_importance_logloss_increase"]
    assert len(perm_list) == len(COMPOUND_FEATURES)


def test_grouped_oof_calibration_fits_on_multi_race_rows_and_preserves_bounds() -> None:
    """Multi-race training fits Platt and temperature calibrators without violating bounds."""
    base_rows = _build_training_rows_for_bundle(seed=17)
    multi_race_rows = [
        replace(r, race_label=f"2024_Circuit{idx % 5}") for idx, r in enumerate(base_rows)
    ]
    bundle = PitPolicyBundle.fit(multi_race_rows)

    assert 0.25 <= bundle.pit_logit_scale <= 3.0
    assert -3.0 <= bundle.pit_logit_bias <= 3.0
    assert 0.5 <= bundle.compound_temperature <= 4.0

    pred = bundle.predict(multi_race_rows[0].features)
    assert 0.0 <= pred.pit_next_lap_prob <= 1.0
    assert sum(pred.next_compound_probs.values()) == pytest.approx(1.0, abs=1e-9)

    x_full = np.vstack([r.full_x for r in multi_race_rows[:20]])
    batch_pit = bundle.predict_pit_proba_full(x_full)
    assert batch_pit[0] == pytest.approx(pred.pit_next_lap_prob, abs=1e-9)

    x_comp = np.vstack([r.compound_x for r in multi_race_rows[:20]])
    batch_comp = bundle.predict_compound_proba_ml(x_comp)
    assert batch_comp[0].sum() == pytest.approx(1.0, abs=1e-9)
    assert batch_comp[0, 0] == pytest.approx(pred.next_compound_probs["SOFT"], abs=1e-9)


def test_wet_race_two_compound_exemption_and_pit_record_compound_after() -> None:
    """Wet compounds exempt cars from dry 2-compound zeroing and PitStopRecord wins over lap."""
    raw = {"SOFT": 0.2, "MEDIUM": 0.5, "HARD": 0.3}
    wet_exempt_feats = _sample_features(
        comp_medium=1.0,
        comp_soft=0.0,
        comp_hard=0.0,
        used_two_dry_compounds=0.0,
        laps_remaining=10.0,
        used_wet_compound_ever=1.0,
    )
    assert _apply_two_compound_rule(raw, wet_exempt_feats) == raw

    race = _build_synthetic_race(session_key=8911, total_laps=18, pit_plan={4: (8, "HARD")})
    # Simulate an out-lap labeled differently (e.g. incomplete stint) while PitStopRecord has SOFT.
    patched_laps = [
        replace(lp, compound="MEDIUM") if (lp.driver_number == 4 and lp.lap_number >= 9) else lp
        for lp in race.laps
    ]
    patched_pits = [
        replace(p, compound_after="SOFT") if p.driver_number == 4 else p for p in race.pits
    ]
    patched_race = RaceData(
        spec=race.spec,
        total_laps=race.total_laps,
        laps=patched_laps,
        pits=patched_pits,
        neutralized=race.neutralized,
    )
    rows = build_pit_hazard_dataset([patched_race], _dummy_priors())
    target_row = next(r for r in rows if r.driver_code == "DRV4" and r.lap_number == 7)
    assert target_row.y_pits_next_lap == 1
    assert target_row.next_compound == "SOFT"
