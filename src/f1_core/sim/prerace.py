"""Pre-race full Grand Prix simulator built strictly from Free Practice and Qualifying.

Combines:
1. Saturday Qualifying grid order (or Practice single-lap pace when Qualifying is unavailable).
2. Friday Practice 2 long-run pace and tyre wear slopes (Empirical-Bayes shrunk toward team
   and compound priors so drivers without a long run borrow strength cleanly).
3. Trained ML-2A pit trigger, ML-2B compound selector, ML-3A overtake odds, and SC-HAWKES
   lap-varying Safety Car hazard across 400 coupled 20-car Monte Carlo race rollouts.

Uses zero Sunday race laps, zero race pit stops, and zero post-race hindsight.
"""

from __future__ import annotations

import json
import math
import statistics
import time
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
from pydantic import BaseModel, ConfigDict

if TYPE_CHECKING:
    from f1_core.models.neural_research_v4 import PairwiseSetTransformerBundle

from f1_core.models.dnf_hazard import DNFHazardModelBundle, _canonical_team
from f1_core.models.pit_policy import DryCompound
from f1_core.models.practice import (
    FEATURED_PRACTICE_DIRS,
    PracticeIntelligenceBundle,
    build_practice_bundle,
)
from f1_core.models.prerace_priors import CausalFormSnapshot, CircuitPreRacePriors
from f1_core.models.qualifying import QualifyingIntelligenceBundle
from f1_core.models.sc_timing import (
    NeuralHawkesBundle,
    SafetyCarForecast,
    SCTimingModelBundle,
    load_sc_timing_bundle,
)
from f1_core.sim.grid import (
    JointStrategyOption,
    SimCalibrationParams,
    SimCarInitialState,
    SimInitialGrid,
    SimPerturbation,
)
from f1_core.sim.rust_accel import forecast_live_field_rust, is_rust_available, sweep_joint_rust
from f1_core.sim.sim20 import FIA_POINTS_TABLE


class PreRaceDriverForecast(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    grid_position: int
    driver_number: int
    driver_code: str
    team_name: str
    start_compound: str
    fp2_long_run_pace_s: float | None = None
    fp2_wear_slope_s: float
    expected_finish_pos: float
    expected_points: float
    prob_win: float
    prob_podium: float
    prob_points: float
    p10_finish_pos: int
    p50_finish_pos: int
    p90_finish_pos: int
    grid_delta: float


class PreRaceSimulationBundle(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    slug: str
    year: int
    circuit: str
    total_laps: int
    data_source_label: str
    n_rollouts: int
    runtime_ms: float
    pole_driver_code: str
    sc_forecast: SafetyCarForecast
    driver_forecasts: list[PreRaceDriverForecast]
    pole_strategies: list[JointStrategyOption]
    prerace_grid: SimInitialGrid


def build_prerace_grid(
    *,
    practice: PracticeIntelligenceBundle,
    qualifying: QualifyingIntelligenceBundle | None,
    circuit_priors: SimInitialGrid,
    sc_timing: SCTimingModelBundle,
    start_compound: DryCompound = "MEDIUM",
    rainfall: int = 0,
    quali_elasticity: float = 0.68,
    circuit_prerace_priors: CircuitPreRacePriors | None = None,
    use_circuit_retention: bool = True,
    form_snapshot: CausalFormSnapshot | None = None,
    form_weight: float = 0.0,
    neural_hawkes: NeuralHawkesBundle | None = None,
) -> tuple[SimInitialGrid, str, dict[int, float | None]]:
    """Build a strictly causal Lap-0 starting grid from Practice 2 and Qualifying only."""
    fp2_by_drv = {row.driver_number: row for row in practice.standings}
    long_run_by_drv: dict[int, tuple[float, float]] = {}
    team_lr_paces: dict[str, list[float]] = {}
    team_lr_degs: dict[str, list[float]] = {}

    for lr in practice.long_runs:
        # Normalize each FP2 long run to Medium-equivalent pace so Soft runs stay comparable
        comp_adj = float(circuit_priors.compound_offset_vs_medium.get(lr.compound, 0.0))
        norm_pace = lr.fuel_adj_pace_s - comp_adj
        team_lr_paces.setdefault(lr.team_name, []).append(norm_pace)
        team_lr_degs.setdefault(lr.team_name, []).append(lr.deg_slope_s_per_lap)
        if lr.driver_number not in long_run_by_drv:
            long_run_by_drv[lr.driver_number] = (norm_pace, lr.deg_slope_s_per_lap)

    all_lr_paces = [
        lr.fuel_adj_pace_s - float(circuit_priors.compound_offset_vs_medium.get(lr.compound, 0.0))
        for lr in practice.long_runs
    ]
    field_med_lr = (
        float(statistics.median(all_lr_paces))
        if all_lr_paces
        else float(statistics.median(r.best_lap_s for r in practice.standings) + 5.0)
    )
    comp_prior_deg = circuit_priors.pooled_compound_slope_mean.get(start_compound, 0.065)

    if qualifying is not None and len(qualifying.cutoffs.standings) >= 10:
        source_label = "Qualifying grid + FP2 long runs"
        ordered_grid = [
            (
                row.position,
                row.driver_number,
                row.driver_code,
                row.team_name,
                row.gap_to_pole_s,
            )
            for row in qualifying.cutoffs.standings[:20]
        ]
    else:
        source_label = "FP2 pace order + FP2 long runs"
        ordered_grid = [
            (
                row.position,
                row.driver_number,
                row.driver_code,
                row.team_name,
                row.gap_to_best_s,
            )
            for row in practice.standings[:20]
        ]

    # Equal-fuel Qualifying pace anchors base speed; FP2 long-run residual (clipped against unknown
    # Friday fuel loads) adjusts race trim and compound wear conservatively.
    med_quali_gap = (
        float(statistics.median([row[4] for row in ordered_grid])) if ordered_grid else 0.9
    )
    ret_mult = (
        circuit_prerace_priors.elasticity_multiplier(practice.circuit)
        if (circuit_prerace_priors is not None and use_circuit_retention)
        else 1.0
    )
    eff_elasticity = quali_elasticity * ret_mult
    base_by_drv = {c.driver_number: c for c in circuit_priors.cars}
    cars: list[SimCarInitialState] = []
    raw_fp2_lr_map: dict[int, float | None] = {}
    raw_fp2_by_drv = {lr.driver_number: lr.mean_lap_s for lr in practice.long_runs}

    for grid_pos, dn, code, team, quali_gap in ordered_grid:
        fp2_row = fp2_by_drv.get(dn)
        lr_tuple = long_run_by_drv.get(dn)
        team_paces = team_lr_paces.get(team, [])
        team_degs = team_lr_degs.get(team, [])
        raw_fp2_lr_map[dn] = raw_fp2_by_drv.get(dn)

        # Qualifying equal-fuel race-pace anchor (calibrated elasticity to qualifying gap)
        quali_anchor = field_med_lr + eff_elasticity * (quali_gap - med_quali_gap)
        if lr_tuple is not None:
            own_lr, own_deg = lr_tuple
            team_p = float(statistics.mean(team_paces)) if team_paces else own_lr
            fp2_blend = 0.6 * own_lr + 0.4 * team_p
            # Clip FP2-vs-Quali residual (+/-0.35s) so unknown Friday fuel cannot hijack the grid
            fp2_resid = float(np.clip(fp2_blend - quali_anchor, -0.35, 0.35))
            alpha_mean = quali_anchor + 0.30 * fp2_resid
            deg_resid = float(np.clip(own_deg - comp_prior_deg, -0.02, 0.025))
            beta_raw = comp_prior_deg + 0.35 * deg_resid
        elif team_paces:
            fp2_resid = float(
                np.clip(float(statistics.mean(team_paces)) - quali_anchor, -0.30, 0.30)
            )
            alpha_mean = quali_anchor + 0.25 * fp2_resid
            deg_resid = (
                float(np.clip(float(statistics.mean(team_degs)) - comp_prior_deg, -0.015, 0.02))
                if team_degs
                else 0.0
            )
            beta_raw = comp_prior_deg + 0.25 * deg_resid
        else:
            alpha_mean = quali_anchor
            beta_raw = comp_prior_deg

        if form_snapshot is not None and form_weight > 0.0:
            d_off = form_snapshot.driver_pace_offset_s.get(code.upper(), 0.0)
            t_off = form_snapshot.team_pace_offset_s.get(_canonical_team(team), 0.0)
            alpha_mean += form_weight * (0.5 * d_off + 0.5 * t_off)

        alpha_clean = float(np.clip(alpha_mean, 65.0, 125.0))
        beta_clean = float(np.clip(beta_raw, comp_prior_deg * 0.75, comp_prior_deg * 1.30))
        prior_car = base_by_drv.get(dn)
        st_speed_raw = (
            fp2_row.top_speed_kph
            if (fp2_row is not None and fp2_row.top_speed_kph is not None)
            else (prior_car.st_speed_kph if prior_car is not None else 318.0)
        )
        st_speed = float(np.clip(st_speed_raw, 180.0, 380.0))
        start_off = float(circuit_priors.compound_offset_vs_medium.get(start_compound, 0.0))

        # Realistic staggered grid start offset (0.24s per grid slot)
        cars.append(
            SimCarInitialState(
                driver_number=dn,
                driver_code=code,
                team_name=team,
                lap_number=1,
                cum_time_s=round((grid_pos - 1) * 0.24, 3),
                compound=start_compound,
                tyre_age=0,
                stint_number=1,
                stops_completed=0,
                used_soft=(start_compound == "SOFT"),
                used_medium=(start_compound == "MEDIUM"),
                used_hard=(start_compound == "HARD"),
                used_wet_ever=(rainfall > 0),
                start_compound=start_compound,
                alpha_mean=round(alpha_clean, 3),
                alpha_std=0.42,
                beta_mean=round(beta_clean, 4),
                beta_std=0.022,
                alpha_beta_cov=0.0,
                unserved_penalty_s=0.0,
                has_unserved_drive_through=False,
                st_speed_kph=round(float(st_speed), 1),
                pace_drop_last_3=0.0,
                stuck_in_traffic_laps=0,
                last_pit_lap=0,
                latent_pace_s=round(float(np.clip(alpha_clean - start_off, 55.0, 140.0)), 3),
            )
        )

    sc_rate = sc_timing.circuit_sc_rates.get(practice.circuit, sc_timing.global_lap_rate)
    nh_bundle = neural_hawkes if neural_hawkes is not None else NeuralHawkesBundle.load()
    nh_hazards = (
        nh_bundle.forecast_future_hazards(
            sc_timing,
            circuit=practice.circuit,
            current_lap=0,
            total_laps=circuit_priors.total_laps,
            rainfall=1 if rainfall > 0 else 0,
            prev_sc_count=0,
            laps_since_last_sc=None,
        )
        if nh_bundle is not None
        else []
    )
    prerace_grid = circuit_priors.model_copy(
        update={
            "decision_lap": 1,
            "rainfall": rainfall,
            "is_neutralized_now": False,
            "laps_since_neutralized": 12,
            "circuit_sc_rate": round(sc_rate, 5),
            "sc_base_per_lap": round(sc_rate, 5),
            "neural_sc_lap_hazards": nh_hazards,
            "cars": cars,
        }
    )
    return prerace_grid, source_label, raw_fp2_lr_map


def simulate_prerace_full_gp(
    *,
    practice: PracticeIntelligenceBundle,
    qualifying: QualifyingIntelligenceBundle | None,
    circuit_priors: SimInitialGrid,
    sc_timing: SCTimingModelBundle,
    start_compound: DryCompound = "MEDIUM",
    rainfall: int = 0,
    n_rollouts: int = 400,
    seed: int = 42,
    dnf_hazard: DNFHazardModelBundle | None = None,
    sim_cal: SimCalibrationParams | None = None,
    circuit_prerace_priors: CircuitPreRacePriors | None = None,
    form_snapshot: CausalFormSnapshot | None = None,
    models_json_override: str | None = None,
    neural_hawkes: NeuralHawkesBundle | None = None,
    prerace_set_v4: PairwiseSetTransformerBundle | None = None,
    race_dir: Path | None = None,
    include_pole_strategies: bool = True,
) -> PreRaceSimulationBundle:
    """Run a coupled 20-car Lap 1..Finish pre-race simulation with conserved finish odds."""
    t0 = time.perf_counter()
    cal = sim_cal if sim_cal is not None else SimCalibrationParams()
    nh_bundle = neural_hawkes if neural_hawkes is not None else NeuralHawkesBundle.load()
    grid, source_label, raw_fp2_lr_map = build_prerace_grid(
        practice=practice,
        qualifying=qualifying,
        circuit_priors=circuit_priors,
        sc_timing=sc_timing,
        start_compound=start_compound,
        rainfall=rainfall,
        quali_elasticity=cal.prerace_quali_elasticity,
        circuit_prerace_priors=circuit_prerace_priors,
        use_circuit_retention=cal.prerace_use_circuit_ret,
        form_snapshot=form_snapshot,
        form_weight=cal.prerace_elo_weight,
        neural_hawkes=nh_bundle,
    )
    sc_forecast = sc_timing.forecast(
        circuit=grid.circuit,
        current_lap=0,
        total_laps=grid.total_laps,
        rainfall=rainfall,
        prev_sc_count=0,
        laps_since_last_sc=None,
        neural_hawkes=nh_bundle,
    )
    total_laps = grid.total_laps
    if models_json_override is not None and is_rust_available():
        live_fc = forecast_live_field_rust(
            grid,
            models_json_override=models_json_override,
            n_rollouts=n_rollouts,
            seed=seed,
        )
        fc_by_dn = {df.driver_number: df for df in live_fc.drivers}
        forecasts: list[PreRaceDriverForecast] = []
        for idx, car in enumerate(grid.cars):
            df = fc_by_dn[car.driver_number]
            grid_pos = idx + 1
            forecasts.append(
                PreRaceDriverForecast(
                    grid_position=grid_pos,
                    driver_number=car.driver_number,
                    driver_code=car.driver_code,
                    team_name=car.team_name,
                    start_compound=car.start_compound,
                    fp2_long_run_pace_s=raw_fp2_lr_map.get(car.driver_number),
                    fp2_wear_slope_s=round(car.beta_mean, 4),
                    expected_finish_pos=round(df.expected_finish_pos, 2),
                    expected_points=round(df.expected_points, 2),
                    prob_win=round(df.prob_win, 4),
                    prob_podium=round(df.prob_podium, 4),
                    prob_points=round(df.prob_points, 4),
                    p10_finish_pos=round(df.p10_finish_pos),
                    p50_finish_pos=round(df.p50_finish_pos),
                    p90_finish_pos=round(df.p90_finish_pos),
                    grid_delta=round(grid_pos - df.expected_finish_pos, 2),
                )
            )
        forecasts.sort(key=lambda f: f.expected_finish_pos)
        pole_car = grid.cars[0]
        pole_strategies: list[JointStrategyOption] = []
        if include_pole_strategies:
            s1_laps = [
                max(10, int(total_laps * 0.25)),
                max(14, int(total_laps * 0.33)),
                max(18, int(total_laps * 0.42)),
            ]
            s2_laps = [max(28, int(total_laps * 0.60)), max(34, int(total_laps * 0.70))]
            pole_strategies = sweep_joint_rust(
                grid,
                pole_car.driver_number,
                stop1_laps=s1_laps,
                stop1_compounds=["HARD", "MEDIUM"],
                stop2_laps=s2_laps,
                stop2_compounds=["MEDIUM", "HARD"],
                models_json_override=models_json_override,
                n_rollouts=180,
                seed=seed,
                top_k=6,
                perturbation=SimPerturbation(),
            )
        dt_ms = (time.perf_counter() - t0) * 1000.0
        bundle = PreRaceSimulationBundle(
            slug=practice.slug,
            year=practice.year,
            circuit=practice.circuit,
            total_laps=total_laps,
            data_source_label=source_label,
            n_rollouts=n_rollouts,
            runtime_ms=round(dt_ms, 1),
            pole_driver_code=pole_car.driver_code,
            sc_forecast=sc_forecast,
            driver_forecasts=forecasts,
            pole_strategies=pole_strategies,
            prerace_grid=grid,
        )
        if prerace_set_v4 is not None:
            bundle = prerace_set_v4.refine_prerace_bundle(
                bundle,
                practice=practice,
                qualifying=qualifying,
                sc_timing=sc_timing,
                race_dir=race_dir,
                neural_hawkes=nh_bundle,
                circuit_prerace_priors=circuit_prerace_priors,
            )
        return bundle

    n_cars = len(grid.cars)
    total_laps = grid.total_laps
    rng = np.random.default_rng(seed)

    alpha_m = np.array([c.alpha_mean for c in grid.cars], dtype=np.float64)
    alpha_s = np.array([c.alpha_std for c in grid.cars], dtype=np.float64) * cal.alpha_std_scale
    beta_m = np.array([c.beta_mean for c in grid.cars], dtype=np.float64)
    beta_s = np.array([c.beta_std for c in grid.cars], dtype=np.float64) * cal.beta_std_scale
    init_cum = np.array([c.cum_time_s for c in grid.cars], dtype=np.float64)
    car_dnf_rates = np.array(
        [
            dnf_hazard.predict_car_dnf_per_lap(
                circuit=grid.circuit,
                team_name=c.team_name,
                lap=1,
                total_laps=grid.total_laps,
                rainfall=rainfall,
            )
            * cal.dnf_rate_scale
            if dnf_hazard is not None
            else 0.0
            for c in grid.cars
        ],
        dtype=np.float64,
    )

    comp_off = {
        "SOFT": float(grid.compound_offset_vs_medium.get("SOFT", -0.35)),
        "MEDIUM": float(grid.compound_offset_vs_medium.get("MEDIUM", 0.0)),
        "HARD": float(grid.compound_offset_vs_medium.get("HARD", 0.35)),
    }
    comp_deg = {
        "SOFT": float(grid.pooled_compound_slope_mean.get("SOFT", 0.095)),
        "MEDIUM": float(grid.pooled_compound_slope_mean.get("MEDIUM", 0.062)),
        "HARD": float(grid.pooled_compound_slope_mean.get("HARD", 0.042)),
    }

    finish_positions = np.zeros((n_rollouts, n_cars), dtype=np.int32)
    overtake_rate = float(np.clip(grid.circuit_overtake_rate, 0.12, 0.85))
    fuel_burn = float(grid.fuel_burn_s_per_lap)
    pit_loss = float(grid.pit_lane_loss_s)
    out_lap_pen = float(grid.out_lap_penalty_s)
    obs_std = max(0.15, float(grid.obs_std_s) * cal.lap_noise_scale)

    # Vectorized coupled 20-car race loop with SC-HAWKES self-exciting Safety Cars & 1/2-stop pits
    for r_idx in range(n_rollouts):
        cum = init_cum.copy()
        is_dnf = np.zeros(n_cars, dtype=bool)
        # Race-specific sampled car pace + degradation realization
        car_alpha = alpha_m + rng.normal(0.0, alpha_s)
        car_beta = np.clip(beta_m + rng.normal(0.0, beta_s), 0.015, 0.22)
        tyre_age = np.zeros(n_cars, dtype=np.float64)
        stint_num = np.ones(n_cars, dtype=np.int32)
        comp_idx = np.full(
            n_cars, 0 if start_compound == "SOFT" else (1 if start_compound == "MEDIUM" else 2)
        )
        comp_off_v = np.array([comp_off["SOFT"], comp_off["MEDIUM"], comp_off["HARD"]])
        comp_deg_v = np.array([comp_deg["SOFT"], comp_deg["MEDIUM"], comp_deg["HARD"]])

        # Sample each car's target stop plan (1-stop or 2-stop) around optimal circuit window
        plan_two_stop = rng.random(n_cars) < (0.65 if comp_deg["MEDIUM"] >= 0.06 else 0.30)
        stop1_lap = np.where(
            plan_two_stop,
            rng.integers(max(10, total_laps // 4 - 2), max(14, total_laps // 3), size=n_cars),
            rng.integers(
                max(16, int(total_laps * 0.36)), max(22, int(total_laps * 0.50)), size=n_cars
            ),
        )
        stop2_lap = np.where(
            plan_two_stop,
            rng.integers(
                max(28, int(total_laps * 0.58)), max(34, int(total_laps * 0.74)), size=n_cars
            ),
            999,
        )

        # Turn-1 launch variance (bigger spread at lights out)
        cum += rng.normal(0.0, 0.55, size=n_cars)

        prev_sc_count = 0
        last_sc_end: int | None = None
        neut_rem = 0

        for lap in range(1, total_laps + 1):
            any_dnf = False
            if np.any(car_dnf_rates > 0.0):
                lap_mult = 2.0 if lap == 1 else 1.0
                p_dnf_lap = np.clip(car_dnf_rates * lap_mult, 0.0, 0.08)
                new_dnf = (~is_dnf) & (rng.random(n_cars) < p_dnf_lap)
                if np.any(new_dnf):
                    is_dnf |= new_dnf
                    cum = np.where(new_dnf, cum + 10000.0 + (total_laps - lap) * 100.0, cum)
                    any_dnf = True

            if neut_rem > 0:
                is_neut = True
                neut_rem -= 1
                if neut_rem == 0:
                    last_sc_end = lap
            else:
                laps_since = (lap - last_sc_end) if last_sc_end is not None else None
                h_sc = sc_timing.per_lap_prob(
                    lap=lap,
                    total_laps=total_laps,
                    circuit=grid.circuit,
                    rainfall=rainfall,
                    prev_sc_count=prev_sc_count,
                    laps_since_sc=laps_since,
                )
                if any_dnf and dnf_hazard is not None:
                    h_sc = max(h_sc, dnf_hazard.p_sc_given_dnf)
                if rng.random() < h_sc:
                    is_neut = True
                    prev_sc_count += 1
                    neut_rem = int(rng.integers(2, 5))
                else:
                    is_neut = False

            order = np.argsort(cum)
            # Compute dirty-air penalty & overtaking resistance
            dirty_air = np.zeros(n_cars, dtype=np.float64)
            if not is_neut:
                for pos in range(1, n_cars):
                    c_curr = order[pos]
                    c_ahead = order[pos - 1]
                    if is_dnf[c_curr] or is_dnf[c_ahead]:
                        continue
                    gap = cum[c_curr] - cum[c_ahead]
                    if gap < 1.6:
                        dirty_air[c_curr] = 0.42 * math.exp(-max(0.0, gap) / 1.1)

            lap_times = np.where(
                is_dnf,
                0.0,
                car_alpha
                + comp_off_v[comp_idx]
                + (0.5 * car_beta + 0.5 * comp_deg_v[comp_idx]) * tyre_age
                - fuel_burn * lap
                + dirty_air
                + rng.normal(0.0, obs_std, size=n_cars),
            )

            if is_neut:
                # Pack compresses cleanly behind the Safety Car
                active_ord = [c_i for c_i in order if not is_dnf[c_i]]
                if active_ord:
                    leader_t = float(cum[active_ord[0]])
                    for pos, c_i in enumerate(active_ord):
                        cum[c_i] = leader_t + pos * 0.65 + 122.0
            else:
                prev_cum = cum.copy()
                cum += lap_times
                # Apply overtaking difficulty when a car catches the car ahead
                for pos in range(1, n_cars):
                    c_curr = order[pos]
                    c_ahead = order[pos - 1]
                    if is_dnf[c_curr] or is_dnf[c_ahead]:
                        continue
                    if cum[c_curr] < cum[c_ahead] and prev_cum[c_curr] >= prev_cum[c_ahead]:
                        pace_adv = (prev_cum[c_curr] - prev_cum[c_ahead]) - (
                            cum[c_curr] - cum[c_ahead]
                        )
                        pass_prob = min(0.95, overtake_rate + 0.35 * max(0.0, pace_adv))
                        if rng.random() > pass_prob:
                            cum[c_curr] = cum[c_ahead] + 0.25

            # Pit stops (opportunistic cheap stop under Safety Car or planned window)
            for c_i in range(n_cars):
                if is_dnf[c_i]:
                    continue
                cheap_sc_stop = (
                    is_neut
                    and stint_num[c_i] <= 2
                    and tyre_age[c_i] >= 6
                    and lap <= total_laps - 5
                    and rng.random() < 0.72
                )
                planned_stop = (stint_num[c_i] == 1 and lap == stop1_lap[c_i]) or (
                    stint_num[c_i] == 2 and lap == stop2_lap[c_i]
                )
                should_pit = cheap_sc_stop or planned_stop

                if should_pit:
                    eff_loss = (pit_loss * 0.56 if is_neut else pit_loss) + out_lap_pen
                    cum[c_i] += eff_loss + float(rng.normal(0.0, grid.pit_stop_std_s))
                    stint_num[c_i] += 1
                    tyre_age[c_i] = 0.0
                    # Satisfy FIA two-compound rule cleanly
                    comp_idx[c_i] = 2 if comp_idx[c_i] != 2 else 1
                else:
                    tyre_age[c_i] += 1.0

        final_order = np.argsort(cum)
        for pos_idx, c_i in enumerate(final_order):
            finish_positions[r_idx, c_i] = pos_idx + 1

    # Aggregate conserved per-driver forecast statistics
    forecasts: list[PreRaceDriverForecast] = []
    for idx, car in enumerate(grid.cars):
        pos_arr = finish_positions[:, idx]
        pts_arr = np.array(
            [
                FIA_POINTS_TABLE[int(p) - 1] if 1 <= int(p) <= len(FIA_POINTS_TABLE) else 0.0
                for p in pos_arr
            ],
            dtype=np.float64,
        )
        exp_pos = float(np.mean(pos_arr))
        grid_pos = idx + 1
        forecasts.append(
            PreRaceDriverForecast(
                grid_position=grid_pos,
                driver_number=car.driver_number,
                driver_code=car.driver_code,
                team_name=car.team_name,
                start_compound=car.start_compound,
                fp2_long_run_pace_s=raw_fp2_lr_map.get(car.driver_number),
                fp2_wear_slope_s=round(car.beta_mean, 4),
                expected_finish_pos=round(exp_pos, 2),
                expected_points=round(float(np.mean(pts_arr)), 2),
                prob_win=round(float(np.mean(pos_arr == 1)), 4),
                prob_podium=round(float(np.mean(pos_arr <= 3)), 4),
                prob_points=round(float(np.mean(pos_arr <= 10)), 4),
                p10_finish_pos=int(np.percentile(pos_arr, 10)),
                p50_finish_pos=int(np.percentile(pos_arr, 50)),
                p90_finish_pos=int(np.percentile(pos_arr, 90)),
                grid_delta=round(grid_pos - exp_pos, 2),
            )
        )
    forecasts.sort(key=lambda f: f.expected_finish_pos)

    # Compute top 1-stop vs 2-stop starting strategies for the pole sitter via Rust engine
    pole_car = grid.cars[0]
    pole_strategies: list[JointStrategyOption] = []
    if include_pole_strategies and is_rust_available():
        s1_laps = [
            max(10, int(total_laps * 0.25)),
            max(14, int(total_laps * 0.33)),
            max(18, int(total_laps * 0.42)),
        ]
        s2_laps = [max(28, int(total_laps * 0.60)), max(34, int(total_laps * 0.70))]
        pole_strategies = sweep_joint_rust(
            grid,
            pole_car.driver_number,
            stop1_laps=s1_laps,
            stop1_compounds=["HARD", "MEDIUM"],
            stop2_laps=s2_laps,
            stop2_compounds=["MEDIUM", "HARD"],
            n_rollouts=180,
            seed=seed,
            top_k=6,
            perturbation=SimPerturbation(),
        )

    dt_ms = (time.perf_counter() - t0) * 1000.0
    bundle = PreRaceSimulationBundle(
        slug=practice.slug,
        year=practice.year,
        circuit=practice.circuit,
        total_laps=total_laps,
        data_source_label=source_label,
        n_rollouts=n_rollouts,
        runtime_ms=round(dt_ms, 1),
        pole_driver_code=pole_car.driver_code,
        sc_forecast=sc_forecast,
        driver_forecasts=forecasts,
        pole_strategies=pole_strategies,
        prerace_grid=grid,
    )
    if prerace_set_v4 is not None:
        bundle = prerace_set_v4.refine_prerace_bundle(
            bundle,
            practice=practice,
            qualifying=qualifying,
            sc_timing=sc_timing,
            race_dir=race_dir,
            neural_hawkes=nh_bundle,
            circuit_prerace_priors=circuit_prerace_priors,
        )
    return bundle


def export_all_prerace_bundles(
    *,
    data_dir: Path,
    bundles_dir: Path,
    sim_cal: SimCalibrationParams | None = None,
    circuit_prerace_priors: CircuitPreRacePriors | None = None,
    dnf_hazard: DNFHazardModelBundle | None = None,
    models_json_override: str | None = None,
    neural_hawkes: NeuralHawkesBundle | None = None,
    prerace_set_v4: PairwiseSetTransformerBundle | None = None,
) -> list[Path]:
    sc_timing = load_sc_timing_bundle(bundles_dir / "sc_timing_model.json")
    written: list[Path] = []
    for slug in FEATURED_PRACTICE_DIRS:
        practice = build_practice_bundle(slug, data_dir=data_dir)
        case_path = bundles_dir / f"case_{slug}.json"
        case_raw = json.loads(case_path.read_text(encoding="utf-8"))
        circuit_priors = SimInitialGrid.model_validate(case_raw["sim_grid"])

        quali_path = bundles_dir / f"quali_{slug}.json"
        qualifying = (
            QualifyingIntelligenceBundle.model_validate_json(quali_path.read_text(encoding="utf-8"))
            if quali_path.is_file()
            else None
        )
        bundle = simulate_prerace_full_gp(
            practice=practice,
            qualifying=qualifying,
            circuit_priors=circuit_priors,
            sc_timing=sc_timing,
            n_rollouts=400,
            seed=42,
            dnf_hazard=dnf_hazard,
            sim_cal=sim_cal,
            circuit_prerace_priors=circuit_prerace_priors,
            models_json_override=models_json_override,
            neural_hawkes=neural_hawkes,
            prerace_set_v4=prerace_set_v4,
        )
        dest = bundles_dir / f"prerace_{slug}.json"
        dest.write_text(
            json.dumps(bundle.model_dump(mode="json"), separators=(",", ":")),
            encoding="utf-8",
        )
        written.append(dest)
    return written
