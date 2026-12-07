import { describe, expect, it } from "vitest";
import type {
  CaseStudyAuditBundle,
  LapTimelineFrame,
  SCTimingModelBundle,
  SimInitialGrid,
} from "../types";
import {
  buildCausalGridAtLap,
  computeRejoinProjection,
} from "./lapGridBuilder";
import {
  buildLiveAlertFeed,
  detectPitWindowBanner,
  detectUndercutThreat,
} from "./pitwallSignals";
import { computeSafetyCarForecast, deriveCausalSCHistory } from "./scForecast";

function makeBaseGrid(): SimInitialGrid {
  return {
    session_key: 10022,
    year: 2025,
    circuit: "Sakhir",
    decision_lap: 11,
    total_laps: 57,
    track_temp: 32,
    rainfall: 0,
    is_neutralized_now: false,
    laps_since_neutralized: 10,
    circuit_overtake_rate: 0.4,
    circuit_sc_rate: 0.02,
    pit_lane_loss_s: 22.5,
    out_lap_penalty_s: 1.8,
    pit_stop_std_s: 0.6,
    out_lap_penalty_std_s: 0.5,
    fuel_burn_s_per_lap: 0.06,
    obs_std_s: 0.35,
    sc_base_per_lap: 0.02,
    wet_to_dry_pace_gain_s: 3.0,
    field_hard_pit_share: 0.5,
    field_medium_pit_share: 0.4,
    compound_offset_vs_medium: { SOFT: -0.35, MEDIUM: 0, HARD: 0.35 },
    pooled_compound_slope_mean: { SOFT: 0.09, MEDIUM: 0.06, HARD: 0.04 },
    pooled_compound_slope_std: { SOFT: 0.02, MEDIUM: 0.015, HARD: 0.01 },
    cars: [
      {
        driver_number: 81,
        driver_code: "PIA",
        team_name: "McLaren",
        lap_number: 11,
        cum_time_s: 1000,
        compound: "SOFT",
        tyre_age: 11,
        stint_number: 1,
        stops_completed: 0,
        used_soft: true,
        used_medium: false,
        used_hard: false,
        start_compound: "SOFT",
        alpha_mean: 94.0,
        alpha_std: 0.3,
        beta_mean: 0.09,
        beta_std: 0.02,
        alpha_beta_cov: 0,
        unserved_penalty_s: 0,
        has_unserved_drive_through: false,
        st_speed_kph: 318,
        pace_drop_last_3: 0,
        stuck_in_traffic_laps: 0,
        last_pit_lap: 0,
      },
      {
        driver_number: 63,
        driver_code: "RUS",
        team_name: "Mercedes",
        lap_number: 11,
        cum_time_s: 1002.1,
        compound: "SOFT",
        tyre_age: 11,
        stint_number: 1,
        stops_completed: 0,
        used_soft: true,
        used_medium: false,
        used_hard: false,
        start_compound: "SOFT",
        alpha_mean: 94.1,
        alpha_std: 0.3,
        beta_mean: 0.08,
        beta_std: 0.02,
        alpha_beta_cov: 0,
        unserved_penalty_s: 0,
        has_unserved_drive_through: false,
        st_speed_kph: 320,
        pace_drop_last_3: 0,
        stuck_in_traffic_laps: 0,
        last_pit_lap: 0,
      },
    ],
  };
}

function makeFrames(): LapTimelineFrame[] {
  return [
    {
      lap_number: 10,
      track_status: "GREEN",
      track_temp: 32.0,
      rainfall: 0,
      sc_hazard_next5: 0.06,
      cars: [
        {
          driver_number: 81,
          driver_code: "PIA",
          team_name: "McLaren",
          live_position: 1,
          pit_corrected_position: 1,
          stops_completed: 0,
          compound: "SOFT",
          tyre_age: 10,
          gap_to_leader_s: 0,
          unserved_penalty_s: 0,
          has_unserved_drive_through: false,
          deg_slope_mean: 0.11,
          pred_lap_h1_s: 95.1,
          pred_lap_h5_s: 95.6,
          pred_lap_h5_hw80_s: 0.9,
          pit_next_lap_prob: 0.2,
        },
        {
          driver_number: 63,
          driver_code: "RUS",
          team_name: "Mercedes",
          live_position: 2,
          pit_corrected_position: 2,
          stops_completed: 0,
          compound: "SOFT",
          tyre_age: 10,
          gap_to_leader_s: 1.8,
          unserved_penalty_s: 0,
          has_unserved_drive_through: false,
          deg_slope_mean: 0.09,
          pred_lap_h1_s: 95.2,
          pred_lap_h5_s: 95.7,
          pred_lap_h5_hw80_s: 0.9,
          pit_next_lap_prob: 0.38,
        },
      ],
    },
    {
      lap_number: 14,
      track_status: "SC",
      track_temp: 31.2,
      rainfall: 0,
      sc_hazard_next5: 0.1,
      cars: [
        {
          driver_number: 81,
          driver_code: "PIA",
          team_name: "McLaren",
          live_position: 1,
          pit_corrected_position: 1,
          stops_completed: 1,
          compound: "MEDIUM",
          tyre_age: 1,
          gap_to_leader_s: 0,
          unserved_penalty_s: 0,
          has_unserved_drive_through: false,
          deg_slope_mean: 0.06,
          pred_lap_h1_s: 94.0,
          pred_lap_h5_s: 94.3,
          pred_lap_h5_hw80_s: 0.8,
          pit_next_lap_prob: 0.01,
        },
        {
          driver_number: 63,
          driver_code: "RUS",
          team_name: "Mercedes",
          live_position: 2,
          pit_corrected_position: 2,
          stops_completed: 1,
          compound: "HARD",
          tyre_age: 1,
          gap_to_leader_s: 2.1,
          unserved_penalty_s: 0,
          has_unserved_drive_through: false,
          deg_slope_mean: 0.05,
          pred_lap_h1_s: 94.2,
          pred_lap_h5_s: 94.4,
          pred_lap_h5_hw80_s: 0.8,
          pit_next_lap_prob: 0.01,
        },
      ],
    },
  ];
}

describe("buildCausalGridAtLap", () => {
  it("never leaks future pit stops or Safety Cars into earlier laps", () => {
    const bundle = {
      sim_grid: makeBaseGrid(),
      lap_timeline: makeFrames(),
    } as unknown as CaseStudyAuditBundle;

    const atLap10 = buildCausalGridAtLap(bundle, 10, "baseline");
    expect(atLap10).not.toBeNull();
    expect(atLap10!.grid.decision_lap).toBe(10);
    expect(atLap10!.grid.is_neutralized_now).toBe(false);
    const pia = atLap10!.grid.cars.find((c) => c.driver_number === 81)!;
    expect(pia.stops_completed).toBe(0);
    expect(pia.used_medium).toBe(false);
    expect(pia.used_soft).toBe(true);
  });

  it("applies SC, slow-stop, and wear-spike scenario mutations cleanly", () => {
    const bundle = {
      sim_grid: makeBaseGrid(),
      lap_timeline: makeFrames(),
    } as unknown as CaseStudyAuditBundle;

    const sc = buildCausalGridAtLap(bundle, 10, "sc_now")!;
    expect(sc.grid.is_neutralized_now).toBe(true);

    const slow = buildCausalGridAtLap(bundle, 10, "slow_stop")!;
    expect(slow.grid.pit_lane_loss_s).toBeCloseTo(24.5, 2);
    expect(slow.perturbation.stop_std_multiplier).toBeGreaterThan(1.4);

    const deg = buildCausalGridAtLap(bundle, 10, "deg_spike")!;
    expect(deg.grid.cars[0].beta_mean).toBeGreaterThan(0.11);
  });
});

describe("pitwallSignals & rejoin projection", () => {
  it("detects undercut threats, pit-window countdown, and SC alerts", () => {
    const frames = makeFrames();
    const threat = detectUndercutThreat(frames[0], 81);
    expect(threat).not.toBeNull();
    expect(threat!.rival.driver_code).toBe("RUS");

    const banner = detectPitWindowBanner(12, 13);
    expect(banner.status).toBe("BOX_NOW");

    const alerts = buildLiveAlertFeed(frames, 81, []);
    expect(alerts.some((a) => a.tag === "SC")).toBe(true);

    const rejoin = computeRejoinProjection(frames[0], 81, 22.5, 0.5);
    expect(rejoin).not.toBeNull();
    expect(rejoin!.projectedPosition).toBe(2);
  });
});

describe("SC-HAWKES client forecast & causal history", () => {
  const sampleModel: SCTimingModelBundle = {
    global_lap_rate: 0.018,
    circuit_sc_rates: { Sakhir: 0.016, Melbourne: 0.032 },
    feature_names: [
      "is_lap1",
      "is_lap2_3",
      "lap_frac",
      "is_late_phase",
      "circuit_prior_rate",
      "rainfall",
      "prev_sc_count",
      "restart_excite",
    ],
    scaler_mean: [0.018, 0.035, 0.5, 0.35, 0.018, 0.08, 0.4, 0.05],
    scaler_scale: [0.13, 0.18, 0.28, 0.48, 0.01, 0.27, 0.65, 0.17],
    coef: [0.33, 0.12, -0.05, -0.18, 0.14, 0.16, 0.07, 0.21],
    intercept: -4.1,
    restart_decay_tau: 2.5,
  };

  it("derives causal SC count and restart gap strictly from frames up to current lap", () => {
    const frames: LapTimelineFrame[] = [
      { ...makeFrames()[0], lap_number: 10, track_status: "GREEN" },
      { ...makeFrames()[1], lap_number: 11, track_status: "SC" },
      { ...makeFrames()[0], lap_number: 12, track_status: "GREEN" },
      { ...makeFrames()[0], lap_number: 14, track_status: "GREEN" },
    ];
    expect(deriveCausalSCHistory(frames.slice(0, 1))).toEqual({
      prevScCount: 0,
      lapsSinceLastSc: null,
      isNeutralizedNow: false,
    });
    expect(deriveCausalSCHistory(frames)).toEqual({
      prevScCount: 1,
      lapsSinceLastSc: 3,
      isNeutralizedNow: false,
    });
  });

  it("raises next-5-lap and remaining SC probability right after a prior SC restart", () => {
    const clean = computeSafetyCarForecast(sampleModel, {
      circuit: "Sakhir",
      currentLap: 15,
      totalLaps: 57,
      rainfall: 0,
      prevScCount: 0,
      lapsSinceLastSc: null,
    });
    const postRestart = computeSafetyCarForecast(sampleModel, {
      circuit: "Sakhir",
      currentLap: 15,
      totalLaps: 57,
      rainfall: 0,
      prevScCount: 1,
      lapsSinceLastSc: 1,
    });
    expect(postRestart.prob_next_5_laps).toBeGreaterThan(
      clean.prob_next_5_laps,
    );
    expect(postRestart.prob_any_remaining).toBeGreaterThan(
      clean.prob_any_remaining,
    );
    expect(postRestart.most_likely_lap).toBe(16);
    expect(clean.lap_profile.length).toBe(42);
  });
});
