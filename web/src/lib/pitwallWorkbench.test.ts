import { describe, expect, it } from "vitest";
import {
  buildRaceTrace,
  computeCatchPassAndDefense,
  computeContingencyStrategyTree,
  computeDecisionAttribution,
  computePostRaceDebrief,
  computeTeammateDoubleStackAndPush,
  computeTyreDesk,
  computeUndercutOvercut,
  predictPitExit,
  simulateMultiCarStrategyPlan,
} from "./pitwallWorkbench";
import type { CaseStudyAuditBundle, LapTimelineCarFrame } from "../types";

function makeCar(
  dn: number,
  code: string,
  team: string,
  pos: number,
  gap: number,
  stops: number,
  comp: string,
  age: number,
  pitProb = 0.05,
): LapTimelineCarFrame {
  return {
    driver_number: dn,
    driver_code: code,
    team_name: team,
    live_position: pos,
    pit_corrected_position: pos,
    stops_completed: stops,
    compound: comp,
    tyre_age: age,
    gap_to_leader_s: gap,
    unserved_penalty_s: 0,
    has_unserved_drive_through: false,
    deg_slope_mean: 0.075,
    pred_lap_h1_s: 92.4,
    pred_lap_h5_s: 92.8,
    pred_lap_h5_hw80_s: 1.2,
    pit_next_lap_prob: pitProb,
  };
}

function makeBundle(): CaseStudyAuditBundle {
  return {
    schema_version: "1.0.0",
    slug: "test_sakhir",
    title: "Test Sakhir GP",
    subtitle: "Synthetic workbench test",
    narrative_tag: "TEST",
    session_key: 999,
    year: 2025,
    circuit: "Sakhir",
    total_laps: 57,
    has_rain: false,
    target_driver_number: 81,
    target_driver_code: "PIA",
    target_team_name: "McLaren",
    decision_lap: 12,
    actual_pit_lap: 14,
    actual_finish_position: 1,
    scored_section_tag: "SCORED_EX_ANTE_VS_ACTUAL",
    scored_target_h5: [],
    scored_h5_summary: {},
    simulated_section_tag: "SIMULATED_COUNTERFACTUAL_NOT_OBSERVED",
    regret_curve: {
      session_key: 999,
      year: 2025,
      circuit: "Sakhir",
      driver_number: 81,
      driver_code: "PIA",
      decision_lap: 12,
      actual_pit_lap: 14,
      horizon_end_lap: 57,
      n_rollouts: 400,
      best_pit_lap: 13,
      best_expected_points: 22.5,
      options: [
        {
          driver_number: 81,
          driver_code: "PIA",
          action_label: "ACTUAL_PIT_LAP_SIMULATED",
          candidate_pit_lap: 14,
          next_compound: "HARD",
          n_rollouts: 400,
          horizon_end_lap: 57,
          runtime_ms: 12,
          expected_finish_pos: 1.4,
          p10_finish_pos: 1,
          p50_finish_pos: 1,
          p90_finish_pos: 3,
          expected_points: 21.8,
          prob_win: 0.72,
          prob_podium: 0.94,
          prob_points: 0.99,
          finish_pos_probs: { "1": 0.72 },
          expected_gap_to_winner_s: 0,
          expected_traffic_delay_s: 0.4,
          prob_sc_pit_discount: 0.12,
          rival_cover_rate: 0.4,
        },
      ],
      regret_points_by_option: [0.7],
      prob_better_pos_than_actual_by_option: [0.3],
      sensitivity: [],
    },
    joint_strategy_options: [],
    sim_grid: {
      session_key: 999,
      year: 2025,
      circuit: "Sakhir",
      decision_lap: 12,
      total_laps: 57,
      track_temp: 32,
      rainfall: 0,
      is_neutralized_now: false,
      laps_since_neutralized: 12,
      circuit_overtake_rate: 0.09,
      circuit_sc_rate: 0.03,
      pit_lane_loss_s: 21.0,
      out_lap_penalty_s: 2.0,
      pit_stop_std_s: 0.6,
      out_lap_penalty_std_s: 0.4,
      fuel_burn_s_per_lap: 0.06,
      obs_std_s: 0.35,
      sc_base_per_lap: 0.02,
      wet_to_dry_pace_gain_s: -4.0,
      field_hard_pit_share: 0.65,
      field_medium_pit_share: 0.3,
      compound_offset_vs_medium: { SOFT: -0.45, MEDIUM: 0, HARD: 0.35 },
      pooled_compound_slope_mean: { SOFT: 0.09, MEDIUM: 0.06, HARD: 0.04 },
      pooled_compound_slope_std: { SOFT: 0.02, MEDIUM: 0.02, HARD: 0.015 },
      cars: [
        {
          driver_number: 81,
          driver_code: "PIA",
          team_name: "McLaren",
          lap_number: 12,
          cum_time_s: 1100,
          compound: "MEDIUM",
          tyre_age: 12,
          stint_number: 1,
          stops_completed: 0,
          used_soft: false,
          used_medium: true,
          used_hard: false,
          start_compound: "MEDIUM",
          alpha_mean: 92.0,
          alpha_std: 0.4,
          beta_mean: 0.065,
          beta_std: 0.02,
          alpha_beta_cov: 0,
          unserved_penalty_s: 0,
          has_unserved_drive_through: false,
          st_speed_kph: 320,
          pace_drop_last_3: 0.2,
          stuck_in_traffic_laps: 0,
          last_pit_lap: 0,
        },
        {
          driver_number: 4,
          driver_code: "NOR",
          team_name: "McLaren",
          lap_number: 12,
          cum_time_s: 1102.5,
          compound: "MEDIUM",
          tyre_age: 12,
          stint_number: 1,
          stops_completed: 0,
          used_soft: false,
          used_medium: true,
          used_hard: false,
          start_compound: "MEDIUM",
          alpha_mean: 92.2,
          alpha_std: 0.4,
          beta_mean: 0.065,
          beta_std: 0.02,
          alpha_beta_cov: 0,
          unserved_penalty_s: 0,
          has_unserved_drive_through: false,
          st_speed_kph: 319,
          pace_drop_last_3: 0.2,
          stuck_in_traffic_laps: 0,
          last_pit_lap: 0,
        },
        {
          driver_number: 16,
          driver_code: "LEC",
          team_name: "Ferrari",
          lap_number: 12,
          cum_time_s: 1122.0,
          compound: "HARD",
          tyre_age: 12,
          stint_number: 1,
          stops_completed: 0,
          used_soft: false,
          used_medium: false,
          used_hard: true,
          start_compound: "HARD",
          alpha_mean: 92.8,
          alpha_std: 0.4,
          beta_mean: 0.04,
          beta_std: 0.02,
          alpha_beta_cov: 0,
          unserved_penalty_s: 0,
          has_unserved_drive_through: false,
          st_speed_kph: 318,
          pace_drop_last_3: 0.1,
          stuck_in_traffic_laps: 0,
          last_pit_lap: 0,
        },
      ],
    },
    lap_timeline: [
      {
        lap_number: 10,
        track_status: "GREEN",
        track_temp: 32,
        rainfall: 0,
        sc_hazard_next5: 0.12,
        cars: [
          makeCar(81, "PIA", "McLaren", 1, 0, 0, "MEDIUM", 10),
          makeCar(4, "NOR", "McLaren", 2, 2.2, 0, "MEDIUM", 10),
          makeCar(16, "LEC", "Ferrari", 3, 21.5, 0, "HARD", 10, 0.35),
        ],
      },
      {
        lap_number: 11,
        track_status: "SC",
        track_temp: 32,
        rainfall: 0,
        sc_hazard_next5: 0.35,
        cars: [
          makeCar(81, "PIA", "McLaren", 1, 0, 0, "MEDIUM", 11),
          makeCar(4, "NOR", "McLaren", 2, 2.1, 0, "MEDIUM", 11),
          makeCar(16, "LEC", "Ferrari", 3, 22.0, 0, "HARD", 11, 0.4),
        ],
      },
      {
        lap_number: 12,
        track_status: "SC",
        track_temp: 32,
        rainfall: 0,
        sc_hazard_next5: 0.3,
        cars: [
          makeCar(81, "PIA", "McLaren", 1, 0, 0, "MEDIUM", 12),
          makeCar(4, "NOR", "McLaren", 2, 2.5, 0, "MEDIUM", 12),
          makeCar(16, "LEC", "Ferrari", 3, 22.0, 0, "HARD", 12, 0.45),
        ],
      },
    ],
    key_events: [
      {
        lap_number: 11,
        kind: "SAFETY_CAR",
        label: "Safety Car deployed Lap 11",
      },
    ],
  };
}

describe("pitwallWorkbench calculations", () => {
  it("computes race trace series, SC bands, and regime pit-loss shadow", () => {
    const b = makeBundle();
    const traceGreen = buildRaceTrace(b, 12, [81, 4, 16], 81, "green");
    const traceSc = buildRaceTrace(b, 12, [81, 4, 16], 81, "sc");
    expect(traceGreen.series).toHaveLength(3);
    expect(traceGreen.neutralizationBands).toHaveLength(1);
    expect(traceGreen.pitLossBand.pitLossS).toBe(23);
    expect(traceSc.pitLossBand.pitLossS).toBe(11.5);
  });

  it("predicts exact pit-exit position, gaps, and due-to-pit traffic flags", () => {
    const b = makeBundle();
    const exitNow = predictPitExit(b, 12, 81, 12, "green");
    expect(exitNow.carAheadCode).toBe("LEC");
    expect(exitNow.carAheadDueToPit).toBe(true);
    expect(exitNow.projectedPosition).toBe(3);

    const exitFuture = predictPitExit(b, 12, 81, 14, "green");
    expect(
      exitFuture.trafficLadder.find((r) => r.driverCode === "LEC")
        ?.dueToPitSoon,
    ).toBe(true);
    expect(exitFuture.projectedPosition).toBeGreaterThanOrEqual(2);

    const exitSc = predictPitExit(b, 12, 81, 12, "sc");
    expect(exitSc.projectedPosition).toBeLessThanOrEqual(2);
  });

  it("computes undercut vs overcut gain, catch/pass countdown, and teammate double-stack", () => {
    const b = makeBundle();
    const uo = computeUndercutOvercut(b, 12, 4, 81, "HARD");
    expect(uo.undercutNetGainS).toBeGreaterThan(-5);
    expect(uo.coverLapDeadline).toBeGreaterThanOrEqual(12);

    const cp = computeCatchPassAndDefense(b, 12, 4);
    expect(cp.carAheadCode).toBe("PIA");
    expect(cp.gapAheadS).toBe(2.5);

    const ds = computeTeammateDoubleStackAndPush(b, 12, 81, 16, 14);
    expect(ds.teammateCode).toBe("NOR");
    expect(ds.doubleStackConflict).toBe(true);
    expect(ds.doubleStackDelayS).toBeGreaterThan(0.8);
  });

  it("computes tyre deg curves, weekend tyre allocation, multi-car planner, and debrief", () => {
    const b = makeBundle();
    const desk = computeTyreDesk(b, null, null, 12);
    expect(desk.degCurves).toHaveLength(3);
    expect(desk.matrix).toHaveLength(3);
    expect(desk.matrix[0]!.twoCompoundCompliant).toBe(false);

    const sim = simulateMultiCarStrategyPlan(
      b,
      12,
      [
        { driverNumber: 81, stops: [{ lap: 15, compound: "HARD" }] },
        { driverNumber: 4, stops: [{ lap: 25, compound: "HARD" }] },
      ],
      {
        scLap: null,
        scMode: "NONE",
        rainOnsetLap: null,
        slowStopExtraS: 0,
        penaltyS: 0,
        wearSpikeMultiplier: 1,
      },
      81,
    );
    expect(sim.rows).toHaveLength(3);
    const deb = computePostRaceDebrief(b);
    expect(deb.optimalPitLap).toBe(13);
    expect(deb.turningPoints).toHaveLength(1);
  });

  it("computes contingency strategy tree (Plan A/B/C + SC/VSC matrix) and decision attribution", () => {
    const b = makeBundle();
    const tree = computeContingencyStrategyTree(b, 12, 81, 4, "HARD");
    expect(tree.plans).toHaveLength(3);
    expect(tree.plans[0]!.planId).toBe("A");
    expect(tree.triggerWindow.length).toBeGreaterThan(5);
    expect(tree.coverTriggerRule).toContain("NOR");

    const attr = computeDecisionAttribution(b, 12, 81, 4, "HARD");
    expect(attr.drivers).toHaveLength(5);
    expect(["BOX NOW", "STAY OUT"]).toContain(attr.recommendation);
  });
});
