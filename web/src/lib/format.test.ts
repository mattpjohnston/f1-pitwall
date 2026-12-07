import { describe, expect, it } from "vitest";
import {
  buildCausalStints,
  compoundLetter,
  formatTimingGap,
  summarizeWhatIfPit,
} from "./format";
import type {
  LapTimelineCarFrame,
  LapTimelineFrame,
  PitWindowRegretCurve,
} from "../types";

describe("web telemetry formatters", () => {
  it("maps tyre compound initials cleanly", () => {
    expect(compoundLetter("SOFT")).toBe("S");
    expect(compoundLetter("MEDIUM")).toBe("M");
    expect(compoundLetter("HARD")).toBe("H");
    expect(compoundLetter("INTERMEDIATE")).toBe("I");
    expect(compoundLetter("WET")).toBe("W");
  });

  it("formats leader and interval timing gaps accurately", () => {
    const cars: LapTimelineCarFrame[] = [
      {
        driver_number: 81,
        driver_code: "PIA",
        team_name: "McLaren",
        live_position: 1,
        pit_corrected_position: 1,
        stops_completed: 0,
        compound: "SOFT",
        tyre_age: 11,
        gap_to_leader_s: 0.0,
        unserved_penalty_s: 0.0,
        has_unserved_drive_through: false,
        deg_slope_mean: 0.12,
        pred_lap_h1_s: 97.1,
        pred_lap_h5_s: 97.8,
        pred_lap_h5_hw80_s: 0.85,
        pit_next_lap_prob: 0.18,
      },
      {
        driver_number: 63,
        driver_code: "RUS",
        team_name: "Mercedes",
        live_position: 2,
        pit_corrected_position: 2,
        stops_completed: 0,
        compound: "SOFT",
        tyre_age: 11,
        gap_to_leader_s: 3.9,
        unserved_penalty_s: 0.0,
        has_unserved_drive_through: false,
        deg_slope_mean: 0.14,
        pred_lap_h1_s: 97.4,
        pred_lap_h5_s: 98.1,
        pred_lap_h5_hw80_s: 0.9,
        pit_next_lap_prob: 0.15,
      },
    ];
    expect(formatTimingGap(cars[0], 0, cars, "leader")).toBe("Leader");
    expect(formatTimingGap(cars[1], 1, cars, "leader")).toBe("+3.9s");
    expect(formatTimingGap(cars[1], 1, cars, "interval")).toBe("+3.9s");

    const frame: LapTimelineFrame = {
      lap_number: 11,
      track_status: "GREEN",
      track_temp: 31.9,
      rainfall: 0,
      sc_hazard_next5: 0.037,
      cars,
    };
    const stints = buildCausalStints([frame], 0);
    expect(stints.get(81)?.[0]).toEqual({
      compound: "SOFT",
      startLap: 11,
      endLap: 11,
    });
  });

  it("summarizes counterfactual what-if pit laps", () => {
    const curve: PitWindowRegretCurve = {
      session_key: 10014,
      year: 2025,
      circuit: "Sakhir",
      driver_number: 81,
      driver_code: "PIA",
      decision_lap: 11,
      actual_pit_lap: 14,
      horizon_end_lap: 57,
      n_rollouts: 600,
      best_pit_lap: 17,
      best_expected_points: 18.06,
      options: [
        {
          driver_number: 81,
          driver_code: "PIA",
          action_label: "ACTUAL_PIT_LAP_SIMULATED",
          candidate_pit_lap: 14,
          next_compound: "MEDIUM",
          n_rollouts: 600,
          horizon_end_lap: 57,
          runtime_ms: 120,
          expected_finish_pos: 2.8,
          p10_finish_pos: 1,
          p50_finish_pos: 2,
          p90_finish_pos: 6,
          expected_points: 17.8,
          prob_win: 0.25,
          prob_podium: 0.85,
          prob_points: 0.99,
          finish_pos_probs: { "1": 0.25, "2": 0.75 },
          expected_gap_to_winner_s: 2.1,
          expected_traffic_delay_s: 4.5,
          prob_sc_pit_discount: 0.1,
          rival_cover_rate: 0.3,
        },
      ],
      regret_points_by_option: [0.26],
      prob_better_pos_than_actual_by_option: [0.0],
      sensitivity: [],
    };
    const res = summarizeWhatIfPit(curve, 14);
    expect(res?.label).toContain("Counterfactual Box L14 (MEDIUM) (Actual)");
    expect(res?.delayS).toBe(4.5);
  });
});
