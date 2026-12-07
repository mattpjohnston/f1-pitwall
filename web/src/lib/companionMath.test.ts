import { describe, expect, it } from "vitest";
import {
  computeTyreCliffSurvival,
  evaluateTrafficGapWindow,
  fitSignalRegression,
  runOnlineKalman2State,
  simulateOnlineAciReplay,
  solveInteractiveNash2x2,
} from "./companionMath";

describe("first-principles companion numerical labs", () => {
  it("recovers positive tyre degradation slope after fuel correction and anomaly removal", () => {
    const pts = Array.from({ length: 18 }, (_, i) => {
      const lap = i + 2;
      const fuelEffect = (20 - lap) * 0.06;
      const degEffect = (lap - 2) * 0.09;
      const isSc = lap === 10;
      return {
        lap,
        rawLapS: 92.0 + fuelEffect + degEffect + (isSc ? 28.0 : 0.0),
        isAnomaly: isSc,
      };
    });

    const rawFit = fitSignalRegression(pts, {
      excludeAnomalies: false,
      applyFuelCorrection: false,
      fuelRateSPerLap: 0.06,
      zThreshold: 300.0,
    });
    const cleanFit = fitSignalRegression(pts, {
      excludeAnomalies: true,
      applyFuelCorrection: true,
      fuelRateSPerLap: 0.06,
      zThreshold: 3.0,
    });

    expect(cleanFit.slopeSPerLap).toBeCloseTo(0.09, 2);
    expect(cleanFit.rSquared).toBeGreaterThan(0.99);
    expect(rawFit.rSquared).toBeLessThan(0.5);
  });

  it("tracks a sudden pace step faster with lower Kalman forgetting factor", () => {
    const series = Array.from({ length: 16 }, (_, i) => ({
      lap: i + 1,
      lapS: i < 10 ? 93.0 + 0.05 * i : 95.5 + 0.05 * i,
    }));
    const slow = runOnlineKalman2State(series, {
      obsVarR: 0.15,
      processDriftQ: 0.01,
      forgettingLambda: 1.0,
    });
    const fast = runOnlineKalman2State(series, {
      obsVarR: 0.15,
      processDriftQ: 0.01,
      forgettingLambda: 0.85,
    });
    const shockObs = series[10].lapS;
    const errFast = Math.abs(fast[10].posteriorPaceS - shockObs);
    const errSlow = Math.abs(slow[10].posteriorPaceS - shockObs);
    expect(errFast).toBeLessThan(errSlow);
  });

  it("replays OnlineACI updates and preserves finite coverage and Winkler score", () => {
    const mockScored = Array.from({ length: 20 }, (_, i) => ({
      issue_lap: i + 1,
      target_lap: i + 6,
      compound: "MEDIUM",
      actual_lap_s: 95.0 + (i % 4 === 0 ? 1.4 : 0.2),
      m1_pred_s: 95.0,
      hybrid_pred_s: 95.0,
      aci_lo80_s: 94.3,
      aci_hi80_s: 95.7,
      inside_80: i % 4 !== 0,
    }));
    const res = simulateOnlineAciReplay(mockScored, {
      targetAlpha: 0.2,
      stepGamma: 0.08,
    });
    expect(res.points.length).toBe(20);
    expect(res.empiricalCoverage).toBeGreaterThan(0.5);
    expect(res.meanWinklerS).toBeGreaterThan(0);
  });

  it("produces monotonically non-increasing tyre survival probability", () => {
    const soft = computeTyreCliffSurvival({
      compound: "SOFT",
      trackTempC: 36,
      degSlopeSPerLap: 0.11,
    });
    const hard = computeTyreCliffSurvival({
      compound: "HARD",
      trackTempC: 36,
      degSlopeSPerLap: 0.04,
    });
    for (let i = 1; i < soft.points.length; i += 1) {
      expect(soft.points[i].survivalProb).toBeLessThanOrEqual(
        soft.points[i - 1].survivalProb,
      );
    }
    expect(soft.medianCliffLap).toBeLessThan(hard.medianCliffLap);
  });

  it("solves 2x2 Nash undercut game with valid equilibrium probabilities", () => {
    const res = solveInteractiveNash2x2({
      pitLossS: 22.0,
      undercutGainS: 1.6,
      trafficCostS: 0.3,
    });
    expect(res.nashP1BoxProb).toBeGreaterThanOrEqual(0);
    expect(res.nashP1BoxProb).toBeLessThanOrEqual(1);
    expect(res.nashP2BoxProb).toBeGreaterThanOrEqual(0);
    expect(res.nashP2BoxProb).toBeLessThanOrEqual(1);
    expect(res.stackelbergP1Action).toBe("BOX_EARLY");
  });

  it("filters qualifying release slots strictly by minimum clean-air gap", () => {
    const slots = [
      {
        release_offset_s: 12,
        clean_air_score: 50,
        min_gap_ahead_s: 1.9,
        impeding_risk: 0.6,
        dirty_air_loss_s: 0.3,
        track_evo_gain_s: -0.01,
        net_delta_s: 0.5,
      },
      {
        release_offset_s: 52,
        clean_air_score: 100,
        min_gap_ahead_s: 5.4,
        impeding_risk: 0.0,
        dirty_air_loss_s: 0.0,
        track_evo_gain_s: -0.02,
        net_delta_s: -0.02,
      },
    ];
    const out = evaluateTrafficGapWindow(slots, 3.5);
    expect(out.cleanSlotCount).toBe(1);
    expect(out.bestSlotOffsetS).toBe(52);
  });
});
