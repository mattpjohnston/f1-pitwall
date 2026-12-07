/**
 * Pure numerical routines backing the 6 interactive First-Principles DS/ML Companion labs.
 */

import type { ReleaseWindowSlot, ScoredExAnteLapPoint } from "../types";

export interface SignalPoint {
  lap: number;
  rawLapS: number;
  isAnomaly: boolean;
}

export interface SignalRegressionResult {
  usedPoints: { lap: number; y: number }[];
  excludedCount: number;
  slopeSPerLap: number;
  interceptS: number;
  rSquared: number;
}

export function fitSignalRegression(
  points: readonly SignalPoint[],
  opts: {
    excludeAnomalies: boolean;
    applyFuelCorrection: boolean;
    fuelRateSPerLap: number;
    zThreshold: number;
  },
): SignalRegressionResult {
  const maxLap = points.reduce((acc, p) => Math.max(acc, p.lap), 1);
  const transformed = points
    .filter((p) => (opts.excludeAnomalies ? !p.isAnomaly : true))
    .map((p) => {
      // Normalize to end-of-race fuel load by adding burned fuel penalty on earlier laps
      const fuelAdj = opts.applyFuelCorrection
        ? -(maxLap - p.lap) * opts.fuelRateSPerLap
        : 0.0;
      return { lap: p.lap, y: p.rawLapS + fuelAdj };
    });

  if (transformed.length < 3) {
    return {
      usedPoints: transformed,
      excludedCount: points.length - transformed.length,
      slopeSPerLap: 0,
      interceptS: transformed[0]?.y ?? 90,
      rSquared: 0,
    };
  }

  // Robust median + MAD filter for remaining outlier rejection
  const sortedY = transformed.map((p) => p.y).sort((a, b) => a - b);
  const med = sortedY[Math.floor(sortedY.length / 2)];
  const absDevs = sortedY.map((v) => Math.abs(v - med)).sort((a, b) => a - b);
  const mad = Math.max(absDevs[Math.floor(absDevs.length / 2)] * 1.4826, 0.15);

  const kept = transformed.filter(
    (p) => Math.abs(p.y - med) / mad <= opts.zThreshold,
  );
  const active = kept.length >= 3 ? kept : transformed;

  const n = active.length;
  const meanX = active.reduce((s, p) => s + p.lap, 0) / n;
  const meanY = active.reduce((s, p) => s + p.y, 0) / n;
  let num = 0;
  let den = 0;
  for (const p of active) {
    const dx = p.lap - meanX;
    num += dx * (p.y - meanY);
    den += dx * dx;
  }
  const slope = den > 1e-9 ? num / den : 0;
  const intercept = meanY - slope * meanX;

  let ssRes = 0;
  let ssTot = 0;
  for (const p of active) {
    const pred = intercept + slope * p.lap;
    ssRes += (p.y - pred) * (p.y - pred);
    ssTot += (p.y - meanY) * (p.y - meanY);
  }
  const r2 = ssTot > 1e-9 ? Math.max(0, 1 - ssRes / ssTot) : 0;

  return {
    usedPoints: active,
    excludedCount: points.length - active.length,
    slopeSPerLap: slope,
    interceptS: intercept,
    rSquared: r2,
  };
}

export interface KalmanStepOut {
  lap: number;
  observedS: number;
  priorPredS: number;
  posteriorPaceS: number;
  posteriorSlopeS: number;
  bandHalfWidthS: number;
  innovationS: number;
}

export function runOnlineKalman2State(
  series: readonly { lap: number; lapS: number }[],
  opts: {
    obsVarR: number;
    processDriftQ: number;
    forgettingLambda: number;
  },
): KalmanStepOut[] {
  if (series.length === 0) return [];
  const lam = Math.max(0.75, Math.min(1.0, opts.forgettingLambda));
  const rVar = Math.max(0.005, opts.obsVarR);
  const qDrift = Math.max(0.0001, opts.processDriftQ);

  // State x = [pace_level, deg_slope_per_lap]
  let x0 = series[0].lapS;
  let x1 = 0.06;
  // 2x2 covariance matrix P
  let p00 = 1.5;
  let p01 = 0.0;
  let p11 = 0.02;

  const out: KalmanStepOut[] = [];
  for (let i = 0; i < series.length; i += 1) {
    const { lap, lapS } = series[i];
    const dt = i === 0 ? 0 : Math.max(1, lap - series[i - 1].lap);

    // Predict step: x_pred = F x, P_pred = (F P F^T) / lambda + Q
    const pred0 = x0 + x1 * dt;
    const pred1 = x1;
    const fp00 = (p00 + 2 * dt * p01 + dt * dt * p11) / lam + qDrift * dt;
    const fp01 = (p01 + dt * p11) / lam;
    const fp11 = p11 / lam + qDrift * 0.04 * dt;

    // Innovation and Kalman gain for H = [1, 0]
    const innov = lapS - pred0;
    const sVar = fp00 + rVar;
    const k0 = fp00 / sVar;
    const k1 = fp01 / sVar;

    x0 = pred0 + k0 * innov;
    x1 = Math.max(-0.25, Math.min(0.45, pred1 + k1 * innov));
    p00 = Math.max(1e-6, (1 - k0) * fp00);
    p01 = (1 - k0) * fp01;
    p11 = Math.max(1e-6, fp11 - k1 * fp01);

    out.push({
      lap,
      observedS: lapS,
      priorPredS: pred0,
      posteriorPaceS: x0,
      posteriorSlopeS: x1,
      bandHalfWidthS: 1.2816 * Math.sqrt(Math.max(sVar, 1e-6)),
      innovationS: innov,
    });
  }
  return out;
}

export interface AciReplayPoint {
  targetLap: number;
  actualS: number;
  predS: number;
  loS: number;
  hiS: number;
  covered: boolean;
  qMult: number;
}

export interface AciReplaySummary {
  points: AciReplayPoint[];
  empiricalCoverage: number;
  meanWidthS: number;
  meanWinklerS: number;
  finalQ: number;
}

export function simulateOnlineAciReplay(
  scored: readonly ScoredExAnteLapPoint[],
  opts: {
    targetAlpha: number;
    stepGamma: number;
  },
): AciReplaySummary {
  const alpha = Math.max(0.05, Math.min(0.5, opts.targetAlpha));
  const gamma = Math.max(0.0, Math.min(0.25, opts.stepGamma));
  // Gaussian quantile proxy for initial multiplier
  let q = alpha <= 0.11 ? 1.645 : alpha <= 0.22 ? 1.282 : 1.036;

  const out: AciReplayPoint[] = [];
  let hits = 0;
  let sumWidth = 0;
  let sumWinkler = 0;

  for (const pt of scored) {
    const baseScale = Math.max(
      (pt.aci_hi80_s - pt.aci_lo80_s) / (2 * 1.2816),
      0.18,
    );
    const hw = q * baseScale;
    const lo = pt.hybrid_pred_s - hw;
    const hi = pt.hybrid_pred_s + hw;
    const covered = pt.actual_lap_s >= lo && pt.actual_lap_s <= hi;
    const miss = covered ? 0 : 1;
    const width = hi - lo;
    const penalty =
      pt.actual_lap_s < lo
        ? (2 / alpha) * (lo - pt.actual_lap_s)
        : pt.actual_lap_s > hi
          ? (2 / alpha) * (pt.actual_lap_s - hi)
          : 0;

    hits += covered ? 1 : 0;
    sumWidth += width;
    sumWinkler += width + penalty;
    out.push({
      targetLap: pt.target_lap,
      actualS: pt.actual_lap_s,
      predS: pt.hybrid_pred_s,
      loS: lo,
      hiS: hi,
      covered,
      qMult: q,
    });

    // Strictly causal online conformal update after target lap completes
    q = Math.max(0.45, Math.min(3.5, q + gamma * (miss - alpha)));
  }

  const n = Math.max(out.length, 1);
  return {
    points: out,
    empiricalCoverage: out.length > 0 ? hits / n : 0,
    meanWidthS: out.length > 0 ? sumWidth / n : 0,
    meanWinklerS: out.length > 0 ? sumWinkler / n : 0,
    finalQ: q,
  };
}

export interface SurvivalCurvePoint {
  stintLap: number;
  hazardProb: number;
  survivalProb: number;
}

export interface SurvivalCurveSummary {
  points: SurvivalCurvePoint[];
  medianCliffLap: number;
  probCliffByLap20: number;
}

export function computeTyreCliffSurvival(opts: {
  compound: "SOFT" | "MEDIUM" | "HARD";
  trackTempC: number;
  degSlopeSPerLap: number;
  maxLaps?: number;
}): SurvivalCurveSummary {
  const maxLaps = opts.maxLaps ?? 36;
  const baseAge =
    opts.compound === "SOFT" ? 13 : opts.compound === "MEDIUM" ? 21 : 30;
  const tempShift = (opts.trackTempC - 32) * 0.16;
  const slopeShift = (opts.degSlopeSPerLap - 0.07) * 52;
  const effCenter = Math.max(6, baseAge - tempShift - slopeShift);

  let survival = 1.0;
  let medianLap = maxLaps;
  let foundMedian = false;
  let survAt20 = 1.0;
  const points: SurvivalCurvePoint[] = [];

  for (let lap = 1; lap <= maxLaps; lap += 1) {
    const z = Math.max(-12, Math.min(12, -3.4 + 0.24 * (lap - effCenter)));
    const h = 1 / (1 + Math.exp(-z));
    survival *= 1 - h;
    if (!foundMedian && survival <= 0.5) {
      medianLap = lap;
      foundMedian = true;
    }
    if (lap === 20) survAt20 = survival;
    points.push({
      stintLap: lap,
      hazardProb: h,
      survivalProb: survival,
    });
  }

  return {
    points,
    medianCliffLap: medianLap,
    probCliffByLap20: 1 - survAt20,
  };
}

export interface InteractiveNash2x2Result {
  // Rows: P1 (Box Early, Stay Out); Cols: P2 (Box Early, Stay Out)
  p1Payoffs: [[number, number], [number, number]];
  p2Payoffs: [[number, number], [number, number]];
  nashP1BoxProb: number;
  nashP2BoxProb: number;
  equilibriumType: "PURE_NASH" | "MIXED_NASH";
  stackelbergP1Action: "BOX_EARLY" | "STAY_OUT";
  stackelbergP2Response: "BOX_EARLY" | "STAY_OUT";
  explanation: string;
}

export function solveInteractiveNash2x2(opts: {
  pitLossS: number;
  undercutGainS: number;
  trafficCostS: number;
}): InteractiveNash2x2Result {
  // Points payoff model around P1 (25 pts) vs P2 (18 pts) + P3 threat (15 pts)
  const undercutNet = opts.undercutGainS - opts.trafficCostS;
  const pitPenaltyScale = (opts.pitLossS - 22.0) * 0.22;

  // [row=P1, col=P2]: 0 = Box Early (Undercut/Cover), 1 = Stay Out (Overcut)
  // (Box, Box): double pit, P1 keeps lead unless heavy traffic
  const u1_00 = Number(
    (23.8 - opts.trafficCostS * 1.4 - pitPenaltyScale).toFixed(2),
  );
  const u2_00 = Number(
    (17.8 - opts.trafficCostS * 0.9 - pitPenaltyScale).toFixed(2),
  );

  // (Box, Stay): P1 boxes first, P2 stays out in clean air; P1 loses if traffic > undercutGain
  const u1_01 = Number((23.0 + undercutNet * 1.1 - pitPenaltyScale).toFixed(2));
  const u2_01 = Number((18.6 - undercutNet * 0.9).toFixed(2));

  // (Stay, Box): P2 undercuts P1! Huge swing to P2 when undercutNet > 0.6s
  const u1_10 = Number((22.2 - undercutNet * 2.2).toFixed(2));
  const u2_10 = Number(
    (19.0 + undercutNet * 2.1 - pitPenaltyScale * 0.6).toFixed(2),
  );

  // (Stay, Stay): both extend, higher SC chance, P1 retains track position
  const u1_11 = Number((24.2 - opts.undercutGainS * 0.35).toFixed(2));
  const u2_11 = Number((17.9 - opts.undercutGainS * 0.25).toFixed(2));

  const p1: [[number, number], [number, number]] = [
    [u1_00, u1_01],
    [u1_10, u1_11],
  ];
  const p2: [[number, number], [number, number]] = [
    [u2_00, u2_01],
    [u2_10, u2_11],
  ];

  // Check for Pure Nash Equilibria
  const pure: [number, number][] = [];
  for (let i = 0; i < 2; i += 1) {
    for (let j = 0; j < 2; j += 1) {
      const p1Best = p1[i][j] >= p1[1 - i][j];
      const p2Best = p2[i][j] >= p2[i][1 - j];
      if (p1Best && p2Best) pure.push([i, j]);
    }
  }

  let nashP1 = 0.5;
  let nashP2 = 0.5;
  let eqType: "PURE_NASH" | "MIXED_NASH" = "MIXED_NASH";

  if (pure.length > 0) {
    eqType = "PURE_NASH";
    nashP1 = pure[0][0] === 0 ? 1.0 : 0.0;
    nashP2 = pure[0][1] === 0 ? 1.0 : 0.0;
  } else {
    // Mixed equilibrium indifference equations
    const denQ = p1[0][0] - p1[0][1] - p1[1][0] + p1[1][1];
    const denP = p2[0][0] - p2[1][0] - p2[0][1] + p2[1][1];
    nashP2 =
      Math.abs(denQ) > 1e-6
        ? Math.max(0, Math.min(1, (p1[1][1] - p1[0][1]) / denQ))
        : 0.5;
    nashP1 =
      Math.abs(denP) > 1e-6
        ? Math.max(0, Math.min(1, (p2[1][1] - p2[1][0]) / denP))
        : 0.5;
  }

  // Stackelberg leader-follower: P1 picks action assuming P2 observes and plays best response
  const brForP1Box = p2[0][0] >= p2[0][1] ? 0 : 1;
  const brForP1Stay = p2[1][0] >= p2[1][1] ? 0 : 1;
  const stackP1Idx = p1[0][brForP1Box] >= p1[1][brForP1Stay] ? 0 : 1;
  const stackP2Idx = stackP1Idx === 0 ? brForP1Box : brForP1Stay;

  const stackP1Act = stackP1Idx === 0 ? "BOX_EARLY" : "STAY_OUT";
  const stackP2Act = stackP2Idx === 0 ? "BOX_EARLY" : "STAY_OUT";

  const explanation =
    eqType === "PURE_NASH"
      ? `Pure Nash equilibrium at P1 ${nashP1 === 1 ? "box early" : "stay out"} and P2 ${nashP2 === 1 ? "box early" : "stay out"}. Net undercut gain is ${undercutNet >= 0 ? "+" : ""}${undercutNet.toFixed(2)}s/lap.`
      : `No pure equilibrium exists because P1 prefers to match P2 while P2 prefers the opposite move. Mixed Nash assigns P1 ${(nashP1 * 100).toFixed(0)}% box early and P2 ${(nashP2 * 100).toFixed(0)}% box early.`;

  return {
    p1Payoffs: p1,
    p2Payoffs: p2,
    nashP1BoxProb: nashP1,
    nashP2BoxProb: nashP2,
    equilibriumType: eqType,
    stackelbergP1Action: stackP1Act,
    stackelbergP2Response: stackP2Act,
    explanation,
  };
}

export function evaluateTrafficGapWindow(
  slots: readonly ReleaseWindowSlot[],
  minGapThresholdS: number,
): {
  cleanSlotCount: number;
  totalSlots: number;
  bestSlotOffsetS: number | null;
  bestNetDeltaS: number | null;
} {
  const qualifying = slots.filter((s) => s.min_gap_ahead_s >= minGapThresholdS);
  if (qualifying.length === 0) {
    return {
      cleanSlotCount: 0,
      totalSlots: slots.length,
      bestSlotOffsetS: null,
      bestNetDeltaS: null,
    };
  }
  const best = qualifying.reduce((acc, cur) =>
    cur.net_delta_s < acc.net_delta_s ? cur : acc,
  );
  return {
    cleanSlotCount: qualifying.length,
    totalSlots: slots.length,
    bestSlotOffsetS: best.release_offset_s,
    bestNetDeltaS: best.net_delta_s,
  };
}
