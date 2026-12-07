import type {
  LapHazardPoint,
  LapTimelineFrame,
  SafetyCarForecast,
  SCTimingModelBundle,
} from "../types";

export interface CausalSCHistory {
  prevScCount: number;
  lapsSinceLastSc: number | null;
  isNeutralizedNow: boolean;
}

/**
 * Counts prior Safety Car / VSC periods and laps since the most recent restart
 * strictly from frames up to the current lap.
 */
export function deriveCausalSCHistory(
  framesUpToLap: LapTimelineFrame[],
): CausalSCHistory {
  let prevScCount = 0;
  let lastScEndLap: number | null = null;
  let wasNeut = false;

  for (const fr of framesUpToLap) {
    const isNeut = fr.track_status === "SC" || fr.track_status === "VSC";
    if (wasNeut && !isNeut) {
      prevScCount += 1;
      lastScEndLap = Math.max(1, fr.lap_number - 1);
    }
    wasNeut = isNeut;
  }

  const latest = framesUpToLap[framesUpToLap.length - 1];
  const lapsSinceLastSc =
    latest && prevScCount > 0 && lastScEndLap !== null
      ? Math.max(0, latest.lap_number - lastScEndLap)
      : null;

  return {
    prevScCount,
    lapsSinceLastSc,
    isNeutralizedNow: wasNeut,
  };
}

function perLapProb(
  model: SCTimingModelBundle,
  params: {
    lap: number;
    totalLaps: number;
    circuit: string;
    rainfall: number;
    prevScCount: number;
    lapsSinceSc: number | null;
    packTightness?: number;
  },
): number {
  const cRate = model.circuit_sc_rates[params.circuit] ?? model.global_lap_rate;
  const isLap1 = params.lap === 1 ? 1 : 0;
  const isLap23 = params.lap === 2 || params.lap === 3 ? 1 : 0;
  const lapFrac = Math.max(
    0,
    Math.min(1, params.lap / Math.max(1, params.totalLaps)),
  );
  const isLate = lapFrac >= 0.65 ? 1 : 0;
  const tau = model.restart_decay_tau || 2.5;
  const excite =
    params.prevScCount > 0 &&
    params.lapsSinceSc !== null &&
    params.lapsSinceSc <= 8
      ? Math.exp(-Math.max(1, params.lapsSinceSc) / tau)
      : 0;
  const packTightness = Math.max(0, Math.min(1, params.packTightness ?? 0.35));

  const x = [
    isLap1,
    isLap23,
    lapFrac,
    isLate,
    Math.max(0, Math.min(0.25, cRate)),
    params.rainfall > 0 ? 1 : 0,
    Math.min(3, Math.max(0, params.prevScCount)),
    excite,
    packTightness,
  ];

  let z = model.intercept;
  for (let i = 0; i < model.coef.length; i += 1) {
    const sc = model.scaler_scale[i] > 1e-9 ? model.scaler_scale[i] : 1;
    const xi = x[i] ?? model.scaler_mean[i];
    z += model.coef[i] * ((xi - model.scaler_mean[i]) / sc);
  }
  const p = 1 / (1 + Math.exp(-Math.max(-20, Math.min(20, z))));
  return Math.max(0.001, Math.min(0.65, p));
}

/**
 * Exact client-side SC-HAWKES forecast matching src/f1_core/models/sc_timing.py.
 */
export function computeSafetyCarForecast(
  model: SCTimingModelBundle,
  opts: {
    circuit: string;
    currentLap: number;
    totalLaps: number;
    rainfall: number;
    prevScCount: number;
    lapsSinceLastSc: number | null;
  },
): SafetyCarForecast {
  const cRate = model.circuit_sc_rates[opts.circuit] ?? model.global_lap_rate;
  if (opts.currentLap >= opts.totalLaps) {
    return {
      circuit: opts.circuit,
      current_lap: opts.currentLap,
      total_laps: opts.totalLaps,
      prev_sc_count: opts.prevScCount,
      laps_since_last_sc: opts.lapsSinceLastSc,
      rainfall: opts.rainfall,
      circuit_prior_rate: cRate,
      prob_any_remaining: 0,
      prob_next_5_laps: 0,
      expected_remaining_sc: 0,
      most_likely_lap: null,
      median_next_lap: null,
      expected_next_lap: null,
      lap_profile: [],
    };
  }

  let surv = 1;
  let surv5 = 1;
  let expCount = 0;
  let bestLap: number | null = null;
  let bestPmf = -1;
  const profile: LapHazardPoint[] = [];

  for (
    let idx = 0, lap = opts.currentLap + 1;
    lap <= opts.totalLaps;
    idx += 1, lap += 1
  ) {
    const effSince =
      opts.prevScCount > 0 && opts.lapsSinceLastSc !== null
        ? opts.lapsSinceLastSc + idx + 1
        : null;
    const h = perLapProb(model, {
      lap,
      totalLaps: opts.totalLaps,
      circuit: opts.circuit,
      rainfall: opts.rainfall,
      prevScCount: opts.prevScCount,
      lapsSinceSc: effSince,
    });
    const pmf = surv * h;
    surv *= 1 - h;
    if (idx < 5) surv5 *= 1 - h;
    expCount += h;
    if (pmf > bestPmf) {
      bestPmf = pmf;
      bestLap = lap;
    }
    profile.push({
      lap,
      per_lap_prob: h,
      first_arrival_prob: pmf,
      cum_prob_by_lap: 1 - surv,
    });
  }

  const probAny = 1 - surv;
  let medianLap: number | null = null;
  let expectedLap: number | null = null;
  if (probAny > 1e-6) {
    const half = 0.5 * probAny;
    let acc = 0;
    let weighted = 0;
    for (const pt of profile) {
      acc += pt.first_arrival_prob;
      weighted += pt.lap * pt.first_arrival_prob;
      if (medianLap === null && acc >= half) medianLap = pt.lap;
    }
    expectedLap = Math.round((weighted / probAny) * 10) / 10;
  }

  return {
    circuit: opts.circuit,
    current_lap: opts.currentLap,
    total_laps: opts.totalLaps,
    prev_sc_count: opts.prevScCount,
    laps_since_last_sc: opts.lapsSinceLastSc,
    rainfall: opts.rainfall,
    circuit_prior_rate: cRate,
    prob_any_remaining: probAny,
    prob_next_5_laps: 1 - surv5,
    expected_remaining_sc: expCount,
    most_likely_lap: bestLap,
    median_next_lap: medianLap,
    expected_next_lap: expectedLap,
    lap_profile: profile,
  };
}
