import type {
  CaseStudyAuditBundle,
  IncidentScenarioId,
  LapTimelineFrame,
  RejoinProjection,
  SimCarInitialState,
  SimInitialGrid,
  SimPerturbation,
} from "../types";

export const DEFAULT_PERTURBATION: SimPerturbation = {
  compound_offset_shift_s: 0,
  sc_hazard_multiplier: 1,
  rival_pit_multiplier: 1,
  stop_std_multiplier: 1,
};

/**
 * Reconstructs a strictly causal 20-car SimInitialGrid at any scrubbed or live lap.
 * Only frames with lap_number <= lapNumber are read so future pits, Safety Cars,
 * and compound changes never leak backward.
 */
export function buildCausalGridAtLap(
  bundle: CaseStudyAuditBundle,
  lapNumber: number,
  scenario: IncidentScenarioId = "baseline",
): { grid: SimInitialGrid; perturbation: SimPerturbation } | null {
  const base = bundle.sim_grid;
  if (!base) return null;

  const causalFrames = bundle.lap_timeline.filter(
    (f) => f.lap_number <= lapNumber,
  );
  const currentFrame = causalFrames[causalFrames.length - 1];
  if (!currentFrame) {
    return {
      grid: applyScenarioToGrid(base, scenario),
      perturbation: scenarioPerturbation(scenario),
    };
  }

  // Track compounds used, last pit lap, and neutralization recency strictly causally.
  const usedCompounds = new Map<number, Set<string>>();
  const lastPitLap = new Map<number, number>();
  const prevStops = new Map<number, number>();
  let lapsSinceNeut = 12;

  for (const fr of causalFrames) {
    if (
      fr.track_status === "SC" ||
      fr.track_status === "VSC" ||
      fr.track_status === "RED"
    ) {
      lapsSinceNeut = 0;
    } else {
      lapsSinceNeut += 1;
    }
    for (const car of fr.cars) {
      let set = usedCompounds.get(car.driver_number);
      if (!set) {
        set = new Set<string>();
        usedCompounds.set(car.driver_number, set);
      }
      set.add(car.compound.toUpperCase());
      const before = prevStops.get(car.driver_number) ?? 0;
      if (car.stops_completed > before) {
        lastPitLap.set(car.driver_number, fr.lap_number);
      }
      prevStops.set(car.driver_number, car.stops_completed);
    }
  }

  const baseByDriver = new Map<number, SimCarInitialState>();
  for (const c of base.cars) {
    baseByDriver.set(c.driver_number, c);
  }

  // Anchor leader elapsed time from the current lap so relative gaps match live timing exactly.
  const refLapS = 94.0;
  const leaderElapsed = currentFrame.lap_number * refLapS;

  const cars: SimCarInitialState[] = currentFrame.cars.map((car) => {
    const prior = baseByDriver.get(car.driver_number);
    const comp = car.compound.toUpperCase();
    const used = usedCompounds.get(car.driver_number) ?? new Set([comp]);
    const pooledSlope = base.pooled_compound_slope_mean[comp] ?? 0.06;
    const rawBeta = car.deg_slope_mean ?? prior?.beta_mean ?? pooledSlope;
    const clampedBeta = Math.max(0.01, Math.min(0.28, rawBeta));

    // Preserve compound offset parity when a car pits onto a different compound after decision_lap,
    // and gently blend live ML-1 green-flag pace updates without letting SC/out-laps corrupt alpha.
    const priorComp = (prior?.compound ?? comp).toUpperCase();
    const priorCompOff = base.compound_offset_vs_medium[priorComp] ?? 0;
    const currCompOff = base.compound_offset_vs_medium[comp] ?? 0;
    let alphaMean =
      (prior?.alpha_mean ?? refLapS) + (currCompOff - priorCompOff);
    if (
      currentFrame.track_status === "GREEN" &&
      car.pred_lap_h1_s !== null &&
      car.pred_lap_h1_s > 55 &&
      car.pred_lap_h1_s < 160 &&
      car.tyre_age >= 2
    ) {
      const impliedAlpha =
        car.pred_lap_h1_s +
        base.fuel_burn_s_per_lap * (currentFrame.lap_number + 1) -
        clampedBeta * (car.tyre_age + 1);
      const resid = impliedAlpha - alphaMean;
      if (Math.abs(resid) < 3.0) {
        alphaMean += 0.25 * Math.max(-0.45, Math.min(0.45, resid));
      }
    }

    return {
      driver_number: car.driver_number,
      driver_code: car.driver_code,
      team_name: car.team_name,
      lap_number: currentFrame.lap_number,
      cum_time_s: leaderElapsed + Math.max(0, car.gap_to_leader_s),
      compound: comp,
      tyre_age: car.tyre_age,
      stint_number: car.stops_completed + 1,
      stops_completed: car.stops_completed,
      used_soft: used.has("SOFT"),
      used_medium: used.has("MEDIUM"),
      used_hard: used.has("HARD"),
      used_wet_ever: used.has("INTERMEDIATE") || used.has("WET"),
      start_compound: prior?.start_compound ?? comp,
      alpha_mean: alphaMean,
      alpha_std: prior?.alpha_std ?? 0.45,
      beta_mean: clampedBeta,
      beta_std: prior?.beta_std ?? 0.025,
      alpha_beta_cov: prior?.alpha_beta_cov ?? 0,
      unserved_penalty_s: car.unserved_penalty_s,
      has_unserved_drive_through: car.has_unserved_drive_through,
      st_speed_kph: prior?.st_speed_kph ?? 316,
      pace_drop_last_3: prior?.pace_drop_last_3 ?? 0,
      stuck_in_traffic_laps: prior?.stuck_in_traffic_laps ?? 0,
      last_pit_lap: lastPitLap.get(car.driver_number) ?? 0,
    };
  });

  const isNeutNow =
    currentFrame.track_status === "SC" ||
    currentFrame.track_status === "VSC" ||
    currentFrame.track_status === "RED";

  const rebuilt: SimInitialGrid = {
    ...base,
    decision_lap: currentFrame.lap_number,
    track_temp: currentFrame.track_temp,
    rainfall: currentFrame.rainfall,
    is_neutralized_now: isNeutNow,
    laps_since_neutralized: isNeutNow ? 0 : lapsSinceNeut,
    cars,
  };

  return {
    grid: applyScenarioToGrid(rebuilt, scenario),
    perturbation: scenarioPerturbation(scenario),
  };
}

function applyScenarioToGrid(
  grid: SimInitialGrid,
  scenario: IncidentScenarioId,
): SimInitialGrid {
  if (scenario === "sc_now") {
    return { ...grid, is_neutralized_now: true, laps_since_neutralized: 0 };
  }
  if (scenario === "slow_stop") {
    return { ...grid, pit_lane_loss_s: grid.pit_lane_loss_s + 2.0 };
  }
  if (scenario === "deg_spike") {
    const scaledPool: Record<string, number> = {};
    for (const [k, v] of Object.entries(grid.pooled_compound_slope_mean)) {
      scaledPool[k] = v * 1.25;
    }
    return {
      ...grid,
      pooled_compound_slope_mean: scaledPool,
      cars: grid.cars.map((c) => ({
        ...c,
        beta_mean: Math.min(0.32, c.beta_mean * 1.25),
      })),
    };
  }
  return grid;
}

function scenarioPerturbation(scenario: IncidentScenarioId): SimPerturbation {
  if (scenario === "slow_stop") {
    return { ...DEFAULT_PERTURBATION, stop_std_multiplier: 1.6 };
  }
  if (scenario === "deg_spike") {
    return { ...DEFAULT_PERTURBATION, compound_offset_shift_s: -0.15 };
  }
  return DEFAULT_PERTURBATION;
}

/**
 * Projects where a car rejoins the live track order after absorbing pit-lane loss
 * plus any expected traffic delay.
 */
export function computeRejoinProjection(
  frame: LapTimelineFrame | null,
  driverNumber: number,
  pitLossS: number,
  trafficDelayS = 0,
): RejoinProjection | null {
  if (!frame || frame.cars.length === 0) return null;
  const ego = frame.cars.find((c) => c.driver_number === driverNumber);
  if (!ego) return null;

  const rejoinGap = ego.gap_to_leader_s + pitLossS + Math.max(0, trafficDelayS);
  const others = frame.cars
    .filter((c) => c.driver_number !== driverNumber)
    .slice()
    .sort((a, b) => a.gap_to_leader_s - b.gap_to_leader_s);

  let carsAhead = 0;
  let aheadCar = null;
  let behindCar = null;
  for (const c of others) {
    if (c.gap_to_leader_s <= rejoinGap) {
      carsAhead += 1;
      aheadCar = c;
    } else if (!behindCar) {
      behindCar = c;
    }
  }

  const projectedPosition = carsAhead + 1;
  const gapToCarAheadS = aheadCar ? rejoinGap - aheadCar.gap_to_leader_s : null;
  const gapToCarBehindS = behindCar
    ? behindCar.gap_to_leader_s - rejoinGap
    : null;
  const inTraffic = gapToCarAheadS !== null && gapToCarAheadS < 1.8;

  let summary = `P${projectedPosition} clear`;
  if (aheadCar && gapToCarAheadS !== null) {
    summary = inTraffic
      ? `P${projectedPosition}, ${gapToCarAheadS.toFixed(1)}s behind ${aheadCar.driver_code}`
      : `P${projectedPosition}, ${gapToCarAheadS.toFixed(1)}s clear of ${aheadCar.driver_code}`;
  } else if (behindCar && gapToCarBehindS !== null) {
    summary = `P1, ${gapToCarBehindS.toFixed(1)}s ahead of ${behindCar.driver_code}`;
  }

  return {
    projectedPosition,
    carAheadCode: aheadCar?.driver_code ?? null,
    gapToCarAheadS,
    carBehindCode: behindCar?.driver_code ?? null,
    gapToCarBehindS,
    inTraffic,
    summary,
  };
}
