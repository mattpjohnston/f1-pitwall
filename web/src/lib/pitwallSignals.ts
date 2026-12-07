import type {
  DryCompound,
  IncidentScenarioId,
  KeyRaceEvent,
  LapTimelineCarFrame,
  LapTimelineFrame,
  LiveAlert,
  NashPitDuelResult,
  PitWindowRegretCurve,
  RadioCallSummary,
  RejoinProjection,
} from "../types";

export interface PitWindowBanner {
  status: "BOX_NOW" | "OPEN" | "CLOSED";
  label: string;
  tone: "papaya" | "amber" | "muted";
}

export interface UndercutThreat {
  rival: LapTimelineCarFrame;
  gapBehindS: number;
  pitProb: number;
  justPitted: boolean;
  label: string;
}

export function detectPitWindowBanner(
  currentLap: number,
  bestPitLap: number | null,
): PitWindowBanner {
  if (bestPitLap === null) {
    return {
      status: "CLOSED",
      label: "Stay out on current tyres",
      tone: "muted",
    };
  }
  const lapsUntil = bestPitLap - currentLap;
  if (lapsUntil <= 1 && lapsUntil >= -1) {
    return {
      status: "BOX_NOW",
      label: `Box call active: Lap ${bestPitLap}`,
      tone: "papaya",
    };
  }
  if (lapsUntil <= 3 && lapsUntil > 1) {
    return {
      status: "OPEN",
      label: `Pit window opens in ${lapsUntil} laps`,
      tone: "amber",
    };
  }
  return {
    status: "CLOSED",
    label: `Window closed · Target Lap ${bestPitLap}`,
    tone: "muted",
  };
}

export function detectUndercutThreat(
  frame: LapTimelineFrame | null,
  targetDriverNumber: number,
): UndercutThreat | null {
  if (!frame) return null;
  const ego = frame.cars.find((c) => c.driver_number === targetDriverNumber);
  if (!ego) return null;

  const candidates = frame.cars
    .filter((c) => c.driver_number !== targetDriverNumber)
    .map((c) => ({
      car: c,
      gapBehindS: c.gap_to_leader_s - ego.gap_to_leader_s,
    }))
    .filter((x) => x.gapBehindS > 0 && x.gapBehindS <= 3.5)
    .sort((a, b) => a.gapBehindS - b.gapBehindS);

  for (const item of candidates) {
    const prob = item.car.pit_next_lap_prob ?? 0;
    const justPitted = item.car.tyre_age <= 2 && ego.tyre_age >= 9;
    if (justPitted || prob >= 0.25) {
      const detail = justPitted
        ? `just boxed on fresh ${item.car.compound}`
        : `pit odds ${(prob * 100).toFixed(0)}%`;
      return {
        rival: item.car,
        gapBehindS: item.gapBehindS,
        pitProb: prob,
        justPitted,
        label: `Undercut watch: ${item.car.driver_code} +${item.gapBehindS.toFixed(1)}s, ${detail}`,
      };
    }
  }
  return null;
}

export function pickClosestRival(
  frame: LapTimelineFrame | null,
  targetDriverNumber: number,
): LapTimelineCarFrame | null {
  if (!frame || frame.cars.length < 2) return null;
  const ego = frame.cars.find((c) => c.driver_number === targetDriverNumber);
  if (!ego) return frame.cars[1] ?? null;

  const sorted = frame.cars
    .filter((c) => c.driver_number !== targetDriverNumber)
    .slice()
    .sort(
      (a, b) =>
        Math.abs(a.gap_to_leader_s - ego.gap_to_leader_s) -
        Math.abs(b.gap_to_leader_s - ego.gap_to_leader_s),
    );
  return sorted[0] ?? null;
}

export function buildLiveAlertFeed(
  framesUpToLap: LapTimelineFrame[],
  targetDriverNumber: number,
  visibleKeyEvents: KeyRaceEvent[],
): LiveAlert[] {
  const alerts: LiveAlert[] = [];
  let prevStatus: string | null = null;
  const prevStops = new Map<number, number>();

  for (const fr of framesUpToLap) {
    if (
      prevStatus === "GREEN" &&
      (fr.track_status === "SC" ||
        fr.track_status === "VSC" ||
        fr.track_status === "RED")
    ) {
      alerts.push({
        id: `status-${fr.lap_number}-${fr.track_status}`,
        lap: fr.lap_number,
        severity: "critical",
        tag: fr.track_status,
        message: `${fr.track_status} deployed on Lap ${fr.lap_number}. Pit loss drops by roughly 10s.`,
      });
    }
    prevStatus = fr.track_status;

    const ego = fr.cars.find((c) => c.driver_number === targetDriverNumber);
    for (const c of fr.cars) {
      const before = prevStops.get(c.driver_number) ?? 0;
      if (c.stops_completed > before && ego) {
        const gapDiff = Math.abs(c.gap_to_leader_s - ego.gap_to_leader_s);
        if (c.driver_number === targetDriverNumber) {
          alerts.push({
            id: `pit-ego-${fr.lap_number}`,
            lap: fr.lap_number,
            severity: "info",
            tag: "STOP",
            message: `${c.driver_code} completed stop ${c.stops_completed} onto ${c.compound}.`,
          });
        } else if (gapDiff <= 6.0) {
          alerts.push({
            id: `pit-rival-${fr.lap_number}-${c.driver_number}`,
            lap: fr.lap_number,
            severity: "warn",
            tag: "RIVAL PIT",
            message: `Nearby rival ${c.driver_code} boxed onto ${c.compound}. Evaluate cover stop.`,
          });
        }
      }
      prevStops.set(c.driver_number, c.stops_completed);
    }

    if (ego && (ego.deg_slope_mean ?? 0) >= 0.14 && fr.lap_number % 4 === 0) {
      alerts.push({
        id: `wear-${fr.lap_number}`,
        lap: fr.lap_number,
        severity: "warn",
        tag: "TYRE WEAR",
        message: `${ego.driver_code} Kalman wear slope reached +${(ego.deg_slope_mean ?? 0).toFixed(3)} s/lap on ${ego.compound}.`,
      });
    }
  }

  for (const ev of visibleKeyEvents) {
    if (ev.kind === "PENALTY") {
      alerts.push({
        id: `ev-pen-${ev.lap_number}`,
        lap: ev.lap_number,
        severity: "warn",
        tag: "PENALTY",
        message: ev.label,
      });
    }
  }

  return alerts.sort((a, b) => b.lap - a.lap).slice(0, 8);
}

export function buildRadioCallFromSweep(
  curve: PitWindowRegretCurve,
  currentLap: number,
  nextCompound: DryCompound,
  scenario: IncidentScenarioId,
  rejoin: RejoinProjection | null,
  runtimeMs: number,
): RadioCallSummary {
  const bestOpt =
    curve.options.find((o) => o.candidate_pit_lap === curve.best_pit_lap) ??
    curve.options[0];
  const stayOpt =
    curve.options.find((o) => o.candidate_pit_lap === null) ??
    curve.options[curve.options.length - 1];
  const deltaPts =
    bestOpt && stayOpt ? bestOpt.expected_points - stayOpt.expected_points : 0;
  const finishRange = bestOpt
    ? `P${bestOpt.p10_finish_pos} to P${bestOpt.p90_finish_pos}`
    : "—";

  if (curve.best_pit_lap === null) {
    return {
      stamp: "STAY OUT",
      tone: "green",
      rationale: `Staying out scores ${curve.best_expected_points.toFixed(2)} expected points from Lap ${currentLap}.`,
      deltaPtsVsStayOut: 0,
      recommendedLap: null,
      finishRange,
      probAheadPct: null,
      rejoin,
      runtimeMs,
    };
  }

  const lapsAway = curve.best_pit_lap - currentLap;
  if (lapsAway <= 1) {
    const isSc = scenario === "sc_now";
    return {
      stamp: isSc
        ? `BOX UNDER SAFETY CAR · ${nextCompound}`
        : `BOX THIS LAP · ${nextCompound}`,
      tone: isSc ? "blue" : "papaya",
      rationale: isSc
        ? `Cheap pit stop under Safety Car adds ${deltaPts >= 0 ? "+" : ""}${deltaPts.toFixed(2)} expected points over staying out.`
        : `Boxing on Lap ${curve.best_pit_lap} onto ${nextCompound} adds ${deltaPts >= 0 ? "+" : ""}${deltaPts.toFixed(2)} expected points over staying out.`,
      deltaPtsVsStayOut: deltaPts,
      recommendedLap: curve.best_pit_lap,
      finishRange,
      probAheadPct: null,
      rejoin,
      runtimeMs,
    };
  }

  return {
    stamp: `STAY OUT · BOX LAP ${curve.best_pit_lap}`,
    tone: "green",
    rationale: `Hold track position for ${lapsAway} laps, then box on Lap ${curve.best_pit_lap} onto ${nextCompound} for ${curve.best_expected_points.toFixed(2)} expected points.`,
    deltaPtsVsStayOut: deltaPts,
    recommendedLap: curve.best_pit_lap,
    finishRange,
    probAheadPct: null,
    rejoin,
    runtimeMs,
  };
}

export function buildRadioCallFromDuel(
  duel: NashPitDuelResult,
  currentLap: number,
  nextCompound: DryCompound,
  rejoin: RejoinProjection | null,
  runtimeMs: number,
): RadioCallSummary {
  const rivalNowLap =
    duel.candidate_laps.find((l) => l !== null) ?? currentLap + 1;
  const cellsAgainstRivalNow = duel.cells.filter(
    (c) => c.rival_pit_lap === rivalNowLap,
  );
  const bestCell =
    cellsAgainstRivalNow
      .slice()
      .sort((a, b) => b.ego_expected_points - a.ego_expected_points)[0] ??
    duel.cells[0];

  const stayCell =
    cellsAgainstRivalNow[cellsAgainstRivalNow.length - 1] ??
    duel.cells[duel.cells.length - 1];
  const recommendedLap = bestCell?.ego_pit_lap ?? duel.stackelberg_ego_lap;
  const coverNow = recommendedLap !== null && recommendedLap <= currentLap + 1;
  const deltaPts =
    bestCell && stayCell
      ? bestCell.ego_expected_points - stayCell.ego_expected_points
      : 0;
  const probAheadPct =
    (bestCell?.prob_ego_ahead ?? duel.stackelberg_prob_ego_ahead) * 100;

  return {
    stamp: coverNow
      ? `COVER ${duel.rival_driver_code} THIS LAP · ${nextCompound}`
      : `OVERCUT ${duel.rival_driver_code} TO LAP ${recommendedLap ?? currentLap + 2}`,
    tone: coverNow ? "amber" : "green",
    rationale: coverNow
      ? `If ${duel.rival_driver_code} pits now, covering immediately gives ${probAheadPct.toFixed(0)}% odds of staying ahead.`
      : `Let ${duel.rival_driver_code} pit into traffic and extend to Lap ${recommendedLap ?? currentLap + 2} for ${probAheadPct.toFixed(0)}% odds of finishing ahead.`,
    deltaPtsVsStayOut: deltaPts,
    recommendedLap,
    finishRange: bestCell
      ? `P${bestCell.ego_expected_pos.toFixed(1)} avg`
      : "—",
    probAheadPct,
    rejoin,
    runtimeMs,
  };
}
