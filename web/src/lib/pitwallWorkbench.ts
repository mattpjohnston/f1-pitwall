import { buildCausalGridAtLap } from "./lapGridBuilder";
import type {
  CaseStudyAuditBundle,
  DryCompound,
  LapTimelineCarFrame,
  LapTimelineFrame,
  PracticeIntelligenceBundle,
  QualifyingIntelligenceBundle,
  SimCarInitialState,
  TrackStatus,
} from "../types";

export type PitRegime = "green" | "vsc" | "sc";

export interface PitWindowBand {
  regime: PitRegime;
  pitLossS: number;
  bandCenterOffsetS: number;
  bandLowOffsetS: number;
  bandHighOffsetS: number;
}

export interface RaceTracePitMarker {
  lap: number;
  driverNumber: number;
  driverCode: string;
  compound: string;
  yOffsetS: number;
}

export interface RaceTraceDriverSeries {
  driverNumber: number;
  driverCode: string;
  teamName: string;
  color: string;
  currentGapS: number;
  points: { lap: number; yOffsetS: number; compound: string; pos: number }[];
}

export interface RaceTraceBand {
  startLap: number;
  endLap: number;
  status: TrackStatus;
}

export interface RaceTraceResult {
  focusDriverNumber: number;
  focusDriverCode: string;
  laps: number[];
  series: RaceTraceDriverSeries[];
  neutralizationBands: RaceTraceBand[];
  pitMarkers: RaceTracePitMarker[];
  pitLossBand: PitWindowBand;
}

export interface PitExitTrafficRow {
  driverNumber: number;
  driverCode: string;
  teamName: string;
  position: number;
  gapAtPitExitS: number;
  compound: string;
  tyreAge: number;
  dueToPitSoon: boolean;
  pitNextLapProb: number;
}

export interface PitExitPrediction {
  driverNumber: number;
  driverCode: string;
  targetPitLap: number;
  regime: PitRegime;
  pitLossS: number;
  projectedPosition: number;
  carAheadCode: string | null;
  gapAheadS: number | null;
  carAheadDueToPit: boolean;
  carBehindCode: string | null;
  gapBehindS: number | null;
  cleanAir: boolean;
  inDrsTrain: boolean;
  trafficSummary: string;
  trafficLadder: PitExitTrafficRow[];
}

export interface UndercutOvercutAnalysis {
  egoDriverNumber: number;
  egoDriverCode: string;
  rivalDriverNumber: number;
  rivalDriverCode: string;
  nextCompound: DryCompound;
  gapToRivalS: number;
  undercutNetGainS: number;
  overcutNetGainS: number;
  undercutPosSwing: number;
  overcutPosSwing: number;
  expectedPointsDeltaUndercut: number;
  expectedPointsDeltaOvercut: number;
  winOddsDeltaPct: number;
  freshVsWornDeltaSPerLap: number;
  outLapWarmupDeltaS: number;
  crossoverLap: number | null;
  coverLapDeadline: number;
  optimalOneStopWindow: [number, number];
  optimalTwoStopWindows: [[number, number], [number, number]] | null;
  verdict: string;
}

export interface CatchPassDefenseStatus {
  carAheadCode: string | null;
  gapAheadS: number | null;
  closingRateAheadSPerLap: number;
  lapsToDrs: number | null;
  passProbBeforeFinish: number;
  carBehindCode: string | null;
  gapBehindS: number | null;
  closingRateBehindSPerLap: number;
  lapsUntilAttacked: number | null;
  defenseRiskLevel: "LOW" | "MEDIUM" | "HIGH";
}

export interface TeammateAndPushAlert {
  teammateCode: string | null;
  teammateGapS: number | null;
  doubleStackConflict: boolean;
  doubleStackDelayS: number;
  doubleStackNote: string;
  targetClearCode: string | null;
  requiredPushDeltaSPerLap: number | null;
  clearSummary: string;
}

export interface DriverTyreSetAllocation {
  driverNumber: number;
  driverCode: string;
  teamName: string;
  remNewSoft: number;
  remNewMedium: number;
  remNewHard: number;
  scrubbedSoft: number;
  scrubbedMedium: number;
  scrubbedHard: number;
}

export interface StintBlock {
  stintNumber: number;
  compound: string;
  startLap: number;
  endLap: number;
  laps: number;
}

export interface DriverTyreMatrixRow {
  driverNumber: number;
  driverCode: string;
  teamName: string;
  position: number;
  compound: string;
  tyreAge: number;
  wearSlopeSPerLap: number;
  cliffRiskNext3: number;
  lapsToCliff: number | null;
  twoCompoundCompliant: boolean;
  blueFlagTrafficLaps: number | null;
  stints: StintBlock[];
  allocation: DriverTyreSetAllocation;
}

export interface TyreDegCurveSeries {
  compound: DryCompound;
  points: { tyreAge: number; deltaS: number }[];
  cliffAge: number;
}

export interface TyreDeskSummary {
  degCurves: TyreDegCurveSeries[];
  matrix: DriverTyreMatrixRow[];
  crossoverStatus: string;
  wetCrossoverGapS: number;
}

export interface MultiCarPlanSpec {
  driverNumber: number;
  stops: { lap: number; compound: DryCompound }[];
}

export interface StrategyScenarioOverrides {
  scLap: number | null;
  scMode: "NONE" | "VSC" | "SC";
  rainOnsetLap: number | null;
  slowStopExtraS: number;
  penaltyS: number;
  wearSpikeMultiplier: number;
}

export interface MultiCarProjectedRow {
  driverNumber: number;
  driverCode: string;
  teamName: string;
  currentPos: number;
  projectedPos: number;
  posDelta: number;
  projectedGapS: number;
  winProb: number;
  podiumProb: number;
  firstStopExitPos: number | null;
  plannedStopsText: string;
}

export interface MultiCarPlanProjection {
  rows: MultiCarProjectedRow[];
  egoPosDelta: number;
  egoWinDeltaPct: number;
  headline: string;
}

export interface PostRaceDebriefSummary {
  actualPitLap: number | null;
  optimalPitLap: number | null;
  actualFinishPos: number;
  pointsDeltaVsOptimal: number;
  turningPoints: { lap: number; title: string; detail: string }[];
  verdict: string;
}

export interface ContingencyPlanCard {
  planId: "A" | "B" | "C";
  label: string;
  headline: string;
  stopLap: number;
  compound: DryCompound;
  exitPos: number;
  exitTraffic: string;
  projectedFinishPos: number;
  expectedPoints: number;
  rationale: string;
}

export interface ScVscTriggerCell {
  lap: number;
  scBoxDeltaPts: number;
  vscBoxDeltaPts: number;
  scCall: "BOX NOW" | "STAY OUT";
  vscCall: "BOX NOW" | "STAY OUT";
}

export interface ContingencyStrategyTree {
  focusDriverCode: string;
  rivalDriverCode: string;
  scNext5ProbPct: number;
  scRemainingProbPct: number;
  plans: ContingencyPlanCard[];
  triggerWindow: ScVscTriggerCell[];
  scSweetSpotLaps: [number, number] | null;
  vscSweetSpotLaps: [number, number] | null;
  coverTriggerRule: string;
  wetCrossoverRule: string;
}

export interface DecisionAttributionDriver {
  id: string;
  label: string;
  deltaSeconds: number;
  deltaPoints: number;
  summary: string;
}

export interface DecisionAttributionSummary {
  recommendation: "BOX NOW" | "STAY OUT";
  netGainSeconds: number;
  netGainPoints: number;
  drivers: DecisionAttributionDriver[];
}

const COMPOUND_VIABLE: Record<string, number> = {
  SOFT: 22,
  MEDIUM: 34,
  HARD: 46,
  INTERMEDIATE: 36,
  WET: 36,
};

const F1_POINTS = [25, 18, 15, 12, 10, 8, 6, 4, 2, 1];

function pointsForPos(pos: number): number {
  return pos >= 1 && pos <= 10 ? (F1_POINTS[pos - 1] ?? 0) : 0;
}

function driverTraceColor(idx: number, isFocus: boolean): string {
  if (isFocus) return "#ff4d00";
  const palette = [
    "#22d3ee",
    "#f59e0b",
    "#38bdf8",
    "#a855f7",
    "#10b981",
    "#f43f5e",
    "#94a3b8",
  ];
  return palette[idx % palette.length] ?? "#94a3b8";
}

export function regimePitLoss(
  bundle: CaseStudyAuditBundle,
  regime: PitRegime,
): number {
  const baseLane = bundle.sim_grid?.pit_lane_loss_s ?? 21.0;
  const outPen = Math.max(0, bundle.sim_grid?.out_lap_penalty_s ?? 1.8);
  const full = baseLane + outPen;
  if (regime === "vsc") return Number((full * 0.62).toFixed(2));
  if (regime === "sc") return Number((full * 0.5).toFixed(2));
  return Number(full.toFixed(2));
}

function getCausalFrames(
  bundle: CaseStudyAuditBundle,
  currentLap: number,
): LapTimelineFrame[] {
  return bundle.lap_timeline.filter((f) => f.lap_number <= currentLap);
}

export function buildRaceTrace(
  bundle: CaseStudyAuditBundle,
  currentLap: number,
  driverNumbers: number[],
  focusDriverNumber: number,
  regime: PitRegime,
): RaceTraceResult {
  const frames = getCausalFrames(bundle, currentLap);
  const lastFrame = frames[frames.length - 1];
  const uniqueDrivers = Array.from(
    new Set([focusDriverNumber, ...driverNumbers]),
  );
  const pitLossS = regimePitLoss(bundle, regime);

  const prevStops = new Map<number, number>();
  const pitMarkers: RaceTracePitMarker[] = [];
  const bands: RaceTraceBand[] = [];
  let activeBand: RaceTraceBand | null = null;

  for (const fr of frames) {
    const isNeut =
      fr.track_status === "SC" ||
      fr.track_status === "VSC" ||
      fr.track_status === "RED";
    if (isNeut) {
      if (activeBand && activeBand.status === fr.track_status) {
        activeBand.endLap = fr.lap_number;
      } else {
        if (activeBand) bands.push(activeBand);
        activeBand = {
          startLap: fr.lap_number,
          endLap: fr.lap_number,
          status: fr.track_status,
        };
      }
    } else if (activeBand) {
      bands.push(activeBand);
      activeBand = null;
    }

    for (const c of fr.cars) {
      const before = prevStops.get(c.driver_number) ?? 0;
      if (
        c.stops_completed > before &&
        uniqueDrivers.includes(c.driver_number)
      ) {
        pitMarkers.push({
          lap: fr.lap_number,
          driverNumber: c.driver_number,
          driverCode: c.driver_code,
          compound: c.compound,
          yOffsetS: -c.gap_to_leader_s,
        });
      }
      prevStops.set(c.driver_number, c.stops_completed);
    }
  }
  if (activeBand) bands.push(activeBand);

  const series: RaceTraceDriverSeries[] = [];
  for (let i = 0; i < uniqueDrivers.length; i++) {
    const dn = uniqueDrivers[i]!;
    const points: {
      lap: number;
      yOffsetS: number;
      compound: string;
      pos: number;
    }[] = [];
    let code = `#${dn}`;
    let team = "";
    let lastGap = 0;

    for (const fr of frames) {
      const c = fr.cars.find((x) => x.driver_number === dn);
      if (!c) continue;
      code = c.driver_code;
      team = c.team_name;
      lastGap = c.gap_to_leader_s;
      points.push({
        lap: fr.lap_number,
        yOffsetS: Number((-c.gap_to_leader_s).toFixed(2)),
        compound: c.compound,
        pos: c.live_position,
      });
    }

    if (points.length > 0) {
      series.push({
        driverNumber: dn,
        driverCode: code,
        teamName: team,
        color: driverTraceColor(i, dn === focusDriverNumber),
        currentGapS: lastGap,
        points,
      });
    }
  }

  const focusCar = lastFrame?.cars.find(
    (c) => c.driver_number === focusDriverNumber,
  );
  const focusGap = focusCar?.gap_to_leader_s ?? 0;
  const center = -(focusGap + pitLossS);

  return {
    focusDriverNumber,
    focusDriverCode: focusCar?.driver_code ?? bundle.target_driver_code,
    laps: frames.map((f) => f.lap_number),
    series,
    neutralizationBands: bands,
    pitMarkers,
    pitLossBand: {
      regime,
      pitLossS,
      bandCenterOffsetS: Number(center.toFixed(2)),
      bandLowOffsetS: Number((center - 2.0).toFixed(2)),
      bandHighOffsetS: Number((center + 2.0).toFixed(2)),
    },
  };
}

function estimateDriverPaceDeltaSPerLap(
  car: LapTimelineCarFrame,
  gridCar: SimCarInitialState | undefined,
  fieldMedAlpha: number,
  extraLaps: number,
): number {
  const alphaDiff = gridCar ? gridCar.alpha_mean - fieldMedAlpha : 0;
  const beta = car.deg_slope_mean ?? gridCar?.beta_mean ?? 0.05;
  const avgFutureAge = car.tyre_age + extraLaps * 0.5;
  return alphaDiff + beta * avgFutureAge * 0.12;
}

export function predictPitExit(
  bundle: CaseStudyAuditBundle,
  currentLap: number,
  driverNumber: number,
  targetPitLap: number,
  regime: PitRegime,
): PitExitPrediction {
  const pitLap = Math.max(
    currentLap,
    Math.min(bundle.total_laps - 1, targetPitLap),
  );
  const frames = getCausalFrames(bundle, currentLap);
  const lastFrame = frames[frames.length - 1];
  const pitLossS = regimePitLoss(bundle, regime);
  const cars = lastFrame?.cars ?? [];
  const ego = cars.find((c) => c.driver_number === driverNumber) ?? cars[0];

  if (!ego) {
    return {
      driverNumber,
      driverCode: bundle.target_driver_code,
      targetPitLap: pitLap,
      regime,
      pitLossS,
      projectedPosition: 1,
      carAheadCode: null,
      gapAheadS: null,
      carAheadDueToPit: false,
      carBehindCode: null,
      gapBehindS: null,
      cleanAir: true,
      inDrsTrain: false,
      trafficSummary: "Clean air on exit",
      trafficLadder: [],
    };
  }

  const gridCars = bundle.sim_grid?.cars ?? [];
  const gridByDn = new Map(gridCars.map((c) => [c.driver_number, c]));
  const alphas = gridCars.map((c) => c.alpha_mean).sort((a, b) => a - b);
  const medAlpha =
    alphas.length > 0 ? (alphas[Math.floor(alphas.length / 2)] ?? 92.0) : 92.0;
  const horizonLaps = Math.max(0, pitLap - currentLap);

  const egoProjTime =
    ego.gap_to_leader_s +
    horizonLaps *
      estimateDriverPaceDeltaSPerLap(
        ego,
        gridByDn.get(ego.driver_number),
        medAlpha,
        horizonLaps,
      ) +
    pitLossS;

  const others = cars
    .filter((c) => c.driver_number !== ego.driver_number)
    .map((c) => {
      const projT =
        c.gap_to_leader_s +
        horizonLaps *
          estimateDriverPaceDeltaSPerLap(
            c,
            gridByDn.get(c.driver_number),
            medAlpha,
            horizonLaps,
          );
      return { car: c, projTime: projT, relGapS: projT - egoProjTime };
    })
    .sort((a, b) => a.projTime - b.projTime);

  const aheadList = others.filter((o) => o.projTime <= egoProjTime);
  const behindList = others.filter((o) => o.projTime > egoProjTime);
  const ahead = aheadList[aheadList.length - 1] ?? null;
  const behind = behindList[0] ?? null;
  const projectedPosition = aheadList.length + 1;
  const gapAheadS = ahead
    ? Number((egoProjTime - ahead.projTime).toFixed(2))
    : null;
  const gapBehindS = behind
    ? Number((behind.projTime - egoProjTime).toFixed(2))
    : null;
  const cleanAir = (gapAheadS ?? 99) >= 2.2;
  const inDrsTrain =
    (gapAheadS !== null && gapAheadS <= 1.2) ||
    others.some((o) => Math.abs(o.relGapS) <= 1.2);
  const carAheadDueToPit = Boolean(
    ahead && (ahead.car.pit_next_lap_prob ?? 0) >= 0.25,
  );

  const ladder = others
    .filter((o) => Math.abs(o.relGapS) <= 5.5)
    .map((o, idx) => ({
      driverNumber: o.car.driver_number,
      driverCode: o.car.driver_code,
      teamName: o.car.team_name,
      position: idx + 1,
      gapAtPitExitS: Number(o.relGapS.toFixed(2)),
      compound: o.car.compound,
      tyreAge: o.car.tyre_age + horizonLaps,
      dueToPitSoon: (o.car.pit_next_lap_prob ?? 0) >= 0.25,
      pitNextLapProb: o.car.pit_next_lap_prob ?? 0,
    }));

  const aheadTxt = ahead
    ? `+${gapAheadS!.toFixed(1)}s behind ${ahead.car.driver_code}`
    : "Lead car";
  const behindTxt = behind
    ? `-${gapBehindS!.toFixed(1)}s ahead of ${behind.car.driver_code}`
    : "Clear behind";

  return {
    driverNumber: ego.driver_number,
    driverCode: ego.driver_code,
    targetPitLap: pitLap,
    regime,
    pitLossS,
    projectedPosition,
    carAheadCode: ahead?.car.driver_code ?? null,
    gapAheadS,
    carAheadDueToPit,
    carBehindCode: behind?.car.driver_code ?? null,
    gapBehindS,
    cleanAir,
    inDrsTrain,
    trafficSummary: `P${projectedPosition} · ${aheadTxt}, ${behindTxt}`,
    trafficLadder: ladder,
  };
}

export function computeUndercutOvercut(
  bundle: CaseStudyAuditBundle,
  currentLap: number,
  egoDriverNumber: number,
  rivalDriverNumber: number,
  nextCompound: DryCompound,
): UndercutOvercutAnalysis {
  const frames = getCausalFrames(bundle, currentLap);
  const lastFrame = frames[frames.length - 1];
  const cars = lastFrame?.cars ?? [];
  const ego = cars.find((c) => c.driver_number === egoDriverNumber) ?? cars[0];
  const rival =
    cars.find((c) => c.driver_number === rivalDriverNumber) ??
    cars.find((c) => c.driver_number !== ego?.driver_number) ??
    ego;

  if (!ego || !rival) {
    return {
      egoDriverNumber,
      egoDriverCode: bundle.target_driver_code,
      rivalDriverNumber,
      rivalDriverCode: "RIV",
      nextCompound,
      gapToRivalS: 0,
      undercutNetGainS: 0,
      overcutNetGainS: 0,
      undercutPosSwing: 0,
      overcutPosSwing: 0,
      expectedPointsDeltaUndercut: 0,
      expectedPointsDeltaOvercut: 0,
      winOddsDeltaPct: 0,
      freshVsWornDeltaSPerLap: 0.7,
      outLapWarmupDeltaS: 0.9,
      crossoverLap: currentLap + 2,
      coverLapDeadline: currentLap + 1,
      optimalOneStopWindow: [
        Math.max(currentLap, 18),
        Math.min(bundle.total_laps - 8, 32),
      ],
      optimalTwoStopWindows: null,
      verdict: "Insufficient cars to compute battle.",
    };
  }

  const gapToRivalS = Number(
    (ego.gap_to_leader_s - rival.gap_to_leader_s).toFixed(2),
  );
  const compOff = bundle.sim_grid?.compound_offset_vs_medium ?? {
    SOFT: -0.45,
    MEDIUM: 0,
    HARD: 0.35,
  };
  const egoSlope = Math.max(0.03, ego.deg_slope_mean ?? 0.065);
  const rivalSlope = Math.max(0.03, rival.deg_slope_mean ?? 0.065);
  const freshOffset = compOff[nextCompound] ?? 0;
  const currOffset = compOff[ego.compound] ?? 0;

  // Fresh tyre advantage per lap minus worn tyre slope
  const freshGainPerLap = Math.max(
    0.25,
    currOffset -
      freshOffset +
      egoSlope * Math.max(4, ego.tyre_age * 0.65) +
      0.35,
  );
  const outLapWarmupDeltaS = Number(
    (nextCompound === "HARD"
      ? 1.15
      : nextCompound === "MEDIUM"
        ? 0.65
        : 0.2
    ).toFixed(2),
  );

  const exitUnder = predictPitExit(
    bundle,
    currentLap,
    ego.driver_number,
    currentLap,
    "green",
  );
  const trafficPenaltyS = exitUnder.inDrsTrain
    ? 0.85
    : exitUnder.cleanAir
      ? 0
      : 0.4;
  // Net 2-lap undercut effect if ego boxes now and rival boxes 2 laps later
  const undercutNetGainS = Number(
    (freshGainPerLap * 2.0 - outLapWarmupDeltaS - trafficPenaltyS).toFixed(2),
  );
  const overcutNetGainS = Number(
    (
      (rival.tyre_age >= 15
        ? -0.45 + Math.max(0, 0.25 - egoSlope) * 2.0
        : 0.45 + (rival.tyre_age < 8 ? 0.4 : -0.3) - egoSlope * 3.0) +
      (rivalSlope - egoSlope) * 1.5
    ).toFixed(2),
  );

  const egoBehindBy = ego.gap_to_leader_s - rival.gap_to_leader_s;
  const undercutPosSwing = undercutNetGainS > Math.max(0, egoBehindBy) ? 1 : 0;
  const overcutPosSwing = overcutNetGainS > Math.max(0, egoBehindBy) ? 1 : 0;

  const basePts = pointsForPos(ego.live_position);
  const expectedPointsDeltaUndercut = Number(
    (undercutPosSwing * 2.2 + undercutNetGainS * 0.35).toFixed(2),
  );
  const expectedPointsDeltaOvercut = Number(
    (overcutPosSwing * 2.0 + overcutNetGainS * 0.3).toFixed(2),
  );
  const winOddsDeltaPct = Number(
    (
      (undercutNetGainS - overcutNetGainS) *
      (ego.live_position <= 4 ? 3.5 : 0.9)
    ).toFixed(1),
  );

  const lapsToCross = Math.ceil(
    Math.max(
      1,
      (Math.abs(egoBehindBy) + outLapWarmupDeltaS) /
        Math.max(freshGainPerLap, 0.25),
    ),
  );
  const crossoverLap =
    currentLap + lapsToCross <= bundle.total_laps
      ? currentLap + lapsToCross
      : null;
  const coverLapDeadline = Math.min(
    bundle.total_laps - 1,
    currentLap +
      Math.max(
        0,
        Math.floor(
          (rival.gap_to_leader_s - ego.gap_to_leader_s + 1.2) /
            Math.max(freshGainPerLap, 0.35),
        ),
      ),
  );

  const viableLaps = COMPOUND_VIABLE[nextCompound] ?? 34;
  const oneStart = Math.max(
    currentLap,
    Math.round(bundle.total_laps - viableLaps * 0.95),
  );
  const oneEnd = Math.min(
    bundle.total_laps - 5,
    Math.max(oneStart + 4, Math.round(bundle.total_laps * 0.56)),
  );

  const twoFirstStart = Math.max(
    currentLap,
    Math.round(bundle.total_laps * 0.24),
  );
  const twoSecondStart = Math.max(
    twoFirstStart + 10,
    Math.round(bundle.total_laps * 0.62),
  );
  const optimalTwoStopWindows: [[number, number], [number, number]] | null =
    bundle.total_laps - currentLap >= 24
      ? [
          [twoFirstStart, Math.min(bundle.total_laps - 14, twoFirstStart + 6)],
          [twoSecondStart, Math.min(bundle.total_laps - 4, twoSecondStart + 6)],
        ]
      : null;

  const preferUndercut = undercutNetGainS >= overcutNetGainS;
  const verdict = preferUndercut
    ? `Undercut gains +${undercutNetGainS.toFixed(2)}s vs ${rival.driver_code}; cover before Lap ${coverLapDeadline} (${basePts}p base).`
    : `Overcut holds track position (+${overcutNetGainS.toFixed(2)}s net vs ${rival.driver_code}); rival warm-up and traffic favour staying out.`;

  return {
    egoDriverNumber: ego.driver_number,
    egoDriverCode: ego.driver_code,
    rivalDriverNumber: rival.driver_number,
    rivalDriverCode: rival.driver_code,
    nextCompound,
    gapToRivalS,
    undercutNetGainS,
    overcutNetGainS,
    undercutPosSwing,
    overcutPosSwing,
    expectedPointsDeltaUndercut,
    expectedPointsDeltaOvercut,
    winOddsDeltaPct,
    freshVsWornDeltaSPerLap: Number(freshGainPerLap.toFixed(2)),
    outLapWarmupDeltaS,
    crossoverLap,
    coverLapDeadline,
    optimalOneStopWindow: [oneStart, Math.max(oneStart + 2, oneEnd)],
    optimalTwoStopWindows,
    verdict,
  };
}

function recentClosingRate(
  frames: LapTimelineFrame[],
  leadDn: number,
  trailDn: number,
): number {
  const recent = frames.slice(-4);
  if (recent.length < 2) return 0;
  const diffs: number[] = [];
  for (const fr of recent) {
    const a = fr.cars.find((c) => c.driver_number === leadDn);
    const b = fr.cars.find((c) => c.driver_number === trailDn);
    if (a && b) diffs.push(b.gap_to_leader_s - a.gap_to_leader_s);
  }
  if (diffs.length < 2) return 0;
  return Number(
    ((diffs[0]! - diffs[diffs.length - 1]!) / (diffs.length - 1)).toFixed(3),
  );
}

export function computeCatchPassAndDefense(
  bundle: CaseStudyAuditBundle,
  currentLap: number,
  egoDriverNumber: number,
): CatchPassDefenseStatus {
  const frames = getCausalFrames(bundle, currentLap);
  const lastFrame = frames[frames.length - 1];
  const cars = (lastFrame?.cars ?? [])
    .slice()
    .sort((a, b) => a.live_position - b.live_position);
  const idx = cars.findIndex((c) => c.driver_number === egoDriverNumber);
  const ego = idx >= 0 ? cars[idx] : cars[0];
  const ahead = idx > 0 ? cars[idx - 1] : null;
  const behind = idx >= 0 && idx + 1 < cars.length ? cars[idx + 1] : null;
  const lapsRem = Math.max(1, bundle.total_laps - currentLap);

  if (!ego) {
    return {
      carAheadCode: null,
      gapAheadS: null,
      closingRateAheadSPerLap: 0,
      lapsToDrs: null,
      passProbBeforeFinish: 0,
      carBehindCode: null,
      gapBehindS: null,
      closingRateBehindSPerLap: 0,
      lapsUntilAttacked: null,
      defenseRiskLevel: "LOW",
    };
  }

  const gapAheadS = ahead
    ? Number(
        Math.max(0, ego.gap_to_leader_s - ahead.gap_to_leader_s).toFixed(2),
      )
    : null;
  const closingAhead = ahead
    ? recentClosingRate(frames, ahead.driver_number, ego.driver_number)
    : 0;
  const lapsToDrs =
    gapAheadS !== null
      ? gapAheadS <= 1.0
        ? 0
        : closingAhead > 0.05
          ? Math.ceil((gapAheadS - 1.0) / closingAhead)
          : null
      : null;

  const paceEdge = ahead
    ? ((ahead.deg_slope_mean ?? 0.05) * ahead.tyre_age -
        (ego.deg_slope_mean ?? 0.05) * ego.tyre_age) *
        0.25 +
      closingAhead * 0.85
    : 0;
  const passLogit = ahead
    ? -0.9 +
      paceEdge * 1.6 -
      (gapAheadS ?? 10) * 0.28 +
      Math.min(lapsRem, 20) * 0.05 +
      bundle.sim_grid!.circuit_overtake_rate * 4.0
    : -10;
  const passProbBeforeFinish = ahead
    ? Number((1 / (1 + Math.exp(-passLogit))).toFixed(3))
    : 0;

  const gapBehindS = behind
    ? Number(
        Math.max(0, behind.gap_to_leader_s - ego.gap_to_leader_s).toFixed(2),
      )
    : null;
  const closingBehind = behind
    ? recentClosingRate(frames, ego.driver_number, behind.driver_number)
    : 0;
  const lapsUntilAttacked =
    gapBehindS !== null
      ? gapBehindS <= 1.0
        ? 0
        : closingBehind > 0.05
          ? Math.ceil((gapBehindS - 1.0) / closingBehind)
          : null
      : null;

  const defenseRiskLevel: "LOW" | "MEDIUM" | "HIGH" =
    gapBehindS !== null &&
    (gapBehindS <= 1.2 ||
      (lapsUntilAttacked !== null && lapsUntilAttacked <= 4))
      ? "HIGH"
      : gapBehindS !== null && gapBehindS <= 2.6 && closingBehind > 0.1
        ? "MEDIUM"
        : "LOW";

  return {
    carAheadCode: ahead?.driver_code ?? null,
    gapAheadS,
    closingRateAheadSPerLap: closingAhead,
    lapsToDrs,
    passProbBeforeFinish,
    carBehindCode: behind?.driver_code ?? null,
    gapBehindS,
    closingRateBehindSPerLap: closingBehind,
    lapsUntilAttacked,
    defenseRiskLevel,
  };
}

export function computeTeammateDoubleStackAndPush(
  bundle: CaseStudyAuditBundle,
  currentLap: number,
  egoDriverNumber: number,
  targetClearDriverNumber: number | null,
  targetPitLap: number,
): TeammateAndPushAlert {
  const frames = getCausalFrames(bundle, currentLap);
  const lastFrame = frames[frames.length - 1];
  const cars = lastFrame?.cars ?? [];
  const ego = cars.find((c) => c.driver_number === egoDriverNumber) ?? cars[0];
  const teammate = ego
    ? cars.find(
        (c) =>
          c.team_name === ego.team_name &&
          c.driver_number !== ego.driver_number,
      )
    : undefined;

  let doubleStackConflict = false;
  let doubleStackDelayS = 0;
  let teammateGapS: number | null = null;
  let doubleStackNote = "No teammate double-stack conflict detected.";

  if (ego && teammate) {
    teammateGapS = Number(
      Math.abs(teammate.gap_to_leader_s - ego.gap_to_leader_s).toFixed(2),
    );
    const neutOrRain =
      lastFrame?.track_status === "SC" ||
      lastFrame?.track_status === "VSC" ||
      (lastFrame?.rainfall ?? 0) > 0;
    const bothWindow = ego.tyre_age >= 12 && teammate.tyre_age >= 12;
    if (teammateGapS <= 5.5 && (neutOrRain || bothWindow)) {
      doubleStackConflict = true;
      doubleStackDelayS = Number(
        Math.max(0.8, 3.8 - teammateGapS * 0.45).toFixed(2),
      );
      const trailCode =
        ego.gap_to_leader_s > teammate.gap_to_leader_s
          ? ego.driver_code
          : teammate.driver_code;
      doubleStackNote = `Both ${ego.team_name} cars sit ${teammateGapS.toFixed(1)}s apart. Double-stacking costs ${trailCode} ~${doubleStackDelayS.toFixed(1)}s in the pit box.`;
    } else {
      doubleStackNote = `Gap to teammate ${teammate.driver_code} is ${teammateGapS.toFixed(1)}s — safe pit spacing.`;
    }
  }

  let requiredPushDeltaSPerLap: number | null = null;
  let clearSummary = "Select a target car to calculate required push pace.";
  const targetCar = targetClearDriverNumber
    ? cars.find((c) => c.driver_number === targetClearDriverNumber)
    : undefined;

  if (ego && targetCar) {
    const pitLoss = regimePitLoss(bundle, "green");
    const lapsAvail = Math.max(1, targetPitLap - currentLap);
    const currentDelta =
      ego.gap_to_leader_s + pitLoss - targetCar.gap_to_leader_s;
    const req = (currentDelta + 0.8) / lapsAvail;
    requiredPushDeltaSPerLap = Number(req.toFixed(2));
    clearSummary =
      req <= 0
        ? `${ego.driver_code} already clears ${targetCar.driver_code} by ${Math.abs(currentDelta).toFixed(1)}s at Lap ${targetPitLap}.`
        : `Need -${req.toFixed(2)} s/lap push over ${lapsAvail} laps to clear ${targetCar.driver_code} after stopping on Lap ${targetPitLap}.`;
  }

  return {
    teammateCode: teammate?.driver_code ?? null,
    teammateGapS,
    doubleStackConflict,
    doubleStackDelayS,
    doubleStackNote,
    targetClearCode: targetCar?.driver_code ?? null,
    requiredPushDeltaSPerLap,
    clearSummary,
  };
}

export function computeTyreDesk(
  bundle: CaseStudyAuditBundle,
  practiceBundle: PracticeIntelligenceBundle | null,
  qualiBundle: QualifyingIntelligenceBundle | null,
  currentLap: number,
): TyreDeskSummary {
  const frames = getCausalFrames(bundle, currentLap);
  const lastFrame = frames[frames.length - 1];
  const gridCars = bundle.sim_grid?.cars ?? [];
  const gridByDn = new Map(gridCars.map((c) => [c.driver_number, c]));
  const compOffsets = bundle.sim_grid?.compound_offset_vs_medium ?? {
    SOFT: -0.45,
    MEDIUM: 0.0,
    HARD: 0.35,
  };
  const slopes = bundle.sim_grid?.pooled_compound_slope_mean ?? {
    SOFT: 0.095,
    MEDIUM: 0.062,
    HARD: 0.038,
  };

  const degCurves: TyreDegCurveSeries[] = (
    ["SOFT", "MEDIUM", "HARD"] as const
  ).map((comp) => {
    const baseOff = compOffsets[comp] ?? 0;
    const slope = slopes[comp] ?? 0.06;
    const cliffAge = COMPOUND_VIABLE[comp] ?? 32;
    const pts: { tyreAge: number; deltaS: number }[] = [];
    for (let age = 0; age <= 38; age += 2) {
      const cliffBoost =
        age > cliffAge ? Math.pow(age - cliffAge, 1.35) * 0.14 : 0;
      pts.push({
        tyreAge: age,
        deltaS: Number((baseOff + slope * age + cliffBoost).toFixed(2)),
      });
    }
    return { compound: comp, points: pts, cliffAge };
  });

  // Track stint history per driver causally up to currentLap
  const stintHistory = new Map<number, StintBlock[]>();
  const usedDrySet = new Map<number, Set<string>>();
  const usedWetEver = new Set<number>();

  for (const fr of frames) {
    for (const c of fr.cars) {
      const stNum = c.stops_completed + 1;
      const list = stintHistory.get(c.driver_number) ?? [];
      const last = list[list.length - 1];
      if (last && last.stintNumber === stNum && last.compound === c.compound) {
        last.endLap = fr.lap_number;
        last.laps = last.endLap - last.startLap + 1;
      } else {
        list.push({
          stintNumber: stNum,
          compound: c.compound,
          startLap: fr.lap_number,
          endLap: fr.lap_number,
          laps: 1,
        });
      }
      stintHistory.set(c.driver_number, list);
      if (
        c.compound === "SOFT" ||
        c.compound === "MEDIUM" ||
        c.compound === "HARD"
      ) {
        const s = usedDrySet.get(c.driver_number) ?? new Set<string>();
        s.add(c.compound);
        usedDrySet.set(c.driver_number, s);
      } else {
        usedWetEver.add(c.driver_number);
      }
    }
  }

  const qualiByDn = new Map(
    qualiBundle?.cutoffs.standings.map((q) => [q.driver_number, q]) ?? [],
  );
  const pracByDn = new Map(
    practiceBundle?.standings.map((p) => [p.driver_number, p]) ?? [],
  );
  const leader =
    lastFrame?.cars.find((c) => c.live_position === 1) ?? lastFrame?.cars[0];
  const refPace = 90.0;

  const matrix: DriverTyreMatrixRow[] = (lastFrame?.cars ?? []).map((c) => {
    const g = gridByDn.get(c.driver_number);
    const stints = stintHistory.get(c.driver_number) ?? [];
    const slope = Number(
      (c.deg_slope_mean ?? g?.beta_mean ?? slopes[c.compound] ?? 0.06).toFixed(
        3,
      ),
    );
    const viable = COMPOUND_VIABLE[c.compound] ?? 34;
    const cliffRatio =
      (c.tyre_age + Math.max(0, slope - 0.05) * 40) / Math.max(viable, 12);
    const cliffProb = Number(
      Math.max(
        0.02,
        Math.min(0.95, 1 / (1 + Math.exp(-(cliffRatio - 0.92) * 5.2))),
      ).toFixed(3),
    );
    const lapsToCliff = c.tyre_age < viable ? viable - c.tyre_age : 0;

    // Derive weekend tyre allocation from Practice + Qualifying + Race stints
    const qInfo = qualiByDn.get(c.driver_number);
    const pInfo = pracByDn.get(c.driver_number);
    const softQuali = qInfo?.soft_sets_used ?? (bundle.total_laps > 50 ? 4 : 3);
    const softRace = stints.filter((st) => st.compound === "SOFT").length;
    const medRace = stints.filter((st) => st.compound === "MEDIUM").length;
    const hardRace = stints.filter((st) => st.compound === "HARD").length;
    const pracUsedM = pInfo && pInfo.long_run_compound === "MEDIUM" ? 1 : 0;
    const pracUsedH = pInfo && pInfo.long_run_compound === "HARD" ? 1 : 0;
    const remNewSoft = Math.max(0, 8 - 2 - softQuali - softRace);
    const remNewMed = Math.max(0, 3 - pracUsedM - medRace);
    const remNewHard = Math.max(0, 2 - pracUsedH - hardRace);

    let blueFlagTrafficLaps: number | null = null;
    if (leader && c.driver_number === leader.driver_number) {
      const backmarker = (lastFrame?.cars ?? []).find(
        (b) =>
          b.driver_number !== c.driver_number &&
          refPace - b.gap_to_leader_s <= 6.0 &&
          b.live_position >= 15,
      );
      if (backmarker) {
        blueFlagTrafficLaps = Math.max(
          1,
          Math.min(5, Math.ceil((refPace - backmarker.gap_to_leader_s) / 1.2)),
        );
      }
    } else if (c.gap_to_leader_s >= refPace * 0.78) {
      blueFlagTrafficLaps = Math.max(
        1,
        Math.min(5, Math.ceil((refPace - c.gap_to_leader_s) / 1.4)),
      );
    }

    const dryUsed = usedDrySet.get(c.driver_number)?.size ?? 1;
    return {
      driverNumber: c.driver_number,
      driverCode: c.driver_code,
      teamName: c.team_name,
      position: c.live_position,
      compound: c.compound,
      tyreAge: c.tyre_age,
      wearSlopeSPerLap: slope,
      cliffRiskNext3: cliffProb,
      lapsToCliff,
      twoCompoundCompliant: dryUsed >= 2 || usedWetEver.has(c.driver_number),
      blueFlagTrafficLaps,
      stints,
      allocation: {
        driverNumber: c.driver_number,
        driverCode: c.driver_code,
        teamName: c.team_name,
        remNewSoft,
        remNewMedium: remNewMed,
        remNewHard,
        scrubbedSoft: Math.min(2, softQuali),
        scrubbedMedium: pracUsedM,
        scrubbedHard: pracUsedH,
      },
    };
  });

  const rain = lastFrame?.rainfall ?? 0;
  const wetGain = bundle.sim_grid?.wet_to_dry_pace_gain_s ?? -4.0;
  const crossoverStatus =
    rain > 0
      ? "Wet surface: Intermediates remain faster until standing water clears below +1.5 s/lap gap to slicks."
      : "Dry surface: Slicks hold a clear pace advantage over Intermediates.";

  return {
    degCurves,
    matrix,
    crossoverStatus,
    wetCrossoverGapS: Number(Math.abs(wetGain).toFixed(2)),
  };
}

export function simulateMultiCarStrategyPlan(
  bundle: CaseStudyAuditBundle,
  currentLap: number,
  plans: MultiCarPlanSpec[],
  overrides: StrategyScenarioOverrides,
  focusDriverNumber: number,
): MultiCarPlanProjection {
  const rebuilt = buildCausalGridAtLap(bundle, currentLap, "baseline");
  const cars = rebuilt?.grid.cars ?? [];
  const planMap = new Map(plans.map((p) => [p.driverNumber, p.stops]));
  const compOff = bundle.sim_grid?.compound_offset_vs_medium ?? {
    SOFT: -0.45,
    MEDIUM: 0,
    HARD: 0.35,
  };
  const basePitLoss = regimePitLoss(bundle, "green");
  const scDiscount =
    overrides.scMode === "SC" ? 0.5 : overrides.scMode === "VSC" ? 0.62 : 1.0;

  const projected = cars.map((c, idx) => {
    const carStops = (planMap.get(c.driver_number) ?? [])
      .filter((st) => st.lap >= currentLap && st.lap < bundle.total_laps)
      .sort((a, b) => a.lap - b.lap);
    let comp = c.compound;
    let age = c.tyre_age;
    let timeS =
      c.cum_time_s +
      (c.driver_number === focusDriverNumber ? overrides.penaltyS : 0);
    let firstStopExitPos: number | null = null;
    const stopIter = [...carStops];

    // If car has no manual plan and needs 2nd dry compound on a dry track, assume a default stop
    if (
      stopIter.length === 0 &&
      !c.used_wet_ever &&
      rebuilt?.grid.rainfall === 0 &&
      !(c.used_soft && c.used_medium) &&
      !(c.used_medium && c.used_hard) &&
      !(c.used_soft && c.used_hard) &&
      bundle.total_laps - currentLap >= 5
    ) {
      stopIter.push({
        lap: Math.min(bundle.total_laps - 3, currentLap + 6),
        compound: c.compound === "HARD" ? "MEDIUM" : "HARD",
      });
    }

    for (let lap = currentLap + 1; lap <= bundle.total_laps; lap++) {
      const stopNow = stopIter.find((s) => s.lap === lap);
      const isRainNow =
        overrides.rainOnsetLap !== null && lap >= overrides.rainOnsetLap;
      const isScNow =
        overrides.scLap !== null && Math.abs(lap - overrides.scLap) <= 1;

      if (stopNow) {
        const loss =
          basePitLoss * (isScNow ? scDiscount : 1.0) +
          (c.driver_number === focusDriverNumber
            ? overrides.slowStopExtraS
            : 0);
        timeS += loss;
        comp = stopNow.compound;
        age = 0;
        if (firstStopExitPos === null) {
          firstStopExitPos = idx + 1 + Math.round(loss / 14);
        }
      }

      const slope =
        c.beta_mean * overrides.wearSpikeMultiplier +
        (isRainNow && (comp === "SOFT" || comp === "MEDIUM" || comp === "HARD")
          ? 0.45
          : 0);
      const offset = compOff[comp] ?? 0;
      const lapTime =
        (isScNow ? c.alpha_mean * 1.18 : c.alpha_mean) + offset + slope * age;
      timeS += lapTime;
      age += 1;
    }

    return {
      car: c,
      currentPos: idx + 1,
      finalTime: timeS,
      firstStopExitPos,
      plannedStopsText:
        stopIter.length > 0
          ? stopIter.map((s) => `L${s.lap} ${s.compound[0]}`).join(" -> ")
          : "Stay out",
    };
  });

  projected.sort((a, b) => a.finalTime - b.finalTime);
  const leaderTime = projected[0]?.finalTime ?? 0;
  const logits = projected.map((p) =>
    Math.exp(-Math.max(0, p.finalTime - leaderTime) / 6.0),
  );
  const logitSum = Math.max(
    1e-9,
    logits.reduce((s, v) => s + v, 0),
  );

  const rows: MultiCarProjectedRow[] = projected.map((p, idx) => {
    const projPos = idx + 1;
    const gapS = Number((p.finalTime - leaderTime).toFixed(2));
    const winProb = Number(((logits[idx] ?? 0) / logitSum).toFixed(3));
    const podProb = Number(
      Math.max(
        winProb,
        Math.min(0.98, Math.exp(-Math.max(0, projPos - 2.6) * 0.95)),
      ).toFixed(3),
    );
    return {
      driverNumber: p.car.driver_number,
      driverCode: p.car.driver_code,
      teamName: p.car.team_name,
      currentPos: p.currentPos,
      projectedPos: projPos,
      posDelta: p.currentPos - projPos,
      projectedGapS: gapS,
      winProb,
      podiumProb: podProb,
      firstStopExitPos: p.firstStopExitPos
        ? Math.min(20, p.firstStopExitPos)
        : null,
      plannedStopsText: p.plannedStopsText,
    };
  });

  const egoRow =
    rows.find((r) => r.driverNumber === focusDriverNumber) ?? rows[0];
  const baseWin =
    (bundle.joint_strategy_options[0]?.prob_podium ?? 0.25) * 0.45;
  const egoWinDeltaPct = Number(
    (((egoRow?.winProb ?? 0) - baseWin) * 100).toFixed(1),
  );

  return {
    rows,
    egoPosDelta: egoRow?.posDelta ?? 0,
    egoWinDeltaPct,
    headline: egoRow
      ? `${egoRow.driverCode} projects P${egoRow.projectedPos} (${egoRow.plannedStopsText}) · ${(egoRow.winProb * 100).toFixed(1)}% win`
      : "Plan ready",
  };
}

export function computePostRaceDebrief(
  bundle: CaseStudyAuditBundle,
): PostRaceDebriefSummary {
  const actualLap = bundle.actual_pit_lap > 0 ? bundle.actual_pit_lap : null;
  const optLap = bundle.regret_curve.best_pit_lap;
  const actualOpt = bundle.regret_curve.options.find(
    (o) =>
      o.candidate_pit_lap === actualLap ||
      o.action_label === "ACTUAL_PIT_LAP_SIMULATED",
  );
  const bestPts = bundle.regret_curve.best_expected_points;
  const actualExpPts =
    actualOpt?.expected_points ?? pointsForPos(bundle.actual_finish_position);
  const deltaPts = Number((actualExpPts - bestPts).toFixed(2));

  const turningPoints = bundle.key_events.slice(0, 5).map((ev) => ({
    lap: ev.lap_number,
    title: ev.kind.replace("_", " "),
    detail: ev.label,
  }));

  const verdict =
    actualLap !== null && optLap !== null && Math.abs(actualLap - optLap) <= 1
      ? `Optimal pit timing: actual Lap ${actualLap} matched the simulated best window (Lap ${optLap}).`
      : actualLap !== null && optLap !== null
        ? `Pit timing gap: boxed Lap ${actualLap} vs optimal Lap ${optLap} (${deltaPts >= 0 ? "+" : ""}${deltaPts.toFixed(2)} expected pts).`
        : `Finished P${bundle.actual_finish_position} in ${bundle.circuit}.`;

  return {
    actualPitLap: actualLap,
    optimalPitLap: optLap,
    actualFinishPos: bundle.actual_finish_position,
    pointsDeltaVsOptimal: deltaPts,
    turningPoints,
    verdict,
  };
}

export function computeDecisionAttribution(
  bundle: CaseStudyAuditBundle,
  currentLap: number,
  egoDriverNumber: number,
  rivalDriverNumber: number,
  nextCompound: DryCompound,
): DecisionAttributionSummary {
  const frames = getCausalFrames(bundle, currentLap);
  const lastFrame = frames[frames.length - 1];
  const cars = lastFrame?.cars ?? [];
  const ego = cars.find((c) => c.driver_number === egoDriverNumber) ?? cars[0];
  const undercut = computeUndercutOvercut(
    bundle,
    currentLap,
    egoDriverNumber,
    rivalDriverNumber,
    nextCompound,
  );
  const exitNow = predictPitExit(
    bundle,
    currentLap,
    egoDriverNumber,
    currentLap,
    "green",
  );
  const desk = computeTyreDesk(bundle, null, null, currentLap);
  const egoRow = desk.matrix.find((r) => r.driverNumber === egoDriverNumber);

  const remLaps = Math.max(2, bundle.total_laps - currentLap);
  const pitLoss = regimePitLoss(bundle, "green");
  const scDiscount = pitLoss - regimePitLoss(bundle, "sc");
  const scHazard5 = Math.min(
    0.65,
    Math.max(0.02, lastFrame?.sc_hazard_next5 ?? 0.12),
  );

  // 1. Fresh-tyre pace advantage over next 8 laps net of warm-up lap
  const freshHorizon = Math.min(8, remLaps);
  const freshPaceGainS = Number(
    (
      undercut.freshVsWornDeltaSPerLap * Math.max(1, freshHorizon - 1) -
      undercut.outLapWarmupDeltaS -
      pitLoss * 0.18
    ).toFixed(2),
  );

  // 2. Tyre degradation & cliff avoidance value (positive => boxing avoids cliff loss)
  const cliffRisk = egoRow?.cliffRiskNext3 ?? 0.15;
  const egoSlope = ego?.deg_slope_mean ?? 0.065;
  const cliffAvoidS = Number(
    (cliffRisk * 4.2 + Math.max(0, egoSlope - 0.055) * 18.0).toFixed(2),
  );

  // 3. Pit-exit traffic & overtaking friction (negative when dropping into DRS traffic)
  const trafficS = Number(
    (exitNow.inDrsTrain ? -1.65 : exitNow.cleanAir ? 0.45 : -0.55).toFixed(2),
  );

  // 4. Rival undercut / cover exposure
  const rivalExposureS = Number(
    (undercut.undercutNetGainS - undercut.overcutNetGainS > 0.15
      ? Math.min(
          2.4,
          (undercut.undercutNetGainS - undercut.overcutNetGainS) * 0.75,
        )
      : Math.max(
          -1.8,
          (undercut.undercutNetGainS - undercut.overcutNetGainS) * 0.6,
        )
    ).toFixed(2),
  );

  // 5. Safety Car wait-value (negative if SC is imminent so waiting saves cheap stop)
  const scWaitS = Number((-scHazard5 * scDiscount * 0.55).toFixed(2));

  const secToPts = 0.42;
  const drivers: DecisionAttributionDriver[] = [
    {
      id: "fresh_pace",
      label: "Fresh-tyre pace advantage",
      deltaSeconds: freshPaceGainS,
      deltaPoints: Number((freshPaceGainS * secToPts).toFixed(2)),
      summary: `${nextCompound[0] + nextCompound.slice(1).toLowerCase()} pace gain of +${undercut.freshVsWornDeltaSPerLap.toFixed(2)} s/lap net of ${undercut.outLapWarmupDeltaS.toFixed(1)}s warm-up.`,
    },
    {
      id: "tyre_cliff",
      label: "Wear & tyre cliff avoidance",
      deltaSeconds: cliffAvoidS,
      deltaPoints: Number((cliffAvoidS * secToPts).toFixed(2)),
      summary: `${Math.round(cliffRisk * 100)}% 3-lap cliff risk on current ${ego?.tyre_age ?? 0}L tyres (+${egoSlope.toFixed(3)} s/lap wear).`,
    },
    {
      id: "exit_traffic",
      label: "Pit-exit traffic & clean air",
      deltaSeconds: trafficS,
      deltaPoints: Number((trafficS * secToPts).toFixed(2)),
      summary: exitNow.trafficSummary,
    },
    {
      id: "rival_cover",
      label: "Rival undercut & cover pressure",
      deltaSeconds: rivalExposureS,
      deltaPoints: Number((rivalExposureS * secToPts).toFixed(2)),
      summary:
        rivalExposureS >= 0
          ? `Undercutting ${undercut.rivalDriverCode} protects track position before Lap ${undercut.coverLapDeadline}.`
          : `Staying out holds track position over ${undercut.rivalDriverCode} cleanly.`,
    },
    {
      id: "sc_option",
      label: "Safety Car wait option value",
      deltaSeconds: scWaitS,
      deltaPoints: Number((scWaitS * secToPts).toFixed(2)),
      summary: `${Math.round(scHazard5 * 100)}% 5-lap neutralization odds (${scDiscount.toFixed(1)}s discount if yellow falls).`,
    },
  ];

  const netS = Number(
    drivers.reduce((acc, d) => acc + d.deltaSeconds, 0).toFixed(2),
  );
  const netPts = Number((netS * secToPts).toFixed(2));
  return {
    recommendation: netPts >= 0.25 ? "BOX NOW" : "STAY OUT",
    netGainSeconds: netS,
    netGainPoints: netPts,
    drivers,
  };
}

export function computeContingencyStrategyTree(
  bundle: CaseStudyAuditBundle,
  currentLap: number,
  egoDriverNumber: number,
  rivalDriverNumber: number,
  nextCompound: DryCompound,
): ContingencyStrategyTree {
  const frames = getCausalFrames(bundle, currentLap);
  const lastFrame = frames[frames.length - 1];
  const cars = lastFrame?.cars ?? [];
  const ego = cars.find((c) => c.driver_number === egoDriverNumber) ?? cars[0];
  const rival =
    cars.find((c) => c.driver_number === rivalDriverNumber) ??
    cars.find((c) => c.driver_number !== ego?.driver_number) ??
    ego;

  const undercut = computeUndercutOvercut(
    bundle,
    currentLap,
    egoDriverNumber,
    rivalDriverNumber,
    nextCompound,
  );
  const totalLaps = bundle.total_laps;
  const maxLap = Math.max(currentLap + 1, totalLaps - 2);
  const optStart = undercut.optimalOneStopWindow[0];
  const optEnd = undercut.optimalOneStopWindow[1];

  const planALap = Math.min(
    maxLap,
    Math.max(
      currentLap + 1,
      bundle.regret_curve.best_pit_lap ?? Math.round((optStart + optEnd) * 0.5),
    ),
  );
  const planBLap = Math.min(
    maxLap,
    Math.max(currentLap + 1, Math.min(planALap - 2, undercut.coverLapDeadline)),
  );
  const planCLap = Math.min(maxLap, Math.max(planALap + 3, optEnd));
  const altComp: DryCompound =
    nextCompound === "HARD"
      ? "MEDIUM"
      : ego?.compound === "HARD"
        ? "MEDIUM"
        : "HARD";

  const makePlan = (
    planId: "A" | "B" | "C",
    label: string,
    stopLap: number,
    comp: DryCompound,
    rationale: string,
  ): ContingencyPlanCard => {
    const exit = predictPitExit(
      bundle,
      currentLap,
      egoDriverNumber,
      stopLap,
      "green",
    );
    const sim = simulateMultiCarStrategyPlan(
      bundle,
      currentLap,
      [
        {
          driverNumber: egoDriverNumber,
          stops: [{ lap: stopLap, compound: comp }],
        },
      ],
      {
        scLap: null,
        scMode: "NONE",
        rainOnsetLap: null,
        slowStopExtraS: 0,
        penaltyS: 0,
        wearSpikeMultiplier: 1,
      },
      egoDriverNumber,
    );
    const egoRow =
      sim.rows.find((r) => r.driverNumber === egoDriverNumber) ?? sim.rows[0];
    const projPos = egoRow?.projectedPos ?? exit.projectedPosition;
    const expPts = Number(
      (pointsForPos(projPos) + (egoRow?.podiumProb ?? 0) * 1.4).toFixed(2),
    );
    return {
      planId,
      label,
      headline: `Box Lap ${stopLap} -> ${comp[0] + comp.slice(1).toLowerCase()}`,
      stopLap,
      compound: comp,
      exitPos: exit.projectedPosition,
      exitTraffic: exit.cleanAir
        ? `Clean air (${exit.carAheadCode ? `+${exit.gapAheadS?.toFixed(1)}s behind ${exit.carAheadCode}` : "leading"})`
        : `Traffic P${exit.projectedPosition} (${exit.carAheadCode ?? "pack"})`,
      projectedFinishPos: projPos,
      expectedPoints: expPts,
      rationale,
    };
  };

  const plans: ContingencyPlanCard[] = [
    makePlan(
      "A",
      "Plan A · Green-flag optimal",
      planALap,
      nextCompound,
      "Balances tyre degradation, clean-air pit exit, and minimum expected race time.",
    ),
    makePlan(
      "B",
      "Plan B · Aggressive undercut",
      planBLap,
      nextCompound === "HARD" ? "MEDIUM" : nextCompound,
      `Early strike ahead of ${rival?.driver_code ?? "rival"} cover deadline (Lap ${undercut.coverLapDeadline}).`,
    ),
    makePlan(
      "C",
      "Plan C · Offset long stint",
      planCLap,
      altComp,
      "Extends stint to capture Safety Car probability and late fresh-tyre pace offset.",
    ),
  ];

  // Build 15-lap SC/VSC immediate-box trigger window
  const fullPitS = regimePitLoss(bundle, "green");
  const scPitS = regimePitLoss(bundle, "sc");
  const vscPitS = regimePitLoss(bundle, "vsc");
  const scSavedS = fullPitS - scPitS;
  const vscSavedS = fullPitS - vscPitS;
  const egoAge0 = ego?.tyre_age ?? 10;
  const egoSlope = ego?.deg_slope_mean ?? 0.065;

  const triggerWindow: ScVscTriggerCell[] = [];
  const horizonEnd = Math.min(totalLaps - 2, currentLap + 14);
  for (let lap = currentLap + 1; lap <= horizonEnd; lap++) {
    const dt = lap - currentLap;
    const rem = totalLaps - lap;
    const ageAtLap = egoAge0 + dt;
    const stayOutPenaltyS =
      Math.max(0, ageAtLap - 8) * egoSlope * Math.min(rem, 12) * 0.14;
    const distFromOpt = Math.abs(lap - planALap);
    const scNetS = scSavedS * 0.45 + stayOutPenaltyS - distFromOpt * 0.18;
    const vscNetS =
      vscSavedS * 0.42 + stayOutPenaltyS - distFromOpt * 0.24 - 1.1;
    const scDelta = Number((scNetS * 0.38).toFixed(2));
    const vscDelta = Number((vscNetS * 0.35).toFixed(2));
    triggerWindow.push({
      lap,
      scBoxDeltaPts: scDelta,
      vscBoxDeltaPts: vscDelta,
      scCall: scDelta >= 0.3 ? "BOX NOW" : "STAY OUT",
      vscCall: vscDelta >= 0.3 ? "BOX NOW" : "STAY OUT",
    });
  }

  const scBoxLaps = triggerWindow
    .filter((c) => c.scCall === "BOX NOW")
    .map((c) => c.lap);
  const vscBoxLaps = triggerWindow
    .filter((c) => c.vscCall === "BOX NOW")
    .map((c) => c.lap);
  const scSweetSpotLaps: [number, number] | null =
    scBoxLaps.length > 0
      ? [scBoxLaps[0]!, scBoxLaps[scBoxLaps.length - 1]!]
      : null;
  const vscSweetSpotLaps: [number, number] | null =
    vscBoxLaps.length > 0
      ? [vscBoxLaps[0]!, vscBoxLaps[vscBoxLaps.length - 1]!]
      : null;

  const scNext5 = Math.round(
    Math.min(95, Math.max(2, (lastFrame?.sc_hazard_next5 ?? 0.12) * 100)),
  );
  const remFrac = Math.max(
    0.05,
    (totalLaps - currentLap) / Math.max(totalLaps, 1),
  );
  const cSc = bundle.sim_grid?.circuit_sc_rate ?? 0.03;
  const scRem = Math.round(
    (1 -
      Math.pow(1 - Math.min(0.2, cSc), Math.max(1, totalLaps - currentLap))) *
      100,
  );

  const coverTriggerRule = `Cover ${rival?.driver_code ?? "rival"} immediately if gap closes below ${(1.8 + Math.max(0, undercut.outLapWarmupDeltaS - 0.5)).toFixed(1)}s before Lap ${undercut.coverLapDeadline}; otherwise hold for Plan C overcut to Lap ${planCLap}.`;
  const rainNow = lastFrame?.rainfall ?? 0;
  const paybackReq = Number(
    (fullPitS / Math.max(totalLaps - currentLap, 4)).toFixed(2),
  );
  const wetCrossoverRule =
    rainNow > 0
      ? `Box back to slicks once dry line beats Intermediates by at least +${Math.max(1.2, paybackReq).toFixed(1)} s/lap (${Math.max(1, Math.round(remFrac * totalLaps))}L left).`
      : `Hold slicks unless rain slows dry pace by more than +${Math.max(1.8, paybackReq + 0.6).toFixed(1)} s/lap over remaining laps.`;

  return {
    focusDriverCode: ego?.driver_code ?? bundle.target_driver_code,
    rivalDriverCode: rival?.driver_code ?? "RIV",
    scNext5ProbPct: scNext5,
    scRemainingProbPct: Math.max(scNext5, scRem),
    plans,
    triggerWindow,
    scSweetSpotLaps,
    vscSweetSpotLaps,
    coverTriggerRule,
    wetCrossoverRule,
  };
}
