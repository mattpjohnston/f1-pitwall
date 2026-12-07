import type {
  DryCompound,
  JointStrategyOption,
  NashPitDuelResult,
  PitWindowRegretCurve,
  SimInitialGrid,
  SimPerturbation,
} from "../types";
import init, {
  solve_nash_pit_duel_json,
  sweep_joint_strategies_json,
  sweep_pit_window_json,
} from "../wasm/f1_core_sim.js";
import wasmUrl from "../wasm/f1_core_sim_bg.wasm?url";

export interface WasmSweepRequest {
  kind?: "sweep";
  requestId: number;
  scenarioKey?: string;
  grid: SimInitialGrid;
  driverNumber: number;
  candidatePitLaps: number[];
  nextCompound: DryCompound;
  actualPitLap: number | null;
  stop2Laps: number[] | null;
  stop2Compounds: DryCompound[] | null;
  includeJoint?: boolean;
  includeSensitivity?: boolean;
  perturbation: SimPerturbation;
  nRollouts: number;
  seed: number;
}

export interface WasmNashDuelRequest {
  kind: "nash_duel";
  requestId: number;
  scenarioKey?: string;
  grid: SimInitialGrid;
  egoDriverNumber: number;
  rivalDriverNumber: number;
  candidatePitLaps: (number | null)[];
  nextCompound: DryCompound;
  perturbation: SimPerturbation;
  nRollouts: number;
  seed: number;
}

export type WasmWorkerRequest = WasmSweepRequest | WasmNashDuelRequest;

export interface WasmSweepResponse {
  kind: "sweep";
  requestId: number;
  ok: true;
  elapsedMs: number;
  curve: PitWindowRegretCurve;
  joint: JointStrategyOption[];
}

export interface WasmNashDuelResponse {
  kind: "nash_duel";
  requestId: number;
  ok: true;
  elapsedMs: number;
  duel: NashPitDuelResult;
}

export interface WasmSweepError {
  kind: "sweep" | "nash_duel";
  requestId: number;
  ok: false;
  error: string;
}

let initPromise: Promise<void> | null = null;
let cachedModelsJson: string | undefined;
let cachedGridKey = "";
let cachedGridJson = "";

async function ensureReady(): Promise<void> {
  if (!initPromise) {
    initPromise = (async () => {
      await init({ module_or_path: wasmUrl });
      try {
        const res = await fetch("/bundles/sim_models.json");
        if (res.ok) {
          cachedModelsJson = await res.text();
        }
      } catch {
        // Parametric hazard fallbacks remain active when optional model JSON is absent.
      }
    })();
  }
  await initPromise;
}

function getSerializedGrid(grid: SimInitialGrid, scenarioKey?: string): string {
  const firstBeta = grid.cars[0]?.beta_mean ?? 0;
  const gridKey = `${grid.session_key}:${grid.decision_lap}:${grid.cars.length}:${grid.track_temp}:${grid.is_neutralized_now ? 1 : 0}:${grid.pit_lane_loss_s.toFixed(2)}:${firstBeta.toFixed(4)}:${scenarioKey ?? "base"}`;
  if (gridKey !== cachedGridKey) {
    cachedGridKey = gridKey;
    cachedGridJson = JSON.stringify(grid);
  }
  return cachedGridJson;
}

self.onmessage = async (ev: MessageEvent<WasmWorkerRequest>) => {
  const req = ev.data;
  const kind = req.kind ?? "sweep";
  try {
    await ensureReady();
    const gridJson = getSerializedGrid(req.grid, req.scenarioKey);
    const pertJson = JSON.stringify(req.perturbation);
    const t0 = performance.now();

    if (req.kind === "nash_duel") {
      const duelJson = solve_nash_pit_duel_json(
        gridJson,
        req.egoDriverNumber,
        req.rivalDriverNumber,
        JSON.stringify(req.candidatePitLaps),
        req.nextCompound,
        pertJson,
        req.nRollouts,
        req.seed,
        cachedModelsJson,
      );
      const elapsedMs = Math.round((performance.now() - t0) * 10) / 10;
      const duel = JSON.parse(duelJson) as NashPitDuelResult;
      const msg: WasmNashDuelResponse = {
        kind: "nash_duel",
        requestId: req.requestId,
        ok: true,
        elapsedMs,
        duel,
      };
      self.postMessage(msg);
      return;
    }

    const curveJson = sweep_pit_window_json(
      gridJson,
      req.driverNumber,
      JSON.stringify(req.candidatePitLaps),
      req.nextCompound,
      req.actualPitLap ?? undefined,
      pertJson,
      req.nRollouts,
      req.seed,
      req.includeSensitivity ?? false,
      cachedModelsJson,
    );
    let joint: JointStrategyOption[] = [];
    if (
      (req.includeJoint ?? true) &&
      req.grid.rainfall === 0 &&
      req.grid.total_laps - req.grid.decision_lap >= 20
    ) {
      const jointJson = sweep_joint_strategies_json(
        gridJson,
        req.driverNumber,
        JSON.stringify(req.candidatePitLaps.slice(0, 2)),
        JSON.stringify(["MEDIUM", "HARD"]),
        req.stop2Laps ? JSON.stringify(req.stop2Laps) : undefined,
        req.stop2Compounds ? JSON.stringify(req.stop2Compounds) : undefined,
        pertJson,
        Math.min(req.nRollouts, 200),
        req.seed,
        6,
        cachedModelsJson,
      );
      joint = JSON.parse(jointJson) as JointStrategyOption[];
    }
    const elapsedMs = Math.round((performance.now() - t0) * 10) / 10;
    const curve = JSON.parse(curveJson) as PitWindowRegretCurve;
    const msg: WasmSweepResponse = {
      kind: "sweep",
      requestId: req.requestId,
      ok: true,
      elapsedMs,
      curve,
      joint,
    };
    self.postMessage(msg);
  } catch (err) {
    const msg: WasmSweepError = {
      kind,
      requestId: req.requestId,
      ok: false,
      error: err instanceof Error ? err.message : String(err),
    };
    self.postMessage(msg);
  }
};
