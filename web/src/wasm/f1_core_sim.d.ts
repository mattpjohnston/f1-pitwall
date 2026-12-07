/* tslint:disable */
/* eslint-disable */

export function forecast_live_field_json(grid_json: string, pert_json: string | null | undefined, n_rollouts: number, seed: number, models_json?: string | null): string;

export function simulate_action_json(grid_json: string, action_json: string, pert_json: string | null | undefined, n_rollouts: number, seed: number, models_json?: string | null): string;

export function solve_nash_pit_duel_json(grid_json: string, ego_driver_number: number, rival_driver_number: number, candidate_laps_json: string, next_compound: string, pert_json: string | null | undefined, n_rollouts: number, seed: number, models_json?: string | null): string;

export function sweep_joint_strategies_json(grid_json: string, driver_number: number, stop1_laps_json: string, stop1_compounds_json: string, stop2_laps_json: string | null | undefined, stop2_compounds_json: string | null | undefined, pert_json: string | null | undefined, n_rollouts: number, seed: number, top_k: number, models_json?: string | null): string;

export function sweep_pit_window_json(grid_json: string, driver_number: number, candidate_laps_json: string, next_compound: string, actual_pit_lap: number | null | undefined, pert_json: string | null | undefined, n_rollouts: number, seed: number, include_sensitivity: boolean, models_json?: string | null): string;

export type InitInput = RequestInfo | URL | Response | BufferSource | WebAssembly.Module;

export interface InitOutput {
    readonly memory: WebAssembly.Memory;
    readonly forecast_live_field_json: (a: number, b: number, c: number, d: number, e: number, f: number, g: number, h: number) => [number, number, number, number];
    readonly simulate_action_json: (a: number, b: number, c: number, d: number, e: number, f: number, g: number, h: number, i: number, j: number) => [number, number, number, number];
    readonly solve_nash_pit_duel_json: (a: number, b: number, c: number, d: number, e: number, f: number, g: number, h: number, i: number, j: number, k: number, l: number, m: number, n: number) => [number, number, number, number];
    readonly sweep_joint_strategies_json: (a: number, b: number, c: number, d: number, e: number, f: number, g: number, h: number, i: number, j: number, k: number, l: number, m: number, n: number, o: number, p: number, q: number, r: number) => [number, number, number, number];
    readonly sweep_pit_window_json: (a: number, b: number, c: number, d: number, e: number, f: number, g: number, h: number, i: number, j: number, k: number, l: number, m: number, n: number, o: number) => [number, number, number, number];
    readonly __wbindgen_externrefs: WebAssembly.Table;
    readonly __wbindgen_malloc: (a: number, b: number) => number;
    readonly __wbindgen_realloc: (a: number, b: number, c: number, d: number) => number;
    readonly __wbindgen_free: (a: number, b: number, c: number) => void;
    readonly __externref_table_dealloc: (a: number) => void;
    readonly __wbindgen_start: () => void;
}

export type SyncInitInput = BufferSource | WebAssembly.Module;

/**
 * Instantiates the given `module`, which can either be bytes or
 * a precompiled `WebAssembly.Module`.
 *
 * @param {{ module: SyncInitInput }} module - Passing `SyncInitInput` directly is deprecated.
 *
 * @returns {InitOutput}
 */
export function initSync(module: { module: SyncInitInput } | SyncInitInput): InitOutput;

/**
 * If `module_or_path` is {RequestInfo} or {URL}, makes a request and
 * for everything else, calls `WebAssembly.instantiate` directly.
 *
 * @param {{ module_or_path: InitInput | Promise<InitInput> }} module_or_path - Passing `InitInput` directly is deprecated.
 *
 * @returns {Promise<InitOutput>}
 */
export default function __wbg_init (module_or_path?: { module_or_path: InitInput | Promise<InitInput> } | InitInput | Promise<InitInput>): Promise<InitOutput>;
