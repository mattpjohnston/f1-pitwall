import * as stylex from "@stylexjs/stylex";
import {
  createEffect,
  createMemo,
  createSignal,
  For,
  onSettled,
  Show,
} from "solid-js";
import { tokens } from "../styles/tokens.stylex";
import type {
  DryCompound,
  JointStrategyOption,
  PitWindowRegretCurve,
  SimInitialGrid,
} from "../types";
import type {
  WasmSweepError,
  WasmSweepRequest,
  WasmSweepResponse,
} from "../workers/sim.worker";

export interface LiveWasmSandboxProps {
  grid: SimInitialGrid | null;
  defaultDriverNumber: number;
  defaultCompound: DryCompound;
  candidateLaps: number[];
  actualPitLap: number | null;
  onSelectPitLap?: (lap: number, trafficDelayS: number) => void;
}

const styles = stylex.create({
  box: {
    marginTop: "16px",
    padding: "16px",
    borderRadius: "4px",
    borderWidth: "1px",
    borderStyle: "dashed",
    borderColor: tokens.accentCyan,
    backgroundColor: tokens.bgPanel,
  },
  headRow: {
    display: "flex",
    flexWrap: "wrap",
    justifyContent: "space-between",
    alignItems: "center",
    gap: "10px",
    marginBottom: "12px",
  },
  title: {
    margin: 0,
    fontSize: "15px",
    fontWeight: 700,
    color: tokens.textPrimary,
  },
  subtitle: {
    margin: "4px 0 0",
    fontSize: "12px",
    color: tokens.textMuted,
  },
  latencyBadge: {
    padding: "4px 10px",
    borderRadius: "999px",
    fontFamily: "var(--font-mono)",
    fontVariantNumeric: "tabular-nums",
    fontSize: "12px",
    fontWeight: 600,
    backgroundColor: tokens.bgElevated,
    borderWidth: "1px",
    borderStyle: "solid",
    borderColor: tokens.accentCyan,
    color: tokens.accentCyan,
  },
  controlsGrid: {
    display: "grid",
    gridTemplateColumns: "repeat(auto-fit, minmax(170px, 1fr))",
    gap: "10px",
    marginBottom: "12px",
  },
  field: {
    display: "flex",
    flexDirection: "column",
    gap: "4px",
    fontSize: "12px",
    color: tokens.textMuted,
  },
  input: {
    padding: "6px 8px",
    borderRadius: "6px",
    borderWidth: "1px",
    borderStyle: "solid",
    borderColor: tokens.borderStrong,
    backgroundColor: tokens.bgSurface,
    color: tokens.textPrimary,
    fontSize: "12px",
  },
  actionRow: {
    display: "flex",
    flexWrap: "wrap",
    alignItems: "center",
    gap: "10px",
  },
  runBtn: {
    padding: "8px 14px",
    borderRadius: "8px",
    borderWidth: "1px",
    borderStyle: "solid",
    borderColor: tokens.accentCyan,
    backgroundColor: "rgba(39, 244, 210, 0.14)",
    color: tokens.textPrimary,
    fontSize: "13px",
    fontWeight: 600,
    cursor: "pointer",
  },
  statusText: {
    fontSize: "12px",
    color: tokens.textMuted,
  },
  resultsGrid: {
    marginTop: "12px",
    display: "grid",
    gridTemplateColumns: "repeat(auto-fit, minmax(260px, 1fr))",
    gap: "12px",
  },
  miniCard: {
    padding: "10px 12px",
    borderRadius: "8px",
    borderWidth: "1px",
    borderStyle: "solid",
    borderColor: tokens.borderSubtle,
    backgroundColor: tokens.bgSurface,
  },
  barRow: {
    display: "flex",
    alignItems: "center",
    gap: "8px",
    marginTop: "6px",
    fontSize: "12px",
  },
  barTrack: {
    flex: 1,
    height: "14px",
    backgroundColor: tokens.bgElevated,
    borderRadius: "4px",
    overflow: "hidden",
  },
  barFill: {
    height: "100%",
    backgroundColor: tokens.accentBlue,
    borderRadius: "4px",
  },
  miniBtn: {
    padding: "3px 7px",
    borderRadius: "5px",
    borderWidth: "1px",
    borderStyle: "solid",
    borderColor: tokens.borderStrong,
    backgroundColor: tokens.bgElevated,
    color: tokens.textPrimary,
    fontFamily: "var(--font-mono)",
    fontVariantNumeric: "tabular-nums",
    fontSize: "11px",
    cursor: "pointer",
  },
});

export function LiveWasmSandbox(props: LiveWasmSandboxProps) {
  const [driverNum, setDriverNum] = createSignal(props.defaultDriverNumber);
  const [compound, setCompound] = createSignal<DryCompound>(
    props.defaultCompound,
  );
  const [scMult, setScMult] = createSignal(1.0);
  const [paceShift, setPaceShift] = createSignal(0.0);
  const [rivalMult, setRivalMult] = createSignal(1.0);
  const [rollouts, setRollouts] = createSignal(200);

  const [running, setRunning] = createSignal(false);
  const [errorMsg, setErrorMsg] = createSignal<string | null>(null);
  const [elapsedMs, setElapsedMs] = createSignal<number | null>(null);
  const [liveCurve, setLiveCurve] = createSignal<PitWindowRegretCurve | null>(
    null,
  );
  const [liveJoint, setLiveJoint] = createSignal<JointStrategyOption[]>([]);

  let workerRef: Worker | null = null;
  let seq = 0;

  createEffect(
    () =>
      [
        props.defaultDriverNumber,
        props.defaultCompound,
        props.grid?.session_key,
      ] as const,
    ([dn, comp]) => {
      setDriverNum(dn);
      setCompound(comp);
      setLiveCurve(null);
      setLiveJoint([]);
      setElapsedMs(null);
      setErrorMsg(null);
    },
  );

  onSettled(() => {
    const worker = new Worker(
      new URL("../workers/sim.worker.ts", import.meta.url),
      {
        type: "module",
      },
    );
    worker.onmessage = (
      ev: MessageEvent<WasmSweepResponse | WasmSweepError>,
    ) => {
      const msg = ev.data;
      if (msg.requestId !== seq) return;
      setRunning(false);
      if (msg.ok) {
        setErrorMsg(null);
        setElapsedMs(msg.elapsedMs);
        setLiveCurve(msg.curve);
        setLiveJoint(msg.joint);
      } else {
        setErrorMsg(msg.error);
      }
    };
    worker.onerror = (err) => {
      setRunning(false);
      setErrorMsg(err.message || "Simulation failed to initialize");
    };
    workerRef = worker;

    return () => {
      worker.terminate();
      workerRef = null;
    };
  });

  const runLiveSweep = () => {
    const grid = props.grid;
    if (!grid || !workerRef) return;
    setRunning(true);
    setErrorMsg(null);
    seq += 1;

    const cands =
      props.candidateLaps.length > 0
        ? props.candidateLaps
        : [
            Math.min(grid.total_laps - 4, grid.decision_lap + 2),
            Math.min(grid.total_laps - 3, grid.decision_lap + 4),
            Math.min(grid.total_laps - 2, grid.decision_lap + 6),
          ];
    const mid = Math.min(
      grid.total_laps - 6,
      Math.max(cands[0] + 16, Math.floor((cands[0] + grid.total_laps) / 2)),
    );

    const req: WasmSweepRequest = {
      requestId: seq,
      grid,
      driverNumber: driverNum(),
      candidatePitLaps: cands,
      nextCompound: compound(),
      actualPitLap:
        driverNum() === props.defaultDriverNumber ? props.actualPitLap : null,
      stop2Laps: mid > cands[0] + 8 && mid < grid.total_laps - 2 ? [mid] : null,
      stop2Compounds: ["MEDIUM", "HARD"],
      perturbation: {
        compound_offset_shift_s: paceShift(),
        sc_hazard_multiplier: scMult(),
        rival_pit_multiplier: rivalMult(),
        stop_std_multiplier: 1.0,
      },
      nRollouts: rollouts(),
      seed: 42,
    };
    workerRef.postMessage(req);
  };

  const maxPts = createMemo(() => {
    const c = liveCurve();
    if (!c || c.options.length === 0) return 25;
    return Math.max(1, ...c.options.map((o) => o.expected_points));
  });

  return (
    <Show when={props.grid}>
      {(grid) => (
        <section
          id="live-wasm-sandbox"
          {...stylex.attrs(styles.box)}
          aria-label="Live 20-car race strategy simulator"
        >
          <div {...stylex.attrs(styles.headRow)}>
            <div>
              <h4 {...stylex.attrs(styles.title)}>
                Live 20-car Monte Carlo race simulator
              </h4>
              <p {...stylex.attrs(styles.subtitle)}>
                Runs 20 coupled cars from the Lap {grid().decision_lap} race
                order to compare pit laps and tyre compounds.
              </p>
            </div>
            <span id="wasm-latency" {...stylex.attrs(styles.latencyBadge)}>
              {elapsedMs() !== null
                ? `${elapsedMs()!.toFixed(0)} ms | ${rollouts()} simulated races`
                : "Simulator ready"}
            </span>
          </div>

          <div {...stylex.attrs(styles.controlsGrid)}>
            <label {...stylex.attrs(styles.field)}>
              <span>Target driver</span>
              <select
                id="wasm-driver-select"
                {...stylex.attrs(styles.input)}
                value={String(driverNum())}
                onChange={(e) => setDriverNum(Number(e.currentTarget.value))}
              >
                <For each={grid().cars}>
                  {(c) => (
                    <option value={String(c.driver_number)}>
                      #{c.driver_number} {c.driver_code} ({c.team_name})
                    </option>
                  )}
                </For>
              </select>
            </label>

            <label {...stylex.attrs(styles.field)}>
              <span>Stop 1 compound</span>
              <select
                id="wasm-compound-select"
                {...stylex.attrs(styles.input)}
                value={compound()}
                onChange={(e) =>
                  setCompound(e.currentTarget.value as DryCompound)
                }
              >
                <option value="SOFT">SOFT</option>
                <option value="MEDIUM">MEDIUM</option>
                <option value="HARD">HARD</option>
              </select>
            </label>

            <label {...stylex.attrs(styles.field)}>
              <span>Safety Car hazard: {scMult().toFixed(2)}x</span>
              <input
                type="range"
                min="0"
                max="2"
                step="0.25"
                value={scMult()}
                onInput={(e) => setScMult(Number(e.currentTarget.value))}
              />
            </label>

            <label {...stylex.attrs(styles.field)}>
              <span>
                New tyre pace: {paceShift() >= 0 ? "+" : ""}
                {paceShift().toFixed(2)}s
              </span>
              <input
                type="range"
                min="-0.5"
                max="0.5"
                step="0.05"
                value={paceShift()}
                onInput={(e) => setPaceShift(Number(e.currentTarget.value))}
              />
            </label>

            <label {...stylex.attrs(styles.field)}>
              <span>Rival pit aggression: {rivalMult().toFixed(2)}x</span>
              <input
                type="range"
                min="0.5"
                max="1.8"
                step="0.1"
                value={rivalMult()}
                onInput={(e) => setRivalMult(Number(e.currentTarget.value))}
              />
            </label>

            <label {...stylex.attrs(styles.field)}>
              <span>Monte Carlo rollouts</span>
              <select
                {...stylex.attrs(styles.input)}
                value={String(rollouts())}
                onChange={(e) => setRollouts(Number(e.currentTarget.value))}
              >
                <option value="200">200 runs, fast</option>
                <option value="400">400 runs, balanced</option>
                <option value="1000">1000 runs, low variance</option>
              </select>
            </label>
          </div>

          <div {...stylex.attrs(styles.actionRow)}>
            <button
              type="button"
              id="btn-run-wasm"
              {...stylex.attrs(styles.runBtn)}
              onClick={runLiveSweep}
              disabled={running()}
            >
              {running() ? "Running simulation..." : "Run strategy simulation"}
            </button>
            <Show when={errorMsg()}>
              {(err) => (
                <span {...stylex.attrs(styles.statusText)}>Error: {err()}</span>
              )}
            </Show>
          </div>

          <Show when={liveCurve()}>
            {(curve) => (
              <div id="wasm-results" {...stylex.attrs(styles.resultsGrid)}>
                <div {...stylex.attrs(styles.miniCard)}>
                  <strong style={{ "font-size": "13px" }}>
                    Pit-window expected points for {curve().driver_code}: best
                    Lap {curve().best_pit_lap ?? "-"} at{" "}
                    {curve().best_expected_points.toFixed(2)} pts
                  </strong>
                  <For each={curve().options}>
                    {(opt) => {
                      const pct = Math.max(
                        4,
                        Math.min(100, (opt.expected_points / maxPts()) * 100),
                      );
                      return (
                        <div {...stylex.attrs(styles.barRow)}>
                          <button
                            type="button"
                            {...stylex.attrs(styles.miniBtn)}
                            onClick={() => {
                              if (opt.candidate_pit_lap !== null) {
                                props.onSelectPitLap?.(
                                  opt.candidate_pit_lap,
                                  opt.expected_traffic_delay_s,
                                );
                              }
                            }}
                          >
                            L{opt.candidate_pit_lap ?? "-"}
                          </button>
                          <div {...stylex.attrs(styles.barTrack)}>
                            <div
                              {...stylex.attrs(styles.barFill)}
                              style={{ width: `${pct.toFixed(1)}%` }}
                            />
                          </div>
                          <span class="mono">
                            {opt.expected_points.toFixed(2)} pts
                          </span>
                        </div>
                      );
                    }}
                  </For>
                </div>

                <Show when={liveJoint().length > 0}>
                  <div {...stylex.attrs(styles.miniCard)}>
                    <strong style={{ "font-size": "13px" }}>
                      1-stop and 2-stop plans meeting the FIA two-compound rule
                    </strong>
                    <For each={liveJoint().slice(0, 4)}>
                      {(j) => (
                        <div {...stylex.attrs(styles.barRow)}>
                          <span style={{ flex: 1 }}>{j.plan_label}</span>
                          <span class="mono">
                            L{j.stop1_lap}
                            {j.stop2_lap ? `+L${j.stop2_lap}` : ""} | E[P
                            {j.expected_finish_pos.toFixed(2)}] |{" "}
                            {j.expected_points.toFixed(2)} pts
                          </span>
                        </div>
                      )}
                    </For>
                  </div>
                </Show>
              </div>
            )}
          </Show>
        </section>
      )}
    </Show>
  );
}
