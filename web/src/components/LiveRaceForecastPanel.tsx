import * as stylex from "@stylexjs/stylex";
import {
  createEffect,
  createMemo,
  createSignal,
  For,
  onSettled,
  Show,
} from "solid-js";
import { compoundColor, compoundLetter } from "../lib/format";
import { buildCausalGridAtLap } from "../lib/lapGridBuilder";
import {
  computeSafetyCarForecast,
  deriveCausalSCHistory,
} from "../lib/scForecast";
import { tokens } from "../styles/tokens.stylex";
import type {
  CaseStudyAuditBundle,
  IncidentScenarioId,
  LiveRaceFieldForecast,
  LiveWinTimelinePoint,
  SCTimingModelBundle,
  ViewMode,
} from "../types";
import type {
  WasmLiveForecastRequest,
  WasmLiveForecastResponse,
  WasmSweepError,
} from "../workers/sim.worker";

interface LiveRaceForecastPanelProps {
  bundle: CaseStudyAuditBundle;
  scModel: SCTimingModelBundle | null;
  currentLap: number;
  activeScenario: IncidentScenarioId;
  viewMode: ViewMode;
  targetDriverNumber: number;
  onSelectDriver: (driverNumber: number) => void;
  onSwitchEngineer: () => void;
}

type ScModeOverride = "auto" | "green" | "high_sc";

const LINE_COLORS = ["#ff4d00", "#38bdf8", "#10b981", "#f59e0b"] as const;

const s = stylex.create({
  card: {
    padding: "24px 26px",
    borderRadius: "12px",
    borderWidth: "1px",
    borderStyle: "solid",
    borderColor: tokens.borderSubtle,
    backgroundColor: tokens.bgSurface,
    display: "flex",
    flexDirection: "column",
    gap: "20px",
  },
  head: {
    display: "flex",
    flexWrap: "wrap",
    justifyContent: "space-between",
    alignItems: "flex-end",
    gap: "14px",
  },
  title: {
    margin: 0,
    fontFamily: "var(--font-display)",
    fontSize: "clamp(1.3rem, 2vw, 1.75rem)",
    fontWeight: 700,
    letterSpacing: "-0.03em",
  },
  sub: {
    margin: "6px 0 0",
    fontSize: "13.5px",
    lineHeight: 1.55,
    color: tokens.textMuted,
    maxWidth: "70ch",
  },
  controls: {
    display: "flex",
    flexWrap: "wrap",
    gap: "8px",
    alignItems: "center",
  },
  pill: {
    padding: "6px 12px",
    borderRadius: "999px",
    borderWidth: "1px",
    borderStyle: "solid",
    borderColor: tokens.borderStrong,
    backgroundColor: "transparent",
    color: tokens.textMuted,
    fontFamily: "var(--font-mono)",
    fontSize: "11.5px",
    fontWeight: 600,
    cursor: "pointer",
  },
  pillOn: {
    borderColor: tokens.accentPapaya,
    backgroundColor: "rgba(255, 77, 0, 0.14)",
    color: tokens.textPrimary,
  },
  modelStrip: {
    display: "flex",
    flexWrap: "wrap",
    gap: "6px",
    alignItems: "center",
  },
  modelChip: {
    padding: "3px 9px",
    borderRadius: "999px",
    borderWidth: "1px",
    borderStyle: "solid",
    borderColor: tokens.borderSubtle,
    backgroundColor: tokens.bgElevated,
    color: tokens.textMuted,
    fontFamily: "var(--font-mono)",
    fontSize: "10.5px",
    letterSpacing: "0.02em",
  },
  heroGrid: {
    display: "grid",
    gridTemplateColumns: "minmax(260px, 1.05fr) minmax(300px, 1.35fr)",
    gap: "18px",
    "@media (max-width: 920px)": {
      gridTemplateColumns: "1fr",
    },
  },
  winnerBox: {
    padding: "18px 20px",
    borderRadius: "10px",
    borderWidth: "1px",
    borderStyle: "solid",
    borderColor: tokens.borderSubtle,
    backgroundColor: tokens.bgElevated,
    display: "flex",
    flexDirection: "column",
    gap: "12px",
  },
  kicker: {
    fontFamily: "var(--font-mono)",
    fontSize: "10.5px",
    textTransform: "uppercase",
    letterSpacing: "0.06em",
    color: tokens.textMuted,
  },
  winnerBig: {
    fontFamily: "var(--font-display)",
    fontSize: "clamp(1.65rem, 2.4vw, 2.2rem)",
    fontWeight: 700,
    letterSpacing: "-0.03em",
    lineHeight: 1.05,
    fontVariantNumeric: "tabular-nums",
  },
  contenderList: {
    display: "flex",
    flexDirection: "column",
    gap: "8px",
  },
  contenderRow: {
    display: "grid",
    gridTemplateColumns: "56px 1fr 56px",
    alignItems: "center",
    gap: "10px",
    fontFamily: "var(--font-mono)",
    fontSize: "12px",
    fontVariantNumeric: "tabular-nums",
  },
  barBg: {
    height: "7px",
    borderRadius: "999px",
    backgroundColor: "rgba(255, 255, 255, 0.08)",
    overflow: "hidden",
  },
  barFill: {
    height: "100%",
    borderRadius: "999px",
  },
  splitGrid: {
    display: "grid",
    gridTemplateColumns: "1fr 1fr",
    gap: "10px",
    paddingTop: "10px",
    borderTopWidth: "1px",
    borderTopStyle: "solid",
    borderTopColor: tokens.borderSubtle,
  },
  splitVal: {
    fontFamily: "var(--font-mono)",
    fontSize: "13px",
    fontWeight: 700,
    color: tokens.textPrimary,
    marginTop: "3px",
  },
  chartBox: {
    padding: "16px 18px",
    borderRadius: "10px",
    borderWidth: "1px",
    borderStyle: "solid",
    borderColor: tokens.borderSubtle,
    backgroundColor: tokens.bgElevated,
    display: "flex",
    flexDirection: "column",
    gap: "8px",
  },
  chartLegend: {
    display: "flex",
    flexWrap: "wrap",
    gap: "12px",
    fontFamily: "var(--font-mono)",
    fontSize: "11px",
    color: tokens.textMuted,
  },
  tableWrap: {
    width: "100%",
    overflowX: "auto",
    borderRadius: "10px",
    borderWidth: "1px",
    borderStyle: "solid",
    borderColor: tokens.borderSubtle,
    backgroundColor: tokens.bgElevated,
  },
  table: {
    width: "100%",
    borderCollapse: "collapse",
    fontFamily: "var(--font-mono)",
    fontSize: "12px",
  },
  th: {
    padding: "10px 11px",
    borderBottomWidth: "1px",
    borderBottomStyle: "solid",
    borderBottomColor: tokens.borderSubtle,
    textAlign: "left",
    color: tokens.textMuted,
    fontSize: "10.5px",
    textTransform: "uppercase",
    letterSpacing: "0.05em",
    whiteSpace: "nowrap",
  },
  td: {
    padding: "9px 11px",
    borderBottomWidth: "1px",
    borderBottomStyle: "solid",
    borderBottomColor: tokens.borderSubtle,
    fontVariantNumeric: "tabular-nums",
    whiteSpace: "nowrap",
  },
  rowBtn: {
    cursor: "pointer",
    backgroundColor: "transparent",
  },
  rowTarget: {
    backgroundColor: "rgba(255, 77, 0, 0.08)",
  },
  compDot: {
    display: "inline-flex",
    alignItems: "center",
    justifyContent: "center",
    width: "18px",
    height: "18px",
    borderRadius: "999px",
    fontSize: "10px",
    fontWeight: 700,
    color: "#0b0d11",
    marginRight: "6px",
  },
  pitTag: {
    marginLeft: "6px",
    padding: "2px 6px",
    borderRadius: "999px",
    backgroundColor: "rgba(255, 77, 0, 0.16)",
    color: tokens.accentPapaya,
    fontSize: "10px",
    fontWeight: 700,
  },
  monoMuted: {
    fontFamily: "var(--font-mono)",
    fontSize: "11.5px",
    color: tokens.textMuted,
  },
});

function buildCheckpointLaps(currentLap: number): number[] {
  if (currentLap <= 3) return [];
  const laps: number[] = [1];
  const nSteps = Math.min(5, Math.max(1, Math.floor((currentLap - 1) / 6)));
  for (let i = 1; i <= nSteps; i += 1) {
    const lap = Math.round(1 + ((currentLap - 1) * i) / (nSteps + 1));
    if (lap > 1 && lap < currentLap && !laps.includes(lap)) {
      laps.push(lap);
    }
  }
  return laps;
}

export function LiveRaceForecastPanel(props: LiveRaceForecastPanelProps) {
  const [workerReady, setWorkerReady] = createSignal(false);
  const [forecast, setForecast] = createSignal<LiveRaceFieldForecast | null>(
    null,
  );
  const [timeline, setTimeline] = createSignal<LiveWinTimelinePoint[]>([]);
  const [scMode, setScMode] = createSignal<ScModeOverride>("auto");
  const [busy, setBusy] = createSignal(false);

  let worker: Worker | null = null;
  let reqSeq = 0;

  // Create Web Worker once and tear it down cleanly on unmount.
  onSettled(() => {
    const w = new Worker(new URL("../workers/sim.worker.ts", import.meta.url), {
      type: "module",
    });
    worker = w;
    w.onmessage = (
      ev: MessageEvent<WasmLiveForecastResponse | WasmSweepError>,
    ) => {
      const msg = ev.data;
      if (msg.kind !== "live_forecast" || msg.requestId !== reqSeq) return;
      setBusy(false);
      if (msg.ok) {
        setForecast(msg.forecast);
        setTimeline(msg.timeline);
      }
    };
    setWorkerReady(true);
    return () => {
      w.terminate();
      worker = null;
      setWorkerReady(false);
    };
  });

  const hawkesMultiplier = createMemo(() => {
    const scMod = props.scModel;
    const b = props.bundle;
    const lap = props.currentLap;
    const baseRate = Math.max(0.004, b.sim_grid?.sc_base_per_lap ?? 0.02);
    if (!scMod || lap >= b.total_laps) return 1.0;
    const framesUpTo = b.lap_timeline.filter((f) => f.lap_number <= lap);
    const hist = deriveCausalSCHistory(framesUpTo);
    const rainNow = framesUpTo[framesUpTo.length - 1]?.rainfall ?? 0;
    const fc = computeSafetyCarForecast(scMod, {
      circuit: b.circuit,
      currentLap: lap,
      totalLaps: b.total_laps,
      rainfall: rainNow,
      prevScCount: hist.prevScCount,
      lapsSinceLastSc: hist.lapsSinceLastSc,
    });
    const remLaps = Math.max(1, b.total_laps - lap);
    const meanPerLap = fc.expected_remaining_sc / remLaps;
    return Math.max(0.45, Math.min(2.8, meanPerLap / baseRate));
  });

  createEffect(
    () =>
      [
        workerReady(),
        props.bundle.slug,
        props.currentLap,
        props.activeScenario,
        scMode(),
        hawkesMultiplier(),
      ] as const,
    ([ready, slug, lap, scenario, modeOverride, hawkesMult]) => {
      if (!ready || !worker) return;
      const built = buildCausalGridAtLap(props.bundle, lap, scenario);
      if (!built) return;

      let effectiveScMult =
        built.perturbation.sc_hazard_multiplier * hawkesMult;
      if (modeOverride === "green") {
        effectiveScMult = 0;
      } else if (modeOverride === "high_sc") {
        effectiveScMult = Math.max(2.0, hawkesMult * 2.0);
      } else if (scenario === "sc_now") {
        effectiveScMult = Math.max(effectiveScMult, 1.35);
      }

      const cpLaps = buildCheckpointLaps(lap);
      const checkpointGrids = cpLaps
        .map((cpLap) => {
          const cpBuilt = buildCausalGridAtLap(props.bundle, cpLap, "baseline");
          if (!cpBuilt) return null;
          return {
            lap: cpLap,
            grid: cpBuilt.grid,
            perturbation: cpBuilt.perturbation,
          };
        })
        .filter((x): x is NonNullable<typeof x> => x !== null);

      reqSeq += 1;
      setBusy(true);
      const req: WasmLiveForecastRequest = {
        kind: "live_forecast",
        requestId: reqSeq,
        scenarioKey: `${slug}:L${lap}:${scenario}:${modeOverride}:${effectiveScMult.toFixed(2)}`,
        grid: built.grid,
        perturbation: {
          ...built.perturbation,
          sc_hazard_multiplier: effectiveScMult,
        },
        nRollouts: 400,
        seed: 42,
        checkpointGrids,
      };
      worker.postMessage(req);
    },
  );

  const topContenders = createMemo(() => {
    const fc = forecast();
    if (!fc) return [];
    return [...fc.drivers]
      .sort(
        (a, b) =>
          b.prob_win - a.prob_win ||
          a.expected_finish_pos - b.expected_finish_pos,
      )
      .slice(0, 4);
  });

  const greenWinner = createMemo(() => {
    const fc = forecast();
    if (!fc || fc.drivers.length === 0) return null;
    return [...fc.drivers].sort(
      (a, b) => b.prob_win_green - a.prob_win_green,
    )[0];
  });

  const scWinner = createMemo(() => {
    const fc = forecast();
    if (!fc || fc.drivers.length === 0) return null;
    return [...fc.drivers].sort((a, b) => b.prob_win_sc - a.prob_win_sc)[0];
  });

  const visibleRows = createMemo(() => {
    const fc = forecast();
    if (!fc) return [];
    return props.viewMode === "engineer" ? fc.drivers : fc.drivers.slice(0, 10);
  });

  const isAutoMode = createMemo(() => scMode() === "auto");
  const isGreenMode = createMemo(() => scMode() === "green");
  const isHighScMode = createMemo(() => scMode() === "high_sc");

  return (
    <section
      id="live-race-forecast"
      {...stylex.attrs(s.card)}
      aria-label="Live full Grand Prix finish forecast"
    >
      <div {...stylex.attrs(s.head)}>
        <div>
          <h2 {...stylex.attrs(s.title)}>
            Live full Grand Prix forecast · Lap {props.currentLap} /{" "}
            {props.bundle.total_laps}
          </h2>
          <p {...stylex.attrs(s.sub)}>
            Simulates all 20 cars from the current lap to the checkered flag
            using live gaps, Kalman pace and tyre wear, pit-trigger and compound
            policies, overtaking, traffic, and self-exciting Safety Car risk.
          </p>
        </div>
        <div {...stylex.attrs(s.controls)}>
          <button
            id="live-fc-sc-auto"
            type="button"
            {...stylex.attrs(s.pill, isAutoMode() && s.pillOn)}
            onClick={() => setScMode("auto")}
          >
            SC-HAWKES live ({hawkesMultiplier().toFixed(2)}x)
          </button>
          <button
            id="live-fc-sc-green"
            type="button"
            {...stylex.attrs(s.pill, isGreenMode() && s.pillOn)}
            onClick={() => setScMode("green")}
          >
            Green flag only
          </button>
          <button
            id="live-fc-sc-high"
            type="button"
            {...stylex.attrs(s.pill, isHighScMode() && s.pillOn)}
            onClick={() => setScMode("high_sc")}
          >
            High SC risk (2x)
          </button>
        </div>
      </div>

      <Show
        when={forecast()}
        fallback={
          <div {...stylex.attrs(s.monoMuted)}>
            Running 400 coupled 20-car rollouts...
          </div>
        }
      >
        {(fc) => (
          <>
            <div {...stylex.attrs(s.modelStrip)}>
              <For each={fc().models_active}>
                {(m) => <span {...stylex.attrs(s.modelChip)}>{m}</span>}
              </For>
              <span {...stylex.attrs(s.monoMuted)}>
                {fc().n_rollouts} rollouts in {fc().runtime_ms.toFixed(0)} ms ·
                SC in {(fc().sc_rollout_rate * 100).toFixed(0)}% of runs
                {busy() ? " · updating..." : ""}
              </span>
            </div>

            <div {...stylex.attrs(s.heroGrid)}>
              <div {...stylex.attrs(s.winnerBox)}>
                <div>
                  <div {...stylex.attrs(s.kicker)}>
                    Projected race winner ({fc().laps_remaining} laps remaining)
                  </div>
                  <div id="live-winner-headline" {...stylex.attrs(s.winnerBig)}>
                    {fc().projected_winner_code} ·{" "}
                    {(fc().projected_winner_prob * 100).toFixed(1)}%
                  </div>
                </div>

                <div {...stylex.attrs(s.contenderList)}>
                  <For each={topContenders()}>
                    {(drv, idx) => (
                      <div {...stylex.attrs(s.contenderRow)}>
                        <strong>
                          {drv.driver_code}{" "}
                          <span
                            style={{ color: "#8a909e", "font-weight": "400" }}
                          >
                            P{drv.current_position}
                          </span>
                        </strong>
                        <div {...stylex.attrs(s.barBg)}>
                          <div
                            {...stylex.attrs(s.barFill)}
                            style={{
                              width: `${Math.min(100, drv.prob_win * 100).toFixed(1)}%`,
                              "background-color":
                                LINE_COLORS[idx() % LINE_COLORS.length],
                            }}
                          />
                        </div>
                        <span style={{ "text-align": "right" }}>
                          {(drv.prob_win * 100).toFixed(1)}%
                        </span>
                      </div>
                    )}
                  </For>
                </div>

                <div {...stylex.attrs(s.splitGrid)}>
                  <div>
                    <div {...stylex.attrs(s.kicker)}>If green to finish</div>
                    <div {...stylex.attrs(s.splitVal)}>
                      {greenWinner()
                        ? `${greenWinner()!.driver_code} (${(greenWinner()!.prob_win_green * 100).toFixed(1)}%)`
                        : "—"}
                    </div>
                  </div>
                  <div>
                    <div {...stylex.attrs(s.kicker)}>If Safety Car deploys</div>
                    <div
                      {...stylex.attrs(s.splitVal)}
                      style={{ color: "#ff4d00" }}
                    >
                      {scWinner()
                        ? `${scWinner()!.driver_code} (${(scWinner()!.prob_win_sc * 100).toFixed(1)}%)`
                        : "—"}
                    </div>
                  </div>
                </div>
              </div>

              <div {...stylex.attrs(s.chartBox)}>
                <div
                  style={{
                    display: "flex",
                    "justify-content": "space-between",
                    "align-items": "center",
                    gap: "10px",
                    "flex-wrap": "wrap",
                  }}
                >
                  <div {...stylex.attrs(s.kicker)}>
                    Causal win probability (Lap 1 to Lap {fc().current_lap})
                  </div>
                  <div {...stylex.attrs(s.chartLegend)}>
                    <For each={topContenders()}>
                      {(drv, idx) => (
                        <span
                          style={{
                            display: "inline-flex",
                            "align-items": "center",
                            gap: "5px",
                          }}
                        >
                          <span
                            style={{
                              width: "8px",
                              height: "8px",
                              "border-radius": "999px",
                              "background-color":
                                LINE_COLORS[idx() % LINE_COLORS.length],
                              display: "inline-block",
                            }}
                          />
                          {drv.driver_code}
                        </span>
                      )}
                    </For>
                  </div>
                </div>

                <svg
                  id="live-win-timeline-svg"
                  viewBox="0 0 560 164"
                  width="100%"
                  height="164"
                  role="img"
                  aria-label="Causal win probability evolution from Lap 1 to current lap"
                >
                  <rect
                    x="36"
                    y="10"
                    width="508"
                    height="126"
                    rx="6"
                    fill="rgba(255,255,255,0.03)"
                  />
                  {[0, 0.25, 0.5, 0.75, 1].map((tick) => {
                    const y = 136 - tick * 120;
                    return (
                      <line
                        x1="36"
                        y1={y}
                        x2="544"
                        y2={y}
                        stroke="rgba(255,255,255,0.07)"
                        stroke-dasharray="3 3"
                      />
                    );
                  })}
                  <text
                    x="6"
                    y="20"
                    fill="#8a909e"
                    font-size="10"
                    font-family="var(--font-mono)"
                  >
                    100%
                  </text>
                  <text
                    x="12"
                    y="79"
                    fill="#8a909e"
                    font-size="10"
                    font-family="var(--font-mono)"
                  >
                    50%
                  </text>
                  <text
                    x="18"
                    y="138"
                    fill="#8a909e"
                    font-size="10"
                    font-family="var(--font-mono)"
                  >
                    0%
                  </text>

                  <For each={topContenders()}>
                    {(drv, idx) => {
                      const pts = () => timeline();
                      const maxLap = () => Math.max(2, props.bundle.total_laps);
                      const pathD = () => {
                        const list = pts();
                        if (list.length === 0) return "";
                        return list
                          .map((pt, pIdx) => {
                            const x =
                              36 +
                              ((pt.lap - 1) / Math.max(1, maxLap() - 1)) * 508;
                            const prob = pt.winProbs[drv.driver_code] ?? 0;
                            const y = 136 - prob * 120;
                            return `${pIdx === 0 ? "M" : "L"} ${x.toFixed(1)} ${y.toFixed(1)}`;
                          })
                          .join(" ");
                      };
                      const lastPt = () => {
                        const list = pts();
                        return list[list.length - 1] ?? null;
                      };
                      const col = LINE_COLORS[idx() % LINE_COLORS.length];
                      return (
                        <>
                          <Show when={pts().length >= 2}>
                            <path
                              d={pathD()}
                              fill="none"
                              stroke={col}
                              stroke-width={idx() === 0 ? "2.6" : "1.8"}
                              stroke-linecap="round"
                              stroke-linejoin="round"
                            />
                          </Show>
                          <Show when={lastPt()}>
                            {(lp) => {
                              const x =
                                36 +
                                ((lp().lap - 1) / Math.max(1, maxLap() - 1)) *
                                  508;
                              const y =
                                136 -
                                (lp().winProbs[drv.driver_code] ?? 0) * 120;
                              return (
                                <circle
                                  cx={x}
                                  cy={y}
                                  r={idx() === 0 ? "4" : "3"}
                                  fill={col}
                                />
                              );
                            }}
                          </Show>
                        </>
                      );
                    }}
                  </For>

                  <text
                    x="36"
                    y="156"
                    fill="#8a909e"
                    font-size="10"
                    font-family="var(--font-mono)"
                  >
                    Lap 1
                  </text>
                  <text
                    x="544"
                    y="156"
                    text-anchor="end"
                    fill="#8a909e"
                    font-size="10"
                    font-family="var(--font-mono)"
                  >
                    Lap {props.bundle.total_laps}
                  </text>
                </svg>
              </div>
            </div>

            <div
              {...stylex.attrs(s.tableWrap)}
              tabindex="0"
              role="region"
              aria-label="Live projected Grand Prix finishing order"
            >
              <table id="live-forecast-table" {...stylex.attrs(s.table)}>
                <thead>
                  <tr>
                    <th {...stylex.attrs(s.th)}>Proj</th>
                    <th {...stylex.attrs(s.th)}>Driver</th>
                    <th {...stylex.attrs(s.th)}>Live</th>
                    <th {...stylex.attrs(s.th)}>Tyre</th>
                    <th {...stylex.attrs(s.th)}>Win %</th>
                    <th {...stylex.attrs(s.th)}>Podium %</th>
                    <th {...stylex.attrs(s.th)}>Stops left</th>
                    <Show when={props.viewMode === "engineer"}>
                      <th {...stylex.attrs(s.th)}>Green / SC win</th>
                      <th {...stylex.attrs(s.th)}>P10 to P90</th>
                      <th {...stylex.attrs(s.th)}>Avg gap to P1</th>
                    </Show>
                  </tr>
                </thead>
                <tbody>
                  <For each={visibleRows()}>
                    {(row, idx) => {
                      const delta = row.current_position - (idx() + 1);
                      const isSel =
                        row.driver_number === props.targetDriverNumber;
                      return (
                        <tr
                          {...stylex.attrs(s.rowBtn, isSel && s.rowTarget)}
                          onClick={() =>
                            props.onSelectDriver(row.driver_number)
                          }
                        >
                          <td {...stylex.attrs(s.td)}>P{idx() + 1}</td>
                          <td {...stylex.attrs(s.td)}>
                            <strong>{row.driver_code}</strong>{" "}
                            <span style={{ color: "#9298a6" }}>
                              {row.team_name}
                            </span>
                          </td>
                          <td {...stylex.attrs(s.td)}>
                            P{row.current_position}{" "}
                            <span
                              style={{
                                color:
                                  delta > 0
                                    ? "#10b981"
                                    : delta < 0
                                      ? "#ff2e4c"
                                      : "#8a909e",
                                "font-size": "11px",
                              }}
                            >
                              {delta > 0
                                ? `+${delta}`
                                : delta < 0
                                  ? `${delta}`
                                  : "="}
                            </span>
                          </td>
                          <td {...stylex.attrs(s.td)}>
                            <span
                              {...stylex.attrs(s.compDot)}
                              style={{
                                "background-color": compoundColor(row.compound),
                              }}
                            >
                              {compoundLetter(row.compound)}
                            </span>
                            {row.tyre_age}L
                            <Show when={row.needs_mandatory_stop}>
                              <span {...stylex.attrs(s.pitTag)}>Pit owed</span>
                            </Show>
                          </td>
                          <td {...stylex.attrs(s.td)}>
                            <strong
                              style={{
                                color:
                                  row.prob_win >= 0.15 ? "#ff4d00" : "inherit",
                              }}
                            >
                              {(row.prob_win * 100).toFixed(1)}%
                            </strong>
                          </td>
                          <td {...stylex.attrs(s.td)}>
                            {(row.prob_podium * 100).toFixed(1)}%
                          </td>
                          <td {...stylex.attrs(s.td)}>
                            {row.expected_stops_remaining.toFixed(1)}
                          </td>
                          <Show when={props.viewMode === "engineer"}>
                            <td {...stylex.attrs(s.td)}>
                              {(row.prob_win_green * 100).toFixed(0)}% /{" "}
                              <span
                                style={{
                                  color:
                                    row.prob_win_sc > row.prob_win_green + 0.03
                                      ? "#ff4d00"
                                      : "inherit",
                                }}
                              >
                                {(row.prob_win_sc * 100).toFixed(0)}%
                              </span>
                            </td>
                            <td {...stylex.attrs(s.td)}>
                              P{Math.round(row.p10_finish_pos)} to P
                              {Math.round(row.p90_finish_pos)}
                            </td>
                            <td {...stylex.attrs(s.td)}>
                              {row.expected_gap_to_winner_s < 0.2
                                ? "Winner"
                                : `+${row.expected_gap_to_winner_s.toFixed(1)}s`}
                            </td>
                          </Show>
                        </tr>
                      );
                    }}
                  </For>
                </tbody>
              </table>
            </div>

            <Show when={props.viewMode === "broadcast"}>
              <button
                type="button"
                {...stylex.attrs(s.pill)}
                style={{ "align-self": "flex-start" }}
                onClick={() => props.onSwitchEngineer()}
              >
                Switch to Engineer view for all 20 drivers and Green vs Safety
                Car split
              </button>
            </Show>
          </>
        )}
      </Show>
    </section>
  );
}
