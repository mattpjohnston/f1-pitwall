import * as stylex from "@stylexjs/stylex";
import { createSignal, For, Show } from "solid-js";
import { postPreRaceSimulate } from "../lib/raceBundles";
import { tokens } from "../styles/tokens.stylex";
import type {
  DryCompound,
  PreRaceSimulationBundle,
  SCTimingModelBundle,
  ViewMode,
} from "../types";
import { SafetyCarForecastPanel } from "./SafetyCarForecastPanel";

interface PreRaceForecastPanelProps {
  bundle: PreRaceSimulationBundle | null;
  scModel: SCTimingModelBundle | null;
  viewMode: ViewMode;
  onBundleUpdate: (next: PreRaceSimulationBundle) => void;
  onSwitchEngineer: () => void;
}

const s = stylex.create({
  wrap: {
    display: "flex",
    flexDirection: "column",
    gap: "28px",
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
    fontSize: "clamp(1.4rem, 2.3vw, 1.95rem)",
    fontWeight: 700,
    letterSpacing: "-0.03em",
  },
  sub: {
    margin: "6px 0 0",
    fontSize: "14.5px",
    lineHeight: 1.55,
    color: tokens.textMuted,
    maxWidth: "68ch",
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
    backgroundColor: tokens.accentPapaya,
    color: "#ffffff",
  },
  stratGrid: {
    display: "grid",
    gridTemplateColumns: "repeat(auto-fit, minmax(220px, 1fr))",
    gap: "14px",
  },
  stratCard: {
    padding: "16px 18px",
    borderRadius: "10px",
    borderWidth: "1px",
    borderStyle: "solid",
    borderColor: tokens.borderSubtle,
    backgroundColor: tokens.bgSurface,
    display: "flex",
    flexDirection: "column",
    gap: "4px",
  },
  label: {
    fontFamily: "var(--font-mono)",
    fontSize: "10.5px",
    textTransform: "uppercase",
    letterSpacing: "0.06em",
    color: tokens.textMuted,
  },
  stratTitle: {
    fontFamily: "var(--font-display)",
    fontSize: "16px",
    fontWeight: 700,
  },
  mono: {
    fontFamily: "var(--font-mono)",
    fontSize: "12px",
    color: tokens.textMuted,
    fontVariantNumeric: "tabular-nums",
  },
  tableWrap: {
    width: "100%",
    overflowX: "auto",
    borderRadius: "10px",
    borderWidth: "1px",
    borderStyle: "solid",
    borderColor: tokens.borderSubtle,
    backgroundColor: tokens.bgSurface,
  },
  table: {
    width: "100%",
    borderCollapse: "collapse",
    fontFamily: "var(--font-mono)",
    fontSize: "12.5px",
  },
  th: {
    padding: "10px 12px",
    borderBottomWidth: "1px",
    borderBottomStyle: "solid",
    borderBottomColor: tokens.borderSubtle,
    textAlign: "left",
    color: tokens.textMuted,
    fontSize: "11px",
    textTransform: "uppercase",
    letterSpacing: "0.05em",
  },
  td: {
    padding: "10px 12px",
    borderBottomWidth: "1px",
    borderBottomStyle: "solid",
    borderBottomColor: tokens.borderSubtle,
    fontVariantNumeric: "tabular-nums",
  },
  barTrack: {
    width: "90px",
    height: "6px",
    borderRadius: "999px",
    backgroundColor: "rgba(255,255,255,0.08)",
    overflow: "hidden",
    display: "inline-block",
    verticalAlign: "middle",
    marginRight: "8px",
  },
  barFill: {
    height: "100%",
    backgroundColor: tokens.accentPapaya,
  },
});

export function PreRaceForecastPanel(props: PreRaceForecastPanelProps) {
  const [startComp, setStartComp] = createSignal<DryCompound>("MEDIUM");
  const [rain, setRain] = createSignal(0);
  const [running, setRunning] = createSignal(false);

  const rerunIfLiveServer = async (nextComp: DryCompound, nextRain: number) => {
    setStartComp(nextComp);
    setRain(nextRain);
    const b = props.bundle;
    if (!b) return;
    setRunning(true);
    const updated = await postPreRaceSimulate({
      slug: b.slug,
      start_compound: nextComp,
      rainfall: nextRain,
      n_rollouts: 300,
    });
    setRunning(false);
    if (updated) props.onBundleUpdate(updated);
  };

  return (
    <Show
      when={props.bundle}
      fallback={
        <div {...stylex.attrs(s.mono)}>Loading pre-race simulation...</div>
      }
    >
      {(b) => (
        <section
          id="prerace-desk"
          {...stylex.attrs(s.wrap)}
          aria-label="Pre-race full Grand Prix forecast"
        >
          <div {...stylex.attrs(s.head)}>
            <div>
              <h2 {...stylex.attrs(s.title)}>
                Pre-race full Grand Prix simulation ({b().total_laps} laps)
              </h2>
              <p {...stylex.attrs(s.sub)}>
                Simulated from Lights Out to the checkered flag using{" "}
                {b().data_source_label} only, with zero Sunday race data. Runs{" "}
                {b().n_rollouts} coupled 20-car races with self-exciting Safety
                Cars and two-compound pit windows.
              </p>
            </div>
            <div {...stylex.attrs(s.controls)}>
              <For each={["SOFT", "MEDIUM", "HARD"] as const}>
                {(c) => (
                  <button
                    type="button"
                    {...stylex.attrs(s.pill, startComp() === c && s.pillOn)}
                    onClick={() => void rerunIfLiveServer(c, rain())}
                  >
                    Start {c}
                  </button>
                )}
              </For>
              <button
                type="button"
                {...stylex.attrs(s.pill, rain() === 1 && s.pillOn)}
                onClick={() =>
                  void rerunIfLiveServer(startComp(), rain() === 1 ? 0 : 1)
                }
              >
                {rain() === 1 ? "Wet start" : "Dry start"}
              </button>
              <Show when={running()}>
                <span {...stylex.attrs(s.mono)}>Simulating...</span>
              </Show>
            </div>
          </div>

          <Show when={b().pole_strategies.length > 0}>
            <div>
              <div
                {...stylex.attrs(s.label)}
                style={{ "margin-bottom": "10px" }}
              >
                Top projected starting strategies for {b().pole_driver_code}{" "}
                (P1)
              </div>
              <div {...stylex.attrs(s.stratGrid)}>
                <For each={b().pole_strategies.slice(0, 3)}>
                  {(st, idx) => (
                    <div {...stylex.attrs(s.stratCard)}>
                      <span {...stylex.attrs(s.label)}>Option {idx() + 1}</span>
                      <span {...stylex.attrs(s.stratTitle)}>
                        {st.plan_label}
                      </span>
                      <span {...stylex.attrs(s.mono)}>
                        Pit Lap {st.stop1_lap}
                        {st.stop2_lap ? ` and Lap ${st.stop2_lap}` : ""} ·{" "}
                        {st.expected_points.toFixed(1)} expected pts ·{" "}
                        {(st.prob_podium * 100).toFixed(0)}% podium
                      </span>
                    </div>
                  )}
                </For>
              </div>
            </div>
          </Show>

          <div
            {...stylex.attrs(s.tableWrap)}
            tabindex="0"
            role="region"
            aria-label="Pre-race finish probabilities"
          >
            <table {...stylex.attrs(s.table)}>
              <thead>
                <tr>
                  <th {...stylex.attrs(s.th)}>Proj</th>
                  <th {...stylex.attrs(s.th)}>Driver</th>
                  <th {...stylex.attrs(s.th)}>Grid</th>
                  <th {...stylex.attrs(s.th)}>Win %</th>
                  <th {...stylex.attrs(s.th)}>Podium %</th>
                  <th {...stylex.attrs(s.th)}>Points %</th>
                  <Show when={props.viewMode === "engineer"}>
                    <th {...stylex.attrs(s.th)}>Exp pos</th>
                    <th {...stylex.attrs(s.th)}>P10 to P90</th>
                    <th {...stylex.attrs(s.th)}>Wear slope</th>
                  </Show>
                </tr>
              </thead>
              <tbody>
                <For
                  each={
                    props.viewMode === "engineer"
                      ? b().driver_forecasts
                      : b().driver_forecasts.slice(0, 10)
                  }
                >
                  {(row, idx) => (
                    <tr>
                      <td {...stylex.attrs(s.td)}>P{idx() + 1}</td>
                      <td {...stylex.attrs(s.td)}>
                        <strong>{row.driver_code}</strong>{" "}
                        <span style={{ color: "#9298a6" }}>
                          {row.team_name}
                        </span>
                      </td>
                      <td {...stylex.attrs(s.td)}>P{row.grid_position}</td>
                      <td {...stylex.attrs(s.td)}>
                        <span {...stylex.attrs(s.barTrack)}>
                          <span
                            {...stylex.attrs(s.barFill)}
                            style={{
                              width: `${Math.min(100, row.prob_win * 180).toFixed(0)}%`,
                            }}
                          />
                        </span>
                        {(row.prob_win * 100).toFixed(1)}%
                      </td>
                      <td {...stylex.attrs(s.td)}>
                        {(row.prob_podium * 100).toFixed(1)}%
                      </td>
                      <td {...stylex.attrs(s.td)}>
                        {(row.prob_points * 100).toFixed(0)}%
                      </td>
                      <Show when={props.viewMode === "engineer"}>
                        <td {...stylex.attrs(s.td)}>
                          P{row.expected_finish_pos.toFixed(1)}
                        </td>
                        <td {...stylex.attrs(s.td)}>
                          P{row.p10_finish_pos} to P{row.p90_finish_pos}
                        </td>
                        <td {...stylex.attrs(s.td)}>
                          +{row.fp2_wear_slope_s.toFixed(3)} s/L
                        </td>
                      </Show>
                    </tr>
                  )}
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
              Switch to Engineer view for all 20 drivers and P10-P90 bands
            </button>
          </Show>

          <SafetyCarForecastPanel
            model={props.scModel}
            circuit={b().circuit}
            currentLap={0}
            totalLaps={b().total_laps}
            framesUpToLap={[]}
            rainfallNow={rain()}
          />
        </section>
      )}
    </Show>
  );
}
