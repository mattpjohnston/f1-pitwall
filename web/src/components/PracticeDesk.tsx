import * as stylex from "@stylexjs/stylex";
import { For, Show } from "solid-js";
import { compoundColor } from "../lib/format";
import { tokens } from "../styles/tokens.stylex";
import type { PracticeIntelligenceBundle, ViewMode } from "../types";

interface PracticeDeskProps {
  bundle: PracticeIntelligenceBundle | null;
  viewMode: ViewMode;
  onSwitchEngineer: () => void;
}

const s = stylex.create({
  wrap: {
    display: "flex",
    flexDirection: "column",
    gap: "24px",
  },
  head: {
    display: "flex",
    flexWrap: "wrap",
    justifyContent: "space-between",
    alignItems: "flex-end",
    gap: "12px",
  },
  title: {
    margin: 0,
    fontFamily: "var(--font-display)",
    fontSize: "clamp(1.35rem, 2.2vw, 1.9rem)",
    fontWeight: 700,
    letterSpacing: "-0.03em",
    lineHeight: 1.12,
  },
  sub: {
    margin: "6px 0 0",
    fontSize: "14.5px",
    lineHeight: 1.55,
    color: tokens.textMuted,
    maxWidth: "66ch",
  },
  compStrip: {
    display: "grid",
    gridTemplateColumns: "repeat(auto-fit, minmax(220px, 1fr))",
    gap: "16px",
    paddingBottom: "22px",
    borderBottomWidth: "1px",
    borderBottomStyle: "solid",
    borderBottomColor: tokens.borderSubtle,
  },
  compCard: {
    padding: "16px 18px",
    borderRadius: "10px",
    borderWidth: "1px",
    borderStyle: "solid",
    borderColor: tokens.borderSubtle,
    backgroundColor: tokens.bgSurface,
    display: "flex",
    flexDirection: "column",
    gap: "6px",
  },
  compHeader: {
    display: "flex",
    alignItems: "center",
    gap: "8px",
    fontFamily: "var(--font-mono)",
    fontSize: "11.5px",
    fontWeight: 700,
    letterSpacing: "0.05em",
  },
  dot: {
    width: "10px",
    height: "10px",
    borderRadius: "999px",
    flexShrink: 0,
  },
  bigVal: {
    fontFamily: "var(--font-display)",
    fontSize: "22px",
    fontWeight: 700,
    fontVariantNumeric: "tabular-nums",
  },
  meta: {
    fontFamily: "var(--font-mono)",
    fontSize: "12px",
    color: tokens.textMuted,
    fontVariantNumeric: "tabular-nums",
  },
  tableWrap: {
    width: "100%",
    overflowX: "auto",
    borderWidth: "1px",
    borderStyle: "solid",
    borderColor: tokens.borderSubtle,
    borderRadius: "10px",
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
  btn: {
    padding: "8px 14px",
    borderRadius: "999px",
    borderWidth: "1px",
    borderStyle: "solid",
    borderColor: tokens.borderStrong,
    backgroundColor: "transparent",
    color: tokens.textPrimary,
    fontSize: "12.5px",
    fontWeight: 600,
    cursor: "pointer",
  },
});

function fmtLap(sec: number): string {
  const m = Math.floor(sec / 60);
  const rem = sec - m * 60;
  return `${m}:${rem < 10 ? "0" : ""}${rem.toFixed(3)}`;
}

export function PracticeDesk(props: PracticeDeskProps) {
  return (
    <Show
      when={props.bundle}
      fallback={<div {...stylex.attrs(s.meta)}>Loading Free Practice session data...</div>}
    >
      {(b) => (
        <section
          id="practice-desk"
          {...stylex.attrs(s.wrap)}
          aria-label="Free Practice race-pace desk"
        >
          <div {...stylex.attrs(s.head)}>
            <div>
              <h2 {...stylex.attrs(s.title)}>{b().session_name} long-run pace and tyre wear</h2>
              <p {...stylex.attrs(s.sub)}>
                Teams run high-fuel race simulations during {b().session_name} to estimate Sunday
                degradation. Pitwall filters green stints of 5 or more laps, adjusts for 0.06 s/lap
                fuel burn, and ranks race pace by compound.
              </p>
            </div>
            <Show when={props.viewMode === "broadcast"}>
              <button
                type="button"
                {...stylex.attrs(s.btn)}
                onClick={() => props.onSwitchEngineer()}
              >
                Open engineer view for full stint table
              </button>
            </Show>
          </div>

          <div {...stylex.attrs(s.compStrip)}>
            <For each={b().compound_summary}>
              {(cs) => (
                <div {...stylex.attrs(s.compCard)}>
                  <div {...stylex.attrs(s.compHeader)}>
                    <span
                      {...stylex.attrs(s.dot)}
                      style={{ "background-color": compoundColor(cs.compound) }}
                    />
                    <span>{cs.compound}</span>
                    <span style={{ color: "#9298a6", "margin-left": "auto" }}>
                      {cs.n_long_stints} long stints
                    </span>
                  </div>
                  <div {...stylex.attrs(s.bigVal)}>{fmtLap(cs.median_long_run_pace_s)}</div>
                  <div {...stylex.attrs(s.meta)}>
                    Median wear {cs.median_deg_s_per_lap >= 0 ? "+" : ""}
                    {cs.median_deg_s_per_lap.toFixed(3)} s/lap
                  </div>
                </div>
              )}
            </For>
          </div>

          <div
            {...stylex.attrs(s.tableWrap)}
            tabindex="0"
            role="region"
            aria-label="Practice long-run stints"
          >
            <table {...stylex.attrs(s.table)}>
              <thead>
                <tr>
                  <th {...stylex.attrs(s.th)}>Rank</th>
                  <th {...stylex.attrs(s.th)}>Driver</th>
                  <th {...stylex.attrs(s.th)}>Compound</th>
                  <th {...stylex.attrs(s.th)}>Laps</th>
                  <th {...stylex.attrs(s.th)}>Avg pace</th>
                  <Show when={props.viewMode === "engineer"}>
                    <th {...stylex.attrs(s.th)}>Fuel-adj pace</th>
                    <th {...stylex.attrs(s.th)}>Wear slope</th>
                  </Show>
                </tr>
              </thead>
              <tbody>
                <For
                  each={props.viewMode === "engineer" ? b().long_runs : b().long_runs.slice(0, 6)}
                >
                  {(row, idx) => (
                    <tr>
                      <td {...stylex.attrs(s.td)}>P{idx() + 1}</td>
                      <td {...stylex.attrs(s.td)}>
                        <strong>{row.driver_code}</strong>{" "}
                        <span style={{ color: "#9298a6" }}>{row.team_name}</span>
                      </td>
                      <td {...stylex.attrs(s.td)}>{row.compound}</td>
                      <td {...stylex.attrs(s.td)}>{row.stint_laps}</td>
                      <td {...stylex.attrs(s.td)}>{fmtLap(row.mean_lap_s)}</td>
                      <Show when={props.viewMode === "engineer"}>
                        <td {...stylex.attrs(s.td)}>{fmtLap(row.fuel_adj_pace_s)}</td>
                        <td {...stylex.attrs(s.td)}>
                          {row.deg_slope_s_per_lap >= 0 ? "+" : ""}
                          {row.deg_slope_s_per_lap.toFixed(3)} s/L
                        </td>
                      </Show>
                    </tr>
                  )}
                </For>
              </tbody>
            </table>
          </div>
        </section>
      )}
    </Show>
  );
}
