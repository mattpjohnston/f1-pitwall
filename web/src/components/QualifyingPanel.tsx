import * as stylex from "@stylexjs/stylex";
import { createMemo, createSignal, For, Show } from "solid-js";
import { tokens } from "../styles/tokens.stylex";
import type { QualifyingIntelligenceBundle, ReleaseWindowSlot } from "../types";

export interface QualifyingPanelProps {
  bundle: QualifyingIntelligenceBundle | null;
  qualiSlug: string;
  onSelectQualiSlug: (slug: string) => void;
}

const s = stylex.create({
  grid: {
    display: "grid",
    gridTemplateColumns: "1.15fr 1fr",
    gap: "16px",
    "@media (max-width: 980px)": {
      gridTemplateColumns: "1fr",
    },
  },
  card: {
    borderRadius: "10px",
    borderWidth: "1px",
    borderStyle: "solid",
    borderColor: tokens.borderSubtle,
    backgroundColor: tokens.bgSurface,
    padding: "16px",
    display: "flex",
    flexDirection: "column",
    gap: "12px",
  },
  head: {
    display: "flex",
    flexWrap: "wrap",
    justifyContent: "space-between",
    alignItems: "center",
    gap: "10px",
  },
  title: {
    margin: 0,
    fontFamily: "var(--font-display)",
    fontSize: "20px",
    fontWeight: 700,
    color: tokens.textPrimary,
  },
  sub: {
    margin: "2px 0 0",
    fontSize: "12.5px",
    color: tokens.textMuted,
  },
  pillRow: {
    display: "flex",
    gap: "6px",
  },
  pill: {
    padding: "5px 11px",
    borderRadius: "6px",
    borderWidth: "1px",
    borderStyle: "solid",
    borderColor: tokens.borderStrong,
    backgroundColor: tokens.bgPanel,
    color: tokens.textMuted,
    fontFamily: "var(--font-mono)",
    fontSize: "11.5px",
    fontWeight: 600,
    cursor: "pointer",
  },
  pillActive: {
    borderColor: tokens.accentCyan,
    color: tokens.textPrimary,
    backgroundColor: tokens.bgElevated,
  },
  kpiStrip: {
    display: "grid",
    gridTemplateColumns: "repeat(auto-fit, minmax(150px, 1fr))",
    gap: "10px",
  },
  kpi: {
    padding: "10px 12px",
    borderRadius: "8px",
    borderWidth: "1px",
    borderStyle: "solid",
    borderColor: tokens.borderSubtle,
    backgroundColor: tokens.bgPanel,
  },
  kpiLbl: {
    fontSize: "10.5px",
    textTransform: "uppercase",
    letterSpacing: "0.06em",
    color: tokens.textSubtle,
  },
  kpiVal: {
    marginTop: "3px",
    fontFamily: "var(--font-mono)",
    fontSize: "16px",
    fontWeight: 700,
    color: tokens.textPrimary,
  },
  heatmap: {
    display: "grid",
    gridTemplateColumns: "repeat(auto-fill, minmax(56px, 1fr))",
    gap: "6px",
  },
  slotBtn: {
    padding: "6px 4px",
    borderRadius: "6px",
    borderWidth: "1px",
    borderStyle: "solid",
    borderColor: tokens.borderSubtle,
    fontFamily: "var(--font-mono)",
    fontSize: "11px",
    cursor: "pointer",
    textAlign: "center",
    color: tokens.textPrimary,
  },
  slotOptimal: {
    outlineWidth: "2px",
    outlineStyle: "solid",
    outlineColor: tokens.accentGreen,
  },
  tableWrap: {
    overflowX: "auto",
    maxHeight: "420px",
    overflowY: "auto",
  },
  table: {
    width: "100%",
    borderCollapse: "collapse",
    fontFamily: "var(--font-mono)",
    fontSize: "12px",
  },
  th: {
    position: "sticky",
    top: 0,
    backgroundColor: tokens.bgPanel,
    padding: "7px 9px",
    borderBottomWidth: "1px",
    borderBottomStyle: "solid",
    borderBottomColor: tokens.borderSubtle,
    textAlign: "left",
    fontSize: "10.5px",
    color: tokens.textMuted,
  },
  td: {
    padding: "7px 9px",
    borderBottomWidth: "1px",
    borderBottomStyle: "solid",
    borderBottomColor: tokens.borderSubtle,
    fontVariantNumeric: "tabular-nums",
  },
  adviceBadge: {
    padding: "2px 6px",
    borderRadius: "4px",
    backgroundColor: tokens.bgElevated,
    color: tokens.accentCyan,
    fontSize: "10px",
    fontWeight: 600,
  },
});

function slotColor(score: number): string {
  if (score >= 85) return "rgba(16, 185, 129, 0.25)";
  if (score >= 60) return "rgba(245, 158, 11, 0.22)";
  return "rgba(239, 68, 68, 0.24)";
}

export function QualifyingPanel(props: QualifyingPanelProps) {
  const [selectedSlot, setSelectedSlot] =
    createSignal<ReleaseWindowSlot | null>(null);

  const activeSlot = createMemo(() => {
    const picked = selectedSlot();
    if (picked) return picked;
    const b = props.bundle;
    if (!b) return null;
    return (
      b.release_window.slots.find(
        (sl) =>
          sl.release_offset_s === b.release_window.optimal_release_offset_s,
      ) ??
      b.release_window.slots[0] ??
      null
    );
  });

  const evoPolyline = createMemo(() => {
    const curve = props.bundle?.track_evolution.curve ?? [];
    if (curve.length < 2) return "";
    const minY = Math.min(...curve.map((p) => p.evo_delta_s), -1.4);
    const maxY = Math.max(...curve.map((p) => p.evo_delta_s), 0.1);
    const spanY = Math.max(maxY - minY, 0.2);
    return curve
      .map((p, idx) => {
        const x = 36 + (idx / (curve.length - 1)) * 410;
        const y = 18 + ((maxY - p.evo_delta_s) / spanY) * 116;
        return `${x.toFixed(1)},${y.toFixed(1)}`;
      })
      .join(" ");
  });

  return (
    <div style={{ display: "flex", "flex-direction": "column", gap: "16px" }}>
      <div {...stylex.attrs(s.head)}>
        <div>
          <h2 {...stylex.attrs(s.title)}>
            Qualifying track evolution and garage release timing
          </h2>
          <p {...stylex.attrs(s.sub)}>
            Releasing too early misses late-session track grip. Releasing too
            late puts the car in dirty air behind slower cool-down traffic. The
            model removes Q1-to-Q3 survivorship bias with within-driver Huber
            regression, scores each 4-second garage release slot against rivals
            on track, and estimates Q1, Q2, and Q3 cut-off odds.
          </p>
        </div>
        <div {...stylex.attrs(s.pillRow)}>
          <button
            type="button"
            {...stylex.attrs(
              s.pill,
              props.qualiSlug === "2025_sakhir" && s.pillActive,
            )}
            onClick={() => {
              setSelectedSlot(null);
              props.onSelectQualiSlug("2025_sakhir");
            }}
          >
            2025 Sakhir Q3
          </button>
          <button
            type="button"
            {...stylex.attrs(
              s.pill,
              props.qualiSlug === "2025_silverstone" && s.pillActive,
            )}
            onClick={() => {
              setSelectedSlot(null);
              props.onSelectQualiSlug("2025_silverstone");
            }}
          >
            2025 Silverstone Q3
          </button>
        </div>
      </div>

      <Show
        when={props.bundle}
        fallback={
          <div {...stylex.attrs(s.card)}>Loading Qualifying data...</div>
        }
      >
        {(b) => (
          <>
            <div {...stylex.attrs(s.kpiStrip)}>
              <div {...stylex.attrs(s.kpi)}>
                <div {...stylex.attrs(s.kpiLbl)}>Optimal garage release</div>
                <div {...stylex.attrs(s.kpiVal)}>
                  +{b().release_window.optimal_release_offset_s}s
                </div>
              </div>
              <div {...stylex.attrs(s.kpi)}>
                <div {...stylex.attrs(s.kpiLbl)}>Clean-air score</div>
                <div {...stylex.attrs(s.kpiVal)}>
                  {b().release_window.optimal_clean_air_score.toFixed(0)} / 100
                </div>
              </div>
              <div {...stylex.attrs(s.kpi)}>
                <div {...stylex.attrs(s.kpiLbl)}>Track evolution slope</div>
                <div {...stylex.attrs(s.kpiVal)}>
                  {b().track_evolution.slope_s_per_min.toFixed(4)} s/min
                </div>
              </div>
              <div {...stylex.attrs(s.kpi)}>
                <div {...stylex.attrs(s.kpiLbl)}>Q3 holdout RMSE</div>
                <div {...stylex.attrs(s.kpiVal)}>
                  {b().track_evolution.holdout_q3_rmse_s.toFixed(3)}s vs{" "}
                  {b().track_evolution.naive_zero_evo_q3_rmse_s.toFixed(3)}s
                </div>
              </div>
              <div {...stylex.attrs(s.kpi)}>
                <div {...stylex.attrs(s.kpiLbl)}>Cut-offs: Q1, Q2, pole</div>
                <div {...stylex.attrs(s.kpiVal)}>
                  {b().cutoffs.q1_cutoff_p15_s.toFixed(2)} /{" "}
                  {b().cutoffs.q2_cutoff_p10_s.toFixed(2)} /{" "}
                  {b().cutoffs.pole_lap_s.toFixed(3)}s
                </div>
              </div>
            </div>

            <div {...stylex.attrs(s.grid)}>
              <section {...stylex.attrs(s.card)}>
                <div {...stylex.attrs(s.head)}>
                  <h3 {...stylex.attrs(s.title)}>
                    Clean-air garage release window across 120s in Q3
                  </h3>
                  <span
                    style={{
                      "font-family": "var(--font-mono)",
                      "font-size": "11.5px",
                      color: "#9aa5b6",
                    }}
                  >
                    {b().release_window.rival_bubbles.length} active rivals on
                    circuit
                  </span>
                </div>
                <div {...stylex.attrs(s.heatmap)}>
                  <For each={b().release_window.slots}>
                    {(sl) => {
                      const isOpt =
                        sl.release_offset_s ===
                        b().release_window.optimal_release_offset_s;
                      return (
                        <button
                          type="button"
                          {...stylex.attrs(s.slotBtn, isOpt && s.slotOptimal)}
                          style={{
                            "background-color": slotColor(sl.clean_air_score),
                          }}
                          onClick={() => setSelectedSlot(sl)}
                        >
                          <div style={{ "font-weight": "700" }}>
                            +{sl.release_offset_s}s
                          </div>
                          <div style={{ "font-size": "10px", opacity: "0.85" }}>
                            {sl.clean_air_score.toFixed(0)}
                          </div>
                        </button>
                      );
                    }}
                  </For>
                </div>

                <Show when={activeSlot()}>
                  {(sl) => (
                    <div
                      style={{
                        "font-family": "var(--font-mono)",
                        "font-size": "12px",
                        padding: "10px 12px",
                        "border-radius": "6px",
                        background: "rgba(15, 23, 42, 0.55)",
                        color: "#e2e8f0",
                      }}
                    >
                      Slot +{sl().release_offset_s}s · Min gap ahead:{" "}
                      {sl().min_gap_ahead_s.toFixed(2)}s · Impeding risk:{" "}
                      {(sl().impeding_risk * 100).toFixed(1)}% · Dirty-air loss:
                      +{sl().dirty_air_loss_s.toFixed(3)}s · Track gain:{" "}
                      {sl().track_evo_gain_s.toFixed(3)}s ·{" "}
                      <strong>
                        Net delta {sl().net_delta_s >= 0 ? "+" : ""}
                        {sl().net_delta_s.toFixed(3)}s
                      </strong>
                    </div>
                  )}
                </Show>
              </section>

              <section {...stylex.attrs(s.card)}>
                <h3 {...stylex.attrs(s.title)}>
                  Session track evolution from Q1 to Q3
                </h3>
                <p {...stylex.attrs(s.sub)}>
                  Track grip improves by{" "}
                  {b().track_evolution.total_session_gain_s.toFixed(3)}s across{" "}
                  {b().track_evolution.n_clean_laps} clean push laps using
                  within-driver Huber fixed effects.
                </p>
                <svg
                  viewBox="0 0 470 160"
                  width="100%"
                  height="160"
                  role="img"
                  aria-label="Track evolution curve"
                >
                  <line
                    x1="36"
                    y1="18"
                    x2="36"
                    y2="136"
                    stroke="#334155"
                    stroke-width="1"
                  />
                  <line
                    x1="36"
                    y1="136"
                    x2="446"
                    y2="136"
                    stroke="#334155"
                    stroke-width="1"
                  />
                  <line
                    x1="186"
                    y1="18"
                    x2="186"
                    y2="136"
                    stroke="#334155"
                    stroke-dasharray="3 3"
                  />
                  <line
                    x1="330"
                    y1="18"
                    x2="330"
                    y2="136"
                    stroke="#334155"
                    stroke-dasharray="3 3"
                  />
                  <polyline
                    fill="none"
                    stroke="#2dd4bf"
                    stroke-width="2.5"
                    points={evoPolyline()}
                  />
                  <text
                    x="105"
                    y="152"
                    fill="#94a3b8"
                    font-size="10"
                    font-family="monospace"
                  >
                    Q1 (0-20m)
                  </text>
                  <text
                    x="245"
                    y="152"
                    fill="#94a3b8"
                    font-size="10"
                    font-family="monospace"
                  >
                    Q2 (20-42m)
                  </text>
                  <text
                    x="372"
                    y="152"
                    fill="#94a3b8"
                    font-size="10"
                    font-family="monospace"
                  >
                    Q3 (42-60m)
                  </text>
                </svg>
              </section>
            </div>

            <section {...stylex.attrs(s.card)}>
              <h3 {...stylex.attrs(s.title)}>
                Q1, Q2, and Q3 cut-off probabilities and Soft tyre usage at{" "}
                {b().circuit}
              </h3>
              <div
                {...stylex.attrs(s.tableWrap)}
                tabindex="0"
                role="region"
                aria-label="Qualifying Standings and Cutoffs"
              >
                <table {...stylex.attrs(s.table)}>
                  <thead>
                    <tr>
                      <th {...stylex.attrs(s.th)}>Pos</th>
                      <th {...stylex.attrs(s.th)}>Driver</th>
                      <th {...stylex.attrs(s.th)}>Best Lap</th>
                      <th {...stylex.attrs(s.th)}>Gap</th>
                      <th {...stylex.attrs(s.th)}>Soft Sets</th>
                      <th {...stylex.attrs(s.th)}>P(Q2)</th>
                      <th {...stylex.attrs(s.th)}>P(Q3)</th>
                      <th {...stylex.attrs(s.th)}>P(Pole)</th>
                      <th {...stylex.attrs(s.th)}>Tyre Plan</th>
                    </tr>
                  </thead>
                  <tbody>
                    <For each={b().cutoffs.standings}>
                      {(st) => (
                        <tr>
                          <td {...stylex.attrs(s.td)}>P{st.position}</td>
                          <td {...stylex.attrs(s.td)}>
                            <strong>{st.driver_code}</strong>{" "}
                            <span
                              style={{ color: "#9aa5b6", "font-size": "11px" }}
                            >
                              {st.team_name}
                            </span>
                          </td>
                          <td {...stylex.attrs(s.td)}>
                            {st.best_lap_s.toFixed(3)}s
                          </td>
                          <td {...stylex.attrs(s.td)}>
                            {st.gap_to_pole_s === 0
                              ? "POLE"
                              : `+${st.gap_to_pole_s.toFixed(3)}s`}
                          </td>
                          <td {...stylex.attrs(s.td)}>{st.soft_sets_used}</td>
                          <td {...stylex.attrs(s.td)}>
                            {(st.prob_advance_q2 * 100).toFixed(0)}%
                          </td>
                          <td {...stylex.attrs(s.td)}>
                            {(st.prob_advance_q3 * 100).toFixed(0)}%
                          </td>
                          <td {...stylex.attrs(s.td)}>
                            {(st.prob_pole * 100).toFixed(1)}%
                          </td>
                          <td {...stylex.attrs(s.td)}>
                            <span {...stylex.attrs(s.adviceBadge)}>
                              {st.tyre_advice}
                            </span>
                          </td>
                        </tr>
                      )}
                    </For>
                  </tbody>
                </table>
              </div>
            </section>
          </>
        )}
      </Show>
    </div>
  );
}
