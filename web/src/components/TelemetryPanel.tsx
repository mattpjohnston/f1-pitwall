import * as stylex from "@stylexjs/stylex";
import { createMemo, For, Show } from "solid-js";
import { tokens } from "../styles/tokens.stylex";
import type {
  QualifyingIntelligenceBundle,
  TelemetryComparisonReport,
} from "../types";

export interface TelemetryPanelProps {
  bundle: QualifyingIntelligenceBundle | null;
  qualiSlug: string;
  onSelectQualiSlug: (slug: string) => void;
  cursorNorm: number | null;
  onCursorNormChange: (sNorm: number | null) => void;
}

const s = stylex.create({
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
    borderColor: tokens.accentGreen,
    color: tokens.textPrimary,
    backgroundColor: tokens.bgElevated,
  },
  kpiStrip: {
    display: "grid",
    gridTemplateColumns: "repeat(auto-fit, minmax(175px, 1fr))",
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
    fontSize: "15.5px",
    fontWeight: 700,
    color: tokens.textPrimary,
  },
  miniStrip: {
    display: "grid",
    gridTemplateColumns: "repeat(24, minmax(0, 1fr))",
    gap: "3px",
  },
  miniCell: {
    height: "24px",
    borderRadius: "3px",
    borderWidth: 0,
    cursor: "pointer",
    fontFamily: "var(--font-mono)",
    fontSize: "9.5px",
    fontWeight: 700,
    color: "#0b1120",
  },
  tableWrap: {
    overflowX: "auto",
  },
  table: {
    width: "100%",
    borderCollapse: "collapse",
    fontFamily: "var(--font-mono)",
    fontSize: "12px",
  },
  th: {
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
});

function polylineFor(
  tc: TelemetryComparisonReport,
  pick: (pt: TelemetryComparisonReport["samples"][number]) => number,
  minV: number,
  maxV: number,
  topY: number,
  height: number,
): string {
  const span = Math.max(maxV - minV, 1e-4);
  return tc.samples
    .map((pt) => {
      const x = 44 + pt.s_norm * 820;
      const y = topY + ((maxV - pick(pt)) / span) * height;
      return `${x.toFixed(1)},${y.toFixed(1)}`;
    })
    .join(" ");
}

export function TelemetryPanel(props: TelemetryPanelProps) {
  const tc = createMemo(() => props.bundle?.telemetry_comparison ?? null);

  const cursorSample = createMemo(() => {
    const cmp = tc();
    const sNorm = props.cursorNorm;
    if (!cmp || sNorm === null) return null;
    const idx = Math.max(
      0,
      Math.min(
        cmp.samples.length - 1,
        Math.round(sNorm * (cmp.samples.length - 1)),
      ),
    );
    return cmp.samples[idx] ?? null;
  });

  return (
    <div style={{ display: "flex", "flex-direction": "column", gap: "16px" }}>
      <div {...stylex.attrs(s.head)}>
        <div>
          <h2 {...stylex.attrs(s.title)}>
            20Hz car telemetry and corner braking diagnostics
          </h2>
          <p {...stylex.attrs(s.sub)}>
            This trace aligns the top two qualifying laps by distance around the
            circuit. It compares braking distance, minimum apex speed, throttle
            pickup, and straight-line DRS speed. Hover the chart to move the
            position marker along the 3D circuit above.
          </p>
        </div>
        <div {...stylex.attrs(s.pillRow)}>
          <button
            type="button"
            {...stylex.attrs(
              s.pill,
              props.qualiSlug === "2025_sakhir" && s.pillActive,
            )}
            onClick={() => props.onSelectQualiSlug("2025_sakhir")}
          >
            2025 Sakhir (PIA vs RUS)
          </button>
          <button
            type="button"
            {...stylex.attrs(
              s.pill,
              props.qualiSlug === "2025_silverstone" && s.pillActive,
            )}
            onClick={() => props.onSelectQualiSlug("2025_silverstone")}
          >
            2025 Silverstone (VER vs PIA)
          </button>
        </div>
      </div>

      <Show
        when={tc()}
        fallback={
          <div {...stylex.attrs(s.card)}>Loading 20Hz telemetry...</div>
        }
      >
        {(cmp) => {
          const maxDt = () =>
            Math.max(
              0.25,
              ...cmp().samples.map((pt) => Math.abs(pt.delta_t_s)),
            );
          const cursorX = () =>
            props.cursorNorm !== null ? 44 + props.cursorNorm * 820 : null;

          return (
            <>
              <div {...stylex.attrs(s.kpiStrip)}>
                <div {...stylex.attrs(s.kpi)}>
                  <div {...stylex.attrs(s.kpiLbl)}>Pole gap</div>
                  <div {...stylex.attrs(s.kpiVal)}>
                    {cmp().driver_a_code} {cmp().driver_a_lap_s.toFixed(3)}s vs{" "}
                    {cmp().driver_b_code} {cmp().driver_b_lap_s.toFixed(3)}s (
                    {cmp().lap_delta_s.toFixed(3)}s)
                  </div>
                </div>
                <div {...stylex.attrs(s.kpi)}>
                  <div {...stylex.attrs(s.kpiLbl)}>Top speed, kph</div>
                  <div {...stylex.attrs(s.kpiVal)}>
                    {cmp().driver_a_code} {cmp().top_speed_a_kph.toFixed(0)} ·{" "}
                    {cmp().driver_b_code} {cmp().top_speed_b_kph.toFixed(0)}
                  </div>
                </div>
                <div {...stylex.attrs(s.kpi)}>
                  <div {...stylex.attrs(s.kpiLbl)}>Full throttle share</div>
                  <div {...stylex.attrs(s.kpiVal)}>
                    {cmp().driver_a_code} {cmp().full_throttle_pct_a.toFixed(1)}
                    % · {cmp().driver_b_code}{" "}
                    {cmp().full_throttle_pct_b.toFixed(1)}%
                  </div>
                </div>
                <div {...stylex.attrs(s.kpi)}>
                  <div {...stylex.attrs(s.kpiLbl)}>Circuit length</div>
                  <div {...stylex.attrs(s.kpiVal)}>
                    {cmp().track_length_m.toFixed(0)} m · {cmp().corners.length}{" "}
                    braking zones
                  </div>
                </div>
              </div>

              <section {...stylex.attrs(s.card)}>
                <div {...stylex.attrs(s.head)}>
                  <h3 {...stylex.attrs(s.title)}>
                    Speed, throttle, brake, and cumulative time delta
                  </h3>
                  <span
                    style={{
                      "font-family": "var(--font-mono)",
                      "font-size": "11.5px",
                      color: "#9aa5b6",
                    }}
                  >
                    <span style={{ color: "#34d399" }}>
                      ■ {cmp().driver_a_code}
                    </span>{" "}
                    <span style={{ color: "#f87171", "margin-left": "10px" }}>
                      ■ {cmp().driver_b_code}
                    </span>{" "}
                    <span style={{ color: "#fbbf24", "margin-left": "10px" }}>
                      ■ Hover trace to scrub 3D circuit
                    </span>
                  </span>
                </div>

                <svg
                  viewBox="0 0 880 310"
                  width="100%"
                  height="310"
                  role="img"
                  aria-label="20Hz Car Telemetry Comparison"
                  onPointerMove={(e) => {
                    const rect = e.currentTarget.getBoundingClientRect();
                    const rel = (e.clientX - rect.left) / rect.width;
                    const svgX = rel * 880;
                    const sNorm = Math.max(0, Math.min(1, (svgX - 44) / 820));
                    props.onCursorNormChange(sNorm);
                  }}
                  onPointerLeave={() => props.onCursorNormChange(null)}
                >
                  {/* Panel 1: Speed 40..340 kph */}
                  <rect
                    x="44"
                    y="10"
                    width="820"
                    height="115"
                    fill="rgba(15,23,42,0.45)"
                    rx="4"
                  />
                  <text
                    x="6"
                    y="24"
                    fill="#94a3b8"
                    font-size="10"
                    font-family="monospace"
                  >
                    340
                  </text>
                  <text
                    x="6"
                    y="72"
                    fill="#94a3b8"
                    font-size="10"
                    font-family="monospace"
                  >
                    kph
                  </text>
                  <text
                    x="6"
                    y="122"
                    fill="#94a3b8"
                    font-size="10"
                    font-family="monospace"
                  >
                    60
                  </text>
                  <polyline
                    fill="none"
                    stroke="#f87171"
                    stroke-width="1.8"
                    points={polylineFor(
                      cmp(),
                      (p) => p.speed_b,
                      50,
                      345,
                      10,
                      115,
                    )}
                  />
                  <polyline
                    fill="none"
                    stroke="#34d399"
                    stroke-width="2.1"
                    points={polylineFor(
                      cmp(),
                      (p) => p.speed_a,
                      50,
                      345,
                      10,
                      115,
                    )}
                  />

                  {/* Panel 2: Throttle & Brake 0..100 */}
                  <rect
                    x="44"
                    y="136"
                    width="820"
                    height="75"
                    fill="rgba(15,23,42,0.45)"
                    rx="4"
                  />
                  <text
                    x="6"
                    y="154"
                    fill="#94a3b8"
                    font-size="10"
                    font-family="monospace"
                  >
                    THR
                  </text>
                  <text
                    x="6"
                    y="198"
                    fill="#94a3b8"
                    font-size="10"
                    font-family="monospace"
                  >
                    BRK
                  </text>
                  <polyline
                    fill="none"
                    stroke="#f87171"
                    stroke-opacity="0.7"
                    stroke-width="1.4"
                    points={polylineFor(
                      cmp(),
                      (p) => p.throttle_b,
                      0,
                      105,
                      136,
                      75,
                    )}
                  />
                  <polyline
                    fill="none"
                    stroke="#34d399"
                    stroke-width="1.7"
                    points={polylineFor(
                      cmp(),
                      (p) => p.throttle_a,
                      0,
                      105,
                      136,
                      75,
                    )}
                  />
                  <polyline
                    fill="none"
                    stroke="#fb923c"
                    stroke-dasharray="3 2"
                    stroke-width="1.5"
                    points={polylineFor(
                      cmp(),
                      (p) => p.brake_a,
                      0,
                      105,
                      136,
                      75,
                    )}
                  />

                  {/* Panel 3: Cumulative Delta-t */}
                  <rect
                    x="44"
                    y="222"
                    width="820"
                    height="72"
                    fill="rgba(15,23,42,0.45)"
                    rx="4"
                  />
                  <line
                    x1="44"
                    y1="258"
                    x2="864"
                    y2="258"
                    stroke="#475569"
                    stroke-dasharray="4 4"
                  />
                  <text
                    x="6"
                    y="261"
                    fill="#94a3b8"
                    font-size="10"
                    font-family="monospace"
                  >
                    Δt 0
                  </text>
                  <polyline
                    fill="none"
                    stroke="#60a5fa"
                    stroke-width="2.1"
                    points={polylineFor(
                      cmp(),
                      (p) => p.delta_t_s,
                      -maxDt(),
                      maxDt(),
                      222,
                      72,
                    )}
                  />

                  <Show when={cursorX() !== null}>
                    <line
                      x1={cursorX()!}
                      y1="10"
                      x2={cursorX()!}
                      y2="294"
                      stroke="#fbbf24"
                      stroke-width="1.5"
                    />
                  </Show>
                </svg>

                <Show when={cursorSample()}>
                  {(pt) => (
                    <div
                      style={{
                        "font-family": "var(--font-mono)",
                        "font-size": "12px",
                        padding: "8px 12px",
                        "border-radius": "6px",
                        background: "rgba(15, 23, 42, 0.65)",
                        color: "#f1f5f9",
                      }}
                    >
                      Dist {pt().dist_m.toFixed(0)} m (
                      {(pt().s_norm * 100).toFixed(1)}%) ·{" "}
                      <span style={{ color: "#34d399" }}>
                        {cmp().driver_a_code}: {pt().speed_a.toFixed(0)} kph G
                        {pt().gear_a} THR {pt().throttle_a.toFixed(0)}% BRK{" "}
                        {pt().brake_a.toFixed(0)}%
                      </span>{" "}
                      ·{" "}
                      <span style={{ color: "#f87171" }}>
                        {cmp().driver_b_code}: {pt().speed_b.toFixed(0)} kph G
                        {pt().gear_b} THR {pt().throttle_b.toFixed(0)}% BRK{" "}
                        {pt().brake_b.toFixed(0)}%
                      </span>{" "}
                      · Δt:{" "}
                      <strong>
                        {pt().delta_t_s >= 0 ? "+" : ""}
                        {pt().delta_t_s.toFixed(3)}s
                      </strong>
                    </div>
                  )}
                </Show>

                <div>
                  <div
                    style={{
                      "font-size": "11px",
                      color: "#9aa5b6",
                      "margin-bottom": "6px",
                    }}
                  >
                    24 FIA mini-sectors. Click a sector to move the 3D marker.
                  </div>
                  <div {...stylex.attrs(s.miniStrip)}>
                    <For each={cmp().mini_sectors}>
                      {(ms) => (
                        <button
                          type="button"
                          {...stylex.attrs(s.miniCell)}
                          style={{
                            "background-color":
                              ms.winner === "A"
                                ? "#34d399"
                                : ms.winner === "B"
                                  ? "#f87171"
                                  : "#64748b",
                          }}
                          title={`MS${ms.sector_idx}: ${ms.delta_s >= 0 ? "+" : ""}${ms.delta_s.toFixed(3)}s`}
                          onClick={() =>
                            props.onCursorNormChange(
                              0.5 * (ms.s_start + ms.s_end),
                            )
                          }
                        >
                          {ms.sector_idx}
                        </button>
                      )}
                    </For>
                  </div>
                </div>
              </section>

              <section {...stylex.attrs(s.card)}>
                <h3 {...stylex.attrs(s.title)}>
                  Corner braking and apex comparison
                </h3>
                <div
                  {...stylex.attrs(s.tableWrap)}
                  tabindex="0"
                  role="region"
                  aria-label="Corner Braking Diagnostics"
                >
                  <table {...stylex.attrs(s.table)}>
                    <thead>
                      <tr>
                        <th {...stylex.attrs(s.th)}>Zone</th>
                        <th {...stylex.attrs(s.th)}>Lap %</th>
                        <th {...stylex.attrs(s.th)}>
                          Entry ({cmp().driver_a_code}/{cmp().driver_b_code})
                        </th>
                        <th {...stylex.attrs(s.th)}>
                          Apex ({cmp().driver_a_code}/{cmp().driver_b_code})
                        </th>
                        <th {...stylex.attrs(s.th)}>Apex Δ</th>
                        <th {...stylex.attrs(s.th)}>Brake Pt Δ</th>
                        <th {...stylex.attrs(s.th)}>Zone Δt</th>
                      </tr>
                    </thead>
                    <tbody>
                      <For each={cmp().corners}>
                        {(c) => (
                          <tr
                            style={{ cursor: "pointer" }}
                            onClick={() => props.onCursorNormChange(c.s_norm)}
                          >
                            <td {...stylex.attrs(s.td)}>
                              Corner #{c.corner_index}
                            </td>
                            <td {...stylex.attrs(s.td)}>
                              {(c.s_norm * 100).toFixed(1)}%
                            </td>
                            <td {...stylex.attrs(s.td)}>
                              {c.entry_speed_a_kph.toFixed(0)} /{" "}
                              {c.entry_speed_b_kph.toFixed(0)} kph
                            </td>
                            <td {...stylex.attrs(s.td)}>
                              {c.apex_speed_a_kph.toFixed(0)} /{" "}
                              {c.apex_speed_b_kph.toFixed(0)} kph
                            </td>
                            <td
                              {...stylex.attrs(s.td)}
                              style={{
                                color:
                                  c.apex_delta_kph >= 0 ? "#34d399" : "#f87171",
                              }}
                            >
                              {c.apex_delta_kph >= 0 ? "+" : ""}
                              {c.apex_delta_kph.toFixed(1)} kph
                            </td>
                            <td {...stylex.attrs(s.td)}>
                              {c.braking_point_delta_m >= 0 ? "+" : ""}
                              {c.braking_point_delta_m.toFixed(1)} m
                            </td>
                            <td
                              {...stylex.attrs(s.td)}
                              style={{
                                color:
                                  c.corner_time_delta_s <= 0
                                    ? "#34d399"
                                    : "#f87171",
                              }}
                            >
                              {c.corner_time_delta_s >= 0 ? "+" : ""}
                              {c.corner_time_delta_s.toFixed(3)}s
                            </td>
                          </tr>
                        )}
                      </For>
                    </tbody>
                  </table>
                </div>
              </section>
            </>
          );
        }}
      </Show>
    </div>
  );
}
