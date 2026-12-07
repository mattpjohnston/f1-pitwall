import * as stylex from "@stylexjs/stylex";
import { createMemo, createSignal, For, Show } from "solid-js";
import {
  buildRaceTrace,
  predictPitExit,
  type PitRegime,
} from "../lib/pitwallWorkbench";
import { tokens } from "../styles/tokens.stylex";
import type { CaseStudyAuditBundle } from "../types";

export interface RaceTraceChartProps {
  bundle: CaseStudyAuditBundle;
  currentLap: number;
  targetDriverNumber: number;
  onSelectDriver: (dn: number) => void;
  onSelectRejoinOverlay?: (lap: number, delayS: number) => void;
}

const s = stylex.create({
  panel: {
    display: "flex",
    flexDirection: "column",
    gap: "16px",
    padding: "20px",
    borderRadius: "10px",
    borderWidth: "1px",
    borderStyle: "solid",
    borderColor: tokens.borderSubtle,
    backgroundColor: tokens.bgSurface,
  },
  headerRow: {
    display: "flex",
    flexWrap: "wrap",
    justifyContent: "space-between",
    alignItems: "flex-start",
    gap: "12px",
  },
  title: {
    margin: 0,
    fontFamily: "var(--font-display)",
    fontSize: "19px",
    fontWeight: 700,
    letterSpacing: "-0.025em",
    color: tokens.textPrimary,
  },
  subtitle: {
    margin: "4px 0 0",
    fontSize: "13px",
    color: tokens.textMuted,
    maxWidth: "66ch",
    lineHeight: 1.5,
  },
  controlsRow: {
    display: "flex",
    flexWrap: "wrap",
    alignItems: "center",
    gap: "8px",
  },
  pillBtn: {
    padding: "5px 11px",
    borderRadius: "999px",
    borderWidth: "1px",
    borderStyle: "solid",
    borderColor: tokens.borderStrong,
    backgroundColor: "transparent",
    color: tokens.textMuted,
    fontFamily: "var(--font-mono)",
    fontSize: "11px",
    fontWeight: 600,
    cursor: "pointer",
  },
  pillBtnActive: {
    backgroundColor: tokens.accentPapaya,
    borderColor: tokens.accentPapaya,
    color: "#ffffff",
  },
  driverChip: {
    padding: "4px 10px",
    borderRadius: "999px",
    borderWidth: "1px",
    borderStyle: "solid",
    borderColor: tokens.borderStrong,
    backgroundColor: tokens.bgPanel,
    color: tokens.textMuted,
    fontFamily: "var(--font-mono)",
    fontSize: "11px",
    fontWeight: 600,
    cursor: "pointer",
  },
  driverChipActive: {
    color: tokens.textPrimary,
    borderColor: tokens.accentCyan,
    backgroundColor: "rgba(0, 208, 132, 0.12)",
  },
  splitGrid: {
    display: "grid",
    gridTemplateColumns: "minmax(0, 1.55fr) minmax(290px, 1fr)",
    gap: "18px",
    "@media (max-width: 960px)": {
      gridTemplateColumns: "1fr",
    },
  },
  chartCard: {
    padding: "14px",
    borderRadius: "8px",
    borderWidth: "1px",
    borderStyle: "solid",
    borderColor: tokens.borderSubtle,
    backgroundColor: tokens.bgPanel,
    display: "flex",
    flexDirection: "column",
    gap: "10px",
  },
  svgWrap: {
    width: "100%",
    overflowX: "auto",
  },
  predictorCard: {
    padding: "16px",
    borderRadius: "8px",
    borderWidth: "1px",
    borderStyle: "solid",
    borderColor: tokens.borderSubtle,
    backgroundColor: tokens.bgPanel,
    display: "flex",
    flexDirection: "column",
    gap: "12px",
  },
  exitHeadline: {
    fontFamily: "var(--font-display)",
    fontSize: "20px",
    fontWeight: 700,
    color: tokens.textPrimary,
    fontVariantNumeric: "tabular-nums",
  },
  exitSummary: {
    fontFamily: "var(--font-mono)",
    fontSize: "12px",
    color: tokens.textMuted,
    lineHeight: 1.5,
    fontVariantNumeric: "tabular-nums",
  },
  flagRow: {
    display: "flex",
    flexWrap: "wrap",
    gap: "8px",
  },
  flagBadge: {
    padding: "3px 9px",
    borderRadius: "999px",
    fontFamily: "var(--font-mono)",
    fontSize: "10.5px",
    fontWeight: 700,
    borderWidth: "1px",
    borderStyle: "solid",
  },
  sliderRow: {
    display: "flex",
    flexDirection: "column",
    gap: "6px",
    fontFamily: "var(--font-mono)",
    fontSize: "11.5px",
    color: tokens.textMuted,
  },
  ladderTable: {
    width: "100%",
    borderCollapse: "collapse",
    fontFamily: "var(--font-mono)",
    fontSize: "11.5px",
  },
  th: {
    textAlign: "left",
    padding: "5px 6px",
    borderBottomWidth: "1px",
    borderBottomStyle: "solid",
    borderBottomColor: tokens.borderSubtle,
    color: tokens.textMuted,
    fontSize: "10px",
    textTransform: "uppercase",
  },
  td: {
    padding: "5px 6px",
    borderBottomWidth: "1px",
    borderBottomStyle: "solid",
    borderBottomColor: tokens.borderSubtle,
    fontVariantNumeric: "tabular-nums",
  },
});

export function RaceTraceChart(props: RaceTraceChartProps) {
  const [regime, setRegime] = createSignal<PitRegime>("green");
  const [futurePitLapOffset, setFuturePitLapOffset] = createSignal(0);
  const [extraDrivers, setExtraDrivers] = createSignal<number[]>([]);

  const currentCars = createMemo(() => {
    const causal = props.bundle.lap_timeline.filter(
      (f) => f.lap_number <= props.currentLap,
    );
    return causal[causal.length - 1]?.cars ?? [];
  });

  const selectedDrivers = createMemo(() => {
    const baseTop = currentCars()
      .slice(0, 6)
      .map((c) => c.driver_number);
    return Array.from(
      new Set([props.targetDriverNumber, ...extraDrivers(), ...baseTop]),
    ).slice(0, 8);
  });

  const trace = createMemo(() =>
    buildRaceTrace(
      props.bundle,
      props.currentLap,
      selectedDrivers(),
      props.targetDriverNumber,
      regime(),
    ),
  );

  const targetPitLap = createMemo(() =>
    Math.min(
      props.bundle.total_laps - 1,
      props.currentLap + futurePitLapOffset(),
    ),
  );

  const pitExit = createMemo(() =>
    predictPitExit(
      props.bundle,
      props.currentLap,
      props.targetDriverNumber,
      targetPitLap(),
      regime(),
    ),
  );

  const toggleDriver = (dn: number) => {
    if (dn === props.targetDriverNumber) return;
    setExtraDrivers((prev) =>
      prev.includes(dn) ? prev.filter((x) => x !== dn) : [...prev, dn],
    );
  };

  // SVG chart scaling
  const W = 640;
  const H = 260;
  const PAD_L = 44;
  const PAD_R = 16;
  const PAD_T = 16;
  const PAD_B = 26;

  const bounds = createMemo(() => {
    const tr = trace();
    const minL = tr.laps[0] ?? 1;
    const maxL = Math.max(
      minL + 1,
      tr.laps[tr.laps.length - 1] ?? props.currentLap,
    );
    let minY = tr.pitLossBand.bandLowOffsetS - 2;
    let maxY = 1.0;
    for (const ser of tr.series) {
      for (const pt of ser.points) {
        if (pt.yOffsetS < minY) minY = pt.yOffsetS;
        if (pt.yOffsetS > maxY) maxY = pt.yOffsetS;
      }
    }
    const spanY = Math.max(8, maxY - minY);
    return { minL, maxL, minY: minY - 1.5, maxY: maxY + 1.5, spanY: spanY + 3 };
  });

  const xPx = (lap: number) => {
    const b = bounds();
    return (
      PAD_L +
      ((lap - b.minL) / Math.max(1, b.maxL - b.minL)) * (W - PAD_L - PAD_R)
    );
  };

  const yPx = (off: number) => {
    const b = bounds();
    return (
      PAD_T +
      ((b.maxY - off) / Math.max(1, b.maxY - b.minY)) * (H - PAD_T - PAD_B)
    );
  };

  return (
    <section
      id="race-trace-workbench"
      {...stylex.attrs(s.panel)}
      aria-label="Race trace and pit-exit predictor"
    >
      <div {...stylex.attrs(s.headerRow)}>
        <div>
          <h3 {...stylex.attrs(s.title)}>Race trace & live pit-exit window</h3>
          <p {...stylex.attrs(s.subtitle)}>
            Track gap relative to the race leader up to Lap {props.currentLap}.
            The shaded band below {trace().focusDriverCode} marks the exact
            pit-exit traffic zone under Green, VSC, or Safety Car pit loss.
          </p>
        </div>

        <div
          {...stylex.attrs(s.controlsRow)}
          role="group"
          aria-label="Pit-loss regime"
        >
          {(["green", "vsc", "sc"] as const).map((mode) => (
            <button
              id={`trace-regime-${mode}`}
              type="button"
              {...stylex.attrs(s.pillBtn, regime() === mode && s.pillBtnActive)}
              onClick={() => setRegime(mode)}
            >
              {mode === "green"
                ? `Green (${trace().pitLossBand.regime === "green" ? trace().pitLossBand.pitLossS.toFixed(1) : "23"}s)`
                : mode.toUpperCase()}
            </button>
          ))}
        </div>
      </div>

      <div {...stylex.attrs(s.controlsRow)}>
        <For each={currentCars().slice(0, 12)}>
          {(car) => {
            const active = selectedDrivers().includes(car.driver_number);
            return (
              <button
                type="button"
                {...stylex.attrs(s.driverChip, active && s.driverChipActive)}
                onClick={() => {
                  toggleDriver(car.driver_number);
                  props.onSelectDriver(car.driver_number);
                }}
              >
                P{car.live_position} {car.driver_code}
              </button>
            );
          }}
        </For>
      </div>

      <div {...stylex.attrs(s.splitGrid)}>
        <div {...stylex.attrs(s.chartCard)}>
          <div {...stylex.attrs(s.svgWrap)}>
            <svg
              viewBox={`0 0 ${W} ${H}`}
              width="100%"
              height="250"
              role="img"
              aria-label="Race gap trace"
            >
              {/* Neutralization shaded bands */}
              <For each={trace().neutralizationBands}>
                {(band) => {
                  const x1 = xPx(band.startLap);
                  const x2 = Math.max(x1 + 4, xPx(band.endLap));
                  const fill =
                    band.status === "SC"
                      ? "rgba(245, 166, 35, 0.14)"
                      : "rgba(56, 189, 248, 0.12)";
                  return (
                    <rect
                      x={x1}
                      y={PAD_T}
                      width={x2 - x1}
                      height={H - PAD_T - PAD_B}
                      fill={fill}
                    />
                  );
                }}
              </For>

              {/* Pit-loss shadow band below focused car */}
              <rect
                x={PAD_L}
                y={yPx(trace().pitLossBand.bandHighOffsetS)}
                width={W - PAD_L - PAD_R}
                height={Math.max(
                  4,
                  yPx(trace().pitLossBand.bandLowOffsetS) -
                    yPx(trace().pitLossBand.bandHighOffsetS),
                )}
                fill="rgba(255, 77, 0, 0.15)"
                stroke="rgba(255, 77, 0, 0.45)"
                stroke-dasharray="4 3"
              />
              <line
                x1={PAD_L}
                x2={W - PAD_R}
                y1={yPx(trace().pitLossBand.bandCenterOffsetS)}
                y2={yPx(trace().pitLossBand.bandCenterOffsetS)}
                stroke="#ff4d00"
                stroke-width="1.2"
                stroke-dasharray="5 4"
              />

              {/* Zero reference line */}
              <line
                x1={PAD_L}
                x2={W - PAD_R}
                y1={yPx(0)}
                y2={yPx(0)}
                stroke="rgba(146, 152, 166, 0.35)"
                stroke-width="1"
              />

              {/* Driver gap traces */}
              <For each={trace().series}>
                {(ser) => {
                  const pathD = ser.points
                    .map(
                      (pt, idx) =>
                        `${idx === 0 ? "M" : "L"}${xPx(pt.lap).toFixed(1)},${yPx(pt.yOffsetS).toFixed(1)}`,
                    )
                    .join(" ");
                  const isFocus = ser.driverNumber === props.targetDriverNumber;
                  const last = ser.points[ser.points.length - 1];
                  return (
                    <g>
                      <path
                        d={pathD}
                        fill="none"
                        stroke={ser.color}
                        stroke-width={isFocus ? "2.6" : "1.5"}
                        opacity={isFocus ? "1" : "0.82"}
                      />
                      <Show when={last}>
                        {(pt) => (
                          <text
                            x={Math.min(W - 32, xPx(pt().lap) + 4)}
                            y={yPx(pt().yOffsetS) + 3}
                            fill={ser.color}
                            font-size="9.5"
                            font-family="monospace"
                          >
                            {ser.driverCode}
                          </text>
                        )}
                      </Show>
                    </g>
                  );
                }}
              </For>

              {/* Completed pit markers */}
              <For each={trace().pitMarkers}>
                {(mk) => (
                  <circle
                    cx={xPx(mk.lap)}
                    cy={yPx(mk.yOffsetS)}
                    r="4"
                    fill="#ff4d00"
                    stroke="#050507"
                    stroke-width="1.2"
                  />
                )}
              </For>

              {/* Axis captions */}
              <text
                x="6"
                y={yPx(0) + 4}
                fill="#9298a6"
                font-size="9.5"
                font-family="monospace"
              >
                Lead
              </text>
              <text
                x="6"
                y={yPx(trace().pitLossBand.bandCenterOffsetS) + 4}
                fill="#ff4d00"
                font-size="9"
                font-family="monospace"
              >
                -{trace().pitLossBand.pitLossS.toFixed(0)}s
              </text>
              <text
                x={PAD_L}
                y={H - 6}
                fill="#9298a6"
                font-size="9.5"
                font-family="monospace"
              >
                L{bounds().minL}
              </text>
              <text
                x={W - 44}
                y={H - 6}
                fill="#9298a6"
                font-size="9.5"
                font-family="monospace"
              >
                L{bounds().maxL}
              </text>
            </svg>
          </div>
        </div>

        <div id="pit-exit-predictor" {...stylex.attrs(s.predictorCard)}>
          <div {...stylex.attrs(s.exitHeadline)}>
            {pitExit().driverCode} rejoins P{pitExit().projectedPosition} on Lap{" "}
            {pitExit().targetPitLap}
          </div>
          <div {...stylex.attrs(s.exitSummary)}>{pitExit().trafficSummary}</div>

          <div {...stylex.attrs(s.flagRow)}>
            <span
              {...stylex.attrs(s.flagBadge)}
              style={{
                "border-color": pitExit().cleanAir ? "#00d084" : "#f5a623",
                color: pitExit().cleanAir ? "#00d084" : "#f5a623",
              }}
            >
              {pitExit().cleanAir
                ? "Clean air (>2.2s ahead)"
                : pitExit().inDrsTrain
                  ? "DRS train risk"
                  : "Mid-pack traffic"}
            </span>
            <Show when={pitExit().carAheadDueToPit}>
              <span
                {...stylex.attrs(s.flagBadge)}
                style={{ "border-color": "#38bdf8", color: "#38bdf8" }}
              >
                {pitExit().carAheadCode} due to pit soon
              </span>
            </Show>
          </div>

          <label {...stylex.attrs(s.sliderRow)}>
            <span>
              Candidate pit lap: Lap {targetPitLap()} (
              {futurePitLapOffset() === 0
                ? "This lap"
                : `+${futurePitLapOffset()} laps`}
              ) · Pit loss {pitExit().pitLossS.toFixed(1)}s
            </span>
            <input
              id="pit-exit-lap-slider"
              type="range"
              min="0"
              max={String(
                Math.max(
                  1,
                  Math.min(18, props.bundle.total_laps - props.currentLap - 1),
                ),
              )}
              value={String(futurePitLapOffset())}
              onInput={(e) => {
                const off = Number(e.currentTarget.value);
                setFuturePitLapOffset(off);
                props.onSelectRejoinOverlay?.(
                  props.currentLap + off,
                  pitExit().inDrsTrain ? 1.8 : 0.2,
                );
              }}
            />
          </label>

          <Show
            when={pitExit().trafficLadder.length > 0}
            fallback={
              <div {...stylex.attrs(s.exitSummary)}>
                No rivals within ±5.5s of exit window.
              </div>
            }
          >
            <table {...stylex.attrs(s.ladderTable)}>
              <thead>
                <tr>
                  <th {...stylex.attrs(s.th)}>Traffic</th>
                  <th {...stylex.attrs(s.th)}>Gap at exit</th>
                  <th {...stylex.attrs(s.th)}>Tyre</th>
                  <th {...stylex.attrs(s.th)}>Pit watch</th>
                </tr>
              </thead>
              <tbody>
                <For each={pitExit().trafficLadder}>
                  {(row) => (
                    <tr>
                      <td {...stylex.attrs(s.td)}>
                        <strong>{row.driverCode}</strong>
                      </td>
                      <td {...stylex.attrs(s.td)}>
                        {row.gapAtPitExitS >= 0
                          ? `+${row.gapAtPitExitS.toFixed(1)}s`
                          : `${row.gapAtPitExitS.toFixed(1)}s`}
                      </td>
                      <td {...stylex.attrs(s.td)}>
                        {row.compound[0]} · {row.tyreAge}L
                      </td>
                      <td {...stylex.attrs(s.td)}>
                        {row.dueToPitSoon
                          ? `Due (${Math.round(row.pitNextLapProb * 100)}%)`
                          : "Staying out"}
                      </td>
                    </tr>
                  )}
                </For>
              </tbody>
            </table>
          </Show>
        </div>
      </div>
    </section>
  );
}
