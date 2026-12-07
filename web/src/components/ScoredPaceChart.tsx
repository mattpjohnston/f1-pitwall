import * as stylex from "@stylexjs/stylex";
import { createMemo, For } from "solid-js";
import { tokens } from "../styles/tokens.stylex";
import type { ScoredExAnteLapPoint } from "../types";

export interface ScoredPaceChartProps {
  points: ScoredExAnteLapPoint[];
  decisionLap: number;
  circuit: string;
}

const styles = stylex.create({
  svgWrap: {
    width: "100%",
    overflowX: "auto",
  },
  svg: {
    width: "100%",
    minWidth: "460px",
    height: "240px",
    display: "block",
  },
  legend: {
    marginTop: "6px",
    fontSize: "12px",
    color: tokens.textMuted,
  },
});

export function ScoredPaceChart(props: ScoredPaceChartProps) {
  const geom = createMemo(() => {
    const pts = props.points;
    const W = 720;
    const H = 220;
    const padL = 52;
    const padR = 16;
    const padT = 18;
    const padB = 30;
    if (pts.length === 0) {
      return {
        W,
        H,
        padL,
        padR,
        padT,
        padB,
        bandPath: "",
        m1Path: "",
        hybPath: "",
        dots: [] as {
          x: number;
          y: number;
          inside: boolean;
          lap: number;
          act: number;
        }[],
        decisionX: null as number | null,
        yTicks: [] as { y: number; label: string }[],
      };
    }

    const laps = pts.map((p) => p.target_lap);
    const minL = Math.min(...laps);
    const maxL = Math.max(...laps);
    const allY = pts.flatMap((p) => [
      p.actual_lap_s,
      p.hybrid_pred_s,
      p.aci_lo80_s,
      p.aci_hi80_s,
    ]);
    const minY = Math.min(...allY) - 0.35;
    const maxY = Math.max(...allY) + 0.35;

    const xOf = (lap: number) =>
      padL + ((lap - minL) / Math.max(1, maxL - minL)) * (W - padL - padR);
    const yOf = (val: number) =>
      padT + ((maxY - val) / Math.max(1e-6, maxY - minY)) * (H - padT - padB);

    const topPts = pts.map(
      (p) => `${xOf(p.target_lap).toFixed(1)},${yOf(p.aci_hi80_s).toFixed(1)}`,
    );
    const botPts = [...pts]
      .reverse()
      .map(
        (p) =>
          `${xOf(p.target_lap).toFixed(1)},${yOf(p.aci_lo80_s).toFixed(1)}`,
      );
    const bandPath = `M ${topPts.join(" L ")} L ${botPts.join(" L ")} Z`;

    const m1Path = `M ${pts
      .map(
        (p) => `${xOf(p.target_lap).toFixed(1)},${yOf(p.m1_pred_s).toFixed(1)}`,
      )
      .join(" L ")}`;
    const hybPath = `M ${pts
      .map(
        (p) =>
          `${xOf(p.target_lap).toFixed(1)},${yOf(p.hybrid_pred_s).toFixed(1)}`,
      )
      .join(" L ")}`;

    const dots = pts.map((p) => ({
      x: xOf(p.target_lap),
      y: yOf(p.actual_lap_s),
      inside: p.inside_80,
      lap: p.target_lap,
      act: p.actual_lap_s,
    }));

    const decisionX =
      props.decisionLap >= minL && props.decisionLap <= maxL
        ? xOf(props.decisionLap)
        : null;

    const yTicks = [0, 0.33, 0.66, 1].map((f) => {
      const val = minY + (maxY - minY) * f;
      return { y: yOf(val), label: `${val.toFixed(1)}s` };
    });

    return {
      W,
      H,
      padL,
      padR,
      padT,
      padB,
      bandPath,
      m1Path,
      hybPath,
      dots,
      decisionX,
      yTicks,
    };
  });

  return (
    <div {...stylex.attrs(styles.svgWrap)}>
      <svg
        viewBox={`0 0 ${geom().W} ${geom().H}`}
        {...stylex.attrs(styles.svg)}
        role="img"
        aria-label={`Scored 5-lap pace forecasts on ${props.circuit}`}
      >
        <For each={geom().yTicks}>
          {(tick) => (
            <g>
              <line
                x1={geom().padL}
                x2={geom().W - geom().padR}
                y1={tick.y}
                y2={tick.y}
                stroke="rgba(148,163,184,0.16)"
                stroke-width="1"
              />
              <text
                x={geom().padL - 8}
                y={tick.y + 4}
                text-anchor="end"
                fill="currentColor"
                font-size="11"
                opacity="0.7"
              >
                {tick.label}
              </text>
            </g>
          )}
        </For>
        {geom().decisionX !== null && (
          <g>
            <line
              x1={geom().decisionX!}
              x2={geom().decisionX!}
              y1={geom().padT}
              y2={geom().H - geom().padB}
              stroke="#b91c1c"
              stroke-dasharray="4 4"
              stroke-width="1.4"
            />
            <text
              x={geom().decisionX! + 5}
              y={geom().padT + 12}
              fill="#b91c1c"
              font-size="11"
              font-weight="600"
            >
              Decision L{props.decisionLap}
            </text>
          </g>
        )}
        <path d={geom().bandPath} fill="rgba(15, 118, 110, 0.16)" />
        <path
          d={geom().m1Path}
          fill="none"
          stroke="rgba(100, 116, 139, 0.72)"
          stroke-width="1.5"
          stroke-dasharray="4 3"
        />
        <path
          d={geom().hybPath}
          fill="none"
          stroke="#0f766e"
          stroke-width="2.2"
        />
        <For each={geom().dots}>
          {(dot) => (
            <circle
              cx={dot.x}
              cy={dot.y}
              r="3.4"
              fill={dot.inside ? "currentColor" : "#b91c1c"}
              stroke="none"
            >
              <title>{`L${dot.lap}: actual ${dot.act.toFixed(2)}s`}</title>
            </circle>
          )}
        </For>
      </svg>
      <p {...stylex.attrs(styles.legend)}>
        Each point compares the actual lap time on {props.circuit} with the
        forecast locked in 5 laps earlier. The shaded band is the 80% OnlineACI
        interval, and red dots mark laps outside that band.
      </p>
    </div>
  );
}
