import * as stylex from "@stylexjs/stylex";
import { createEffect, createMemo, createSignal, For, Show } from "solid-js";
import {
  computeSafetyCarForecast,
  deriveCausalSCHistory,
} from "../lib/scForecast";
import { tokens } from "../styles/tokens.stylex";
import type { LapTimelineFrame, SCTimingModelBundle } from "../types";

interface SafetyCarForecastPanelProps {
  model: SCTimingModelBundle | null;
  circuit: string;
  currentLap: number;
  totalLaps: number;
  framesUpToLap: LapTimelineFrame[];
  rainfallNow: number;
}

const s = stylex.create({
  card: {
    padding: "22px 24px",
    borderRadius: "12px",
    borderWidth: "1px",
    borderStyle: "solid",
    borderColor: tokens.borderSubtle,
    backgroundColor: tokens.bgSurface,
    display: "flex",
    flexDirection: "column",
    gap: "18px",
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
    fontSize: "20px",
    fontWeight: 700,
    letterSpacing: "-0.025em",
  },
  sub: {
    margin: "5px 0 0",
    fontSize: "13.5px",
    lineHeight: 1.55,
    color: tokens.textMuted,
    maxWidth: "66ch",
  },
  controls: {
    display: "flex",
    flexWrap: "wrap",
    gap: "10px",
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
  kpiStrip: {
    display: "grid",
    gridTemplateColumns: "repeat(auto-fit, minmax(150px, 1fr))",
    gap: "14px",
    paddingTop: "14px",
    borderTopWidth: "1px",
    borderTopStyle: "solid",
    borderTopColor: tokens.borderSubtle,
  },
  kpiLbl: {
    fontFamily: "var(--font-mono)",
    fontSize: "10.5px",
    letterSpacing: "0.05em",
    textTransform: "uppercase",
    color: tokens.textMuted,
  },
  kpiVal: {
    marginTop: "4px",
    fontFamily: "var(--font-display)",
    fontSize: "22px",
    fontWeight: 700,
    fontVariantNumeric: "tabular-nums",
    color: tokens.textPrimary,
  },
  kpiAccent: {
    color: tokens.accentPapaya,
  },
  legend: {
    fontFamily: "var(--font-mono)",
    fontSize: "11px",
    color: tokens.textMuted,
  },
});

export function SafetyCarForecastPanel(props: SafetyCarForecastPanelProps) {
  const actualHistory = createMemo(() =>
    deriveCausalSCHistory(props.framesUpToLap),
  );
  const [overridePrevSc, setOverridePrevSc] = createSignal<number | null>(null);
  const [overrideSinceSc, setOverrideSinceSc] = createSignal<number | null>(
    null,
  );
  const [overrideRain, setOverrideRain] = createSignal<number | null>(null);

  createEffect(
    () => [props.circuit, props.currentLap] as const,
    () => {
      setOverridePrevSc(null);
      setOverrideSinceSc(null);
      setOverrideRain(null);
    },
  );

  const effPrevSc = createMemo(
    () => overridePrevSc() ?? actualHistory().prevScCount,
  );
  const effSinceSc = createMemo(() => {
    if (effPrevSc() === 0) return null;
    return overrideSinceSc() ?? actualHistory().lapsSinceLastSc ?? 1;
  });
  const effRain = createMemo(() => overrideRain() ?? props.rainfallNow);

  const forecast = createMemo(() => {
    const m = props.model;
    if (!m) return null;
    return computeSafetyCarForecast(m, {
      circuit: props.circuit,
      currentLap: props.currentLap,
      totalLaps: props.totalLaps,
      rainfall: effRain(),
      prevScCount: effPrevSc(),
      lapsSinceLastSc: effSinceSc(),
    });
  });

  return (
    <Show when={forecast()}>
      {(fc) => {
        const maxBar = () =>
          Math.max(0.08, ...fc().lap_profile.map((p) => p.per_lap_prob));
        const profile = () => fc().lap_profile;

        return (
          <section
            id="sc-forecast-panel"
            {...stylex.attrs(s.card)}
            aria-label="Safety Car timing and restart risk forecast"
          >
            <div {...stylex.attrs(s.head)}>
              <div>
                <h3 {...stylex.attrs(s.title)}>
                  Real-time Safety Car timing and restart clustering
                </h3>
                <p {...stylex.attrs(s.sub)}>
                  Trained on 2023 and 2024 races and verified on unseen 2025 and
                  2026 seasons. Models Lap 1 starts, circuit incident priors,
                  rainfall, and the 1-to-4 lap restart cluster right after a
                  previous Safety Car ends.
                </p>
              </div>
              <div {...stylex.attrs(s.controls)}>
                <For each={[0, 1, 2] as const}>
                  {(n) => (
                    <button
                      type="button"
                      id={`sc-prev-${n}`}
                      {...stylex.attrs(s.pill, effPrevSc() === n && s.pillOn)}
                      onClick={() => {
                        setOverridePrevSc(n);
                        if (n > 0 && overrideSinceSc() === null)
                          setOverrideSinceSc(1);
                      }}
                    >
                      {n === 0
                        ? "0 prior SCs"
                        : `${n} prior SC${n > 1 ? "s" : ""}`}
                    </button>
                  )}
                </For>
                <Show when={effPrevSc() > 0}>
                  <button
                    type="button"
                    {...stylex.attrs(s.pill, effSinceSc() === 1 && s.pillOn)}
                    onClick={() =>
                      setOverrideSinceSc(effSinceSc() === 1 ? 8 : 1)
                    }
                  >
                    {effSinceSc() === 1
                      ? "Just restarted (+1L)"
                      : "8+ laps since SC"}
                  </button>
                </Show>
                <button
                  type="button"
                  {...stylex.attrs(s.pill, effRain() > 0 && s.pillOn)}
                  onClick={() => setOverrideRain(effRain() > 0 ? 0 : 1)}
                >
                  {effRain() > 0 ? "Wet track" : "Dry track"}
                </button>
              </div>
            </div>

            <div {...stylex.attrs(s.kpiStrip)}>
              <div>
                <div {...stylex.attrs(s.kpiLbl)}>Chance of SC remaining</div>
                <div {...stylex.attrs(s.kpiVal, s.kpiAccent)}>
                  {(fc().prob_any_remaining * 100).toFixed(1)}%
                </div>
              </div>
              <div>
                <div {...stylex.attrs(s.kpiLbl)}>Next 5 laps</div>
                <div {...stylex.attrs(s.kpiVal)}>
                  {(fc().prob_next_5_laps * 100).toFixed(1)}%
                </div>
              </div>
              <div>
                <div {...stylex.attrs(s.kpiLbl)}>Peak hazard lap</div>
                <div {...stylex.attrs(s.kpiVal)}>
                  {fc().most_likely_lap !== null
                    ? `Lap ${fc().most_likely_lap}`
                    : "—"}
                </div>
              </div>
              <div>
                <div {...stylex.attrs(s.kpiLbl)}>Median next SC lap</div>
                <div {...stylex.attrs(s.kpiVal)}>
                  {fc().median_next_lap !== null
                    ? `Lap ${fc().median_next_lap}`
                    : "—"}
                </div>
              </div>
              <div>
                <div {...stylex.attrs(s.kpiLbl)}>Expected remaining SCs</div>
                <div {...stylex.attrs(s.kpiVal)}>
                  {fc().expected_remaining_sc.toFixed(2)}
                </div>
              </div>
            </div>

            <Show when={profile().length > 0}>
              <svg
                viewBox="0 0 860 190"
                width="100%"
                height="190"
                role="img"
                aria-label="Lap-by-lap Safety Car probability profile"
              >
                <rect
                  x="40"
                  y="12"
                  width="796"
                  height="142"
                  fill="rgba(255,255,255,0.03)"
                  rx="6"
                />
                <For each={profile()}>
                  {(pt, idx) => {
                    const count = Math.max(1, profile().length);
                    const slotW = 796 / count;
                    const barW = Math.max(2, slotW - 2);
                    const h = (pt.per_lap_prob / maxBar()) * 130;
                    const x = 40 + idx() * slotW + 1;
                    const y = 154 - h;
                    const isPeak = pt.lap === fc().most_likely_lap;
                    return (
                      <rect
                        x={x}
                        y={y}
                        width={barW}
                        height={Math.max(1, h)}
                        fill={isPeak ? "#ff4d00" : "rgba(255, 77, 0, 0.45)"}
                        rx="1.5"
                      >
                        <title>{`Lap ${pt.lap}: ${(pt.per_lap_prob * 100).toFixed(2)}% per-lap hazard, ${(pt.cum_prob_by_lap * 100).toFixed(1)}% cumulative`}</title>
                      </rect>
                    );
                  }}
                </For>
                <polyline
                  fill="none"
                  stroke="#00d084"
                  stroke-width="2.2"
                  points={profile()
                    .map((pt, idx) => {
                      const count = Math.max(1, profile().length);
                      const x = 40 + ((idx + 0.5) / count) * 796;
                      const y = 154 - pt.cum_prob_by_lap * 136;
                      return `${x.toFixed(1)},${y.toFixed(1)}`;
                    })
                    .join(" ")}
                />
                <text
                  x="6"
                  y="24"
                  fill="#9298a6"
                  font-size="10"
                  font-family="monospace"
                >
                  100%
                </text>
                <text
                  x="12"
                  y="154"
                  fill="#9298a6"
                  font-size="10"
                  font-family="monospace"
                >
                  0%
                </text>
                <text
                  x="42"
                  y="176"
                  fill="#9298a6"
                  font-size="10.5"
                  font-family="monospace"
                >
                  Lap {profile()[0]?.lap}
                </text>
                <text
                  x="790"
                  y="176"
                  fill="#9298a6"
                  font-size="10.5"
                  font-family="monospace"
                >
                  Lap {profile()[profile().length - 1]?.lap}
                </text>
              </svg>
            </Show>

            <div {...stylex.attrs(s.legend)}>
              Orange bars: per-lap Safety Car hazard (peaks at Lap 1 or right
              after a restart). Green curve: cumulative probability of at least
              one Safety Car by that lap.
            </div>
          </section>
        );
      }}
    </Show>
  );
}
