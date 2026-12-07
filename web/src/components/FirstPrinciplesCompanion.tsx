import * as stylex from "@stylexjs/stylex";
import { createEffect, createMemo, createSignal, For, Show } from "solid-js";
import {
  computeTyreCliffSurvival,
  evaluateTrafficGapWindow,
  fitSignalRegression,
  runOnlineKalman2State,
  simulateOnlineAciReplay,
  solveInteractiveNash2x2,
  type SignalPoint,
} from "../lib/companionMath";
import { tokens } from "../styles/tokens.stylex";
import type {
  BenchmarkManifestBundle,
  CaseStudyAuditBundle,
  QualifyingIntelligenceBundle,
} from "../types";

export type CompanionTopicId =
  | "signal-causality"
  | "kalman-state"
  | "conformal-pace"
  | "survival-cliff"
  | "game-theory-crn"
  | "quali-econometrics";

export interface FirstPrinciplesCompanionProps {
  activeTopic: CompanionTopicId;
  onSelectTopic: (topic: CompanionTopicId) => void;
  bundle: CaseStudyAuditBundle | null;
  qualiBundle: QualifyingIntelligenceBundle | null;
  manifest: BenchmarkManifestBundle | null;
}

interface TopicMeta {
  id: CompanionTopicId;
  number: string;
  title: string;
  modelRef: string;
  summary: string;
}

const TOPICS: readonly TopicMeta[] = [
  {
    id: "signal-causality",
    number: "01",
    title: "Causal telemetry and signal decomposition",
    modelRef: "Fuel burn, outliers, and causal filtering",
    summary: "Separate tyre wear from fuel burn, Safety Cars, and pit spikes without look-ahead.",
  },
  {
    id: "kalman-state",
    number: "02",
    title: "Online Bayesian state-space filtering",
    modelRef: "M1-v2 team-clustered Kalman filter",
    summary: "Track live pace and degradation slope lap by lap with exponential forgetting.",
  },
  {
    id: "conformal-pace",
    number: "03",
    title: "Residual boosting, OnlineACI, and CQR",
    modelRef: "ML-1 Hybrid, ML-6 CQR vs rejected ML-7 MLP",
    summary:
      "Why residual boosted trees and conformal bounds beat neural MLPs across 86 Grand Prix.",
  },
  {
    id: "survival-cliff",
    number: "04",
    title: "Discrete-time survival and hazard gates",
    modelRef: "ML-5 CLIFF-GBDT vs SCB1 Safety Car prior",
    summary:
      "Why CLIFF-GBDT passed on tyre cliffs while SCB1 classical prior beat ML-4 on Safety Cars.",
  },
  {
    id: "game-theory-crn",
    number: "05",
    title: "CRN Monte Carlo, Stackelberg, and Nash duels",
    modelRef: "Sim20 coupled strategy and game theory",
    summary: "Variance reduction with Common Random Numbers and 2-car undercut equilibrium.",
  },
  {
    id: "quali-econometrics",
    number: "06",
    title: "Fixed-effects track evolution and traffic geometry",
    modelRef: "Huber fixed effects and ring-phase gaps",
    summary:
      "Remove Q1-to-Q3 survivorship bias with within-driver Huber regression and ring-phase gaps.",
  },
];

const s = stylex.create({
  shell: {
    display: "grid",
    gridTemplateColumns: "300px 1fr",
    gap: "16px",
    alignItems: "start",
    "@media (max-width: 980px)": {
      gridTemplateColumns: "1fr",
    },
  },
  rail: {
    borderRadius: "10px",
    borderWidth: "1px",
    borderStyle: "solid",
    borderColor: tokens.borderSubtle,
    backgroundColor: tokens.bgSurface,
    padding: "12px",
    display: "flex",
    flexDirection: "column",
    gap: "6px",
  },
  railTitle: {
    margin: "2px 6px 6px",
    fontFamily: "var(--font-mono)",
    fontSize: "11px",
    fontWeight: 700,
    letterSpacing: "0.06em",
    textTransform: "uppercase",
    color: tokens.textMuted,
  },
  topicBtn: {
    width: "100%",
    padding: "10px 11px",
    borderRadius: "8px",
    borderWidth: "1px",
    borderStyle: "solid",
    borderColor: "transparent",
    backgroundColor: "transparent",
    color: tokens.textPrimary,
    textAlign: "left",
    cursor: "pointer",
    display: "flex",
    flexDirection: "column",
    gap: "3px",
  },
  topicBtnActive: {
    borderColor: tokens.accentCyan,
    backgroundColor: tokens.bgElevated,
  },
  topicNum: {
    fontFamily: "var(--font-mono)",
    fontSize: "10.5px",
    fontWeight: 700,
    color: tokens.accentCyan,
  },
  topicName: {
    fontSize: "13px",
    fontWeight: 700,
    color: tokens.textPrimary,
  },
  topicRef: {
    fontFamily: "var(--font-mono)",
    fontSize: "10.5px",
    color: tokens.textSubtle,
  },
  contentCol: {
    display: "flex",
    flexDirection: "column",
    gap: "16px",
  },
  card: {
    borderRadius: "10px",
    borderWidth: "1px",
    borderStyle: "solid",
    borderColor: tokens.borderSubtle,
    backgroundColor: tokens.bgSurface,
    padding: "18px 20px",
    display: "flex",
    flexDirection: "column",
    gap: "12px",
  },
  labCard: {
    borderRadius: "10px",
    borderWidth: "1px",
    borderStyle: "solid",
    borderColor: tokens.accentCyan,
    backgroundColor: tokens.bgSurface,
    padding: "18px 20px",
    display: "flex",
    flexDirection: "column",
    gap: "14px",
  },
  h2: {
    margin: 0,
    fontFamily: "var(--font-display)",
    fontSize: "23px",
    fontWeight: 700,
    color: tokens.textPrimary,
  },
  h3: {
    margin: 0,
    fontFamily: "var(--font-display)",
    fontSize: "18px",
    fontWeight: 700,
    color: tokens.textPrimary,
  },
  prose: {
    margin: 0,
    fontSize: "13.5px",
    lineHeight: 1.62,
    color: tokens.textPrimary,
    maxWidth: "78ch",
  },
  muted: {
    margin: 0,
    fontSize: "12.5px",
    lineHeight: 1.55,
    color: tokens.textMuted,
  },
  formulaBox: {
    padding: "11px 14px",
    borderRadius: "8px",
    borderWidth: "1px",
    borderStyle: "solid",
    borderColor: tokens.borderSubtle,
    backgroundColor: tokens.bgPanel,
    fontFamily: "var(--font-mono)",
    fontSize: "12px",
    lineHeight: 1.65,
    color: tokens.accentCyan,
    whiteSpace: "pre-wrap",
    overflowX: "auto",
  },
  controlsRow: {
    display: "flex",
    flexWrap: "wrap",
    alignItems: "center",
    gap: "14px",
  },
  controlItem: {
    display: "flex",
    flexDirection: "column",
    gap: "4px",
    fontFamily: "var(--font-mono)",
    fontSize: "11.5px",
    color: tokens.textMuted,
  },
  toggleBtn: {
    padding: "6px 11px",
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
  toggleBtnOn: {
    borderColor: tokens.accentGreen,
    backgroundColor: "rgba(52, 211, 153, 0.14)",
    color: tokens.accentGreen,
  },
  kpiRow: {
    display: "grid",
    gridTemplateColumns: "repeat(auto-fit, minmax(165px, 1fr))",
    gap: "10px",
  },
  kpiBox: {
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
    letterSpacing: "0.05em",
    color: tokens.textSubtle,
  },
  kpiVal: {
    marginTop: "3px",
    fontFamily: "var(--font-mono)",
    fontSize: "15.5px",
    fontWeight: 700,
    color: tokens.textPrimary,
  },
  noteGrid: {
    display: "grid",
    gridTemplateColumns: "repeat(auto-fit, minmax(260px, 1fr))",
    gap: "12px",
  },
  noteBox: {
    padding: "12px 14px",
    borderRadius: "8px",
    borderWidth: "1px",
    borderStyle: "solid",
    borderColor: tokens.borderSubtle,
    backgroundColor: tokens.bgPanel,
    display: "flex",
    flexDirection: "column",
    gap: "5px",
  },
  table: {
    width: "100%",
    borderCollapse: "collapse",
    fontFamily: "var(--font-mono)",
    fontSize: "12px",
  },
  th: {
    padding: "8px 10px",
    borderBottomWidth: "1px",
    borderBottomStyle: "solid",
    borderBottomColor: tokens.borderSubtle,
    textAlign: "left",
    color: tokens.textMuted,
    fontSize: "11px",
  },
  td: {
    padding: "8px 10px",
    borderBottomWidth: "1px",
    borderBottomStyle: "solid",
    borderBottomColor: tokens.borderSubtle,
    fontVariantNumeric: "tabular-nums",
  },
});

export function FirstPrinciplesCompanion(props: FirstPrinciplesCompanionProps) {
  // Lab 1 controls: Signal & Fuel Decomposition
  const [excludeAnomalies, setExcludeAnomalies] = createSignal(true);
  const [applyFuel, setApplyFuel] = createSignal(true);
  const [zThresh, setZThresh] = createSignal(3.0);

  // Lab 2 controls: Kalman State-Space
  const [obsVarR, setObsVarR] = createSignal(0.12);
  const [procQ, setProcQ] = createSignal(0.02);
  const [forgetLam, setForgetLam] = createSignal(0.95);

  // Lab 3 controls: OnlineACI Conformal Replay
  const [aciAlpha, setAciAlpha] = createSignal(0.2);
  const [aciGamma, setAciGamma] = createSignal(0.04);

  // Lab 4 controls: Discrete-Time Tyre Cliff Survival
  const [survCompound, setSurvCompound] = createSignal<"SOFT" | "MEDIUM" | "HARD">("SOFT");
  const [survTemp, setSurvTemp] = createSignal(34);
  const [survDeg, setSurvDeg] = createSignal(0.11);

  // Lab 5 controls: Interactive 2x2 Nash Undercut Game
  const [pitLossS, setPitLossS] = createSignal(22.0);
  const [undercutGainS, setUndercutGainS] = createSignal(1.5);
  const [trafficCostS, setTrafficCostS] = createSignal(0.4);

  // Lab 6 controls: Qualifying Clean-Air Gap Threshold
  const [gapThresholdS, setGapThresholdS] = createSignal(3.0);

  const currentTopicMeta = createMemo(
    () => TOPICS.find((t) => t.id === props.activeTopic) ?? TOPICS[0],
  );

  // Build real lap series from the loaded Grand Prix bundle for Lab 1 and Lab 2
  const signalPoints = createMemo<SignalPoint[]>(() => {
    const scored = props.bundle?.scored_target_h5 ?? [];
    if (scored.length >= 8) {
      return scored.map((pt, idx) => ({
        lap: pt.target_lap,
        rawLapS: pt.actual_lap_s + (idx === 5 ? 16.5 : 0),
        isAnomaly: idx === 5,
      }));
    }
    return Array.from({ length: 24 }, (_, i) => {
      const lap = i + 1;
      const isAnom = lap === 1 || lap === 14 || lap === 15;
      const base = 96.8 - 0.06 * lap + 0.085 * lap + (isAnom ? 22.0 : 0);
      return { lap, rawLapS: base, isAnomaly: isAnom };
    });
  });

  const lab1Res = createMemo(() =>
    fitSignalRegression(signalPoints(), {
      excludeAnomalies: excludeAnomalies(),
      applyFuelCorrection: applyFuel(),
      fuelRateSPerLap: 0.06,
      zThreshold: zThresh(),
    }),
  );

  const kalmanSeries = createMemo(() => {
    const scored = props.bundle?.scored_target_h5 ?? [];
    if (scored.length >= 6) {
      return scored.map((pt) => ({ lap: pt.target_lap, lapS: pt.actual_lap_s }));
    }
    return Array.from({ length: 18 }, (_, i) => ({
      lap: i + 1,
      lapS: 96.0 + 0.07 * i + (i >= 11 ? 1.15 : 0),
    }));
  });

  const lab2Res = createMemo(() =>
    runOnlineKalman2State(kalmanSeries(), {
      obsVarR: obsVarR(),
      processDriftQ: procQ(),
      forgettingLambda: forgetLam(),
    }),
  );

  const lab3Res = createMemo(() =>
    simulateOnlineAciReplay(props.bundle?.scored_target_h5 ?? [], {
      targetAlpha: aciAlpha(),
      stepGamma: aciGamma(),
    }),
  );

  const lab4Res = createMemo(() =>
    computeTyreCliffSurvival({
      compound: survCompound(),
      trackTempC: survTemp(),
      degSlopeSPerLap: survDeg(),
    }),
  );

  const lab5Res = createMemo(() =>
    solveInteractiveNash2x2({
      pitLossS: pitLossS(),
      undercutGainS: undercutGainS(),
      trafficCostS: trafficCostS(),
    }),
  );

  const lab6Res = createMemo(() =>
    evaluateTrafficGapWindow(props.qualiBundle?.release_window.slots ?? [], gapThresholdS()),
  );

  // Sync Lab 4 default degradation slope when compound toggles
  createEffect(
    () => survCompound(),
    (comp) => {
      setSurvDeg(comp === "SOFT" ? 0.11 : comp === "MEDIUM" ? 0.07 : 0.045);
    },
  );

  return (
    <div {...stylex.attrs(s.shell)} aria-label="First-Principles DS and ML Companion">
      <aside {...stylex.attrs(s.rail)} aria-label="Companion Topics">
        <div {...stylex.attrs(s.railTitle)}>First-Principles Modules</div>
        <For each={TOPICS}>
          {(topic) => (
            <button
              type="button"
              id={`companion-topic-${topic.id}`}
              aria-pressed={props.activeTopic === topic.id ? "true" : "false"}
              {...stylex.attrs(s.topicBtn, props.activeTopic === topic.id && s.topicBtnActive)}
              onClick={() => props.onSelectTopic(topic.id)}
            >
              <span {...stylex.attrs(s.topicNum)}>MODULE {topic.number}</span>
              <span {...stylex.attrs(s.topicName)}>{topic.title}</span>
              <span {...stylex.attrs(s.topicRef)}>{topic.modelRef}</span>
            </button>
          )}
        </For>
      </aside>

      <div {...stylex.attrs(s.contentCol)}>
        {/* MODULE 01: CAUSAL TELEMETRY & SIGNAL DECOMPOSITION */}
        <Show when={props.activeTopic === "signal-causality"}>
          <article {...stylex.attrs(s.card)}>
            <h1 {...stylex.attrs(s.h2)}>01. {currentTopicMeta().title}</h1>
            <p {...stylex.attrs(s.prose)}>
              Raw Formula 1 lap times mix four separate physical processes into one scalar number:
              decreasing fuel mass makes the car roughly 0.06 seconds per lap faster, tyre rubber
              wear makes it slower, Safety Cars and pit stops add 20 to 35 second spikes, and
              dirty-air wakes add nonlinear cornering delay. Fitting a trend directly to raw laps
              estimates the wrong sign for tyre wear.
            </p>
            <div {...stylex.attrs(s.formulaBox)}>
              y_clean(t) = alpha_car + beta_tyre * age(t) - 0.06 * lap(t) + wake(gap) + eps_t
              {"\n"}Causality rule: a feature computed at Lap L may read only events with finish_ts
              &lt;= finish_ts(L).
            </div>
            <div {...stylex.attrs(s.noteGrid)}>
              <div {...stylex.attrs(s.noteBox)}>
                <strong>Why strict lap_end stripping matters</strong>
                <p {...stylex.attrs(s.muted)}>
                  OpenF1 stint tables include <code>lap_end</code>, which tells you in advance when
                  a driver eventually pitted. Our Pydantic ingestion schema strips{" "}
                  <code>lap_end</code> at load time so no model can leak future pit laps into
                  current-lap predictions.
                </p>
              </div>
              <div {...stylex.attrs(s.noteBox)}>
                <strong>When classical DS beats ML</strong>
                <p {...stylex.attrs(s.muted)}>
                  Fuel burn obeys F = ma directly from physics. Fixing the known fuel mass rate
                  before fitting ML models cuts variance on cold circuits with only 10 observed
                  laps.
                </p>
              </div>
            </div>
          </article>

          <section {...stylex.attrs(s.labCard)} aria-label="Interactive Signal Decomposition Lab">
            <h2 {...stylex.attrs(s.h3)}>
              Interactive lab: isolate tyre wear from fuel burn and race anomalies
            </h2>
            <p {...stylex.attrs(s.muted)}>
              Toggle anomaly masking, fuel-load normalization, and the robust MAD outlier filter on{" "}
              {props.bundle?.year ?? 2025} {props.bundle?.circuit ?? "Sakhir"} laps. Watch the
              estimated degradation slope and R-squared respond.
            </p>

            <div {...stylex.attrs(s.controlsRow)}>
              <button
                type="button"
                id="lab1-toggle-anomalies"
                {...stylex.attrs(s.toggleBtn, excludeAnomalies() && s.toggleBtnOn)}
                onClick={() => setExcludeAnomalies((v) => !v)}
              >
                {excludeAnomalies() ? "Mask SC/Pit Spike: ON" : "Mask SC/Pit Spike: OFF"}
              </button>
              <button
                type="button"
                id="lab1-toggle-fuel"
                {...stylex.attrs(s.toggleBtn, applyFuel() && s.toggleBtnOn)}
                onClick={() => setApplyFuel((v) => !v)}
              >
                {applyFuel() ? "Fuel Burn (-0.06s/L): ON" : "Fuel Burn (-0.06s/L): OFF"}
              </button>
              <label {...stylex.attrs(s.controlItem)}>
                <span>MAD Outlier Z-Cut: {zThresh().toFixed(1)}σ</span>
                <input
                  type="range"
                  min="1.5"
                  max="6.0"
                  step="0.5"
                  value={String(zThresh())}
                  onInput={(e) => setZThresh(Number(e.currentTarget.value))}
                />
              </label>
            </div>

            <div {...stylex.attrs(s.kpiRow)}>
              <div {...stylex.attrs(s.kpiBox)}>
                <div {...stylex.attrs(s.kpiLbl)}>Estimated Slope (beta)</div>
                <div {...stylex.attrs(s.kpiVal)}>
                  {lab1Res().slopeSPerLap >= 0 ? "+" : ""}
                  {lab1Res().slopeSPerLap.toFixed(4)} s/lap
                </div>
              </div>
              <div {...stylex.attrs(s.kpiBox)}>
                <div {...stylex.attrs(s.kpiLbl)}>Linear Fit R-squared</div>
                <div {...stylex.attrs(s.kpiVal)}>{(lab1Res().rSquared * 100).toFixed(1)}%</div>
              </div>
              <div {...stylex.attrs(s.kpiBox)}>
                <div {...stylex.attrs(s.kpiLbl)}>Points Retained / Masked</div>
                <div {...stylex.attrs(s.kpiVal)}>
                  {lab1Res().usedPoints.length} / {lab1Res().excludedCount}
                </div>
              </div>
            </div>

            <svg
              viewBox="0 0 720 185"
              width="100%"
              height="185"
              role="img"
              aria-label="Signal decomposition scatter and regression"
            >
              <rect x="44" y="10" width="656" height="150" fill="rgba(15,23,42,0.45)" rx="6" />
              {(() => {
                const pts = lab1Res().usedPoints;
                if (pts.length < 2) return null;
                const minX = Math.min(...pts.map((p) => p.lap));
                const maxX = Math.max(...pts.map((p) => p.lap), minX + 1);
                const minY = Math.min(...pts.map((p) => p.y)) - 0.4;
                const maxY = Math.max(...pts.map((p) => p.y)) + 0.4;
                const sx = (x: number) => 56 + ((x - minX) / (maxX - minX)) * 632;
                const sy = (y: number) => 150 - ((y - minY) / Math.max(maxY - minY, 0.2)) * 130;
                const yStart = lab1Res().interceptS + lab1Res().slopeSPerLap * minX;
                const yEnd = lab1Res().interceptS + lab1Res().slopeSPerLap * maxX;
                return (
                  <>
                    <line
                      x1={sx(minX)}
                      y1={sy(yStart)}
                      x2={sx(maxX)}
                      y2={sy(yEnd)}
                      stroke="#2dd4bf"
                      stroke-width="2.2"
                    />
                    <For each={pts}>
                      {(pt) => (
                        <circle cx={sx(pt.lap)} cy={sy(pt.y)} r="4" fill="#60a5fa" opacity="0.9" />
                      )}
                    </For>
                  </>
                );
              })()}
              <text x="52" y="176" fill="#94a3b8" font-size="10.5" font-family="monospace">
                Blue dots = kept fuel-adjusted laps · Cyan line = OLS degradation trend
              </text>
            </svg>
          </section>
        </Show>

        {/* MODULE 02: ONLINE BAYESIAN KALMAN FILTER */}
        <Show when={props.activeTopic === "kalman-state"}>
          <article {...stylex.attrs(s.card)}>
            <h1 {...stylex.attrs(s.h2)}>02. {currentTopicMeta().title}</h1>
            <p {...stylex.attrs(s.prose)}>
              Every stint starts with only a handful of laps on a fresh compound. An Ordinary Least
              Squares fit on 3 laps explodes when a single gust of wind or backmarker shifts lap 3
              by 0.8 seconds. Our M1-v2 model maintains a 2-state Bayesian posterior over baseline
              pace and tyre degradation slope per car, initialized from team-clustered empirical
              priors and updated recursively after every clean lap.
            </p>
            <div {...stylex.attrs(s.formulaBox)}>
              Predict: x_(t|t-1) = F x_(t-1), P_(t|t-1) = (F P_(t-1) F^T) / lambda + Q{"\n"}Gain:
              K_t = P_(t|t-1) H^T (H P_(t|t-1) H^T + R)^(-1)
              {"\n"}Update: x_t = x_(t|t-1) + K_t (y_t - H x_(t|t-1))
            </div>
            <p {...stylex.attrs(s.muted)}>
              The exponential forgetting factor lambda (0.95 in production) inflates prior variance
              slightly each lap so the filter adapts automatically on cold 2026 circuits like
              Madring without discarding early-stint stability.
            </p>
          </article>

          <section {...stylex.attrs(s.labCard)} aria-label="Interactive Kalman Filter Lab">
            <h2 {...stylex.attrs(s.h3)}>
              Interactive lab: tune observation noise R, drift Q, and forgetting lambda
            </h2>
            <div {...stylex.attrs(s.controlsRow)}>
              <label {...stylex.attrs(s.controlItem)}>
                <span>Observation Noise R: {obsVarR().toFixed(2)} s²</span>
                <input
                  type="range"
                  min="0.02"
                  max="0.80"
                  step="0.02"
                  value={String(obsVarR())}
                  onInput={(e) => setObsVarR(Number(e.currentTarget.value))}
                />
              </label>
              <label {...stylex.attrs(s.controlItem)}>
                <span>Process Drift Q: {procQ().toFixed(3)}</span>
                <input
                  type="range"
                  min="0.002"
                  max="0.12"
                  step="0.002"
                  value={String(procQ())}
                  onInput={(e) => setProcQ(Number(e.currentTarget.value))}
                />
              </label>
              <label {...stylex.attrs(s.controlItem)}>
                <span>Forgetting lambda: {forgetLam().toFixed(2)}</span>
                <input
                  type="range"
                  min="0.80"
                  max="1.00"
                  step="0.01"
                  value={String(forgetLam())}
                  onInput={(e) => setForgetLam(Number(e.currentTarget.value))}
                />
              </label>
            </div>

            <Show when={lab2Res().length > 0}>
              {(() => {
                const steps = lab2Res();
                const last = steps[steps.length - 1];
                const rmse = Math.sqrt(
                  steps.reduce((acc, st) => acc + st.innovationS * st.innovationS, 0) /
                    steps.length,
                );
                const minX = steps[0].lap;
                const maxX = Math.max(steps[steps.length - 1].lap, minX + 1);
                const allY = steps.flatMap((st) => [
                  st.observedS,
                  st.posteriorPaceS - st.bandHalfWidthS,
                  st.posteriorPaceS + st.bandHalfWidthS,
                ]);
                const minY = Math.min(...allY) - 0.2;
                const maxY = Math.max(...allY) + 0.2;
                const sx = (x: number) => 50 + ((x - minX) / (maxX - minX)) * 640;
                const sy = (y: number) => 155 - ((y - minY) / Math.max(maxY - minY, 0.2)) * 135;
                const linePts = steps
                  .map((st) => `${sx(st.lap).toFixed(1)},${sy(st.posteriorPaceS).toFixed(1)}`)
                  .join(" ");
                return (
                  <>
                    <div {...stylex.attrs(s.kpiRow)}>
                      <div {...stylex.attrs(s.kpiBox)}>
                        <div {...stylex.attrs(s.kpiLbl)}>1-Step Innovation RMSE</div>
                        <div {...stylex.attrs(s.kpiVal)}>{rmse.toFixed(3)} s</div>
                      </div>
                      <div {...stylex.attrs(s.kpiBox)}>
                        <div {...stylex.attrs(s.kpiLbl)}>Latest Posterior Slope</div>
                        <div {...stylex.attrs(s.kpiVal)}>
                          {last.posteriorSlopeS >= 0 ? "+" : ""}
                          {last.posteriorSlopeS.toFixed(3)} s/lap
                        </div>
                      </div>
                      <div {...stylex.attrs(s.kpiBox)}>
                        <div {...stylex.attrs(s.kpiLbl)}>80% Posterior Band Half-Width</div>
                        <div {...stylex.attrs(s.kpiVal)}>±{last.bandHalfWidthS.toFixed(2)} s</div>
                      </div>
                    </div>

                    <svg
                      viewBox="0 0 720 185"
                      width="100%"
                      height="185"
                      role="img"
                      aria-label="Online Kalman filter track"
                    >
                      <rect
                        x="44"
                        y="10"
                        width="656"
                        height="150"
                        fill="rgba(15,23,42,0.45)"
                        rx="6"
                      />
                      <polyline fill="none" stroke="#34d399" stroke-width="2.2" points={linePts} />
                      <For each={steps}>
                        {(st) => (
                          <circle
                            cx={sx(st.lap)}
                            cy={sy(st.observedS)}
                            r="3.4"
                            fill="#f8fafc"
                            opacity="0.85"
                          />
                        )}
                      </For>
                      <text x="52" y="176" fill="#94a3b8" font-size="10.5" font-family="monospace">
                        White dots = actual lap times · Green curve = recursive Kalman posterior
                        pace
                      </text>
                    </svg>
                  </>
                );
              })()}
            </Show>
          </section>
        </Show>

        {/* MODULE 03: HYBRID RESIDUAL GBDT, ONLINE ACI & CQR */}
        <Show when={props.activeTopic === "conformal-pace"}>
          <article {...stylex.attrs(s.card)}>
            <h1 {...stylex.attrs(s.h2)}>03. {currentTopicMeta().title}</h1>
            <p {...stylex.attrs(s.prose)}>
              Instead of asking a tree model or neural network to predict raw 90-second lap times
              from scratch, ML-1 predicts only the residual error left over by the M1-v2 Kalman
              filter using 24 strictly causal features (sector drifts, speed-trap delta, field clean
              residual, track temperature delta, and DRS wake). On 86 Grand Prix, residual boosted
              trees beat a 64-32 ReLU neural MLP out of sample on both 2025 (MAE 0.379s vs 0.395s)
              and 2026 (0.606s vs 0.644s), so the MLP stays rejected.
            </p>
            <div {...stylex.attrs(s.formulaBox)}>
              Point forecast: y_hat(t+h) = y_Kalman(t+h) + f_GBDT(x_t)
              {"\n"}OnlineACI: q_(t+1) = q_t + (gamma / h) * (1[y_t not in C_t] - alpha)
              {"\n"}CQR (ML-6): [q_0.10(x_t) - m_t, q_0.90(x_t) + m_t] (beat ML-1 Winkler80: 2.021s
              vs 2.191s)
            </div>
          </article>

          <section
            {...stylex.attrs(s.labCard)}
            aria-label="Interactive OnlineACI Conformal Replay Lab"
          >
            <h2 {...stylex.attrs(s.h3)}>
              Interactive lab: OnlineACI coverage vs interval sharpness on real h=5 race forecasts
            </h2>
            <div {...stylex.attrs(s.controlsRow)}>
              <label {...stylex.attrs(s.controlItem)}>
                <span>
                  Target Miscoverage alpha: {(aciAlpha() * 100).toFixed(0)}% (Target Cov{" "}
                  {((1 - aciAlpha()) * 100).toFixed(0)}%)
                </span>
                <input
                  type="range"
                  min="0.10"
                  max="0.35"
                  step="0.05"
                  value={String(aciAlpha())}
                  onInput={(e) => setAciAlpha(Number(e.currentTarget.value))}
                />
              </label>
              <label {...stylex.attrs(s.controlItem)}>
                <span>Adaptation Step gamma: {aciGamma().toFixed(2)}</span>
                <input
                  type="range"
                  min="0.00"
                  max="0.16"
                  step="0.02"
                  value={String(aciGamma())}
                  onInput={(e) => setAciGamma(Number(e.currentTarget.value))}
                />
              </label>
            </div>

            <div {...stylex.attrs(s.kpiRow)}>
              <div {...stylex.attrs(s.kpiBox)}>
                <div {...stylex.attrs(s.kpiLbl)}>Empirical Coverage</div>
                <div {...stylex.attrs(s.kpiVal)}>
                  {(lab3Res().empiricalCoverage * 100).toFixed(1)}%
                </div>
              </div>
              <div {...stylex.attrs(s.kpiBox)}>
                <div {...stylex.attrs(s.kpiLbl)}>Mean Interval Width</div>
                <div {...stylex.attrs(s.kpiVal)}>{lab3Res().meanWidthS.toFixed(2)} s</div>
              </div>
              <div {...stylex.attrs(s.kpiBox)}>
                <div {...stylex.attrs(s.kpiLbl)}>Proper Winkler Score</div>
                <div {...stylex.attrs(s.kpiVal)}>{lab3Res().meanWinklerS.toFixed(2)} s</div>
              </div>
              <div {...stylex.attrs(s.kpiBox)}>
                <div {...stylex.attrs(s.kpiLbl)}>Final Multiplier q_T</div>
                <div {...stylex.attrs(s.kpiVal)}>{lab3Res().finalQ.toFixed(2)}x</div>
              </div>
            </div>
          </section>
        </Show>

        {/* MODULE 04: DISCRETE-TIME SURVIVAL & COMPETING RISKS */}
        <Show when={props.activeTopic === "survival-cliff"}>
          <article {...stylex.attrs(s.card)}>
            <h1 {...stylex.attrs(s.h2)}>04. {currentTopicMeta().title}</h1>
            <p {...stylex.attrs(s.prose)}>
              Both tyre cliffs and Safety Cars are right-censored time-to-event problems: if a
              driver pits on Lap 16, we know the tyre survived to Lap 16 without hitting a cliff,
              not when it would have failed on Lap 22. Discrete-time survival solves this by
              constructing a person-lap risk set of active stints and modeling the conditional
              hazard h(t | x) of failure in the next window.
            </p>
            <div {...stylex.attrs(s.formulaBox)}>
              Discrete hazard: h(t | x) = P(T in [t+1, t+3] | T &gt; t, x_t)
              {"\n"}Survival function: S(t) = Product_(u=1..t) (1 - h(u | x_u))
            </div>
            <div {...stylex.attrs(s.noteGrid)}>
              <div {...stylex.attrs(s.noteBox)}>
                <strong>Promoted ML: CLIFF-GBDT (ML-5)</strong>
                <p {...stylex.attrs(s.muted)}>
                  Tyre thermal degradation leaves measurable early signatures in sector 2/3 drift
                  and M1 residuals. CLIFF-GBDT beat logistic survival DS0 on 2025 (PR-AUC 0.537 vs
                  0.491) and 2026 (0.562 vs 0.522).
                </p>
              </div>
              <div {...stylex.attrs(s.noteBox)}>
                <strong>Rejected ML: Safety Car GBDT (ML-4)</strong>
                <p {...stylex.attrs(s.muted)}>
                  Wall crashes and mechanical failures are low-frequency random shocks. GBDT overfit
                  training noise and lost to the regularized circuit prior SCB1 on both 2025 and
                  2026 LogLoss, so SCB1 stays in production.
                </p>
              </div>
            </div>
          </article>

          <section {...stylex.attrs(s.labCard)} aria-label="Interactive Tyre Cliff Survival Lab">
            <h2 {...stylex.attrs(s.h3)}>
              Interactive lab: discrete-time survival curve S(t) for tyre cliff onset
            </h2>
            <div {...stylex.attrs(s.controlsRow)}>
              <For each={["SOFT", "MEDIUM", "HARD"] as const}>
                {(c) => (
                  <button
                    type="button"
                    {...stylex.attrs(s.toggleBtn, survCompound() === c && s.toggleBtnOn)}
                    onClick={() => setSurvCompound(c)}
                  >
                    {c}
                  </button>
                )}
              </For>
              <label {...stylex.attrs(s.controlItem)}>
                <span>Track Temp: {survTemp()}°C</span>
                <input
                  type="range"
                  min="22"
                  max="50"
                  step="1"
                  value={String(survTemp())}
                  onInput={(e) => setSurvTemp(Number(e.currentTarget.value))}
                />
              </label>
              <label {...stylex.attrs(s.controlItem)}>
                <span>Observed Deg Slope: +{survDeg().toFixed(3)} s/L</span>
                <input
                  type="range"
                  min="0.02"
                  max="0.18"
                  step="0.005"
                  value={String(survDeg())}
                  onInput={(e) => setSurvDeg(Number(e.currentTarget.value))}
                />
              </label>
            </div>

            <div {...stylex.attrs(s.kpiRow)}>
              <div {...stylex.attrs(s.kpiBox)}>
                <div {...stylex.attrs(s.kpiLbl)}>Median Survival Lap (S = 50%)</div>
                <div {...stylex.attrs(s.kpiVal)}>Lap {lab4Res().medianCliffLap}</div>
              </div>
              <div {...stylex.attrs(s.kpiBox)}>
                <div {...stylex.attrs(s.kpiLbl)}>Cumulative Cliff Risk by Lap 20</div>
                <div {...stylex.attrs(s.kpiVal)}>
                  {(lab4Res().probCliffByLap20 * 100).toFixed(1)}%
                </div>
              </div>
            </div>

            <svg
              viewBox="0 0 720 175"
              width="100%"
              height="175"
              role="img"
              aria-label="Tyre cliff survival curve"
            >
              <rect x="44" y="10" width="656" height="140" fill="rgba(15,23,42,0.45)" rx="6" />
              <line x1="44" y1="80" x2="700" y2="80" stroke="#475569" stroke-dasharray="4 4" />
              <polyline
                fill="none"
                stroke="#34d399"
                stroke-width="2.4"
                points={lab4Res()
                  .points.map((pt) => {
                    const x = 44 + ((pt.stintLap - 1) / 35) * 656;
                    const y = 150 - pt.survivalProb * 140;
                    return `${x.toFixed(1)},${y.toFixed(1)}`;
                  })
                  .join(" ")}
              />
              <polyline
                fill="none"
                stroke="#f87171"
                stroke-width="1.8"
                stroke-dasharray="4 2"
                points={lab4Res()
                  .points.map((pt) => {
                    const x = 44 + ((pt.stintLap - 1) / 35) * 656;
                    const y = 150 - pt.hazardProb * 140;
                    return `${x.toFixed(1)},${y.toFixed(1)}`;
                  })
                  .join(" ")}
              />
              <text x="52" y="167" fill="#94a3b8" font-size="10.5" font-family="monospace">
                Green solid = survival S(t) (no cliff yet) · Red dashed = per-lap hazard h(t) · Grey
                line = 50% median
              </text>
            </svg>
          </section>
        </Show>

        {/* MODULE 05: CRN MONTE CARLO & GAME THEORY */}
        <Show when={props.activeTopic === "game-theory-crn"}>
          <article {...stylex.attrs(s.card)}>
            <h1 {...stylex.attrs(s.h2)}>05. {currentTopicMeta().title}</h1>
            <p {...stylex.attrs(s.prose)}>
              Evaluating candidate pit Lap 13 against Lap 15 with independent random draws requires
              thousands of extra simulations because random Safety Car timing swamps the 0.4-second
              undercut difference. Our 20-car strategy engine draws one shared ChaCha8 random stream
              (Common Random Numbers) across every candidate strategy so the variance of the
              difference collapses by 2 Cov(X, Y).
            </p>
            <div {...stylex.attrs(s.formulaBox)}>
              CRN Variance: Var(U(L13) - U(L15)) = Var(U_13) + Var(U_15) - 2 Cov(U_13, U_15)
              {"\n"}Stackelberg: i* = argmax_i U_ego(i, argmax_j U_rival(i, j))
              {"\n"}Regret Match: p_(t+1)(a) = R_t^+(a) / Sum_b R_t^+(b) -&gt; Mixed Nash
              Equilibrium
            </div>
          </article>

          <section {...stylex.attrs(s.labCard)} aria-label="Interactive 2x2 Nash Undercut Lab">
            <h2 {...stylex.attrs(s.h3)}>
              Interactive lab: 2x2 undercut and cover game between P1 and P2
            </h2>
            <div {...stylex.attrs(s.controlsRow)}>
              <label {...stylex.attrs(s.controlItem)}>
                <span>Pit Lane Loss: {pitLossS().toFixed(1)}s</span>
                <input
                  type="range"
                  min="18"
                  max="26"
                  step="0.5"
                  value={String(pitLossS())}
                  onInput={(e) => setPitLossS(Number(e.currentTarget.value))}
                />
              </label>
              <label {...stylex.attrs(s.controlItem)}>
                <span>Fresh Tyre Undercut Gain: +{undercutGainS().toFixed(1)}s/L</span>
                <input
                  type="range"
                  min="0.4"
                  max="2.5"
                  step="0.1"
                  value={String(undercutGainS())}
                  onInput={(e) => setUndercutGainS(Number(e.currentTarget.value))}
                />
              </label>
              <label {...stylex.attrs(s.controlItem)}>
                <span>Midfield Rejoin Traffic Cost: {trafficCostS().toFixed(1)}s</span>
                <input
                  type="range"
                  min="0.0"
                  max="1.8"
                  step="0.1"
                  value={String(trafficCostS())}
                  onInput={(e) => setTrafficCostS(Number(e.currentTarget.value))}
                />
              </label>
            </div>

            <div {...stylex.attrs(s.kpiRow)}>
              <div {...stylex.attrs(s.kpiBox)}>
                <div {...stylex.attrs(s.kpiLbl)}>Equilibrium Type</div>
                <div {...stylex.attrs(s.kpiVal)}>{lab5Res().equilibriumType}</div>
              </div>
              <div {...stylex.attrs(s.kpiBox)}>
                <div {...stylex.attrs(s.kpiLbl)}>Nash Box-Early Probability</div>
                <div {...stylex.attrs(s.kpiVal)}>
                  P1 {(lab5Res().nashP1BoxProb * 100).toFixed(0)}% · P2{" "}
                  {(lab5Res().nashP2BoxProb * 100).toFixed(0)}%
                </div>
              </div>
              <div {...stylex.attrs(s.kpiBox)}>
                <div {...stylex.attrs(s.kpiLbl)}>Stackelberg Sequential Call</div>
                <div {...stylex.attrs(s.kpiVal)}>
                  P1 {lab5Res().stackelbergP1Action} → P2 {lab5Res().stackelbergP2Response}
                </div>
              </div>
            </div>

            <table {...stylex.attrs(s.table)}>
              <thead>
                <tr>
                  <th {...stylex.attrs(s.th)}>P1 \ P2 (Expected Pts)</th>
                  <th {...stylex.attrs(s.th)}>P2 Box Early (Undercut)</th>
                  <th {...stylex.attrs(s.th)}>P2 Stay Out (Overcut)</th>
                </tr>
              </thead>
              <tbody>
                <tr>
                  <th {...stylex.attrs(s.th)}>P1 Box Early (Cover)</th>
                  <td {...stylex.attrs(s.td)}>
                    {lab5Res().p1Payoffs[0][0].toFixed(2)} / {lab5Res().p2Payoffs[0][0].toFixed(2)}
                  </td>
                  <td {...stylex.attrs(s.td)}>
                    {lab5Res().p1Payoffs[0][1].toFixed(2)} / {lab5Res().p2Payoffs[0][1].toFixed(2)}
                  </td>
                </tr>
                <tr>
                  <th {...stylex.attrs(s.th)}>P1 Stay Out</th>
                  <td {...stylex.attrs(s.td)}>
                    {lab5Res().p1Payoffs[1][0].toFixed(2)} / {lab5Res().p2Payoffs[1][0].toFixed(2)}
                  </td>
                  <td {...stylex.attrs(s.td)}>
                    {lab5Res().p1Payoffs[1][1].toFixed(2)} / {lab5Res().p2Payoffs[1][1].toFixed(2)}
                  </td>
                </tr>
              </tbody>
            </table>
            <p {...stylex.attrs(s.muted)}>{lab5Res().explanation}</p>
          </section>
        </Show>

        {/* MODULE 06: QUALIFYING ECONOMETRICS & TRAFFIC GEOMETRY */}
        <Show when={props.activeTopic === "quali-econometrics"}>
          <article {...stylex.attrs(s.card)}>
            <h1 {...stylex.attrs(s.h2)}>06. {currentTopicMeta().title}</h1>
            <p {...stylex.attrs(s.prose)}>
              Comparing average lap times across Q1, Q2, and Q3 overstates track grip evolution
              because the slowest five cars are eliminated after Q1 and the next five after Q2. That
              is classic survivorship bias. Taking first differences within each driver on 103%
              clean push laps cancels car-speed fixed effects cleanly, leaving pure rubbering-in
              grip.
            </p>
            <div {...stylex.attrs(s.formulaBox)}>
              Within-driver differencing: y_(i,t2) - y_(i,t1) = beta_evo * (t2 - t1) + (eps_2 -
              eps_1)
              {"\n"}Ring-phase gap ahead: gap_ahead(t) = ((phi_rival(t) - phi_ego(t)) mod 1) * T_ref
            </div>
            <Show when={props.qualiBundle}>
              {(qb) => (
                <p {...stylex.attrs(s.muted)}>
                  On real {qb().year} {qb().circuit} Qualifying data, Huber fixed-effects regression
                  estimates {qb().track_evolution.slope_s_per_min.toFixed(4)} s/min and cuts unseen
                  Q3 holdout RMSE from {qb().track_evolution.naive_zero_evo_q3_rmse_s.toFixed(3)}s
                  down to {qb().track_evolution.holdout_q3_rmse_s.toFixed(3)}s.
                </p>
              )}
            </Show>
          </article>

          <section
            {...stylex.attrs(s.labCard)}
            aria-label="Interactive Qualifying Release Window Lab"
          >
            <h2 {...stylex.attrs(s.h3)}>
              Interactive lab: clean-air gap constraint vs available Q3 release windows
            </h2>
            <div {...stylex.attrs(s.controlsRow)}>
              <label {...stylex.attrs(s.controlItem)}>
                <span>Required Minimum Clean-Air Gap: {gapThresholdS().toFixed(1)}s</span>
                <input
                  type="range"
                  min="1.5"
                  max="6.0"
                  step="0.25"
                  value={String(gapThresholdS())}
                  onInput={(e) => setGapThresholdS(Number(e.currentTarget.value))}
                />
              </label>
            </div>

            <div {...stylex.attrs(s.kpiRow)}>
              <div {...stylex.attrs(s.kpiBox)}>
                <div {...stylex.attrs(s.kpiLbl)}>Feasible Release Slots</div>
                <div {...stylex.attrs(s.kpiVal)}>
                  {lab6Res().cleanSlotCount} / {lab6Res().totalSlots}
                </div>
              </div>
              <div {...stylex.attrs(s.kpiBox)}>
                <div {...stylex.attrs(s.kpiLbl)}>Best Feasible Release</div>
                <div {...stylex.attrs(s.kpiVal)}>
                  {lab6Res().bestSlotOffsetS !== null
                    ? `+${lab6Res().bestSlotOffsetS}s`
                    : "NO CLEAN WINDOW"}
                </div>
              </div>
              <div {...stylex.attrs(s.kpiBox)}>
                <div {...stylex.attrs(s.kpiLbl)}>Net Expected Lap Delta</div>
                <div {...stylex.attrs(s.kpiVal)}>
                  {lab6Res().bestNetDeltaS !== null
                    ? `${lab6Res().bestNetDeltaS! >= 0 ? "+" : ""}${lab6Res().bestNetDeltaS!.toFixed(3)}s`
                    : "Blocked"}
                </div>
              </div>
            </div>
          </section>
        </Show>
      </div>
    </div>
  );
}
