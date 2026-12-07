import * as stylex from "@stylexjs/stylex";
import { createEffect, createMemo, createSignal, For, onSettled, Show } from "solid-js";
import { compoundColor, compoundLetter, formatTimingGap } from "../lib/format";
import {
  fetchCaseStudyBundle,
  fetchManifestBundle,
  fetchQualifyingBundle,
  probeLiveReplayServer,
} from "../lib/raceBundles";
import { isLightTheme, toggleTheme } from "../lib/theme";
import { lightTheme, tokens } from "../styles/tokens.stylex";
import type {
  BenchmarkManifestBundle,
  CameraMode,
  CaseStudyAuditBundle,
  DryCompound,
  QualifyingIntelligenceBundle,
} from "../types";
import { FirstPrinciplesCompanion, type CompanionTopicId } from "./FirstPrinciplesCompanion";
import { LiveCopilotPanel } from "./LiveCopilotPanel";
import { LiveWasmSandbox } from "./LiveWasmSandbox";
import { NashDuelPanel } from "./NashDuelPanel";
import { PitWallTopBar, type PitWallMode } from "./PitWallTopBar";
import { QualifyingPanel } from "./QualifyingPanel";
import { ScoredPaceChart } from "./ScoredPaceChart";
import { TelemetryPanel } from "./TelemetryPanel";
import { TrackWebGPUStage } from "./TrackWebGPUStage";

const FALLBACK_CASES = [
  { slug: "2025_sakhir", label: "2025 Sakhir GP" },
  { slug: "2025_silverstone", label: "2025 Silverstone GP" },
  { slug: "2026_madring", label: "2026 Madring GP" },
  { slug: "2026_mexico_city", label: "2026 Mexico City GP" },
] as const;

const s = stylex.create({
  page: {
    minHeight: "100vh",
    backgroundColor: tokens.bgCanvas,
    color: tokens.textPrimary,
  },
  main: {
    maxWidth: "1480px",
    margin: "0 auto",
    padding: "16px 20px 72px",
    display: "flex",
    flexDirection: "column",
    gap: "16px",
    "@media (max-width: 720px)": {
      padding: "12px 12px 56px",
    },
  },
  raceSelect: {
    padding: "5px 10px",
    borderRadius: "6px",
    borderWidth: "1px",
    borderStyle: "solid",
    borderColor: tokens.borderStrong,
    backgroundColor: tokens.bgSurface,
    color: tokens.textPrimary,
    fontFamily: "var(--font-mono)",
    fontSize: "12px",
  },
  stageCard: {
    padding: "12px",
    borderRadius: "10px",
    borderWidth: "1px",
    borderStyle: "solid",
    borderColor: tokens.borderSubtle,
    backgroundColor: tokens.bgSurface,
    display: "flex",
    flexDirection: "column",
    gap: "10px",
  },
  toolbar: {
    display: "grid",
    gridTemplateColumns: "auto 1fr auto",
    alignItems: "center",
    gap: "12px",
    "@media (max-width: 860px)": {
      gridTemplateColumns: "1fr",
    },
  },
  ctrlGroup: {
    display: "flex",
    flexWrap: "wrap",
    alignItems: "center",
    gap: "6px",
  },
  btn: {
    padding: "5px 10px",
    borderRadius: "6px",
    borderWidth: "1px",
    borderStyle: "solid",
    borderColor: tokens.borderStrong,
    backgroundColor: tokens.bgPanel,
    color: tokens.textPrimary,
    fontFamily: "var(--font-mono)",
    fontSize: "11.5px",
    fontWeight: 600,
    cursor: "pointer",
  },
  btnActive: {
    borderColor: tokens.accentBlue,
    backgroundColor: tokens.wallSimBg,
    color: tokens.accentBlue,
  },
  scrubberWrap: {
    display: "flex",
    alignItems: "center",
    gap: "10px",
  },
  scrubber: {
    flex: 1,
    accentColor: "#60a5fa",
  },
  monoBadge: {
    padding: "3px 8px",
    borderRadius: "4px",
    borderWidth: "1px",
    borderStyle: "solid",
    borderColor: tokens.borderSubtle,
    backgroundColor: tokens.bgPanel,
    fontFamily: "var(--font-mono)",
    fontSize: "11.5px",
    fontWeight: 600,
    color: tokens.textPrimary,
    fontVariantNumeric: "tabular-nums",
  },
  raceGrid: {
    display: "grid",
    gridTemplateColumns: "1.15fr 1fr",
    gap: "16px",
    "@media (max-width: 1080px)": {
      gridTemplateColumns: "1fr",
    },
  },
  card: {
    padding: "16px",
    borderRadius: "10px",
    borderWidth: "1px",
    borderStyle: "solid",
    borderColor: tokens.borderSubtle,
    backgroundColor: tokens.bgSurface,
    display: "flex",
    flexDirection: "column",
    gap: "12px",
  },
  cardHead: {
    display: "flex",
    flexWrap: "wrap",
    justifyContent: "space-between",
    alignItems: "baseline",
    gap: "8px",
  },
  cardTitle: {
    margin: 0,
    fontFamily: "var(--font-display)",
    fontSize: "20px",
    fontWeight: 700,
    color: tokens.textPrimary,
  },
  cardSub: {
    margin: 0,
    fontSize: "12px",
    color: tokens.textMuted,
  },
  tableWrap: {
    overflowX: "auto",
    maxHeight: "480px",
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
    padding: "7px 8px",
    borderBottomWidth: "1px",
    borderBottomStyle: "solid",
    borderBottomColor: tokens.borderSubtle,
    textAlign: "left",
    fontSize: "10.5px",
    color: tokens.textMuted,
  },
  td: {
    padding: "6px 8px",
    borderBottomWidth: "1px",
    borderBottomStyle: "solid",
    borderBottomColor: tokens.borderSubtle,
    fontVariantNumeric: "tabular-nums",
  },
  targetRow: {
    backgroundColor: tokens.wallSimBg,
  },
  compDot: {
    display: "inline-flex",
    alignItems: "center",
    justifyContent: "center",
    width: "19px",
    height: "19px",
    borderRadius: "999px",
    fontSize: "10px",
    fontWeight: 800,
    color: "#0b1120",
  },
  gateGrid: {
    display: "grid",
    gridTemplateColumns: "repeat(auto-fit, minmax(310px, 1fr))",
    gap: "12px",
  },
  gateCard: {
    padding: "14px",
    borderRadius: "8px",
    borderWidth: "1px",
    borderStyle: "solid",
    borderColor: tokens.borderSubtle,
    backgroundColor: tokens.bgPanel,
    display: "flex",
    flexDirection: "column",
    gap: "6px",
  },
  verdictPass: {
    alignSelf: "flex-start",
    padding: "2px 7px",
    borderRadius: "4px",
    backgroundColor: "rgba(52, 211, 153, 0.16)",
    borderWidth: "1px",
    borderStyle: "solid",
    borderColor: "#34d399",
    color: "#34d399",
    fontFamily: "var(--font-mono)",
    fontSize: "10.5px",
    fontWeight: 700,
  },
  verdictReject: {
    alignSelf: "flex-start",
    padding: "2px 7px",
    borderRadius: "4px",
    backgroundColor: "rgba(248, 113, 113, 0.16)",
    borderWidth: "1px",
    borderStyle: "solid",
    borderColor: "#f87171",
    color: "#f87171",
    fontFamily: "var(--font-mono)",
    fontSize: "10.5px",
    fontWeight: 700,
  },
  verdictCond: {
    alignSelf: "flex-start",
    padding: "2px 7px",
    borderRadius: "4px",
    backgroundColor: "rgba(251, 191, 36, 0.16)",
    borderWidth: "1px",
    borderStyle: "solid",
    borderColor: "#fbbf24",
    color: "#fbbf24",
    fontFamily: "var(--font-mono)",
    fontSize: "10.5px",
    fontWeight: 700,
  },
});

export function PitWallWorkspace() {
  const [activeMode, setActiveMode] = createSignal<PitWallMode>("race");
  const [companionTopic, setCompanionTopic] = createSignal<CompanionTopicId>("signal-causality");
  const [selectedSlug, setSelectedSlug] = createSignal("2025_sakhir");
  const [qualiSlug, setQualiSlug] = createSignal("2025_sakhir");
  const [manifest, setManifest] = createSignal<BenchmarkManifestBundle | null>(null);
  const [bundle, setBundle] = createSignal<CaseStudyAuditBundle | null>(null);
  const [qualiBundle, setQualiBundle] = createSignal<QualifyingIntelligenceBundle | null>(null);
  const [liveRaceCount, setLiveRaceCount] = createSignal<number | null>(null);
  const [loadError, setLoadError] = createSignal<string | null>(null);

  const [lapNumber, setLapNumber] = createSignal(11);
  const [camMode, setCamMode] = createSignal<CameraMode>("3d");
  const [autoOrbit, setAutoOrbit] = createSignal(false);
  const [rejoinPitLap, setRejoinPitLap] = createSignal<number | null>(null);
  const [rejoinDelayS, setRejoinDelayS] = createSignal(0);
  const [telemetryCursorNorm, setTelemetryCursorNorm] = createSignal<number | null>(null);

  onSettled(() => {
    void (async () => {
      try {
        const [m, liveN, qb] = await Promise.all([
          fetchManifestBundle(),
          probeLiveReplayServer(),
          fetchQualifyingBundle("2025_sakhir").catch(() => null),
        ]);
        setManifest(m);
        setLiveRaceCount(liveN);
        if (qb) setQualiBundle(qb);
      } catch (err) {
        setLoadError(err instanceof Error ? err.message : String(err));
      }
    })();
  });

  createEffect(
    () => [selectedSlug(), manifest()] as const,
    ([slug, m]) => {
      void (async () => {
        try {
          const b = await fetchCaseStudyBundle(slug, m);
          setBundle(b);
          setLapNumber(b.decision_lap);
          setRejoinPitLap(b.regret_curve.best_pit_lap ?? b.actual_pit_lap);
          setRejoinDelayS(0);
          setLoadError(null);
          if (slug === "2025_sakhir" || slug === "2025_silverstone") {
            setQualiSlug(slug);
          }
        } catch (err) {
          setLoadError(err instanceof Error ? err.message : String(err));
        }
      })();
    },
  );

  createEffect(
    () => qualiSlug(),
    (qSlug) => {
      void (async () => {
        try {
          const qb = await fetchQualifyingBundle(qSlug);
          setQualiBundle(qb);
        } catch {
          // Non-fatal if static preview misses one qualifying bundle
        }
      })();
    },
  );

  const currentFrame = createMemo(() => {
    const b = bundle();
    if (!b || b.lap_timeline.length === 0) return null;
    const target = lapNumber();
    return (
      b.lap_timeline.find((f) => f.lap_number === target) ??
      b.lap_timeline[Math.min(b.lap_timeline.length - 1, Math.max(0, target - 1))] ??
      b.lap_timeline[0]
    );
  });

  const stageSlug = createMemo(() => {
    const m = activeMode();
    if (m === "qualifying" || m === "telemetry") return qualiSlug();
    return selectedSlug();
  });

  const stageOverlayMode = createMemo<"race" | "qualifying" | "telemetry">(() => {
    const m = activeMode();
    if (m === "qualifying") return "qualifying";
    if (m === "telemetry") return "telemetry";
    return "race";
  });

  const candidateLaps = createMemo(() => {
    const b = bundle();
    if (!b) return [13, 15, 17, 19];
    const opts = b.regret_curve.options
      .map((o) => o.candidate_pit_lap)
      .filter((x): x is number => x !== null);
    return opts.length > 0 ? opts : [b.decision_lap + 2, b.decision_lap + 4, b.decision_lap + 6];
  });

  const defaultCompound = createMemo<DryCompound>(() => {
    const b = bundle();
    const first = b?.regret_curve.options.find((o) => o.next_compound !== null)?.next_compound;
    return first ?? "HARD";
  });

  const caseChoices = createMemo(() => {
    const m = manifest();
    if (!m || m.case_studies.length === 0) return FALLBACK_CASES;
    return m.case_studies.map((c) => ({ slug: c.slug, label: `${c.year} ${c.circuit}` }));
  });

  const openCompanion = (topic: CompanionTopicId) => {
    setCompanionTopic(topic);
    setActiveMode("companion");
  };

  return (
    <div {...stylex.attrs(s.page, isLightTheme() && lightTheme)}>
      <PitWallTopBar
        activeMode={activeMode()}
        onSelectMode={(mode) => setActiveMode(mode)}
        isLightTheme={isLightTheme()}
        onToggleTheme={() => toggleTheme()}
        liveRaceCount={liveRaceCount()}
        extraControls={
          <select
            id="case-select"
            aria-label="Select Grand Prix"
            value={selectedSlug()}
            {...stylex.attrs(s.raceSelect)}
            onChange={(e) => setSelectedSlug(e.currentTarget.value)}
          >
            <For each={caseChoices()}>{(c) => <option value={c.slug}>{c.label}</option>}</For>
          </select>
        }
      />

      <main {...stylex.attrs(s.main)}>
        <Show when={loadError()}>
          <div style={{ color: "#f87171", "font-family": "var(--font-mono)", "font-size": "12px" }}>
            {loadError()}
          </div>
        </Show>

        {/* Persistent 3D Pit-Wall Circuit Telemetry Stage */}
        <Show when={activeMode() !== "companion"}>
          <section {...stylex.attrs(s.stageCard)} aria-label="3D Pit-Wall Circuit Telemetry Stage">
            <div {...stylex.attrs(s.toolbar)}>
              <div {...stylex.attrs(s.ctrlGroup)}>
                <button
                  type="button"
                  {...stylex.attrs(s.btn, camMode() === "3d" && s.btnActive)}
                  onClick={() => setCamMode("3d")}
                >
                  3D Broadcast
                </button>
                <button
                  type="button"
                  {...stylex.attrs(s.btn, camMode() === "chase" && s.btnActive)}
                  onClick={() => setCamMode("chase")}
                >
                  Chase Target
                </button>
                <button
                  type="button"
                  {...stylex.attrs(s.btn, camMode() === "top" && s.btnActive)}
                  onClick={() => setCamMode("top")}
                >
                  Track Map
                </button>
                <button
                  type="button"
                  {...stylex.attrs(s.btn, autoOrbit() && s.btnActive)}
                  onClick={() => setAutoOrbit((v) => !v)}
                >
                  {autoOrbit() ? "Orbit ON" : "Orbit OFF"}
                </button>
              </div>

              <Show when={bundle()}>
                {(b) => (
                  <div {...stylex.attrs(s.scrubberWrap)}>
                    <span {...stylex.attrs(s.monoBadge)}>
                      LAP {lapNumber()} / {b().total_laps}
                    </span>
                    <input
                      id="lap-scrubber"
                      type="range"
                      min="1"
                      max={String(b().total_laps)}
                      value={String(lapNumber())}
                      aria-label="Race lap scrubber"
                      {...stylex.attrs(s.scrubber)}
                      onInput={(e) => setLapNumber(Number(e.currentTarget.value))}
                    />
                    <button
                      type="button"
                      {...stylex.attrs(s.btn)}
                      onClick={() => setLapNumber(b().decision_lap)}
                    >
                      Decision L{b().decision_lap}
                    </button>
                  </div>
                )}
              </Show>

              <Show when={currentFrame()}>
                {(fr) => (
                  <div {...stylex.attrs(s.ctrlGroup)}>
                    <span {...stylex.attrs(s.monoBadge)}>{fr().track_status}</span>
                    <span {...stylex.attrs(s.monoBadge)}>{fr().track_temp.toFixed(1)}°C</span>
                    <span {...stylex.attrs(s.monoBadge)}>
                      SC5{" "}
                      {fr().sc_hazard_next5 !== null
                        ? `${(fr().sc_hazard_next5! * 100).toFixed(1)}%`
                        : "—"}
                    </span>
                  </div>
                )}
              </Show>
            </div>

            <TrackWebGPUStage
              trackSlug={stageSlug()}
              frame={currentFrame()}
              targetDriverNumber={bundle()?.target_driver_number ?? 81}
              camMode={camMode()}
              autoOrbit={autoOrbit()}
              rejoinPitLap={rejoinPitLap()}
              rejoinDelayS={rejoinDelayS()}
              isLightTheme={isLightTheme()}
              overlayMode={stageOverlayMode()}
              gpsSpline={
                stageSlug() === qualiBundle()?.slug ? qualiBundle()?.gps_spline : undefined
              }
              rivalBubbles={qualiBundle()?.release_window.rival_bubbles}
              miniSectors={qualiBundle()?.telemetry_comparison?.mini_sectors}
              telemetryCursorNorm={telemetryCursorNorm()}
              driverACode={qualiBundle()?.telemetry_comparison?.driver_a_code}
              driverBCode={qualiBundle()?.telemetry_comparison?.driver_b_code}
              onModeChange={(m) => setCamMode(m)}
            />
          </section>
        </Show>

        {/* Workspace 1: Race Day Strategy */}
        <Show when={activeMode() === "race"}>
          <Show when={bundle()}>
            {(b) => (
              <>
                <div {...stylex.attrs(s.raceGrid)}>
                  <section {...stylex.attrs(s.card)}>
                    <div {...stylex.attrs(s.cardHead)}>
                      <div>
                        <h1 {...stylex.attrs(s.cardTitle)}>
                          {b().year} {b().circuit} — Live causal timing tower (Lap {lapNumber()})
                        </h1>
                        <p {...stylex.attrs(s.cardSub)}>
                          Compares road order (Pos) against pit-equalized virtual order (Virt).
                          Deg/L tracks live tyre wear per lap (M1-v2 Kalman filter), PM2 estimates
                          next-lap pit odds, and ML-1 forecasts lap time 5 laps ahead with an 80%
                          uncertainty band.
                        </p>
                      </div>
                      <div {...stylex.attrs(s.ctrlGroup)}>
                        <span {...stylex.attrs(s.monoBadge)}>
                          Target: {b().target_driver_code} ({b().target_team_name})
                        </span>
                        <button
                          type="button"
                          {...stylex.attrs(s.btn)}
                          onClick={() => openCompanion("signal-causality")}
                        >
                          ? First Principles
                        </button>
                      </div>
                    </div>

                    <div
                      {...stylex.attrs(s.tableWrap)}
                      tabindex="0"
                      role="region"
                      aria-label="Live Timing Tower"
                    >
                      <table {...stylex.attrs(s.table)}>
                        <thead>
                          <tr>
                            <th {...stylex.attrs(s.th)}>Pos</th>
                            <th {...stylex.attrs(s.th)}>Virt</th>
                            <th {...stylex.attrs(s.th)}>Driver</th>
                            <th {...stylex.attrs(s.th)}>Gap</th>
                            <th {...stylex.attrs(s.th)}>Tyre</th>
                            <th {...stylex.attrs(s.th)}>Deg/L</th>
                            <th {...stylex.attrs(s.th)}>PM2 Pit%</th>
                            <th {...stylex.attrs(s.th)}>ML-1 h=5</th>
                          </tr>
                        </thead>
                        <tbody>
                          <For each={currentFrame()?.cars ?? []}>
                            {(car, idx) => {
                              const isTarget = car.driver_number === b().target_driver_number;
                              const allCars = currentFrame()?.cars ?? [];
                              return (
                                <tr {...stylex.attrs(isTarget && s.targetRow)}>
                                  <td {...stylex.attrs(s.td)}>P{car.live_position}</td>
                                  <td {...stylex.attrs(s.td)}>vP{car.pit_corrected_position}</td>
                                  <td {...stylex.attrs(s.td)}>
                                    <strong>{car.driver_code}</strong>{" "}
                                    {car.unserved_penalty_s > 0 ? (
                                      <span style={{ color: "#f87171", "font-size": "10.5px" }}>
                                        +{car.unserved_penalty_s.toFixed(0)}s
                                      </span>
                                    ) : null}
                                  </td>
                                  <td {...stylex.attrs(s.td)}>
                                    {formatTimingGap(car, idx(), allCars, "leader")}
                                  </td>
                                  <td {...stylex.attrs(s.td)}>
                                    <span
                                      {...stylex.attrs(s.compDot)}
                                      style={{ "background-color": compoundColor(car.compound) }}
                                    >
                                      {compoundLetter(car.compound)}
                                    </span>{" "}
                                    {car.tyre_age}L
                                  </td>
                                  <td {...stylex.attrs(s.td)}>
                                    {car.deg_slope_mean !== null
                                      ? `${car.deg_slope_mean >= 0 ? "+" : ""}${car.deg_slope_mean.toFixed(3)}s`
                                      : "—"}
                                  </td>
                                  <td {...stylex.attrs(s.td)}>
                                    {car.pit_next_lap_prob !== null
                                      ? `${(car.pit_next_lap_prob * 100).toFixed(1)}%`
                                      : "—"}
                                  </td>
                                  <td {...stylex.attrs(s.td)}>
                                    {car.pred_lap_h5_s !== null
                                      ? `${car.pred_lap_h5_s.toFixed(2)}±${(car.pred_lap_h5_hw80_s ?? 0).toFixed(2)}s`
                                      : "—"}
                                  </td>
                                </tr>
                              );
                            }}
                          </For>
                        </tbody>
                      </table>
                    </div>
                  </section>

                  <section {...stylex.attrs(s.card)}>
                    <div {...stylex.attrs(s.cardHead)}>
                      <div>
                        <h2 {...stylex.attrs(s.cardTitle)}>
                          Forecast vs actual pace (5 laps ahead, 80% confidence band)
                        </h2>
                        <p {...stylex.attrs(s.cardSub)}>
                          Every forecast was issued strictly 5 laps before the lap occurred for{" "}
                          {b().target_driver_code}. The OnlineACI uncertainty band widens or narrows
                          automatically when tyre wear or rain shifts, targeting 80% real coverage.
                        </p>
                      </div>
                      <button
                        type="button"
                        {...stylex.attrs(s.btn)}
                        onClick={() => openCompanion("conformal-pace")}
                      >
                        ? How ACI &amp; CQR Work
                      </button>
                    </div>
                    <ScoredPaceChart
                      points={b().scored_target_h5}
                      decisionLap={b().decision_lap}
                      circuit={b().circuit}
                    />
                  </section>
                </div>

                {/* Coupled 20-Car Monte Carlo Pit Window + Joint Strategy Sweep */}
                <LiveWasmSandbox
                  grid={b().sim_grid}
                  defaultDriverNumber={b().target_driver_number}
                  defaultCompound={defaultCompound()}
                  candidateLaps={candidateLaps()}
                  actualPitLap={b().actual_pit_lap}
                  onSelectPitLap={(lap, delay) => {
                    setRejoinPitLap(lap);
                    setRejoinDelayS(delay);
                  }}
                />

                {/* Multi-Agent Nash / Stackelberg / Teammate Split Pit-Duel Solver */}
                <NashDuelPanel grid={b().sim_grid} defaultEgoNumber={b().target_driver_number} />
              </>
            )}
          </Show>
        </Show>

        {/* Workspace 2: Saturday Qualifying Intelligence */}
        <Show when={activeMode() === "qualifying"}>
          <QualifyingPanel
            bundle={qualiBundle()}
            qualiSlug={qualiSlug()}
            onSelectQualiSlug={(slug) => setQualiSlug(slug)}
          />
        </Show>

        {/* Workspace 3: 20Hz Car Telemetry & Braking Diagnostics */}
        <Show when={activeMode() === "telemetry"}>
          <TelemetryPanel
            bundle={qualiBundle()}
            qualiSlug={qualiSlug()}
            onSelectQualiSlug={(slug) => setQualiSlug(slug)}
            cursorNorm={telemetryCursorNorm()}
            onCursorNormChange={(v) => setTelemetryCursorNorm(v)}
          />
        </Show>

        {/* Workspace 4: Full 86-Race Holdout Model Gates & Honest Rejections */}
        <Show when={activeMode() === "models"}>
          <section {...stylex.attrs(s.card)} aria-label="86-Race Out-of-Sample Model Lab">
            <div {...stylex.attrs(s.cardHead)}>
              <div>
                <h1 {...stylex.attrs(s.cardTitle)}>
                  86-race out-of-sample model benchmarks (2023–2024 train to unseen 2025 &amp; 2026)
                </h1>
                <p {...stylex.attrs(s.cardSub)}>
                  Every machine learning model is evaluated on future seasons it never trained on,
                  including the 2026 regulation reset. When a simpler statistical baseline beats ML
                  out of sample (such as Safety Cars or blocked traffic delay), the ML candidate
                  stays honestly rejected.
                </p>
              </div>
              <div {...stylex.attrs(s.ctrlGroup)}>
                <Show when={manifest()}>
                  {(m) => (
                    <span {...stylex.attrs(s.monoBadge)}>
                      {m().n_races_train} Train · {m().n_races_2025} Holdout 2025 ·{" "}
                      {m().n_races_2026} RegShift 2026 · 1,000-race sim{" "}
                      {m().sim20_1000_rollouts_median_ms}ms
                    </span>
                  )}
                </Show>
                <button
                  type="button"
                  {...stylex.attrs(s.btn)}
                  onClick={() => openCompanion("survival-cliff")}
                >
                  ? Why Models Pass or Fail
                </button>
              </div>
            </div>

            <div {...stylex.attrs(s.gateGrid)}>
              <For each={manifest()?.models ?? []}>
                {(row) => (
                  <article {...stylex.attrs(s.gateCard)}>
                    <span
                      {...stylex.attrs(
                        row.verdict === "PASSED"
                          ? s.verdictPass
                          : row.verdict === "NEGATIVE_REJECTED"
                            ? s.verdictReject
                            : s.verdictCond,
                      )}
                    >
                      {row.verdict}
                    </span>
                    <h3 style={{ margin: "2px 0 0", "font-size": "15px" }}>{row.model_id}</h3>
                    <p style={{ margin: 0, "font-size": "12px", color: "#9aa5b6" }}>{row.task}</p>
                    <div
                      style={{
                        "font-family": "var(--font-mono)",
                        "font-size": "11.5px",
                        "margin-top": "4px",
                      }}
                    >
                      <div>
                        <strong>2025:</strong> {row.split_2025}
                      </div>
                      <div>
                        <strong>2026:</strong> {row.split_2026}
                      </div>
                    </div>
                  </article>
                )}
              </For>
            </div>
          </section>
        </Show>

        {/* Workspace 5: Live WebSocket Feed & Tool-Calling AI Strategy Copilot */}
        <Show when={activeMode() === "copilot"}>
          <LiveCopilotPanel
            caseSlug={selectedSlug()}
            qualiSlug={qualiSlug()}
            bundle={bundle()}
            qualiBundle={qualiBundle()}
            manifest={manifest()}
            liveRaceCount={liveRaceCount()}
            onJumpToLap={(lap) => setLapNumber(lap)}
          />
        </Show>

        {/* Workspace 6: First-Principles DS/ML Companion & Interactive Labs */}
        <Show when={activeMode() === "companion"}>
          <FirstPrinciplesCompanion
            activeTopic={companionTopic()}
            onSelectTopic={(topic) => setCompanionTopic(topic)}
            bundle={bundle()}
            qualiBundle={qualiBundle()}
            manifest={manifest()}
          />
        </Show>
      </main>
    </div>
  );
}
