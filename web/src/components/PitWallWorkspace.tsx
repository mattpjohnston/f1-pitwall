import * as stylex from "@stylexjs/stylex";
import { Link } from "@tanstack/solid-router";
import { createEffect, createMemo, createSignal, For, onSettled, Show } from "solid-js";
import { compoundColor, compoundLetter, formatTimingGap } from "../lib/format";
import { buildCausalGridAtLap } from "../lib/lapGridBuilder";
import { detectUndercutThreat } from "../lib/pitwallSignals";
import {
  caseBundle,
  ensurePitWallData,
  liveStatus,
  loadCaseSlug,
  manifest,
  pitWallMode,
  qualiBundle,
  selectedCaseSlug,
  setPitWallMode,
  storeError,
} from "../lib/pitwallStore";
import { isLightTheme } from "../lib/theme";
import { lightTheme, tokens } from "../styles/tokens.stylex";
import type { CameraMode, DryCompound, IncidentScenarioId, RadioCallSummary } from "../types";
import { AppShellNav } from "./AppShellNav";
import { LiveWasmSandbox } from "./LiveWasmSandbox";
import { NashDuelPanel } from "./NashDuelPanel";
import { RaceDecisionConsole } from "./RaceDecisionConsole";
import { ScoredPaceChart } from "./ScoredPaceChart";
import { TrackWebGPUStage } from "./TrackWebGPUStage";

const FALLBACK_CASES = [
  { slug: "2025_sakhir", label: "2025 Sakhir" },
  { slug: "2025_silverstone", label: "2025 Silverstone" },
  { slug: "2026_madring", label: "2026 Madring" },
  { slug: "2026_mexico_city", label: "2026 Mexico City" },
] as const;

const s = stylex.create({
  page: {
    minHeight: "100vh",
    backgroundColor: tokens.bgCanvas,
    color: tokens.textPrimary,
  },
  // Full-viewport Pit-Wall Stage Hero with overlaid Mission Control HUD
  heroStage: {
    position: "relative",
    width: "100%",
    height: "92dvh",
    minHeight: "640px",
    overflow: "hidden",
    borderBottomWidth: "1px",
    borderBottomStyle: "solid",
    borderBottomColor: tokens.borderSubtle,
  },
  heroHeaderHud: {
    position: "absolute",
    top: "78px",
    left: "24px",
    zIndex: 10,
    display: "flex",
    flexDirection: "column",
    gap: "8px",
    pointerEvents: "none",
    "@media (max-width: 720px)": {
      top: "68px",
      left: "12px",
    },
  },
  heroTitle: {
    margin: 0,
    fontFamily: "var(--font-display)",
    fontSize: "clamp(1.7rem, 3vw, 2.55rem)",
    fontWeight: 700,
    letterSpacing: "-0.035em",
    lineHeight: 1.02,
    color: tokens.textPrimary,
  },
  heroSubRow: {
    display: "flex",
    flexWrap: "wrap",
    alignItems: "center",
    gap: "8px",
    pointerEvents: "auto",
  },
  raceSelect: {
    padding: "5px 11px",
    borderRadius: "999px",
    borderWidth: "1px",
    borderStyle: "solid",
    borderColor: tokens.borderStrong,
    backgroundColor: "rgba(11, 12, 16, 0.82)",
    backdropFilter: "blur(14px)",
    color: tokens.textPrimary,
    fontFamily: "var(--font-mono)",
    fontSize: "12px",
    fontWeight: 600,
    cursor: "pointer",
  },
  raceSelectLight: {
    backgroundColor: "rgba(255, 255, 255, 0.9)",
  },
  statusChip: {
    padding: "4px 10px",
    borderRadius: "999px",
    borderWidth: "1px",
    borderStyle: "solid",
    borderColor: tokens.borderSubtle,
    backgroundColor: "rgba(11, 12, 16, 0.72)",
    backdropFilter: "blur(12px)",
    fontFamily: "var(--font-mono)",
    fontSize: "11px",
    color: tokens.textMuted,
  },
  statusChipLight: {
    backgroundColor: "rgba(255, 255, 255, 0.85)",
  },
  // Left Floating Broadcast Timing Tower
  towerOverlay: {
    position: "absolute",
    top: "172px",
    left: "24px",
    bottom: "96px",
    width: "272px",
    zIndex: 10,
    borderRadius: "12px",
    borderWidth: "1px",
    borderStyle: "solid",
    borderColor: tokens.borderSubtle,
    backgroundColor: "rgba(8, 9, 13, 0.78)",
    backdropFilter: "blur(18px)",
    display: "flex",
    flexDirection: "column",
    overflow: "hidden",
    "@media (max-width: 1024px)": {
      display: "none",
    },
  },
  glassLight: {
    backgroundColor: "rgba(255, 255, 255, 0.86)",
  },
  towerHead: {
    padding: "10px 14px",
    borderBottomWidth: "1px",
    borderBottomStyle: "solid",
    borderBottomColor: tokens.borderSubtle,
    display: "flex",
    justifyContent: "space-between",
    alignItems: "center",
    fontFamily: "var(--font-mono)",
    fontSize: "10.5px",
    color: tokens.textMuted,
  },
  towerList: {
    flex: 1,
    overflowY: "auto",
    padding: "6px",
    display: "flex",
    flexDirection: "column",
    gap: "2px",
  },
  towerRow: {
    display: "grid",
    gridTemplateColumns: "24px 36px 22px 1fr auto",
    alignItems: "center",
    gap: "6px",
    padding: "5px 8px",
    borderRadius: "6px",
    borderWidth: 0,
    backgroundColor: "transparent",
    color: tokens.textPrimary,
    fontFamily: "var(--font-mono)",
    fontSize: "11.5px",
    cursor: "pointer",
    textAlign: "left",
  },
  towerRowTarget: {
    backgroundColor: "rgba(255, 77, 0, 0.16)",
    outlineWidth: "1px",
    outlineStyle: "solid",
    outlineColor: tokens.accentPapaya,
  },
  compDot: {
    display: "inline-flex",
    alignItems: "center",
    justifyContent: "center",
    width: "17px",
    height: "17px",
    borderRadius: "999px",
    fontSize: "9.5px",
    fontWeight: 800,
    color: "#050507",
  },
  // Right Floating Target Driver Telemetry Card
  rightHud: {
    position: "absolute",
    top: "86px",
    right: "24px",
    width: "276px",
    zIndex: 10,
    borderRadius: "12px",
    borderWidth: "1px",
    borderStyle: "solid",
    borderColor: tokens.borderSubtle,
    backgroundColor: "rgba(8, 9, 13, 0.78)",
    backdropFilter: "blur(18px)",
    padding: "14px 16px",
    display: "flex",
    flexDirection: "column",
    gap: "12px",
    "@media (max-width: 1120px)": {
      display: "none",
    },
  },
  hudDriverTitle: {
    display: "flex",
    justifyContent: "space-between",
    alignItems: "baseline",
  },
  hudBigStat: {
    fontFamily: "var(--font-display)",
    fontSize: "26px",
    fontWeight: 700,
    letterSpacing: "-0.03em",
    color: tokens.textPrimary,
    lineHeight: 1.05,
  },
  hudMetaGrid: {
    display: "grid",
    gridTemplateColumns: "1fr 1fr",
    gap: "10px",
    paddingTop: "10px",
    borderTopWidth: "1px",
    borderTopStyle: "solid",
    borderTopColor: tokens.borderSubtle,
  },
  hudLabel: {
    fontSize: "11px",
    color: tokens.textMuted,
  },
  hudVal: {
    marginTop: "2px",
    fontFamily: "var(--font-mono)",
    fontSize: "13px",
    fontWeight: 600,
    color: tokens.textPrimary,
    fontVariantNumeric: "tabular-nums",
  },
  papayaBtn: {
    width: "100%",
    padding: "9px 14px",
    borderRadius: "8px",
    borderWidth: 0,
    backgroundColor: tokens.accentPapaya,
    color: "#ffffff",
    fontFamily: "var(--font-sans)",
    fontSize: "13px",
    fontWeight: 600,
    cursor: "pointer",
    textDecoration: "none",
    textAlign: "center",
    display: "block",
  },
  ghostBtn: {
    padding: "7px 12px",
    borderRadius: "8px",
    borderWidth: "1px",
    borderStyle: "solid",
    borderColor: tokens.borderStrong,
    backgroundColor: "transparent",
    color: tokens.textPrimary,
    fontSize: "12px",
    fontWeight: 600,
    cursor: "pointer",
    textDecoration: "none",
    textAlign: "center",
  },
  // Bottom Floating Transport & Camera Control Bar
  bottomDock: {
    position: "absolute",
    left: "50%",
    bottom: "22px",
    transform: "translateX(-50%)",
    zIndex: 10,
    width: "min(860px, calc(100% - 32px))",
    padding: "10px 16px",
    borderRadius: "999px",
    borderWidth: "1px",
    borderStyle: "solid",
    borderColor: tokens.borderSubtle,
    backgroundColor: "rgba(8, 9, 13, 0.84)",
    backdropFilter: "blur(18px)",
    display: "grid",
    gridTemplateColumns: "auto 1fr auto",
    alignItems: "center",
    gap: "14px",
    "@media (max-width: 780px)": {
      borderRadius: "14px",
      gridTemplateColumns: "1fr",
      gap: "8px",
    },
  },
  dockGroup: {
    display: "flex",
    alignItems: "center",
    gap: "4px",
  },
  camBtn: {
    padding: "5px 11px",
    borderRadius: "999px",
    borderWidth: 0,
    backgroundColor: "transparent",
    color: tokens.textMuted,
    fontFamily: "var(--font-mono)",
    fontSize: "11.5px",
    fontWeight: 600,
    cursor: "pointer",
  },
  camBtnActive: {
    backgroundColor: tokens.textPrimary,
    color: tokens.bgCanvas,
  },
  scrubberRow: {
    display: "flex",
    alignItems: "center",
    gap: "10px",
  },
  // Below-the-fold Editorial Strategy Desk (Hairline bands, not SaaS card soup)
  deskWrap: {
    maxWidth: "1360px",
    margin: "0 auto",
    padding: "56px 28px 96px",
    display: "flex",
    flexDirection: "column",
    gap: "64px",
    "@media (max-width: 720px)": {
      padding: "36px 14px 72px",
      gap: "44px",
    },
  },
  bandHead: {
    display: "grid",
    gridTemplateColumns: "1fr auto",
    alignItems: "end",
    gap: "24px",
    paddingBottom: "20px",
    borderBottomWidth: "1px",
    borderBottomStyle: "solid",
    borderBottomColor: tokens.borderSubtle,
    "@media (max-width: 820px)": {
      gridTemplateColumns: "1fr",
    },
  },
  bandTitle: {
    margin: 0,
    fontFamily: "var(--font-display)",
    fontSize: "clamp(1.65rem, 2.8vw, 2.35rem)",
    fontWeight: 700,
    letterSpacing: "-0.03em",
    lineHeight: 1.08,
    color: tokens.textPrimary,
  },
  bandLead: {
    margin: "10px 0 0",
    fontSize: "15.5px",
    lineHeight: 1.65,
    color: tokens.textMuted,
    maxWidth: "66ch",
  },
  editorialLink: {
    padding: "9px 16px",
    borderRadius: "999px",
    borderWidth: "1px",
    borderStyle: "solid",
    borderColor: tokens.borderStrong,
    color: tokens.textPrimary,
    fontSize: "13px",
    fontWeight: 600,
    textDecoration: "none",
    whiteSpace: "nowrap",
  },
  modeSeg: {
    display: "inline-flex",
    alignItems: "center",
    padding: "3px",
    borderRadius: "999px",
    borderWidth: "1px",
    borderStyle: "solid",
    borderColor: tokens.borderStrong,
    backgroundColor: "rgba(10, 11, 16, 0.82)",
    backdropFilter: "blur(14px)",
    gap: "2px",
  },
  modeBtn: {
    padding: "5px 12px",
    borderRadius: "999px",
    borderWidth: 0,
    backgroundColor: "transparent",
    color: tokens.textMuted,
    fontFamily: "var(--font-mono)",
    fontSize: "11px",
    fontWeight: 600,
    cursor: "pointer",
    whiteSpace: "nowrap",
  },
  modeBtnActive: {
    backgroundColor: tokens.accentPapaya,
    color: "#ffffff",
  },
  hudCallBox: {
    padding: "10px 12px",
    borderRadius: "10px",
    borderWidth: "1px",
    borderStyle: "solid",
    borderColor: tokens.borderStrong,
    backgroundColor: "rgba(255, 77, 0, 0.08)",
    display: "flex",
    flexDirection: "column",
    gap: "3px",
  },
  hudCallStamp: {
    fontFamily: "var(--font-display)",
    fontSize: "14px",
    fontWeight: 700,
    color: tokens.accentPapaya,
    letterSpacing: "-0.015em",
  },
  hudCallMeta: {
    fontFamily: "var(--font-mono)",
    fontSize: "11px",
    color: tokens.textMuted,
    fontVariantNumeric: "tabular-nums",
  },
  alertChip: {
    padding: "5px 10px",
    borderRadius: "999px",
    borderWidth: "1px",
    borderStyle: "solid",
    borderColor: tokens.accentPapaya,
    backgroundColor: "rgba(255, 77, 0, 0.16)",
    color: tokens.textPrimary,
    fontFamily: "var(--font-mono)",
    fontSize: "11px",
    fontWeight: 600,
    whiteSpace: "nowrap",
  },
  gridToggleRow: {
    display: "flex",
    alignItems: "center",
    gap: "8px",
    flexWrap: "wrap",
  },
});

export function PitWallWorkspace() {
  const [lapNumber, setLapNumber] = createSignal(11);
  const [liveLap, setLiveLap] = createSignal(8);
  const [livePlaying, setLivePlaying] = createSignal(false);
  const [livePaceMs, setLivePaceMs] = createSignal(1800);
  const [camMode, setCamMode] = createSignal<CameraMode>("3d");
  const [autoOrbit, setAutoOrbit] = createSignal(true);
  const [rejoinPitLap, setRejoinPitLap] = createSignal<number | null>(null);
  const [rejoinDelayS, setRejoinDelayS] = createSignal(0);
  const [focusedDriver, setFocusedDriver] = createSignal<number | null>(null);
  const [activeScenario, setActiveScenario] = createSignal<IncidentScenarioId>("baseline");
  const [latestCall, setLatestCall] = createSignal<RadioCallSummary | null>(null);
  const [useCurrentLapGrid, setUseCurrentLapGrid] = createSignal(true);

  onSettled(() => {
    void ensurePitWallData();
  });

  createEffect(
    () => caseBundle()?.slug,
    () => {
      const b = caseBundle();
      if (!b) return;
      const startLive = Math.max(1, b.decision_lap - 3);
      setLiveLap(startLive);
      setLapNumber(pitWallMode() === "live" ? startLive : b.decision_lap);
      setFocusedDriver(b.target_driver_number);
      setRejoinPitLap(b.regret_curve.best_pit_lap ?? b.actual_pit_lap);
      setRejoinDelayS(0);
      setActiveScenario("baseline");
    },
  );

  createEffect(
    () => [pitWallMode(), livePlaying(), livePaceMs(), caseBundle()?.total_laps ?? 57] as const,
    ([mode, playing, paceMs, maxLaps]) => {
      if (mode !== "live" || !playing) return;
      const id = window.setInterval(() => {
        setLiveLap((prev) => {
          if (prev >= maxLaps) {
            setLivePlaying(false);
            return prev;
          }
          const next = prev + 1;
          setLapNumber(next);
          return next;
        });
      }, paceMs);
      return () => window.clearInterval(id);
    },
  );

  const switchMode = (next: "replay" | "live") => {
    const b = caseBundle();
    setPitWallMode(next);
    if (next === "live") {
      const preWindow = Math.max(1, (b?.decision_lap ?? 11) - 3);
      setLiveLap(preWindow);
      setLapNumber(preWindow);
      setLivePlaying(true);
    } else {
      setLivePlaying(false);
      if (b) setLapNumber(b.decision_lap);
    }
  };

  const effectiveMaxLap = createMemo(() => {
    const total = caseBundle()?.total_laps ?? 57;
    return pitWallMode() === "live" ? Math.min(total, liveLap()) : total;
  });

  const safeLapNumber = createMemo(() => Math.min(lapNumber(), effectiveMaxLap()));

  const currentFrame = createMemo(() => {
    const b = caseBundle();
    if (!b || b.lap_timeline.length === 0) return null;
    const target = safeLapNumber();
    return (
      b.lap_timeline.find((f) => f.lap_number === target) ??
      b.lap_timeline[Math.min(b.lap_timeline.length - 1, Math.max(0, target - 1))] ??
      b.lap_timeline[0]
    );
  });

  const activeDriverNum = createMemo(
    () => focusedDriver() ?? caseBundle()?.target_driver_number ?? 81,
  );

  const activeCarFrame = createMemo(() => {
    const fr = currentFrame();
    if (!fr) return null;
    return fr.cars.find((c) => c.driver_number === activeDriverNum()) ?? fr.cars[0] ?? null;
  });

  const undercutThreat = createMemo(() => detectUndercutThreat(currentFrame(), activeDriverNum()));

  const deskGrid = createMemo(() => {
    const b = caseBundle();
    if (!b) return null;
    if (!useCurrentLapGrid() && pitWallMode() === "replay") return b.sim_grid;
    return buildCausalGridAtLap(b, safeLapNumber(), "baseline")?.grid ?? b.sim_grid;
  });

  const visibleScoredPoints = createMemo(() => {
    const pts = caseBundle()?.scored_target_h5 ?? [];
    if (pitWallMode() === "live") {
      return pts.filter((p) => p.target_lap <= liveLap());
    }
    return pts;
  });

  const candidateLaps = createMemo(() => {
    const g = deskGrid();
    if (!g) return [13, 15, 17, 19];
    const lap = g.decision_lap;
    const maxL = Math.max(lap + 1, g.total_laps - 2);
    const list = [lap + 1, lap + 2, lap + 4, lap + 6].filter((x) => x <= maxL);
    return list.length > 0 ? list : [maxL];
  });

  const defaultCompound = createMemo<DryCompound>(() => {
    const b = caseBundle();
    return b?.regret_curve.options.find((o) => o.next_compound !== null)?.next_compound ?? "HARD";
  });

  const caseChoices = createMemo(() => {
    const m = manifest();
    if (!m || m.case_studies.length === 0) return FALLBACK_CASES;
    return m.case_studies.map((c) => ({ slug: c.slug, label: `${c.year} ${c.circuit}` }));
  });

  return (
    <div {...stylex.attrs(s.page, isLightTheme() && lightTheme)}>
      <AppShellNav
        activeRoute="pitwall"
        floating
        rightSlot={
          <div {...stylex.attrs(s.modeSeg)} role="group" aria-label="Pit wall mode">
            <button
              id="mode-replay-btn"
              type="button"
              aria-pressed={pitWallMode() === "replay" ? "true" : "false"}
              {...stylex.attrs(s.modeBtn, pitWallMode() === "replay" && s.modeBtnActive)}
              onClick={() => switchMode("replay")}
            >
              Replay audit
            </button>
            <button
              id="mode-live-btn"
              type="button"
              aria-pressed={pitWallMode() === "live" ? "true" : "false"}
              {...stylex.attrs(s.modeBtn, pitWallMode() === "live" && s.modeBtnActive)}
              onClick={() => switchMode("live")}
            >
              Live race day
            </button>
          </div>
        }
      />

      {/* Full-Viewport Interactive 3D Pit-Wall Hero */}
      <section {...stylex.attrs(s.heroStage)} aria-label="Live 3D Pit Wall Stage">
        <TrackWebGPUStage
          trackSlug={selectedCaseSlug()}
          frame={currentFrame()}
          targetDriverNumber={activeDriverNum()}
          camMode={camMode()}
          autoOrbit={autoOrbit()}
          rejoinPitLap={rejoinPitLap()}
          rejoinDelayS={rejoinDelayS()}
          isLightTheme={isLightTheme()}
          fullBleed
          overlayMode="race"
          gpsSpline={
            selectedCaseSlug() === qualiBundle()?.slug ? qualiBundle()?.gps_spline : undefined
          }
          onModeChange={(m) => setCamMode(m)}
        />

        {/* Top-Left Architectural Grand Prix Header */}
        <div {...stylex.attrs(s.heroHeaderHud)}>
          <h1 {...stylex.attrs(s.heroTitle)}>
            {caseBundle()
              ? `${caseBundle()!.year} ${caseBundle()!.circuit} Grand Prix`
              : "APEX Pit Wall"}
          </h1>
          <div {...stylex.attrs(s.heroSubRow)}>
            <select
              id="case-select"
              aria-label="Select Grand Prix"
              value={selectedCaseSlug()}
              {...stylex.attrs(s.raceSelect, isLightTheme() && s.raceSelectLight)}
              onChange={(e) => void loadCaseSlug(e.currentTarget.value)}
            >
              <For each={caseChoices()}>{(c) => <option value={c.slug}>{c.label}</option>}</For>
            </select>
            <Show when={currentFrame()}>
              {(fr) => (
                <>
                  <span {...stylex.attrs(s.statusChip, isLightTheme() && s.statusChipLight)}>
                    {fr().track_status} · {fr().track_temp.toFixed(1)}°C
                  </span>
                  <span {...stylex.attrs(s.statusChip, isLightTheme() && s.statusChipLight)}>
                    5-lap Safety Car risk{" "}
                    {fr().sc_hazard_next5 !== null
                      ? `${(fr().sc_hazard_next5! * 100).toFixed(1)}%`
                      : "—"}
                  </span>
                </>
              )}
            </Show>
            <Show when={undercutThreat()}>
              {(threat) => <span {...stylex.attrs(s.alertChip)}>{threat().label}</span>}
            </Show>
          </div>
        </div>

        {/* Left Floating Broadcast Timing Tower */}
        <aside
          {...stylex.attrs(s.towerOverlay, isLightTheme() && s.glassLight)}
          aria-label="Live Timing Tower"
        >
          <div {...stylex.attrs(s.towerHead)}>
            <span>
              {pitWallMode() === "live" ? "LIVE TIMING" : "TIMING"} · LAP {safeLapNumber()}
            </span>
            <span>PIT %</span>
          </div>
          <div {...stylex.attrs(s.towerList)}>
            <For each={currentFrame()?.cars ?? []}>
              {(car, idx) => {
                const isSel = car.driver_number === activeDriverNum();
                const allCars = currentFrame()?.cars ?? [];
                return (
                  <button
                    type="button"
                    {...stylex.attrs(s.towerRow, isSel && s.towerRowTarget)}
                    onClick={() => setFocusedDriver(car.driver_number)}
                  >
                    <span style={{ color: "#8a909e" }}>P{car.live_position}</span>
                    <strong>{car.driver_code}</strong>
                    <span
                      {...stylex.attrs(s.compDot)}
                      style={{ "background-color": compoundColor(car.compound) }}
                    >
                      {compoundLetter(car.compound)}
                    </span>
                    <span style={{ color: "#9298a6", "font-size": "11px" }}>
                      {formatTimingGap(car, idx(), allCars, "leader")}
                    </span>
                    <span style={{ color: isSel ? "#ff4d00" : "#9298a6", "font-size": "11px" }}>
                      {car.pit_next_lap_prob !== null
                        ? `${(car.pit_next_lap_prob * 100).toFixed(0)}%`
                        : "—"}
                    </span>
                  </button>
                );
              }}
            </For>
          </div>
        </aside>

        {/* Right Floating Target Driver Strategy HUD */}
        <Show when={activeCarFrame()}>
          {(car) => (
            <aside
              {...stylex.attrs(s.rightHud, isLightTheme() && s.glassLight)}
              aria-label="Target Driver Telemetry"
            >
              <div {...stylex.attrs(s.hudDriverTitle)}>
                <span
                  style={{
                    "font-family": "var(--font-mono)",
                    "font-size": "11px",
                    color: "#ff4d00",
                  }}
                >
                  CAR #{car().driver_number} · {car().team_name}
                </span>
                <span
                  style={{
                    "font-family": "var(--font-mono)",
                    "font-size": "11px",
                    color: "#9298a6",
                  }}
                >
                  vP{car().pit_corrected_position}
                </span>
              </div>
              <div {...stylex.attrs(s.hudBigStat)}>
                {car().driver_code} · P{car().live_position}
              </div>

              <Show when={latestCall()}>
                {(call) => (
                  <div {...stylex.attrs(s.hudCallBox)}>
                    <div {...stylex.attrs(s.hudCallStamp)}>{call().stamp}</div>
                    <div {...stylex.attrs(s.hudCallMeta)}>
                      {call().deltaPtsVsStayOut >= 0 ? "+" : ""}
                      {call().deltaPtsVsStayOut.toFixed(2)} pts · Rejoin{" "}
                      {call().rejoin?.summary ?? "—"}
                    </div>
                  </div>
                )}
              </Show>

              <div {...stylex.attrs(s.hudMetaGrid)}>
                <div>
                  <div {...stylex.attrs(s.hudLabel)}>Kalman wear slope</div>
                  <div {...stylex.attrs(s.hudVal)}>
                    {car().deg_slope_mean !== null
                      ? `${car().deg_slope_mean! >= 0 ? "+" : ""}${car().deg_slope_mean!.toFixed(3)} s/L`
                      : "—"}
                  </div>
                </div>
                <div>
                  <div {...stylex.attrs(s.hudLabel)}>5-lap forecast</div>
                  <div {...stylex.attrs(s.hudVal)}>
                    {car().pred_lap_h5_s !== null
                      ? `${car().pred_lap_h5_s!.toFixed(2)}±${(car().pred_lap_h5_hw80_s ?? 0).toFixed(1)}s`
                      : "—"}
                  </div>
                </div>
                <div>
                  <div {...stylex.attrs(s.hudLabel)}>Tyre age</div>
                  <div {...stylex.attrs(s.hudVal)}>
                    {car().compound} · {car().tyre_age}L
                  </div>
                </div>
                <div>
                  <div {...stylex.attrs(s.hudLabel)}>Next-lap pit odds</div>
                  <div {...stylex.attrs(s.hudVal)}>
                    {car().pit_next_lap_prob !== null
                      ? `${(car().pit_next_lap_prob! * 100).toFixed(1)}%`
                      : "—"}
                  </div>
                </div>
              </div>
              <a href="#decision-console" {...stylex.attrs(s.papayaBtn)}>
                Open incident console
              </a>
              <button
                type="button"
                {...stylex.attrs(s.ghostBtn)}
                onClick={() => {
                  if (pitWallMode() === "live") {
                    setLivePlaying((v) => !v);
                  } else {
                    switchMode("live");
                  }
                }}
              >
                {pitWallMode() === "live"
                  ? livePlaying()
                    ? `Pause live clock at Lap ${liveLap()}`
                    : `Resume live clock from Lap ${liveLap()}`
                  : "Start live race day clock"}
              </button>
            </aside>
          )}
        </Show>

        {/* Bottom Floating Transport & Camera Control Pill */}
        <div {...stylex.attrs(s.bottomDock, isLightTheme() && s.glassLight)}>
          <div {...stylex.attrs(s.dockGroup)}>
            <button
              type="button"
              {...stylex.attrs(s.camBtn, camMode() === "3d" && s.camBtnActive)}
              onClick={() => setCamMode("3d")}
            >
              3D view
            </button>
            <button
              type="button"
              {...stylex.attrs(s.camBtn, camMode() === "chase" && s.camBtnActive)}
              onClick={() => setCamMode("chase")}
            >
              Chase
            </button>
            <button
              type="button"
              {...stylex.attrs(s.camBtn, camMode() === "top" && s.camBtnActive)}
              onClick={() => setCamMode("top")}
            >
              Map
            </button>
            <button
              type="button"
              {...stylex.attrs(s.camBtn, autoOrbit() && s.camBtnActive)}
              onClick={() => setAutoOrbit((v) => !v)}
            >
              Orbit
            </button>
          </div>

          <Show when={caseBundle()}>
            {(b) => (
              <div {...stylex.attrs(s.scrubberRow)}>
                <span
                  class="mono"
                  style={{ "font-size": "12px", "font-weight": "700", "white-space": "nowrap" }}
                >
                  {pitWallMode() === "live"
                    ? `LIVE L${safeLapNumber()} / ${liveLap()}`
                    : `LAP ${safeLapNumber()} / ${b().total_laps}`}
                </span>
                <input
                  id="lap-scrubber"
                  type="range"
                  min="1"
                  max={String(effectiveMaxLap())}
                  value={String(safeLapNumber())}
                  aria-label="Race lap scrubber"
                  onInput={(e) => setLapNumber(Number(e.currentTarget.value))}
                />
              </div>
            )}
          </Show>

          <Show
            when={pitWallMode() === "live"}
            fallback={
              <Show when={caseBundle()}>
                {(b) => (
                  <button
                    type="button"
                    {...stylex.attrs(s.camBtn)}
                    onClick={() => setLapNumber(b().decision_lap)}
                  >
                    Decision lap {b().decision_lap}
                  </button>
                )}
              </Show>
            }
          >
            <div {...stylex.attrs(s.dockGroup)}>
              <button
                id="live-play-btn"
                type="button"
                {...stylex.attrs(s.camBtn, livePlaying() && s.camBtnActive)}
                onClick={() => setLivePlaying((v) => !v)}
              >
                {livePlaying() ? "Pause" : "Play"}
              </button>
              <button
                id="live-step-btn"
                type="button"
                {...stylex.attrs(s.camBtn)}
                onClick={() => {
                  const maxL = caseBundle()?.total_laps ?? 57;
                  const next = Math.min(maxL, liveLap() + 1);
                  setLiveLap(next);
                  setLapNumber(next);
                }}
              >
                +1 lap
              </button>
              <button
                type="button"
                {...stylex.attrs(s.camBtn)}
                onClick={() =>
                  setLivePaceMs((ms) => (ms === 1800 ? 900 : ms === 900 ? 3500 : 1800))
                }
              >
                {livePaceMs() === 900 ? "Fast" : livePaceMs() === 3500 ? "Slow" : "1x"}
              </button>
            </div>
          </Show>
        </div>
      </section>

      {/* Below-the-Fold Editorial Strategy Desk */}
      <main id="strategy-desk" {...stylex.attrs(s.deskWrap)}>
        <Show when={storeError()}>
          <div style={{ color: "#ff2e4c", "font-family": "var(--font-mono)", "font-size": "13px" }}>
            {storeError()}
          </div>
        </Show>

        <Show when={caseBundle()}>
          {(b) => (
            <>
              {/* Band 1: Race-Only Decision Console (Live Triggers + Replay Audit / Live Monitor) */}
              <RaceDecisionConsole
                bundle={b()}
                mode={pitWallMode()}
                currentLap={safeLapNumber()}
                liveLap={liveLap()}
                currentFrame={currentFrame()}
                targetDriverNumber={activeDriverNum()}
                liveStatus={liveStatus()}
                activeScenario={activeScenario()}
                onScenarioChange={(sc) => setActiveScenario(sc)}
                onRadioCallUpdate={(call) => setLatestCall(call)}
                onSelectRejoinOverlay={(lap, delay) => {
                  setRejoinPitLap(lap);
                  setRejoinDelayS(delay);
                }}
                onJumpToLap={(lap) => setLapNumber(Math.min(lap, effectiveMaxLap()))}
              />

              {/* Band 2: Full Pit-Window Sensitivity & Two-Car Nash Solver */}
              <section style={{ display: "flex", "flex-direction": "column", gap: "22px" }}>
                <div {...stylex.attrs(s.bandHead)}>
                  <div>
                    <h2 {...stylex.attrs(s.bandTitle)}>
                      Pit-window simulation and undercut game theory
                    </h2>
                    <p {...stylex.attrs(s.bandLead)}>
                      Pitting one lap early gives fresh tyres to pass the car ahead. That undercut
                      fails if pit-lane loss drops you behind midfield traffic. The 20-car simulator
                      below replays the remaining laps under shared random scenarios, then solves
                      the Stackelberg and Nash pit game against your nearest rival.
                    </p>
                  </div>
                  <div {...stylex.attrs(s.gridToggleRow)}>
                    <Show when={pitWallMode() === "replay"}>
                      <button
                        type="button"
                        {...stylex.attrs(s.camBtn, useCurrentLapGrid() && s.camBtnActive)}
                        onClick={() => setUseCurrentLapGrid((v) => !v)}
                      >
                        {useCurrentLapGrid()
                          ? `Using Lap ${safeLapNumber()} grid`
                          : `Using Decision Lap ${b().decision_lap} grid`}
                      </button>
                    </Show>
                    <Link to="/learn" {...stylex.attrs(s.editorialLink)}>
                      Read the game-theory guide
                    </Link>
                  </div>
                </div>

                <LiveWasmSandbox
                  grid={deskGrid()}
                  defaultDriverNumber={activeDriverNum()}
                  defaultCompound={defaultCompound()}
                  candidateLaps={candidateLaps()}
                  actualPitLap={pitWallMode() === "replay" ? b().actual_pit_lap : null}
                  onSelectPitLap={(lap, delay) => {
                    setRejoinPitLap(lap);
                    setRejoinDelayS(delay);
                  }}
                />

                <NashDuelPanel grid={deskGrid()} defaultEgoNumber={activeDriverNum()} />
              </section>

              {/* Band 3: Causal Pace Forecast & Conformal Calibration */}
              <section style={{ display: "flex", "flex-direction": "column", gap: "22px" }}>
                <div {...stylex.attrs(s.bandHead)}>
                  <div>
                    <h2 {...stylex.attrs(s.bandTitle)}>
                      5-lap causal pace forecast and adaptive uncertainty
                    </h2>
                    <p {...stylex.attrs(s.bandLead)}>
                      APEX locked in every forecast on this chart 5 laps before{" "}
                      {b().target_driver_code} ran that lap. The ML-1 model corrects a recursive
                      Kalman pace filter with residual gradient-boosted trees. OnlineACI widens or
                      tightens the shaded 80% band after each lap as track grip shifts.
                    </p>
                  </div>
                  <Link to="/learn" {...stylex.attrs(s.editorialLink)}>
                    Read the first-principles guide
                  </Link>
                </div>

                <ScoredPaceChart
                  points={visibleScoredPoints()}
                  decisionLap={pitWallMode() === "live" ? safeLapNumber() : b().decision_lap}
                  circuit={b().circuit}
                />
              </section>
            </>
          )}
        </Show>
      </main>
    </div>
  );
}
