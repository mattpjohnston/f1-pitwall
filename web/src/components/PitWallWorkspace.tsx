import * as stylex from "@stylexjs/stylex";
import { Link } from "@tanstack/solid-router";
import {
  createEffect,
  createMemo,
  createSignal,
  For,
  onSettled,
  Show,
} from "solid-js";
import { compoundColor, compoundLetter, formatTimingGap } from "../lib/format";
import { buildCausalGridAtLap } from "../lib/lapGridBuilder";
import { connectLiveOpenF1Stream } from "../lib/liveOpenF1Client";
import { detectUndercutThreat } from "../lib/pitwallSignals";
import {
  activeSession,
  caseBundle,
  ensurePitWallData,
  liveOpenF1Frame,
  liveStatus,
  loadCaseSlug,
  loadQualiSlug,
  manifest,
  pitWallMode,
  practiceBundle,
  preraceBundle,
  qualiBundle,
  scTimingModel,
  selectedCaseSlug,
  selectedQualiSlug,
  setActiveSession,
  setLiveOpenF1Frame,
  setPitWallMode,
  setPreraceBundle,
  setViewMode,
  storeError,
  viewMode,
} from "../lib/pitwallStore";
import { isLightTheme } from "../lib/theme";
import { lightTheme, tokens } from "../styles/tokens.stylex";
import type {
  CameraMode,
  DryCompound,
  IncidentScenarioId,
  LapTimelineFrame,
  RadioCallSummary,
  WeekendSessionKind,
} from "../types";
import { AppShellNav } from "./AppShellNav";
import { EngineerTimingBoard } from "./EngineerTimingBoard";
import { LiveRaceForecastPanel } from "./LiveRaceForecastPanel";
import { LiveWasmSandbox } from "./LiveWasmSandbox";
import { NashDuelPanel } from "./NashDuelPanel";
import { PracticeDesk } from "./PracticeDesk";
import { PreRaceForecastPanel } from "./PreRaceForecastPanel";
import { QualifyingCallSheet } from "./QualifyingCallSheet";
import { QualifyingPanel } from "./QualifyingPanel";
import { RaceDecisionConsole } from "./RaceDecisionConsole";
import { RaceTraceChart } from "./RaceTraceChart";
import { SafetyCarForecastPanel } from "./SafetyCarForecastPanel";
import { ScoredPaceChart } from "./ScoredPaceChart";
import { StrategyDeskPanel } from "./StrategyDeskPanel";
import { TrackWebGPUStage } from "./TrackWebGPUStage";

const FALLBACK_CASES = [
  { slug: "2025_sakhir", label: "2025 Sakhir" },
  { slug: "2025_silverstone", label: "2025 Silverstone" },
  { slug: "2026_madring", label: "2026 Madring" },
  { slug: "2026_mexico_city", label: "2026 Mexico City" },
] as const;

function fmtSecLap(sec: number | null | undefined): string {
  if (sec === null || sec === undefined) return "—";
  const m = Math.floor(sec / 60);
  const rem = sec - m * 60;
  return `${m}:${rem < 10 ? "0" : ""}${rem.toFixed(3)}`;
}

const s = stylex.create({
  page: {
    minHeight: "100vh",
    backgroundColor: tokens.bgCanvas,
    color: tokens.textPrimary,
  },
  heroStage: {
    position: "relative",
    width: "100%",
    height: "92dvh",
    minHeight: "650px",
    overflow: "hidden",
    borderBottomWidth: "1px",
    borderBottomStyle: "solid",
    borderBottomColor: tokens.borderSubtle,
  },
  heroHeaderHud: {
    position: "absolute",
    top: "74px",
    left: "24px",
    zIndex: 10,
    display: "flex",
    flexDirection: "column",
    gap: "8px",
    pointerEvents: "none",
    "@media (max-width: 720px)": {
      top: "64px",
      left: "12px",
    },
  },
  heroTitle: {
    margin: 0,
    fontFamily: "var(--font-display)",
    fontSize: "clamp(1.45rem, 2.5vw, 2.15rem)",
    fontWeight: 700,
    letterSpacing: "-0.035em",
    lineHeight: 1.05,
    color: tokens.textPrimary,
    textShadow: "0 2px 24px rgba(0, 0, 0, 0.55)",
  },
  heroSubRow: {
    display: "flex",
    flexWrap: "wrap",
    alignItems: "center",
    gap: "8px",
    pointerEvents: "auto",
  },
  raceSelect: {
    padding: "6px 12px",
    borderRadius: "999px",
    borderWidth: "1px",
    borderStyle: "solid",
    borderColor: tokens.borderStrong,
    backgroundColor: "rgba(10, 11, 16, 0.82)",
    backdropFilter: "blur(14px)",
    color: tokens.textPrimary,
    fontFamily: "var(--font-mono)",
    fontSize: "11.5px",
    fontWeight: 600,
  },
  raceSelectLight: {
    backgroundColor: "rgba(255, 255, 255, 0.9)",
  },
  segGroup: {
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
  segGroupLight: {
    backgroundColor: "rgba(255, 255, 255, 0.9)",
  },
  segBtn: {
    padding: "4px 11px",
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
  segBtnActive: {
    backgroundColor: tokens.textPrimary,
    color: tokens.bgCanvas,
  },
  segBtnPapaya: {
    backgroundColor: tokens.accentPapaya,
    color: "#ffffff",
  },
  statusChip: {
    padding: "5px 10px",
    borderRadius: "999px",
    borderWidth: "1px",
    borderStyle: "solid",
    borderColor: tokens.borderSubtle,
    backgroundColor: "rgba(10, 11, 16, 0.72)",
    backdropFilter: "blur(12px)",
    fontFamily: "var(--font-mono)",
    fontSize: "11px",
    color: tokens.textMuted,
  },
  statusChipLight: {
    backgroundColor: "rgba(255, 255, 255, 0.85)",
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
  towerOverlay: {
    position: "absolute",
    top: "172px",
    left: "24px",
    bottom: "96px",
    width: "262px",
    zIndex: 10,
    display: "flex",
    flexDirection: "column",
    borderRadius: "12px",
    borderWidth: "1px",
    borderStyle: "solid",
    borderColor: tokens.borderSubtle,
    backgroundColor: "rgba(8, 9, 13, 0.78)",
    backdropFilter: "blur(18px)",
    overflow: "hidden",
    "@media (max-width: 1024px)": {
      display: "none",
    },
  },
  glassLight: {
    backgroundColor: "rgba(255, 255, 255, 0.84)",
  },
  towerHead: {
    display: "flex",
    justifyContent: "space-between",
    alignItems: "center",
    padding: "10px 12px",
    borderBottomWidth: "1px",
    borderBottomStyle: "solid",
    borderBottomColor: tokens.borderSubtle,
    fontFamily: "var(--font-mono)",
    fontSize: "10.5px",
    letterSpacing: "0.06em",
    textTransform: "uppercase",
    color: tokens.textMuted,
  },
  towerList: {
    overflowY: "auto",
    flex: 1,
    padding: "4px",
  },
  towerRow: {
    width: "100%",
    display: "grid",
    gridTemplateColumns: "24px 36px 20px 1fr 48px",
    alignItems: "center",
    gap: "6px",
    padding: "5px 8px",
    borderWidth: 0,
    borderRadius: "6px",
    backgroundColor: "transparent",
    color: tokens.textPrimary,
    fontFamily: "var(--font-mono)",
    fontSize: "11.5px",
    textAlign: "left",
    cursor: "pointer",
    fontVariantNumeric: "tabular-nums",
  },
  towerRowTarget: {
    backgroundColor: "rgba(255, 77, 0, 0.16)",
    boxShadow: "inset 0 0 0 1px rgba(255, 77, 0, 0.45)",
  },
  cutoffRow: {
    borderBottomWidth: "1px",
    borderBottomStyle: "dashed",
    borderBottomColor: tokens.accentRed,
    borderRadius: "0px",
    marginBottom: "3px",
    paddingBottom: "7px",
  },
  compDot: {
    width: "16px",
    height: "16px",
    borderRadius: "999px",
    display: "inline-flex",
    alignItems: "center",
    justifyContent: "center",
    fontSize: "9.5px",
    fontWeight: 700,
    color: "#050507",
  },
  rightHud: {
    position: "absolute",
    top: "74px",
    right: "24px",
    width: "296px",
    zIndex: 10,
    display: "flex",
    flexDirection: "column",
    gap: "12px",
    padding: "16px",
    borderRadius: "12px",
    borderWidth: "1px",
    borderStyle: "solid",
    borderColor: tokens.borderSubtle,
    backgroundColor: "rgba(8, 9, 13, 0.8)",
    backdropFilter: "blur(18px)",
    "@media (max-width: 900px)": {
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
    fontSize: "24px",
    fontWeight: 700,
    letterSpacing: "-0.025em",
    color: tokens.textPrimary,
    fontVariantNumeric: "tabular-nums",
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
    fontFamily: "var(--font-mono)",
    fontSize: "13px",
    fontWeight: 600,
    color: tokens.textPrimary,
    fontVariantNumeric: "tabular-nums",
    marginTop: "2px",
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
    display: "block",
  },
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
    textDecoration: "none",
  },
  camBtnActive: {
    backgroundColor: tokens.textPrimary,
    color: tokens.bgCanvas,
  },
  scrubberRow: {
    display: "flex",
    alignItems: "center",
    gap: "12px",
  },
  deskWrap: {
    maxWidth: "1360px",
    margin: "0 auto",
    padding: "52px 28px 96px",
    display: "flex",
    flexDirection: "column",
    gap: "60px",
    "@media (max-width: 720px)": {
      padding: "32px 14px 72px",
      gap: "40px",
    },
  },
  bandHead: {
    display: "flex",
    flexWrap: "wrap",
    justifyContent: "space-between",
    alignItems: "flex-end",
    gap: "16px",
    paddingBottom: "18px",
    borderBottomWidth: "1px",
    borderBottomStyle: "solid",
    borderBottomColor: tokens.borderSubtle,
  },
  bandTitle: {
    margin: 0,
    fontFamily: "var(--font-display)",
    fontSize: "clamp(1.45rem, 2.5vw, 2.05rem)",
    fontWeight: 700,
    letterSpacing: "-0.03em",
    lineHeight: 1.08,
    color: tokens.textPrimary,
  },
  bandLead: {
    margin: "10px 0 0",
    fontSize: "15px",
    lineHeight: 1.6,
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
  gridToggleRow: {
    display: "flex",
    alignItems: "center",
    gap: "8px",
    flexWrap: "wrap",
  },
  unlockBanner: {
    display: "flex",
    flexWrap: "wrap",
    justifyContent: "space-between",
    alignItems: "center",
    gap: "14px",
    padding: "18px 22px",
    borderRadius: "12px",
    borderWidth: "1px",
    borderStyle: "solid",
    borderColor: tokens.borderSubtle,
    backgroundColor: tokens.bgSurface,
  },
});

export function PitWallWorkspace() {
  const [lapNumber, setLapNumber] = createSignal(11);
  const [liveLap, setLiveLap] = createSignal(8);
  const [practiceStepIdx, setPracticeStepIdx] = createSignal(12);
  const [qualiStage, setQualiStage] = createSignal<"Q1" | "Q2" | "Q3">("Q3");
  const [livePlaying, setLivePlaying] = createSignal(false);
  const [livePaceMs, setLivePaceMs] = createSignal(1800);
  const [camMode, setCamMode] = createSignal<CameraMode>("3d");
  const [autoOrbit, setAutoOrbit] = createSignal(true);
  const [rejoinPitLap, setRejoinPitLap] = createSignal<number | null>(null);
  const [rejoinDelayS, setRejoinDelayS] = createSignal(0);
  const [focusedDriver, setFocusedDriver] = createSignal<number | null>(null);
  const [activeScenario, setActiveScenario] =
    createSignal<IncidentScenarioId>("baseline");
  const [latestCall, setLatestCall] = createSignal<RadioCallSummary | null>(
    null,
  );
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
    () => practiceBundle()?.slug,
    () => {
      const pb = practiceBundle();
      if (!pb || pb.timeline.length === 0) return;
      setPracticeStepIdx(pitWallMode() === "live" ? 0 : pb.timeline.length - 1);
    },
  );

  // Connect to live OpenF1 WebSocket stream only when the Python server detects an active FIA session.
  createEffect(
    () => [pitWallMode(), liveStatus()] as const,
    ([mode, status]) => {
      if (mode !== "live" || status?.state !== "live_active") {
        setLiveOpenF1Frame(null);
        return;
      }
      return connectLiveOpenF1Stream(status, {
        onFrame: (frame) => {
          setLiveOpenF1Frame(frame);
          setLiveLap(frame.lap_number);
          setLapNumber(frame.lap_number);
        },
      });
    },
  );

  // Live clock ticker supporting both Race laps and Practice minutes without future peeking.
  createEffect(
    () =>
      [
        pitWallMode(),
        activeSession(),
        livePlaying(),
        livePaceMs(),
        caseBundle()?.total_laps ?? 57,
        practiceBundle()?.timeline.length ?? 1,
      ] as const,
    ([mode, sess, playing, paceMs, maxLaps, prSteps]) => {
      if (mode !== "live" || !playing) return;
      if (sess === "practice") {
        const id = window.setInterval(() => {
          setPracticeStepIdx((prev) => {
            if (prev >= prSteps - 1) {
              setLivePlaying(false);
              return prev;
            }
            return prev + 1;
          });
        }, paceMs);
        return () => window.clearInterval(id);
      }
      if (sess === "race") {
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
      }
      return undefined;
    },
  );

  const switchMode = (next: "replay" | "live") => {
    const b = caseBundle();
    const pb = practiceBundle();
    setPitWallMode(next);
    if (next === "live") {
      const preWindow = Math.max(1, (b?.decision_lap ?? 11) - 3);
      setLiveLap(preWindow);
      setLapNumber(preWindow);
      if (pb && pb.timeline.length > 0)
        setPracticeStepIdx(Math.min(2, pb.timeline.length - 1));
      setLivePlaying(true);
    } else {
      setLivePlaying(false);
      if (b) setLapNumber(b.decision_lap);
      if (pb && pb.timeline.length > 0)
        setPracticeStepIdx(pb.timeline.length - 1);
    }
  };

  const switchSession = (sess: WeekendSessionKind) => {
    setActiveSession(sess);
    if (sess === "practice") {
      const pb = practiceBundle();
      if (pb && pb.timeline.length > 0 && pitWallMode() === "replay") {
        setPracticeStepIdx(pb.timeline.length - 1);
      }
    }
  };

  const effectiveMaxLap = createMemo(() => {
    const total = caseBundle()?.total_laps ?? 57;
    return pitWallMode() === "live" ? Math.min(total, liveLap()) : total;
  });

  const safeLapNumber = createMemo(() =>
    Math.min(lapNumber(), effectiveMaxLap()),
  );

  const currentFrame = createMemo(() => {
    if (
      pitWallMode() === "live" &&
      liveStatus()?.state === "live_active" &&
      liveOpenF1Frame() !== null
    ) {
      return liveOpenF1Frame();
    }
    const b = caseBundle();
    if (!b || b.lap_timeline.length === 0) return null;
    const target = safeLapNumber();
    return (
      b.lap_timeline.find((f) => f.lap_number === target) ??
      b.lap_timeline[
        Math.min(b.lap_timeline.length - 1, Math.max(0, target - 1))
      ] ??
      b.lap_timeline[0]
    );
  });

  const activePracticeFrame = createMemo(() => {
    const pb = practiceBundle();
    if (!pb || pb.timeline.length === 0) return null;
    const idx = Math.max(
      0,
      Math.min(pb.timeline.length - 1, practiceStepIdx()),
    );
    return pb.timeline[idx] ?? pb.timeline[pb.timeline.length - 1];
  });

  // Synthesize a live track-position frame for Practice so the 3D circuit shows active FP2 runners.
  const practiceStageFrame = createMemo<LapTimelineFrame | null>(() => {
    const fr = activePracticeFrame();
    if (!fr) return null;
    return {
      lap_number: Math.max(1, Math.round(fr.elapsed_min / 3)),
      track_status: "GREEN",
      track_temp: 33.0,
      rainfall: 0,
      sc_hazard_next5: null,
      cars: fr.standings.slice(0, 20).map((row, idx) => ({
        driver_number: row.driver_number,
        driver_code: row.driver_code,
        team_name: row.team_name,
        live_position: row.position,
        pit_corrected_position: row.position,
        stops_completed: 0,
        compound: row.best_compound,
        tyre_age: Math.min(18, Math.max(1, row.laps_completed % 15)),
        gap_to_leader_s: idx * 4.4 + row.gap_to_best_s * 2.5,
        unserved_penalty_s: 0,
        has_unserved_drive_through: false,
        deg_slope_mean: row.long_run_deg_s_per_lap,
        pred_lap_h1_s: row.best_lap_s,
        pred_lap_h5_s: row.long_run_pace_s,
        pred_lap_h5_hw80_s: null,
        pit_next_lap_prob: null,
      })),
    };
  });

  const activeDriverNum = createMemo(
    () => focusedDriver() ?? caseBundle()?.target_driver_number ?? 81,
  );

  const activeCarFrame = createMemo(() => {
    const fr = currentFrame();
    if (!fr) return null;
    return (
      fr.cars.find((c) => c.driver_number === activeDriverNum()) ??
      fr.cars[0] ??
      null
    );
  });

  const activePracticeDriver = createMemo(() => {
    const pb = practiceBundle();
    const fr = activePracticeFrame();
    const rows = fr?.standings ?? pb?.standings ?? [];
    const baseRow =
      rows.find((r) => r.driver_number === activeDriverNum()) ??
      rows[0] ??
      null;
    if (!baseRow) return null;
    const fullRow = pb?.standings.find(
      (r) => r.driver_number === baseRow.driver_number,
    );
    return {
      ...baseRow,
      long_run_pace_s:
        baseRow.long_run_pace_s ?? fullRow?.long_run_pace_s ?? null,
      long_run_compound:
        baseRow.long_run_compound ?? fullRow?.long_run_compound ?? null,
      long_run_deg_s_per_lap:
        baseRow.long_run_deg_s_per_lap ??
        fullRow?.long_run_deg_s_per_lap ??
        null,
    };
  });

  const qualiStandings = createMemo(() => {
    const all = qualiBundle()?.cutoffs.standings ?? [];
    if (qualiStage() === "Q3") return all.slice(0, 10);
    if (qualiStage() === "Q2") return all.slice(0, 15);
    return all;
  });

  const activeQualiDriver = createMemo(() => {
    const rows = qualiStandings();
    return (
      rows.find((r) => r.driver_number === activeDriverNum()) ?? rows[0] ?? null
    );
  });

  // Synthesize a Lap-0 starting grid frame for the 3D circuit during Pre-race simulation mode.
  const preraceStageFrame = createMemo<LapTimelineFrame | null>(() => {
    const pr = preraceBundle();
    if (!pr || pr.driver_forecasts.length === 0) return null;
    const byGrid = [...pr.driver_forecasts].sort(
      (a, b) => a.grid_position - b.grid_position,
    );
    return {
      lap_number: 1,
      track_status: "GREEN",
      track_temp: 32.0,
      rainfall: pr.sc_forecast.rainfall,
      sc_hazard_next5: pr.sc_forecast.prob_next_5_laps,
      cars: byGrid.map((row, idx) => ({
        driver_number: row.driver_number,
        driver_code: row.driver_code,
        team_name: row.team_name,
        live_position: row.grid_position,
        pit_corrected_position: Math.max(
          1,
          Math.round(row.expected_finish_pos),
        ),
        stops_completed: 0,
        compound: row.start_compound,
        tyre_age: 0,
        gap_to_leader_s: idx * 0.42,
        unserved_penalty_s: 0,
        has_unserved_drive_through: false,
        deg_slope_mean: row.fp2_wear_slope_s,
        pred_lap_h1_s: row.fp2_long_run_pace_s,
        pred_lap_h5_s: row.fp2_long_run_pace_s,
        pred_lap_h5_hw80_s: null,
        pit_next_lap_prob: null,
      })),
    };
  });

  const activePreraceDriver = createMemo(() => {
    const rows = preraceBundle()?.driver_forecasts ?? [];
    return (
      rows.find((r) => r.driver_number === activeDriverNum()) ?? rows[0] ?? null
    );
  });

  const undercutThreat = createMemo(() =>
    activeSession() === "race"
      ? detectUndercutThreat(currentFrame(), activeDriverNum())
      : null,
  );

  const deskGrid = createMemo(() => {
    const b = caseBundle();
    if (!b) return null;
    if (!useCurrentLapGrid() && pitWallMode() === "replay") return b.sim_grid;
    return (
      buildCausalGridAtLap(b, safeLapNumber(), "baseline")?.grid ?? b.sim_grid
    );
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
    return (
      b?.regret_curve.options.find((o) => o.next_compound !== null)
        ?.next_compound ?? "HARD"
    );
  });

  const caseChoices = createMemo(() => {
    const m = manifest();
    if (!m || m.case_studies.length === 0) return FALLBACK_CASES;
    return m.case_studies.map((c) => ({
      slug: c.slug,
      label: `${c.year} ${c.circuit}`,
    }));
  });

  const sessionTitleLabel = createMemo(() => {
    if (activeSession() === "practice")
      return practiceBundle()?.session_name ?? "Practice 2";
    if (activeSession() === "qualifying") return `Qualifying · ${qualiStage()}`;
    if (activeSession() === "prerace") return "Pre-race simulation";
    return "Grand Prix";
  });

  return (
    <div {...stylex.attrs(s.page, isLightTheme() && lightTheme)}>
      <AppShellNav activeRoute="pitwall" floating />

      {/* Full-Viewport Interactive 3D Weekend Hero */}
      <section
        {...stylex.attrs(s.heroStage)}
        aria-label="Live 3D Pit Wall Stage"
      >
        <TrackWebGPUStage
          trackSlug={
            activeSession() === "qualifying"
              ? selectedQualiSlug()
              : selectedCaseSlug()
          }
          frame={
            activeSession() === "race"
              ? currentFrame()
              : activeSession() === "practice"
                ? practiceStageFrame()
                : activeSession() === "prerace"
                  ? preraceStageFrame()
                  : null
          }
          targetDriverNumber={activeDriverNum()}
          camMode={camMode()}
          autoOrbit={autoOrbit()}
          rejoinPitLap={activeSession() === "race" ? rejoinPitLap() : null}
          rejoinDelayS={activeSession() === "race" ? rejoinDelayS() : 0}
          isLightTheme={isLightTheme()}
          fullBleed
          overlayMode={activeSession() === "qualifying" ? "qualifying" : "race"}
          gpsSpline={
            activeSession() === "qualifying" ||
            selectedCaseSlug() === qualiBundle()?.slug
              ? qualiBundle()?.gps_spline
              : undefined
          }
          rivalBubbles={
            activeSession() === "qualifying"
              ? qualiBundle()?.release_window.rival_bubbles
              : undefined
          }
          onModeChange={(m) => setCamMode(m)}
        />

        {/* Top-Left Grand Prix & Weekend Session Header */}
        <div {...stylex.attrs(s.heroHeaderHud)}>
          <h1 {...stylex.attrs(s.heroTitle)}>
            {caseBundle()
              ? `${caseBundle()!.year} ${caseBundle()!.circuit} · ${sessionTitleLabel()}`
              : "Pitwall Live"}
          </h1>
          <div {...stylex.attrs(s.heroSubRow)}>
            <select
              id="case-select"
              aria-label="Select Grand Prix"
              value={selectedCaseSlug()}
              {...stylex.attrs(
                s.raceSelect,
                isLightTheme() && s.raceSelectLight,
              )}
              onChange={(e) => void loadCaseSlug(e.currentTarget.value)}
            >
              <For each={caseChoices()}>
                {(c) => <option value={c.slug}>{c.label}</option>}
              </For>
            </select>

            <div
              {...stylex.attrs(s.segGroup, isLightTheme() && s.segGroupLight)}
              role="group"
              aria-label="Weekend session"
            >
              <button
                id="session-practice-btn"
                type="button"
                aria-pressed={activeSession() === "practice" ? "true" : "false"}
                {...stylex.attrs(
                  s.segBtn,
                  activeSession() === "practice" && s.segBtnActive,
                )}
                onClick={() => switchSession("practice")}
              >
                Practice
              </button>
              <button
                id="session-qualifying-btn"
                type="button"
                aria-pressed={
                  activeSession() === "qualifying" ? "true" : "false"
                }
                {...stylex.attrs(
                  s.segBtn,
                  activeSession() === "qualifying" && s.segBtnActive,
                )}
                onClick={() => switchSession("qualifying")}
              >
                Qualifying
              </button>
              <button
                id="session-prerace-btn"
                type="button"
                aria-pressed={activeSession() === "prerace" ? "true" : "false"}
                {...stylex.attrs(
                  s.segBtn,
                  activeSession() === "prerace" && s.segBtnActive,
                )}
                onClick={() => switchSession("prerace")}
              >
                Pre-race
              </button>
              <button
                id="session-race-btn"
                type="button"
                aria-pressed={activeSession() === "race" ? "true" : "false"}
                {...stylex.attrs(
                  s.segBtn,
                  activeSession() === "race" && s.segBtnActive,
                )}
                onClick={() => switchSession("race")}
              >
                Race
              </button>
            </div>

            <div
              {...stylex.attrs(s.segGroup, isLightTheme() && s.segGroupLight)}
              role="group"
              aria-label="Feed mode"
            >
              <button
                id="mode-replay-btn"
                type="button"
                aria-pressed={pitWallMode() === "replay" ? "true" : "false"}
                {...stylex.attrs(
                  s.segBtn,
                  pitWallMode() === "replay" && s.segBtnPapaya,
                )}
                onClick={() => switchMode("replay")}
              >
                Replay
              </button>
              <button
                id="mode-live-btn"
                type="button"
                aria-pressed={pitWallMode() === "live" ? "true" : "false"}
                {...stylex.attrs(
                  s.segBtn,
                  pitWallMode() === "live" && s.segBtnPapaya,
                )}
                onClick={() => switchMode("live")}
              >
                Live
              </button>
            </div>

            <Show when={activeSession() === "race" && currentFrame()}>
              {(fr) => (
                <>
                  <span
                    {...stylex.attrs(
                      s.statusChip,
                      isLightTheme() && s.statusChipLight,
                    )}
                  >
                    {fr().track_status} · {fr().track_temp.toFixed(1)}°C
                  </span>
                  <Show when={viewMode() === "engineer"}>
                    <span
                      {...stylex.attrs(
                        s.statusChip,
                        isLightTheme() && s.statusChipLight,
                      )}
                    >
                      5-lap Safety Car risk{" "}
                      {fr().sc_hazard_next5 !== null
                        ? `${(fr().sc_hazard_next5! * 100).toFixed(1)}%`
                        : "—"}
                    </span>
                  </Show>
                </>
              )}
            </Show>

            <Show when={undercutThreat()}>
              {(threat) => (
                <span {...stylex.attrs(s.alertChip)}>{threat().label}</span>
              )}
            </Show>
          </div>
        </div>

        {/* Left Floating Official-Style Timing Tower (Adapts to Practice / Qualifying / Race) */}
        <aside
          {...stylex.attrs(s.towerOverlay, isLightTheme() && s.glassLight)}
          aria-label="Live Timing Tower"
        >
          <Show when={activeSession() === "race"}>
            <div {...stylex.attrs(s.towerHead)}>
              <span>
                {pitWallMode() === "live" ? "LIVE" : "RACE"} · LAP{" "}
                {safeLapNumber()}
              </span>
              <span>{viewMode() === "engineer" ? "PIT %" : "TYRE"}</span>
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
                      <span style={{ color: "#8a909e" }}>
                        P{car.live_position}
                      </span>
                      <strong>{car.driver_code}</strong>
                      <span
                        {...stylex.attrs(s.compDot)}
                        style={{
                          "background-color": compoundColor(car.compound),
                        }}
                      >
                        {compoundLetter(car.compound)}
                      </span>
                      <span style={{ color: "#9298a6", "font-size": "11px" }}>
                        {formatTimingGap(car, idx(), allCars, "leader")}
                      </span>
                      <span
                        style={{
                          "text-align": "right",
                          color: isSel ? "#ff4d00" : "#9298a6",
                          "font-size": "11px",
                        }}
                      >
                        {viewMode() === "engineer"
                          ? car.pit_next_lap_prob !== null
                            ? `${(car.pit_next_lap_prob * 100).toFixed(0)}%`
                            : "—"
                          : `${car.tyre_age}L`}
                      </span>
                    </button>
                  );
                }}
              </For>
            </div>
          </Show>

          <Show when={activeSession() === "practice"}>
            <div {...stylex.attrs(s.towerHead)}>
              <span>
                {practiceBundle()?.session_name ?? "FP2"} ·{" "}
                {activePracticeFrame()?.elapsed_min ?? 60}m
              </span>
              <span>{viewMode() === "engineer" ? "LONG RUN" : "LAPS"}</span>
            </div>
            <div {...stylex.attrs(s.towerList)}>
              <For each={activePracticeFrame()?.standings ?? []}>
                {(row, idx) => {
                  const isSel = row.driver_number === activeDriverNum();
                  return (
                    <button
                      type="button"
                      {...stylex.attrs(s.towerRow, isSel && s.towerRowTarget)}
                      onClick={() => setFocusedDriver(row.driver_number)}
                    >
                      <span style={{ color: "#8a909e" }}>P{row.position}</span>
                      <strong>{row.driver_code}</strong>
                      <span
                        {...stylex.attrs(s.compDot)}
                        style={{
                          "background-color": compoundColor(row.best_compound),
                        }}
                      >
                        {compoundLetter(row.best_compound)}
                      </span>
                      <span style={{ color: "#9298a6", "font-size": "11px" }}>
                        {idx() === 0
                          ? fmtSecLap(row.best_lap_s)
                          : `+${row.gap_to_best_s.toFixed(3)}`}
                      </span>
                      <span
                        style={{
                          "text-align": "right",
                          color: isSel ? "#ff4d00" : "#9298a6",
                          "font-size": "11px",
                        }}
                      >
                        {viewMode() === "engineer" &&
                        row.long_run_pace_s !== null
                          ? `${row.long_run_pace_s.toFixed(1)}s`
                          : `${row.laps_completed}L`}
                      </span>
                    </button>
                  );
                }}
              </For>
            </div>
          </Show>

          <Show when={activeSession() === "qualifying"}>
            <div {...stylex.attrs(s.towerHead)}>
              <span>QUALIFYING · {qualiStage()}</span>
              <span>{viewMode() === "engineer" ? "P(Q3)" : "SETS"}</span>
            </div>
            <div {...stylex.attrs(s.towerList)}>
              <For each={qualiStandings()}>
                {(row, idx) => {
                  const isSel = row.driver_number === activeDriverNum();
                  const isCutoff =
                    (qualiStage() === "Q1" && row.position === 15) ||
                    (qualiStage() === "Q2" && row.position === 10);
                  return (
                    <button
                      type="button"
                      {...stylex.attrs(
                        s.towerRow,
                        isSel && s.towerRowTarget,
                        isCutoff && s.cutoffRow,
                      )}
                      onClick={() => setFocusedDriver(row.driver_number)}
                    >
                      <span style={{ color: "#8a909e" }}>P{row.position}</span>
                      <strong>{row.driver_code}</strong>
                      <span
                        {...stylex.attrs(s.compDot)}
                        style={{ "background-color": compoundColor("SOFT") }}
                      >
                        S
                      </span>
                      <span style={{ color: "#9298a6", "font-size": "11px" }}>
                        {idx() === 0
                          ? fmtSecLap(row.best_lap_s)
                          : `+${row.gap_to_pole_s.toFixed(3)}`}
                      </span>
                      <span
                        style={{
                          "text-align": "right",
                          color: isSel ? "#ff4d00" : "#9298a6",
                          "font-size": "11px",
                        }}
                      >
                        {viewMode() === "engineer"
                          ? `${Math.round(row.prob_advance_q3 * 100)}%`
                          : `${row.soft_sets_used}S`}
                      </span>
                    </button>
                  );
                }}
              </For>
            </div>
          </Show>

          <Show when={activeSession() === "prerace"}>
            <div {...stylex.attrs(s.towerHead)}>
              <span>PRE-RACE · {preraceBundle()?.total_laps ?? 57}L</span>
              <span>{viewMode() === "engineer" ? "WIN %" : "EXP PTS"}</span>
            </div>
            <div {...stylex.attrs(s.towerList)}>
              <For each={preraceBundle()?.driver_forecasts ?? []}>
                {(row, idx) => {
                  const isSel = row.driver_number === activeDriverNum();
                  return (
                    <button
                      type="button"
                      {...stylex.attrs(s.towerRow, isSel && s.towerRowTarget)}
                      onClick={() => setFocusedDriver(row.driver_number)}
                    >
                      <span style={{ color: "#8a909e" }}>P{idx() + 1}</span>
                      <strong>{row.driver_code}</strong>
                      <span
                        {...stylex.attrs(s.compDot)}
                        style={{
                          "background-color": compoundColor(row.start_compound),
                        }}
                      >
                        {compoundLetter(row.start_compound)}
                      </span>
                      <span style={{ color: "#9298a6", "font-size": "11px" }}>
                        G{row.grid_position}
                      </span>
                      <span
                        style={{
                          "text-align": "right",
                          color: isSel ? "#ff4d00" : "#9298a6",
                          "font-size": "11px",
                        }}
                      >
                        {viewMode() === "engineer"
                          ? `${(row.prob_win * 100).toFixed(0)}%`
                          : `${row.expected_points.toFixed(1)}p`}
                      </span>
                    </button>
                  );
                }}
              </For>
            </div>
          </Show>
        </aside>

        {/* Right Floating Driver Focus HUD (Session + Broadcast/Engineer Adaptive) */}
        <Show when={activeSession() === "race" && activeCarFrame()}>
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
                <Show when={viewMode() === "engineer"}>
                  <span
                    style={{
                      "font-family": "var(--font-mono)",
                      "font-size": "11px",
                      color: "#9298a6",
                    }}
                  >
                    vP{car().pit_corrected_position}
                  </span>
                </Show>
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
                  <div {...stylex.attrs(s.hudLabel)}>Tyre age</div>
                  <div {...stylex.attrs(s.hudVal)}>
                    {car().compound} · {car().tyre_age}L
                  </div>
                </div>
                <div>
                  <div {...stylex.attrs(s.hudLabel)}>Stops completed</div>
                  <div {...stylex.attrs(s.hudVal)}>{car().stops_completed}</div>
                </div>
                <Show when={viewMode() === "engineer"}>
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
                </Show>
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

        <Show when={activeSession() === "practice" && activePracticeDriver()}>
          {(drv) => (
            <aside
              {...stylex.attrs(s.rightHud, isLightTheme() && s.glassLight)}
              aria-label="Practice Driver Telemetry"
            >
              <div {...stylex.attrs(s.hudDriverTitle)}>
                <span
                  style={{
                    "font-family": "var(--font-mono)",
                    "font-size": "11px",
                    color: "#ff4d00",
                  }}
                >
                  CAR #{drv().driver_number} · {drv().team_name}
                </span>
                <span
                  style={{
                    "font-family": "var(--font-mono)",
                    "font-size": "11px",
                    color: "#9298a6",
                  }}
                >
                  {drv().laps_completed} laps
                </span>
              </div>
              <div {...stylex.attrs(s.hudBigStat)}>
                {drv().driver_code} · P{drv().position}
              </div>
              <div {...stylex.attrs(s.hudCallBox)}>
                <div {...stylex.attrs(s.hudCallStamp)}>
                  {fmtSecLap(drv().best_lap_s)}
                </div>
                <div {...stylex.attrs(s.hudCallMeta)}>
                  Best on {drv().best_compound} · Top speed{" "}
                  {drv().top_speed_kph
                    ? `${drv().top_speed_kph!.toFixed(0)} kph`
                    : "—"}
                </div>
              </div>
              <div {...stylex.attrs(s.hudMetaGrid)}>
                <div>
                  <div {...stylex.attrs(s.hudLabel)}>Best sectors</div>
                  <div {...stylex.attrs(s.hudVal)}>
                    {drv().best_s1_s?.toFixed(1) ?? "—"} /{" "}
                    {drv().best_s2_s?.toFixed(1) ?? "—"} /{" "}
                    {drv().best_s3_s?.toFixed(1) ?? "—"}
                  </div>
                </div>
                <div>
                  <div {...stylex.attrs(s.hudLabel)}>Gap to P1</div>
                  <div {...stylex.attrs(s.hudVal)}>
                    {drv().gap_to_best_s === 0
                      ? "Leader"
                      : `+${drv().gap_to_best_s.toFixed(3)}s`}
                  </div>
                </div>
                <Show when={viewMode() === "engineer"}>
                  <div>
                    <div {...stylex.attrs(s.hudLabel)}>Long-run pace</div>
                    <div {...stylex.attrs(s.hudVal)}>
                      {drv().long_run_pace_s !== null
                        ? `${fmtSecLap(drv().long_run_pace_s)} (${drv().long_run_compound})`
                        : "Short runs only"}
                    </div>
                  </div>
                  <div>
                    <div {...stylex.attrs(s.hudLabel)}>FP2 wear slope</div>
                    <div {...stylex.attrs(s.hudVal)}>
                      {drv().long_run_deg_s_per_lap !== null
                        ? `${drv().long_run_deg_s_per_lap! >= 0 ? "+" : ""}${drv().long_run_deg_s_per_lap!.toFixed(3)} s/L`
                        : "—"}
                    </div>
                  </div>
                </Show>
              </div>
              <a href="#practice-desk" {...stylex.attrs(s.papayaBtn)}>
                View long-run pace table
              </a>
            </aside>
          )}
        </Show>

        <Show when={activeSession() === "qualifying" && activeQualiDriver()}>
          {(drv) => (
            <aside
              {...stylex.attrs(s.rightHud, isLightTheme() && s.glassLight)}
              aria-label="Qualifying Driver Telemetry"
            >
              <div {...stylex.attrs(s.hudDriverTitle)}>
                <span
                  style={{
                    "font-family": "var(--font-mono)",
                    "font-size": "11px",
                    color: "#ff4d00",
                  }}
                >
                  CAR #{drv().driver_number} · {drv().team_name}
                </span>
                <span
                  style={{
                    "font-family": "var(--font-mono)",
                    "font-size": "11px",
                    color: "#9298a6",
                  }}
                >
                  {drv().soft_sets_used} Soft sets
                </span>
              </div>
              <div {...stylex.attrs(s.hudBigStat)}>
                {drv().driver_code} · P{drv().position}
              </div>
              <div {...stylex.attrs(s.hudCallBox)}>
                <div {...stylex.attrs(s.hudCallStamp)}>
                  Release +
                  {qualiBundle()?.release_window.optimal_release_offset_s ?? 0}s
                </div>
                <div {...stylex.attrs(s.hudCallMeta)}>
                  Clean-air score{" "}
                  {(
                    qualiBundle()?.release_window.optimal_clean_air_score ?? 0
                  ).toFixed(0)}
                  /100 · {drv().tyre_advice}
                </div>
              </div>
              <div {...stylex.attrs(s.hudMetaGrid)}>
                <div>
                  <div {...stylex.attrs(s.hudLabel)}>Best lap</div>
                  <div {...stylex.attrs(s.hudVal)}>
                    {fmtSecLap(drv().best_lap_s)}
                  </div>
                </div>
                <div>
                  <div {...stylex.attrs(s.hudLabel)}>Gap to pole</div>
                  <div {...stylex.attrs(s.hudVal)}>
                    {drv().gap_to_pole_s === 0
                      ? "Pole"
                      : `+${drv().gap_to_pole_s.toFixed(3)}s`}
                  </div>
                </div>
                <Show when={viewMode() === "engineer"}>
                  <div>
                    <div {...stylex.attrs(s.hudLabel)}>Q3 / Pole odds</div>
                    <div {...stylex.attrs(s.hudVal)}>
                      {Math.round(drv().prob_advance_q3 * 100)}% /{" "}
                      {Math.round(drv().prob_pole * 100)}%
                    </div>
                  </div>
                  <div>
                    <div {...stylex.attrs(s.hudLabel)}>Track evolution</div>
                    <div {...stylex.attrs(s.hudVal)}>
                      {(
                        qualiBundle()?.track_evolution.slope_s_per_min ?? 0
                      ).toFixed(4)}{" "}
                      s/m
                    </div>
                  </div>
                </Show>
              </div>
              <Link to="/qualifying" {...stylex.attrs(s.papayaBtn)}>
                Open 20Hz corner telemetry
              </Link>
            </aside>
          )}
        </Show>

        <Show when={activeSession() === "prerace" && activePreraceDriver()}>
          {(drv) => (
            <aside
              {...stylex.attrs(s.rightHud, isLightTheme() && s.glassLight)}
              aria-label="Pre-race Driver Projection"
            >
              <div {...stylex.attrs(s.hudDriverTitle)}>
                <span
                  style={{
                    "font-family": "var(--font-mono)",
                    "font-size": "11px",
                    color: "#ff4d00",
                  }}
                >
                  CAR #{drv().driver_number} · {drv().team_name}
                </span>
                <span
                  style={{
                    "font-family": "var(--font-mono)",
                    "font-size": "11px",
                    color: "#9298a6",
                  }}
                >
                  Grid P{drv().grid_position}
                </span>
              </div>
              <div {...stylex.attrs(s.hudBigStat)}>
                {drv().driver_code} · E[P{drv().expected_finish_pos.toFixed(1)}]
              </div>
              <div {...stylex.attrs(s.hudCallBox)}>
                <div {...stylex.attrs(s.hudCallStamp)}>
                  Win {(drv().prob_win * 100).toFixed(1)}% · Podium{" "}
                  {(drv().prob_podium * 100).toFixed(0)}%
                </div>
                <div {...stylex.attrs(s.hudCallMeta)}>
                  Start {drv().start_compound} · Expected{" "}
                  {drv().expected_points.toFixed(1)} pts
                </div>
              </div>
              <div {...stylex.attrs(s.hudMetaGrid)}>
                <div>
                  <div {...stylex.attrs(s.hudLabel)}>Finish band</div>
                  <div {...stylex.attrs(s.hudVal)}>
                    P{drv().p10_finish_pos} to P{drv().p90_finish_pos}
                  </div>
                </div>
                <div>
                  <div {...stylex.attrs(s.hudLabel)}>Points chance</div>
                  <div {...stylex.attrs(s.hudVal)}>
                    {(drv().prob_points * 100).toFixed(0)}%
                  </div>
                </div>
                <Show when={viewMode() === "engineer"}>
                  <div>
                    <div {...stylex.attrs(s.hudLabel)}>FP2 wear slope</div>
                    <div {...stylex.attrs(s.hudVal)}>
                      {drv().fp2_wear_slope_s >= 0 ? "+" : ""}
                      {drv().fp2_wear_slope_s.toFixed(3)} s/L
                    </div>
                  </div>
                  <div>
                    <div {...stylex.attrs(s.hudLabel)}>Lap-0 SC odds</div>
                    <div {...stylex.attrs(s.hudVal)}>
                      {preraceBundle()
                        ? `${(preraceBundle()!.sc_forecast.prob_any_remaining * 100).toFixed(0)}%`
                        : "—"}
                    </div>
                  </div>
                </Show>
              </div>
              <a href="#prerace-desk" {...stylex.attrs(s.papayaBtn)}>
                Open full GP forecast
              </a>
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
              {...stylex.attrs(
                s.camBtn,
                camMode() === "chase" && s.camBtnActive,
              )}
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

          <Show when={activeSession() === "race" && caseBundle()}>
            {(b) => (
              <div {...stylex.attrs(s.scrubberRow)}>
                <span
                  class="mono"
                  style={{
                    "font-size": "12px",
                    "font-weight": "700",
                    "white-space": "nowrap",
                  }}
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

          <Show when={activeSession() === "practice" && practiceBundle()}>
            {(pb) => (
              <div {...stylex.attrs(s.scrubberRow)}>
                <span
                  class="mono"
                  style={{
                    "font-size": "12px",
                    "font-weight": "700",
                    "white-space": "nowrap",
                  }}
                >
                  FP2 {activePracticeFrame()?.elapsed_min ?? pb().duration_min}{" "}
                  / {pb().duration_min}m
                </span>
                <input
                  id="practice-scrubber"
                  type="range"
                  min="0"
                  max={String(Math.max(0, pb().timeline.length - 1))}
                  value={String(practiceStepIdx())}
                  aria-label="Practice session minute scrubber"
                  onInput={(e) =>
                    setPracticeStepIdx(Number(e.currentTarget.value))
                  }
                />
              </div>
            )}
          </Show>

          <Show when={activeSession() === "qualifying"}>
            <div
              {...stylex.attrs(s.dockGroup)}
              style={{ "justify-content": "center" }}
            >
              <For each={["Q1", "Q2", "Q3"] as const}>
                {(st) => (
                  <button
                    type="button"
                    {...stylex.attrs(
                      s.camBtn,
                      qualiStage() === st && s.camBtnActive,
                    )}
                    onClick={() => setQualiStage(st)}
                  >
                    {st}
                  </button>
                )}
              </For>
            </div>
          </Show>

          <Show when={activeSession() === "prerace" && preraceBundle()}>
            {(pr) => (
              <div
                {...stylex.attrs(s.dockGroup)}
                style={{ "justify-content": "center" }}
              >
                <span
                  class="mono"
                  style={{
                    "font-size": "12px",
                    "font-weight": "700",
                    "white-space": "nowrap",
                  }}
                >
                  LAP 0 TO {pr().total_laps} · {pr().n_rollouts} ROLLOUTS
                </span>
              </div>
            )}
          </Show>

          <Show
            when={
              activeSession() === "qualifying" || activeSession() === "prerace"
            }
            fallback={
              <Show
                when={pitWallMode() === "live"}
                fallback={
                  <Show
                    when={activeSession() === "race" && caseBundle()}
                    fallback={
                      <button
                        type="button"
                        {...stylex.attrs(s.camBtn)}
                        onClick={() =>
                          setPracticeStepIdx(
                            Math.max(
                              0,
                              (practiceBundle()?.timeline.length ?? 1) - 1,
                            ),
                          )
                        }
                      >
                        Full session
                      </button>
                    }
                  >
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
                      if (activeSession() === "practice") {
                        const maxIdx = Math.max(
                          0,
                          (practiceBundle()?.timeline.length ?? 1) - 1,
                        );
                        setPracticeStepIdx((i) => Math.min(maxIdx, i + 1));
                      } else {
                        const maxL = caseBundle()?.total_laps ?? 57;
                        const next = Math.min(maxL, liveLap() + 1);
                        setLiveLap(next);
                        setLapNumber(next);
                      }
                    }}
                  >
                    {activeSession() === "practice" ? "+5m" : "+1 lap"}
                  </button>
                  <button
                    type="button"
                    {...stylex.attrs(s.camBtn)}
                    onClick={() =>
                      setLivePaceMs((ms) =>
                        ms === 1800 ? 900 : ms === 900 ? 3500 : 1800,
                      )
                    }
                  >
                    {livePaceMs() === 900
                      ? "Fast"
                      : livePaceMs() === 3500
                        ? "Slow"
                        : "1x"}
                  </button>
                </div>
              </Show>
            }
          >
            <Show
              when={activeSession() === "prerace"}
              fallback={
                <Link to="/qualifying" {...stylex.attrs(s.camBtn)}>
                  20Hz telemetry
                </Link>
              }
            >
              <a href="#prerace-desk" {...stylex.attrs(s.camBtn)}>
                Full forecast
              </a>
            </Show>
          </Show>
        </div>
      </section>

      {/* Below-the-Fold Session-Scoped Desk */}
      <main id="strategy-desk" {...stylex.attrs(s.deskWrap)}>
        <Show when={storeError()}>
          <div
            style={{
              color: "#ff2e4c",
              "font-family": "var(--font-mono)",
              "font-size": "13px",
            }}
          >
            {storeError()}
          </div>
        </Show>

        {/* RACE SESSION DESK */}
        <Show when={activeSession() === "race" && caseBundle()}>
          {(b) => (
            <>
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
                onJumpToLap={(lap) =>
                  setLapNumber(Math.min(lap, effectiveMaxLap()))
                }
              />

              <LiveRaceForecastPanel
                bundle={b()}
                scModel={scTimingModel()}
                currentLap={safeLapNumber()}
                activeScenario={activeScenario()}
                viewMode={viewMode()}
                targetDriverNumber={activeDriverNum()}
                onSelectDriver={(dn) => setFocusedDriver(dn)}
                onSwitchEngineer={() => setViewMode("engineer")}
              />

              <SafetyCarForecastPanel
                model={scTimingModel()}
                circuit={b().circuit}
                currentLap={safeLapNumber()}
                totalLaps={b().total_laps}
                framesUpToLap={b().lap_timeline.filter(
                  (f) => f.lap_number <= safeLapNumber(),
                )}
                rainfallNow={currentFrame()?.rainfall ?? 0}
              />

              <Show
                when={viewMode() === "engineer"}
                fallback={
                  <div {...stylex.attrs(s.unlockBanner)}>
                    <div>
                      <strong
                        style={{
                          "font-family": "var(--font-display)",
                          "font-size": "16px",
                        }}
                      >
                        Engineer view unlocks full strategy solvers
                      </strong>
                      <p
                        style={{
                          margin: "4px 0 0",
                          color: "#9298a6",
                          "font-size": "13.5px",
                        }}
                      >
                        Switch to Engineer view for the 20-car Monte Carlo
                        sensitivity sliders, two-car Nash payoff matrix, and
                        5-lap causal Kalman forecast chart.
                      </p>
                    </div>
                    <button
                      type="button"
                      {...stylex.attrs(s.editorialLink)}
                      style={{ background: "transparent", cursor: "pointer" }}
                      onClick={() => setViewMode("engineer")}
                    >
                      Switch to Engineer view
                    </button>
                  </div>
                }
              >
                <section
                  style={{
                    display: "flex",
                    "flex-direction": "column",
                    gap: "22px",
                  }}
                >
                  <RaceTraceChart
                    bundle={b()}
                    currentLap={safeLapNumber()}
                    targetDriverNumber={activeDriverNum()}
                    onSelectDriver={(dn) => setFocusedDriver(dn)}
                    onSelectRejoinOverlay={(lap, delay) => {
                      setRejoinPitLap(lap);
                      setRejoinDelayS(delay);
                    }}
                  />

                  <StrategyDeskPanel
                    bundle={b()}
                    practiceBundle={practiceBundle()}
                    qualiBundle={qualiBundle()}
                    currentLap={safeLapNumber()}
                    targetDriverNumber={activeDriverNum()}
                    onSelectDriver={(dn) => setFocusedDriver(dn)}
                  />

                  <EngineerTimingBoard
                    bundle={b()}
                    practiceBundle={practiceBundle()}
                    qualiBundle={qualiBundle()}
                    liveForecast={null}
                    currentLap={safeLapNumber()}
                    targetDriverNumber={activeDriverNum()}
                    onSelectDriver={(dn) => setFocusedDriver(dn)}
                    onJumpToLap={(lap) =>
                      setLapNumber(Math.min(lap, effectiveMaxLap()))
                    }
                  />
                </section>

                <section
                  style={{
                    display: "flex",
                    "flex-direction": "column",
                    gap: "22px",
                  }}
                >
                  <div {...stylex.attrs(s.bandHead)}>
                    <div>
                      <h2 {...stylex.attrs(s.bandTitle)}>
                        Pit-window simulation and undercut game theory
                      </h2>
                      <p {...stylex.attrs(s.bandLead)}>
                        Pitting one lap early gives fresh tyres to pass the car
                        ahead. That undercut fails if pit-lane loss drops you
                        behind midfield traffic. The 20-car simulator below
                        replays the remaining laps under shared random
                        scenarios, then solves the Stackelberg and Nash pit game
                        against your nearest rival.
                      </p>
                    </div>
                    <div {...stylex.attrs(s.gridToggleRow)}>
                      <Show when={pitWallMode() === "replay"}>
                        <button
                          type="button"
                          {...stylex.attrs(
                            s.camBtn,
                            useCurrentLapGrid() && s.camBtnActive,
                          )}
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
                    actualPitLap={
                      pitWallMode() === "replay" ? b().actual_pit_lap : null
                    }
                    onSelectPitLap={(lap, delay) => {
                      setRejoinPitLap(lap);
                      setRejoinDelayS(delay);
                    }}
                  />

                  <NashDuelPanel
                    grid={deskGrid()}
                    defaultEgoNumber={activeDriverNum()}
                  />
                </section>

                <section
                  style={{
                    display: "flex",
                    "flex-direction": "column",
                    gap: "22px",
                  }}
                >
                  <div {...stylex.attrs(s.bandHead)}>
                    <div>
                      <h2 {...stylex.attrs(s.bandTitle)}>
                        5-lap causal pace forecast and adaptive uncertainty
                      </h2>
                      <p {...stylex.attrs(s.bandLead)}>
                        Pitwall locked in every forecast on this chart 5 laps
                        before {b().target_driver_code} ran that lap. The ML-1
                        model corrects a recursive Kalman pace filter with
                        residual gradient-boosted trees. OnlineACI widens or
                        tightens the shaded 80% band after each lap as track
                        grip shifts.
                      </p>
                    </div>
                    <Link to="/learn" {...stylex.attrs(s.editorialLink)}>
                      Read the first-principles guide
                    </Link>
                  </div>

                  <ScoredPaceChart
                    points={visibleScoredPoints()}
                    decisionLap={
                      pitWallMode() === "live"
                        ? safeLapNumber()
                        : b().decision_lap
                    }
                    circuit={b().circuit}
                  />
                </section>
              </Show>
            </>
          )}
        </Show>

        {/* PRACTICE SESSION DESK */}
        <Show when={activeSession() === "practice"}>
          <PracticeDesk
            bundle={practiceBundle()}
            viewMode={viewMode()}
            onSwitchEngineer={() => setViewMode("engineer")}
          />
        </Show>

        {/* PRE-RACE FULL GP SIMULATION DESK */}
        <Show when={activeSession() === "prerace"}>
          <PreRaceForecastPanel
            bundle={preraceBundle()}
            scModel={scTimingModel()}
            viewMode={viewMode()}
            onBundleUpdate={(next) => setPreraceBundle(next)}
            onSwitchEngineer={() => setViewMode("engineer")}
          />
        </Show>

        {/* QUALIFYING SESSION DESK */}
        <Show when={activeSession() === "qualifying"}>
          <QualifyingCallSheet
            bundle={qualiBundle()}
            onJumpToCorner={() => {
              window.location.href = "/qualifying";
            }}
          />
          <Show
            when={viewMode() === "engineer"}
            fallback={
              <div {...stylex.attrs(s.unlockBanner)}>
                <div>
                  <strong
                    style={{
                      "font-family": "var(--font-display)",
                      "font-size": "16px",
                    }}
                  >
                    Engineer view unlocks Q3 release windows and track evolution
                  </strong>
                  <p
                    style={{
                      margin: "4px 0 0",
                      color: "#9298a6",
                      "font-size": "13.5px",
                    }}
                  >
                    Switch to Engineer view for the 120-second Q3 clean-air slot
                    grid, within-driver Huber evolution curve, and Q1, Q2, and
                    Q3 advancement probabilities.
                  </p>
                </div>
                <button
                  type="button"
                  {...stylex.attrs(s.editorialLink)}
                  style={{ background: "transparent", cursor: "pointer" }}
                  onClick={() => setViewMode("engineer")}
                >
                  Switch to Engineer view
                </button>
              </div>
            }
          >
            <QualifyingPanel
              bundle={qualiBundle()}
              qualiSlug={selectedQualiSlug()}
              onSelectQualiSlug={(slug) => void loadQualiSlug(slug)}
            />
          </Show>
        </Show>
      </main>
    </div>
  );
}
