import { createSignal } from "solid-js";
import type {
  BenchmarkManifestBundle,
  CaseStudyAuditBundle,
  LapTimelineFrame,
  LiveStatusResponse,
  PitWallMode,
  PracticeIntelligenceBundle,
  PreRaceSimulationBundle,
  QualifyingIntelligenceBundle,
  SCTimingModelBundle,
  ViewMode,
  WeekendSessionKind,
} from "../types";
import {
  fetchCaseStudyBundle,
  fetchLiveStatus,
  fetchManifestBundle,
  fetchPracticeBundle,
  fetchPreRaceBundle,
  fetchQualifyingBundle,
  fetchSCTimingModel,
  probeLiveReplayServer,
} from "./raceBundles";

const [selectedCaseSlug, setSelectedCaseSlug] = createSignal("2025_sakhir");
const [selectedQualiSlug, setSelectedQualiSlug] = createSignal("2025_sakhir");
const [activeSession, setActiveSession] =
  createSignal<WeekendSessionKind>("race");
const [viewMode, setViewMode] = createSignal<ViewMode>("broadcast");
const [pitWallMode, setPitWallMode] = createSignal<PitWallMode>("replay");
const [manifest, setManifest] = createSignal<BenchmarkManifestBundle | null>(
  null,
);
const [caseBundle, setCaseBundle] = createSignal<CaseStudyAuditBundle | null>(
  null,
);
const [practiceBundle, setPracticeBundle] =
  createSignal<PracticeIntelligenceBundle | null>(null);
const [preraceBundle, setPreraceBundle] =
  createSignal<PreRaceSimulationBundle | null>(null);
const [qualiBundle, setQualiBundle] =
  createSignal<QualifyingIntelligenceBundle | null>(null);
const [scTimingModel, setScTimingModel] =
  createSignal<SCTimingModelBundle | null>(null);
const [liveRaceCount, setLiveRaceCount] = createSignal<number | null>(null);
const [liveStatus, setLiveStatus] = createSignal<LiveStatusResponse | null>(
  null,
);
const [liveOpenF1Frame, setLiveOpenF1Frame] =
  createSignal<LapTimelineFrame | null>(null);
const [storeError, setStoreError] = createSignal<string | null>(null);

let bootPromise: Promise<void> | null = null;
const caseCache = new Map<string, CaseStudyAuditBundle>();
const practiceCache = new Map<string, PracticeIntelligenceBundle>();
const preraceCache = new Map<string, PreRaceSimulationBundle>();
const qualiCache = new Map<string, QualifyingIntelligenceBundle>();

export async function ensurePitWallData(): Promise<void> {
  if (!bootPromise) {
    bootPromise = (async () => {
      try {
        const [m, liveN, status, scModel] = await Promise.all([
          fetchManifestBundle(),
          probeLiveReplayServer(),
          fetchLiveStatus(),
          fetchSCTimingModel(),
        ]);
        setManifest(m);
        setLiveRaceCount(liveN);
        setLiveStatus(status);
        setScTimingModel(scModel);
        if (
          status?.state === "live_active" &&
          status.active_session?.session_category
        ) {
          setActiveSession(status.active_session.session_category);
          setPitWallMode("live");
        }
        await Promise.all([
          loadCaseSlug(selectedCaseSlug(), m),
          loadQualiSlug(selectedQualiSlug()),
        ]);
      } catch (err) {
        setStoreError(err instanceof Error ? err.message : String(err));
      }
    })();
  }
  await bootPromise;
}

export async function loadPracticeSlug(slug: string): Promise<void> {
  const cached = practiceCache.get(slug);
  if (cached) {
    setPracticeBundle(cached);
    return;
  }
  try {
    const pb = await fetchPracticeBundle(slug);
    practiceCache.set(slug, pb);
    setPracticeBundle(pb);
  } catch {
    // Non-fatal if practice bundle is missing for a custom slug
  }
}

export async function loadPreRaceSlug(slug: string): Promise<void> {
  const cached = preraceCache.get(slug);
  if (cached) {
    setPreraceBundle(cached);
    return;
  }
  try {
    const pr = await fetchPreRaceBundle(slug);
    preraceCache.set(slug, pr);
    setPreraceBundle(pr);
  } catch {
    // Non-fatal if pre-race bundle is missing for a custom slug
  }
}

export async function loadCaseSlug(
  slug: string,
  mOverride?: BenchmarkManifestBundle | null,
): Promise<void> {
  setSelectedCaseSlug(slug);
  void loadPracticeSlug(slug);
  void loadPreRaceSlug(slug);
  if (slug === "2025_sakhir" || slug === "2025_silverstone") {
    void loadQualiSlug(slug);
  }
  const cached = caseCache.get(slug);
  if (cached) {
    setCaseBundle(cached);
    return;
  }
  try {
    const b = await fetchCaseStudyBundle(slug, mOverride ?? manifest());
    caseCache.set(slug, b);
    setCaseBundle(b);
    setStoreError(null);
  } catch (err) {
    setStoreError(err instanceof Error ? err.message : String(err));
  }
}

export async function loadQualiSlug(slug: string): Promise<void> {
  const normalized =
    slug === "2025_silverstone" ? "2025_silverstone" : "2025_sakhir";
  setSelectedQualiSlug(normalized);
  const cached = qualiCache.get(normalized);
  if (cached) {
    setQualiBundle(cached);
    return;
  }
  try {
    const qb = await fetchQualifyingBundle(normalized);
    qualiCache.set(normalized, qb);
    setQualiBundle(qb);
  } catch {
    // Non-fatal if qualifying cache missing
  }
}

export {
  activeSession,
  caseBundle,
  liveOpenF1Frame,
  liveRaceCount,
  liveStatus,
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
};
