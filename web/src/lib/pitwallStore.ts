import { createSignal } from "solid-js";
import type {
  BenchmarkManifestBundle,
  CaseStudyAuditBundle,
  QualifyingIntelligenceBundle,
} from "../types";
import {
  fetchCaseStudyBundle,
  fetchManifestBundle,
  fetchQualifyingBundle,
  probeLiveReplayServer,
} from "./raceBundles";

const [selectedCaseSlug, setSelectedCaseSlug] = createSignal("2025_sakhir");
const [selectedQualiSlug, setSelectedQualiSlug] = createSignal("2025_sakhir");
const [manifest, setManifest] = createSignal<BenchmarkManifestBundle | null>(null);
const [caseBundle, setCaseBundle] = createSignal<CaseStudyAuditBundle | null>(null);
const [qualiBundle, setQualiBundle] = createSignal<QualifyingIntelligenceBundle | null>(null);
const [liveRaceCount, setLiveRaceCount] = createSignal<number | null>(null);
const [storeError, setStoreError] = createSignal<string | null>(null);

let bootPromise: Promise<void> | null = null;
const caseCache = new Map<string, CaseStudyAuditBundle>();
const qualiCache = new Map<string, QualifyingIntelligenceBundle>();

export async function ensurePitWallData(): Promise<void> {
  if (!bootPromise) {
    bootPromise = (async () => {
      try {
        const [m, liveN] = await Promise.all([fetchManifestBundle(), probeLiveReplayServer()]);
        setManifest(m);
        setLiveRaceCount(liveN);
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

export async function loadCaseSlug(
  slug: string,
  mOverride?: BenchmarkManifestBundle | null,
): Promise<void> {
  setSelectedCaseSlug(slug);
  const cached = caseCache.get(slug);
  if (cached) {
    setCaseBundle(cached);
    if (slug === "2025_sakhir" || slug === "2025_silverstone") {
      void loadQualiSlug(slug);
    }
    return;
  }
  try {
    const b = await fetchCaseStudyBundle(slug, mOverride ?? manifest());
    caseCache.set(slug, b);
    setCaseBundle(b);
    setStoreError(null);
    if (slug === "2025_sakhir" || slug === "2025_silverstone") {
      void loadQualiSlug(slug);
    }
  } catch (err) {
    setStoreError(err instanceof Error ? err.message : String(err));
  }
}

export async function loadQualiSlug(slug: string): Promise<void> {
  const normalized = slug === "2025_silverstone" ? "2025_silverstone" : "2025_sakhir";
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
  caseBundle,
  liveRaceCount,
  manifest,
  qualiBundle,
  selectedCaseSlug,
  selectedQualiSlug,
  storeError,
};
