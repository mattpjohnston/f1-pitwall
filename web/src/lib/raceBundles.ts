import type {
  BenchmarkManifestBundle,
  CaseStudyAuditBundle,
  DryCompound,
  LiveStatusResponse,
  PracticeIntelligenceBundle,
  PreRaceSimulationBundle,
  QualifyingIntelligenceBundle,
  SCTimingModelBundle,
} from "../types";

export async function fetchManifestBundle(): Promise<BenchmarkManifestBundle> {
  const resp = await fetch("/bundles/benchmark_manifest.json");
  if (!resp.ok)
    throw new Error(`HTTP ${resp.status} loading benchmark_manifest.json`);
  return (await resp.json()) as BenchmarkManifestBundle;
}

export async function fetchCaseStudyBundle(
  slug: string,
  manifest: BenchmarkManifestBundle | null,
): Promise<CaseStudyAuditBundle> {
  const entry = manifest?.case_studies.find((c) => c.slug === slug);
  const filename = entry?.filename ?? `case_${slug}.json`;
  const resp = await fetch(`/bundles/${filename}`);
  if (!resp.ok) throw new Error(`HTTP ${resp.status} loading ${filename}`);
  return (await resp.json()) as CaseStudyAuditBundle;
}

export async function fetchQualifyingBundle(
  slug: string,
): Promise<QualifyingIntelligenceBundle> {
  const normalized =
    slug === "2025_silverstone" ? "2025_silverstone" : "2025_sakhir";
  const resp = await fetch(`/bundles/quali_${normalized}.json`);
  if (!resp.ok)
    throw new Error(`HTTP ${resp.status} loading quali_${normalized}.json`);
  return (await resp.json()) as QualifyingIntelligenceBundle;
}

export async function fetchPracticeBundle(
  slug: string,
): Promise<PracticeIntelligenceBundle> {
  const resp = await fetch(`/bundles/practice_${slug}.json`);
  if (!resp.ok)
    throw new Error(`HTTP ${resp.status} loading practice_${slug}.json`);
  return (await resp.json()) as PracticeIntelligenceBundle;
}

export async function fetchPreRaceBundle(
  slug: string,
): Promise<PreRaceSimulationBundle> {
  const resp = await fetch(`/bundles/prerace_${slug}.json`);
  if (!resp.ok)
    throw new Error(`HTTP ${resp.status} loading prerace_${slug}.json`);
  return (await resp.json()) as PreRaceSimulationBundle;
}

export async function fetchSCTimingModel(): Promise<SCTimingModelBundle | null> {
  try {
    const resp = await fetch("/bundles/sc_timing_model.json");
    if (!resp.ok) return null;
    return (await resp.json()) as SCTimingModelBundle;
  } catch {
    return null;
  }
}

export async function postPreRaceSimulate(payload: {
  slug: string;
  start_compound: DryCompound;
  rainfall: number;
  n_rollouts?: number;
}): Promise<PreRaceSimulationBundle | null> {
  if (!isLiveServerPresent()) return null;
  try {
    const resp = await fetch("/api/prerace/simulate", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        slug: payload.slug,
        start_compound: payload.start_compound,
        rainfall: payload.rainfall,
        n_rollouts: payload.n_rollouts ?? 300,
      }),
    });
    if (!resp.ok) return null;
    return (await resp.json()) as PreRaceSimulationBundle;
  } catch {
    return null;
  }
}

export function isLiveServerPresent(): boolean {
  if (typeof document === "undefined") return false;
  return Boolean(
    document.querySelector(
      'meta[name="f1-pitwall-live-server"][content="true"]',
    ),
  );
}

export async function probeLiveReplayServer(): Promise<number | null> {
  if (!isLiveServerPresent()) return null;
  try {
    const resp = await fetch("/api/health");
    if (!resp.ok) return null;
    const hJson = (await resp.json()) as {
      status?: string;
      cached_races?: number;
    };
    return hJson.status === "ok" ? (hJson.cached_races ?? 0) : null;
  } catch {
    return null;
  }
}

export async function fetchLiveStatus(): Promise<LiveStatusResponse | null> {
  if (!isLiveServerPresent()) return null;
  try {
    const resp = await fetch("/api/live/status");
    if (!resp.ok) return null;
    return (await resp.json()) as LiveStatusResponse;
  } catch {
    return null;
  }
}
