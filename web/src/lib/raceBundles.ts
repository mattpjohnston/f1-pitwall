import type {
  BenchmarkManifestBundle,
  CaseStudyAuditBundle,
  CopilotResponse,
  QualifyingIntelligenceBundle,
} from "../types";

export async function fetchManifestBundle(): Promise<BenchmarkManifestBundle> {
  const resp = await fetch("/bundles/benchmark_manifest.json");
  if (!resp.ok) throw new Error(`HTTP ${resp.status} loading benchmark_manifest.json`);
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

export async function fetchQualifyingBundle(slug: string): Promise<QualifyingIntelligenceBundle> {
  const normalized = slug === "2025_silverstone" ? "2025_silverstone" : "2025_sakhir";
  const resp = await fetch(`/bundles/quali_${normalized}.json`);
  if (!resp.ok) throw new Error(`HTTP ${resp.status} loading quali_${normalized}.json`);
  return (await resp.json()) as QualifyingIntelligenceBundle;
}

export function isLiveServerPresent(): boolean {
  if (typeof document === "undefined") return false;
  return Boolean(document.querySelector('meta[name="f1-pitwall-live-server"][content="true"]'));
}

export async function probeLiveReplayServer(): Promise<number | null> {
  if (!isLiveServerPresent()) return null;
  try {
    const resp = await fetch("/api/health");
    if (!resp.ok) return null;
    const hJson = (await resp.json()) as { status?: string; cached_races?: number };
    return hJson.status === "ok" ? (hJson.cached_races ?? 0) : null;
  } catch {
    return null;
  }
}

export async function postCopilotQuery(payload: {
  prompt: string;
  case_slug: string;
  quali_slug: string;
  n_rollouts?: number;
}): Promise<CopilotResponse | null> {
  if (!isLiveServerPresent()) return null;
  try {
    const resp = await fetch("/api/copilot/query", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        prompt: payload.prompt,
        case_slug: payload.case_slug,
        quali_slug: payload.quali_slug,
        n_rollouts: payload.n_rollouts ?? 200,
      }),
    });
    if (!resp.ok) return null;
    return (await resp.json()) as CopilotResponse;
  } catch {
    return null;
  }
}
