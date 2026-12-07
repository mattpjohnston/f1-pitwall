export interface Vec3 {
  x: number;
  y: number;
  z: number;
}

export interface TrackCallout {
  idxFrac: number;
  label: string;
}

export interface TrackSpline {
  points: Vec3[];
  tangents: Vec3[];
  n: number;
}

export interface TrackProfile {
  slug: string;
  name: string;
  lengthKm: string;
  turns: number;
  refLapS: number;
  pitLossS: number;
  sectors: [number, number];
  ctrl: [number, number, number][];
  pitCtrl: [number, number, number][];
  callouts: TrackCallout[];
  spline: TrackSpline;
  pitSpline: Vec3[];
}

const TEAM_COLOR_RULES: [RegExp, string][] = [
  [/mclaren/i, "#ff8000"],
  [/ferrari/i, "#e8002d"],
  [/mercedes/i, "#27f4d2"],
  [/red bull racing|red bull(?!.*racing bulls)/i, "#3671c6"],
  [/racing bulls|\brb\b/i, "#6692ff"],
  [/aston martin/i, "#229971"],
  [/williams/i, "#64c4ff"],
  [/alpine/i, "#ff87bc"],
  [/haas/i, "#b6babd"],
  [/sauber|audi|kick/i, "#52e252"],
  [/cadillac|andretti/i, "#d4af37"],
];

export function getTeamColor(teamName: string): string {
  const s = String(teamName || "");
  for (const [rx, hex] of TEAM_COLOR_RULES) {
    if (rx.test(s)) return hex;
  }
  return "#9ca3af";
}

function catmullRomPoint(
  p0: [number, number, number],
  p1: [number, number, number],
  p2: [number, number, number],
  p3: [number, number, number],
  t: number,
): Vec3 {
  const t2 = t * t;
  const t3 = t2 * t;
  const interp = (a: number, b: number, c: number, d: number) =>
    0.5 *
    (2 * b +
      (-a + c) * t +
      (2 * a - 5 * b + 4 * c - d) * t2 +
      (-a + 3 * b - 3 * c + d) * t3);
  return {
    x: interp(p0[0], p1[0], p2[0], p3[0]),
    y: interp(p0[1], p1[1], p2[1], p3[1]),
    z: interp(p0[2], p1[2], p2[2], p3[2]),
  };
}

function buildClosedSpline(
  ctrl: [number, number, number][],
  samplesPerSeg = 22,
): TrackSpline {
  const n = ctrl.length;
  const raw: Vec3[] = [];
  for (let i = 0; i < n; i++) {
    const p0 = ctrl[(i - 1 + n) % n];
    const p1 = ctrl[i];
    const p2 = ctrl[(i + 1) % n];
    const p3 = ctrl[(i + 2) % n];
    for (let s = 0; s < samplesPerSeg; s++) {
      raw.push(catmullRomPoint(p0, p1, p2, p3, s / samplesPerSeg));
    }
  }
  const cum = [0];
  let total = 0;
  for (let i = 1; i <= raw.length; i++) {
    const a = raw[i - 1];
    const b = raw[i % raw.length];
    total += Math.hypot(b.x - a.x, b.y - a.y, b.z - a.z);
    cum.push(total);
  }
  const N = 360;
  const points: Vec3[] = [];
  let cursor = 0;
  for (let k = 0; k < N; k++) {
    const target = (k / N) * total;
    while (cursor < cum.length - 2 && cum[cursor + 1] < target) cursor++;
    const segLen = Math.max(1e-6, cum[cursor + 1] - cum[cursor]);
    const frac = (target - cum[cursor]) / segLen;
    const a = raw[cursor];
    const b = raw[(cursor + 1) % raw.length];
    points.push({
      x: a.x + (b.x - a.x) * frac,
      y: a.y + (b.y - a.y) * frac,
      z: a.z + (b.z - a.z) * frac,
    });
  }
  const tangents: Vec3[] = points.map((_, i) => {
    const prev = points[(i - 1 + N) % N];
    const nxt = points[(i + 1) % N];
    const dx = nxt.x - prev.x;
    const dy = nxt.y - prev.y;
    const dz = nxt.z - prev.z;
    const mag = Math.max(1e-6, Math.hypot(dx, dy, dz));
    return { x: dx / mag, y: dy / mag, z: dz / mag };
  });
  return { points, tangents, n: N };
}

function buildPitSpline(ctrl: [number, number, number][]): Vec3[] {
  const pts: Vec3[] = [];
  const steps = 36;
  const n = ctrl.length;
  for (let i = 0; i < n - 1; i++) {
    const p0 = ctrl[Math.max(0, i - 1)];
    const p1 = ctrl[i];
    const p2 = ctrl[i + 1];
    const p3 = ctrl[Math.min(n - 1, i + 2)];
    for (let s = 0; s < steps / (n - 1); s++) {
      pts.push(catmullRomPoint(p0, p1, p2, p3, s / (steps / (n - 1))));
    }
  }
  const last = ctrl[n - 1];
  pts.push({ x: last[0], y: last[1], z: last[2] });
  return pts;
}

type RawTrack = Omit<TrackProfile, "slug" | "spline" | "pitSpline">;

const RAW_TRACKS: Record<string, RawTrack> = {
  "2025_sakhir": {
    name: "Bahrain International Circuit",
    lengthKm: "5.412 km",
    turns: 15,
    refLapS: 96.5,
    pitLossS: 22.4,
    sectors: [0.31, 0.68],
    ctrl: [
      [-0.85, 0.52, 0.0],
      [0.45, 0.56, 0.04],
      [0.92, 0.55, 0.07],
      [0.98, 0.34, 0.05],
      [0.62, 0.24, 0.08],
      [0.34, 0.42, 0.14],
      [0.08, 0.2, 0.18],
      [0.36, -0.02, 0.14],
      [0.18, -0.25, 0.1],
      [-0.12, -0.08, 0.06],
      [-0.45, -0.45, 0.02],
      [-0.88, -0.58, -0.04],
      [-0.78, -0.18, -0.02],
      [-0.36, 0.02, 0.0],
      [-0.72, 0.22, -0.02],
      [-0.98, 0.42, -0.01],
    ],
    pitCtrl: [
      [-0.82, 0.46, 0.0],
      [-0.15, 0.48, 0.02],
      [0.45, 0.48, 0.04],
      [0.72, 0.49, 0.06],
    ],
    callouts: [
      { idxFrac: 0.14, label: "T1" },
      { idxFrac: 0.34, label: "T4" },
      { idxFrac: 0.68, label: "T10 Hairpin" },
      { idxFrac: 0.9, label: "T14-15" },
    ],
  },
  "2025_silverstone": {
    name: "Silverstone Circuit",
    lengthKm: "5.891 km",
    turns: 18,
    refLapS: 90.2,
    pitLossS: 20.8,
    sectors: [0.32, 0.72],
    ctrl: [
      [-0.42, 0.62, 0.02],
      [0.12, 0.68, 0.04],
      [0.45, 0.45, 0.03],
      [0.24, 0.22, 0.01],
      [0.48, -0.08, 0.0],
      [0.78, -0.18, 0.02],
      [0.92, -0.52, 0.06],
      [0.58, -0.68, 0.08],
      [0.18, -0.46, 0.07],
      [-0.08, -0.58, 0.05],
      [-0.28, -0.34, 0.08],
      [-0.54, -0.38, 0.11],
      [-0.92, -0.18, 0.12],
      [-0.95, 0.26, 0.08],
      [-0.78, 0.56, 0.04],
      [-0.64, 0.48, 0.02],
    ],
    pitCtrl: [
      [-0.62, 0.49, 0.02],
      [-0.35, 0.56, 0.02],
      [0.05, 0.61, 0.03],
      [0.26, 0.58, 0.03],
    ],
    callouts: [
      { idxFrac: 0.12, label: "Abbey" },
      { idxFrac: 0.43, label: "Copse" },
      { idxFrac: 0.65, label: "Maggotts-Becketts" },
      { idxFrac: 0.84, label: "Stowe" },
    ],
  },
  "2026_madring": {
    name: "Madring Circuit (IFEMA Madrid)",
    lengthKm: "5.474 km",
    turns: 22,
    refLapS: 87.5,
    pitLossS: 21.5,
    sectors: [0.33, 0.67],
    ctrl: [
      [-0.75, 0.58, 0.0],
      [0.2, 0.58, 0.02],
      [0.62, 0.42, 0.05],
      [0.95, 0.46, 0.1],
      [1.0, 0.05, 0.18],
      [0.74, -0.38, 0.24],
      [0.36, -0.55, 0.19],
      [0.1, -0.34, 0.12],
      [-0.22, -0.42, 0.08],
      [-0.48, -0.62, 0.04],
      [-0.86, -0.45, 0.02],
      [-0.95, -0.05, 0.03],
      [-0.68, 0.14, 0.01],
      [-0.88, 0.36, 0.0],
    ],
    pitCtrl: [
      [-0.8, 0.48, 0.0],
      [-0.35, 0.51, 0.01],
      [0.18, 0.51, 0.02],
      [0.44, 0.45, 0.04],
    ],
    callouts: [
      { idxFrac: 0.14, label: "T1 Chicane" },
      { idxFrac: 0.42, label: "La Monumental Banked" },
      { idxFrac: 0.72, label: "IFEMA Loops" },
      { idxFrac: 0.9, label: "Final Hairpin" },
    ],
  },
  "2026_mexico_city": {
    name: "Autodromo Hermanos Rodriguez",
    lengthKm: "4.304 km",
    turns: 17,
    refLapS: 78.4,
    pitLossS: 21.9,
    sectors: [0.34, 0.69],
    ctrl: [
      [-0.82, 0.46, 0.02],
      [0.25, 0.48, 0.02],
      [0.88, 0.48, 0.02],
      [0.95, 0.3, 0.03],
      [0.74, 0.26, 0.03],
      [0.64, -0.1, 0.05],
      [0.26, -0.06, 0.05],
      [0.02, -0.34, 0.08],
      [-0.24, -0.52, 0.1],
      [-0.56, -0.34, 0.08],
      [-0.78, -0.46, 0.04],
      [-0.92, -0.22, 0.02],
      [-0.76, -0.02, 0.01],
      [-0.95, 0.2, 0.01],
    ],
    pitCtrl: [
      [-0.86, 0.38, 0.02],
      [-0.25, 0.41, 0.02],
      [0.42, 0.41, 0.02],
      [0.76, 0.4, 0.02],
    ],
    callouts: [
      { idxFrac: 0.18, label: "T1-T3" },
      { idxFrac: 0.56, label: "Esses" },
      { idxFrac: 0.78, label: "Foro Sol Stadium" },
      { idxFrac: 0.91, label: "Peraltada" },
    ],
  },
};

const TRACK_CACHE = new Map<string, TrackProfile>();

export function getTrackProfile(slug: string): TrackProfile {
  const cached = TRACK_CACHE.get(slug);
  if (cached) return cached;
  const cfg = RAW_TRACKS[slug] ?? RAW_TRACKS["2025_sakhir"];
  const built: TrackProfile = {
    ...cfg,
    slug,
    spline: buildClosedSpline(cfg.ctrl),
    pitSpline: buildPitSpline(cfg.pitCtrl),
  };
  TRACK_CACHE.set(slug, built);
  return built;
}

export function sampleSplineAtPhase(track: TrackProfile, phase: number): Vec3 {
  const N = track.spline.n;
  const safePhase = Number.isFinite(phase) ? phase : 0;
  const wrapped = ((safePhase % 1) + 1) % 1;
  const f = wrapped * N;
  const i0 = Math.floor(f) % N;
  const i1 = (i0 + 1) % N;
  const t = f - Math.floor(f);
  const a = track.spline.points[i0];
  const b = track.spline.points[i1];
  return {
    x: a.x + (b.x - a.x) * t,
    y: a.y + (b.y - a.y) * t,
    z: a.z + (b.z - a.z) * t,
  };
}
