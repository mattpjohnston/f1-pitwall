import * as stylex from "@stylexjs/stylex";
import { createEffect, createSignal, onSettled } from "solid-js";
import { getTeamColor, getTrackProfile } from "../data/circuits";
import { compoundColor } from "../lib/format";
import type {
  CameraMode,
  GpsTrackPoint,
  LapTimelineFrame,
  MiniSectorDelta,
  RivalTrafficBubble,
} from "../types";

export interface TrackWebGPUStageProps {
  trackSlug: string;
  frame: LapTimelineFrame | null;
  targetDriverNumber: number;
  camMode: CameraMode;
  autoOrbit: boolean;
  rejoinPitLap: number | null;
  rejoinDelayS: number;
  isLightTheme: boolean;
  fullBleed?: boolean;
  overlayMode?: "race" | "qualifying" | "telemetry";
  gpsSpline?: readonly GpsTrackPoint[];
  rivalBubbles?: readonly RivalTrafficBubble[];
  miniSectors?: readonly MiniSectorDelta[];
  telemetryCursorNorm?: number | null;
  driverACode?: string;
  driverBCode?: string;
  onModeChange?: (mode: CameraMode) => void;
}

interface CircuitPoint {
  x: number;
  y: number;
  z: number;
  tx: number;
  ty: number;
  tz: number;
}

interface BuiltCircuit {
  points: CircuitPoint[];
  usesRealGps: boolean;
  refLapS: number;
  pitLossS: number;
  name: string;
  lengthKm: string;
  sectors: [number, number];
  callouts: { frac: number; label: string }[];
}

const STAGE_RADIUS = 13.5;
const DECK_BASE_Y = 0.55;

const styles = stylex.create({
  wrapper: {
    position: "relative",
    width: "100%",
    height: "520px",
    overflow: "hidden",
    backgroundColor: "#050507",
    "@media (max-width: 720px)": {
      height: "360px",
    },
  },
  wrapperLight: {
    backgroundColor: "#f0f1ec",
  },
  wrapperFullBleed: {
    height: "100%",
    minHeight: "88dvh",
    borderWidth: "0",
    borderRadius: "0",
  },
  canvas: {
    position: "absolute",
    inset: 0,
    width: "100%",
    height: "100%",
    display: "block",
    touchAction: "none",
    cursor: "grab",
  },
  hudCanvas: {
    position: "absolute",
    inset: 0,
    width: "100%",
    height: "100%",
    display: "block",
    pointerEvents: "none",
  },
  zoomRow: {
    position: "absolute",
    top: "12px",
    right: "14px",
    display: "flex",
    gap: "5px",
    zIndex: 3,
  },
  zoomBtn: {
    width: "28px",
    height: "26px",
    borderRadius: "6px",
    borderWidth: "1px",
    borderStyle: "solid",
    borderColor: "rgba(148, 163, 184, 0.28)",
    backgroundColor: "rgba(10, 15, 24, 0.82)",
    color: "#eef2f7",
    fontFamily: "var(--font-mono)",
    fontSize: "14px",
    fontWeight: 700,
    cursor: "pointer",
    lineHeight: 1,
  },
});

function buildCircuitGeometry(
  slug: string,
  gpsSpline?: readonly GpsTrackPoint[],
): BuiltCircuit {
  const prof = getTrackProfile(slug);
  const rawPts: { x: number; y: number; z: number }[] = [];
  let usesRealGps = false;

  if (gpsSpline && gpsSpline.length >= 40) {
    usesRealGps = true;
    const maxR = Math.max(1, ...gpsSpline.map((p) => Math.hypot(p.x, p.z)));
    const maxElev = Math.max(1, ...gpsSpline.map((p) => p.elevation_m));
    const scale = STAGE_RADIUS / maxR;
    for (const p of gpsSpline) {
      rawPts.push({
        x: p.x * scale,
        y: DECK_BASE_Y + (p.elevation_m / maxElev) * 1.15,
        z: p.z * scale,
      });
    }
  } else {
    const pts = prof.spline.points;
    const maxR = Math.max(1, ...pts.map((p) => Math.hypot(p.x, p.y)));
    const scale = STAGE_RADIUS / maxR;
    for (const p of pts) {
      rawPts.push({
        x: p.x * scale,
        y: DECK_BASE_Y + Math.max(0, p.z) * 1.4,
        z: -p.y * scale,
      });
    }
  }

  // Resample uniformly onto 240 smooth points along closed loop
  const nRaw = rawPts.length;
  const cum = [0];
  let total = 0;
  for (let i = 1; i <= nRaw; i += 1) {
    const a = rawPts[i - 1];
    const b = rawPts[i % nRaw];
    total += Math.hypot(b.x - a.x, b.y - a.y, b.z - a.z);
    cum.push(total);
  }
  const N = 240;
  const sampled: { x: number; y: number; z: number }[] = [];
  let cur = 0;
  for (let i = 0; i < N; i += 1) {
    const targetD = (i / N) * total;
    while (cur < nRaw - 1 && cum[cur + 1] < targetD) cur += 1;
    const segLen = Math.max(cum[cur + 1] - cum[cur], 1e-6);
    const f = (targetD - cum[cur]) / segLen;
    const a = rawPts[cur];
    const b = rawPts[(cur + 1) % nRaw];
    sampled.push({
      x: a.x + (b.x - a.x) * f,
      y: a.y + (b.y - a.y) * f,
      z: a.z + (b.z - a.z) * f,
    });
  }

  const points: CircuitPoint[] = sampled.map((p, i) => {
    const prev = sampled[(i - 1 + N) % N];
    const next = sampled[(i + 1) % N];
    const dx = next.x - prev.x;
    const dy = next.y - prev.y;
    const dz = next.z - prev.z;
    const len = Math.hypot(dx, dy, dz) || 1;
    return {
      x: p.x,
      y: p.y,
      z: p.z,
      tx: dx / len,
      ty: dy / len,
      tz: dz / len,
    };
  });

  return {
    points,
    usesRealGps,
    refLapS: prof.refLapS,
    pitLossS: prof.pitLossS,
    name: prof.name,
    lengthKm: prof.lengthKm,
    sectors: prof.sectors,
    callouts: prof.callouts.map((c) => ({ frac: c.idxFrac, label: c.label })),
  };
}

function sampleCircuit(circuit: BuiltCircuit, phase: number): CircuitPoint {
  const norm = ((phase % 1) + 1) % 1;
  const pts = circuit.points;
  const n = pts.length;
  const fIdx = norm * n;
  const i0 = Math.floor(fIdx) % n;
  const i1 = (i0 + 1) % n;
  const t = fIdx - Math.floor(fIdx);
  const a = pts[i0];
  const b = pts[i1];
  const tx = a.tx + (b.tx - a.tx) * t;
  const ty = a.ty + (b.ty - a.ty) * t;
  const tz = a.tz + (b.tz - a.tz) * t;
  const len = Math.hypot(tx, ty, tz) || 1;
  return {
    x: a.x + (b.x - a.x) * t,
    y: a.y + (b.y - a.y) * t,
    z: a.z + (b.z - a.z) * t,
    tx: tx / len,
    ty: ty / len,
    tz: tz / len,
  };
}

export function TrackWebGPUStage(props: TrackWebGPUStageProps) {
  let glCanvasRef: HTMLCanvasElement | undefined = undefined;
  let hudCanvasRef: HTMLCanvasElement | undefined = undefined;

  const [stageReady, setStageReady] = createSignal(false);
  let zoomLevel = 1.0;
  let yawOffset = -0.52;
  let pitchAngle = 0.64;
  let forceRenderFn: (() => void) | null = null;

  onSettled(() => {
    const glCanvas = glCanvasRef;
    const hudCanvas = hudCanvasRef;
    if (!glCanvas || !hudCanvas) return;

    let disposed = false;
    let rafId = 0;
    let resizeObserver: ResizeObserver | null = null;
    let dragging = false;
    let lastPtr: { x: number; y: number } | null = null;

    const latest = {
      slug: props.trackSlug,
      frame: props.frame,
      targetDn: props.targetDriverNumber,
      camMode: props.camMode,
      autoOrbit: props.autoOrbit,
      pitLap: props.rejoinPitLap,
      delayS: props.rejoinDelayS,
      isLight: props.isLightTheme,
      overlayMode: props.overlayMode ?? "race",
      gpsSpline: props.gpsSpline,
      rivalBubbles: props.rivalBubbles ?? [],
      miniSectors: props.miniSectors ?? [],
      cursorNorm: props.telemetryCursorNorm ?? null,
      driverACode: props.driverACode ?? "A",
      driverBCode: props.driverBCode ?? "B",
      fullBleed: Boolean(props.fullBleed),
    };

    const syncLatest = () => {
      latest.slug = props.trackSlug;
      latest.frame = props.frame;
      latest.targetDn = props.targetDriverNumber;
      latest.camMode = props.camMode;
      latest.autoOrbit = props.autoOrbit;
      latest.pitLap = props.rejoinPitLap;
      latest.delayS = props.rejoinDelayS;
      latest.isLight = props.isLightTheme;
      latest.overlayMode = props.overlayMode ?? "race";
      latest.gpsSpline = props.gpsSpline;
      latest.rivalBubbles = props.rivalBubbles ?? [];
      latest.miniSectors = props.miniSectors ?? [];
      latest.cursorNorm = props.telemetryCursorNorm ?? null;
      latest.driverACode = props.driverACode ?? "A";
      latest.driverBCode = props.driverBCode ?? "B";
      latest.fullBleed = Boolean(props.fullBleed);
    };

    const setCameraPreset = (mode: CameraMode) => {
      if (mode === "top") {
        yawOffset = 0.0;
        pitchAngle = 1.48;
        zoomLevel = 1.04;
      } else if (mode === "chase") {
        yawOffset = 0.25;
        pitchAngle = 0.44;
        zoomLevel = 1.55;
      } else {
        yawOffset = -0.52;
        pitchAngle = 0.64;
        zoomLevel = 1.0;
      }
    };
    setCameraPreset(props.camMode);

    let activeDestroy: (() => void) | null = null;
    let activeRebuild: (() => void) | null = null;
    let draw2DFallback: (() => void) | null = null;

    const setupFallback2D = () => {
      setStageReady(true);
      const ctx = hudCanvas.getContext("2d");
      if (!ctx) return;
      const draw = () => {
        const rect = hudCanvas.getBoundingClientRect();
        if (!rect.width || !rect.height) return;
        const dpr = Math.min(window.devicePixelRatio || 1, 2);
        const tw = Math.round(rect.width * dpr);
        const th = Math.round(rect.height * dpr);
        if (hudCanvas.width !== tw || hudCanvas.height !== th) {
          hudCanvas.width = tw;
          hudCanvas.height = th;
        }
        ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
        const w = rect.width;
        const h = rect.height;
        ctx.clearRect(0, 0, w, h);
        ctx.fillStyle = latest.isLight ? "#edf0f5" : "#070a0f";
        ctx.fillRect(0, 0, w, h);

        const circuit = buildCircuitGeometry(latest.slug, latest.gpsSpline);
        const scale = (Math.min(w, h) * 0.36 * zoomLevel) / STAGE_RADIUS;
        const proj = (p: { x: number; z: number }) => ({
          x: w * 0.5 + p.x * scale,
          y: h * 0.5 + p.z * scale,
        });

        ctx.beginPath();
        circuit.points.forEach((p, idx) => {
          const q = proj(p);
          if (idx === 0) ctx.moveTo(q.x, q.y);
          else ctx.lineTo(q.x, q.y);
        });
        ctx.closePath();
        ctx.strokeStyle = latest.isLight ? "#94a3b8" : "#243044";
        ctx.lineWidth = 10;
        ctx.stroke();

        const cars = latest.frame?.cars ?? [];
        const leaderPhase =
          ((((latest.frame?.lap_number ?? 1) * 0.13) % 1) + 1) % 1;
        cars.slice(0, 20).forEach((c) => {
          const ph =
            (((leaderPhase - c.gap_to_leader_s / circuit.refLapS) % 1) + 1) % 1;
          const pt = sampleCircuit(circuit, ph);
          const q = proj(pt);
          ctx.beginPath();
          ctx.arc(
            q.x,
            q.y,
            c.driver_number === latest.targetDn ? 6 : 4,
            0,
            Math.PI * 2,
          );
          ctx.fillStyle = getTeamColor(c.team_name);
          ctx.fill();
        });
      };
      draw2DFallback = draw;
      draw();
    };

    const initStage = async () => {
      try {
        const THREE = await import("three/webgpu");
        if (disposed) return;

        const renderer = new THREE.WebGPURenderer({
          canvas: glCanvas,
          antialias: true,
          alpha: false,
        });
        renderer.toneMapping = THREE.ACESFilmicToneMapping;
        renderer.toneMappingExposure = 1.08;
        await renderer.init();
        if (disposed) {
          renderer.dispose();
          return;
        }

        const scene = new THREE.Scene();
        scene.background = new THREE.Color(
          latest.isLight ? "#f0f1ec" : "#050507",
        );
        scene.fog = new THREE.FogExp2(
          latest.isLight ? "#f0f1ec" : "#050507",
          0.012,
        );

        const camera = new THREE.PerspectiveCamera(38, 16 / 9, 0.2, 180);

        // Precision Studio CAD Lighting (warm papaya rim + cool telemetry key)
        const hemi = new THREE.HemisphereLight("#e2e8f0", "#090a0f", 1.25);
        scene.add(hemi);
        const keyLight = new THREE.DirectionalLight("#ffffff", 1.9);
        keyLight.position.set(14, 26, 12);
        scene.add(keyLight);
        const rimLight = new THREE.DirectionalLight("#ff4d00", 0.75);
        rimLight.position.set(-18, 10, -16);
        scene.add(rimLight);

        // Subtle animated radar pulse ring sweeping across the telemetry datum plane
        const pulseRingGeo = new THREE.RingGeometry(0.96, 1.0, 96).rotateX(
          -Math.PI / 2,
        );
        const pulseRingMat = new THREE.MeshBasicMaterial({
          color: latest.isLight ? "#d93d00" : "#ff4d00",
          transparent: true,
          opacity: 0.16,
          side: THREE.DoubleSide,
        });
        const pulseRing = new THREE.Mesh(pulseRingGeo, pulseRingMat);
        pulseRing.position.y = 0.015;
        scene.add(pulseRing);

        // Soft radial under-track telemetry spotlight floor
        const glowFloorGeo = new THREE.CircleGeometry(18.5, 72).rotateX(
          -Math.PI / 2,
        );
        const glowFloorMat = new THREE.MeshBasicMaterial({
          color: latest.isLight ? "#e2e4dc" : "#0b111c",
          transparent: true,
          opacity: 0.75,
        });
        const glowFloor = new THREE.Mesh(glowFloorGeo, glowFloorMat);
        glowFloor.position.y = 0.004;
        scene.add(glowFloor);

        // Precision Radial Telemetry CAD Grid on datum plane y = 0
        const gridGroup = new THREE.Group();
        scene.add(gridGroup);

        const buildGrid = (light: boolean) => {
          while (gridGroup.children.length > 0) {
            const ch = gridGroup.children.pop();
            if (ch) gridGroup.remove(ch);
          }
          const ringColor = light ? "#cbd5e1" : "#162032";
          const axisColor = light ? "#94a3b8" : "#1e2d44";

          for (const rad of [4.5, 9.0, 13.5, 18.0, 23.0]) {
            const pts: InstanceType<typeof THREE.Vector3>[] = [];
            for (let i = 0; i <= 96; i += 1) {
              const th = (i / 96) * Math.PI * 2;
              pts.push(
                new THREE.Vector3(Math.cos(th) * rad, 0.01, Math.sin(th) * rad),
              );
            }
            const geo = new THREE.BufferGeometry().setFromPoints(pts);
            const mat = new THREE.LineBasicMaterial({
              color: ringColor,
              transparent: true,
              opacity: rad > 18 ? 0.35 : 0.72,
            });
            gridGroup.add(new THREE.Line(geo, mat));
          }

          // Crosshair axis lines (N-S, E-W, diagonals)
          for (let k = 0; k < 4; k += 1) {
            const ang = (k * Math.PI) / 4;
            const len = 23.0;
            const geo = new THREE.BufferGeometry().setFromPoints([
              new THREE.Vector3(
                -Math.cos(ang) * len,
                0.01,
                -Math.sin(ang) * len,
              ),
              new THREE.Vector3(Math.cos(ang) * len, 0.01, Math.sin(ang) * len),
            ]);
            const mat = new THREE.LineBasicMaterial({
              color: axisColor,
              transparent: true,
              opacity: k < 2 ? 0.55 : 0.25,
            });
            gridGroup.add(new THREE.Line(geo, mat));
          }
        };
        buildGrid(latest.isLight);

        const trackGroup = new THREE.Group();
        scene.add(trackGroup);
        const dynamicOverlayGroup = new THREE.Group();
        scene.add(dynamicOverlayGroup);

        const disposeGroup = (grp: InstanceType<typeof THREE.Group>) => {
          grp.traverse((obj) => {
            const mesh = obj as unknown as {
              geometry?: { dispose: () => void };
              material?: { dispose: () => void } | { dispose: () => void }[];
            };
            mesh.geometry?.dispose();
            if (Array.isArray(mesh.material)) {
              mesh.material.forEach((m) => m.dispose());
            } else {
              mesh.material?.dispose();
            }
          });
          while (grp.children.length > 0) {
            grp.remove(grp.children[0]);
          }
        };

        let builtCircuit = buildCircuitGeometry(latest.slug, latest.gpsSpline);
        let builtKey = "";

        const makeRibbonMesh = (
          pts: CircuitPoint[],
          halfWidth: number,
          yOffset: number,
          mat: InstanceType<typeof THREE.Material>,
        ) => {
          const n = pts.length;
          const positions = new Float32Array((n + 1) * 2 * 3);
          const normals = new Float32Array((n + 1) * 2 * 3);
          const indices: number[] = [];
          for (let i = 0; i <= n; i += 1) {
            const p = pts[i % n];
            const rx = -p.tz;
            const rz = p.tx;
            const rLen = Math.hypot(rx, rz) || 1;
            const nx = rx / rLen;
            const nz = rz / rLen;
            const base = i * 6;
            positions[base] = p.x - nx * halfWidth;
            positions[base + 1] = p.y + yOffset;
            positions[base + 2] = p.z - nz * halfWidth;
            positions[base + 3] = p.x + nx * halfWidth;
            positions[base + 4] = p.y + yOffset;
            positions[base + 5] = p.z + nz * halfWidth;
            normals[base] = 0;
            normals[base + 1] = 1;
            normals[base + 2] = 0;
            normals[base + 3] = 0;
            normals[base + 4] = 1;
            normals[base + 5] = 0;
            if (i < n) {
              const a = i * 2;
              const b = a + 1;
              const c = a + 2;
              const d = a + 3;
              indices.push(a, b, c, b, d, c);
            }
          }
          const geo = new THREE.BufferGeometry();
          geo.setAttribute("position", new THREE.BufferAttribute(positions, 3));
          geo.setAttribute("normal", new THREE.BufferAttribute(normals, 3));
          geo.setIndex(indices);
          return new THREE.Mesh(geo, mat);
        };

        const buildCircuitMeshes = () => {
          disposeGroup(trackGroup);
          builtCircuit = buildCircuitGeometry(latest.slug, latest.gpsSpline);
          const pts = builtCircuit.points;
          const n = pts.length;
          const light = latest.isLight;

          // 1. Translucent elevation skirt connecting elevated circuit down to datum y=0
          const skirtPos = new Float32Array((n + 1) * 2 * 3);
          const skirtIdx: number[] = [];
          for (let i = 0; i <= n; i += 1) {
            const p = pts[i % n];
            const base = i * 6;
            skirtPos[base] = p.x;
            skirtPos[base + 1] = 0.02;
            skirtPos[base + 2] = p.z;
            skirtPos[base + 3] = p.x;
            skirtPos[base + 4] = p.y - 0.02;
            skirtPos[base + 5] = p.z;
            if (i < n) {
              const a = i * 2;
              skirtIdx.push(a, a + 1, a + 2, a + 1, a + 3, a + 2);
            }
          }
          const skirtGeo = new THREE.BufferGeometry();
          skirtGeo.setAttribute(
            "position",
            new THREE.BufferAttribute(skirtPos, 3),
          );
          skirtGeo.setIndex(skirtIdx);
          skirtGeo.computeVertexNormals();
          const skirtMat = new THREE.MeshBasicMaterial({
            color: light ? "#64748b" : "#1e3a5f",
            transparent: true,
            opacity: light ? 0.14 : 0.22,
            side: THREE.DoubleSide,
          });
          trackGroup.add(new THREE.Mesh(skirtGeo, skirtMat));

          // Vertical elevation tick pillars every 10 samples
          const tickPts: InstanceType<typeof THREE.Vector3>[] = [];
          for (let i = 0; i < n; i += 10) {
            const p = pts[i];
            tickPts.push(new THREE.Vector3(p.x, 0.02, p.z));
            tickPts.push(new THREE.Vector3(p.x, p.y - 0.02, p.z));
          }
          const tickGeo = new THREE.BufferGeometry().setFromPoints(tickPts);
          const tickMat = new THREE.LineBasicMaterial({
            color: light ? "#94a3b8" : "#2b4b75",
            transparent: true,
            opacity: 0.45,
          });
          trackGroup.add(new THREE.LineSegments(tickGeo, tickMat));

          // 2. Machined Graphite Track Deck
          const deckMat = new THREE.MeshStandardMaterial({
            color: light ? "#cbd5e1" : "#141c28",
            roughness: 0.58,
            metalness: 0.28,
          });
          trackGroup.add(makeRibbonMesh(pts, 0.54, 0.0, deckMat));

          // Subtle centerline racing line
          const centerPts = pts.map(
            (p) => new THREE.Vector3(p.x, p.y + 0.015, p.z),
          );
          centerPts.push(centerPts[0].clone());
          const centerGeo = new THREE.BufferGeometry().setFromPoints(centerPts);
          const centerMat = new THREE.LineBasicMaterial({
            color: light ? "#64748b" : "#33445d",
            transparent: true,
            opacity: 0.65,
          });
          trackGroup.add(new THREE.Line(centerGeo, centerMat));

          // 3. Mode-Colored Luminous Outer & Inner Telemetry Edge Rails
          const buildEdgeLine = (side: -1 | 1) => {
            const verts: number[] = [];
            const colors: number[] = [];
            const tmpCol = new THREE.Color();
            const [s1End, s2End] = builtCircuit.sectors;
            const minis = latest.miniSectors;
            const mode = latest.overlayMode;

            for (let i = 0; i < n; i += 1) {
              const iNext = (i + 1) % n;
              const frac = i / n;
              if (mode === "telemetry" && minis.length > 0) {
                const ms =
                  minis[
                    Math.min(minis.length - 1, Math.floor(frac * minis.length))
                  ];
                tmpCol.set(
                  ms.winner === "A"
                    ? "#10b981"
                    : ms.winner === "B"
                      ? "#f43f5e"
                      : "#64748b",
                );
              } else if (mode === "qualifying") {
                const inPocket = frac >= 0.18 && frac <= 0.32;
                tmpCol.set(
                  inPocket ? "#10b981" : light ? "#475569" : "#38bdf8",
                );
              } else {
                // FIA Sector coloring: S1 Crimson, S2 Telemetry Blue, S3 Violet
                if (frac < s1End) tmpCol.set("#f43f5e");
                else if (frac < s2End) tmpCol.set("#38bdf8");
                else tmpCol.set("#a78bfa");
              }
              for (const k of [i, iNext]) {
                const p = pts[k];
                const rx = -p.tz;
                const rz = p.tx;
                const rl = Math.hypot(rx, rz) || 1;
                const offset = 0.56 * side;
                verts.push(
                  p.x + (rx / rl) * offset,
                  p.y + 0.025,
                  p.z + (rz / rl) * offset,
                );
                colors.push(tmpCol.r, tmpCol.g, tmpCol.b);
              }
            }
            const geo = new THREE.BufferGeometry();
            geo.setAttribute(
              "position",
              new THREE.Float32BufferAttribute(verts, 3),
            );
            geo.setAttribute(
              "color",
              new THREE.Float32BufferAttribute(colors, 3),
            );
            const mat = new THREE.LineBasicMaterial({
              vertexColors: true,
              transparent: true,
              opacity: side === 1 ? 0.95 : 0.6,
            });
            return new THREE.LineSegments(geo, mat);
          };
          trackGroup.add(buildEdgeLine(1));
          trackGroup.add(buildEdgeLine(-1));

          // 4. Start / Finish Line Gantry Bar
          const sf = pts[0];
          const srx = -sf.tz;
          const srz = sf.tx;
          const srl = Math.hypot(srx, srz) || 1;
          const sfBarGeo = new THREE.BoxGeometry(1.3, 0.06, 0.12);
          const sfBarMat = new THREE.MeshBasicMaterial({ color: "#f8fafc" });
          const sfBar = new THREE.Mesh(sfBarGeo, sfBarMat);
          sfBar.position.set(sf.x, sf.y + 0.04, sf.z);
          sfBar.rotation.y = Math.atan2(srx / srl, srz / srl);
          trackGroup.add(sfBar);

          builtKey = `${latest.slug}|${latest.overlayMode}|${latest.isLight}|${latest.gpsSpline?.length ?? 0}|${latest.miniSectors.length}`;
        };

        // Sleek 3D Sculpted Telemetry Car Beacons + Compound Halos + Aerodynamic Wake Trails
        const chevronShape = new THREE.Shape();
        chevronShape.moveTo(0, 0.34);
        chevronShape.lineTo(0.16, -0.22);
        chevronShape.lineTo(0, -0.1);
        chevronShape.lineTo(-0.16, -0.22);
        chevronShape.closePath();
        const chevronGeo = new THREE.ExtrudeGeometry(chevronShape, {
          depth: 0.09,
          bevelEnabled: true,
          bevelThickness: 0.02,
          bevelSize: 0.02,
          bevelSegments: 2,
        });
        chevronGeo.rotateX(Math.PI / 2);
        chevronGeo.translate(0, 0.14, 0);

        const haloGeo = new THREE.RingGeometry(0.24, 0.31, 24);
        haloGeo.rotateX(-Math.PI / 2);

        interface CarRig {
          group: InstanceType<typeof THREE.Group>;
          bodyMat: InstanceType<typeof THREE.MeshStandardMaterial>;
          haloMat: InstanceType<typeof THREE.MeshBasicMaterial>;
          trailLine: InstanceType<typeof THREE.Line>;
          trailPositions: Float32Array;
          trailMat: InstanceType<typeof THREE.LineBasicMaterial>;
        }

        const TRAIL_SEGS = 12;
        const carPool: CarRig[] = [];
        for (let i = 0; i < 20; i += 1) {
          const group = new THREE.Group();
          const bodyMat = new THREE.MeshStandardMaterial({
            color: "#ff8000",
            emissive: "#ff8000",
            emissiveIntensity: 0.38,
            roughness: 0.3,
            metalness: 0.4,
          });
          const body = new THREE.Mesh(chevronGeo, bodyMat);
          group.add(body);

          const haloMat = new THREE.MeshBasicMaterial({
            color: "#e8002d",
            side: THREE.DoubleSide,
            transparent: true,
            opacity: 0.92,
          });
          const halo = new THREE.Mesh(haloGeo, haloMat);
          halo.position.y = 0.04;
          group.add(halo);
          group.visible = false;
          scene.add(group);

          const trailPositions = new Float32Array(TRAIL_SEGS * 3);
          const trailGeo = new THREE.BufferGeometry();
          trailGeo.setAttribute(
            "position",
            new THREE.BufferAttribute(trailPositions, 3),
          );
          const trailMat = new THREE.LineBasicMaterial({
            color: "#ff8000",
            transparent: true,
            opacity: 0.55,
          });
          const trailLine = new THREE.Line(trailGeo, trailMat);
          trailLine.visible = false;
          scene.add(trailLine);

          carPool.push({
            group,
            bodyMat,
            haloMat,
            trailLine,
            trailPositions,
            trailMat,
          });
        }

        // Projected Pit-Rejoin Ghost Beacon + Uncertainty Arc
        const ghostGroup = new THREE.Group();
        const ghostMat = new THREE.MeshBasicMaterial({
          color: "#38bdf8",
          transparent: true,
          opacity: 0.88,
        });
        const ghostMesh = new THREE.Mesh(chevronGeo, ghostMat);
        ghostGroup.add(ghostMesh);
        const ghostRing = new THREE.Mesh(
          new THREE.RingGeometry(0.32, 0.44, 28).rotateX(-Math.PI / 2),
          new THREE.MeshBasicMaterial({
            color: "#38bdf8",
            transparent: true,
            opacity: 0.65,
            side: THREE.DoubleSide,
          }),
        );
        ghostRing.position.y = 0.05;
        ghostGroup.add(ghostRing);
        ghostGroup.visible = false;
        scene.add(ghostGroup);

        // Glowing Telemetry Scrub Laser Pillar (20Hz mode)
        const cursorPillarGeo = new THREE.CylinderGeometry(0.06, 0.06, 2.2, 12);
        const cursorPillarMat = new THREE.MeshBasicMaterial({
          color: "#fbbf24",
          transparent: true,
          opacity: 0.9,
        });
        const cursorPillar = new THREE.Mesh(cursorPillarGeo, cursorPillarMat);
        cursorPillar.visible = false;
        scene.add(cursorPillar);

        syncLatest();
        buildCircuitMeshes();
        setStageReady(true);

        const resize = () => {
          const rect = glCanvas.getBoundingClientRect();
          if (!rect.width || !rect.height) return;
          const dpr = Math.min(window.devicePixelRatio || 1, 2);
          renderer.setPixelRatio(dpr);
          renderer.setSize(rect.width, rect.height, false);
          camera.aspect = rect.width / rect.height;
          camera.updateProjectionMatrix();
          const hw = Math.round(rect.width * dpr);
          const hh = Math.round(rect.height * dpr);
          if (hudCanvas.width !== hw || hudCanvas.height !== hh) {
            hudCanvas.width = hw;
            hudCanvas.height = hh;
          }
        };
        resize();
        resizeObserver = new ResizeObserver(resize);
        resizeObserver.observe(glCanvas);

        const smoothCamPos = new THREE.Vector3(0, 14, 20);
        const smoothLookTarget = new THREE.Vector3(0, 0.6, 0);
        const desiredCamPos = new THREE.Vector3();
        const desiredLookTarget = new THREE.Vector3();
        const scratchProj = new THREE.Vector3();
        const scratchTargetWorld = new THREE.Vector3();
        let cameraSnapNext = true;
        let lastTime = performance.now();
        let stageVisible = true;
        let simPhaseClock = 0;

        const scheduleNextFrame = () => {
          if (disposed || rafId !== 0 || !stageVisible || document.hidden)
            return;
          rafId = requestAnimationFrame(renderFrame);
        };

        const renderFrame = (now: number) => {
          rafId = 0;
          if (disposed) return;
          const dt = Math.min(0.05, Math.max(0.001, (now - lastTime) / 1000));
          lastTime = now;
          simPhaseClock += dt * 0.022;

          if (latest.autoOrbit && !dragging) {
            yawOffset += dt * 0.14;
          }

          const desiredKey = `${latest.slug}|${latest.overlayMode}|${latest.isLight}|${latest.gpsSpline?.length ?? 0}|${latest.miniSectors.length}`;
          if (desiredKey !== builtKey) {
            scene.background = new THREE.Color(
              latest.isLight ? "#f0f1ec" : "#050507",
            );
            scene.fog = new THREE.FogExp2(
              latest.isLight ? "#f0f1ec" : "#050507",
              0.012,
            );
            glowFloorMat.color.set(latest.isLight ? "#e2e4dc" : "#0b111c");
            pulseRingMat.color.set(latest.isLight ? "#d93d00" : "#ff4d00");
            buildGrid(latest.isLight);
            buildCircuitMeshes();
          }

          // Smooth expanding telemetry radar ring (6.5s sweep cycle)
          const pulsePhase = (now * 0.000155) % 1;
          const pulseRadius = 3.5 + pulsePhase * 19.5;
          pulseRing.scale.set(pulseRadius, 1, pulseRadius);
          pulseRingMat.opacity =
            (1 - pulsePhase) * (latest.isLight ? 0.14 : 0.22);

          const screenLabels: {
            x: number;
            y: number;
            text: string;
            accent: string;
            priority: number;
          }[] = [];

          const cars = latest.frame?.cars ?? [];
          const leaderBase =
            ((((latest.frame?.lap_number ?? 1) * 0.13 + simPhaseClock) % 1) +
              1) %
            1;
          let hasTarget = false;
          let targetPhase = leaderBase;

          const hw = hudCanvas.clientWidth;
          const hh = hudCanvas.clientHeight;

          // Position cars (Race mode) or Rival traffic bubbles (Qualifying mode)
          if (
            latest.overlayMode === "qualifying" &&
            latest.rivalBubbles.length > 0
          ) {
            ghostGroup.visible = false;
            const bubbles = latest.rivalBubbles.slice(0, 20);
            for (let i = 0; i < 20; i += 1) {
              const rig = carPool[i];
              const b = bubbles[i];
              if (!b) {
                rig.group.visible = false;
                rig.trailLine.visible = false;
                continue;
              }
              const ph = (((b.phase_norm + simPhaseClock * 0.6) % 1) + 1) % 1;
              const pt = sampleCircuit(builtCircuit, ph);
              const modeHex =
                b.mode === "PUSH"
                  ? "#f43f5e"
                  : b.mode === "OUT_LAP"
                    ? "#f59e0b"
                    : "#2dd4bf";
              rig.bodyMat.color.set(modeHex);
              rig.bodyMat.emissive.set(modeHex);
              rig.haloMat.color.set(modeHex);
              rig.trailMat.color.set(modeHex);

              rig.group.position.set(pt.x, pt.y + 0.04, pt.z);
              rig.group.rotation.y = Math.atan2(pt.tx, pt.tz);
              rig.group.scale.setScalar(1.1);
              rig.group.visible = true;

              for (let s = 0; s < TRAIL_SEGS; s += 1) {
                const tp = sampleCircuit(builtCircuit, ph - s * 0.0045);
                rig.trailPositions[s * 3] = tp.x;
                rig.trailPositions[s * 3 + 1] = tp.y + 0.07;
                rig.trailPositions[s * 3 + 2] = tp.z;
              }
              rig.trailLine.geometry.attributes.position.needsUpdate = true;
              rig.trailLine.visible = true;

              if (i < 8) {
                scratchProj.set(pt.x, pt.y + 0.65, pt.z).project(camera);
                if (scratchProj.z < 1) {
                  screenLabels.push({
                    x: (scratchProj.x * 0.5 + 0.5) * hw,
                    y: (-scratchProj.y * 0.5 + 0.5) * hh,
                    text: `${b.driver_code} ${b.mode === "PUSH" ? "PUSH" : b.mode === "OUT_LAP" ? "OUT" : "COOL"}`,
                    accent: modeHex,
                    priority: i === 0 ? 10 : 5,
                  });
                }
              }
            }
          } else {
            for (let i = 0; i < 20; i += 1) {
              const rig = carPool[i];
              const car = cars[i];
              if (!car) {
                rig.group.visible = false;
                rig.trailLine.visible = false;
                continue;
              }
              const ph =
                (((leaderBase - car.gap_to_leader_s / builtCircuit.refLapS) %
                  1) +
                  1) %
                1;
              const pt = sampleCircuit(builtCircuit, ph);
              const isTarget = car.driver_number === latest.targetDn;
              const teamHex = getTeamColor(car.team_name);
              const compHex = compoundColor(car.compound);

              rig.bodyMat.color.set(teamHex);
              rig.bodyMat.emissive.set(teamHex);
              rig.bodyMat.emissiveIntensity = isTarget ? 0.85 : 0.42;
              rig.haloMat.color.set(compHex);
              rig.trailMat.color.set(teamHex);
              rig.trailMat.opacity = isTarget ? 0.92 : 0.42;

              rig.group.position.set(pt.x, pt.y + 0.04, pt.z);
              rig.group.rotation.y = Math.atan2(pt.tx, pt.tz);
              rig.group.scale.setScalar(isTarget ? 1.35 : 1.0);
              rig.group.visible = true;

              for (let s = 0; s < TRAIL_SEGS; s += 1) {
                const tp = sampleCircuit(
                  builtCircuit,
                  ph - s * (isTarget ? 0.006 : 0.0038),
                );
                rig.trailPositions[s * 3] = tp.x;
                rig.trailPositions[s * 3 + 1] = tp.y + 0.07;
                rig.trailPositions[s * 3 + 2] = tp.z;
              }
              rig.trailLine.geometry.attributes.position.needsUpdate = true;
              rig.trailLine.visible = true;

              if (isTarget) {
                hasTarget = true;
                targetPhase = ph;
                scratchTargetWorld.set(pt.x, pt.y + 0.25, pt.z);
              }

              if (i < 5 || isTarget) {
                scratchProj.set(pt.x, pt.y + 0.68, pt.z).project(camera);
                if (scratchProj.z < 1) {
                  screenLabels.push({
                    x: (scratchProj.x * 0.5 + 0.5) * hw,
                    y: (-scratchProj.y * 0.5 + 0.5) * hh,
                    text: `P${car.live_position} ${car.driver_code}`,
                    accent: teamHex,
                    priority: isTarget ? 100 : 20 - i,
                  });
                }
              }
            }

            // Projected Pit-Rejoin Ghost (active in Race mode when a pit lap is projected)
            if (
              hasTarget &&
              latest.overlayMode === "race" &&
              latest.pitLap !== null
            ) {
              const pitPenS = builtCircuit.pitLossS + latest.delayS;
              const ghostPh =
                (((targetPhase - pitPenS / builtCircuit.refLapS) % 1) + 1) % 1;
              const gp = sampleCircuit(builtCircuit, ghostPh);
              ghostGroup.position.set(gp.x, gp.y + 0.06, gp.z);
              ghostGroup.rotation.y = Math.atan2(gp.tx, gp.tz);
              const pulse = 1.0 + 0.14 * Math.sin(now * 0.005);
              ghostRing.scale.setScalar(pulse);
              ghostGroup.visible = true;

              scratchProj.set(gp.x, gp.y + 0.85, gp.z).project(camera);
              if (scratchProj.z < 1) {
                const lapTag = latest.pitLap ? `L${latest.pitLap} ` : "";
                screenLabels.push({
                  x: (scratchProj.x * 0.5 + 0.5) * hw,
                  y: (-scratchProj.y * 0.5 + 0.5) * hh,
                  text: `${lapTag}REJOIN (+${pitPenS.toFixed(0)}s)`,
                  accent: "#38bdf8",
                  priority: 90,
                });
              }
            } else {
              ghostGroup.visible = false;
            }
          }

          // 20Hz Telemetry Scrub Laser Beacon
          if (
            latest.overlayMode === "telemetry" &&
            latest.cursorNorm !== null
          ) {
            const cp = sampleCircuit(builtCircuit, latest.cursorNorm);
            cursorPillar.position.set(cp.x, cp.y + 1.1, cp.z);
            cursorPillar.visible = true;
            scratchProj.set(cp.x, cp.y + 2.35, cp.z).project(camera);
            if (scratchProj.z < 1) {
              screenLabels.push({
                x: (scratchProj.x * 0.5 + 0.5) * hw,
                y: (-scratchProj.y * 0.5 + 0.5) * hh,
                text: `DIST ${(latest.cursorNorm * 100).toFixed(0)}%`,
                accent: "#fbbf24",
                priority: 120,
              });
            }
          } else {
            cursorPillar.visible = false;
          }

          // Camera tracking
          if (latest.camMode === "chase" && hasTarget) {
            const dist = 8.2 / zoomLevel;
            desiredCamPos.set(
              scratchTargetWorld.x + Math.sin(yawOffset) * dist,
              scratchTargetWorld.y + 4.8 / zoomLevel,
              scratchTargetWorld.z + Math.cos(yawOffset) * dist,
            );
            desiredLookTarget.copy(scratchTargetWorld);
          } else {
            const dist = 34.5 / zoomLevel;
            const cy = Math.max(5.5, Math.sin(pitchAngle) * dist);
            const horiz = Math.cos(pitchAngle) * dist;
            desiredCamPos.set(
              Math.sin(yawOffset) * horiz,
              cy,
              Math.cos(yawOffset) * horiz,
            );
            desiredLookTarget.set(0, 0.5, 0);
          }

          if (cameraSnapNext) {
            smoothCamPos.copy(desiredCamPos);
            smoothLookTarget.copy(desiredLookTarget);
            cameraSnapNext = false;
          } else {
            const damp = 1 - Math.exp(-8.5 * dt);
            smoothCamPos.lerp(desiredCamPos, damp);
            smoothLookTarget.lerp(desiredLookTarget, damp);
          }
          camera.position.copy(smoothCamPos);
          camera.lookAt(smoothLookTarget);

          renderer.render(scene, camera);

          // Crisp 2D Broadcast Telemetry HUD Overlay with collision avoidance
          const hCtx = hudCanvas.getContext("2d");
          if (hCtx) {
            const dpr = Math.min(window.devicePixelRatio || 1, 2);
            hCtx.setTransform(dpr, 0, 0, dpr, 0, 0);
            hCtx.clearRect(0, 0, hw, hh);

            // Qualifying Clean-Air Zone Callout
            if (latest.overlayMode === "qualifying") {
              const cp = sampleCircuit(builtCircuit, 0.25);
              scratchProj.set(cp.x, cp.y + 0.85, cp.z).project(camera);
              if (scratchProj.z < 1) {
                screenLabels.push({
                  x: (scratchProj.x * 0.5 + 0.5) * hw,
                  y: (-scratchProj.y * 0.5 + 0.5) * hh,
                  text: "CLEAN-AIR WINDOW",
                  accent: "#10b981",
                  priority: 110,
                });
              }
            }

            // Sort labels by priority and suppress collisions
            screenLabels.sort((a, b) => b.priority - a.priority);
            const placed: { x: number; y: number; w: number; h: number }[] = [];
            hCtx.font = "600 11px 'JetBrains Mono', ui-monospace, monospace";
            hCtx.textBaseline = "middle";

            for (const lbl of screenLabels) {
              if (
                lbl.x < 30 ||
                lbl.x > hw - 30 ||
                lbl.y < 36 ||
                lbl.y > hh - 32
              )
                continue;
              const tw = hCtx.measureText(lbl.text).width + 18;
              const th = 20;
              const rx = lbl.x - tw * 0.5;
              const ry = lbl.y - th * 0.5;
              const overlaps = placed.some(
                (p) =>
                  rx < p.x + p.w + 4 &&
                  rx + tw + 4 > p.x &&
                  ry < p.y + p.h + 4 &&
                  ry + th + 4 > p.y,
              );
              if (overlaps) continue;
              placed.push({ x: rx, y: ry, w: tw, h: th });

              hCtx.fillStyle = latest.isLight
                ? "rgba(255, 255, 255, 0.92)"
                : "rgba(9, 13, 21, 0.88)";
              hCtx.strokeStyle = latest.isLight
                ? "rgba(15, 23, 42, 0.16)"
                : "rgba(148, 163, 184, 0.22)";
              hCtx.lineWidth = 1;
              hCtx.beginPath();
              hCtx.roundRect(rx, ry, tw, th, 4);
              hCtx.fill();
              hCtx.stroke();

              // Team / mode accent bar on left edge
              hCtx.fillStyle = lbl.accent;
              hCtx.fillRect(rx + 2, ry + 3, 3, th - 6);

              hCtx.fillStyle = latest.isLight ? "#0f172a" : "#f1f5f9";
              hCtx.textAlign = "left";
              hCtx.fillText(lbl.text, rx + 10, lbl.y);
            }

            // Subtle corner markers when using non-GPS fallback
            if (!builtCircuit.usesRealGps) {
              hCtx.font = "500 10px 'Plus Jakarta Sans', system-ui, sans-serif";
              hCtx.fillStyle = latest.isLight
                ? "rgba(51, 65, 85, 0.72)"
                : "rgba(148, 163, 184, 0.65)";
              hCtx.textAlign = "center";
              for (const c of builtCircuit.callouts) {
                const cp = sampleCircuit(builtCircuit, c.frac);
                scratchProj.set(cp.x, cp.y + 0.3, cp.z).project(camera);
                if (scratchProj.z >= 1) continue;
                const cx = (scratchProj.x * 0.5 + 0.5) * hw;
                const cy = (-scratchProj.y * 0.5 + 0.5) * hh;
                if (cx > 36 && cx < hw - 36 && cy > 36 && cy < hh - 36) {
                  hCtx.fillText(c.label, cx, cy);
                }
              }
            }

            // Top-left pit-wall telemetry header badge (suppressed when full-bleed HTML hero header is present)
            if (!latest.fullBleed) {
              hCtx.textAlign = "left";
              hCtx.fillStyle = latest.isLight ? "#0f172a" : "#eef2f7";
              hCtx.font = "600 12px 'Plus Jakarta Sans', system-ui, sans-serif";
              const gpsTag = builtCircuit.usesRealGps
                ? "FIA GPS track geometry"
                : "Circuit centerline";
              hCtx.fillText(
                `${builtCircuit.name}  |  ${builtCircuit.lengthKm}  |  ${gpsTag}`,
                14,
                20,
              );
            }

            // Bottom-left color legend matching current mode
            hCtx.font = "500 11px 'JetBrains Mono', ui-monospace, monospace";
            hCtx.fillStyle = latest.isLight ? "#334155" : "#94a3b8";
            const legend =
              latest.overlayMode === "telemetry"
                ? `Track rail: Green = ${latest.driverACode} faster mini-sector  |  Red = ${latest.driverBCode} faster  |  Gold marker = chart cursor`
                : latest.overlayMode === "qualifying"
                  ? "Cars: Red = Push lap  |  Amber = Out lap  |  Cyan = Cool-down  |  Green rail = Optimal clean-air window"
                  : "Track rail: Red = Sector 1  |  Blue = Sector 2  |  Violet = Sector 3  |  Pulsing blue chevron = Projected pit rejoin";
            hCtx.fillText(legend, 14, hh - 15);
          }

          scheduleNextFrame();
        };

        const io = new IntersectionObserver(
          (entries) => {
            stageVisible = entries.some((e) => e.isIntersecting);
            if (stageVisible && !document.hidden) scheduleNextFrame();
            else if (!stageVisible && rafId !== 0) {
              cancelAnimationFrame(rafId);
              rafId = 0;
            }
          },
          { threshold: 0.05 },
        );
        io.observe(glCanvas);

        const onVisChange = () => {
          if (document.hidden && rafId !== 0) {
            cancelAnimationFrame(rafId);
            rafId = 0;
          } else if (!document.hidden && stageVisible) {
            scheduleNextFrame();
          }
        };
        document.addEventListener("visibilitychange", onVisChange);

        activeRebuild = () => {
          syncLatest();
          scheduleNextFrame();
        };
        forceRenderFn = activeRebuild;
        syncLatest();
        renderFrame(performance.now());

        activeDestroy = () => {
          if (rafId !== 0) {
            cancelAnimationFrame(rafId);
            rafId = 0;
          }
          io.disconnect();
          document.removeEventListener("visibilitychange", onVisChange);
          disposeGroup(trackGroup);
          disposeGroup(dynamicOverlayGroup);
          disposeGroup(gridGroup);
          chevronGeo.dispose();
          haloGeo.dispose();
          pulseRingGeo.dispose();
          pulseRingMat.dispose();
          glowFloorGeo.dispose();
          glowFloorMat.dispose();
          cursorPillarGeo.dispose();
          cursorPillarMat.dispose();
          ghostMat.dispose();
          for (const rig of carPool) {
            rig.bodyMat.dispose();
            rig.haloMat.dispose();
            rig.trailLine.geometry.dispose();
            rig.trailMat.dispose();
          }
          renderer.dispose();
        };
      } catch {
        if (!disposed) setupFallback2D();
      }
    };

    const onDown = (ev: PointerEvent) => {
      dragging = true;
      lastPtr = { x: ev.clientX, y: ev.clientY };
      glCanvas.setPointerCapture(ev.pointerId);
    };
    const onMove = (ev: PointerEvent) => {
      if (!dragging || !lastPtr) return;
      const dx = ev.clientX - lastPtr.x;
      const dy = ev.clientY - lastPtr.y;
      lastPtr = { x: ev.clientX, y: ev.clientY };
      yawOffset += dx * 0.008;
      pitchAngle = Math.max(0.28, Math.min(1.5, pitchAngle + dy * 0.007));
      if (pitchAngle > 1.38) props.onModeChange?.("top");
      draw2DFallback?.();
    };
    const onUp = () => {
      dragging = false;
      lastPtr = null;
    };
    const onDblClick = () => {
      setCameraPreset("3d");
      props.onModeChange?.("3d");
    };

    glCanvas.addEventListener("pointerdown", onDown);
    glCanvas.addEventListener("pointermove", onMove);
    glCanvas.addEventListener("pointerup", onUp);
    glCanvas.addEventListener("pointercancel", onUp);
    glCanvas.addEventListener("dblclick", onDblClick);

    void initStage();

    return () => {
      disposed = true;
      if (rafId !== 0) cancelAnimationFrame(rafId);
      resizeObserver?.disconnect();
      glCanvas.removeEventListener("pointerdown", onDown);
      glCanvas.removeEventListener("pointermove", onMove);
      glCanvas.removeEventListener("pointerup", onUp);
      glCanvas.removeEventListener("pointercancel", onUp);
      glCanvas.removeEventListener("dblclick", onDblClick);
      activeDestroy?.();
    };
  });

  createEffect(
    () => [props.trackSlug, props.camMode] as const,
    ([slug, mode]) => {
      if (mode === "top") {
        yawOffset = 0.0;
        pitchAngle = 1.48;
        zoomLevel = 1.04;
      } else if (mode === "chase") {
        yawOffset = 0.25;
        pitchAngle = 0.44;
        zoomLevel = 1.55;
      } else {
        yawOffset = -0.52;
        pitchAngle = 0.64;
        zoomLevel = 1.0;
      }
      if (slug) forceRenderFn?.();
    },
  );

  createEffect(
    () =>
      [
        props.frame,
        props.targetDriverNumber,
        props.autoOrbit,
        props.rejoinPitLap,
        props.rejoinDelayS,
        props.isLightTheme,
        props.overlayMode,
        props.gpsSpline,
        props.rivalBubbles,
        props.miniSectors,
        props.telemetryCursorNorm,
      ] as const,
    () => {
      forceRenderFn?.();
    },
  );

  return (
    <div
      data-stage-ready={stageReady() ? "true" : "false"}
      {...stylex.attrs(
        styles.wrapper,
        props.isLightTheme && styles.wrapperLight,
        props.fullBleed && styles.wrapperFullBleed,
      )}
    >
      <canvas
        ref={(el) => {
          glCanvasRef = el;
        }}
        {...stylex.attrs(styles.canvas)}
        aria-label="Interactive 3D pit-wall circuit telemetry view"
      />
      <canvas
        ref={(el) => {
          hudCanvasRef = el;
        }}
        {...stylex.attrs(styles.hudCanvas)}
      />
      <div {...stylex.attrs(styles.zoomRow)}>
        <button
          type="button"
          {...stylex.attrs(styles.zoomBtn)}
          title="Zoom in"
          onClick={() => {
            zoomLevel = Math.min(1.9, zoomLevel + 0.14);
            forceRenderFn?.();
          }}
        >
          +
        </button>
        <button
          type="button"
          {...stylex.attrs(styles.zoomBtn)}
          title="Zoom out"
          onClick={() => {
            zoomLevel = Math.max(0.68, zoomLevel - 0.14);
            forceRenderFn?.();
          }}
        >
          -
        </button>
      </div>
    </div>
  );
}
