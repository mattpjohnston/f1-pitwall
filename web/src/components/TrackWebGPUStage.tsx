import * as stylex from "@stylexjs/stylex";
import { createEffect, createSignal, onSettled } from "solid-js";
import {
  getTeamColor,
  getTrackProfile,
  sampleSplineAtPhase,
  type TrackProfile,
} from "../data/circuits";
import { tokens } from "../styles/tokens.stylex";
import type { CameraMode, LapTimelineFrame, MiniSectorDelta, RivalTrafficBubble } from "../types";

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
  rivalBubbles?: readonly RivalTrafficBubble[];
  miniSectors?: readonly MiniSectorDelta[];
  telemetryCursorNorm?: number | null;
  driverACode?: string;
  driverBCode?: string;
  onModeChange?: (mode: CameraMode) => void;
}

const styles = stylex.create({
  wrapper: {
    position: "relative",
    width: "100%",
    height: "500px",
    borderRadius: "8px",
    overflow: "hidden",
    borderWidth: "1px",
    borderStyle: "solid",
    borderColor: tokens.borderSubtle,
    backgroundColor: "#0c1016",
    "@media (max-width: 720px)": {
      height: "310px",
    },
  },
  wrapperLight: {
    backgroundColor: "#eae6dc",
  },
  wrapperFullBleed: {
    height: "100%",
    minHeight: "100dvh",
    borderWidth: "0",
    borderRadius: "0",
  },
  vignette: {
    position: "absolute",
    inset: 0,
    pointerEvents: "none",
    background:
      "radial-gradient(ellipse at 64% 48%, transparent 32%, rgba(12, 16, 22, 0.72) 80%, #0c1016 100%)",
    zIndex: 1,
  },
  vignetteLight: {
    background:
      "radial-gradient(ellipse at 64% 48%, rgba(244, 242, 236, 0.12) 26%, rgba(244, 242, 236, 0.78) 76%, #f4f2ec 100%)",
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
    borderColor: "rgba(255,255,255,0.22)",
    backgroundColor: "rgba(12, 16, 22, 0.78)",
    color: "#f3f6fb",
    fontSize: "14px",
    fontWeight: 700,
    cursor: "pointer",
    lineHeight: 1,
  },
});

const WORLD_SCALE = 11.5;

export function TrackWebGPUStage(props: TrackWebGPUStageProps) {
  let glCanvasRef: HTMLCanvasElement | undefined = undefined;
  let hudCanvasRef: HTMLCanvasElement | undefined = undefined;

  const [stageReady, setStageReady] = createSignal(false);
  let zoomLevel = 1.0;
  let yawOffset = -0.58;
  let pitchAngle = 0.28;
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
      rivalBubbles: props.rivalBubbles ?? [],
      miniSectors: props.miniSectors ?? [],
      cursorNorm: props.telemetryCursorNorm ?? null,
      driverACode: props.driverACode ?? "A",
      driverBCode: props.driverBCode ?? "B",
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
      latest.rivalBubbles = props.rivalBubbles ?? [];
      latest.miniSectors = props.miniSectors ?? [];
      latest.cursorNorm = props.telemetryCursorNorm ?? null;
      latest.driverACode = props.driverACode ?? "A";
      latest.driverBCode = props.driverBCode ?? "B";
    };

    const setCameraPreset = (mode: CameraMode) => {
      if (mode === "top") {
        yawOffset = 0.0;
        pitchAngle = 1.48;
        zoomLevel = 1.02;
      } else if (mode === "chase") {
        yawOffset = 0.28;
        pitchAngle = 0.48;
        zoomLevel = 1.38;
      } else {
        yawOffset = -0.58;
        pitchAngle = 0.28;
        zoomLevel = 1.0;
      }
    };
    setCameraPreset(props.camMode);

    let activeThreeDestroy: (() => void) | null = null;
    let activeRebuildTrack: ((slug: string) => void) | null = null;
    let draw2DFallback: (() => void) | null = null;

    const setupFallback2D = () => {
      setStageReady(true);
      const ctx = hudCanvas.getContext("2d");
      if (!ctx) return;

      const draw = () => {
        const rect = hudCanvas.getBoundingClientRect();
        if (!rect.width || !rect.height) return;
        const dpr = Math.min(window.devicePixelRatio || 1, 2);
        const targetW = Math.round(rect.width * dpr);
        const targetH = Math.round(rect.height * dpr);
        if (hudCanvas.width !== targetW || hudCanvas.height !== targetH) {
          hudCanvas.width = targetW;
          hudCanvas.height = targetH;
        }
        ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
        const w = rect.width;
        const h = rect.height;
        ctx.clearRect(0, 0, w, h);
        ctx.fillStyle = latest.isLight ? "#eae6dc" : "#0c1016";
        ctx.fillRect(0, 0, w, h);

        const prof = getTrackProfile(latest.slug);
        const project = (pt: { x: number; y: number; z: number }) => ({
          x: w * 0.5 + pt.x * w * 0.38 * zoomLevel,
          y: h * 0.52 - pt.y * h * 0.36 * zoomLevel - pt.z * 26,
        });

        ctx.lineCap = "round";
        ctx.lineJoin = "round";
        ctx.beginPath();
        prof.spline.points.forEach((p, idx) => {
          const q = project(p);
          if (idx === 0) ctx.moveTo(q.x, q.y);
          else ctx.lineTo(q.x, q.y);
        });
        ctx.closePath();
        ctx.strokeStyle = "#262b33";
        ctx.lineWidth = 14;
        ctx.stroke();

        const cars = latest.frame?.cars ?? [];
        const leader = cars[0];
        const leaderPhase = leader
          ? ((((latest.frame?.lap_number ?? 1) * 0.13) % 1) + 1) % 1
          : 0.08;
        cars.slice(0, 20).forEach((c) => {
          const phase = (((leaderPhase - c.gap_to_leader_s / prof.refLapS) % 1) + 1) % 1;
          const pt = sampleSplineAtPhase(prof, phase);
          const q = project(pt);
          ctx.beginPath();
          ctx.arc(q.x, q.y, c.driver_number === latest.targetDn ? 6 : 4, 0, Math.PI * 2);
          ctx.fillStyle = getTeamColor(c.team_name);
          ctx.fill();
        });
      };
      draw2DFallback = draw;
      draw();
    };

    const initStage = async () => {
      try {
        const [THREE, { GLTFLoader }, { RGBELoader }, { RoomEnvironment }] = await Promise.all([
          import("three/webgpu"),
          import("three/addons/loaders/GLTFLoader.js"),
          import("three/addons/loaders/RGBELoader.js"),
          import("three/addons/environments/RoomEnvironment.js"),
        ]);
        if (disposed) return;

        const renderer = new THREE.WebGPURenderer({
          canvas: glCanvas,
          antialias: true,
          alpha: true,
        });
        renderer.toneMapping = THREE.AgXToneMapping;
        renderer.toneMappingExposure = 1.02;
        renderer.shadowMap.enabled = true;

        const texLoader = new THREE.TextureLoader();
        const gltfLoader = new GLTFLoader();
        const rgbeLoader = new RGBELoader();

        const loadTex = (url: string, srgb = true) =>
          new Promise<InstanceType<typeof THREE.Texture> | null>((resolve) => {
            texLoader.load(
              url,
              (tex) => {
                if (srgb) tex.colorSpace = THREE.SRGBColorSpace;
                tex.wrapS = THREE.RepeatWrapping;
                tex.wrapT = THREE.RepeatWrapping;
                tex.anisotropy = 8;
                resolve(tex);
              },
              undefined,
              () => resolve(null),
            );
          });

        const loadHdr = (url: string) =>
          new Promise<InstanceType<typeof THREE.DataTexture> | null>((resolve) => {
            rgbeLoader.load(
              url,
              (hdr) => {
                hdr.mapping = THREE.EquirectangularReflectionMapping;
                resolve(hdr as unknown as InstanceType<typeof THREE.DataTexture>);
              },
              undefined,
              () => resolve(null),
            );
          });

        const loadGlb = (url: string) =>
          new Promise<InstanceType<typeof THREE.Group> | null>((resolve) => {
            gltfLoader.load(
              url,
              (gltf) => resolve(gltf.scene as unknown as InstanceType<typeof THREE.Group>),
              undefined,
              () => resolve(null),
            );
          });

        const [
          ,
          carTemplate,
          towerTemplate,
          sakhirTowerTemplate,
          pitBuildingTemplate,
          grandstandTemplate,
          asphaltTex,
          asphaltNormalTex,
          asphaltRoughTex,
          sandTex,
          sandNormalTex,
          grassTex,
          grassNormalTex,
          bahrainHdr,
          silverstoneHdr,
        ] = await Promise.all([
          renderer.init(),
          loadGlb("/models/f1_car.glb"),
          loadGlb("/models/floodlight_tower.glb"),
          loadGlb("/models/sakhir_tower.glb"),
          loadGlb("/models/pit_building.glb"),
          loadGlb("/models/grandstand.glb"),
          loadTex("/textures/asphalt_albedo.jpg", true),
          loadTex("/textures/asphalt_normal.jpg", false),
          loadTex("/textures/asphalt_rough.jpg", false),
          loadTex("/textures/sand_albedo.jpg", true),
          loadTex("/textures/sand_normal.jpg", false),
          loadTex("/textures/grass_albedo.jpg", true),
          loadTex("/textures/grass_normal.jpg", false),
          loadHdr("/hdri/bahrain_sunset_2k.hdr"),
          loadHdr("/hdri/silverstone_overcast_2k.hdr"),
        ]);

        if (disposed) {
          renderer.dispose();
          return;
        }
        setStageReady(true);

        const enableShadows = (obj: InstanceType<typeof THREE.Object3D>) => {
          obj.traverse((child) => {
            if ("isMesh" in child && (child as { isMesh?: boolean }).isMesh) {
              child.castShadow = true;
              child.receiveShadow = true;
            }
          });
        };

        const scene = new THREE.Scene();
        const camera = new THREE.PerspectiveCamera(42, 16 / 9, 0.1, 240);
        camera.position.set(0, 18, 22);

        const ambient = new THREE.AmbientLight(0xdbeafe, 0.55);
        scene.add(ambient);
        const keyLight = new THREE.DirectionalLight(0xffe6c4, 2.8);
        keyLight.position.set(18, 24, 14);
        keyLight.castShadow = true;
        keyLight.shadow.mapSize.set(2048, 2048);
        keyLight.shadow.camera.near = 2;
        keyLight.shadow.camera.far = 72;
        keyLight.shadow.camera.left = -20;
        keyLight.shadow.camera.right = 20;
        keyLight.shadow.camera.top = 20;
        keyLight.shadow.camera.bottom = -20;
        keyLight.shadow.bias = -0.0005;
        scene.add(keyLight);
        const fillLight = new THREE.DirectionalLight(0x93c5fd, 0.72);
        fillLight.position.set(-18, 12, -14);
        scene.add(fillLight);

        let fallbackEnvTarget: { dispose?: () => void } | null = null;
        let bahrainEnvTarget: { texture?: unknown; dispose?: () => void } | null = null;
        let silverstoneEnvTarget: { texture?: unknown; dispose?: () => void } | null = null;
        try {
          const pmrem = new THREE.PMREMGenerator(renderer);
          if (bahrainHdr) {
            bahrainEnvTarget = pmrem.fromEquirectangular(bahrainHdr);
          }
          if (silverstoneHdr) {
            silverstoneEnvTarget = pmrem.fromEquirectangular(silverstoneHdr);
          }
          if (!bahrainEnvTarget && !silverstoneEnvTarget) {
            fallbackEnvTarget = pmrem.fromScene(new RoomEnvironment(), 0.04);
            scene.environment = (fallbackEnvTarget as { texture?: unknown }).texture as never;
          }
          scene.environmentIntensity = 0.85;
          pmrem.dispose();
        } catch {
          // Headless fallback without PMREM
        }

        const sceneFog = new THREE.FogExp2(0x2a1f18, 0.011);
        scene.fog = sceneFog;

        if (sandTex) sandTex.repeat.set(24, 24);
        if (sandNormalTex) sandNormalTex.repeat.set(24, 24);
        if (grassTex) grassTex.repeat.set(24, 24);
        if (grassNormalTex) grassNormalTex.repeat.set(24, 24);

        const terrainMat = new THREE.MeshStandardMaterial({
          map: sandTex ?? undefined,
          normalMap: sandNormalTex ?? undefined,
          normalScale: new THREE.Vector2(0.55, 0.55),
          color: 0xd4c0a5,
          roughness: 0.94,
          metalness: 0.02,
        });
        const terrainPlane = new THREE.Mesh(new THREE.CircleGeometry(94, 64), terrainMat);
        terrainPlane.rotation.x = -Math.PI / 2;
        terrainPlane.position.y = -0.18;
        terrainPlane.receiveShadow = true;
        scene.add(terrainPlane);

        const trackGroup = new THREE.Group();
        const pitGroup = new THREE.Group();
        const propsGroup = new THREE.Group();
        scene.add(trackGroup, pitGroup, propsGroup);

        // Translucent cobalt-blue Blender pit-rejoin ghost car
        const ghostGroup = new THREE.Group();
        const ghostMat = new THREE.MeshPhysicalMaterial({
          color: 0x3b82f6,
          emissive: 0x1d4ed8,
          emissiveIntensity: 0.85,
          roughness: 0.2,
          transparent: true,
          opacity: 0.62,
        });
        if (carTemplate) {
          const ghostModel = carTemplate.clone(true);
          ghostModel.scale.setScalar(1.38);
          ghostModel.traverse((child) => {
            if ("isMesh" in child && (child as { isMesh?: boolean }).isMesh) {
              (child as unknown as { material: unknown }).material = ghostMat;
            }
          });
          ghostGroup.add(ghostModel);
        } else {
          const fallbackGhost = new THREE.Mesh(new THREE.BoxGeometry(0.46, 0.16, 0.92), ghostMat);
          fallbackGhost.position.y = 0.12;
          ghostGroup.add(fallbackGhost);
        }
        ghostGroup.visible = false;
        scene.add(ghostGroup);

        // Pool of 20 cloned sculpted Blender F1 cars reusing geometries + shared team clearcoat materials
        const MAX_CARS = 20;
        const teamMaterialCache = new Map<
          string,
          InstanceType<typeof THREE.MeshPhysicalMaterial>
        >();
        const getLiveryMaterial = (teamName: string) => {
          const hex = getTeamColor(teamName);
          let mat = teamMaterialCache.get(hex);
          if (!mat) {
            mat = new THREE.MeshPhysicalMaterial({
              color: new THREE.Color(hex),
              metalness: 0.52,
              roughness: 0.24,
              clearcoat: 1.0,
              clearcoatRoughness: 0.08,
            });
            teamMaterialCache.set(hex, mat);
          }
          return mat;
        };

        const compoundMaterialCache = new Map<
          string,
          InstanceType<typeof THREE.MeshStandardMaterial>
        >();
        const getCompoundMaterial = (compound: string) => {
          const key = compound.toUpperCase();
          let mat = compoundMaterialCache.get(key);
          if (!mat) {
            const hex =
              key === "SOFT"
                ? 0xef4444
                : key === "MEDIUM"
                  ? 0xfacc15
                  : key === "HARD"
                    ? 0xf8fafc
                    : key === "INTERMEDIATE"
                      ? 0x22c55e
                      : 0x3b82f6;
            mat = new THREE.MeshStandardMaterial({ color: hex, roughness: 0.35, metalness: 0.05 });
            compoundMaterialCache.set(key, mat);
          }
          return mat;
        };

        const carPool: InstanceType<typeof THREE.Group>[] = [];
        const fallbackChassisGeo = new THREE.BoxGeometry(0.44, 0.15, 0.96);
        fallbackChassisGeo.translate(0, 0.12, 0);

        for (let i = 0; i < MAX_CARS; i++) {
          const wrapper = new THREE.Group();
          if (carTemplate) {
            const clone = carTemplate.clone(true);
            clone.scale.setScalar(1.32);
            enableShadows(clone);
            wrapper.add(clone);
          } else {
            wrapper.add(new THREE.Mesh(fallbackChassisGeo, getLiveryMaterial("default")));
          }
          wrapper.visible = false;
          carPool.push(wrapper);
          scene.add(wrapper);
        }

        const rainCount = 420;
        const rainPos = new Float32Array(rainCount * 3);
        for (let i = 0; i < rainCount; i++) {
          rainPos[i * 3] = (((i * 73) % 100) / 100 - 0.5) * 28;
          rainPos[i * 3 + 1] = ((i * 29) % 100) / 10;
          rainPos[i * 3 + 2] = (((i * 53) % 100) / 100 - 0.5) * 24;
        }
        const rainGeo = new THREE.BufferGeometry();
        rainGeo.setAttribute("position", new THREE.Float32BufferAttribute(rainPos, 3));
        const rainPoints = new THREE.Points(
          rainGeo,
          new THREE.PointsMaterial({
            color: 0x93c5fd,
            size: 0.085,
            transparent: true,
            opacity: 0.5,
          }),
        );
        rainPoints.visible = false;
        scene.add(rainPoints);

        const toWorldInto = (
          p: { x: number; y: number; z: number },
          out: InstanceType<typeof THREE.Vector3>,
        ) => out.set(p.x * WORLD_SCALE, p.z * 3.4, -p.y * WORLD_SCALE);

        const toWorld = (p: { x: number; y: number; z: number }) =>
          new THREE.Vector3(p.x * WORLD_SCALE, p.z * 3.4, -p.y * WORLD_SCALE);

        const disposeObject3DTree = (root: {
          children: unknown[];
          geometry?: { dispose?: () => void };
          material?: unknown;
        }) => {
          while (root.children.length > 0) {
            const child = root.children.pop() as typeof root | undefined;
            if (!child) continue;
            disposeObject3DTree(child);
            child.geometry?.dispose?.();
            const mat = child.material;
            if (Array.isArray(mat)) {
              for (const m of mat) (m as { dispose?: () => void }).dispose?.();
            } else if (mat) {
              (mat as { dispose?: () => void }).dispose?.();
            }
          }
        };

        let roadMatRef: InstanceType<typeof THREE.MeshStandardMaterial> | null = null;
        let builtProfile: TrackProfile = getTrackProfile(latest.slug);

        const buildTrackGeometry = (slug: string) => {
          disposeObject3DTree(trackGroup);
          disposeObject3DTree(pitGroup);
          disposeObject3DTree(propsGroup);
          roadMatRef = null;

          builtProfile = getTrackProfile(slug);
          const pts = builtProfile.spline.points.map(toWorld);
          const n = pts.length;
          const halfW = 0.66;
          const positions: number[] = [];
          const uvs: number[] = [];
          const indices: number[] = [];
          const leftEdge: InstanceType<typeof THREE.Vector3>[] = [];
          const rightEdge: InstanceType<typeof THREE.Vector3>[] = [];
          let cumDist = 0;

          for (let i = 0; i < n; i++) {
            const p = pts[i];
            const nxt = pts[(i + 1) % n];
            const segLen = p.distanceTo(nxt);
            const tan = new THREE.Vector3().subVectors(nxt, p).normalize();
            const side = new THREE.Vector3(-tan.z, 0, tan.x).multiplyScalar(halfW);

            const lx = p.x - side.x;
            const lz = p.z - side.z;
            const rx = p.x + side.x;
            const rz = p.z + side.z;
            positions.push(lx, p.y, lz, rx, p.y, rz);
            uvs.push(0, cumDist * 0.48, 1, cumDist * 0.48);
            leftEdge.push(new THREE.Vector3(lx, p.y + 0.015, lz));
            rightEdge.push(new THREE.Vector3(rx, p.y + 0.015, rz));
            cumDist += segLen;

            const iNext = (i + 1) % n;
            const v0 = i * 2;
            const v1 = i * 2 + 1;
            const v2 = iNext * 2;
            const v3 = iNext * 2 + 1;
            indices.push(v0, v2, v1, v1, v2, v3);
          }

          const roadGeo = new THREE.BufferGeometry();
          roadGeo.setAttribute("position", new THREE.Float32BufferAttribute(positions, 3));
          roadGeo.setAttribute("uv", new THREE.Float32BufferAttribute(uvs, 2));
          roadGeo.setIndex(indices);
          roadGeo.computeVertexNormals();

          const roadMat = new THREE.MeshStandardMaterial({
            map: asphaltTex ?? undefined,
            normalMap: asphaltNormalTex ?? undefined,
            roughnessMap: asphaltRoughTex ?? undefined,
            normalScale: new THREE.Vector2(0.9, 0.9),
            color: asphaltTex ? 0xdbe3ec : 0x262b33,
            roughness: 0.8,
            metalness: 0.06,
            side: THREE.DoubleSide,
          });
          roadMatRef = roadMat;
          const roadMesh = new THREE.Mesh(roadGeo, roadMat);
          roadMesh.receiveShadow = true;
          trackGroup.add(roadMesh);

          // Crisp white FIA painted track boundary lines
          const lineMat = new THREE.MeshStandardMaterial({ color: 0xf1f5f9, roughness: 0.45 });
          for (const edgePts of [leftEdge, rightEdge]) {
            const edgeGeo = new THREE.TubeGeometry(
              new THREE.CatmullRomCurve3(edgePts, true),
              Math.max(64, n * 2),
              0.022,
              4,
              true,
            );
            trackGroup.add(new THREE.Mesh(edgeGeo, lineMat));
          }

          // Asphalt pit lane apron
          const pitPts = builtProfile.pitSpline.map(toWorld);
          if (pitPts.length >= 2) {
            const pitGeo = new THREE.TubeGeometry(
              new THREE.CatmullRomCurve3(pitPts, false),
              36,
              0.11,
              5,
              false,
            );
            pitGroup.add(
              new THREE.Mesh(
                pitGeo,
                new THREE.MeshStandardMaterial({
                  map: asphaltTex ?? undefined,
                  color: 0x3b4454,
                  roughness: 0.65,
                }),
              ),
            );
          }

          // Alternating red-and-white sculpted apex kerbs on sharp corners
          const redKerbMat = new THREE.MeshStandardMaterial({ color: 0xdc2626, roughness: 0.55 });
          const whiteKerbMat = new THREE.MeshStandardMaterial({ color: 0xf8fafc, roughness: 0.55 });
          const kerbBlockGeo = new THREE.BoxGeometry(0.18, 0.036, 0.28);
          for (let i = 1; i < n - 1; i++) {
            const pPrev = pts[(i - 1 + n) % n];
            const pCur = pts[i];
            const pNext = pts[(i + 1) % n];
            const v1 = new THREE.Vector3().subVectors(pCur, pPrev).normalize();
            const v2 = new THREE.Vector3().subVectors(pNext, pCur).normalize();
            const crossY = v1.z * v2.x - v1.x * v2.z;
            if (Math.abs(crossY) > 0.2) {
              const sideVec = new THREE.Vector3(-v1.z, 0, v1.x).multiplyScalar(
                crossY > 0 ? -(halfW + 0.08) : halfW + 0.08,
              );
              const kMesh = new THREE.Mesh(kerbBlockGeo, i % 2 === 0 ? redKerbMat : whiteKerbMat);
              kMesh.position.set(pCur.x + sideVec.x, pCur.y + 0.01, pCur.z + sideVec.z);
              kMesh.rotation.y = Math.atan2(v1.x, v1.z);
              trackGroup.add(kMesh);
            }
          }

          // Stadium floodlight towers around perimeter (sculpted Blender masts)
          if (towerTemplate) {
            const towerStep = Math.max(8, Math.floor(n / 7));
            for (let i = 0; i < n; i += towerStep) {
              const p = pts[i];
              const nxt = pts[(i + 1) % n];
              const tan = new THREE.Vector3().subVectors(nxt, p).normalize();
              const outSide = new THREE.Vector3(-tan.z, 0, tan.x).multiplyScalar(2.4);
              const mast = towerTemplate.clone(true);
              mast.scale.setScalar(0.85);
              mast.position.set(p.x + outSide.x, -0.18, p.z + outSide.z);
              mast.lookAt(p.x, -0.18, p.z);
              enableShadows(mast);
              propsGroup.add(mast);
            }
          }

          // Detailed Start/Finish timing gantry, painted grid boxes & Bahrain/Circuit landmarks
          const p0 = pts[0];
          const p1 = pts[1];
          const sfTan = new THREE.Vector3().subVectors(p1, p0).normalize();
          const sfRight = new THREE.Vector3(-sfTan.z, 0, sfTan.x);
          const sfYaw = Math.atan2(sfTan.x, sfTan.z);

          // Painted FIA Start/Finish strip & 6 starting grid slots
          const gridMat = new THREE.MeshStandardMaterial({ color: 0xf8fafc, roughness: 0.4 });
          const sfStrip = new THREE.Mesh(new THREE.BoxGeometry(halfW * 1.9, 0.014, 0.14), gridMat);
          sfStrip.position.set(p0.x, p0.y + 0.012, p0.z);
          sfStrip.rotation.y = sfYaw;
          trackGroup.add(sfStrip);
          for (let g = 1; g <= 6; g++) {
            const sideSign = g % 2 === 0 ? 0.24 : -0.24;
            const slot = new THREE.Mesh(new THREE.BoxGeometry(0.24, 0.012, 0.045), gridMat);
            slot.position
              .copy(p0)
              .addScaledVector(sfTan, -0.55 * g)
              .addScaledVector(sfRight, sideSign);
            slot.position.y = p0.y + 0.012;
            slot.rotation.y = sfYaw;
            trackGroup.add(slot);
          }

          // Main Straight Pit Garages & Paddock Complex (aligned along main straight, clear of corners)
          const midSf = pts[Math.min(n - 1, Math.max(1, Math.floor(n * 0.04)))];
          if (pitBuildingTemplate) {
            const pitBldg = pitBuildingTemplate.clone(true);
            pitBldg.scale.setScalar(0.52);
            pitBldg.position
              .copy(midSf)
              .addScaledVector(sfRight, 2.05)
              .addScaledVector(sfTan, 0.45);
            pitBldg.position.y = -0.18;
            pitBldg.rotation.y = sfYaw - Math.PI * 0.5;
            enableShadows(pitBldg);
            propsGroup.add(pitBldg);
          }

          // Main Grandstand with curved tensile sail roof across from Pit Garages
          if (grandstandTemplate) {
            const stand = grandstandTemplate.clone(true);
            stand.scale.setScalar(0.54);
            stand.position.copy(midSf).addScaledVector(sfRight, -2.25).addScaledVector(sfTan, 0.45);
            stand.position.y = -0.18;
            stand.rotation.y = sfYaw + Math.PI * 0.5;
            enableShadows(stand);
            propsGroup.add(stand);
          }

          // Iconic Bahrain Sakhir VIP Control Tower in open desert infield
          if (sakhirTowerTemplate && slug !== "2025_silverstone") {
            const tower = sakhirTowerTemplate.clone(true);
            tower.scale.setScalar(0.68);
            tower.position.copy(midSf).addScaledVector(sfRight, 3.85).addScaledVector(sfTan, 2.9);
            tower.position.y = -0.18;
            enableShadows(tower);
            propsGroup.add(tower);
          }

          const gantry = new THREE.Group();
          const trussMat = new THREE.MeshStandardMaterial({
            color: 0x334155,
            metalness: 0.72,
            roughness: 0.35,
          });
          const lightMat = new THREE.MeshStandardMaterial({
            color: 0xffedd5,
            emissive: 0xfb923c,
            emissiveIntensity: 1.8,
          });
          const bar = new THREE.Mesh(new THREE.BoxGeometry(1.62, 0.16, 0.22), trussMat);
          bar.position.y = 0.94;
          const strip = new THREE.Mesh(new THREE.BoxGeometry(1.1, 0.05, 0.24), lightMat);
          strip.position.y = 0.93;
          const pLeft = new THREE.Mesh(new THREE.BoxGeometry(0.1, 0.96, 0.12), trussMat);
          pLeft.position.set(-0.76, 0.48, 0);
          const pRight = new THREE.Mesh(new THREE.BoxGeometry(0.1, 0.96, 0.12), trussMat);
          pRight.position.set(0.76, 0.48, 0);
          gantry.add(bar, strip, pLeft, pRight);
          gantry.position.copy(p0);
          gantry.rotation.y = sfYaw;
          enableShadows(gantry);
          trackGroup.add(gantry);
        };

        buildTrackGeometry(latest.slug);
        activeRebuildTrack = buildTrackGeometry;

        const resizeAll = () => {
          const rect = glCanvas.getBoundingClientRect();
          if (!rect.width || !rect.height) return;
          renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
          renderer.setSize(rect.width, rect.height, false);
          camera.aspect = rect.width / rect.height;
          camera.updateProjectionMatrix();

          const dpr = Math.min(window.devicePixelRatio || 1, 2);
          const hW = Math.round(rect.width * dpr);
          const hH = Math.round(rect.height * dpr);
          if (hudCanvas.width !== hW || hudCanvas.height !== hH) {
            hudCanvas.width = hW;
            hudCanvas.height = hH;
          }
        };
        resizeAll();
        resizeObserver = new ResizeObserver(resizeAll);
        resizeObserver.observe(glCanvas);

        const screenLabels: { x: number; y: number; text: string; bg: string; fg: string }[] = [];
        let simClock = 0;
        let lastTs = performance.now();

        const scratchPos = new THREE.Vector3();
        const scratchNext = new THREE.Vector3();
        const scratchTargetWorld = new THREE.Vector3();
        const scratchProj = new THREE.Vector3();
        const scratchGhostPos = new THREE.Vector3();
        const scratchGhostNext = new THREE.Vector3();
        const scratchCallout = new THREE.Vector3();
        const desiredCamPos = new THREE.Vector3(0, 18, 22);
        const desiredLookTarget = new THREE.Vector3(0, 0.3, 0);
        const smoothCamPos = new THREE.Vector3(0, 18, 22);
        const smoothLookTarget = new THREE.Vector3(0, 0.3, 0);
        let cameraSnapNext = true;
        let stageVisible = true;

        const scheduleNextFrame = () => {
          if (disposed || !stageVisible || document.hidden || rafId !== 0) return;
          lastTs = performance.now();
          rafId = requestAnimationFrame(renderFrame);
        };

        const renderFrame = (now: number) => {
          rafId = 0;
          if (disposed) return;
          const dt = Math.min(0.05, Math.max(0.001, (now - lastTs) / 1000));
          lastTs = now;
          simClock += dt;

          if (latest.autoOrbit && !dragging) {
            yawOffset += dt * 0.22;
          }

          const frame = latest.frame;
          const cars = frame?.cars ?? [];
          const prof = builtProfile;
          const isWet = (frame?.rainfall ?? 0) > 0;
          const isBritish = latest.slug === "2025_silverstone";

          const activeHdr = isBritish ? silverstoneHdr : bahrainHdr;
          const activeEnv = isBritish ? silverstoneEnvTarget : bahrainEnvTarget;
          if (activeHdr) {
            scene.background = activeHdr;
            scene.backgroundIntensity = latest.isLight ? 0.95 : 0.48;
          } else {
            scene.background = new THREE.Color(latest.isLight ? 0xeae6dc : 0x0f141d);
          }
          if (activeEnv?.texture) {
            scene.environment = activeEnv.texture as never;
            scene.environmentIntensity = latest.isLight ? 0.92 : 0.65;
          }
          const wantMap = (isBritish ? grassTex : sandTex) ?? null;
          const wantNorm = (isBritish ? grassNormalTex : sandNormalTex) ?? null;
          if (terrainMat.map !== wantMap) {
            terrainMat.map = wantMap;
            terrainMat.normalMap = wantNorm;
            terrainMat.needsUpdate = true;
          }
          sceneFog.color.setHex(
            latest.isLight ? (isBritish ? 0xa3b39a : 0xc5a888) : isBritish ? 0x161f19 : 0x261a14,
          );
          terrainMat.color.setHex(
            latest.isLight ? (isBritish ? 0xb4c7a8 : 0xdcc5a4) : isBritish ? 0x2c3c30 : 0x523e2e,
          );
          ambient.intensity = latest.isLight ? 0.85 : isBritish ? 0.55 : 0.48;
          keyLight.intensity = latest.isLight ? 3.1 : 2.3;

          rainPoints.visible = isWet;
          if (isWet) rainPoints.rotation.y = simClock * 0.15;
          if (roadMatRef) {
            roadMatRef.roughness = isWet ? 0.22 : 0.76;
            roadMatRef.metalness = isWet ? 0.32 : 0.08;
          }

          const leader = cars[0];
          const basePhase = leader
            ? ((((latest.frame?.lap_number ?? 1) * 0.14 + simClock * 0.045) % 1) + 1) % 1
            : 0.08;

          scratchTargetWorld.set(0, 0, 0);
          let hasTarget = false;
          screenLabels.length = 0;

          const count = Math.min(MAX_CARS, cars.length);
          for (let i = 0; i < MAX_CARS; i++) {
            const carObj = carPool[i];
            if (i >= count) {
              carObj.visible = false;
              continue;
            }
            const c = cars[i];
            const phase = (((basePhase - c.gap_to_leader_s / prof.refLapS) % 1) + 1) % 1;
            const curP = sampleSplineAtPhase(prof, phase);
            const nextP = sampleSplineAtPhase(prof, phase + 0.006);
            toWorldInto(curP, scratchPos);
            toWorldInto(nextP, scratchNext);
            const heading = Math.atan2(scratchNext.x - scratchPos.x, scratchNext.z - scratchPos.z);

            const isTarget = c.driver_number === latest.targetDn;
            carObj.visible = true;
            carObj.position.set(scratchPos.x, scratchPos.y + 0.02, scratchPos.z);
            carObj.rotation.y = heading;
            carObj.scale.setScalar(isTarget ? 1.24 : 0.96);

            // Apply metallic clearcoat livery and Pirelli compound stripe per car
            const targetMat = getLiveryMaterial(c.team_name);
            const stripeMat = getCompoundMaterial(c.compound);
            const styleKey = `${c.team_name}|${c.compound}`;
            if (carObj.userData.styleKey !== styleKey) {
              carObj.userData.styleKey = styleKey;
              carObj.traverse((node) => {
                if ("isMesh" in node && (node as { isMesh?: boolean }).isMesh) {
                  const m = (node as { material?: { name?: string } }).material;
                  if (!m?.name || m.name === "LiveryBody") {
                    (node as unknown as { material: unknown }).material = targetMat;
                  } else if (m.name === "TyreStripe") {
                    (node as unknown as { material: unknown }).material = stripeMat;
                  }
                }
              });
            }

            if (isTarget) {
              scratchTargetWorld.copy(scratchPos);
              hasTarget = true;
            }

            if (isTarget || i < 4) {
              scratchProj.copy(scratchPos);
              scratchProj.y += 0.58;
              scratchProj.project(camera);
              if (scratchProj.z < 1) {
                screenLabels.push({
                  x: (scratchProj.x * 0.5 + 0.5) * hudCanvas.clientWidth,
                  y: (-scratchProj.y * 0.5 + 0.5) * hudCanvas.clientHeight,
                  text: `P${c.live_position} ${c.driver_code}`,
                  bg: isTarget ? "#0f766e" : "rgba(15, 23, 42, 0.85)",
                  fg: "#f8fafc",
                });
              }
            }
          }

          const targetCar = cars.find((c) => c.driver_number === latest.targetDn);
          if (targetCar) {
            const targetPhase =
              (((basePhase - targetCar.gap_to_leader_s / prof.refLapS) % 1) + 1) % 1;
            const pitPenS =
              (prof.pitLossS || 22.0) + Math.min(8.0, Math.max(0.0, latest.delayS * 0.25));
            const ghostPhase = (((targetPhase - pitPenS / prof.refLapS) % 1) + 1) % 1;
            toWorldInto(sampleSplineAtPhase(prof, ghostPhase), scratchGhostPos);
            toWorldInto(sampleSplineAtPhase(prof, ghostPhase + 0.006), scratchGhostNext);
            ghostGroup.visible = true;
            ghostGroup.position.set(scratchGhostPos.x, scratchGhostPos.y + 0.04, scratchGhostPos.z);
            ghostGroup.rotation.y = Math.atan2(
              scratchGhostNext.x - scratchGhostPos.x,
              scratchGhostNext.z - scratchGhostPos.z,
            );

            scratchProj.copy(scratchGhostPos);
            scratchProj.y += 0.72;
            scratchProj.project(camera);
            if (scratchProj.z < 1) {
              const lapTag = latest.pitLap ? `L${latest.pitLap} ` : "";
              screenLabels.push({
                x: (scratchProj.x * 0.5 + 0.5) * hudCanvas.clientWidth,
                y: (-scratchProj.y * 0.5 + 0.5) * hudCanvas.clientHeight,
                text: `${lapTag}REJOIN (~+${pitPenS.toFixed(0)}s)`,
                bg: "rgba(30, 58, 138, 0.92)",
                fg: "#93c5fd",
              });
            }
          } else {
            ghostGroup.visible = false;
          }

          if (latest.camMode === "chase" && hasTarget) {
            const dist = 7.5 / zoomLevel;
            desiredCamPos.set(
              scratchTargetWorld.x + Math.sin(yawOffset) * dist,
              scratchTargetWorld.y + 4.4 / zoomLevel,
              scratchTargetWorld.z + Math.cos(yawOffset) * dist,
            );
            desiredLookTarget.copy(scratchTargetWorld);
          } else {
            const dist = 20.0 / zoomLevel;
            const cy = Math.max(2.1, Math.sin(pitchAngle) * dist);
            const horiz = Math.cos(pitchAngle) * dist;
            desiredCamPos.set(Math.sin(yawOffset) * horiz, cy, Math.cos(yawOffset) * horiz);
            desiredLookTarget.set(0, 0.7, 0);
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

          const hCtx = hudCanvas.getContext("2d");
          if (hCtx) {
            const dpr = Math.min(window.devicePixelRatio || 1, 2);
            hCtx.setTransform(dpr, 0, 0, dpr, 0, 0);
            const hw = hudCanvas.clientWidth;
            const hh = hudCanvas.clientHeight;
            hCtx.clearRect(0, 0, hw, hh);
            hCtx.font = "600 11px ui-monospace, SFMono-Regular, Menlo, sans-serif";
            hCtx.textBaseline = "middle";

            for (const lbl of screenLabels) {
              if (lbl.x < 10 || lbl.x > hw - 10 || lbl.y < 14 || lbl.y > hh - 14) continue;
              const tw = hCtx.measureText(lbl.text).width + 10;
              hCtx.fillStyle = lbl.bg;
              hCtx.beginPath();
              hCtx.roundRect(lbl.x - tw * 0.5, lbl.y - 9, tw, 18, 4);
              hCtx.fill();
              hCtx.fillStyle = lbl.fg;
              hCtx.textAlign = "center";
              hCtx.fillText(lbl.text, lbl.x, lbl.y);
            }

            hCtx.textAlign = "center";
            hCtx.fillStyle = latest.isLight
              ? "rgba(51, 65, 85, 0.85)"
              : "rgba(148, 163, 184, 0.84)";
            hCtx.font = "500 10px ui-sans-serif, system-ui, sans-serif";
            for (const c of prof.callouts) {
              toWorldInto(sampleSplineAtPhase(prof, c.idxFrac), scratchCallout);
              scratchCallout.y += 0.35;
              scratchCallout.project(camera);
              if (scratchCallout.z >= 1) continue;
              const cx = (scratchCallout.x * 0.5 + 0.5) * hw;
              const cy = (-scratchCallout.y * 0.5 + 0.5) * hh;
              if (cx > 28 && cx < hw - 28 && cy > 26 && cy < hh - 26) {
                hCtx.fillText(c.label, cx, cy);
              }
            }

            // Overlay 1: Qualifying Traffic Bubbles & Clean-Air Release Window
            if (latest.overlayMode === "qualifying" && latest.rivalBubbles.length > 0) {
              for (const b of latest.rivalBubbles) {
                toWorldInto(sampleSplineAtPhase(prof, b.phase_norm), scratchCallout);
                scratchCallout.y += 0.55;
                scratchCallout.project(camera);
                if (scratchCallout.z >= 1) continue;
                const bx = (scratchCallout.x * 0.5 + 0.5) * hw;
                const by = (-scratchCallout.y * 0.5 + 0.5) * hh;
                if (bx < 14 || bx > hw - 14 || by < 14 || by > hh - 14) continue;
                const fill =
                  b.mode === "PUSH"
                    ? "rgba(239, 68, 68, 0.92)"
                    : b.mode === "OUT_LAP"
                      ? "rgba(245, 158, 11, 0.92)"
                      : "rgba(45, 212, 191, 0.90)";
                hCtx.fillStyle = fill;
                hCtx.beginPath();
                hCtx.arc(bx, by, 5, 0, Math.PI * 2);
                hCtx.fill();
                hCtx.font = "700 10px ui-monospace, SFMono-Regular, Menlo, sans-serif";
                hCtx.textAlign = "center";
                hCtx.fillStyle = "#f8fafc";
                hCtx.fillText(`${b.driver_code}`, bx, by - 10);
              }
              // Highlight Ego clean-air pocket at phase 0.25
              toWorldInto(sampleSplineAtPhase(prof, 0.25), scratchCallout);
              scratchCallout.y += 0.68;
              scratchCallout.project(camera);
              if (scratchCallout.z < 1) {
                const ex = (scratchCallout.x * 0.5 + 0.5) * hw;
                const ey = (-scratchCallout.y * 0.5 + 0.5) * hh;
                hCtx.fillStyle = "rgba(16, 185, 129, 0.94)";
                hCtx.beginPath();
                hCtx.roundRect(ex - 58, ey - 10, 116, 20, 4);
                hCtx.fill();
                hCtx.fillStyle = "#042f2e";
                hCtx.font = "700 10.5px ui-monospace, SFMono-Regular, Menlo, sans-serif";
                hCtx.textAlign = "center";
                hCtx.fillText("CLEAN-AIR POCKET", ex, ey);
              }
            }

            // Overlay 2: 20Hz Telemetry 24-Mini-Sector Delta Ribbon + Scrub Cursor
            if (latest.overlayMode === "telemetry" && latest.miniSectors.length > 0) {
              for (const ms of latest.miniSectors) {
                const midPhase = 0.5 * (ms.s_start + ms.s_end);
                toWorldInto(sampleSplineAtPhase(prof, midPhase), scratchCallout);
                scratchCallout.y += 0.25;
                scratchCallout.project(camera);
                if (scratchCallout.z >= 1) continue;
                const mx = (scratchCallout.x * 0.5 + 0.5) * hw;
                const my = (-scratchCallout.y * 0.5 + 0.5) * hh;
                if (mx < 10 || mx > hw - 10 || my < 10 || my > hh - 10) continue;
                hCtx.fillStyle =
                  ms.winner === "A"
                    ? "rgba(52, 211, 153, 0.92)"
                    : ms.winner === "B"
                      ? "rgba(248, 113, 113, 0.92)"
                      : "rgba(148, 163, 184, 0.72)";
                hCtx.beginPath();
                hCtx.arc(mx, my, 4.5, 0, Math.PI * 2);
                hCtx.fill();
              }
              if (latest.cursorNorm !== null) {
                toWorldInto(sampleSplineAtPhase(prof, latest.cursorNorm), scratchCallout);
                scratchCallout.y += 0.65;
                scratchCallout.project(camera);
                if (scratchCallout.z < 1) {
                  const sx = (scratchCallout.x * 0.5 + 0.5) * hw;
                  const sy = (-scratchCallout.y * 0.5 + 0.5) * hh;
                  hCtx.strokeStyle = "#fbbf24";
                  hCtx.lineWidth = 2.5;
                  hCtx.beginPath();
                  hCtx.arc(sx, sy, 9, 0, Math.PI * 2);
                  hCtx.stroke();
                  hCtx.fillStyle = "rgba(15, 23, 42, 0.92)";
                  hCtx.beginPath();
                  hCtx.roundRect(sx - 34, sy - 24, 68, 16, 4);
                  hCtx.fill();
                  hCtx.fillStyle = "#fbbf24";
                  hCtx.font = "700 10px ui-monospace, SFMono-Regular, Menlo, sans-serif";
                  hCtx.textAlign = "center";
                  hCtx.fillText(`s=${(latest.cursorNorm * 100).toFixed(0)}%`, sx, sy - 16);
                }
              }
            }

            hCtx.textAlign = "left";
            hCtx.fillStyle = latest.isLight
              ? "rgba(17, 22, 31, 0.88)"
              : "rgba(226, 232, 240, 0.88)";
            hCtx.font = "600 11px ui-sans-serif, system-ui, sans-serif";
            hCtx.fillText(
              `${prof.name} | ${prof.lengthKm} | ${isWet ? "Wet Track" : "Dry Grip"}`,
              12,
              18,
            );
            hCtx.fillStyle = latest.isLight ? "#1d4ed8" : "#93c5fd";
            const footerLegend =
              latest.overlayMode === "qualifying"
                ? "Red = Push lap | Amber = Out lap | Cyan = Cool-down | Green = Optimal clean-air window"
                : latest.overlayMode === "telemetry"
                  ? `Green = ${latest.driverACode} faster mini-sector | Red = ${latest.driverBCode} faster | Gold ring = scrubbed distance`
                  : "Blue ghost = projected pit rejoin window";
            hCtx.fillText(footerLegend, 12, hh - 14);
          }

          scheduleNextFrame();
        };

        const io = new IntersectionObserver(
          (entries) => {
            stageVisible = entries.some((entry) => entry.isIntersecting);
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
          if (document.hidden) {
            if (rafId !== 0) {
              cancelAnimationFrame(rafId);
              rafId = 0;
            }
          } else if (stageVisible) scheduleNextFrame();
        };
        document.addEventListener("visibilitychange", onVisChange);

        forceRenderFn = () => {
          syncLatest();
          if (activeRebuildTrack && builtProfile.slug !== latest.slug) {
            activeRebuildTrack(latest.slug);
          }
        };
        renderFrame(performance.now());

        activeThreeDestroy = () => {
          if (rafId !== 0) {
            cancelAnimationFrame(rafId);
            rafId = 0;
          }
          io.disconnect();
          document.removeEventListener("visibilitychange", onVisChange);
          disposeObject3DTree(trackGroup);
          disposeObject3DTree(pitGroup);
          disposeObject3DTree(propsGroup);
          disposeObject3DTree(ghostGroup);
          for (const car of carPool) disposeObject3DTree(car);
          for (const mat of teamMaterialCache.values()) mat.dispose();
          for (const mat of compoundMaterialCache.values()) mat.dispose();
          ghostMat.dispose();
          terrainPlane.geometry.dispose();
          terrainMat.dispose();
          asphaltTex?.dispose();
          asphaltNormalTex?.dispose();
          asphaltRoughTex?.dispose();
          sandTex?.dispose();
          sandNormalTex?.dispose();
          grassTex?.dispose();
          grassNormalTex?.dispose();
          bahrainHdr?.dispose();
          silverstoneHdr?.dispose();
          bahrainEnvTarget?.dispose?.();
          silverstoneEnvTarget?.dispose?.();
          fallbackEnvTarget?.dispose?.();
          rainGeo.dispose();
          (rainPoints.material as { dispose?: () => void }).dispose?.();
          fallbackChassisGeo.dispose();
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
      cancelAnimationFrame(rafId);
      resizeObserver?.disconnect();
      activeThreeDestroy?.();
      glCanvas.removeEventListener("pointerdown", onDown);
      glCanvas.removeEventListener("pointermove", onMove);
      glCanvas.removeEventListener("pointerup", onUp);
      glCanvas.removeEventListener("pointercancel", onUp);
      glCanvas.removeEventListener("dblclick", onDblClick);
    };
  });

  createEffect(
    () => [props.trackSlug, props.camMode] as const,
    ([slug, mode]) => {
      if (mode === "top") {
        yawOffset = 0.0;
        pitchAngle = 1.48;
        zoomLevel = 1.02;
      } else if (mode === "chase") {
        yawOffset = 0.28;
        pitchAngle = 0.48;
        zoomLevel = 1.38;
      } else {
        yawOffset = -0.58;
        pitchAngle = 0.28;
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
        aria-label="Interactive 3D track"
      />
      <canvas
        ref={(el) => {
          hudCanvasRef = el;
        }}
        {...stylex.attrs(styles.hudCanvas)}
      />
      {props.fullBleed ? (
        <div {...stylex.attrs(styles.vignette, props.isLightTheme && styles.vignetteLight)} />
      ) : null}
      <div {...stylex.attrs(styles.zoomRow)}>
        <button
          type="button"
          {...stylex.attrs(styles.zoomBtn)}
          title="Zoom in"
          onClick={() => {
            zoomLevel = Math.min(1.85, zoomLevel + 0.14);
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
