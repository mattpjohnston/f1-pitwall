import * as stylex from "@stylexjs/stylex";
import { createFileRoute, Link } from "@tanstack/solid-router";
import { createSignal, onSettled } from "solid-js";
import { AppShellNav } from "../components/AppShellNav";
import { QualifyingCallSheet } from "../components/QualifyingCallSheet";
import { QualifyingPanel } from "../components/QualifyingPanel";
import { TelemetryPanel } from "../components/TelemetryPanel";
import { TrackWebGPUStage } from "../components/TrackWebGPUStage";
import {
  ensurePitWallData,
  loadQualiSlug,
  qualiBundle,
  selectedQualiSlug,
} from "../lib/pitwallStore";
import { isLightTheme } from "../lib/theme";
import { lightTheme, tokens } from "../styles/tokens.stylex";
import type { CameraMode } from "../types";

export const Route = createFileRoute("/qualifying")({
  component: () => <QualifyingStudioPage />,
});

const s = stylex.create({
  page: {
    minHeight: "100vh",
    backgroundColor: tokens.bgCanvas,
    color: tokens.textPrimary,
  },
  heroBand: {
    position: "relative",
    width: "100%",
    height: "56dvh",
    minHeight: "430px",
    borderBottomWidth: "1px",
    borderBottomStyle: "solid",
    borderBottomColor: tokens.borderSubtle,
    overflow: "hidden",
  },
  heroOverlay: {
    position: "absolute",
    top: "20px",
    left: "24px",
    zIndex: 10,
    display: "flex",
    flexDirection: "column",
    gap: "10px",
    maxWidth: "560px",
  },
  heroTitle: {
    margin: 0,
    fontFamily: "var(--font-display)",
    fontSize: "clamp(1.6rem, 2.8vw, 2.35rem)",
    fontWeight: 700,
    letterSpacing: "-0.035em",
    lineHeight: 1.05,
  },
  heroMeta: {
    margin: 0,
    fontFamily: "var(--font-mono)",
    fontSize: "11.5px",
    letterSpacing: "0.04em",
    color: tokens.textMuted,
  },
  pillBar: {
    display: "flex",
    flexWrap: "wrap",
    gap: "6px",
  },
  pill: {
    padding: "6px 13px",
    borderRadius: "999px",
    borderWidth: "1px",
    borderStyle: "solid",
    borderColor: tokens.borderStrong,
    backgroundColor: "rgba(8, 9, 13, 0.78)",
    backdropFilter: "blur(14px)",
    color: tokens.textMuted,
    fontFamily: "var(--font-mono)",
    fontSize: "11.5px",
    fontWeight: 600,
    cursor: "pointer",
  },
  pillActive: {
    borderColor: tokens.accentPapaya,
    backgroundColor: tokens.accentPapaya,
    color: "#ffffff",
  },
  main: {
    maxWidth: "1360px",
    margin: "0 auto",
    padding: "44px 28px 92px",
    display: "flex",
    flexDirection: "column",
    gap: "56px",
    "@media (max-width: 720px)": {
      padding: "28px 14px 64px",
      gap: "36px",
    },
  },
  divider: {
    height: "1px",
    backgroundColor: tokens.borderSubtle,
    width: "100%",
  },
  footerCallout: {
    display: "flex",
    flexWrap: "wrap",
    justifyContent: "space-between",
    alignItems: "center",
    gap: "16px",
    paddingTop: "24px",
    borderTopWidth: "1px",
    borderTopStyle: "solid",
    borderTopColor: tokens.borderSubtle,
  },
  linkBtn: {
    padding: "9px 16px",
    borderRadius: "999px",
    borderWidth: "1px",
    borderStyle: "solid",
    borderColor: tokens.borderStrong,
    color: tokens.textPrimary,
    fontSize: "13px",
    fontWeight: 600,
    textDecoration: "none",
  },
});

function QualifyingStudioPage() {
  const [stageMode, setStageMode] = createSignal<"telemetry" | "qualifying">(
    "telemetry",
  );
  const [camMode, setCamMode] = createSignal<CameraMode>("3d");
  const [cursorNorm, setCursorNorm] = createSignal<number | null>(0.34);

  onSettled(() => {
    void ensurePitWallData();
  });

  return (
    <div {...stylex.attrs(s.page, isLightTheme() && lightTheme)}>
      <AppShellNav activeRoute="qualifying" />

      <section
        {...stylex.attrs(s.heroBand)}
        aria-label="3D Qualifying and 20Hz Mini-Sector Stage"
      >
        <TrackWebGPUStage
          trackSlug={selectedQualiSlug()}
          frame={null}
          targetDriverNumber={81}
          camMode={camMode()}
          autoOrbit={false}
          rejoinPitLap={null}
          rejoinDelayS={0}
          isLightTheme={isLightTheme()}
          fullBleed
          overlayMode={stageMode()}
          gpsSpline={qualiBundle()?.gps_spline}
          rivalBubbles={qualiBundle()?.release_window.rival_bubbles}
          miniSectors={qualiBundle()?.telemetry_comparison?.mini_sectors}
          telemetryCursorNorm={cursorNorm()}
          driverACode={qualiBundle()?.telemetry_comparison?.driver_a_code}
          driverBCode={qualiBundle()?.telemetry_comparison?.driver_b_code}
          onModeChange={(m) => setCamMode(m)}
        />

        <div {...stylex.attrs(s.heroOverlay)}>
          <h1 {...stylex.attrs(s.heroTitle)}>
            {selectedQualiSlug() === "2025_silverstone"
              ? "2025 Silverstone Qualifying"
              : "2025 Sakhir Qualifying"}
          </h1>
          <p {...stylex.attrs(s.heroMeta)}>
            {selectedQualiSlug() === "2025_silverstone"
              ? "5.891 km · FIA GPS track geometry · 20Hz lap telemetry"
              : "5.412 km · FIA GPS track geometry · 20Hz lap telemetry"}
          </p>
          <div {...stylex.attrs(s.pillBar)}>
            <button
              type="button"
              id="quali-mode-telemetry"
              {...stylex.attrs(
                s.pill,
                stageMode() === "telemetry" && s.pillActive,
              )}
              onClick={() => setStageMode("telemetry")}
            >
              24 mini-sectors
            </button>
            <button
              type="button"
              id="quali-mode-traffic"
              {...stylex.attrs(
                s.pill,
                stageMode() === "qualifying" && s.pillActive,
              )}
              onClick={() => setStageMode("qualifying")}
            >
              Q3 traffic
            </button>
            <button
              type="button"
              {...stylex.attrs(
                s.pill,
                selectedQualiSlug() === "2025_sakhir" && s.pillActive,
              )}
              onClick={() => void loadQualiSlug("2025_sakhir")}
            >
              Sakhir
            </button>
            <button
              type="button"
              {...stylex.attrs(
                s.pill,
                selectedQualiSlug() === "2025_silverstone" && s.pillActive,
              )}
              onClick={() => void loadQualiSlug("2025_silverstone")}
            >
              Silverstone
            </button>
          </div>
        </div>
      </section>

      <main {...stylex.attrs(s.main)}>
        <QualifyingCallSheet
          bundle={qualiBundle()}
          onJumpToCorner={(sNorm) => {
            setStageMode("telemetry");
            setCursorNorm(sNorm);
          }}
        />

        <TelemetryPanel
          bundle={qualiBundle()}
          qualiSlug={selectedQualiSlug()}
          onSelectQualiSlug={(slug) => void loadQualiSlug(slug)}
          cursorNorm={cursorNorm()}
          onCursorNormChange={(v) => setCursorNorm(v)}
        />

        <div {...stylex.attrs(s.divider)} />

        <QualifyingPanel
          bundle={qualiBundle()}
          qualiSlug={selectedQualiSlug()}
          onSelectQualiSlug={(slug) => void loadQualiSlug(slug)}
        />

        <div {...stylex.attrs(s.footerCallout)}>
          <div>
            <strong
              style={{
                "font-family": "var(--font-display)",
                "font-size": "17px",
              }}
            >
              Why Q1-to-Q3 session averages overstate track evolution
            </strong>
            <p
              style={{
                margin: "4px 0 0",
                color: "#9298a6",
                "font-size": "14px",
              }}
            >
              See how within-driver Huber fixed effects separate track grip
              gains from Q1 and Q2 elimination bias.
            </p>
          </div>
          <Link to="/learn" {...stylex.attrs(s.linkBtn)}>
            Read the first-principles guide
          </Link>
        </div>
      </main>
    </div>
  );
}
