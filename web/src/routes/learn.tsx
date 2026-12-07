import * as stylex from "@stylexjs/stylex";
import { createFileRoute } from "@tanstack/solid-router";
import { createSignal, onSettled } from "solid-js";
import { AppShellNav } from "../components/AppShellNav";
import {
  FirstPrinciplesCompanion,
  type CompanionTopicId,
} from "../components/FirstPrinciplesCompanion";
import { caseBundle, ensurePitWallData, manifest, qualiBundle } from "../lib/pitwallStore";
import { isLightTheme } from "../lib/theme";
import { lightTheme, tokens } from "../styles/tokens.stylex";

export const Route = createFileRoute("/learn")({
  component: () => <FirstPrinciplesPage />,
});

const s = stylex.create({
  page: {
    minHeight: "100vh",
    backgroundColor: tokens.bgCanvas,
    color: tokens.textPrimary,
  },
  main: {
    maxWidth: "1280px",
    margin: "0 auto",
    padding: "56px 28px 96px",
    display: "flex",
    flexDirection: "column",
    gap: "36px",
    "@media (max-width: 720px)": {
      padding: "32px 14px 72px",
      gap: "24px",
    },
  },
  hero: {
    display: "flex",
    flexDirection: "column",
    gap: "14px",
    maxWidth: "74ch",
  },
  title: {
    margin: 0,
    fontFamily: "var(--font-display)",
    fontSize: "clamp(2rem, 4vw, 3.2rem)",
    fontWeight: 700,
    letterSpacing: "-0.04em",
    lineHeight: 1.04,
  },
  lead: {
    margin: 0,
    fontSize: "16.5px",
    lineHeight: 1.65,
    color: tokens.textMuted,
  },
});

function FirstPrinciplesPage() {
  const [topic, setTopic] = createSignal<CompanionTopicId>("signal-causality");

  onSettled(() => {
    void ensurePitWallData();
  });

  return (
    <div {...stylex.attrs(s.page, isLightTheme() && lightTheme)}>
      <AppShellNav activeRoute="learn" />
      <main {...stylex.attrs(s.main)}>
        <header {...stylex.attrs(s.hero)}>
          <h1 {...stylex.attrs(s.title)}>First-principles field guide to F1 data science and ML</h1>
          <p {...stylex.attrs(s.lead)}>
            Every model running on APEX starts from a physical race-day puzzle, exposes why naive
            methods break on real telemetry, derives the exact mathematics step by step, and lets
            you test the proof interactively on real Grand Prix data.
          </p>
        </header>

        <FirstPrinciplesCompanion
          activeTopic={topic()}
          onSelectTopic={(t) => setTopic(t)}
          bundle={caseBundle()}
          qualiBundle={qualiBundle()}
          manifest={manifest()}
        />
      </main>
    </div>
  );
}
