import * as stylex from "@stylexjs/stylex";
import type { JSX } from "@solidjs/web";
import { tokens } from "../styles/tokens.stylex";

export type PitWallMode = "race" | "qualifying" | "telemetry" | "models" | "copilot" | "companion";

export interface PitWallTopBarProps {
  activeMode: PitWallMode;
  onSelectMode: (mode: PitWallMode) => void;
  isLightTheme: boolean;
  onToggleTheme: () => void;
  liveRaceCount: number | null;
  extraControls?: JSX.Element;
}

const MODE_TABS: readonly { id: PitWallMode; label: string }[] = [
  { id: "race", label: "Race Strategy" },
  { id: "qualifying", label: "Qualifying Wall" },
  { id: "telemetry", label: "20Hz Telemetry" },
  { id: "models", label: "Model Lab (86 GP)" },
  { id: "copilot", label: "Live & Copilot" },
  { id: "companion", label: "First-Principles Lab" },
];

const s = stylex.create({
  header: {
    position: "sticky",
    top: 0,
    zIndex: 40,
    borderBottomWidth: "1px",
    borderBottomStyle: "solid",
    borderBottomColor: tokens.borderSubtle,
    backgroundColor: tokens.bgPanel,
    backdropFilter: "blur(14px)",
    padding: "9px 20px",
    "@media (max-width: 720px)": {
      padding: "8px 12px",
    },
  },
  inner: {
    maxWidth: "1480px",
    margin: "0 auto",
    display: "flex",
    flexWrap: "wrap",
    justifyContent: "space-between",
    alignItems: "center",
    gap: "8px",
  },
  brandWrap: {
    display: "flex",
    alignItems: "center",
    gap: "10px",
  },
  brandBadge: {
    padding: "2px 7px",
    borderRadius: "4px",
    backgroundColor: tokens.accentRed,
    color: "#ffffff",
    fontFamily: "var(--font-mono)",
    fontSize: "10.5px",
    fontWeight: 700,
    letterSpacing: "0.06em",
  },
  title: {
    margin: 0,
    fontFamily: "var(--font-display)",
    fontSize: "21px",
    fontWeight: 800,
    letterSpacing: "0.01em",
    color: tokens.textPrimary,
  },
  sub: {
    fontFamily: "var(--font-mono)",
    fontSize: "10.5px",
    color: tokens.textMuted,
    "@media (max-width: 1520px)": {
      display: "none",
    },
  },
  tablist: {
    display: "flex",
    alignItems: "center",
    gap: "4px",
    overflowX: "auto",
    padding: "3px",
    borderRadius: "8px",
    backgroundColor: tokens.bgSurface,
    borderWidth: "1px",
    borderStyle: "solid",
    borderColor: tokens.borderSubtle,
  },
  tab: {
    position: "relative",
    flex: "none",
    padding: "5px 9px",
    borderRadius: "6px",
    borderWidth: 0,
    borderBottomWidth: "2px",
    borderBottomStyle: "solid",
    borderBottomColor: "transparent",
    backgroundColor: "transparent",
    color: tokens.textMuted,
    fontSize: "12px",
    fontWeight: 600,
    cursor: "pointer",
  },
  tabActive: {
    backgroundColor: tokens.bgElevated,
    color: tokens.textPrimary,
    borderBottomColor: tokens.accentRed,
  },
  rightRow: {
    display: "flex",
    flexWrap: "wrap",
    alignItems: "center",
    gap: "8px",
  },
  livePill: {
    padding: "4px 9px",
    borderRadius: "999px",
    borderWidth: "1px",
    borderStyle: "solid",
    borderColor: tokens.borderSubtle,
    backgroundColor: tokens.bgSurface,
    fontFamily: "var(--font-mono)",
    fontSize: "11px",
    color: tokens.accentCyan,
  },
  btnOutline: {
    padding: "5px 11px",
    borderRadius: "6px",
    borderWidth: "1px",
    borderStyle: "solid",
    borderColor: tokens.borderStrong,
    backgroundColor: tokens.bgSurface,
    color: tokens.textPrimary,
    fontSize: "12px",
    fontWeight: 600,
    cursor: "pointer",
  },
});

export function PitWallTopBar(props: PitWallTopBarProps) {
  return (
    <header {...stylex.attrs(s.header)}>
      <div {...stylex.attrs(s.inner)}>
        <div {...stylex.attrs(s.brandWrap)}>
          <span {...stylex.attrs(s.brandBadge)}>F1</span>
          <span {...stylex.attrs(s.title)}>PIT WALL</span>
          <span {...stylex.attrs(s.sub)}>Strategy, Telemetry &amp; 86-GP ML</span>
        </div>

        <div role="tablist" aria-label="Pit Wall Workspaces" {...stylex.attrs(s.tablist)}>
          {MODE_TABS.map((t) => (
            <button
              type="button"
              role="tab"
              id={`tab-${t.id}`}
              aria-selected={props.activeMode === t.id ? "true" : "false"}
              {...stylex.attrs(s.tab, props.activeMode === t.id && s.tabActive)}
              onClick={() => props.onSelectMode(t.id)}
            >
              {t.label}
            </button>
          ))}
        </div>

        <div {...stylex.attrs(s.rightRow)}>
          {props.extraControls}
          <span {...stylex.attrs(s.livePill)}>
            {props.liveRaceCount !== null
              ? `LIVE FEED · ${props.liveRaceCount} GP`
              : "LIVE STRATEGY ENGINE"}
          </span>
          <button
            id="theme-toggle"
            type="button"
            {...stylex.attrs(s.btnOutline)}
            onClick={() => props.onToggleTheme()}
          >
            {props.isLightTheme ? "Dark Wall" : "Daylight"}
          </button>
        </div>
      </div>
    </header>
  );
}
