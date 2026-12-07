import type { JSX } from "@solidjs/web";
import * as stylex from "@stylexjs/stylex";
import { Link } from "@tanstack/solid-router";
import { setViewMode, viewMode } from "../lib/pitwallStore";
import { isLightTheme, toggleTheme } from "../lib/theme";
import { tokens } from "../styles/tokens.stylex";

interface AppShellNavProps {
  activeRoute: "pitwall" | "qualifying" | "learn" | "benchmarks";
  floating?: boolean;
  rightSlot?: JSX.Element;
}

const s = stylex.create({
  bar: {
    position: "sticky",
    top: 0,
    zIndex: 40,
    width: "100%",
    padding: "14px 24px",
    borderBottomWidth: "1px",
    borderBottomStyle: "solid",
    borderBottomColor: tokens.borderSubtle,
    backgroundColor: tokens.bgCanvas,
    "@media (max-width: 720px)": {
      padding: "10px 14px",
    },
  },
  barFloating: {
    position: "fixed",
    top: 0,
    left: 0,
    right: 0,
    zIndex: 40,
    padding: "14px 24px",
    borderBottomWidth: 0,
    backgroundColor: "transparent",
    pointerEvents: "none",
    "@media (max-width: 720px)": {
      padding: "10px 12px",
    },
  },
  inner: {
    maxWidth: "1480px",
    margin: "0 auto",
    display: "grid",
    gridTemplateColumns: "1fr auto 1fr",
    alignItems: "center",
    gap: "12px",
    "@media (max-width: 960px)": {
      gridTemplateColumns: "auto 1fr",
    },
  },
  brand: {
    display: "inline-flex",
    alignItems: "center",
    gap: "9px",
    textDecoration: "none",
    color: tokens.textPrimary,
    pointerEvents: "auto",
    justifySelf: "start",
  },
  mark: {
    width: "10px",
    height: "10px",
    borderRadius: "2px",
    backgroundColor: tokens.accentPapaya,
    boxShadow: "0 0 12px rgba(255, 77, 0, 0.7)",
  },
  wordmark: {
    fontFamily: "var(--font-display)",
    fontSize: "15px",
    fontWeight: 700,
    letterSpacing: "0.14em",
    textTransform: "uppercase",
  },
  dock: {
    display: "inline-flex",
    alignItems: "center",
    gap: "3px",
    padding: "4px",
    borderRadius: "999px",
    borderWidth: "1px",
    borderStyle: "solid",
    borderColor: tokens.borderStrong,
    backgroundColor: "rgba(10, 11, 16, 0.78)",
    backdropFilter: "blur(18px)",
    pointerEvents: "auto",
    "@media (max-width: 960px)": {
      justifySelf: "end",
      overflowX: "auto",
      maxWidth: "100%",
    },
  },
  dockLight: {
    backgroundColor: "rgba(255, 255, 255, 0.86)",
  },
  navLink: {
    padding: "6px 15px",
    borderRadius: "999px",
    fontSize: "13px",
    fontWeight: 500,
    color: tokens.textMuted,
    textDecoration: "none",
    whiteSpace: "nowrap",
    transition: "color 140ms ease, background-color 140ms ease",
  },
  navLinkActive: {
    backgroundColor: tokens.textPrimary,
    color: tokens.bgCanvas,
    fontWeight: 600,
  },
  right: {
    display: "inline-flex",
    alignItems: "center",
    gap: "8px",
    justifySelf: "end",
    pointerEvents: "auto",
    "@media (max-width: 960px)": {
      display: "none",
    },
  },
  viewSeg: {
    display: "inline-flex",
    alignItems: "center",
    padding: "3px",
    borderRadius: "999px",
    borderWidth: "1px",
    borderStyle: "solid",
    borderColor: tokens.borderStrong,
    backgroundColor: "rgba(10, 11, 16, 0.78)",
    backdropFilter: "blur(14px)",
    gap: "2px",
  },
  viewSegLight: {
    backgroundColor: "rgba(255, 255, 255, 0.86)",
  },
  viewBtn: {
    padding: "4px 11px",
    borderRadius: "999px",
    borderWidth: 0,
    backgroundColor: "transparent",
    color: tokens.textMuted,
    fontFamily: "var(--font-mono)",
    fontSize: "11px",
    fontWeight: 600,
    cursor: "pointer",
    whiteSpace: "nowrap",
  },
  viewBtnActive: {
    backgroundColor: tokens.accentPapaya,
    color: "#ffffff",
  },
  themeBtn: {
    padding: "6px 12px",
    borderRadius: "999px",
    borderWidth: "1px",
    borderStyle: "solid",
    borderColor: tokens.borderStrong,
    backgroundColor: "rgba(10, 11, 16, 0.72)",
    backdropFilter: "blur(14px)",
    color: tokens.textPrimary,
    fontFamily: "var(--font-mono)",
    fontSize: "11.5px",
    cursor: "pointer",
  },
  themeBtnLight: {
    backgroundColor: "rgba(255, 255, 255, 0.86)",
  },
});

export function AppShellNav(props: AppShellNavProps) {
  return (
    <header {...stylex.attrs(s.bar, props.floating && s.barFloating)}>
      <div {...stylex.attrs(s.inner)}>
        <Link to="/" {...stylex.attrs(s.brand)}>
          <span {...stylex.attrs(s.mark)} aria-hidden="true" />
          <span {...stylex.attrs(s.wordmark)}>Pitwall</span>
        </Link>

        <nav
          aria-label="Primary navigation"
          {...stylex.attrs(s.dock, isLightTheme() && s.dockLight)}
        >
          <Link
            id="nav-pitwall"
            to="/"
            aria-current={props.activeRoute === "pitwall" ? "page" : undefined}
            {...stylex.attrs(
              s.navLink,
              props.activeRoute === "pitwall" && s.navLinkActive,
            )}
          >
            Live
          </Link>
          <Link
            id="nav-qualifying"
            to="/qualifying"
            aria-current={
              props.activeRoute === "qualifying" ? "page" : undefined
            }
            {...stylex.attrs(
              s.navLink,
              props.activeRoute === "qualifying" && s.navLinkActive,
            )}
          >
            Telemetry
          </Link>
          <Link
            id="nav-learn"
            to="/learn"
            aria-current={props.activeRoute === "learn" ? "page" : undefined}
            {...stylex.attrs(
              s.navLink,
              props.activeRoute === "learn" && s.navLinkActive,
            )}
          >
            Learn
          </Link>
          <Link
            id="nav-benchmarks"
            to="/benchmarks"
            aria-current={
              props.activeRoute === "benchmarks" ? "page" : undefined
            }
            {...stylex.attrs(
              s.navLink,
              props.activeRoute === "benchmarks" && s.navLinkActive,
            )}
          >
            Models
          </Link>
        </nav>

        <div {...stylex.attrs(s.right)}>
          {props.rightSlot}
          <div
            {...stylex.attrs(s.viewSeg, isLightTheme() && s.viewSegLight)}
            role="group"
            aria-label="Detail view mode"
          >
            <button
              id="view-broadcast-btn"
              type="button"
              aria-pressed={viewMode() === "broadcast" ? "true" : "false"}
              {...stylex.attrs(
                s.viewBtn,
                viewMode() === "broadcast" && s.viewBtnActive,
              )}
              onClick={() => setViewMode("broadcast")}
            >
              Broadcast
            </button>
            <button
              id="view-engineer-btn"
              type="button"
              aria-pressed={viewMode() === "engineer" ? "true" : "false"}
              {...stylex.attrs(
                s.viewBtn,
                viewMode() === "engineer" && s.viewBtnActive,
              )}
              onClick={() => setViewMode("engineer")}
            >
              Engineer
            </button>
          </div>
          <button
            id="theme-toggle"
            type="button"
            {...stylex.attrs(s.themeBtn, isLightTheme() && s.themeBtnLight)}
            onClick={() => toggleTheme()}
          >
            {isLightTheme() ? "Dark" : "Light"}
          </button>
        </div>
      </div>
    </header>
  );
}
