import * as stylex from "@stylexjs/stylex";
import { Link } from "@tanstack/solid-router";
import type { JSX } from "@solidjs/web";
import { isLightTheme, toggleTheme } from "../lib/theme";
import { tokens } from "../styles/tokens.stylex";

export type AppRouteId = "pitwall" | "qualifying" | "learn" | "benchmarks";

export interface AppShellNavProps {
  activeRoute: AppRouteId;
  floating?: boolean;
  rightSlot?: JSX.Element;
}

const s = stylex.create({
  bar: {
    position: "sticky",
    top: 0,
    zIndex: 50,
    padding: "12px 24px",
    borderBottomWidth: "1px",
    borderBottomStyle: "solid",
    borderBottomColor: tokens.borderSubtle,
    backgroundColor: "rgba(5, 5, 7, 0.76)",
    backdropFilter: "blur(18px)",
    "@media (max-width: 720px)": {
      padding: "10px 14px",
    },
  },
  barLight: {
    backgroundColor: "rgba(246, 246, 243, 0.86)",
  },
  barFloating: {
    position: "fixed",
    top: 0,
    left: 0,
    right: 0,
    borderBottomColor: "rgba(255, 255, 255, 0.08)",
    backgroundColor: "rgba(5, 5, 7, 0.62)",
  },
  inner: {
    maxWidth: "1480px",
    margin: "0 auto",
    display: "grid",
    gridTemplateColumns: "1fr auto 1fr",
    alignItems: "center",
    gap: "12px",
    "@media (max-width: 900px)": {
      gridTemplateColumns: "auto 1fr",
    },
  },
  brand: {
    display: "inline-flex",
    alignItems: "center",
    gap: "10px",
    textDecoration: "none",
    color: tokens.textPrimary,
  },
  mark: {
    width: "9px",
    height: "9px",
    borderRadius: "2px",
    backgroundColor: tokens.accentPapaya,
    boxShadow: "0 0 12px rgba(255, 77, 0, 0.65)",
  },
  wordmark: {
    fontFamily: "var(--font-display)",
    fontSize: "17px",
    fontWeight: 700,
    letterSpacing: "0.08em",
    color: tokens.textPrimary,
  },
  dock: {
    display: "inline-flex",
    alignItems: "center",
    gap: "2px",
    padding: "4px",
    borderRadius: "999px",
    borderWidth: "1px",
    borderStyle: "solid",
    borderColor: tokens.borderSubtle,
    backgroundColor: tokens.bgSurface,
    overflowX: "auto",
  },
  navLink: {
    padding: "6px 15px",
    borderRadius: "999px",
    fontSize: "13px",
    fontWeight: 500,
    color: tokens.textMuted,
    textDecoration: "none",
    whiteSpace: "nowrap",
    transitionProperty: "color, background-color",
    transitionDuration: "140ms",
  },
  navLinkActive: {
    backgroundColor: tokens.textPrimary,
    color: tokens.bgCanvas,
    fontWeight: 600,
  },
  right: {
    display: "flex",
    justifyContent: "flex-end",
    alignItems: "center",
    gap: "8px",
  },
  themeBtn: {
    padding: "6px 12px",
    borderRadius: "999px",
    borderWidth: "1px",
    borderStyle: "solid",
    borderColor: tokens.borderStrong,
    backgroundColor: "transparent",
    color: tokens.textPrimary,
    fontFamily: "var(--font-mono)",
    fontSize: "11px",
    fontWeight: 600,
    cursor: "pointer",
  },
});

export function AppShellNav(props: AppShellNavProps) {
  return (
    <header {...stylex.attrs(s.bar, isLightTheme() && s.barLight, props.floating && s.barFloating)}>
      <div {...stylex.attrs(s.inner)}>
        <Link to="/" {...stylex.attrs(s.brand)}>
          <span {...stylex.attrs(s.mark)} aria-hidden="true" />
          <span {...stylex.attrs(s.wordmark)}>APEX</span>
        </Link>

        <nav aria-label="Primary navigation" {...stylex.attrs(s.dock)}>
          <Link
            id="nav-pitwall"
            to="/"
            aria-current={props.activeRoute === "pitwall" ? "page" : undefined}
            {...stylex.attrs(s.navLink, props.activeRoute === "pitwall" && s.navLinkActive)}
          >
            Pit Wall
          </Link>
          <Link
            id="nav-qualifying"
            to="/qualifying"
            aria-current={props.activeRoute === "qualifying" ? "page" : undefined}
            {...stylex.attrs(s.navLink, props.activeRoute === "qualifying" && s.navLinkActive)}
          >
            Qualifying &amp; 20Hz
          </Link>
          <Link
            id="nav-learn"
            to="/learn"
            aria-current={props.activeRoute === "learn" ? "page" : undefined}
            {...stylex.attrs(s.navLink, props.activeRoute === "learn" && s.navLinkActive)}
          >
            First Principles
          </Link>
          <Link
            id="nav-benchmarks"
            to="/benchmarks"
            aria-current={props.activeRoute === "benchmarks" ? "page" : undefined}
            {...stylex.attrs(s.navLink, props.activeRoute === "benchmarks" && s.navLinkActive)}
          >
            86-GP Benchmarks
          </Link>
        </nav>

        <div {...stylex.attrs(s.right)}>
          {props.rightSlot}
          <button
            id="theme-toggle"
            type="button"
            {...stylex.attrs(s.themeBtn)}
            onClick={() => toggleTheme()}
          >
            {isLightTheme() ? "Carbon" : "Daylight"}
          </button>
        </div>
      </div>
    </header>
  );
}
