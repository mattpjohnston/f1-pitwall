import type { JSX } from "@solidjs/web";
import {
  createRootRoute,
  HeadContent,
  Outlet,
  Scripts,
} from "@tanstack/solid-router";
import { Loading, onSettled } from "solid-js";
import { initTheme } from "../lib/theme";
import globalCssUrl from "../styles/global.css?url";

export const Route = createRootRoute({
  head: () => ({
    meta: [
      { charSet: "utf-8" },
      { name: "viewport", content: "width=device-width, initial-scale=1" },
      {
        name: "description",
        content:
          "Pitwall is a Formula 1 strategy and telemetry workbench covering live weekend timing, 20-car race simulation, qualifying traffic timing, 20Hz GPS traces, 86-race holdout benchmarks, and first-principles modeling notes.",
      },
      {
        title:
          "Pitwall | Formula 1 Live Timing, Telemetry, and Strategy Models",
      },
    ],
    links: [
      { rel: "preconnect", href: "https://fonts.googleapis.com" },
      {
        rel: "preconnect",
        href: "https://fonts.gstatic.com",
        crossOrigin: "anonymous",
      },
      {
        rel: "stylesheet",
        href: "https://fonts.googleapis.com/css2?family=Instrument+Sans:wght@400;500;600;700&family=JetBrains+Mono:wght@400;500;600;700&family=Space+Grotesk:wght@500;600;700&display=swap",
      },
      { rel: "stylesheet", href: globalCssUrl },
      ...(import.meta.env.DEV
        ? [{ rel: "stylesheet", href: "/virtual:stylex.css" }]
        : []),
    ],
  }),
  component: () => (
    <RootDocument>
      <Outlet />
    </RootDocument>
  ),
});

const INIT_THEME_SCRIPT =
  "try{var s=localStorage.getItem('f1-pitwall-color-scheme');var t=(s==='light')?'light':'dark';document.documentElement.dataset.theme=t;document.documentElement.style.colorScheme=t;var m=document.querySelector('meta[name=\"color-scheme\"]');if(m)m.content=t==='dark'?'dark light':'light dark';}catch{}";

function RootDocument(props: { children: JSX.Element }) {
  onSettled(() => {
    initTheme();
  });

  return (
    <html lang="en">
      <head>
        <meta name="color-scheme" content="dark light" />
        {/* eslint-disable-next-line solid/no-innerhtml */}
        <script innerHTML={INIT_THEME_SCRIPT} />
        <HeadContent />
      </head>
      <body>
        <Loading fallback={<div>Loading Pitwall...</div>}>
          {props.children}
        </Loading>
        <Scripts />
      </body>
    </html>
  );
}
