import type { JSX } from "@solidjs/web";
import { createRootRoute, HeadContent, Outlet, Scripts } from "@tanstack/solid-router";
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
          "Formula 1 Pit Wall: live 20-car Monte Carlo and game-theoretic race strategy, Saturday qualifying traffic optimization, 20Hz GPS telemetry, 86-race holdout ML benchmarks, and first-principles interactive labs.",
      },
      { title: "F1 Pit Wall | Race Strategy, Telemetry & Applied ML" },
    ],
    links: [
      { rel: "preconnect", href: "https://fonts.googleapis.com" },
      { rel: "preconnect", href: "https://fonts.gstatic.com", crossOrigin: "anonymous" },
      {
        rel: "stylesheet",
        href: "https://fonts.googleapis.com/css2?family=Barlow+Condensed:wght@600;700;800&family=JetBrains+Mono:wght@400;500;600;700&family=Plus+Jakarta+Sans:wght@400;500;600;700&display=swap",
      },
      { rel: "stylesheet", href: globalCssUrl },
      ...(import.meta.env.DEV ? [{ rel: "stylesheet", href: "/virtual:stylex.css" }] : []),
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
        <Loading fallback={<div>Initializing F1 Pit Wall...</div>}>{props.children}</Loading>
        <Scripts />
      </body>
    </html>
  );
}
