import { cloudflare } from "@cloudflare/vite-plugin";
import stylex from "@stylexjs/unplugin";
import { tanstackStart } from "@tanstack/solid-start/plugin/vite";
import { defineConfig } from "vite";
import solidPlugin from "vite-plugin-solid";

export default defineConfig({
  plugins: [
    cloudflare({ viteEnvironment: { name: "ssr" } }),
    stylex.vite({
      useCSSLayers: false,
    }),
    tanstackStart(),
    solidPlugin({ ssr: true }),
  ],
  worker: {
    format: "es",
  },
});
