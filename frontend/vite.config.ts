/// <reference types="vitest/config" />
import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";

// In dev, requests to /api are proxied to the local backend, so CORS is not needed.
const backend = process.env.VITE_BACKEND_URL ?? "http://127.0.0.1:8000";

export default defineConfig(({ mode }) => {
  // `--mode demo` (or VITE_DEMO=1) builds the static GitHub Pages demo:
  // relative asset paths and fixture data instead of API calls.
  const demo = mode === "demo" || process.env.VITE_DEMO === "1";
  return {
    base: demo ? "./" : "/",
    define: demo ? { "import.meta.env.VITE_DEMO": JSON.stringify("1") } : undefined,
    plugins: [react()],
    server: {
      port: 5173,
      proxy: {
        "/api": {
          target: backend,
          changeOrigin: true,
          rewrite: (path) => path.replace(/^\/api/, ""),
        },
      },
      // The demo fixtures import examples/adult_schema.json from the repository root.
      fs: { allow: [".."] },
    },
    build: {
      chunkSizeWarningLimit: 1500,
    },
    test: {
      environment: "jsdom",
      setupFiles: ["./src/test/setup.ts"],
      css: false,
    },
  };
});
