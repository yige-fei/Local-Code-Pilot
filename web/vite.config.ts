import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";
import tailwindcss from "@tailwindcss/vite";

// Dev server and API both stay on 127.0.0.1. In development, /api is proxied to
// the Python server (python -m server); the production build is served by it.
export default defineConfig({
  plugins: [react(), tailwindcss()],
  server: {
    host: "127.0.0.1",
    port: 5173,
    strictPort: true,
    proxy: { "/api": { target: "http://127.0.0.1:8765", changeOrigin: false } },
  },
  preview: { host: "127.0.0.1", port: 4173, strictPort: true },
  // Served from localhost; the bundle is mostly highlight.js grammars.
  build: { outDir: "dist", sourcemap: false, chunkSizeWarningLimit: 800 },
});
