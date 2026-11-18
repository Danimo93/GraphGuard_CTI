import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";

export default defineConfig({
  plugins: [react()],
  server: {
    port: 5173,
    proxy: {
      // All /api/* calls are forwarded to the FastAPI backend
      "/api": {
        target:      "http://localhost:8000",
        changeOrigin: true,
        rewrite:     (path) => path,
      },
    },
  },
  build: {
    // backend/app/main.py serves this folder at "/" when it exists
    outDir: "../backend/app/static",
    emptyOutDir: true,         // outside the frontend folder, so Vite needs this to clear old builds
  },
});
