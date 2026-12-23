import react from "@vitejs/plugin-react";
import { defineConfig } from "vite";

export default defineConfig({
  optimizeDeps: {
    exclude: ["@moritzbrantner/video-analysis-editing-wasm"],
  },
  plugins: [react()],
});
