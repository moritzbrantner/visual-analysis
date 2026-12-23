import react from "@vitejs/plugin-react";
import { defineConfig } from "vite";

export default defineConfig({
  optimizeDeps: {
    exclude: ["@moritzbrantner/image-analysis-detection-wasm"],
  },
  plugins: [react()],
});
