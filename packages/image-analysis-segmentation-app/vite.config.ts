import react from "@vitejs/plugin-react";
import { defineConfig } from "vite";

export default defineConfig({
  optimizeDeps: {
    exclude: ["@moritzbrantner/image-analysis-segmentation-wasm"],
  },
  plugins: [react()],
});
