// A478 scene viewer build: Vite rooted at the repo (like packages/mogwai) so the falcor/render-passes sources resolve.
import { defineConfig } from "vite";
import { fileURLToPath } from "node:url";
import { dirname, resolve } from "node:path";

const here = dirname(fileURLToPath(import.meta.url));
const repoRoot = resolve(here, "../..");
export default defineConfig({
    root: repoRoot,
    resolve: { alias: {
        "@web-falcor/falcor": resolve(repoRoot, "packages/falcor/src/index.ts"),
        "@web-falcor/render-passes": resolve(repoRoot, "packages/render-passes/src/index.ts"),
    } },
    build: {
        target: "es2022",
        rollupOptions: { input: { main: resolve(here, "index.html") } },
        outDir: resolve(here, "dist"),
        emptyOutDir: true,
        chunkSizeWarningLimit: 20000,
    },
});
