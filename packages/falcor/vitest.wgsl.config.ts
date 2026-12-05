// A253: the Dawn WGSL controls only (not in the default glob). `npm run test:wgsl`; needs Dawn + a CPU adapter (docs/a253-wgsl-validator.md).
import { defineConfig } from "vitest/config";

export default defineConfig({ test: { include: ["tests/wgsl-dawn/**/*.dawn.ts"] } });
