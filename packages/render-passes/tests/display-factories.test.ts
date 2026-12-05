/**
 * A220: every in-repo ToneMapper graph factory ends in an explicit DisplayTransform. ToneMapper's implicit sRGB target
 * used to be the display step; a factory that still outputs ToneMapper.dst hides it. A static scan of the non-test sources
 * (Mogwai, the scaffold template, v2r examples and validation drivers, the documentation snippets) requires, for every
 * ToneMapper pass, `outputFormat: "RGBA32Float"` (the only intermediate that keeps the output byte-identical) and an edge
 * from its dst into a DisplayTransform; and no ToneMapper.dst / Tone.dst output or readback left.
 * Test-suite graphs (tests/) deliberately build their own graphs and are not scanned.
 */

import { readdirSync, readFileSync } from "node:fs";
import { dirname, join, relative, resolve } from "node:path";
import { fileURLToPath } from "node:url";
import { describe, expect, it } from "vitest";

const root = resolve(dirname(fileURLToPath(import.meta.url)), "../../..");
const kSkipDirs = new Set(["node_modules", ".git", "Falcor", "tools", "tests", "dist", ".vite", ".scratch", "wt"]);
function walk(dir: string, out: string[] = []): string[] {
    for (const entry of readdirSync(dir, { withFileTypes: true })) {
        if (entry.isDirectory()) {
            if (!kSkipDirs.has(entry.name)) walk(join(dir, entry.name), out);
        } else out.push(relative(root, join(dir, entry.name)));
    }
    return out;
}
const tracked = walk(root);
const isSource = (f: string) =>
    /\.(mjs|ts|py)$/.test(f) && !/^(Falcor|tests|node_modules)\//.test(f) && !f.startsWith("packages/render-passes/") && !f.startsWith("packages/falcor/");
const scanned = tracked.filter((f) => isSource(f) || /^docs\/(npm|true-wide-angle)\.md$/.test(f) || f === "HANDOFF_GPU_PHYSICS.md");

const toneDecl = /(?:id:\s*"(\w+)",\s*type:\s*"ToneMapper"|createPass\((?:device,\s*)?"ToneMapper"[^)]*\)\s*,\s*"(\w+)")/g;

describe("ToneMapper graph factories end in a DisplayTransform", () => {
    const files = scanned.filter((f) => readFileSync(resolve(root, f), "utf8").includes("ToneMapper"));

    it("finds the known factories", () => {
        for (const f of ["packages/mogwai/src/main.ts", "packages/mogwai/lib/scaffold.mjs", "v2r/examples/particle-baffle.mjs", "v2r/examples/physics-replay.mjs", "v2r/validation/imported-light-reference.mjs", "v2r/validation/imported-renderer-controls.mjs"]) {
            expect(files, f).toContain(f);
        }
    });

    for (const file of files) {
        const text = readFileSync(resolve(root, file), "utf8");
        const ids = [...text.matchAll(toneDecl)].map((m) => m[1] ?? m[2]!);
        if (ids.length === 0) continue; // mentions ToneMapper in prose only
        it(file, () => {
            for (const id of ids) {
                expect(text, `${file}: ToneMapper '${id}' needs outputFormat RGBA32Float`).toMatch(/outputFormat:\s*"RGBA32Float"/);
                expect(text, `${file}: '${id}.dst' must feed a DisplayTransform`).toMatch(new RegExp(`(?:"${id}\\.dst\\s*->\\s*\\w+\\.src"|addEdge\\("${id}\\.dst",\\s*"\\w+\\.src"\\))`));
                expect(text, `${file}: needs a DisplayTransform pass`).toMatch(/DisplayTransform/);
                const exposed = [new RegExp(`(?:markOutput|getOutput)\\("${id}\\.dst"\\)`), new RegExp(`(?:outputs|readback)[^\\n]*"${id}\\.dst"`), new RegExp(`const \\w+ = "${id}\\.dst"`)];
                for (const re of exposed) expect(text, `${file}: '${id}.dst' is still an output or readback (${re})`).not.toMatch(re);
            }
        });
    }
});
