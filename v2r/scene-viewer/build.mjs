#!/usr/bin/env node
/**
 * A478: static build of the scene viewer (run from anywhere; needs the web-falcor kit links: node_modules, tools, Falcor).
 *   node v2r/scene-viewer/build.mjs [--base /v2r/scene-viewer/] [--out DIR]
 * Output: index.html + assets/ + the runtime files the engine fetches (shader tree, slang-wasm, draco decoder).
 * Data (data/scenes.json, data/ref/, scenes/*.glb links) and comments come from tools/prep_data.py and server.py.
 */
import { cpSync, existsSync, mkdirSync, readFileSync, renameSync, rmSync, writeFileSync } from "node:fs";
import { dirname, join, resolve } from "node:path";
import { fileURLToPath } from "node:url";
import { execFileSync } from "node:child_process";

const here = dirname(fileURLToPath(import.meta.url));
const repoRoot = resolve(here, "../..");
const argv = process.argv.slice(2);
const opt = (n, d) => { const i = argv.indexOf(n); return i >= 0 ? argv[i + 1] : d; };
const base = opt("--base", "/v2r/scene-viewer/");
const out = resolve(opt("--out", join(here, "dist")));
const src = (p) => join(repoRoot, p);
const copy = (from, to = from) => {
    if (!existsSync(src(from))) throw new Error(`missing ${from}`);
    mkdirSync(dirname(join(out, to)), { recursive: true });
    cpSync(src(from), join(out, to), { recursive: true, dereference: true });
};
execFileSync(process.execPath, [src("packages/slang-compiler/bin/repo-shader-list.js")], { cwd: repoRoot, stdio: "inherit" });
execFileSync(process.execPath, [src("node_modules/vite/bin/vite.js"), "build", "--config", join(here, "vite.config.mjs"), "--base", base, "--outDir", out, "--emptyOutDir"], { cwd: repoRoot, stdio: "inherit" });
renameSync(join(out, "v2r/scene-viewer/index.html"), join(out, "index.html"));
rmSync(join(out, "v2r"), { recursive: true, force: true });
const list = JSON.parse(readFileSync(src("packages/falcor/shaders/generated/shader-file-list.json"), "utf8"));
for (const f of list.falcorFiles) copy(`Falcor/Source/Falcor/${f}`);
for (const f of list.renderPassFiles) copy(`Falcor/Source/${f}`);
for (const f of list.localFiles) copy(`packages/falcor/shaders/${f}`);
const externalFiles = (list.externalFiles ?? []).map((e) => { if (e.upstream) return { path: e.path, url: e.upstream }; copy(e.url.slice(1)); return e; });
mkdirSync(join(out, "packages/falcor/shaders/generated"), { recursive: true });
writeFileSync(join(out, "packages/falcor/shaders/generated/shader-file-list.json"), JSON.stringify({ ...list, externalFiles }) + "\n");
for (const f of ["slang-wasm.js", "slang-wasm.wasm"]) copy(`tools/slang-wasm/${f}`);
for (const f of ["draco_decoder_nodejs.js", "draco_decoder.wasm"]) copy(`node_modules/draco3d/${f}`);
// Native import of original sources (A467/A488 native-import-first): Pyodide for scene scripts / SceneBuilder.importScene,
// its wheels (numpy), and tinyusdz for USD.
for (const d of ["node_modules/pyodide", "node_modules/tinyusdz", "tools/pyodide-packages"]) copy(d);
for (const f of ["LICENSE", "THIRD-PARTY-NOTICES.md"]) copy(f);
console.log(`scene viewer built: ${out} (${execFileSync("du", ["-sh", out], { encoding: "utf8" }).split("\t")[0]})`);
