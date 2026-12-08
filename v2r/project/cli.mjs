#!/usr/bin/env node
/**
 * D146 unified item project CLI (`edit files`, `run`, `look`) for `v2r-project/1`.
 *
 * Usage:
 *   node v2r/project/cli.mjs <projectDir> list [subdir]
 *   node v2r/project/cli.mjs <projectDir> read <relPath>
 *   node v2r/project/cli.mjs <projectDir> write <relPath>           (reads new content from stdin)
 *   node v2r/project/cli.mjs <projectDir> edit <relPath> [--target <str> --replacement <str>]
 *                                                                   (or JSON {target, replacement} on stdin)
 *   node v2r/project/cli.mjs <projectDir> look <relPath>
 *   node v2r/project/cli.mjs <projectDir> run [--driver http://127.0.0.1:8765] [--frame 0] [--inspect Pass.port,...]
 *
 * All responses are JSON on stdout. `look` NEVER computes any comparison metric against `refs/`.
 */
import { existsSync, mkdirSync, readdirSync, readFileSync, statSync, writeFileSync } from "node:fs";
import { dirname, relative, resolve } from "node:path";
import vm from "node:vm";
import { deflateSync, inflateSync } from "node:zlib";

// Self-contained JS mirror of the CLI commands so `node v2r/project/cli.mjs` runs without a TS loader.
const kReadOnlyPrefixes = ["scene/", "refs/", "artifacts/"];
const kReadOnlyExact = new Set(["project.json"]);
const kPngSig = Buffer.from([137, 80, 78, 71, 13, 10, 26, 10]);
const kBaselineFileRel = "artifacts/.baseline-topology.json";

const kAllowedTsImports = new Set(["@web-falcor/falcor", "@web-falcor/render-passes"]);
const kImportSpecRe = /(?:^|[\n;])\s*import\s+(?:type\s+)?(?:[\s\S]*?\s+from\s+)?["']([^"']+)["']/g;
const kDynamicImportRe = /\bimport\s*\(\s*["']([^"']+)["']\s*\)/g;
const kForbiddenConstructs = [
    [/\beval\s*\(/, "eval() is forbidden"],
    [/\bnew\s+Function\s*\(/, "new Function() is forbidden"],
    [/\bprocess\.env\b/, "process.env access is forbidden"],
    [/\bchild_process\b/, "child_process access is forbidden"],
    [/\bnode:fs\b|\bfrom\s+["']fs["']/, "filesystem imports are forbidden in graph/pass sources"],
];

function normRel(p) {
    const t = String(p ?? "").trim().replace(/\\/g, "/");
    if (!t || t.startsWith("/") || /^[A-Za-z]:/.test(t)) throw new Error(`Path must be project-relative: '${p}'`);
    if (t.split("/").some((s) => s === ".." || s === "." || s === "")) throw new Error(`Invalid path segment: '${p}'`);
    return t;
}

function checkWrite(rel, scope) {
    let norm;
    try {
        norm = normRel(rel);
    } catch (e) {
        return {
            ok: false,
            errors: [String(e instanceof Error ? e.message : e)],
            fixes: ["Use a clean project-relative path such as 'graph.ts' or 'passes/MyPass.ts'."],
        };
    }
    if (kReadOnlyExact.has(norm) || kReadOnlyPrefixes.some((p) => norm.startsWith(p))) {
        return {
            ok: false,
            errors: [`'${norm}' is read-only (scene/, refs/, artifacts/, and project.json cannot be edited).`],
            fixes: [scope.mode === "graph_and_passes" ? "Edit 'graph.ts' or custom pass files under 'passes/' instead." : "Edit 'graph.ts' instead."],
        };
    }
    if (norm === "graph.ts") return { ok: true, errors: [], fixes: [] };
    if (norm.startsWith("passes/")) {
        if (scope.mode !== "graph_and_passes") {
            return {
                ok: false,
                errors: [`Writing '${norm}' is forbidden under editableScope.mode='${scope.mode}'.`],
                fixes: ["Edit 'graph.ts' using registered engine nodes (passes/ is read-only in this scope)."],
            };
        }
        const sub = norm.slice("passes/".length);
        if (sub.includes("/") || !/^[A-Za-z][A-Za-z0-9_]*(\.ts|\.cs\.slang|\.slang)$/.test(sub)) {
            return {
                ok: false,
                errors: [`Unsupported pass filename '${norm}'; expected <Name>.ts, <Name>.cs.slang, or <Name>.slang.`],
                fixes: ["Rename the file to match '<PassName>.ts' or '<PassName>.cs.slang'."],
            };
        }
        if (scope.allowedPassFiles && !scope.allowedPassFiles.includes(sub)) {
            return {
                ok: false,
                errors: [`'${norm}' is not in editableScope.allowedPassFiles (${scope.allowedPassFiles.join(", ")}).`],
                fixes: [`Write only to an allowed pass file: ${scope.allowedPassFiles.map((f) => `passes/${f}`).join(", ")}.`],
            };
        }
        return { ok: true, errors: [], fixes: [] };
    }
    return {
        ok: false,
        errors: [`Writing '${norm}' is not allowed in a D146 project.`],
        fixes: [scope.mode === "graph_and_passes" ? "Only 'graph.ts' and 'passes/<Name>.{ts,cs.slang,slang}' are writable." : "Only 'graph.ts' is writable in this scope."],
    };
}

function countNumericLiterals(source) {
    const stripped = source.replace(/\/\*[\s\S]*?\*\//g, "").replace(/\/\/[^\n]*/g, "");
    const matches = stripped.match(/(?<![A-Za-z0-9_])(?:\d+\.\d*|\.\d+|\d+)(?:[eE][+-]?\d+)?(?![A-Za-z0-9_])/g);
    return matches ? matches.length : 0;
}

function checkTypeScriptSource(relPath, source, scope) {
    const errors = [];
    const fixes = [];
    const isPassFile = relPath.startsWith("passes/");

    for (const [re, msg] of kForbiddenConstructs) {
        if (re.test(source)) {
            errors.push(`${relPath}: ${msg}.`);
            fixes.push(`Remove the disallowed construct (${msg}) from '${relPath}'.`);
        }
    }

    const specs = [];
    for (const m of source.matchAll(kImportSpecRe)) specs.push(m[1]);
    for (const m of source.matchAll(kDynamicImportRe)) specs.push(m[1]);

    for (const spec of specs) {
        if (kAllowedTsImports.has(spec)) continue;
        if (isPassFile) {
            if (/^\.\/[A-Za-z0-9_.-]+(\.cs\.slang\?raw|\.slang\?raw|\.js|\.ts)$/.test(spec)) continue;
            errors.push(`${relPath}: disallowed import '${spec}'.`);
            fixes.push("Custom passes may import only '@web-falcor/falcor', '@web-falcor/render-passes', or local './<File>.cs.slang?raw' / './<Helper>.js'.");
        } else {
            if (/^\.\/passes\/[A-Za-z][A-Za-z0-9_]*(\.js|\.ts)?$/.test(spec)) continue;
            errors.push(`${relPath}: disallowed import '${spec}'.`);
            fixes.push("graph.ts may import only '@web-falcor/falcor', '@web-falcor/render-passes', or './passes/<Name>.js'.");
        }
    }

    if (scope.maxEmbeddedNumbers !== undefined) {
        const count = countNumericLiterals(source);
        if (count > scope.maxEmbeddedNumbers) {
            errors.push(`${relPath}: embedded numeric literal count ${count} exceeds budget ${scope.maxEmbeddedNumbers}.`);
            fixes.push(`Reduce literal numbers in '${relPath}' to at most ${scope.maxEmbeddedNumbers}.`);
        }
    }

    return { ok: errors.length === 0, errors, fixes };
}

function normalizePropValue(v) {
    if (v === null || v === undefined || typeof v !== "object") return v;
    if (Array.isArray(v)) return v.map(normalizePropValue);
    if (ArrayBuffer.isView(v)) return Array.from(v);
    const out = {};
    for (const k of Object.keys(v).sort()) out[k] = normalizePropValue(v[k]);
    return out;
}

let cachedTs = undefined;
async function loadTypeScript() {
    if (cachedTs !== undefined) return cachedTs;
    try {
        const mod = await import("typescript");
        cachedTs = mod.default ?? mod;
    } catch {
        cachedTs = null;
    }
    return cachedTs;
}

async function extractGraphTopologyFromSource(source, manifest) {
    const ts = await loadTypeScript();
    if (!ts) throw new Error("TypeScript compiler unavailable for params_only topology validation.");
    const transpiled = ts.transpileModule(source, {
        compilerOptions: {
            module: ts.ModuleKind.CommonJS,
            target: ts.ScriptTarget.ES2022,
            esModuleInterop: true,
        },
        reportDiagnostics: true,
    });
    const syntaxErr = (transpiled.diagnostics ?? []).find((d) => d.category === ts.DiagnosticCategory.Error);
    if (syntaxErr) {
        throw new Error(`TypeScript syntax error: ${ts.flattenDiagnosticMessageText(syntaxErr.messageText, "\n")}`);
    }

    class MockProperties {
        constructor(init = {}) {
            this._map = new Map(init instanceof MockProperties ? init.entries() : Object.entries(init ?? {}));
        }
        entries() { return this._map.entries(); }
        get(k, def) { return this._map.has(k) ? this._map.get(k) : def; }
        set(k, v) { this._map.set(k, v); return this; }
        toObject() {
            const out = {};
            for (const [k, v] of [...this._map.entries()].sort(([a], [b]) => a.localeCompare(b))) {
                out[k] = normalizePropValue(v);
            }
            return out;
        }
    }

    class MockPass {
        constructor(type, props) {
            this.type = type;
            this._props = new MockProperties(props instanceof MockProperties ? props : (props ?? {}));
        }
        setProperties(props) {
            const incoming = props instanceof MockProperties ? props : new MockProperties(props ?? {});
            for (const [k, v] of incoming.entries()) this._props.set(k, v);
        }
        getProperties() { return this._props; }
    }

    class MockRenderGraph {
        constructor(_device, name = "") {
            this.name = name;
            this._passes = new Map();
            this._edges = [];
            this._outputs = new Set();
        }
        onResize() {}
        addPass(pass, id) {
            this._passes.set(id, pass);
            return pass;
        }
        getPass(id) { return this._passes.get(id); }
        addEdge(src, dst) { this._edges.push(`${src} -> ${dst}`); }
        markOutput(port) { this._outputs.add(port); }
        unmarkOutput(port) { this._outputs.delete(port); }
        toSnapshot() {
            const passes = [...this._passes.entries()]
                .map(([id, p]) => ({ id, type: p.type || "UnknownPass" }))
                .sort((a, b) => a.id.localeCompare(b.id));
            const edges = this._edges.slice().sort();
            const outputs = [...this._outputs].sort();
            const passProperties = {};
            for (const [id, p] of [...this._passes.entries()].sort(([a], [b]) => a.localeCompare(b))) {
                passProperties[id] = p.getProperties().toObject();
            }
            return { passes, edges, outputs, passProperties };
        }
    }

    const falcorStub = {
        RenderGraph: MockRenderGraph,
        Properties: MockProperties,
        createPass: (_device, type, props) => new MockPass(type, props),
        float2: (...a) => a,
        float3: (...a) => a,
        float4: (...a) => a,
    };

    const exportsObj = {};
    const moduleObj = { exports: exportsObj };
    const sandboxRequire = (spec) => {
        if (spec === "@web-falcor/falcor") return falcorStub;
        if (spec === "@web-falcor/render-passes") return {};
        throw new Error(`Disallowed runtime import '${spec}' during topology validation.`);
    };
    const fn = vm.runInNewContext(
        `(function(exports, require, module) {\n${transpiled.outputText}\n})`,
        { Math, Number, String, Boolean, Array, Object, Map, Set, JSON, Float32Array, Uint32Array, Int32Array, Uint8Array },
        { timeout: 2000 },
    );
    fn(exportsObj, sandboxRequire, moduleObj);
    const modExports = moduleObj.exports;
    const builder = modExports.buildGraph ?? modExports.default;
    if (typeof builder !== "function") {
        throw new Error("graph.ts must export buildGraph(ctx) or default(ctx).");
    }
    const g = builder({
        device: {},
        scene: {},
        width: manifest.width ?? 512,
        height: manifest.height ?? 512,
        frameIndex: (manifest.frames ?? [0])[0] ?? 0,
        frameRate: manifest.frameRate ?? 24,
    });
    if (!g || typeof g.toSnapshot !== "function") {
        throw new Error("graph.ts buildGraph(ctx) must return a RenderGraph.");
    }
    return g.toSnapshot();
}

function verifyParamsOnlyTopology(baseline, candidate, editablePassIds) {
    const errors = [];
    const fixes = [];

    const basePasses = new Map(baseline.passes.map((p) => [p.id, p.type]));
    const candPasses = new Map(candidate.passes.map((p) => [p.id, p.type]));

    for (const [id, type] of basePasses) {
        if (!candPasses.has(id)) {
            errors.push(`params_only violation: baseline pass '${id}' (${type}) was removed.`);
            fixes.push(`Restore pass '${id}' (${type}) in graph.ts.`);
        } else if (candPasses.get(id) !== type) {
            errors.push(`params_only violation: pass '${id}' changed type from '${type}' to '${candPasses.get(id)}'.`);
            fixes.push(`Keep pass '${id}' as type '${type}'.`);
        }
    }
    for (const [id, type] of candPasses) {
        if (!basePasses.has(id)) {
            errors.push(`params_only violation: new pass '${id}' (${type}) was added.`);
            fixes.push(`Remove pass '${id}'; adding passes is not allowed in params_only scope.`);
        }
    }

    const baseEdges = new Set(baseline.edges);
    const candEdges = new Set(candidate.edges);
    for (const e of baseEdges) {
        if (!candEdges.has(e)) {
            errors.push(`params_only violation: baseline edge '${e}' was removed.`);
            fixes.push(`Restore edge '${e}' in graph.ts.`);
        }
    }
    for (const e of candEdges) {
        if (!baseEdges.has(e)) {
            errors.push(`params_only violation: new edge '${e}' was added.`);
            fixes.push(`Remove edge '${e}'; rewiring edges is not allowed in params_only scope.`);
        }
    }

    const baseOuts = new Set(baseline.outputs);
    const candOuts = new Set(candidate.outputs);
    for (const o of baseOuts) {
        if (!candOuts.has(o)) {
            errors.push(`params_only violation: marked output '${o}' was removed.`);
            fixes.push(`Keep markOutput('${o}') in graph.ts.`);
        }
    }
    for (const o of candOuts) {
        if (!baseOuts.has(o)) {
            errors.push(`params_only violation: new marked output '${o}' was added.`);
            fixes.push(`Remove markOutput('${o}') in params_only scope.`);
        }
    }

    if (editablePassIds && errors.length === 0) {
        const editable = new Set(editablePassIds);
        for (const [id, baseProps] of Object.entries(baseline.passProperties ?? {})) {
            if (editable.has(id)) continue;
            const candProps = candidate.passProperties?.[id] ?? {};
            if (JSON.stringify(baseProps) !== JSON.stringify(candProps)) {
                errors.push(`params_only violation: properties of non-editable pass '${id}' were modified.`);
                fixes.push(`Revert property edits on pass '${id}' (editable passes: ${editablePassIds.join(", ")}).`);
            }
        }
    }

    return { ok: errors.length === 0, errors, fixes };
}

async function ensureBaselineTopology(rootDir, manifest) {
    const baselinePath = resolve(rootDir, kBaselineFileRel);
    if (existsSync(baselinePath)) {
        return JSON.parse(readFileSync(baselinePath, "utf8"));
    }
    const graphPath = resolve(rootDir, "graph.ts");
    if (!existsSync(graphPath)) return null;
    const snap = await extractGraphTopologyFromSource(readFileSync(graphPath, "utf8"), manifest);
    mkdirSync(dirname(baselinePath), { recursive: true });
    writeFileSync(baselinePath, `${JSON.stringify(snap, null, 2)}\n`, "utf8");
    return snap;
}

async function validateAndWrite(rootDir, manifest, relPath, content) {
    const perm = checkWrite(relPath, manifest.editableScope);
    if (!perm.ok) {
        return { ok: false, status: "FAIL", path: relPath, error: perm.errors[0], errors: perm.errors, fixes: perm.fixes };
    }
    const norm = normRel(relPath);
    if (norm.endsWith(".ts")) {
        const staticCheck = checkTypeScriptSource(norm, content, manifest.editableScope);
        if (!staticCheck.ok) {
            return {
                ok: false,
                status: "FAIL",
                path: norm,
                error: staticCheck.errors[0],
                errors: staticCheck.errors,
                fixes: staticCheck.fixes,
            };
        }
    }
    if (norm === "graph.ts" && manifest.editableScope.mode === "params_only") {
        let baseline;
        try {
            baseline = await ensureBaselineTopology(rootDir, manifest);
        } catch (e) {
            const msg = `baseline graph.ts failed topology extraction: ${String(e instanceof Error ? e.message : e)}`;
            return { ok: false, status: "FAIL", path: norm, error: msg, errors: [msg], fixes: [] };
        }
        if (baseline) {
            let candidate;
            try {
                candidate = await extractGraphTopologyFromSource(content, manifest);
            } catch (e) {
                const msg = `graph.ts failed validation: ${String(e instanceof Error ? e.message : e)}`;
                return {
                    ok: false,
                    status: "FAIL",
                    path: norm,
                    error: msg,
                    errors: [msg],
                    fixes: ["Fix the TypeScript or pass-property error in graph.ts and retry."],
                };
            }
            const topo = verifyParamsOnlyTopology(baseline, candidate, manifest.editableScope.editablePassIds);
            if (!topo.ok) {
                return { ok: false, status: "FAIL", path: norm, error: topo.errors[0], errors: topo.errors, fixes: topo.fixes };
            }
        }
    }

    const abs = resolve(rootDir, norm);
    mkdirSync(dirname(abs), { recursive: true });
    writeFileSync(abs, content, "utf8");
    return { ok: true, status: "PASS", path: norm, errors: [], fixes: [] };
}

const kCrc = (() => {
    const t = new Uint32Array(256);
    for (let n = 0; n < 256; n++) {
        let c = n;
        for (let k = 0; k < 8; k++) c = (c & 1) ? (0xedb88320 ^ (c >>> 1)) : (c >>> 1);
        t[n] = c >>> 0;
    }
    return t;
})();
function crc32(buf) {
    let c = 0xffffffff;
    for (let i = 0; i < buf.length; i++) c = kCrc[(c ^ buf[i]) & 0xff] ^ (c >>> 8);
    return (c ^ 0xffffffff) >>> 0;
}
function chunk(type, data) {
    const len = Buffer.alloc(4); len.writeUInt32BE(data.length, 0);
    const tb = Buffer.from(type, "ascii");
    const crc = Buffer.alloc(4); crc.writeUInt32BE(crc32(Buffer.concat([tb, data])), 0);
    return Buffer.concat([len, tb, data, crc]);
}
function encodeFloatPng(f32, w, h) {
    const ihdr = Buffer.alloc(13); ihdr.writeUInt32BE(w, 0); ihdr.writeUInt32BE(h, 4); ihdr[8] = 8; ihdr[9] = 6;
    const raw = Buffer.alloc((w * 4 + 1) * h);
    const cb = (v) => (!Number.isFinite(v) || v <= 0 ? 0 : v >= 1 ? 255 : Math.round(v * 255));
    for (let y = 0; y < h; y++) {
        const ro = y * (w * 4 + 1); raw[ro] = 0;
        for (let x = 0; x < w; x++) {
            const s = (y * w + x) * 4, d = ro + 1 + x * 4;
            raw[d] = cb(f32[s]); raw[d + 1] = cb(f32[s + 1]); raw[d + 2] = cb(f32[s + 2]); raw[d + 3] = 255;
        }
    }
    return Buffer.concat([kPngSig, chunk("IHDR", ihdr), chunk("IDAT", deflateSync(raw)), chunk("IEND", Buffer.alloc(0))]);
}
function computeFloatStats(f32, width, height) {
    const pixelCount = Math.max(1, width * height);
    let nonFiniteCount = 0;
    let minR = Infinity, minG = Infinity, minB = Infinity;
    let maxR = -Infinity, maxG = -Infinity, maxB = -Infinity;
    let sumR = 0, sumG = 0, sumB = 0;
    let validPixels = 0;
    for (let i = 0; i < f32.length; i += 4) {
        const r = f32[i], g = f32[i + 1], b = f32[i + 2];
        if (!Number.isFinite(r) || !Number.isFinite(g) || !Number.isFinite(b)) {
            nonFiniteCount++;
            continue;
        }
        validPixels++;
        if (r < minR) minR = r; if (g < minG) minG = g; if (b < minB) minB = b;
        if (r > maxR) maxR = r; if (g > maxG) maxG = g; if (b > maxB) maxB = b;
        sumR += r; sumG += g; sumB += b;
    }
    const denom = Math.max(1, validPixels);
    const meanRgb = [sumR / denom, sumG / denom, sumB / denom];
    return {
        width,
        height,
        finite: nonFiniteCount === 0 && validPixels === pixelCount,
        nonFiniteCount,
        minRgb: validPixels > 0 ? [minR, minG, minB] : [0, 0, 0],
        maxRgb: validPixels > 0 ? [maxR, maxG, maxB] : [0, 0, 0],
        meanRgb,
        meanLuminance: 0.2126 * meanRgb[0] + 0.7152 * meanRgb[1] + 0.0722 * meanRgb[2],
    };
}
function lookupRecordedStats(relPath, absPath) {
    const runJsonPath = resolve(dirname(absPath), "run.json");
    if (!existsSync(runJsonPath)) return null;
    try {
        const parsed = JSON.parse(readFileSync(runJsonPath, "utf8"));
        const all = [...(parsed.outputs ?? []), ...(parsed.inspect ?? [])];
        const match = all.find((entry) => entry?.path === relPath && entry.stats);
        return match?.stats ?? null;
    } catch {
        return null;
    }
}
function decodePngDimsAndStats(buf, includeStats) {
    if (buf.length < 24 || !buf.subarray(0, 8).equals(kPngSig)) throw new Error("Invalid PNG");
    const width = buf.readUInt32BE(16), height = buf.readUInt32BE(20), depth = buf[24], colorType = buf[25];
    if (!includeStats) return { width, height };
    if (depth !== 8 || (colorType !== 2 && colorType !== 6)) return { width, height };
    const idats = [];
    let off = 8;
    while (off + 8 <= buf.length) {
        const len = buf.readUInt32BE(off), type = buf.toString("ascii", off + 4, off + 8);
        if (type === "IDAT") idats.push(buf.subarray(off + 8, off + 8 + len));
        if (type === "IEND") break;
        off += 12 + len;
    }
    const bpp = colorType === 6 ? 4 : 3, stride = width * bpp, raw = inflateSync(Buffer.concat(idats));
    const recon = new Uint8Array(height * stride);
    for (let y = 0; y < height; y++) {
        const f = raw[y * (stride + 1)], ir = y * (stride + 1) + 1, or = y * stride;
        for (let x = 0; x < stride; x++) {
            const v = raw[ir + x], a = x >= bpp ? recon[or + x - bpp] : 0, b = y > 0 ? recon[or - stride + x] : 0, c = x >= bpp && y > 0 ? recon[or - stride + x - bpp] : 0;
            let o = v;
            if (f === 1) o = (v + a) & 255;
            else if (f === 2) o = (v + b) & 255;
            else if (f === 3) o = (v + ((a + b) >> 1)) & 255;
            else if (f === 4) { const p = a + b - c; const pa = Math.abs(p - a), pb = Math.abs(p - b), pc = Math.abs(p - c); o = (v + (pa <= pb && pa <= pc ? a : pb <= pc ? b : c)) & 255; }
            recon[or + x] = o;
        }
    }
    let minR = 1, minG = 1, minB = 1, maxR = 0, maxG = 0, maxB = 0, sR = 0, sG = 0, sB = 0;
    const n = Math.max(1, width * height);
    for (let i = 0; i < recon.length; i += bpp) {
        const r = recon[i] / 255, g = recon[i + 1] / 255, b = recon[i + 2] / 255;
        if (r < minR) minR = r; if (g < minG) minG = g; if (b < minB) minB = b;
        if (r > maxR) maxR = r; if (g > maxG) maxG = g; if (b > maxB) maxB = b;
        sR += r; sG += g; sB += b;
    }
    const meanRgb = [sR / n, sG / n, sB / n];
    return {
        width,
        height,
        stats: { width, height, finite: true, nonFiniteCount: 0, minRgb: [minR, minG, minB], maxRgb: [maxR, maxG, maxB], meanRgb, meanLuminance: 0.2126 * meanRgb[0] + 0.7152 * meanRgb[1] + 0.0722 * meanRgb[2] },
    };
}

const [, , projectDirArg, cmd, ...rest] = process.argv;
if (!projectDirArg || !cmd) {
    console.error("Usage: node v2r/project/cli.mjs <projectDir> <list|read|write|edit|look|run> [args...]");
    process.exit(2);
}

const rootDir = resolve(projectDirArg);
const manifest = JSON.parse(readFileSync(resolve(rootDir, "project.json"), "utf8"));

if (cmd === "list") {
    const entries = [];
    const walk = (d) => {
        for (const it of readdirSync(d, { withFileTypes: true })) {
            if (it.name.startsWith(".")) continue;
            const abs = resolve(d, it.name);
            if (it.isDirectory()) walk(abs);
            else if (it.isFile()) {
                const rel = relative(rootDir, abs).replace(/\\/g, "/");
                entries.push({ path: rel, writable: checkWrite(rel, manifest.editableScope).ok, sizeBytes: statSync(abs).size });
            }
        }
    };
    walk(rest[0] ? resolve(rootDir, normRel(rest[0])) : rootDir);
    console.log(JSON.stringify({ ok: true, files: entries.sort((a, b) => a.path.localeCompare(b.path)) }, null, 2));
} else if (cmd === "read") {
    const rel = normRel(rest[0]);
    console.log(JSON.stringify({ ok: true, path: rel, content: readFileSync(resolve(rootDir, rel), "utf8") }));
} else if (cmd === "write") {
    const rel = rest[0] ?? "";
    const content = readFileSync(0, "utf8");
    const result = await validateAndWrite(rootDir, manifest, rel, content);
    console.log(JSON.stringify(result));
    if (!result.ok) process.exit(1);
} else if (cmd === "edit") {
    const rel = rest[0] ?? "";
    const perm = checkWrite(rel, manifest.editableScope);
    if (!perm.ok) {
        console.log(JSON.stringify({ ok: false, status: "FAIL", path: rel, error: perm.errors[0], errors: perm.errors, fixes: perm.fixes }));
        process.exit(1);
    }
    const norm = normRel(rel);
    const abs = resolve(rootDir, norm);
    if (!existsSync(abs)) {
        const msg = `Cannot edit missing file '${norm}'.`;
        console.log(JSON.stringify({
            ok: false,
            status: "FAIL",
            path: norm,
            error: msg,
            errors: [msg],
            fixes: ["Use 'write' to create a new file, or check the path with 'list'."],
        }));
        process.exit(1);
    }
    const flagIdx = (name) => rest.indexOf(name, 1);
    const tIdx = flagIdx("--target");
    const rIdx = flagIdx("--replacement");
    let target;
    let replacement;
    if (tIdx >= 0 || rIdx >= 0) {
        if (tIdx < 0 || rIdx < 0 || tIdx + 1 >= rest.length || rIdx + 1 >= rest.length) {
            const msg = "edit requires both --target <str> and --replacement <str> (or JSON {target, replacement} on stdin).";
            console.log(JSON.stringify({ ok: false, status: "FAIL", path: norm, error: msg, errors: [msg], fixes: [] }));
            process.exit(1);
        }
        target = rest[tIdx + 1];
        replacement = rest[rIdx + 1];
    } else {
        let payload;
        try {
            payload = JSON.parse(readFileSync(0, "utf8"));
        } catch (e) {
            const msg = `edit stdin must be JSON { "target": "...", "replacement": "..." }: ${String(e instanceof Error ? e.message : e)}`;
            console.log(JSON.stringify({ ok: false, status: "FAIL", path: norm, error: msg, errors: [msg], fixes: [] }));
            process.exit(1);
        }
        if (typeof payload?.target !== "string" || typeof payload?.replacement !== "string") {
            const msg = "edit JSON payload must contain string fields 'target' and 'replacement'.";
            console.log(JSON.stringify({ ok: false, status: "FAIL", path: norm, error: msg, errors: [msg], fixes: [] }));
            process.exit(1);
        }
        target = payload.target;
        replacement = payload.replacement;
    }
    if (target.length === 0) {
        const msg = "edit target string must be non-empty.";
        console.log(JSON.stringify({ ok: false, status: "FAIL", path: norm, error: msg, errors: [msg], fixes: ["Supply a non-empty exact matching target snippet."] }));
        process.exit(1);
    }
    const current = readFileSync(abs, "utf8");
    if (!current.includes(target)) {
        const msg = `Target snippet not found in '${norm}'.`;
        console.log(JSON.stringify({
            ok: false,
            status: "FAIL",
            path: norm,
            error: msg,
            errors: [msg],
            fixes: ["Read the file first and supply an exact matching target string."],
        }));
        process.exit(1);
    }
    const updated = current.replace(target, () => replacement);
    const result = await validateAndWrite(rootDir, manifest, norm, updated);
    console.log(JSON.stringify(result));
    if (!result.ok) process.exit(1);
} else if (cmd === "look") {
    const rel = normRel(rest[0]);
    const isArtifact = rel.startsWith("artifacts/");
    const isRef = rel.startsWith("refs/");
    if (!isArtifact && !isRef) { console.log(JSON.stringify({ ok: false, error: "look only accepts artifacts/ or refs/ PNGs" })); process.exit(1); }
    const abs = resolve(rootDir, rel);
    // Standing rule (A432): NEVER compute metrics against refs/. Stats only for own artifacts.
    const recordedStats = isArtifact ? lookupRecordedStats(rel, abs) : null;
    const info = decodePngDimsAndStats(readFileSync(abs), isArtifact && !recordedStats);
    if (isArtifact && recordedStats) info.stats = recordedStats;
    console.log(JSON.stringify({ ok: true, kind: isRef ? "ref" : "artifact", path: rel, absolutePath: abs, ...info }, null, 2));
} else if (cmd === "run") {
    const flag = (name, def) => { const i = rest.indexOf(name); return i >= 0 ? rest[i + 1] : def; };
    const driverUrl = flag("--driver", "http://127.0.0.1:8765");
    const frameIndex = Number(flag("--frame", String((manifest.frames ?? [0])[0])));
    const inspect = (flag("--inspect", "") || "").split(",").map((s) => s.trim()).filter(Boolean);
    const passDir = resolve(rootDir, "passes");
    const passes = existsSync(passDir) ? readdirSync(passDir).filter((f) => f.endsWith(".ts")).map((f) => `passes/${f}`) : [];
    const resp = await fetch(`${driverUrl}/project/run`, {
        method: "POST",
        headers: { "content-type": "application/json" },
        body: JSON.stringify({
            projectDir: rootDir,
            scene: manifest.scene,
            graph: "graph.ts",
            passes,
            width: manifest.width,
            height: manifest.height,
            frameIndex,
            frameRate: manifest.frameRate ?? 24,
            outputs: manifest.outputs,
            inspect,
        }),
    });
    const rawText = await resp.text();
    let body = {};
    try {
        body = rawText ? JSON.parse(rawText) : {};
    } catch {
        body = { error: `Driver HTTP ${resp.status}: non-JSON response: ${rawText.slice(0, 2000)}` };
    }
    const out = body.out ?? {};
    const errors = Array.isArray(out.errors) ? [...out.errors] : [];
    if (body.error && !errors.includes(String(body.error))) {
        errors.push(String(body.error));
    }
    if (!resp.ok && errors.length === 0) {
        errors.push(`Driver HTTP ${resp.status}${rawText ? `: ${rawText.slice(0, 2000)}` : ""}`);
    }
    const logs = Array.isArray(out.logs) && out.logs.length > 0
        ? out.logs
        : (Array.isArray(body.console) ? body.console : []);

    const artRoot = resolve(rootDir, "artifacts");
    mkdirSync(artRoot, { recursive: true });
    const rounds = readdirSync(artRoot).filter((d) => /^r\d+$/.test(d));
    const roundName = `r${String(rounds.length === 0 ? 0 : Math.max(...rounds.map((d) => Number(d.slice(1)))) + 1).padStart(2, "0")}`;
    const roundDir = resolve(artRoot, roundName);
    mkdirSync(roundDir, { recursive: true });
    const saveMap = (prefix, mapObj) => Object.entries(mapObj ?? {}).map(([name, img]) => {
        if (!img || !img.b64) return { name, path: null };
        const raw = Buffer.from(img.b64, "base64");
        const f32 = new Float32Array(raw.buffer, raw.byteOffset, raw.byteLength / 4);
        const stats = computeFloatStats(f32, img.w, img.h);
        const fn = `${prefix}_${name.replace(/[^A-Za-z0-9._-]/g, "_")}.png`;
        writeFileSync(resolve(roundDir, fn), encodeFloatPng(f32, img.w, img.h));
        return { name, path: `artifacts/${roundName}/${fn}`, width: img.w, height: img.h, stats };
    });
    const summary = {
        ok: Boolean(resp.ok && out.ok && errors.length === 0),
        round: roundName,
        wallMs: body.wallMs ?? out.wallMs ?? 0,
        outputs: saveMap("output", out.outputs),
        inspect: saveMap("inspect", out.inspect),
        logs,
        errors,
    };
    writeFileSync(resolve(roundDir, "run.json"), `${JSON.stringify(summary, null, 2)}\n`, "utf8");
    console.log(JSON.stringify(summary, null, 2));
} else {
    console.error(`Unknown command: ${cmd}`);
    process.exit(2);
}
