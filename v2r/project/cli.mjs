#!/usr/bin/env node
/**
 * D146 unified item project CLI (`edit files`, `run`, `look`, `submit`) for `v2r-project/1`.
 *
 * Usage:
 *   node v2r/project/cli.mjs <projectDir> list [subdir]
 *   node v2r/project/cli.mjs <projectDir> read <relPath>
 *   node v2r/project/cli.mjs <projectDir> write <relPath>           (reads new content from stdin)
 *   node v2r/project/cli.mjs <projectDir> edit <relPath> [--target <str> --replacement <str>]
 *                                                                   (or JSON {target, replacement} on stdin)
 *   node v2r/project/cli.mjs <projectDir> look <relPath> [--attach] [--tool-call-id <id>] [--log]
 *   node v2r/project/cli.mjs <projectDir> card <PassType>
 *   node v2r/project/cli.mjs <projectDir> skill [index|troubleshooting|template|template-ts|template-slang]
 *   node v2r/project/cli.mjs <projectDir> run [--check | --preview [--width N --height N]]
 *                                             [--driver http://127.0.0.1:8765] [--frame 0] [--inspect Pass.port,...]
 *                                             [--accumulate N] [--frames a..b [--warmup K]]
 *       --accumulate: executions of the graph per output frame (default 16, 1 with --preview; path tracing and TAA converge over them).
 *       --frames a..b: one sequence on one graph, history kept; K warm-up frames before `a` are stepped and not
 *       saved. Every frame is saved, plus a contact sheet per output; `run.json` lists them under `sequence`.
 *       run.json `warnings`: black / over-exposed / NaN pictures (they never change `ok`).
 *   node v2r/project/cli.mjs <projectDir> submit [rNN]
 *
 * All responses are JSON on stdout. `look` NEVER computes any comparison metric against `refs/`.
 * Rule checks are shared with the TypeScript library via `./rules.mjs` (A461);
 * snapshots, provenance, structured errors, and submission via `./artifacts.mjs` (A462).
 */
import { createHash } from "node:crypto";
import { appendFileSync, existsSync, mkdirSync, readdirSync, readFileSync, statSync, writeFileSync } from "node:fs";
import { dirname, relative, resolve } from "node:path";
import { deflateSync, inflateSync } from "node:zlib";
import { buildContactSheet, pictureChecks, pictureWarnings } from "./picture-checks.mjs";
import { effectiveWarmup, kPreviewAccumulate, kSolveAccumulate, parseAccumulate, parseFrameRange, parseSequence } from "./render-protocol.mjs";
import {
    getEngineProvenance,
    makeStructuredError,
    submitRound,
    writeSourceSnapshot,
} from "./artifacts.mjs";
import { checkProjectRules, checkWritePermission, normalizeProjectRelPath } from "./rules.mjs";

const kPngSig = Buffer.from([137, 80, 78, 71, 13, 10, 26, 10]);
const kPreviewMaxDim = 256;

async function validateAndWrite(rootDir, manifest, relPath, content) {
    const perm = checkWritePermission(relPath, manifest.editableScope);
    if (!perm.ok) {
        return { ok: false, status: "FAIL", path: relPath, error: perm.errors[0], errors: perm.errors, fixes: perm.fixes };
    }
    const norm = normalizeProjectRelPath(relPath);
    const check = await checkProjectRules(rootDir, manifest, { fileOverrides: { [norm]: content } });
    if (!check.ok) {
        return { ok: false, status: "FAIL", path: norm, error: check.errors[0], errors: check.errors, fixes: check.fixes };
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

function allocateRoundDir(rootDir, preview = false) {
    const artRoot = resolve(rootDir, "artifacts");
    mkdirSync(artRoot, { recursive: true });
    const prefix = preview ? "preview_" : "r";
    const rx = preview ? /^preview_(\d+)$/ : /^r(\d+)$/;
    const rounds = readdirSync(artRoot).filter((d) => rx.test(d));
    const roundName = `${prefix}${String(rounds.length === 0 ? 0 : Math.max(...rounds.map((d) => Number(rx.exec(d)[1]))) + 1).padStart(2, "0")}`;
    const roundDir = resolve(artRoot, roundName);
    mkdirSync(roundDir, { recursive: true });
    return { roundName, roundDir };
}

function computePreviewDims(manifest, explicitW, explicitH) {
    const reqW = explicitW ? Number(explicitW) : manifest.width;
    const reqH = explicitH ? Number(explicitH) : manifest.height;
    const scale = Math.min(1, kPreviewMaxDim / Math.max(1, Math.max(reqW, reqH)));
    return {
        width: Math.max(1, Math.round(reqW * scale)),
        height: Math.max(1, Math.round(reqH * scale)),
    };
}

const [, , projectDirArg, cmd, ...rest] = process.argv;
if (!projectDirArg || !cmd) {
    console.error("Usage: node v2r/project/cli.mjs <projectDir> <list|read|write|edit|look|run|submit> [args...]");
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
                entries.push({ path: rel, writable: checkWritePermission(rel, manifest.editableScope).ok, sizeBytes: statSync(abs).size });
            }
        }
    };
    walk(rest[0] ? resolve(rootDir, normalizeProjectRelPath(rest[0])) : rootDir);
    console.log(JSON.stringify({ ok: true, files: entries.sort((a, b) => a.path.localeCompare(b.path)) }, null, 2));
} else if (cmd === "read") {
    const rel = normalizeProjectRelPath(rest[0]);
    console.log(JSON.stringify({ ok: true, path: rel, content: readFileSync(resolve(rootDir, rel), "utf8") }));
} else if (cmd === "write") {
    const rel = rest[0] ?? "";
    const content = readFileSync(0, "utf8");
    const result = await validateAndWrite(rootDir, manifest, rel, content);
    console.log(JSON.stringify(result));
    if (!result.ok) process.exit(1);
} else if (cmd === "edit") {
    const rel = rest[0] ?? "";
    const perm = checkWritePermission(rel, manifest.editableScope);
    if (!perm.ok) {
        console.log(JSON.stringify({ ok: false, status: "FAIL", path: rel, error: perm.errors[0], errors: perm.errors, fixes: perm.fixes }));
        process.exit(1);
    }
    const norm = normalizeProjectRelPath(rel);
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
} else if (cmd === "card") {
    const typeName = String(rest[0] ?? "").trim();
    if (!/^[A-Za-z][A-Za-z0-9_]*$/.test(typeName)) {
        console.log(JSON.stringify({ ok: false, type: typeName, error: `Invalid pass type name '${rest[0] ?? ""}'.` }));
        process.exit(1);
    }
    const rel = `library/cards/${typeName}.txt`;
    const abs = resolve(rootDir, rel);
    if (!existsSync(abs)) {
        console.log(JSON.stringify({ ok: false, type: typeName, error: `No card found at '${rel}'. Check 'library/INDEX.md' for available node types.` }));
        process.exit(1);
    }
    console.log(JSON.stringify({ ok: true, type: typeName, path: rel, content: readFileSync(abs, "utf8") }, null, 2));
} else if (cmd === "skill") {
    const kSkillMap = {
        index: "library/INDEX.md",
        troubleshooting: "library/TROUBLESHOOTING.md",
        template: "library/template/README.md",
        "template-ts": "library/template/ChannelMixExample.ts",
        "template-slang": "library/template/ChannelMixExample.cs.slang",
    };
    const available = Object.entries(kSkillMap).filter(([, rel]) => existsSync(resolve(rootDir, rel))).map(([k]) => k);
    const name = String(rest[0] ?? "").trim().toLowerCase();
    if (!name) {
        const cardsDir = resolve(rootDir, "library/cards");
        const cardCount = existsSync(cardsDir) ? readdirSync(cardsDir).filter((f) => f.endsWith(".txt")).length : 0;
        console.log(JSON.stringify({
            ok: true,
            available,
            content: `Available library shortcuts: ${available.join(", ") || "(library/ not generated)"} (${cardCount} node cards under library/cards/).`,
        }, null, 2));
    } else {
        const rel = kSkillMap[name];
        if (!rel || !existsSync(resolve(rootDir, rel))) {
            console.log(JSON.stringify({ ok: false, name, available, error: `Unknown or missing skill '${rest[0]}'. Available: ${available.join(", ")}.` }));
            process.exit(1);
        }
        console.log(JSON.stringify({ ok: true, name, available, path: rel, content: readFileSync(resolve(rootDir, rel), "utf8") }, null, 2));
    }
} else if (cmd === "look") {
    const rel = normalizeProjectRelPath(rest[0]);
    const isArtifact = rel.startsWith("artifacts/");
    const isRef = rel.startsWith("refs/");
    if (!isArtifact && !isRef) { console.log(JSON.stringify({ ok: false, error: "look only accepts artifacts/ or refs/ PNGs" })); process.exit(1); }
    const abs = resolve(rootDir, rel);
    if (!existsSync(abs)) { console.log(JSON.stringify({ ok: false, error: `Image not found: '${rel}'.` })); process.exit(1); }
    const attach = rest.includes("--attach");
    const logFlag = rest.includes("--log");
    const callIdx = rest.indexOf("--tool-call-id");
    const toolCallId = callIdx >= 0 && callIdx + 1 < rest.length ? rest[callIdx + 1] : undefined;
    const pngBytes = readFileSync(abs);
    // Standing rule (A432): NEVER compute metrics against refs/. Stats only for own artifacts.
    const recordedStats = isArtifact ? lookupRecordedStats(rel, abs) : null;
    const info = decodePngDimsAndStats(pngBytes, isArtifact && !recordedStats);
    if (isArtifact && recordedStats) info.stats = recordedStats;
    const shouldLog = attach || logFlag;
    let delivery;
    let image;
    if (shouldLog) {
        const sha256 = createHash("sha256").update(pngBytes).digest("hex");
        delivery = {
            timestamp: new Date().toISOString(),
            path: rel,
            kind: isRef ? "ref" : "artifact",
            attached: attach,
            width: info.width,
            height: info.height,
            byteLength: pngBytes.byteLength,
            sha256,
            ...(toolCallId ? { toolCallId } : {}),
        };
        const artRoot = resolve(rootDir, "artifacts");
        mkdirSync(artRoot, { recursive: true });
        appendFileSync(resolve(artRoot, "look-log.jsonl"), `${JSON.stringify(delivery)}\n`, "utf8");
        if (attach) {
            image = {
                mediaType: "image/png",
                encoding: "base64",
                data: pngBytes.toString("base64"),
                width: info.width,
                height: info.height,
                byteLength: pngBytes.byteLength,
                sha256,
            };
        }
    }
    console.log(JSON.stringify({ ok: true, kind: isRef ? "ref" : "artifact", path: rel, absolutePath: abs, ...info, ...(delivery ? { delivery } : {}), ...(image ? { image } : {}) }, null, 2));
} else if (cmd === "run") {
    const hasFlag = (name) => rest.includes(name);
    const flag = (name, def) => { const i = rest.indexOf(name); return i >= 0 ? rest[i + 1] : def; };
    const isCheckOnly = hasFlag("--check");
    const isPreview = hasFlag("--preview");
    const mode = isCheckOnly ? "check" : isPreview ? "preview" : "run";

    // A461/A462: enforce the shared rule check before touching the GPU driver.
    const ruleCheck = await checkProjectRules(rootDir, manifest);
    if (isCheckOnly) {
        const structuredErrors = ruleCheck.errors.map((t) => makeStructuredError("rules", t, "RULE_VIOLATION"));
        const out = {
            ok: ruleCheck.ok,
            compliant: ruleCheck.ok,
            mode: "check",
            passes: ruleCheck.topology?.passes ?? [],
            edges: ruleCheck.topology?.edges ?? [],
            outputs: ruleCheck.topology?.outputs ?? [],
            errors: ruleCheck.errors,
            structuredErrors,
            fixes: ruleCheck.fixes,
        };
        console.log(JSON.stringify(out, null, 2));
        if (!ruleCheck.ok) process.exit(1);
        process.exit(0);
    }

    let accumulate, sequence = null;
    try {
        accumulate = parseAccumulate(hasFlag("--accumulate") ? Number(flag("--accumulate")) : undefined, isPreview ? kPreviewAccumulate : kSolveAccumulate, "--accumulate");
        if (hasFlag("--frames")) {
            if (hasFlag("--frame")) throw new Error("--frame and --frames are exclusive.");
            const range = parseFrameRange(String(flag("--frames", "")));
            sequence = parseSequence({ ...range, ...(hasFlag("--warmup") ? { warmup: Number(flag("--warmup")) } : {}) }, "--frames");
        } else if (hasFlag("--warmup")) {
            throw new Error("--warmup needs --frames a..b.");
        }
    } catch (e) {
        console.log(JSON.stringify({ ok: false, mode, errors: [String(e.message ?? e)], structuredErrors: [makeStructuredError("request", String(e.message ?? e), "BAD_REQUEST")] }, null, 2));
        process.exit(2);
    }
    const frameIndex = sequence ? sequence.last : Number(flag("--frame", String((manifest.frames ?? [0])[0])));
    const frameRate = manifest.frameRate ?? 24;
    const resolution = isPreview
        ? computePreviewDims(manifest, flag("--width", null), flag("--height", null))
        : { width: manifest.width, height: manifest.height };
    const engine = getEngineProvenance();

    if (!ruleCheck.ok) {
        const { roundName, roundDir } = allocateRoundDir(rootDir, isPreview);
        const snap = writeSourceSnapshot(rootDir, roundDir, `artifacts/${roundName}`);
        const structuredErrors = ruleCheck.errors.map((t) => makeStructuredError("rules", t, "RULE_VIOLATION"));
        const summary = {
            schema: "v2r-run/1",
            ok: false,
            compliant: false,
            runnable: false,
            mode,
            round: roundName,
            wallMs: 0,
            snapshotDir: snap.snapshotDir,
            srcHashes: snap.srcHashes,
            programSha256: snap.programSha256,
            engine,
            frameIndex,
            frameRate,
            resolution,
            accumulate,
            sequence: null,
            warnings: [],
            outputs: [],
            inspect: [],
            logs: [],
            errors: ruleCheck.errors,
            structuredErrors,
            fixes: ruleCheck.fixes,
        };
        writeFileSync(resolve(roundDir, "run.json"), `${JSON.stringify(summary, null, 2)}\n`, "utf8");
        console.log(JSON.stringify(summary, null, 2));
        process.exit(1);
    }

    const driverUrl = flag("--driver", "http://127.0.0.1:8765");
    const inspect = (flag("--inspect", "") || "").split(",").map((s) => s.trim()).filter(Boolean);
    const passDir = resolve(rootDir, "passes");
    const passes = existsSync(passDir) ? readdirSync(passDir).filter((f) => f.endsWith(".ts")).map((f) => `passes/${f}`) : [];
    const { roundName, roundDir } = allocateRoundDir(rootDir, isPreview);
    const snap = writeSourceSnapshot(rootDir, roundDir, `artifacts/${roundName}`);

    const resp = await fetch(`${driverUrl}/project/run`, {
        method: "POST",
        headers: { "content-type": "application/json" },
        body: JSON.stringify({
            projectDir: rootDir,
            scene: manifest.scene,
            graph: "graph.ts",
            passes,
            width: resolution.width,
            height: resolution.height,
            frameIndex: sequence ? undefined : frameIndex,
            frameRate,
            outputs: isPreview ? manifest.outputs.slice(0, 1) : manifest.outputs,
            inspect,
            accumulate,
            ...(sequence ? { sequence } : {}),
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
    const structuredErrors = Array.isArray(out.structuredErrors) ? [...out.structuredErrors] : [];
    if (structuredErrors.length === 0 && errors.length > 0) {
        for (const msg of errors) structuredErrors.push(makeStructuredError("execute", msg));
    }
    if (body.error && !errors.includes(String(body.error))) {
        const msg = String(body.error);
        errors.push(msg);
        structuredErrors.push(makeStructuredError(resp.ok ? "execute" : "driver", msg));
    }
    if (!resp.ok && errors.length === 0) {
        const msg = `Driver HTTP ${resp.status}${rawText ? `: ${rawText.slice(0, 2000)}` : ""}`;
        errors.push(msg);
        structuredErrors.push(makeStructuredError("driver", msg, "DRIVER_HTTP_ERROR"));
    }
    const logs = Array.isArray(out.logs) && out.logs.length > 0
        ? out.logs
        : (Array.isArray(body.console) ? body.console : []);

    const warnings = [];
    const decodeImage = (img) => {
        const raw = Buffer.from(img.b64, "base64");
        return new Float32Array(raw.buffer.slice(raw.byteOffset, raw.byteOffset + raw.byteLength));
    };
    const safeName = (name) => name.replace(/[^A-Za-z0-9._-]/g, "_");
    // Saves one image map; `suffix` tags a sequence frame, `checkFrame` is the frame index its picture warnings carry.
    const saveMap = (prefix, mapObj, suffix = "", checkFrame) => Object.entries(mapObj ?? {}).map(([name, img]) => {
        if (!img || !img.b64) return { name, path: null };
        const f32 = decodeImage(img);
        const stats = computeFloatStats(f32, img.w, img.h);
        const fn = `${prefix}_${safeName(name)}${suffix}.png`;
        writeFileSync(resolve(roundDir, fn), encodeFloatPng(f32, img.w, img.h));
        warnings.push(...pictureWarnings(name, pictureChecks(f32, img.w, img.h), checkFrame));
        return { name, path: `artifacts/${roundName}/${fn}`, width: img.w, height: img.h, stats };
    });
    const outputs = saveMap("output", out.outputs, "", sequence ? sequence.last : undefined);
    const inspectSaved = saveMap("inspect", out.inspect, "", sequence ? sequence.last : undefined);
    let sequenceInfo = null;
    if (sequence && Array.isArray(out.frames)) {
        const perFrame = out.frames.map((fr) => ({
            frameIndex: fr.frameIndex,
            outputs: fr.frameIndex === sequence.last ? outputs : saveMap("output", fr.outputs, `_f${fr.frameIndex}`, fr.frameIndex),
        }));
        const sheets = [];
        for (const name of Object.keys(out.frames[0]?.outputs ?? {})) {
            const images = out.frames.map((fr) => fr.outputs?.[name]).filter((img) => img?.b64);
            if (images.length === 0) continue;
            const sheet = buildContactSheet(images.map(decodeImage), images[0].w, images[0].h);
            const fn = `sheet_${safeName(name)}.png`;
            writeFileSync(resolve(roundDir, fn), encodeFloatPng(sheet.f32, sheet.width, sheet.height));
            sheets.push({ name, path: `artifacts/${roundName}/${fn}`, columns: sheet.columns, scale: sheet.scale, frames: out.frames.map((fr) => fr.frameIndex) });
        }
        warnings.sort((a, b) => (a.frame ?? -1) - (b.frame ?? -1));
        sequenceInfo = { first: sequence.first, last: sequence.last, warmup: out.sequence?.warmup ?? effectiveWarmup(sequence), frames: perFrame, sheets };
    }
    const ok = Boolean(resp.ok && out.ok && errors.length === 0);
    const summary = {
        schema: "v2r-run/1",
        ok,
        compliant: true,
        runnable: ok,
        mode,
        round: roundName,
        wallMs: body.wallMs ?? out.wallMs ?? 0,
        snapshotDir: snap.snapshotDir,
        srcHashes: snap.srcHashes,
        programSha256: snap.programSha256,
        engine,
        frameIndex,
        frameRate,
        resolution,
        accumulate: Number.isInteger(out.accumulate) ? out.accumulate : accumulate,
        sequence: sequenceInfo,
        warnings,
        outputs,
        inspect: inspectSaved,
        logs,
        errors,
        structuredErrors,
    };
    writeFileSync(resolve(roundDir, "run.json"), `${JSON.stringify(summary, null, 2)}\n`, "utf8");
    console.log(JSON.stringify(summary, null, 2));
} else if (cmd === "submit") {
    const result = await submitRound(rootDir, manifest, rest[0]);
    console.log(JSON.stringify(result, null, 2));
    if (!result.ok) process.exit(1);
} else {
    console.error(`Unknown command: ${cmd}`);
    process.exit(2);
}
