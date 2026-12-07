#!/usr/bin/env node
/**
 * D146 unified item project CLI (`edit files`, `run`, `look`) for `v2r-project/1`.
 *
 * Usage:
 *   node v2r/project/cli.mjs <projectDir> list [subdir]
 *   node v2r/project/cli.mjs <projectDir> read <relPath>
 *   node v2r/project/cli.mjs <projectDir> write <relPath>           (reads new content from stdin)
 *   node v2r/project/cli.mjs <projectDir> look <relPath>
 *   node v2r/project/cli.mjs <projectDir> run [--driver http://127.0.0.1:8765] [--frame 0] [--inspect Pass.port,...]
 *
 * All responses are JSON on stdout. `look` NEVER computes any comparison metric against `refs/`.
 */
import { existsSync, mkdirSync, readdirSync, readFileSync, statSync, writeFileSync } from "node:fs";
import { dirname, relative, resolve } from "node:path";
import { deflateSync, inflateSync } from "node:zlib";

// Self-contained JS mirror of the CLI commands so `node v2r/project/cli.mjs` runs without a TS loader.
const kReadOnlyPrefixes = ["scene/", "refs/", "artifacts/"];
const kReadOnlyExact = new Set(["project.json"]);
const kPngSig = Buffer.from([137, 80, 78, 71, 13, 10, 26, 10]);

function normRel(p) {
    const t = String(p ?? "").trim().replace(/\\/g, "/");
    if (!t || t.startsWith("/") || /^[A-Za-z]:/.test(t)) throw new Error(`Path must be project-relative: '${p}'`);
    if (t.split("/").some((s) => s === ".." || s === "." || s === "")) throw new Error(`Invalid path segment: '${p}'`);
    return t;
}

function checkWrite(rel, scope) {
    const norm = normRel(rel);
    if (kReadOnlyExact.has(norm) || kReadOnlyPrefixes.some((p) => norm.startsWith(p))) {
        return { ok: false, error: `'${norm}' is read-only.` };
    }
    if (norm === "graph.ts") return { ok: true };
    if (norm.startsWith("passes/")) {
        if (scope.mode !== "graph_and_passes") {
            return { ok: false, error: `Writing '${norm}' is forbidden under editableScope.mode='${scope.mode}'.` };
        }
        const sub = norm.slice("passes/".length);
        if (sub.includes("/") || !/^[A-Za-z][A-Za-z0-9_]*(\.ts|\.cs\.slang|\.slang)$/.test(sub)) {
            return { ok: false, error: `Invalid pass filename '${norm}'.` };
        }
        if (scope.allowedPassFiles && !scope.allowedPassFiles.includes(sub)) {
            return { ok: false, error: `'${norm}' is not in allowedPassFiles.` };
        }
        return { ok: true };
    }
    return { ok: false, error: `Writing '${norm}' is not allowed.` };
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
    console.error("Usage: node v2r/project/cli.mjs <projectDir> <list|read|write|look|run> [args...]");
    process.exit(2);
}

const rootDir = resolve(projectDirArg);
const manifest = JSON.parse(readFileSync(resolve(rootDir, "project.json"), "utf8"));

if (cmd === "list") {
    const entries = [];
    const walk = (d) => {
        for (const it of readdirSync(d, { withFileTypes: true })) {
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
    const rel = normRel(rest[0]);
    const perm = checkWrite(rel, manifest.editableScope);
    if (!perm.ok) { console.log(JSON.stringify({ ok: false, status: "FAIL", error: perm.error })); process.exit(1); }
    const content = readFileSync(0, "utf8");
    const abs = resolve(rootDir, rel);
    mkdirSync(dirname(abs), { recursive: true });
    writeFileSync(abs, content, "utf8");
    console.log(JSON.stringify({ ok: true, status: "PASS", path: rel }));
} else if (cmd === "look") {
    const rel = normRel(rest[0]);
    const isArtifact = rel.startsWith("artifacts/");
    const isRef = rel.startsWith("refs/");
    if (!isArtifact && !isRef) { console.log(JSON.stringify({ ok: false, error: "look only accepts artifacts/ or refs/ PNGs" })); process.exit(1); }
    const abs = resolve(rootDir, rel);
    // Standing rule (A432): NEVER compute metrics against refs/. Stats only for own artifacts.
    const info = decodePngDimsAndStats(readFileSync(abs), isArtifact);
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
    const body = await resp.json();
    const out = body.out ?? {};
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
        const fn = `${prefix}_${name.replace(/[^A-Za-z0-9._-]/g, "_")}.png`;
        writeFileSync(resolve(roundDir, fn), encodeFloatPng(f32, img.w, img.h));
        return { name, path: `artifacts/${roundName}/${fn}`, width: img.w, height: img.h };
    });
    const summary = {
        ok: Boolean(out.ok),
        round: roundName,
        wallMs: body.wallMs,
        outputs: saveMap("output", out.outputs),
        inspect: saveMap("inspect", out.inspect),
        logs: out.logs ?? [],
        errors: out.errors ?? [],
    };
    writeFileSync(resolve(roundDir, "run.json"), `${JSON.stringify(summary, null, 2)}\n`, "utf8");
    console.log(JSON.stringify(summary, null, 2));
} else {
    console.error(`Unknown command: ${cmd}`);
    process.exit(2);
}
