import { execFile } from "node:child_process";
import { cpSync, existsSync, mkdirSync, mkdtempSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import { createServer } from "node:http";
import { tmpdir } from "node:os";
import { resolve } from "node:path";
import { promisify } from "node:util";
import { afterEach, describe, expect, it } from "vitest";
import { parseScoringBundle, renderScoringSet } from "../../../v2r/project/index.js";
import { buildContactSheet, kDegenerateFraction, pictureChecks, pictureWarnings } from "../../../v2r/project/picture-checks.mjs";
import {
    effectiveWarmup,
    kPreviewAccumulate,
    kScoreAccumulate,
    kSolveAccumulate,
    parseAccumulate,
    parseFrameRange,
    parseSequence,
    sequenceSteps,
} from "../../../v2r/project/render-protocol.mjs";

const kSampleDir = resolve(process.cwd(), "../../v2r/examples/d146-sample-project");
const kCliPath = resolve(process.cwd(), "../../v2r/project/cli.mjs");
const execFileAsync = promisify(execFile);
const tempDirs: string[] = [];
afterEach(() => {
    for (const d of tempDirs.splice(0)) rmSync(d, { recursive: true, force: true });
});

function image(w: number, h: number, rgb: (i: number) => [number, number, number]): Float32Array {
    const f = new Float32Array(w * h * 4);
    for (let i = 0; i < w * h; i++) {
        const [r, g, b] = rgb(i);
        f.set([r, g, b, 1], i * 4);
    }
    return f;
}

describe("A471 render protocol (pure part)", () => {
    it("keeps the old protocol's counts and validates accumulate", () => {
        expect([kSolveAccumulate, kPreviewAccumulate, kScoreAccumulate]).toEqual([16, 1, 512]);
        expect(parseAccumulate(undefined, 16)).toBe(16);
        expect(parseAccumulate(2048, 16)).toBe(2048);
        for (const bad of [0, -1, 1.5, 5000, "16"]) expect(() => parseAccumulate(bad, 16)).toThrow(/accumulate/);
    });

    it("parses frame ranges and sequences; warm-up frames come first and clamp at frame 0", () => {
        expect(parseFrameRange("3..5")).toEqual({ first: 3, last: 5 });
        expect(parseFrameRange("7")).toEqual({ first: 7, last: 7 });
        expect(() => parseFrameRange("5..3")).toThrow(/before the first/);
        expect(() => parseFrameRange("a..b")).toThrow(/--frames/);
        const spec = parseSequence({ first: 3, last: 5, warmup: 2 });
        expect(sequenceSteps(spec)).toEqual([
            { frameIndex: 1, warm: true },
            { frameIndex: 2, warm: true },
            { frameIndex: 3, warm: false },
            { frameIndex: 4, warm: false },
            { frameIndex: 5, warm: false },
        ]);
        expect(effectiveWarmup(spec)).toBe(2);
        const clamped = parseSequence({ first: 1, last: 1, warmup: 4 });
        expect(sequenceSteps(clamped).map((s) => s.frameIndex)).toEqual([0, 1]);
        expect(effectiveWarmup(clamped)).toBe(1);
        expect(() => parseSequence({ first: 0, last: 64 })).toThrow(/at most 64/);
        expect(() => parseSequence({ first: 0, last: 1, extra: 1 })).toThrow(/unknown key/);
    });

    it("warns on black, over-exposed and NaN pictures, and stays quiet on a normal one", () => {
        const w = 8, h = 8;
        const black = pictureChecks(image(w, h, () => [0, 0, 0]), w, h);
        expect(black.blackFraction).toBe(1);
        expect(pictureWarnings("Grade.dst", black).map((x) => x.code)).toEqual(["BLACK_IMAGE"]);
        const white = pictureChecks(image(w, h, () => [1.4, 1, 1]), w, h);
        expect(pictureWarnings("Grade.dst", white, 3)[0]).toMatchObject({ code: "OVEREXPOSED_IMAGE", frame: 3, output: "Grade.dst" });
        const nan = pictureChecks(image(w, h, (i) => (i < 2 ? [Number.NaN, 0.5, 0.5] : [0.5, 0.5, 0.5])), w, h);
        expect(nan.nonFiniteFraction).toBeCloseTo(2 / 64);
        expect(pictureWarnings("Grade.dst", nan).map((x) => x.code)).toEqual(["NAN_PIXELS"]);
        const fine = pictureChecks(image(w, h, (i) => (i < 2 ? [0, 0, 0] : [0.4, 0.5, 0.6])), w, h);
        expect(pictureWarnings("Grade.dst", fine)).toEqual([]);
        // just under the degenerate fraction does not warn
        const n = Math.ceil(64 * kDegenerateFraction) - 1;
        const almost = pictureChecks(image(w, h, (i) => (i < n ? [0, 0, 0] : [0.5, 0.5, 0.5])), w, h);
        expect(pictureWarnings("x", almost)).toEqual([]);
    });

    it("lays frames out in a contact sheet (row major) and downscales a too wide grid", () => {
        const a = image(4, 2, () => [1, 0, 0]);
        const b = image(4, 2, () => [0, 1, 0]);
        const c = image(4, 2, () => [0, 0, 1]);
        const s = buildContactSheet([a, b, c], 4, 2, 2);
        expect([s.width, s.height, s.columns, s.scale]).toEqual([8, 4, 2, 1]);
        expect(Array.from(s.f32.slice(0, 3))).toEqual([1, 0, 0]);
        expect(Array.from(s.f32.slice(4 * 4, 4 * 4 + 3))).toEqual([0, 1, 0]);
        const row2 = (2 * 8 + 0) * 4;
        expect(Array.from(s.f32.slice(row2, row2 + 3))).toEqual([0, 0, 1]);
        const wide = buildContactSheet([image(1500, 2, () => [0.5, 0.5, 0.5]), image(1500, 2, () => [0.5, 0.5, 0.5])], 1500, 2, 2);
        expect(wide.scale).toBe(2);
        expect(wide.width).toBe(2 * 750);
        expect(() => buildContactSheet([], 4, 2)).toThrow();
    });
});

async function runCli(dir: string, args: string[]): Promise<{ code: number; json: Record<string, unknown> }> {
    try {
        const { stdout } = await execFileAsync(process.execPath, [kCliPath, dir, ...args], { maxBuffer: 16 * 1024 * 1024 });
        return { code: 0, json: JSON.parse(stdout) as Record<string, unknown> };
    } catch (e) {
        const err = e as { code?: number; stdout?: string };
        return { code: typeof err.code === "number" ? err.code : 1, json: err.stdout?.trim() ? (JSON.parse(err.stdout) as Record<string, unknown>) : {} };
    }
}

function makeProject(): string {
    const dir = mkdtempSync(resolve(tmpdir(), "a471-"));
    tempDirs.push(dir);
    cpSync(kSampleDir, dir, { recursive: true });
    return dir;
}

/** Stub driver: records requests, answers with one float image per frame (frame index picks the picture). */
async function stubServer(picture: (frame: number) => Float32Array) {
    const requests: Record<string, unknown>[] = [];
    const b64 = (f: Float32Array) => Buffer.from(f.buffer).toString("base64");
    const server = createServer(async (req, res) => {
        let body = "";
        for await (const c of req) body += c;
        const q = JSON.parse(body) as { frameIndex?: number; sequence?: { first: number; last: number; warmup?: number }; accumulate?: number };
        requests.push(q as Record<string, unknown>);
        const img = (f: number) => ({ "Grade.dst": { w: 4, h: 4, b64: b64(picture(f)) } });
        const out: Record<string, unknown> = { ok: true, accumulate: q.accumulate ?? 1, inspect: {}, logs: [], errors: [] };
        if (q.sequence) {
            const frames = [];
            for (let f = q.sequence.first; f <= q.sequence.last; f++) frames.push({ frameIndex: f, outputs: img(f), inspect: {} });
            out["frames"] = frames;
            out["sequence"] = { ...q.sequence, warmup: Math.min(q.sequence.warmup ?? 0, q.sequence.first) };
            out["outputs"] = frames[frames.length - 1]!.outputs;
        } else {
            out["outputs"] = img(q.frameIndex ?? 0);
        }
        res.writeHead(200, { "content-type": "application/json" }).end(JSON.stringify({ wallMs: 1, out }));
    });
    await new Promise<void>((r) => server.listen(0, "127.0.0.1", () => r()));
    const url = `http://127.0.0.1:${(server.address() as { port: number }).port}`;
    return { requests, url, close: () => new Promise<void>((r) => server.close(() => r())) };
}

describe("A471 cli run: accumulation, sequence, picture warnings", () => {
    it("sends 16 accumulated frames by default, 1 for --preview, and honours --accumulate", async () => {
        const dir = makeProject();
        const srv = await stubServer(() => image(4, 4, () => [0.4, 0.5, 0.6]));
        try {
            const def = await runCli(dir, ["run", "--driver", srv.url]);
            expect(def.json["ok"]).toBe(true);
            expect(def.json["accumulate"]).toBe(16);
            expect(def.json["sequence"]).toBeNull();
            expect(def.json["warnings"]).toEqual([]);
            const pre = await runCli(dir, ["run", "--preview", "--driver", srv.url]);
            expect(pre.json["accumulate"]).toBe(1);
            const custom = await runCli(dir, ["run", "--accumulate", "64", "--driver", srv.url]);
            expect(custom.json["accumulate"]).toBe(64);
            expect(srv.requests.map((r) => r["accumulate"])).toEqual([16, 1, 64]);
            expect(srv.requests.every((r) => r["sequence"] === undefined)).toBe(true);
            const bad = await runCli(dir, ["run", "--accumulate", "0", "--driver", srv.url]);
            expect(bad.code).toBe(2);
            expect(JSON.stringify(bad.json["errors"])).toMatch(/accumulate/);
            expect(srv.requests).toHaveLength(3);
        } finally {
            await srv.close();
        }
    });

    it("runs a sequence: one request, per-frame PNGs, a contact sheet, warm-up declared, last frame as the output", async () => {
        const dir = makeProject();
        const srv = await stubServer((f) => image(4, 4, () => [0.1 * f, 0.5, 0.5]));
        try {
            const r = await runCli(dir, ["run", "--frames", "3..5", "--warmup", "2", "--accumulate", "8", "--driver", srv.url]);
            expect(r.code).toBe(0);
            expect(r.json["ok"]).toBe(true);
            expect(srv.requests).toHaveLength(1);
            expect(srv.requests[0]).toMatchObject({ accumulate: 8, sequence: { first: 3, last: 5, warmup: 2 } });
            expect(r.json["frameIndex"]).toBe(5);
            const seq = r.json["sequence"] as { first: number; last: number; warmup: number; frames: { frameIndex: number; outputs: { path: string }[] }[]; sheets: { path: string; columns: number; frames: number[] }[] };
            expect([seq.first, seq.last, seq.warmup]).toEqual([3, 5, 2]);
            expect(seq.frames.map((f) => f.frameIndex)).toEqual([3, 4, 5]);
            expect(seq.frames.map((f) => f.outputs[0]!.path)).toEqual([
                "artifacts/r00/output_Grade.dst_f3.png",
                "artifacts/r00/output_Grade.dst_f4.png",
                "artifacts/r00/output_Grade.dst.png",
            ]);
            for (const f of seq.frames) expect(existsSync(resolve(dir, f.outputs[0]!.path))).toBe(true);
            expect(seq.sheets).toHaveLength(1);
            expect(seq.sheets[0]).toMatchObject({ path: "artifacts/r00/sheet_Grade.dst.png", columns: 3, frames: [3, 4, 5] });
            expect(existsSync(resolve(dir, seq.sheets[0]!.path))).toBe(true);
            expect((r.json["outputs"] as { path: string }[])[0]!.path).toBe("artifacts/r00/output_Grade.dst.png");
            const saved = JSON.parse(readFileSync(resolve(dir, "artifacts/r00/run.json"), "utf8")) as { sequence: unknown; accumulate: number };
            expect(saved.accumulate).toBe(8);
            expect(saved.sequence).toEqual(seq);
            expect((await runCli(dir, ["run", "--frames", "3..5", "--frame", "1", "--driver", srv.url])).code).toBe(2);
            expect((await runCli(dir, ["run", "--warmup", "2", "--driver", srv.url])).code).toBe(2);
        } finally {
            await srv.close();
        }
    });

    it("writes black, over-exposed and NaN warnings into run.json (per frame in a sequence) without failing the run", async () => {
        const dir = makeProject();
        const pictures: Record<number, Float32Array> = {
            0: image(4, 4, () => [0, 0, 0]),
            1: image(4, 4, () => [2, 2, 2]),
            2: image(4, 4, (i) => (i === 0 ? [Number.NaN, 0.5, 0.5] : [0.5, 0.5, 0.5])),
        };
        const srv = await stubServer((f) => pictures[f]!);
        try {
            const single = await runCli(dir, ["run", "--frame", "0", "--driver", srv.url]);
            expect(single.json["ok"]).toBe(true);
            expect((single.json["warnings"] as { code: string }[]).map((w) => w.code)).toEqual(["BLACK_IMAGE"]);
            const seq = await runCli(dir, ["run", "--frames", "0..2", "--driver", srv.url]);
            expect(seq.json["ok"]).toBe(true);
            const warnings = seq.json["warnings"] as { code: string; frame: number }[];
            expect(warnings.map((w) => [w.frame, w.code])).toEqual([[0, "BLACK_IMAGE"], [1, "OVEREXPOSED_IMAGE"], [2, "NAN_PIXELS"]]);
            const saved = JSON.parse(readFileSync(resolve(dir, "artifacts/r01/run.json"), "utf8")) as { warnings: unknown[] };
            expect(saved.warnings).toHaveLength(3);
        } finally {
            await srv.close();
        }
    });
});

describe("A471 scoring side: 512 frames, convergence pair", () => {
    const view = { origin: [0, 1, 4], target: [0, 0, 0], up: [0, 1, 0], fovY: 40 };
    const bundleJson = { schema: "v2r-d146-scoring/1", scorer: "effect-score/3", views: [view] };

    it("defaults scoring accumulate to 512, takes it from scoring.json and the option, and rejects bad counts", () => {
        expect(parseScoringBundle(bundleJson).accumulate).toBe(512);
        expect(parseScoringBundle({ ...bundleJson, accumulate: 128 }).accumulate).toBe(128);
        expect(() => parseScoringBundle({ ...bundleJson, accumulate: 0 })).toThrow(/accumulate/);
    });

    it("sends the accumulation count with every scoring render and renders the 512/2048 convergence pair on request", async () => {
        const root = mkdtempSync(resolve(tmpdir(), "a471-score-"));
        tempDirs.push(root);
        const project = resolve(root, "item");
        cpSync(kSampleDir, project, { recursive: true });
        const snapDir = resolve(project, "artifacts/r00/src");
        mkdirSync(snapDir, { recursive: true });
        const graphSrc = readFileSync(resolve(project, "graph.ts"), "utf8");
        writeFileSync(resolve(snapDir, "graph.ts"), graphSrc, "utf8");
        writeFileSync(
            resolve(project, "artifacts/r00/run.json"),
            JSON.stringify({ ok: true, compliant: true, runnable: true, round: "r00", snapshotDir: "artifacts/r00/src" }),
        );
        writeFileSync(
            resolve(project, "artifacts/submission.json"),
            JSON.stringify({ schema: "v2r-submission/1", round: "r00", compliant: true, runnable: true, snapshotDir: "artifacts/r00/src" }),
        );
        const bundle = resolve(root, "item.scoring");
        for (const p of ["start", "answer"]) {
            mkdirSync(resolve(bundle, p), { recursive: true });
            writeFileSync(resolve(bundle, p, "graph.ts"), `// ${p}\nexport const buildGraph = () => null;\n`);
        }
        writeFileSync(resolve(bundle, "scoring.json"), JSON.stringify({ ...bundleJson, accumulate: 256 }));
        const requests: Record<string, unknown>[] = [];
        const fetchFn = (async (_u: string, init: { body: string }) => {
            const q = JSON.parse(init.body) as Record<string, unknown>;
            requests.push(q);
            const f = new Float32Array(4 * 4 * 4).fill(0.5);
            return {
                ok: true,
                status: 200,
                text: async () => JSON.stringify({ out: { ok: true, errors: [], outputs: { "Grade.dst": { w: 4, h: 4, b64: Buffer.from(f.buffer).toString("base64") } } } }),
            };
        }) as unknown as typeof fetch;
        const plain = await renderScoringSet({ projectDir: project, bundleDir: bundle, outDir: resolve(root, "o1"), fetchFn });
        expect(plain.accumulate).toBe(256);
        expect(plain.convergence).toBeUndefined();
        expect(new Set(requests.map((r) => r["accumulate"]))).toEqual(new Set([256]));
        requests.length = 0;
        const conv = await renderScoringSet({ projectDir: project, bundleDir: bundle, outDir: resolve(root, "o2"), accumulate: 64, convergence: true, fetchFn });
        expect(conv.accumulate).toBe(64);
        expect(conv.convergence).toMatchObject({ view: 0, low: { accumulate: 512, path: "convergence/answer_512.png" }, high: { accumulate: 2048, path: "convergence/answer_2048.png" } });
        expect(existsSync(resolve(root, "o2", "convergence/answer_2048.png"))).toBe(true);
        expect(requests.map((r) => r["accumulate"]).slice(-2)).toEqual([512, 2048]);
        expect(JSON.parse(readFileSync(resolve(root, "o2", "renders.json"), "utf8")).accumulate).toBe(64);
    });
});
