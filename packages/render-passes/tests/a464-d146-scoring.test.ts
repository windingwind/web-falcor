import { createHash } from "node:crypto";
import { cpSync, existsSync, mkdirSync, mkdtempSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { resolve } from "node:path";
import { afterEach, describe, expect, it } from "vitest";
import {
    kD146TaskText,
    parseHeldOutView,
    parseScoringBundle,
    renderScoringSet,
    resolveSubmittedSnapshot,
} from "../../../v2r/project/index.js";

const kSampleDir = resolve(process.cwd(), "../../v2r/examples/d146-sample-project");
const dirs: string[] = [];
afterEach(() => {
    for (const d of dirs.splice(0)) rmSync(d, { recursive: true, force: true });
});

const view = { origin: [0, 1, 4], target: [0, 0, 0], up: [0, 1, 0], fovY: 40 };
const bundleJson = { schema: "v2r-d146-scoring/1", scorer: "effect-score/3", views: [view, { ...view, origin: [3, 1, 3] }] };

function writeRound(project: string, round: string, graphContent: string, opts: { ok?: boolean; compliant?: boolean; runnable?: boolean; submit?: boolean } = {}): string {
    const ok = opts.ok ?? true;
    const compliant = opts.compliant ?? true;
    const runnable = opts.runnable ?? true;
    const snap = resolve(project, "artifacts", round, "src");
    mkdirSync(snap, { recursive: true });
    writeFileSync(resolve(snap, "graph.ts"), graphContent, "utf8");
    const hash = createHash("sha256").update(graphContent, "utf8").digest("hex");
    const srcHashes = { "graph.ts": hash };
    writeFileSync(
        resolve(project, "artifacts", round, "run.json"),
        JSON.stringify({ ok, compliant, runnable, round, snapshotDir: `artifacts/${round}/src`, srcHashes }),
        "utf8",
    );
    if (opts.submit) {
        writeFileSync(
            resolve(project, "artifacts", "submission.json"),
            JSON.stringify({ schema: "v2r-submission/1", round, compliant, runnable, snapshotDir: `artifacts/${round}/src`, srcHashes }),
            "utf8",
        );
    }
    return snap;
}

function makeItem(opts: { base?: boolean; withSubmission?: boolean } = {}): { project: string; bundle: string; out: string; submittedDir: string } {
    const root = mkdtempSync(resolve(tmpdir(), "a464-"));
    dirs.push(root);
    const project = resolve(root, "item");
    cpSync(kSampleDir, project, { recursive: true });
    const bundle = resolve(root, "item.scoring");
    for (const p of ["start", "answer", ...(opts.base ? ["base"] : [])]) {
        mkdirSync(resolve(bundle, p), { recursive: true });
        writeFileSync(resolve(bundle, p, "graph.ts"), `// ${p}\nexport const buildGraph = () => null;\n`);
    }
    writeFileSync(resolve(bundle, "scoring.json"), JSON.stringify(bundleJson));
    const submittedDir = opts.withSubmission === false
        ? resolve(project, "artifacts", "r00", "src")
        : writeRound(project, "r00", readFileSync(resolve(project, "graph.ts"), "utf8"), { submit: true });
    return { project, bundle, out: resolve(root, "out"), submittedDir };
}

/** Stub driver: one float RGBA image per request; records requests. */
function stubDriver(opts: { nan?: (req: Record<string, unknown>) => boolean; fail?: (req: Record<string, unknown>) => boolean } = {}) {
    const requests: Record<string, unknown>[] = [];
    const fetchFn = (async (_url: string, init: { body: string }) => {
        const req = JSON.parse(init.body) as Record<string, unknown>;
        requests.push(req);
        if (opts.fail?.(req)) {
            return new Response(JSON.stringify({ out: { ok: false, errors: ["build failed: Cannot find name 'X'"] } }), { status: 200 });
        }
        const w = req["width"] as number;
        const h = req["height"] as number;
        const f32 = new Float32Array(w * h * 4).fill(0.5);
        if (opts.nan?.(req)) f32[6] = Number.NaN;
        const b64 = Buffer.from(f32.buffer).toString("base64");
        const out = { ok: true, outputs: { [(req["outputs"] as string[])[0]!]: { b64, w, h } } };
        return new Response(JSON.stringify({ out }), { status: 200 });
    }) as unknown as typeof fetch;
    return { requests, fetchFn };
}

describe("A464 D146 scoring contract", () => {
    it("parses a scoring bundle and rejects malformed ones", () => {
        const b = parseScoringBundle(bundleJson);
        expect(b.views).toHaveLength(2);
        expect(b.startValidMax).toBe(0.9);
        expect(() => parseScoringBundle({ ...bundleJson, scorer: "effect-score/2" })).toThrow(/scorer/);
        expect(() => parseScoringBundle({ ...bundleJson, views: [] })).toThrow(/views/);
        expect(() => parseScoringBundle({ ...bundleJson, extra: 1 })).toThrow(/unknown/);
        expect(() => parseHeldOutView({ ...view, up: [0, 0, 1], origin: [0, 0, 4], target: [0, 0, 0] }, "v")).toThrow(/collinear/);
        expect(() => parseHeldOutView({ ...view, fovY: 200 }, "v")).toThrow(/fovY/);
    });

    it("states the transfer wording in the task text", () => {
        expect(kD146TaskText).toMatch(/Transfer the effect/);
        expect(kD146TaskText).toMatch(/Keep the camera, the geometry and the scene inputs unchanged/);
        expect(kD146TaskText).not.toMatch(/Recover/);
    });

    it("binds the submitted round from submission.json, rejects missing submission, and verifies hashes", () => {
        const { project } = makeItem({ withSubmission: false });
        expect(() => resolveSubmittedSnapshot(project)).toThrow(/No submission found/);
        writeRound(project, "r00", "// r00\n", { submit: true });
        // A newer non-compliant round must NOT override submission.json.
        writeRound(project, "r01", "// r01 bad\n", { ok: false, compliant: false, runnable: false });
        mkdirSync(resolve(project, "artifacts", "r02"), { recursive: true });
        expect(resolveSubmittedSnapshot(project)).toMatchObject({ source: "snapshot", round: "r00" });
        expect(resolveSubmittedSnapshot(project, 0)).toMatchObject({ round: "r00" });
        expect(() => resolveSubmittedSnapshot(project, "r01")).toThrow(/not eligible/);
        expect(() => resolveSubmittedSnapshot(project, "r02")).toThrow(/no snapshot/);
        // Tampering with snapshot graph.ts fails hash verification.
        writeFileSync(resolve(project, "artifacts", "r00", "src", "graph.ts"), "// tampered\n", "utf8");
        expect(() => resolveSubmittedSnapshot(project)).toThrow(/hash verification/);
    });

    it("renders answer, answer replay, start and the submitted snapshot on every held-out view", async () => {
        const { project, bundle, out } = makeItem();
        const { requests, fetchFn } = stubDriver();
        const m = await renderScoringSet({ projectDir: project, bundleDir: bundle, outDir: out, fetchFn });
        expect(Object.keys(m.programs)).toEqual(["answer", "answer_replay", "start", "submitted"]);
        expect(requests).toHaveLength(4 * 2);
        // every request carries a held-out view and the item scene by absolute path (the program dir is not the project)
        for (const r of requests) {
            expect(r["view"]).toBeDefined();
            expect(String(r["scene"])).toBe(resolve(project, "scene/studio_box.scene.js"));
        }
        expect(requests.map((r) => (r["view"] as { origin: number[] }).origin[0])).toEqual([0, 3, 0, 3, 0, 3, 0, 3]);
        expect(m.programs.submitted!.runnable).toBe(true);
        expect(m.snapshot).toEqual({ source: "snapshot", round: "r00" });
        expect(m.programs.answer!.sha256).toBe(m.programs.answer_replay!.sha256);
        expect(existsSync(resolve(out, "answer/v1_f0.png"))).toBe(true);
        expect(JSON.parse(readFileSync(resolve(out, "renders.json"), "utf8")).schema).toBe("v2r-d146-renders/1");
    });

    it("uses the base program when the bundle has one, and counts NaN pixels of the submission", async () => {
        const { project, bundle, out, submittedDir } = makeItem({ base: true });
        const { fetchFn } = stubDriver({ nan: (req) => req["projectDir"] === submittedDir });
        const m = await renderScoringSet({ projectDir: project, bundleDir: bundle, outDir: out, fetchFn });
        expect(m.programs.base).toBeDefined();
        expect(m.programs.submitted!.images.every((i) => i.nonFinite === 1)).toBe(true);
    });

    it("marks a submission that fails to build as not runnable and keeps the error text", async () => {
        const { project, bundle, out, submittedDir } = makeItem();
        const { fetchFn } = stubDriver({ fail: (req) => req["projectDir"] === submittedDir });
        const m = await renderScoringSet({ projectDir: project, bundleDir: bundle, outDir: out, fetchFn });
        expect(m.programs.submitted!.runnable).toBe(false);
        expect(m.programs.submitted!.errors[0]).toMatch(/build failed/);
        expect(m.programs.answer!.runnable).toBe(true);
    });
});
