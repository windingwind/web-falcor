/**
 * A464: scoring contract for D146 items (`v2r-d146-scoring/1`).
 *
 * What is scored: the SUBMITTED SNAPSHOT (graph.ts + passes/ of one round) is rendered on the item scene
 * from held-out views and compared with the ANSWER program rendered the same way. The agent never sees the
 * views, the answer or the base program. They live in a scoring bundle next to the item, never inside the
 * project directory the agent works in, and are read only here, after the run (the way a Harbor verifier's
 * `tests/` are mounted only once the agent has finished).
 *
 *   <item>.scoring/
 *     scoring.json   schema, scorer version, held-out views, frames, accumulate (graph executions per frame, default 512)
 *     start/         graph.ts (+ passes/) the agent was given
 *     base/          optional: the pipeline without the effect (the "missing effect" control); default = start
 *     answer/        graph.ts (+ passes/) of the answer program
 *
 * This module only renders. Distances and the normalisation (`effect-score/3`, start-score >= 0.9 dropped) are
 * computed by `score_d146.py` from the pinned scorer, so there is one implementation of the maths.
 */
import { createHash } from "node:crypto";
import { existsSync, mkdirSync, readFileSync, readdirSync, statSync, writeFileSync } from "node:fs";
import { resolve } from "node:path";
import { encodeRgbaFloatToPng } from "./png.js";
import { parseHeldOutView, type HeldOutView } from "./held-out-view.js";
import { parseProjectManifest, type ProjectManifest } from "./schema.js";
import { verifySnapshotHashes } from "./artifacts.mjs";
import { kScoreAccumulate, kScoreRetryAccumulate, parseAccumulate } from "./render-protocol.mjs";

export const kScoringSchemaVersion = "v2r-d146-scoring/1" as const;
export const kRendersSchemaVersion = "v2r-d146-renders/1" as const;
export const kScorerVersion = "effect-score/3" as const;
/** Items whose unchanged start program already scores this high are dropped (effect-score/3 validity rule D22). */
export const kStartValidMax = 0.9;

/**
 * Task text of a D146 item. It replaces the old "Recover the render program" wording: several different
 * programs are correct, and the score compares renders on views the agent does not see.
 */
export const kD146TaskText =
    "Transfer the effect shown in the reference to this scene. Keep the camera, the geometry and the scene " +
    "inputs unchanged. Edit only what the project allows, run it to look at your result, and submit the round " +
    "you want scored.";

export type ScoringProgram = "answer" | "answer_replay" | "start" | "base" | "submitted";

export interface ScoringBundle {
    readonly schema: typeof kScoringSchemaVersion;
    readonly scorer: typeof kScorerVersion;
    readonly views: readonly HeldOutView[];
    /** Frames rendered per view; default: the first frame of the project manifest. */
    readonly frames: readonly number[] | null;
    /** A471: graph executions per scored frame (the old protocol: 512, or 2048 when 512 has not converged). */
    readonly accumulate: number;
    readonly startValidMax: number;
}

export function parseScoringBundle(raw: unknown): ScoringBundle {
    if (typeof raw !== "object" || raw === null || Array.isArray(raw)) throw new Error("scoring.json must be a JSON object");
    const o = raw as Record<string, unknown>;
    const known = new Set(["schema", "scorer", "views", "frames", "accumulate", "startValidMax"]);
    const unknown = Object.keys(o).filter((k) => !known.has(k));
    if (unknown.length > 0) throw new Error(`scoring.json: unknown key(s) ${unknown.join(", ")}`);
    if (o["schema"] !== kScoringSchemaVersion) throw new Error(`scoring.json: schema must be '${kScoringSchemaVersion}'`);
    if (o["scorer"] !== kScorerVersion) throw new Error(`scoring.json: scorer must be '${kScorerVersion}'`);
    if (!Array.isArray(o["views"]) || o["views"].length === 0) throw new Error("scoring.json: views must be a non-empty array");
    const views = o["views"].map((v, i) => parseHeldOutView(v, `views[${i}]`));
    let frames: number[] | null = null;
    if (o["frames"] !== undefined) {
        if (!Array.isArray(o["frames"]) || o["frames"].length === 0 || o["frames"].some((f) => !Number.isInteger(f) || f < 0)) {
            throw new Error("scoring.json: frames must be a non-empty array of non-negative integers");
        }
        frames = [...(o["frames"] as number[])];
    }
    const startValidMax = o["startValidMax"] === undefined ? kStartValidMax : o["startValidMax"];
    if (typeof startValidMax !== "number" || !(startValidMax > 0 && startValidMax <= 1)) {
        throw new Error("scoring.json: startValidMax must be a number in (0, 1]");
    }
    const accumulate = parseAccumulate(o["accumulate"], kScoreAccumulate, "scoring.json: accumulate");
    return { schema: kScoringSchemaVersion, scorer: kScorerVersion, views, frames, accumulate, startValidMax };
}

export interface ProgramDir {
    /** Directory holding graph.ts and optionally passes/. */
    readonly dir: string;
    /** Relative pass module files (`passes/X.ts`). */
    readonly passes: readonly string[];
    /** sha256 over the sorted relative paths and bytes of graph.ts and passes/. */
    readonly sha256: string;
}

export function readProgramDir(dir: string): ProgramDir {
    const root = resolve(dir);
    if (!existsSync(resolve(root, "graph.ts"))) throw new Error(`program dir '${dir}' has no graph.ts`);
    const files = ["graph.ts"];
    const passDir = resolve(root, "passes");
    if (existsSync(passDir)) {
        for (const f of readdirSync(passDir).sort()) {
            if (statSync(resolve(passDir, f)).isFile()) files.push(`passes/${f}`);
        }
    }
    const h = createHash("sha256");
    for (const f of files) {
        h.update(`${f}\0`);
        h.update(readFileSync(resolve(root, f)));
        h.update("\0");
    }
    return { dir: root, passes: files.filter((f) => f.endsWith(".ts") && f.startsWith("passes/")), sha256: h.digest("hex") };
}

export interface SubmittedSnapshot {
    readonly program: ProgramDir;
    /** Immutable submitted snapshot under `artifacts/rNN/src/`. */
    readonly source: "snapshot";
    readonly round: string;
}

/**
 * Resolves the submitted snapshot to score from `artifacts/submission.json` (or an explicit `round`),
 * verifying `run.json` eligibility (`ok`, `compliant`, `runnable`) and `srcHashes` integrity.
 */
export function resolveSubmittedSnapshot(projectDir: string, round?: string | number): SubmittedSnapshot {
    const root = resolve(projectDir);
    const artifacts = resolve(root, "artifacts");
    let name: string;
    let expectedHashes: Record<string, string> | null = null;

    if (round !== undefined) {
        name = typeof round === "number" ? `r${String(round).padStart(2, "0")}` : round;
        if (!/^r\d+$/.test(name)) throw new Error(`round must look like r03, got '${name}'`);
    } else {
        const subPath = resolve(artifacts, "submission.json");
        if (!existsSync(subPath)) {
            throw new Error(`No submission found at '${subPath}'. Call submit before scoring.`);
        }
        let sub: Record<string, unknown>;
        try {
            sub = JSON.parse(readFileSync(subPath, "utf8")) as Record<string, unknown>;
        } catch (e) {
            throw new Error(`Failed to parse '${subPath}': ${String(e)}`);
        }
        if (typeof sub["round"] !== "string" || !/^r\d+$/.test(sub["round"])) {
            throw new Error(`submission.json has invalid round '${String(sub["round"])}'; expected 'rNN'.`);
        }
        if (sub["compliant"] !== true || sub["runnable"] !== true) {
            throw new Error(`submission.json round '${sub["round"]}' is not compliant and runnable.`);
        }
        name = sub["round"];
        if (sub["srcHashes"] && typeof sub["srcHashes"] === "object" && !Array.isArray(sub["srcHashes"])) {
            expectedHashes = sub["srcHashes"] as Record<string, string>;
        }
    }

    const runJsonPath = resolve(artifacts, name, "run.json");
    if (existsSync(runJsonPath)) {
        const runData = JSON.parse(readFileSync(runJsonPath, "utf8")) as Record<string, unknown>;
        if (runData["ok"] !== true || runData["compliant"] !== true || runData["runnable"] !== true) {
            throw new Error(`round '${name}' is not eligible for scoring (ok=${runData["ok"] === true}, compliant=${runData["compliant"] === true}, runnable=${runData["runnable"] === true}).`);
        }
        if (!expectedHashes && runData["srcHashes"] && typeof runData["srcHashes"] === "object" && !Array.isArray(runData["srcHashes"])) {
            expectedHashes = runData["srcHashes"] as Record<string, string>;
        }
    }

    const snapDir = resolve(artifacts, name, "src");
    if (!existsSync(resolve(snapDir, "graph.ts"))) {
        throw new Error(`round ${name} has no snapshot (artifacts/${name}/src/graph.ts)`);
    }
    if (expectedHashes) {
        const hashErrors = verifySnapshotHashes(snapDir, expectedHashes);
        if (hashErrors.length > 0) {
            throw new Error(`round ${name} snapshot failed hash verification: ${hashErrors.join("; ")}`);
        }
    }
    return { program: readProgramDir(snapDir), source: "snapshot", round: name };
}

export interface RenderedImage {
    readonly view: number;
    readonly frame: number;
    /** Path relative to the output directory. */
    readonly path: string;
    readonly nonFinite: number;
}

export interface RenderedProgram {
    readonly runnable: boolean;
    readonly sha256: string;
    readonly images: readonly RenderedImage[];
    readonly errors: readonly string[];
}

export interface RendersManifest {
    readonly schema: typeof kRendersSchemaVersion;
    readonly scorer: typeof kScorerVersion;
    readonly projectId: string;
    readonly width: number;
    readonly height: number;
    readonly output: string;
    readonly views: number;
    readonly frames: readonly number[];
    /** A471: graph executions per scored frame. */
    readonly accumulate: number;
    /** A471: the answer on the first view at both accumulation counts (the old convergence rule), when asked for. */
    readonly convergence?: { readonly view: number; readonly frame: number; readonly low: ConvergenceImage; readonly high: ConvergenceImage };
    readonly startValidMax: number;
    readonly snapshot: { readonly source: "snapshot"; readonly round: string };
    readonly bundleSha256: string;
    readonly programs: Readonly<Partial<Record<ScoringProgram, RenderedProgram>>>;
}

export interface ConvergenceImage {
    readonly accumulate: number;
    readonly path: string;
}

export interface RenderScoringOptions {
    /** Overrides scoring.json `accumulate`. */
    readonly accumulate?: number;
    /** Also render the answer's first view at 512 and 2048 accumulated frames (`score_d146.py` then recommends the count). */
    readonly convergence?: boolean;
    readonly projectDir: string;
    readonly bundleDir: string;
    readonly outDir: string;
    readonly driverUrl?: string;
    readonly round?: string | number;
    /** Injected in tests. */
    readonly fetchFn?: typeof fetch;
}

interface DriverImage {
    readonly b64?: string;
    readonly w: number;
    readonly h: number;
}

function sha256File(path: string): string {
    return createHash("sha256").update(readFileSync(path)).digest("hex");
}

/** Renders answer (twice, for the replay control), start, base and the submitted snapshot on every held-out view. */
export async function renderScoringSet(opts: RenderScoringOptions): Promise<RendersManifest> {
    const projectDir = resolve(opts.projectDir);
    const bundleDir = resolve(opts.bundleDir);
    const outDir = resolve(opts.outDir);
    const driverUrl = opts.driverUrl ?? "http://127.0.0.1:8765";
    const doFetch = opts.fetchFn ?? fetch;

    const manifest: ProjectManifest = parseProjectManifest(JSON.parse(readFileSync(resolve(projectDir, "project.json"), "utf8")));
    const bundlePath = resolve(bundleDir, "scoring.json");
    const bundle = parseScoringBundle(JSON.parse(readFileSync(bundlePath, "utf8")));
    const frames = bundle.frames ?? [manifest.frames[0] ?? 0];
    const output = manifest.outputs[0]!;
    const scenePath = resolve(projectDir, manifest.scene);

    const answer = readProgramDir(resolve(bundleDir, "answer"));
    const start = readProgramDir(resolve(bundleDir, "start"));
    const base = existsSync(resolve(bundleDir, "base", "graph.ts")) ? readProgramDir(resolve(bundleDir, "base")) : null;
    const snap = resolveSubmittedSnapshot(projectDir, opts.round);

    const plan: [ScoringProgram, ProgramDir][] = [
        ["answer", answer],
        ["answer_replay", answer],
        ["start", start],
        ...(base ? ([["base", base]] as [ScoringProgram, ProgramDir][]) : []),
        ["submitted", snap.program],
    ];

    const accumulate = parseAccumulate(opts.accumulate, bundle.accumulate, "accumulate");
    type RunBody = { out?: { ok?: boolean; errors?: string[]; outputs?: Record<string, DriverImage> }; error?: string };
    /** One driver render of `prog` on a view and frame: the finite-checked float image, or an error text. */
    const renderOne = async (prog: ProgramDir, view: HeldOutView, frame: number, count: number): Promise<{ f32: Float32Array; w: number; h: number } | { error: string }> => {
        let body: RunBody = {};
        try {
            const resp = await doFetch(`${driverUrl}/project/run`, {
                method: "POST",
                headers: { "content-type": "application/json" },
                body: JSON.stringify({
                    projectDir: prog.dir,
                    scene: scenePath,
                    graph: "graph.ts",
                    passes: prog.passes,
                    width: manifest.width,
                    height: manifest.height,
                    frameIndex: frame,
                    frameRate: manifest.frameRate,
                    outputs: [output],
                    view,
                    accumulate: count,
                }),
            });
            const text = await resp.text();
            body = text ? JSON.parse(text) : {};
            if (!resp.ok && !body.error) body.error = `driver HTTP ${resp.status}: ${text.slice(0, 500)}`;
        } catch (e) {
            body = { error: String(e instanceof Error ? e.message : e) };
        }
        const out = body.out ?? {};
        const img = out.outputs?.[output];
        if (body.error || out.ok === false || !img?.b64) {
            return { error: body.error ?? (out.errors ?? ["no image"]).join("; ").slice(0, 2000) };
        }
        const raw = Buffer.from(img.b64, "base64");
        return { f32: new Float32Array(raw.buffer.slice(raw.byteOffset, raw.byteOffset + raw.byteLength)), w: img.w, h: img.h };
    };

    mkdirSync(outDir, { recursive: true });
    const programs: Partial<Record<ScoringProgram, RenderedProgram>> = {};
    for (const [name, prog] of plan) {
        const images: RenderedImage[] = [];
        const errors: string[] = [];
        for (let v = 0; v < bundle.views.length; v++) {
            for (const frame of frames) {
                const r = await renderOne(prog, bundle.views[v]!, frame, accumulate);
                if ("error" in r) {
                    errors.push(`view ${v} frame ${frame}: ${r.error}`);
                    continue;
                }
                let nonFinite = 0;
                for (let i = 0; i < r.f32.length; i++) if (!Number.isFinite(r.f32[i]!)) nonFinite++;
                const rel = `${name}/v${v}_f${frame}.png`;
                mkdirSync(resolve(outDir, name), { recursive: true });
                writeFileSync(resolve(outDir, rel), encodeRgbaFloatToPng(r.f32, r.w, r.h));
                images.push({ view: v, frame, path: rel, nonFinite });
            }
        }
        programs[name] = { runnable: errors.length === 0, sha256: prog.sha256, images, errors };
    }

    let convergence: RendersManifest["convergence"];
    if (opts.convergence) {
        const frame = frames[0]!;
        const pair: ConvergenceImage[] = [];
        for (const count of [kScoreAccumulate, kScoreRetryAccumulate]) {
            const r = await renderOne(answer, bundle.views[0]!, frame, count);
            if ("error" in r) throw new Error(`convergence render at ${count} frames failed: ${r.error}`);
            const rel = `convergence/answer_${count}.png`;
            mkdirSync(resolve(outDir, "convergence"), { recursive: true });
            writeFileSync(resolve(outDir, rel), encodeRgbaFloatToPng(r.f32, r.w, r.h));
            pair.push({ accumulate: count, path: rel });
        }
        convergence = { view: 0, frame, low: pair[0]!, high: pair[1]! };
    }

    const result: RendersManifest = {
        schema: kRendersSchemaVersion,
        scorer: kScorerVersion,
        projectId: manifest.id,
        width: manifest.width,
        height: manifest.height,
        output,
        views: bundle.views.length,
        frames,
        accumulate,
        ...(convergence ? { convergence } : {}),
        startValidMax: bundle.startValidMax,
        snapshot: { source: snap.source, round: snap.round },
        bundleSha256: sha256File(bundlePath),
        programs,
    };
    writeFileSync(resolve(outDir, "renders.json"), `${JSON.stringify(result, null, 2)}\n`, "utf8");
    return result;
}
