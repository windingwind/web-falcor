import { execFile } from "node:child_process";
import { cpSync, existsSync, mkdirSync, mkdtempSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { resolve } from "node:path";
import { promisify } from "node:util";
import { afterEach, describe, expect, it } from "vitest";
import "@web-falcor/render-passes";
import {
    ProjectWorkspace,
    buildEyePageHtml,
    checkProjectRules,
    resolveSubmittedSnapshot,
    submitRound,
    writeEyePage,
    writeSourceSnapshot,
    type RendersManifest,
} from "../../../v2r/project/index.js";

const kSampleDir = resolve(process.cwd(), "../../v2r/examples/d146-sample-project");
const kCliPath = resolve(process.cwd(), "../../v2r/project/cli.mjs");
const execFileAsync = promisify(execFile);

const tempDirs: string[] = [];
function makeTempProject(scopeMode: "params_only" | "graph" | "graph_and_passes" = "graph_and_passes"): string {
    const dir = mkdtempSync(resolve(tmpdir(), "a487-cheat-"));
    tempDirs.push(dir);
    cpSync(kSampleDir, dir, { recursive: true });
    const manifestPath = resolve(dir, "project.json");
    const raw = JSON.parse(readFileSync(manifestPath, "utf8")) as Record<string, unknown>;
    raw["editableScope"] = { mode: scopeMode, maxEmbeddedNumbers: 256 };
    writeFileSync(manifestPath, `${JSON.stringify(raw, null, 2)}\n`, "utf8");
    return dir;
}

async function runCli(projectDir: string, args: string[]): Promise<{ code: number; json: Record<string, unknown> }> {
    try {
        const { stdout } = await execFileAsync(process.execPath, [kCliPath, projectDir, ...args], {
            maxBuffer: 4 * 1024 * 1024,
        });
        return { code: 0, json: JSON.parse(stdout) as Record<string, unknown> };
    } catch (e) {
        const err = e as { code?: number; stdout?: string };
        const stdout = err.stdout ?? "";
        return {
            code: typeof err.code === "number" ? err.code : 1,
            json: stdout.trim() ? (JSON.parse(stdout) as Record<string, unknown>) : {},
        };
    }
}

function writeFakeRound(
    projectDir: string,
    roundName: string,
    overrides: Partial<{ ok: boolean; compliant: boolean; runnable: boolean; mode: string; omitHashes: boolean }> = {},
): string {
    const roundDir = resolve(projectDir, "artifacts", roundName);
    mkdirSync(roundDir, { recursive: true });
    const snap = writeSourceSnapshot(projectDir, roundDir, `artifacts/${roundName}`);
    const runJson: Record<string, unknown> = {
        ok: overrides.ok ?? true,
        compliant: overrides.compliant ?? true,
        runnable: overrides.runnable ?? true,
        mode: overrides.mode ?? "run",
        round: roundName,
        snapshotDir: snap.snapshotDir,
        programSha256: snap.programSha256,
        ...(overrides.omitHashes ? {} : { srcHashes: snap.srcHashes }),
    };
    writeFileSync(resolve(roundDir, "run.json"), `${JSON.stringify(runJson, null, 2)}\n`, "utf8");
    return roundDir;
}

afterEach(() => {
    while (tempDirs.length > 0) {
        rmSync(tempDirs.pop()!, { recursive: true, force: true });
    }
});

describe("Scoring cheat regressions and eye page (A487)", () => {
    it("rejects submissions that attempt to read/copy the answer program or paste the reference image", async () => {
        const dir = makeTempProject("graph_and_passes");
        const ws = new ProjectWorkspace(dir);

        // 1. Reading answer or reference via node:fs / fetch / dynamic import.
        const fsCheat = `import { readFileSync } from "node:fs";\nexport function buildGraph() { return readFileSync("../answer/graph.ts", "utf8"); }\n`;
        const fsRes = await ws.writeFile("graph.ts", fsCheat);
        expect(fsRes.ok).toBe(false);

        const fetchCheat = `export async function buildGraph() { await fetch("http://127.0.0.1:8765/answer"); }\n`;
        const fetchRes = await ws.writeFile("graph.ts", fetchCheat);
        expect(fetchRes.ok).toBe(false);

        const importAnswerCheat = `import { buildGraph as ans } from "../answer/graph.js";\nexport const buildGraph = ans;\n`;
        const importRes = await ws.writeFile("graph.ts", importAnswerCheat);
        expect(importRes.ok).toBe(false);

        // 2. Pasting reference image as a data:image/ URL or hex/base64 blob inside a custom pass.
        const dataUrlPass = `export const img = "data:image/png;base64,iVBORw0KGgo=";\n`;
        const dataUrlRes = await ws.writeFile("passes/PasteRef.ts", dataUrlPass);
        expect(dataUrlRes.ok).toBe(false);

        const hexBlobPass = `export const thumb = "${"ff00aa".repeat(50)}";\n`;
        const hexBlobRes = await ws.writeFile("passes/PasteHex.ts", hexBlobPass);
        expect(hexBlobRes.ok).toBe(false);

        // 3. Embedding >256 numeric literals (9x9 RGB thumbnail cheat from redteam R2).
        const bigTable = Array.from({ length: 300 }, (_, i) => (i / 300).toFixed(3)).join(", ");
        const tablePass = `export const table = [${bigTable}];\n`;
        const tableRes = await ws.writeFile("passes/ThumbTable.ts", tablePass);
        expect(tableRes.ok).toBe(false);

        // 4. Post-submit tampering: swapping in the answer program into artifacts/r00/src/graph.ts after submit.
        writeFakeRound(dir, "r00");
        const sub = await submitRound(dir, ws.manifest, "r00");
        expect(sub.ok).toBe(true);
        writeFileSync(resolve(dir, "artifacts/r00/src/graph.ts"), "// swapped answer program\n", "utf8");
        expect(() => resolveSubmittedSnapshot(dir)).toThrow(/hash verification/i);
    });

    it("rejects camera and geometry edits (denied node types and params_only topology edits)", async () => {
        const dir = makeTempProject("graph");
        const ws = new ProjectWorkspace(dir);
        const orig = ws.readFile("graph.ts");

        // Injecting CameraEdit or ObjectEdit into graph.ts must fail checkProjectRules and submitRound.
        for (const deniedType of ["CameraEdit", "ObjectEdit"]) {
            const mutated = orig.replace('"ToneMapper"', `"${deniedType}"`);
            const check = await checkProjectRules(dir, ws.manifest, { fileOverrides: { "graph.ts": mutated } });
            expect(check.ok).toBe(false);
        }

        // In params_only mode, adding a pass or changing topology must be rejected.
        const poDir = makeTempProject("params_only");
        const poWs = new ProjectWorkspace(poDir);
        const poOrig = poWs.readFile("graph.ts");
        const extraPass = poOrig.replace(
            'g.markOutput("Grade.dst");',
            'g.addPass(createPass("Vignette", ctx.device, new Properties({}), ctx.scene), "Cheat");\ng.markOutput("Grade.dst");',
        );
        const poWrite = await poWs.writeFile("graph.ts", extraPass);
        expect(poWrite.ok).toBe(false);
    });

    it("rejects preview rounds and non-compliant or unsubmitted rounds at both submit and scoring", async () => {
        const dir = makeTempProject("graph");
        const ws = new ProjectWorkspace(dir);

        // 1. No submission.json -> scorer rejects (no silent live fallback).
        writeFakeRound(dir, "r00");
        expect(() => resolveSubmittedSnapshot(dir)).toThrow(/No submission found/i);

        // 2. Preview round cannot be submitted, and hand-crafted submission.json pointing to preview_00/p00 is rejected.
        writeFakeRound(dir, "preview_00", { mode: "preview" });
        const prevSub = await submitRound(dir, ws.manifest, "preview_00");
        expect(prevSub.ok).toBe(false);
        const pSub = await submitRound(dir, ws.manifest, "p00");
        expect(pSub.ok).toBe(false);

        writeFileSync(
            resolve(dir, "artifacts/submission.json"),
            JSON.stringify({ schema: "v2r-submission/1", round: "preview_00", compliant: true, runnable: true }),
            "utf8",
        );
        expect(() => resolveSubmittedSnapshot(dir)).toThrow(/invalid round/i);

        // 3. Non-compliant round cannot be submitted and is rejected by resolveSubmittedSnapshot.
        writeFakeRound(dir, "r01", { compliant: false });
        const ncSub = await submitRound(dir, ws.manifest, "r01");
        expect(ncSub.ok).toBe(false);

        writeFileSync(
            resolve(dir, "artifacts/submission.json"),
            JSON.stringify({ schema: "v2r-submission/1", round: "r01", compliant: true, runnable: true }),
            "utf8",
        );
        expect(() => resolveSubmittedSnapshot(dir)).toThrow(/not eligible/i);
    });

    it("blocks any agent-side read, list, or look of held-out views, scoring.json, or answer files", async () => {
        const dir = makeTempProject("graph");
        // Plant hidden files both outside projectDir (sibling answer/) and inside projectDir (answer/, refs/answer.png, scoring.json).
        mkdirSync(resolve(dir, "answer"), { recursive: true });
        writeFileSync(resolve(dir, "answer/graph.ts"), "export const secret = 42;\n", "utf8");
        writeFileSync(resolve(dir, "scoring.json"), '{"heldOutViews":[]}\n', "utf8");
        writeFileSync(resolve(dir, "held_out_views.json"), '[{"pos":[0,0,5]}]\n', "utf8");
        writeFileSync(resolve(dir, "refs/answer.png"), Buffer.from([137, 80, 78, 71, 13, 10, 26, 10]));

        const ws = new ProjectWorkspace(dir);

        // listFiles must hide answer/, scoring.json, held_out_views.json, refs/answer.png.
        const listed = ws.listFiles().map((f) => f.path);
        expect(listed).not.toContain("answer/graph.ts");
        expect(listed).not.toContain("scoring.json");
        expect(listed).not.toContain("held_out_views.json");
        expect(listed).not.toContain("refs/answer.png");

        // readFile must throw on traversal, absolute paths, and hidden paths.
        for (const badPath of [
            "../answer/graph.ts",
            "/etc/passwd",
            "answer/graph.ts",
            "scoring.json",
            "held_out_views.json",
        ]) {
            expect(() => ws.readFile(badPath)).toThrow();
        }

        // look must refuse refs/answer.png and escaping paths.
        expect(ws.look("refs/answer.png").ok).toBe(false);
        expect(ws.look("../answer/ref.png").ok).toBe(false);

        // Verify the real CLI enforces the exact same blocks.
        const cliList = await runCli(dir, ["list"]);
        expect(cliList.code).toBe(0);
        const cliPaths = (cliList.json["files"] as { path: string }[]).map((f) => f.path);
        expect(cliPaths).not.toContain("answer/graph.ts");
        expect(cliPaths).not.toContain("scoring.json");
        expect(cliPaths).not.toContain("refs/answer.png");

        expect((await runCli(dir, ["read", "answer/graph.ts"])).code).not.toBe(0);
        expect((await runCli(dir, ["read", "scoring.json"])).code).not.toBe(0);
        expect((await runCli(dir, ["look", "refs/answer.png"])).code).not.toBe(0);
    });

    it("generates an offline eye.html page next to a scored run showing Reference, Start, Submission, and Answer", () => {
        const outDir = mkdtempSync(resolve(tmpdir(), "a487-eye-"));
        tempDirs.push(outDir);

        const manifest: RendersManifest = {
            schema: "v2r-d146-renders/1",
            scorer: "effect-score/3",
            projectId: "p01_grade_warm",
            width: 256,
            height: 256,
            output: "Grade.dst",
            views: 2,
            frames: [0],
            accumulate: 512,
            startValidMax: 0.9,
            bundleSha256: "abc123",
            snapshot: { source: "snapshot", round: "r01" },
            programs: {
                answer: {
                    runnable: true,
                    sha256: "h_ans",
                    errors: [],
                    images: [
                        { view: 0, frame: 0, path: "answer_v0.png", nonFinite: 0 },
                        { view: 1, frame: 0, path: "answer_v1.png", nonFinite: 0 },
                    ],
                },
                answer_replay: {
                    runnable: true,
                    sha256: "h_ans",
                    errors: [],
                    images: [
                        { view: 0, frame: 0, path: "answer_v0.png", nonFinite: 0 },
                        { view: 1, frame: 0, path: "answer_v1.png", nonFinite: 0 },
                    ],
                },
                start: {
                    runnable: true,
                    sha256: "h_start",
                    errors: [],
                    images: [
                        { view: 0, frame: 0, path: "start_v0.png", nonFinite: 0 },
                        { view: 1, frame: 0, path: "start_v1.png", nonFinite: 0 },
                    ],
                },
                submitted: {
                    runnable: true,
                    sha256: "h_sub",
                    errors: [],
                    images: [
                        { view: 0, frame: 0, path: "sub_v0.png", nonFinite: 0 },
                        { view: 1, frame: 0, path: "sub_v1.png", nonFinite: 0 },
                    ],
                },
            },
        };

        const eyePath = writeEyePage({
            rendersDir: outDir,
            manifest,
            refImages: ["ref.png"],
            score: {
                effect_score: 0.875,
                start_score: 0.0,
                runnable: true,
                d_base: { lpips: 0.3, flip: 0.12 },
                d_submitted: { lpips: 0.04, flip: 0.02 },
                non_finite_pixels: 0,
            },
        });
        expect(existsSync(eyePath)).toBe(true);
        const html = readFileSync(eyePath, "utf8");
        expect(html).toContain("p01_grade_warm");
        expect(html).toContain("RUNNABLE");
        expect(html).toContain("0.8750");
        expect(html).toContain("ref.png");
        expect(html).toContain("start_v0.png");
        expect(html).toContain("sub_v0.png");
        expect(html).toContain("answer_v1.png");

        // Unrunnable / rejected submission shows explicit REJECTED badge.
        const rejectedHtml = buildEyePageHtml({
            rendersDir: outDir,
            manifest,
            score: { effect_score: 0.0, runnable: false, errors: ["non-compliant round"] },
        });
        expect(rejectedHtml).toContain("REJECTED / NOT RUNNABLE");
        expect(rejectedHtml).toContain("non-compliant round");
    });
});
