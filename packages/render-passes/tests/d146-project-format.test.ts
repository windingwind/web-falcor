import { execFile } from "node:child_process";
import { cpSync, mkdtempSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import { createServer } from "node:http";
import { tmpdir } from "node:os";
import { resolve } from "node:path";
import { promisify } from "node:util";
import { afterEach, describe, expect, it } from "vitest";
import { Properties, createPass, type Device, type Scene } from "@web-falcor/falcor";
import "@web-falcor/render-passes";
import {
    ProjectWorkspace,
    encodeRgbaFloatToPng,
    extractGraphTopology,
    parseProjectManifest,
    verifyParamsOnlyTopology,
} from "../../../v2r/project/index.js";
import { buildGraph as buildSampleGraph } from "../../../v2r/examples/d146-sample-project/graph.js";

const kStubDevice = {} as Device;
const kStubScene = {} as Scene;
const kSampleDir = resolve(process.cwd(), "../../v2r/examples/d146-sample-project");
const kCliPath = resolve(process.cwd(), "../../v2r/project/cli.mjs");
const execFileAsync = promisify(execFile);

async function runCli(
    projectDir: string,
    args: string[],
    stdin?: string,
): Promise<{ code: number; json: Record<string, unknown>; stdout: string; stderr: string }> {
    try {
        const proc = execFileAsync(process.execPath, [kCliPath, projectDir, ...args], {
            maxBuffer: 4 * 1024 * 1024,
        });
        if (stdin !== undefined) {
            proc.child.stdin?.end(stdin);
        }
        const { stdout, stderr } = await proc;
        return { code: 0, json: JSON.parse(stdout) as Record<string, unknown>, stdout, stderr };
    } catch (e) {
        const err = e as { code?: number; stdout?: string; stderr?: string };
        const stdout = err.stdout ?? "";
        return {
            code: typeof err.code === "number" ? err.code : 1,
            json: stdout.trim() ? (JSON.parse(stdout) as Record<string, unknown>) : {},
            stdout,
            stderr: err.stderr ?? "",
        };
    }
}

const tempDirs: string[] = [];
function makeTempProject(scopeMode: "params_only" | "graph" | "graph_and_passes", extraScope: Record<string, unknown> = {}): string {
    const dir = mkdtempSync(resolve(tmpdir(), "a432-d146-"));
    tempDirs.push(dir);
    cpSync(kSampleDir, dir, { recursive: true });
    const manifestPath = resolve(dir, "project.json");
    const raw = JSON.parse(readFileSync(manifestPath, "utf8")) as Record<string, unknown>;
    raw["editableScope"] = { mode: scopeMode, ...extraScope };
    writeFileSync(manifestPath, JSON.stringify(raw, null, 2), "utf8");
    return dir;
}

afterEach(() => {
    while (tempDirs.length > 0) {
        const d = tempDirs.pop()!;
        rmSync(d, { recursive: true, force: true });
    }
});

describe("D146 unified item format (v2r-project/1)", () => {
    it("parses valid manifest and rejects unknown keys, bad scope modes, and escaping paths", () => {
        const valid = parseProjectManifest(JSON.parse(readFileSync(resolve(kSampleDir, "project.json"), "utf8")));
        expect(valid.schema).toBe("v2r-project/1");
        expect(valid.id).toBe("d146-sample-studio");
        expect(valid.outputs).toEqual(["Grade.dst"]);
        expect(valid.refs).toEqual(["refs/style_ref.png"]);

        expect(() => parseProjectManifest({ ...valid, rogueKey: 1 })).toThrow(/unknown key/i);
        expect(() => parseProjectManifest({ ...valid, scene: "../outside.scene.js" })).toThrow(/disallowed path/i);
        expect(() => parseProjectManifest({ ...valid, editableScope: { mode: "tier1_easy" } })).toThrow(/editableScope\.mode/);
    });

    it("builds the sample graph.ts with explicit time, camera, light, and material nodes", () => {
        const g = buildSampleGraph({
            device: kStubDevice,
            scene: kStubScene,
            width: 128,
            height: 128,
            frameIndex: 0,
            frameRate: 24,
        });
        const topo = extractGraphTopology(g);
        const byId = new Map(topo.passes.map((p) => [p.id, p.type]));
        expect(byId.get("Clock")).toBe("FrameClock");
        expect(byId.get("Cam")).toBe("CameraEdit");
        expect(byId.get("KeyLight")).toBe("LightEdit");
        expect(byId.get("HeroMat")).toBe("MaterialEdit");
        expect(topo.edges).toContain("Cam.cameraState -> G.cameraState");
        expect(topo.edges).toContain("KeyLight.state -> L.lightingState");
        expect(topo.edges).toContain("HeroMat.state -> L.materialState");
        expect(topo.outputs).toEqual(["Grade.dst"]);
    });

    it("enforces read-only zones and params_only topology invariance", async () => {
        const dir = makeTempProject("params_only", { editablePassIds: ["KeyLight", "Grade"] });
        const ws = new ProjectWorkspace(dir);

        // Read-only paths are blocked regardless of scope.
        for (const ro of ["project.json", "scene/studio_box.scene.js", "refs/style_ref.png", "artifacts/r00/out.png", "../escape.ts"]) {
            const res = await ws.writeFile(ro, "nope");
            expect(res.ok).toBe(false);
        }
        // passes/ is blocked in params_only.
        const passRes = await ws.writeFile("passes/Custom.ts", "export const x = 1;");
        expect(passRes.ok).toBe(false);

        const baseGraph = buildSampleGraph({ device: kStubDevice, scene: kStubScene, width: 128, height: 128, frameIndex: 0, frameRate: 24 });
        const baseTopo = extractGraphTopology(baseGraph);

        // Param-only change on allowed pass passes topology check.
        const paramEditGraph = buildSampleGraph({ device: kStubDevice, scene: kStubScene, width: 128, height: 128, frameIndex: 0, frameRate: 24 });
        paramEditGraph.getPass("Grade")!.setProperties(new Properties({ saturation: 1.4, temperature: 0.25 }));
        expect(verifyParamsOnlyTopology(baseTopo, extractGraphTopology(paramEditGraph), ["KeyLight", "Grade"]).ok).toBe(true);

        // Adding a pass fails params_only topology check with actionable fix: lines.
        const addedPassGraph = buildSampleGraph({ device: kStubDevice, scene: kStubScene, width: 128, height: 128, frameIndex: 0, frameRate: 24 });
        addedPassGraph.addPass(createPass(kStubDevice, "Outline", { opacity: 0.8 }), "Edge");
        const addedCheck = verifyParamsOnlyTopology(baseTopo, extractGraphTopology(addedPassGraph));
        expect(addedCheck.ok).toBe(false);
        expect(addedCheck.errors.some((e) => e.includes("Edge"))).toBe(true);
        expect(addedCheck.fixes.length).toBeGreaterThan(0);

        // Editing a non-editable pass fails when editablePassIds is specified.
        const lockedGraph = buildSampleGraph({ device: kStubDevice, scene: kStubScene, width: 128, height: 128, frameIndex: 0, frameRate: 24 });
        lockedGraph.getPass("TM")!.setProperties(new Properties({ exposureCompensation: 1.5 }));
        const lockedCheck = verifyParamsOnlyTopology(baseTopo, extractGraphTopology(lockedGraph), ["KeyLight", "Grade"]);
        expect(lockedCheck.ok).toBe(false);
        expect(lockedCheck.errors[0]).toContain("TM");
    });

    it("enforces graph scope (allows graph.ts, blocks passes/) and graph_and_passes scope (allows passes/ with import allowlist)", async () => {
        const graphDir = makeTempProject("graph");
        const graphWs = new ProjectWorkspace(graphDir);
        expect((await graphWs.writeFile("passes/MyPass.ts", "import { RenderPass } from '@web-falcor/falcor';")).ok).toBe(false);
        expect((await graphWs.editFile("graph.ts", "saturation: 1.0", "saturation: 1.3")).ok).toBe(true);

        const extDir = makeTempProject("graph_and_passes");
        const extWs = new ProjectWorkspace(extDir);
        const goodPass = [
            'import { RenderPass } from "@web-falcor/falcor";',
            'import shader from "./TintRipple.cs.slang?raw";',
            "export const info = [RenderPass, shader];",
        ].join("\n");
        expect((await extWs.writeFile("passes/TintRipple.ts", goodPass)).ok).toBe(true);
        expect((await extWs.writeFile("passes/TintRipple.cs.slang", "// slang")).ok).toBe(true);

        // Disallowed imports in passes/*.ts are rejected.
        const badPass = 'import fs from "node:fs"; export const x = fs;';
        const badRes = await extWs.writeFile("passes/BadPass.ts", badPass);
        expect(badRes.ok).toBe(false);
        expect(badRes.errors.some((e) => e.includes("node:fs") || e.includes("filesystem"))).toBe(true);
    });

    it("look tool reports own-output stats for artifacts/ and view-only metadata (zero comparison metrics) for refs/", () => {
        const dir = makeTempProject("params_only");
        const ws = new ProjectWorkspace(dir);

        // Record an own artifact round.
        const rgba = new Float32Array(4 * 4 * 4);
        for (let i = 0; i < rgba.length; i += 4) {
            rgba[i] = 0.6;
            rgba[i + 1] = 0.4;
            rgba[i + 2] = 0.2;
            rgba[i + 3] = 1.0;
        }
        const run = ws.recordRunArtifacts({
            ok: true,
            wallMs: 12.5,
            outputs: [{ name: "Grade.dst", width: 4, height: 4, rgba }],
        });
        expect(run.roundName).toBe("r00");
        expect(run.outputs[0]!.stats.finite).toBe(true);

        // look on own artifact returns own-output stats only.
        const artLook = ws.look(run.outputs[0]!.path);
        expect(artLook.ok).toBe(true);
        if (artLook.ok && artLook.kind === "artifact") {
            expect(artLook.width).toBe(4);
            expect(artLook.height).toBe(4);
            expect(artLook.stats.finite).toBe(true);
            expect(artLook.stats.meanRgb[0]).toBeCloseTo(0.6, 2);
            expect("diff" in artLook).toBe(false);
            expect("l1" in artLook).toBe(false);
        }

        // look on refs/ returns view-only metadata with ZERO stats or comparison metrics.
        const refLook = ws.look("refs/style_ref.png");
        expect(refLook.ok).toBe(true);
        if (refLook.ok) {
            expect(refLook.kind).toBe("ref");
            expect(refLook.width).toBe(128);
            expect(refLook.height).toBe(128);
            expect(Object.keys(refLook).sort()).toEqual(["absolutePath", "height", "kind", "ok", "path", "width"]);
        }

        // Rejects look outside artifacts/ and refs/.
        expect(ws.look("scene/studio_box.scene.js").ok).toBe(false);
        // Sanity check PNG roundtrip.
        expect(encodeRgbaFloatToPng(rgba, 4, 4).length).toBeGreaterThan(24);
    });

    it("A460: CLI write & edit enforce import allowlist, numeric literal cap, and params_only topology invariance", async () => {
        const dir = makeTempProject("params_only", { editablePassIds: ["Grade"], maxEmbeddedNumbers: 40 });
        const origGraph = readFileSync(resolve(dir, "graph.ts"), "utf8");

        // (a) Disallowed import rejected on CLI write without modifying graph.ts.
        const badImport = await runCli(dir, ["write", "graph.ts"], `import fs from "node:fs";\n${origGraph}`);
        expect(badImport.code).toBe(1);
        expect(badImport.json["ok"]).toBe(false);
        expect(String((badImport.json["errors"] as string[]).join(" "))).toMatch(/node:fs|filesystem/i);
        expect(readFileSync(resolve(dir, "graph.ts"), "utf8")).toBe(origGraph);

        // (b) Forbidden eval() rejected on CLI write.
        const badEval = await runCli(dir, ["write", "graph.ts"], `${origGraph}\nconst x = eval("1");\n`);
        expect(badEval.code).toBe(1);
        expect(badEval.json["ok"]).toBe(false);
        expect(String((badEval.json["errors"] as string[]).join(" "))).toMatch(/eval/i);

        // (c) maxEmbeddedNumbers budget enforced on CLI write.
        const manyNums = `${origGraph}\nconst arr = [${Array.from({ length: 50 }, (_, i) => i).join(", ")}];\n`;
        const badBudget = await runCli(dir, ["write", "graph.ts"], manyNums);
        expect(badBudget.code).toBe(1);
        expect(badBudget.json["ok"]).toBe(false);
        expect(String((badBudget.json["errors"] as string[]).join(" "))).toMatch(/numeric literal count/i);

        // (d) Valid param edit on allowed pass ('Grade') via CLI edit (--target/--replacement) registers baseline & passes.
        const okEdit = await runCli(dir, ["edit", "graph.ts", "--target", "saturation: 1.0", "--replacement", "saturation: 1.4"]);
        expect(okEdit.code).toBe(0);
        expect(okEdit.json["ok"]).toBe(true);
        expect(readFileSync(resolve(dir, "graph.ts"), "utf8")).toContain("saturation: 1.4");

        // Hidden baseline file does not leak into CLI list output.
        const listed = await runCli(dir, ["list"]);
        expect(listed.code).toBe(0);
        const paths = (listed.json["files"] as { path: string }[]).map((f) => f.path);
        expect(paths.some((p) => p.includes(".baseline-topology.json"))).toBe(false);

        // (e) params_only rejects adding a pass via CLI write.
        const withExtraPass = readFileSync(resolve(dir, "graph.ts"), "utf8").replace(
            'g.markOutput("Grade.dst");',
            'g.addPass(createPass(ctx.device, "Outline", { opacity: 0.5 }), "Edge");\n    g.markOutput("Grade.dst");',
        );
        const badAddPass = await runCli(dir, ["write", "graph.ts"], withExtraPass);
        expect(badAddPass.code).toBe(1);
        expect(badAddPass.json["ok"]).toBe(false);
        expect(String((badAddPass.json["errors"] as string[]).join(" "))).toContain("Edge");

        // (f) params_only rejects editing a non-editable pass ('TM') via CLI edit (stdin JSON).
        const badLockedEdit = await runCli(
            dir,
            ["edit", "graph.ts"],
            JSON.stringify({ target: "exposureCompensation: 0.0", replacement: "exposureCompensation: 2.5" }),
        );
        expect(badLockedEdit.code).toBe(1);
        expect(badLockedEdit.json["ok"]).toBe(false);
        expect(String((badLockedEdit.json["errors"] as string[]).join(" "))).toContain("TM");
        expect(readFileSync(resolve(dir, "graph.ts"), "utf8")).toContain("exposureCompensation: 0.0");

        // (g) Missing target snippet fails cleanly.
        const missingTarget = await runCli(dir, ["edit", "graph.ts", "--target", "NONEXISTENT_SNIPPET", "--replacement", "x"]);
        expect(missingTarget.code).toBe(1);
        expect(missingTarget.json["ok"]).toBe(false);
        expect(String((missingTarget.json["errors"] as string[]).join(" "))).toMatch(/not found/i);

        // (h) Second valid edit on allowed pass ('Grade') via stdin JSON succeeds against original baseline.
        const okEdit2 = await runCli(
            dir,
            ["edit", "graph.ts"],
            JSON.stringify({ target: "saturation: 1.4", replacement: "saturation: 1.8" }),
        );
        expect(okEdit2.code).toBe(0);
        expect(okEdit2.json["ok"]).toBe(true);
        expect(readFileSync(resolve(dir, "graph.ts"), "utf8")).toContain("saturation: 1.8");
    });

    it("A460: CLI run surfaces HTTP 500 driver errors and counts NaN/Inf pixels before PNG conversion for run.json & look", async () => {
        const dir = makeTempProject("graph");
        let mode: "error500" | "nonfinite" = "error500";
        const server = createServer((_req, res) => {
            if (mode === "error500") {
                res.writeHead(500, { "content-type": "application/json" }).end(
                    JSON.stringify({
                        error: "Error: ToneMapper: unknown property 'bogusParam'",
                        console: ["[v2r] buildGraph threw"],
                    }),
                );
                return;
            }
            // 2x2 Float32 RGBA with 1 NaN pixel, 1 +Infinity pixel, and 2 finite pixels.
            const f32 = new Float32Array([
                0.5, 0.25, 0.75, 1.0,
                Number.NaN, 0.5, 0.5, 1.0,
                Number.POSITIVE_INFINITY, 0.5, 0.5, 1.0,
                0.5, 0.75, 0.25, 1.0,
            ]);
            const b64 = Buffer.from(f32.buffer).toString("base64");
            res.writeHead(200, { "content-type": "application/json" }).end(
                JSON.stringify({
                    wallMs: 9.5,
                    out: {
                        ok: true,
                        outputs: { "Grade.dst": { w: 2, h: 2, b64 } },
                        inspect: {},
                        logs: ["rendered"],
                        errors: [],
                    },
                }),
            );
        });
        await new Promise<void>((res) => server.listen(0, "127.0.0.1", () => res()));
        const port = (server.address() as { port: number }).port;
        const driverUrl = `http://127.0.0.1:${port}`;
        try {
            // (1) HTTP 500 driver error surfaces in stdout JSON and artifacts/r00/run.json.
            const errRun = await runCli(dir, ["run", "--driver", driverUrl]);
            expect(errRun.code).toBe(0);
            expect(errRun.json["ok"]).toBe(false);
            expect(String((errRun.json["errors"] as string[]).join(" "))).toContain("bogusParam");
            expect(errRun.json["logs"]).toEqual(["[v2r] buildGraph threw"]);
            const savedErrRun = JSON.parse(readFileSync(resolve(dir, "artifacts/r00/run.json"), "utf8")) as {
                ok: boolean;
                errors: string[];
            };
            expect(savedErrRun.ok).toBe(false);
            expect(savedErrRun.errors[0]).toContain("bogusParam");

            // (2) Non-finite pixels are counted before 8-bit PNG clamping and reported in run.json + CLI look + ProjectWorkspace.look.
            mode = "nonfinite";
            const nfRun = await runCli(dir, ["run", "--driver", driverUrl]);
            expect(nfRun.code).toBe(0);
            expect(nfRun.json["ok"]).toBe(true);
            const outEntry = (nfRun.json["outputs"] as { path: string; stats: { finite: boolean; nonFiniteCount: number; meanRgb: number[] } }[])[0]!;
            expect(outEntry.path).toBe("artifacts/r01/output_Grade.dst.png");
            expect(outEntry.stats.finite).toBe(false);
            expect(outEntry.stats.nonFiniteCount).toBe(2);
            expect(outEntry.stats.meanRgb[0]).toBeCloseTo(0.5, 4);

            const cliLook = await runCli(dir, ["look", outEntry.path]);
            expect(cliLook.code).toBe(0);
            const cliStats = cliLook.json["stats"] as { finite: boolean; nonFiniteCount: number };
            expect(cliStats.finite).toBe(false);
            expect(cliStats.nonFiniteCount).toBe(2);

            const wsLook = new ProjectWorkspace(dir).look(outEntry.path);
            expect(wsLook.ok).toBe(true);
            if (wsLook.ok && wsLook.kind === "artifact") {
                expect(wsLook.stats.finite).toBe(false);
                expect(wsLook.stats.nonFiniteCount).toBe(2);
            }
        } finally {
            await new Promise<void>((res) => server.close(() => res()));
        }
    });

    it("A461: parses allowedNodeTypes/deniedNodeTypes/editableParams and enforces shared rules across write, edit, and run", async () => {
        // 1. Schema validation for new editableScope fields.
        const baseManifest = JSON.parse(readFileSync(resolve(kSampleDir, "project.json"), "utf8")) as Record<string, unknown>;
        const parsed = parseProjectManifest({
            ...baseManifest,
            editableScope: {
                mode: "params_only",
                editableParams: ["Grade.saturation", "KeyLight.intensity"],
                allowedNodeTypes: ["ColorBalance", "LightEdit"],
                deniedNodeTypes: ["CameraEdit", "ObjectEdit"],
            },
        });
        expect(parsed.editableScope.editableParams).toEqual(["Grade.saturation", "KeyLight.intensity"]);
        expect(parsed.editableScope.allowedNodeTypes).toEqual(["ColorBalance", "LightEdit"]);
        expect(parsed.editableScope.deniedNodeTypes).toEqual(["CameraEdit", "ObjectEdit"]);
        expect(() =>
            parseProjectManifest({ ...baseManifest, editableScope: { mode: "params_only", editableParams: ["not_a_param"] } }),
        ).toThrow(/editableParams/);

        // 2. Default-denied camera/geometry nodes (CameraEdit, ObjectEdit) in `graph` mode.
        const graphDir = makeTempProject("graph");
        const graphWs = new ProjectWorkspace(graphDir);
        // Baseline Cam (CameraEdit) untouched while editing Grade -> PASS.
        expect((await graphWs.editFile("graph.ts", "saturation: 1.0", "saturation: 1.25")).ok).toBe(true);
        // Modifying Cam (CameraEdit) fovY -> DENIED by default.
        const badCam = await graphWs.editFile("graph.ts", "fovY: 42", "fovY: 65");
        expect(badCam.ok).toBe(false);
        expect(badCam.errors.join(" ")).toContain("CameraEdit");
        // Adding ObjectEdit via CLI write -> DENIED by default.
        const withObjectEdit = readFileSync(resolve(graphDir, "graph.ts"), "utf8").replace(
            'g.markOutput("Grade.dst");',
            'g.addPass(createPass(ctx.device, "ObjectEdit", {}), "MoveObj");\n    g.markOutput("Grade.dst");',
        );
        const badObj = await runCli(graphDir, ["write", "graph.ts"], withObjectEdit);
        expect(badObj.code).toBe(1);
        expect(badObj.json["ok"]).toBe(false);
        expect(String((badObj.json["errors"] as string[]).join(" "))).toContain("ObjectEdit");

        // Explicitly opting in CameraEdit via allowedNodeTypes allows modifying Cam, while blocking unlisted node types.
        const optInDir = makeTempProject("graph", { allowedNodeTypes: ["CameraEdit", "Outline"] });
        const optInWs = new ProjectWorkspace(optInDir);
        expect((await optInWs.editFile("graph.ts", "fovY: 42", "fovY: 55")).ok).toBe(true);
        const badUnlisted = await optInWs.writeFile(
            "graph.ts",
            readFileSync(resolve(optInDir, "graph.ts"), "utf8").replace(
                'g.markOutput("Grade.dst");',
                'g.addPass(createPass(ctx.device, "Vignette", {}), "Vig");\n    g.markOutput("Grade.dst");',
            ),
        );
        expect(badUnlisted.ok).toBe(false);
        expect(badUnlisted.errors.join(" ")).toContain("Vignette");

        // 3. Per-parameter editableParams lock under params_only (Grade.saturation allowed, Grade.temperature blocked).
        const paramDir = makeTempProject("params_only", { editableParams: ["Grade.saturation"] });
        const okSat = await runCli(paramDir, ["edit", "graph.ts", "--target", "saturation: 1.0", "--replacement", "saturation: 1.6"]);
        expect(okSat.code).toBe(0);
        expect(okSat.json["ok"]).toBe(true);
        const badTemp = await runCli(paramDir, ["edit", "graph.ts", "--target", "temperature: 0.0", "--replacement", "temperature: 0.4"]);
        expect(badTemp.code).toBe(1);
        expect(badTemp.json["ok"]).toBe(false);
        expect(String((badTemp.json["errors"] as string[]).join(" "))).toContain("Grade.temperature");

        // 4. Direct disk edit bypassing write/edit is caught by `cli.mjs run` BEFORE touching the GPU driver.
        let driverHits = 0;
        const server = createServer((_req, res) => {
            driverHits++;
            res.writeHead(200, { "content-type": "application/json" }).end(JSON.stringify({ out: { ok: true } }));
        });
        await new Promise<void>((res) => server.listen(0, "127.0.0.1", () => res()));
        const port = (server.address() as { port: number }).port;
        try {
            // Bypass write/edit: directly overwrite graph.ts on disk with a disallowed parameter edit.
            const tampered = readFileSync(resolve(paramDir, "graph.ts"), "utf8").replace("temperature: 0.0", "temperature: 0.9");
            writeFileSync(resolve(paramDir, "graph.ts"), tampered, "utf8");

            const runRes = await runCli(paramDir, ["run", "--driver", `http://127.0.0.1:${port}`]);
            expect(runRes.code).toBe(1);
            expect(runRes.json["ok"]).toBe(false);
            expect(runRes.json["compliant"]).toBe(false);
            expect(String((runRes.json["errors"] as string[]).join(" "))).toContain("Grade.temperature");
            expect(driverHits).toBe(0);
        } finally {
            await new Promise<void>((res) => server.close(() => res()));
        }
    });

    it("A462: run --check, run --preview, per-round src snapshots + provenance, structured build errors, and submit [round]", async () => {
        const dir = makeTempProject("graph");
        // Set larger manifest resolution to verify --preview downscales to <= 256 preserving aspect ratio.
        const manifestPath = resolve(dir, "project.json");
        const mRaw = JSON.parse(readFileSync(manifestPath, "utf8")) as Record<string, unknown>;
        mRaw["width"] = 1024;
        mRaw["height"] = 512;
        writeFileSync(manifestPath, JSON.stringify(mRaw, null, 2), "utf8");

        // 1. run --check: zero GPU, no artifacts/r00 created, returns built topology.
        const checkOk = await runCli(dir, ["run", "--check"]);
        expect(checkOk.code).toBe(0);
        expect(checkOk.json["ok"]).toBe(true);
        expect(checkOk.json["mode"]).toBe("check");
        expect((checkOk.json["outputs"] as string[])).toEqual(["Grade.dst"]);
        expect(() => readFileSync(resolve(dir, "artifacts/r00/run.json"), "utf8")).toThrow();

        // Mock driver capturing requested payloads.
        const seenPayloads: Record<string, unknown>[] = [];
        let driverMode: "ok" | "build_error" = "ok";
        const server = createServer(async (req, res) => {
            let body = "";
            for await (const chunk of req) body += chunk;
            const q = JSON.parse(body) as Record<string, unknown>;
            seenPayloads.push(q);
            if (driverMode === "build_error") {
                res.writeHead(200, { "content-type": "application/json" }).end(
                    JSON.stringify({
                        wallMs: 3.2,
                        out: {
                            ok: false,
                            outputs: {},
                            inspect: {},
                            logs: [],
                            errors: ["ToneMapper: unknown property 'bad'"],
                            structuredErrors: [{ stage: "graph_build", code: "UNKNOWN_PROPERTY", text: "ToneMapper: unknown property 'bad'" }],
                        },
                    }),
                );
                return;
            }
            const f32 = new Float32Array([0.4, 0.5, 0.6, 1.0]);
            const b64 = Buffer.from(f32.buffer).toString("base64");
            res.writeHead(200, { "content-type": "application/json" }).end(
                JSON.stringify({
                    wallMs: 11.0,
                    out: {
                        ok: true,
                        outputs: { "Grade.dst": { w: 1, h: 1, b64 } },
                        inspect: {},
                        logs: ["ok"],
                        errors: [],
                        structuredErrors: [],
                    },
                }),
            );
        });
        await new Promise<void>((res) => server.listen(0, "127.0.0.1", () => res()));
        const port = (server.address() as { port: number }).port;
        const driverUrl = `http://127.0.0.1:${port}`;
        try {
            // 2. run --preview: clamps 1024x512 -> 256x128, saves under artifacts/preview_00/ with src snapshot.
            const prev = await runCli(dir, ["run", "--preview", "--driver", driverUrl]);
            expect(prev.code).toBe(0);
            expect(prev.json["ok"]).toBe(true);
            expect(prev.json["mode"]).toBe("preview");
            expect(prev.json["round"]).toBe("preview_00");
            expect(seenPayloads[0]!["width"]).toBe(256);
            expect(seenPayloads[0]!["height"]).toBe(128);
            expect(readFileSync(resolve(dir, "artifacts/preview_00/src/graph.ts"), "utf8")).toBe(
                readFileSync(resolve(dir, "graph.ts"), "utf8"),
            );

            // 3. Full run r00: records src snapshot, srcHashes, programSha256, engine, frameIndex, resolution.
            const r00 = await runCli(dir, ["run", "--frame", "12", "--driver", driverUrl]);
            expect(r00.code).toBe(0);
            expect(r00.json["round"]).toBe("r00");
            expect(r00.json["mode"]).toBe("run");
            expect(r00.json["snapshotDir"]).toBe("artifacts/r00/src");
            expect(r00.json["frameIndex"]).toBe(12);
            expect(r00.json["resolution"]).toEqual({ width: 1024, height: 512 });
            expect(String(r00.json["programSha256"])).toMatch(/^[0-9a-f]{64}$/);
            expect((r00.json["srcHashes"] as Record<string, string>)["graph.ts"]).toMatch(/^[0-9a-f]{64}$/);
            expect((r00.json["engine"] as { packageVersion: string | null }).packageVersion).toBeTruthy();

            // 4. Failing run r01 with structured build error.
            driverMode = "build_error";
            const r01 = await runCli(dir, ["run", "--driver", driverUrl]);
            expect(r01.code).toBe(0);
            expect(r01.json["round"]).toBe("r01");
            expect(r01.json["ok"]).toBe(false);
            expect(r01.json["runnable"]).toBe(false);
            const sErr = (r01.json["structuredErrors"] as { stage: string; code: string; text: string }[])[0]!;
            expect(sErr.stage).toBe("graph_build");
            expect(sErr.code).toBe("UNKNOWN_PROPERTY");
            expect(sErr.text).toContain("bad");

            // 5. submit (default): skips failing r01, selects last compliant runnable round r00, writes submission.json.
            const subDefault = await runCli(dir, ["submit"]);
            expect(subDefault.code).toBe(0);
            expect(subDefault.json["ok"]).toBe(true);
            expect(subDefault.json["round"]).toBe("r00");
            expect(subDefault.json["snapshotDir"]).toBe("artifacts/r00/src");
            const savedSub = JSON.parse(readFileSync(resolve(dir, "artifacts/submission.json"), "utf8")) as {
                schema: string;
                round: string;
                programSha256: string;
            };
            expect(savedSub.schema).toBe("v2r-submission/1");
            expect(savedSub.round).toBe("r00");
            expect(savedSub.programSha256).toBe(r00.json["programSha256"]);

            // 6. submit r01 (non-runnable) and submit preview_00 (preview) rejected cleanly.
            const subBad = await runCli(dir, ["submit", "r01"]);
            expect(subBad.code).toBe(1);
            expect(subBad.json["ok"]).toBe(false);
            expect((subBad.json["structuredErrors"] as { code: string }[])[0]!.code).toBe("ROUND_NOT_ELIGIBLE");

            const subPreview = await runCli(dir, ["submit", "preview_00"]);
            expect(subPreview.code).toBe(1);
            expect(subPreview.json["ok"]).toBe(false);
            expect((subPreview.json["structuredErrors"] as { code: string }[])[0]!.code).toBe("INVALID_ROUND");

            // 7. Tampering with r00 snapshot caught by submit hash verification.
            writeFileSync(resolve(dir, "artifacts/r00/src/graph.ts"), "// tampered\n", "utf8");
            const subTampered = await runCli(dir, ["submit", "r00"]);
            expect(subTampered.code).toBe(1);
            expect(subTampered.json["ok"]).toBe(false);
            expect((subTampered.json["structuredErrors"] as { code: string }[])[0]!.code).toBe("SNAPSHOT_TAMPERED");
        } finally {
            await new Promise<void>((res) => server.close(() => res()));
        }
    });
});
