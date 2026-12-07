import { cpSync, mkdtempSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { resolve } from "node:path";
import { afterEach, describe, expect, it } from "vitest";
import { RenderGraph, createPass, type Device, type Scene } from "@web-falcor/falcor";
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
        paramEditGraph.getPass("Grade")!.setProperties(new (await import("@web-falcor/falcor")).Properties({ saturation: 1.4, temperature: 0.25 }));
        expect(verifyParamsOnlyTopology(baseTopo, extractGraphTopology(paramEditGraph), ["KeyLight", "Grade"]).ok).toBe(true);

        // Adding a pass fails params_only topology check with actionable fix: lines.
        const addedPassGraph = buildSampleGraph({ device: kStubDevice, scene: kStubScene, width: 128, height: 128, frameIndex: 0, frameRate: 24 });
        addedPassGraph.addPass(createPass(kStubDevice, "Outline", { strength: 0.8 }), "Edge");
        const addedCheck = verifyParamsOnlyTopology(baseTopo, extractGraphTopology(addedPassGraph));
        expect(addedCheck.ok).toBe(false);
        expect(addedCheck.errors.some((e) => e.includes("Edge"))).toBe(true);
        expect(addedCheck.fixes.length).toBeGreaterThan(0);

        // Editing a non-editable pass fails when editablePassIds is specified.
        const lockedGraph = buildSampleGraph({ device: kStubDevice, scene: kStubScene, width: 128, height: 128, frameIndex: 0, frameRate: 24 });
        lockedGraph.getPass("TM")!.setProperties(new (await import("@web-falcor/falcor")).Properties({ exposureCompensation: 1.5 }));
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

    it("unused RenderGraph import check", () => {
        expect(typeof RenderGraph).toBe("function");
    });
});
