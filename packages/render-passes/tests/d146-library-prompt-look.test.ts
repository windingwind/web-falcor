/**
 * A463 (D146 P2) unit tests:
 *  - Read-only `library/` generated from `V2R.catalog()` (index, per-node cards, TS+Slang template, troubleshooting)
 *  - `card` / `skill` thin shortcuts over `library/` (TS API + CLI)
 *  - Rewritten D146 agent system prompt (workflow, stage order, port rules; JSON-IR removed)
 *  - `look` image attachment for API-called models + delivery logging (`artifacts/look-log.jsonl`)
 */
import { describe, it, expect, afterEach } from "vitest";
import { createServer } from "node:http";
import { promisify } from "node:util";
import { execFile, execFileSync } from "node:child_process";
import { cpSync, existsSync, mkdtempSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { dirname, resolve } from "node:path";
import { fileURLToPath } from "node:url";
import {
    ProjectWorkspace,
    buildApiLookMessages,
    buildSystemPrompt,
    generateLibrary,
    kSystemPromptVersion,
    type CatalogEntry,
} from "../../../v2r/project/index.js";
import { decodePngToRgba8, encodeRgba8ToPng } from "../../../v2r/project/png.js";

const kTestsDir = dirname(fileURLToPath(import.meta.url));
const kRepoRoot = resolve(kTestsDir, "../../..");
const kSampleDir = resolve(kRepoRoot, "v2r/examples/d146-sample-project");
const kCliPath = resolve(kRepoRoot, "v2r/project/cli.mjs");

const kMockCatalog: readonly CatalogEntry[] = [
    {
        type: "GBufferRaster",
        desc: "Rasterized geometry buffer",
        params: { samplePattern: "Center" },
        fields: [
            { name: "cameraState", io: "in", optional: true },
            { name: "vbuffer", io: "out" },
            { name: "posW", io: "out" },
            { name: "normW", io: "out" },
        ],
    },
    {
        type: "DeferredLighting",
        desc: "Raster deferred direct lighting",
        params: { shadowMode: "ShadowMap", envLighting: true },
        fields: [
            { name: "vbuffer", io: "in" },
            { name: "shadowMap", io: "in", optional: true },
            { name: "color", io: "out" },
        ],
    },
    {
        type: "ToneMapper",
        desc: "HDR to display tone mapping",
        params: { operator: "Aces", exposureCompensation: 0.0 },
        fields: [
            { name: "src", io: "in" },
            { name: "dst", io: "out" },
        ],
    },
    {
        type: "CameraEdit",
        desc: "Camera pose override",
        params: { fovY: 45 },
        fields: [{ name: "cameraState", io: "out" }],
    },
    {
        type: "ObjectEdit",
        desc: "Geometry transform override",
        params: {},
        fields: [{ name: "state", io: "out" }],
    },
    {
        type: "BrokenPass",
        desc: "Should be skipped on createError",
        createError: "failed to construct",
    },
];

const tempDirs: string[] = [];

function makeTempProject(): string {
    const dir = mkdtempSync(resolve(tmpdir(), "a463-d146-"));
    tempDirs.push(dir);
    cpSync(kSampleDir, dir, { recursive: true });
    return dir;
}

afterEach(() => {
    while (tempDirs.length > 0) {
        rmSync(tempDirs.pop()!, { recursive: true, force: true });
    }
});

describe("A463 D146 library/, prompt, and look API attachment", () => {
    it("generates read-only library/ from catalog(), denies CameraEdit/ObjectEdit by default, and serves card/skill shortcuts", async () => {
        const dir = makeTempProject();
        const summary = generateLibrary(dir, kMockCatalog);

        expect(summary.cardCount).toBe(3);
        expect(summary.nodeTypes).toEqual(["DeferredLighting", "GBufferRaster", "ToneMapper"]);
        expect(existsSync(resolve(dir, "library/INDEX.md"))).toBe(true);
        expect(existsSync(resolve(dir, "library/TROUBLESHOOTING.md"))).toBe(true);
        expect(existsSync(resolve(dir, "library/template/README.md"))).toBe(true);
        expect(existsSync(resolve(dir, "library/template/ChannelMixExample.ts"))).toBe(true);
        expect(existsSync(resolve(dir, "library/template/ChannelMixExample.cs.slang"))).toBe(true);
        expect(existsSync(resolve(dir, "library/cards/CameraEdit.txt"))).toBe(false);
        expect(existsSync(resolve(dir, "library/cards/ObjectEdit.txt"))).toBe(false);

        const ws = new ProjectWorkspace(dir);

        // library/ is strictly read-only.
        const writeAttempt = await ws.writeFile("library/INDEX.md", "tampered");
        expect(writeAttempt.ok).toBe(false);
        expect(writeAttempt.errors[0]).toMatch(/read-only/i);

        // card and skill shortcuts read directly from library/.
        const card = ws.card("DeferredLighting");
        expect(card.ok).toBe(true);
        expect(card.content).toContain("DeferredLighting  (stage: lighting)");
        expect(card.content).toContain("inputs: vbuffer, shadowMap?");
        expect(card.content).toContain("outputs: color");
        expect(card.content).toContain('createPass(ctx.device, "DeferredLighting"');
        expect(card.content).not.toContain("ir_skeleton");

        const missingCard = ws.card("CameraEdit");
        expect(missingCard.ok).toBe(false);

        const skillList = ws.skill();
        expect(skillList.ok).toBe(true);
        expect(skillList.available).toContain("troubleshooting");
        expect(skillList.available).toContain("template");

        const trouble = ws.skill("troubleshooting");
        expect(trouble.ok).toBe(true);
        expect(trouble.content).toContain("Symptom -> Fix");

        // Explicit allowedNodeTypes can opt CameraEdit in when an item needs it.
        const allowedSummary = generateLibrary(dir, kMockCatalog, {
            allowedNodeTypes: ["GBufferRaster", "CameraEdit"],
        });
        expect(allowedSummary.nodeTypes).toEqual(["CameraEdit", "GBufferRaster"]);
        expect(existsSync(resolve(dir, "library/cards/DeferredLighting.txt"))).toBe(false);
        expect(existsSync(resolve(dir, "library/cards/CameraEdit.txt"))).toBe(true);
    });

    it("reads only catalogued sources and scans generated payloads", () => {
        const dir = makeTempProject();
        generateLibrary(dir, kMockCatalog);
        const ws = new ProjectWorkspace(dir);
        expect(ws.readPass("ToneMapper").content).toContain('registerRenderPass("ToneMapper"');
        expect(ws.readPass("../graph").ok).toBe(false);
        expect(ws.readPass("CameraEdit").ok).toBe(false);
        expect(ws.skill("slang-binding").ok).toBe(true);
        const raw = execFileSync(process.execPath, [kCliPath, dir, "read_pass", "ToneMapper"], { encoding: "utf8" });
        expect(JSON.parse(raw)).toEqual(ws.readPass("ToneMapper"));
        expect(() => generateLibrary(dir, [{ type: "Generic", desc: "fx/private/example" }])).toThrow(/private/);
    });

    it("maps compiler diagnostics and limits skill delivery across rounds", () => {
        const dir = makeTempProject();
        generateLibrary(dir, kMockCatalog);
        writeFileSync(resolve(dir, "passes/Example.cs.slang"), "// example");
        const ws = new ProjectWorkspace(dir);
        const shader = {
            stage: "execute",
            code: "SHADER_COMPILE_ERROR",
            text: "error[E30015]: undefined identifier\n --> Plugins/Example/Example.cs.slang:1:4",
        };
        const round = (errors: typeof shader[]) => ws.recordRunArtifacts({
            ok: false, wallMs: 1, outputs: [], structuredErrors: errors,
        });
        const first = round([shader, { ...shader, code: "WEBGPU_VALIDATION_ERROR" }, { ...shader, code: "SCENE_LOAD_ERROR" }]);
        expect(first.structuredErrors[0]).toMatchObject({ file: "passes/Example.cs.slang", line: 1, column: 4, hint: expect.any(String) });
        expect(first.skills.map(({ name }) => name)).toEqual(["slang-binding", "ports-wiring"]);
        expect(round([shader]).skills).toEqual([]);
        expect(round([{ ...shader, code: "ARGS_INVALID" }]).skills).toEqual([]);
        expect(round([shader]).skills[0]?.name).toBe("slang-binding");
    });

    it("crops CLI and API views to the same pixels without modifying the reference", () => {
        const dir = makeTempProject();
        const rel = "refs/crop.png";
        const original = encodeRgba8ToPng(new Uint8Array([9, 8, 7, 255, 1, 2, 3, 4]), 2, 1);
        writeFileSync(resolve(dir, rel), original);
        const ws = new ProjectWorkspace(dir);
        const api = ws.look(rel, { crop: [1, 0, 1, 1], attachImage: true });
        const cli = JSON.parse(execFileSync(process.execPath, [kCliPath, dir, "look", rel, "--crop", "1,0,1,1", "--attach"], { encoding: "utf8" }));
        expect(api).toMatchObject({ ok: true, width: 1, height: 1, image: cli.image });
        expect(cli.stats).toBeUndefined();
        expect([...decodePngToRgba8(Buffer.from(cli.image.data, "base64")).data]).toEqual([1, 2, 3, 4]);
        expect(readFileSync(resolve(dir, rel))).toEqual(original);
        expect(ws.look(rel, { crop: [2, 0, 1, 1] }).ok).toBe(false);
    });

    it("asks the driver to list ports without producing a round", async () => {
        const dir = makeTempProject();
        let request: Record<string, unknown> | undefined;
        const server = createServer(async (req, res) => {
            const chunks = [];
            for await (const chunk of req) chunks.push(chunk);
            request = JSON.parse(Buffer.concat(chunks).toString());
            res.end(JSON.stringify({ out: { ok: true, ports: ["Grade.dst"] } }));
        });
        await new Promise<void>((ready) => server.listen(0, "127.0.0.1", ready));
        try {
            const address = server.address();
            if (!address || typeof address === "string") throw new Error("Missing driver socket");
            const { stdout } = await promisify(execFile)(process.execPath, [
                kCliPath, dir, "inspect", "--driver", `http://127.0.0.1:${address.port}`,
            ]);
            expect(request?.listPorts).toBe(true);
            expect(JSON.parse(stdout)).toMatchObject({ ok: true, ports: ["Grade.dst"] });
            expect(existsSync(resolve(dir, "artifacts/r01"))).toBe(false);
        } finally {
            server.close();
        }
    });

    it("builds a clean D146 system prompt from the old core without JSON-IR remnants", () => {
        const dir = makeTempProject();
        const ws = new ProjectWorkspace(dir);
        const prompt = buildSystemPrompt(ws.manifest, { maxRounds: 8, maxToolCalls: 40 });

        expect(prompt).toContain(kSystemPromptVersion);
        expect(prompt).toContain("transfer the visual effect");
        expect(prompt).toContain("buildGraph(ctx: GraphContext): RenderGraph");
        expect(prompt).toContain("Stage order");
        expect(prompt).toContain("Port rules");
        expect(prompt).toContain("editableScope.mode`: `params_only`");
        expect(prompt).toContain("library/INDEX.md");
        // No JSON-IR or old harness remnants:
        expect(prompt).not.toContain("ir_skeleton");
        expect(prompt).not.toContain("@v2r/graph");
        expect(prompt).not.toContain("lib_types");
        expect(prompt).not.toContain("Recover the render program");
    });

    it("attaches base64 PNG images in look for API models, builds multimodal messages, and logs deliveries", () => {
        const dir = makeTempProject();
        const ws = new ProjectWorkspace(dir);

        // 0. Plain look on ref keeps exact backwards-compatible view-only keys.
        const plainRef = ws.look("refs/style_ref.png");
        expect(plainRef.ok).toBe(true);
        if (plainRef.ok) {
            expect(Object.keys(plainRef).sort()).toEqual(["absolutePath", "height", "kind", "ok", "path", "width"]);
        }

        // 1. Inspect ref image with attachImage=true (view-only: no stats, image attached + logged).
        const refRes = ws.look("refs/style_ref.png", { attachImage: true, toolCallId: "call_ref_1" });
        expect(refRes.ok).toBe(true);
        if (!refRes.ok) return;
        expect(refRes.kind).toBe("ref");
        expect("stats" in refRes).toBe(false);
        expect(refRes.image?.mediaType).toBe("image/png");
        expect(refRes.image?.encoding).toBe("base64");
        const rawRefBytes = readFileSync(resolve(dir, "refs/style_ref.png"));
        expect(Buffer.from(refRes.image!.data, "base64").equals(rawRefBytes)).toBe(true);
        expect(refRes.delivery?.attached).toBe(true);
        expect(refRes.delivery?.byteLength).toBe(rawRefBytes.byteLength);
        expect(refRes.delivery?.toolCallId).toBe("call_ref_1");

        const apiMsgs = buildApiLookMessages("call_ref_1", refRes);
        expect(apiMsgs).toHaveLength(2);
        expect(apiMsgs[0]!.role).toBe("tool");
        expect(typeof apiMsgs[0]!.content).toBe("string");
        expect(apiMsgs[0]!.content as string).not.toContain(refRes.image!.data);
        expect(apiMsgs[1]!.role).toBe("user");
        const parts = apiMsgs[1]!.content as readonly { type: string; image_url?: { url: string } }[];
        expect(parts[1]!.type).toBe("image_url");
        expect(parts[1]!.image_url!.url.startsWith("data:image/png;base64,")).toBe(true);

        // 2. Record an artifact round and verify CLI `look --attach`, `card`, and `skill`.
        generateLibrary(dir, kMockCatalog);
        const rgba = new Float32Array(4 * 4 * 4).fill(0.5);
        const run = ws.recordRunArtifacts({
            ok: true,
            wallMs: 12,
            outputs: [{ name: "Grade.dst", width: 4, height: 4, rgba }],
        });
        const artPath = run.outputs[0]!.path;

        const cliLookRaw = execFileSync(
            process.execPath,
            [kCliPath, dir, "look", artPath, "--attach", "--tool-call-id", "call_art_2"],
            { encoding: "utf8" },
        );
        const cliLook = JSON.parse(cliLookRaw);
        expect(cliLook.ok).toBe(true);
        expect(cliLook.kind).toBe("artifact");
        expect(cliLook.stats.nonFiniteCount).toBe(0);
        expect(cliLook.image.mediaType).toBe("image/png");
        expect(cliLook.delivery.attached).toBe(true);
        expect(cliLook.delivery.toolCallId).toBe("call_art_2");

        const cliCard = JSON.parse(
            execFileSync(process.execPath, [kCliPath, dir, "card", "ToneMapper"], { encoding: "utf8" }),
        );
        expect(cliCard.ok).toBe(true);
        expect(cliCard.content).toContain("ToneMapper  (stage: tone)");

        const cliSkill = JSON.parse(
            execFileSync(process.execPath, [kCliPath, dir, "skill", "template"], { encoding: "utf8" }),
        );
        expect(cliSkill.ok).toBe(true);
        expect(cliSkill.content).toContain("Custom Render Pass Template");

        // Verify artifacts/look-log.jsonl recorded both deliveries cleanly.
        const logLines = readFileSync(resolve(dir, "artifacts/look-log.jsonl"), "utf8")
            .trim()
            .split("\n")
            .map((l) => JSON.parse(l));
        expect(logLines).toHaveLength(2);
        expect(logLines[0].path).toBe("refs/style_ref.png");
        expect(logLines[0].attached).toBe(true);
        expect(logLines[1].path).toBe(artPath);
        expect(logLines[1].toolCallId).toBe("call_art_2");

        // Verify CLI blocks writes to library/.
        let writeBlocked = false;
        try {
            execFileSync(process.execPath, [kCliPath, dir, "write", "library/INDEX.md"], {
                input: "hack",
                encoding: "utf8",
                stdio: ["pipe", "pipe", "pipe"],
            });
        } catch {
            writeBlocked = true;
        }
        expect(writeBlocked).toBe(true);
    });
});
