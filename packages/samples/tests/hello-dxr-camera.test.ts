import { afterEach, describe, expect, it, vi } from "vitest";
import { Camera, ComputePass, DefineList, runSceneScript, type Scene } from "@web-falcor/falcor";
import { HelloDXR } from "../src/HelloDXR.js";

vi.mock("@web-falcor/falcor", async (importOriginal) => ({
    ...await importOriginal<typeof import("@web-falcor/falcor")>(),
    isScriptingInitialized: () => true,
    runSceneScript: vi.fn(),
}));

afterEach(() => {
    vi.restoreAllMocks();
    vi.unstubAllGlobals();
    vi.mocked(runSceneScript).mockReset();
});

async function loadWithBounds(worldBounds: Scene["worldBounds"]) {
    vi.stubGlobal("fetch", vi.fn(async () => new Response("# Synthetic scene")));
    vi.spyOn(ComputePass, "create").mockReturnValue({} as ComputePass);
    const camera = new Camera();
    const scene = { worldBounds, camera, cameraSpeed: 0, getSceneDefines: () => new DefineList() };
    vi.mocked(runSceneScript).mockResolvedValue(scene as Scene);
    const app: HelloDXR = Object.assign(Object.create(HelloDXR.prototype), {
        getDevice: vi.fn(),
        getTargetFbo: () => ({ width: 256, height: 192 }),
        createRasterProgram: vi.fn(),
    });

    await app.loadScene("/fixtures/synthetic.pyscene");
    return scene;
}

describe("HelloDXR camera framing", () => {
    it.each([0, 0.001])("builds an invertible, forward depth range for bounds of extent %s", async (extent) => {
        const { camera } = await loadWithBounds({ min: [0, 0, 0], max: [extent, 0, 0] });
        const { nearZ, farZ, invViewProj } = camera.getData();
        expect(nearZ).toBeGreaterThan(0);
        expect(farZ).toBeGreaterThan(nearZ);
        expect(invViewProj.data.every(Number.isFinite)).toBe(true);
    });

    it("keeps the normal scene-scaled camera settings", async () => {
        const { camera, cameraSpeed } = await loadWithBounds({ min: [-1, 0, 0], max: [1, 0, 0] });
        const { nearZ, farZ, aspectRatio } = camera.getData();
        expect([nearZ, farZ, aspectRatio, cameraSpeed]).toEqual([0.1, 10, 4 / 3, 0.25]);
    });
});
