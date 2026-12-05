/**
 * A244: TextureManager has ONE analysis path (TextureAnalyzer on the GPU). The old VideoFrame readback skipped
 * silently without VideoFrame, swallowed every exception, dropped YUV frames, and analyze() fell back to a 2D canvas
 * getImageData that can read transparent black under GPU pressure (the same scene then folded 15, 11 or 9 textures).
 * These CPU tests pin the absence of every fallback: nothing here has a VideoFrame, a canvas or a GPU.
 */

import { describe, expect, it } from "vitest";
import type { Device } from "../src/Core/API/Device.js";
import { RuntimeError } from "../src/Core/Error.js";
import { TextureManager } from "../src/Scene/Material/TextureManager.js";

const bitmap = (width: number, height: number) => ({ width, height }) as unknown as ImageBitmap;

/** A device that can only answer the checks made before any GPU object exists. */
function stubDevice(opts: { lost?: boolean; maxDim?: number } = {}): Device {
    const lost = opts.lost ? Promise.resolve({ reason: "unknown", message: "stub" }) : new Promise<never>(() => {});
    return { gpuDevice: { lost, limits: { maxTextureDimension2D: opts.maxDim ?? 8192 } } } as unknown as Device;
}

describe("TextureManager analysis (A244)", () => {
    it("analyze() of an image that was not analysed is a named error, not a canvas read", () => {
        const tm = new TextureManager();
        const id = tm.addTexture({ bitmap: bitmap(4, 4), srgb: true });
        expect(() => tm.analyze(id)).toThrow(RuntimeError);
        expect(() => tm.analyze(id)).toThrow(`TextureManager: texture ${id} has not been analysed; await prepareAnalyses(device) first`);
        expect(tm.analyze(id + 1)).toBeNull();
    });

    it("getAlphaRange() is null until analysed (native: full range), and never reads the image", () => {
        const tm = new TextureManager();
        const id = tm.addTexture({ bitmap: bitmap(4, 4), srgb: false });
        expect(tm.getAlphaRange(id)).toBeNull();
    });

    it("prepareAnalyses rejects an image with no texels (closed bitmap) instead of skipping it", async () => {
        const tm = new TextureManager();
        const id = tm.addTexture({ bitmap: bitmap(0, 0), srgb: true });
        await expect(tm.prepareAnalyses(stubDevice())).rejects.toThrow(`TextureManager: texture ${id} has no texels (0x0; a closed or empty image)`);
    });

    it("prepareAnalyses rejects an image over the device's 2D limit", async () => {
        const tm = new TextureManager();
        const id = tm.addTexture({ bitmap: bitmap(300, 20), srgb: true });
        await expect(tm.prepareAnalyses(stubDevice({ maxDim: 256 }))).rejects.toThrow(`TextureManager: texture ${id} (300x20) exceeds the device's 2D texture limit 256`);
    });

    it("prepareAnalyses on a lost device is a named error", async () => {
        const tm = new TextureManager();
        tm.addTexture({ bitmap: bitmap(4, 4), srgb: true });
        await expect(tm.prepareAnalyses(stubDevice({ lost: true }))).rejects.toThrow("TextureManager: GPU device lost before analysing 1 texture(s)");
    });

    it("prepareAnalyses names an unknown texture ID", async () => {
        const tm = new TextureManager();
        await expect(tm.prepareAnalyses(stubDevice(), [3])).rejects.toThrow("TextureManager: prepareAnalyses: no texture 3");
    });

    it("works without VideoFrame or OffscreenCanvas in the environment (nothing reads them)", async () => {
        expect(typeof VideoFrame).toBe("undefined");
        const tm = new TextureManager();
        await expect(tm.prepareAnalyses(stubDevice(), [])).resolves.toBeUndefined();
    });
});
