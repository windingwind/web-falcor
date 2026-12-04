/**
 * A186: RTXDI.updateLights checks the light-info allocation against the device binding limit before changing
 * any state, so a rejected update leaves the bound buffers and offsets consistent for later frames.
 */

import { describe, expect, it, vi } from "vitest";
import { RTXDI, kDefaultRTXDIOptions, rtxdiLightInfoBytes } from "../src/Rendering/RTXDI/RTXDI.js";
import { LightType } from "../src/Scene/SceneData.js";

type Internals = {
    device: unknown; scene: unknown; options: typeof kDefaultRTXDIOptions; needsLightUpdate: boolean;
    prevEmissiveLightCount: number; prevLocalAnalyticLightCount: number;
    localAnalyticLightCount: number; infiniteAnalyticLightCount: number; emissiveLightCount: number; envLightPresent: boolean;
    compactLightOffset: number; analyticLightIDBuffer: unknown; lightInfoBuffer: unknown;
    updateLights(ctx: unknown): void;
};

function makeRtxdi(maxBinding: number, emissiveTriangles: number): Internals {
    const r = Object.create(RTXDI.prototype) as Internals;
    r.device = { gpuDevice: { limits: { maxStorageBufferBindingSize: maxBinding, maxBufferSize: maxBinding } } };
    r.scene = {
        activeLights: [{ type: LightType.Point }, { type: LightType.Directional }],
        useEmissiveLights: true, emissiveActiveTriangleCount: emissiveTriangles, useEnvLight: false,
    };
    r.options = { ...kDefaultRTXDIOptions, presampledTileCount: 2, presampledTileSize: 4 };
    r.needsLightUpdate = true;
    r.prevEmissiveLightCount = -1; r.prevLocalAnalyticLightCount = -1;
    r.localAnalyticLightCount = 0; r.infiniteAnalyticLightCount = 0; r.emissiveLightCount = 0; r.envLightPresent = false;
    r.compactLightOffset = 1;
    r.analyticLightIDBuffer = { tag: "old-ids" };
    r.lightInfoBuffer = { tag: "old-info" };
    return r;
}

describe("A186: RTXDI.updateLights binding-limit check", () => {
    it("throws the explicit error before allocating or changing offsets and counts", () => {
        // 100 emissive + 1 point + 1 directional = 102 lights; 2 x 4 tiles -> (102 + 32) * 32 = 4288 bytes.
        expect(rtxdiLightInfoBytes(102, 2, 4)).toBe(4288);
        const r = makeRtxdi(4287, 100);
        const ids = r.analyticLightIDBuffer, info = r.lightInfoBuffer;
        expect(() => r.updateLights({})).toThrow(/needs 4288 bytes; this device binds at most 4287/);
        expect(r.compactLightOffset).toBe(1);
        expect(r.analyticLightIDBuffer).toBe(ids);
        expect(r.lightInfoBuffer).toBe(info);
        expect([r.localAnalyticLightCount, r.infiniteAnalyticLightCount, r.emissiveLightCount, r.envLightPresent]).toEqual([0, 0, 0, false]);
        expect(r.needsLightUpdate).toBe(true);
    });

    it("allocates and publishes the light-info buffer when 4288 bytes exactly fit", () => {
        const r = makeRtxdi(4288, 100);
        const createBuffer = vi.fn(() => ({}));
        const dispatch = vi.fn();
        const lightUpdater: Record<string, unknown> = {};
        Object.assign(r.device as object, {
            renderContext: { updateBuffer: vi.fn() },
            gpuDevice: {
                limits: { maxStorageBufferBindingSize: 4288, maxBufferSize: 4288 },
                createBuffer,
                createTexture: vi.fn(() => ({})),
            },
        });
        Object.assign(r.scene as object, { bindShaderData: vi.fn() });
        Object.assign(r, {
            updateLightsPass: { getRootVar: () => ({ gLightUpdater: lightUpdater }), execute: dispatch },
            generateMips: vi.fn(),
        });
        vi.stubGlobal("GPUBufferUsage", { COPY_SRC: 4, COPY_DST: 8, STORAGE: 128 });
        vi.stubGlobal("GPUTextureUsage", { COPY_SRC: 1, COPY_DST: 2, TEXTURE_BINDING: 4, STORAGE_BINDING: 8, RENDER_ATTACHMENT: 16 });
        try {
            r.updateLights({ clearTexture: vi.fn() });
        } finally {
            vi.unstubAllGlobals();
        }
        expect(createBuffer).toHaveBeenCalledWith(expect.objectContaining({ label: "RTXDI::lightInfo", size: 4288 }));
        expect(lightUpdater.lightInfo).toBe(r.lightInfoBuffer);
        expect(r.compactLightOffset).toBe(102);
        expect(dispatch).toHaveBeenCalledOnce();
        expect(r.needsLightUpdate).toBe(false);
    });
});
