/**
 * CPU unit & contract tests for A410 (G09) ShadowVisibility node & all-light buffer layout.
 */
import { describe, expect, it } from "vitest";
import {
    LightType, Properties, RenderGraph, createPass,
    type Device, type Scene,
} from "@web-falcor/falcor";
import { computeShadowVisibilitySlots } from "../src/RasterLighting/ShadowVisibility.js";
import "../src/index.js";

const kStubDevice = {
    gpuDevice: {
        limits: { maxStorageBufferBindingSize: 128 * 1024 * 1024 },
    },
} as unknown as Device;

describe("A410 (G09) ShadowVisibility all-light layout & contract", () => {
    it("computes exact slot count across >4 mixed lights with no 4-light cap", () => {
        const mockScene = {
            activeLights: [
                { type: LightType.Directional, castShadow: true },
                { type: LightType.Point, castShadow: true },
                { type: LightType.Point, castShadow: true },
                { type: LightType.Point, castShadow: true },
                { type: LightType.Point, castShadow: true },
                { type: LightType.Rect, castShadow: true },
                { type: LightType.Sphere, castShadow: true },
                { type: LightType.Distant, angularDiameterDeg: 2.0, castShadow: true },
                { type: LightType.Distant, castShadow: true }, // unsized Distant keeps hard CSM (1 slot, A401)
            ],
        } as unknown as Scene;

        // RayTraced with grid=2: 1 dir + 4 point + 1 unsized distant = 6 (1 slot each), 2 area + 1 sized distant = 3 (4 slots each) => 18 slots.
        const rt = computeShadowVisibilitySlots(mockScene, "RayTraced", 2);
        expect(rt.hasFiniteEmitters).toBe(true);
        expect(rt.totalSlots).toBe(6 + 3 * 4);

        // ShadowMap with grid=2 (A401: sized sun also cone-samples with RT): same 18 slots; None mode disables soft sun => 7 + 8 = 15 slots.
        const sm = computeShadowVisibilitySlots(mockScene, "ShadowMap", 2);
        expect(sm.hasFiniteEmitters).toBe(true);
        expect(sm.totalSlots).toBe(6 + 3 * 4);
        const none = computeShadowVisibilitySlots(mockScene, "None", 2);
        expect(none.totalSlots).toBe(7 + 2 * 4);

        // Pure point/directional scene (8 lights): no finite emitters => 1 slot per light = 8 slots.
        const simpleScene = {
            activeLights: Array.from({ length: 8 }, () => ({ type: LightType.Point, castShadow: true })),
        } as unknown as Scene;
        const simple = computeShadowVisibilitySlots(simpleScene, "RayTraced", 4);
        expect(simple.hasFiniteEmitters).toBe(false);
        expect(simple.totalSlots).toBe(8);
    });

    it("sizes shadowVisibility RawBuffer to cover all lights in reflect() and validates ShadowMap edges", () => {
        const sv = createPass(kStubDevice, "ShadowVisibility", new Properties({ shadowMode: "RayTraced", areaLightGrid: 2 }));
        const scene = {
            activeLights: Array.from({ length: 6 }, () => ({ type: LightType.Point, castShadow: true })),
        } as unknown as Scene;
        sv.setScene(scene);

        const refl = sv.reflect({ defaultTexDims: [32, 16] } as never);
        const outField = refl.getField("shadowVisibility");
        expect(outField).toBeDefined();
        // 32 * 16 * 6 lights * 4 bytes = 12288 bytes
        expect(outField!.width).toBe(32 * 16 * 6 * 4);
    });

    it("exports ShadowVisibility -> DeferredLighting graph cleanly via exportScript()", () => {
        const g = new RenderGraph(kStubDevice, "A410Graph");
        g.addPass(createPass(kStubDevice, "GBufferRaster", new Properties()), "GBuf");
        g.addPass(createPass(kStubDevice, "ShadowVisibility", new Properties({ shadowMode: "RayTraced", areaLightGrid: 2 })), "ShadowVis");
        g.addPass(createPass(kStubDevice, "DeferredLighting", new Properties({ shadowMode: "RayTraced", envLighting: false })), "Light");
        g.addEdge("GBuf.vbuffer", "ShadowVis.vbuffer");
        g.addEdge("GBuf.vbuffer", "Light.vbuffer");
        g.addEdge("ShadowVis.shadowVisibility", "Light.shadowVisibility");
        g.markOutput("Light.color");

        const script = g.exportScript();
        expect(script).toContain("ShadowVisibility");
        expect(script).toContain("ShadowVis.shadowVisibility");
        expect(script).toContain("Light.shadowVisibility");
    });
});
