/**
 * A186 Step 1 CPU tests: PathTracer & MinimalPathTracer bounce semantics,
 * decoupled transmission bounce budget, and atomic setProperties() with unknown-key rejection.
 * (maxTransparentBounces lands with its shader consumer in Step 2 to avoid a V2 dead property.)
 */

import { describe, expect, it } from "vitest";
import { Properties, RenderGraph, createPass, rtxdiLightInfoBytes, type Device } from "@web-falcor/falcor";
import "../src/index.js";

const kStubDevice = {} as Device;

describe("A186 Step 1: PathTracer bounce semantics & properties", () => {
    it("always exports RGBA32F and rejects compact sample formats atomically", () => {
        const pt = createPass(kStubDevice, "PathTracer", new Properties());
        expect(pt.getProperties().toJSON()["colorFormat"]).toBe("RGBA32F");
        pt.setProperties(new Properties({ colorFormat: 0, samplesPerPixel: 4 }));
        pt.setProperties(new Properties({ colorFormat: "RGBA32F" }));
        const previous = pt.getProperties().toJSON();
        for (const colorFormat of ["LogLuvHDR", 1]) {
            expect(() => pt.setProperties(new Properties({ colorFormat, samplesPerPixel: 16 }))).toThrow(/colorFormat.*RGBA32F/);
            expect(pt.getProperties().toJSON()).toEqual(previous);
        }
    });

    it.each([1, 2, 3, 4])("inherits every omitted per-type cap from generator total %i", (total) => {
        const pt = createPass(kStubDevice, "PathTracer", new Properties({ samplesPerPixel: 1, maxSurfaceBounces: total }));
        expect(pt.getProperties().toJSON()).toMatchObject({
            maxSurfaceBounces: total,
            maxDiffuseBounces: total,
            maxSpecularBounces: total,
            maxTransmissionBounces: total,
        });
    });

    it.each([2, 0])("keeps scene_edit_shading's authored diffuse cap %i in a partial dictionary", (diffuse) => {
        const params = { maxSurfaceBounces: 2, maxDiffuseBounces: diffuse };
        const pt = createPass(kStubDevice, "PathTracer", new Properties(params));
        expect(pt.getProperties().toJSON()).toMatchObject({
            ...params,
            maxSpecularBounces: 2,
            maxTransmissionBounces: 2,
        });

        // The recipe also explicitly disables both these lobes.
        const recipe = { ...params, maxSpecularBounces: 0, maxTransmissionBounces: 0 };
        const replay = createPass(kStubDevice, "PathTracer", new Properties(recipe));
        expect(replay.getProperties().toJSON()).toMatchObject(recipe);
    });

    it("inherits omitted caps on an explicit live total and preserves caps when the total is omitted", () => {
        const pt = createPass(kStubDevice, "PathTracer", new Properties({
            maxSurfaceBounces: 1, maxDiffuseBounces: 0, maxTransmissionBounces: 12,
        }));
        pt.setProperties(new Properties({ maxSurfaceBounces: 4, maxDiffuseBounces: 0 }));
        const caps = { maxSurfaceBounces: 4, maxDiffuseBounces: 0, maxSpecularBounces: 4, maxTransmissionBounces: 4 };
        expect(pt.getProperties().toJSON()).toMatchObject(caps);

        pt.setProperties(new Properties({ samplesPerPixel: 2 }));
        expect(pt.getProperties().toJSON()).toMatchObject({ ...caps, samplesPerPixel: 2 });
    });

    it("derives the default total from the transmission cap and rejects invalid cap edits atomically", () => {
        const pt = createPass(kStubDevice, "PathTracer", new Properties());
        const defaults = pt.getProperties().toJSON();
        expect(defaults).toMatchObject({
            maxSurfaceBounces: 12,
            maxDiffuseBounces: 3,
            maxSpecularBounces: 3,
            maxTransmissionBounces: 12,
        });

        expect(() => pt.setProperties(new Properties({ maxSurfaceBounces: 4, maxTransmissionBounces: -1 }))).toThrow(
            /maxTransmissionBounces/,
        );
        expect(pt.getProperties().toJSON()).toEqual(defaults);
    });

    it.each([
        [5, 1, 2, 5],
        [2, 6, 1, 6],
        [2, 1, 40, 40],
        [0, 0, 0, 0],
    ])("derives the total from caps %i/%i/%i", (diffuse, specular, transmission, total) => {
        const caps = { maxDiffuseBounces: diffuse, maxSpecularBounces: specular, maxTransmissionBounces: transmission };
        const pt = createPass(kStubDevice, "PathTracer", new Properties(caps));
        expect(pt.getProperties().toJSON()).toMatchObject({ ...caps, maxSurfaceBounces: total });
    });

    it("keeps an explicit hard total independently of higher per-type caps", () => {
        const caps = { maxSurfaceBounces: 1, maxDiffuseBounces: 4, maxSpecularBounces: 5, maxTransmissionBounces: 8 };
        const pt = createPass(kStubDevice, "PathTracer", new Properties(caps));
        expect(pt.getProperties().toJSON()).toMatchObject(caps);

        pt.setProperties(new Properties({ maxDiffuseBounces: 6 }));
        expect(pt.getProperties().toJSON()).toMatchObject({ ...caps, maxDiffuseBounces: 6 });

        const edit = { maxSurfaceBounces: 0, maxSpecularBounces: 2 };
        pt.setProperties(new Properties(edit));
        expect(pt.getProperties().toJSON()).toMatchObject({
            ...edit, maxDiffuseBounces: 0, maxTransmissionBounces: 0,
        });
    });

    it("defaults to Tiny Uniform and round-trips every explicit generator through the PathTracer factory", () => {
        const pathTracer = createPass(kStubDevice, "PathTracer", new Properties());
        const graph = new RenderGraph(kStubDevice, "A219SamplerRecipe");
        graph.addPass(pathTracer, "Trace");
        expect(pathTracer.getProperties().toJSON()["sampleGenerator"]).toBe(0);
        for (const sampleGenerator of [0, 1, 2]) {
            pathTracer.setProperties(new Properties({ sampleGenerator }));
            const exported = pathTracer.getProperties();
            expect(exported.toJSON()["sampleGenerator"]).toBe(sampleGenerator);
            expect(graph.exportScript()).toContain(`"sampleGenerator": ${sampleGenerator}`);
            const replayed = createPass(kStubDevice, "PathTracer", exported);
            expect(replayed.getProperties().toJSON()).toEqual(exported.toJSON());
        }
    });

    it("rejects unsupported sampleGenerator values and malformed options before changing anything", () => {
        const pt = createPass(kStubDevice, "PathTracer", new Properties());
        const before = pt.getProperties().toJSON();
        const bad: Record<string, unknown>[] = [
            { maxDiffuseBounces: 1, sampleGenerator: 3 },
            { maxDiffuseBounces: 1, sampleGenerator: "TinyUniform" },
            { maxDiffuseBounces: 1, misHeuristic: "Bogus" },
            { maxDiffuseBounces: 1, colorFormat: 7 },
            { maxDiffuseBounces: 1, outputSize: "Huge" },
            { maxDiffuseBounces: 1, fixedOutputSize: [64] },
            { maxDiffuseBounces: 1, RTXDIOptions: "fast" },
            { maxDiffuseBounces: 1, lightBVHOptions: [] },
            { maxDiffuseBounces: 1, lightBVHOptions: { buildOptions: { splitHeuristicSelection: "Median" } } },
            { maxDiffuseBounces: 1, lightBVHOptions: { solidAngleBoundMethod: "Wide" } },
            { maxDiffuseBounces: 1, primaryLodMode: "Trilinear" },
        ];
        for (const props of bad) {
            expect(() => pt.setProperties(new Properties(props as never)), JSON.stringify(props)).toThrow();
            expect(pt.getProperties().toJSON()).toEqual(before);
        }
    });

    it("validates nested RTXDIOptions / lightBVHOptions fields and own enum membership atomically", () => {
        const pt = createPass(kStubDevice, "PathTracer", new Properties({ emissiveSampler: "LightBVH" }));
        const before = pt.getProperties().toJSON();
        const bad: Record<string, unknown>[] = [
            { maxDiffuseBounces: 1, RTXDIOptions: { biasCorrection: "Bogus" } },
            { maxDiffuseBounces: 1, RTXDIOptions: { biasCorrection: 4 } },
            { maxDiffuseBounces: 1, RTXDIOptions: { mode: "Fast" } },
            { maxDiffuseBounces: 1, RTXDIOptions: { presampledTileCount: 0 } },
            { maxDiffuseBounces: 1, RTXDIOptions: { localLightCandidateCount: 2.5 } },
            { maxDiffuseBounces: 1, RTXDIOptions: { normalThreshold: 2 } },
            { maxDiffuseBounces: 1, RTXDIOptions: { rayEpsilon: Number.NaN } },
            { maxDiffuseBounces: 1, RTXDIOptions: { testCandidateVisibility: 1 } },
            { maxDiffuseBounces: 1, RTXDIOptions: { unknownKey: 1 } },
            { maxDiffuseBounces: 1, lightBVHOptions: { buildOptions: { binCount: 0 } } },
            { maxDiffuseBounces: 1, lightBVHOptions: { buildOptions: { maxTriangleCountPerLeaf: 0 } } },
            { maxDiffuseBounces: 1, lightBVHOptions: { buildOptions: { volumeEpsilon: -1 } } },
            { maxDiffuseBounces: 1, lightBVHOptions: { buildOptions: { allowRefitting: "yes" } } },
            { maxDiffuseBounces: 1, lightBVHOptions: { buildOptions: { toString: true } } },
            { maxDiffuseBounces: 1, lightBVHOptions: { useBoundingCone: 0 } },
            { maxDiffuseBounces: 1, lightBVHOptions: { solidAngleBoundMethod: "toString" } },
            { maxDiffuseBounces: 1, lightBVHOptions: { bogus: true } },
            { maxDiffuseBounces: 1, emissiveSampler: "toString" },
            { maxDiffuseBounces: 1, emissiveSampler: "constructor" },
        ];
        for (const props of bad) {
            expect(() => pt.setProperties(new Properties(props as never)), JSON.stringify(props)).toThrow();
            expect(pt.getProperties().toJSON()).toEqual(before);
        }
        // Valid nested values round-trip (biasCorrection accepted by name or index, serialized by name).
        pt.setProperties(new Properties({ RTXDIOptions: { biasCorrection: 2, mode: "SpatialResampling" }, lightBVHOptions: { buildOptions: { binCount: 8 } } } as never));
        const json = pt.getProperties().toJSON() as Record<string, Record<string, unknown>>;
        expect(json["RTXDIOptions"]!["biasCorrection"]).toBe("Pairwise");
        expect(json["RTXDIOptions"]!["mode"]).toBe("SpatialResampling");
        expect((json["lightBVHOptions"]!["buildOptions"] as Record<string, unknown>)["binCount"]).toBe(8);
    });

    it("rebuilds the live RTXDI and LightBVH samplers when their options change (hot edits)", () => {
        const pt = createPass(kStubDevice, "PathTracer", new Properties({ emissiveSampler: "LightBVH", useRTXDI: true }));
        const live = pt as unknown as { rtxdi: unknown; lightBVHSampler: unknown };
        const sentinelRtxdi = { tag: "rtxdi" }, sentinelBvh = { tag: "bvh" };
        live.rtxdi = sentinelRtxdi;
        live.lightBVHSampler = sentinelBvh;
        // Unrelated or identical edits keep both instances.
        pt.setProperties(new Properties({ maxDiffuseBounces: 2 }));
        pt.setProperties(new Properties({ RTXDIOptions: { biasCorrection: "Basic" }, lightBVHOptions: { buildOptions: { binCount: 16 } } } as never));
        expect(live.rtxdi).toBe(sentinelRtxdi);
        expect(live.lightBVHSampler).toBe(sentinelBvh);
        // A changed RTXDI option drops only the RTXDI instance (execute() rebuilds it from the new options).
        pt.setProperties(new Properties({ RTXDIOptions: { localLightCandidateCount: 4 } } as never));
        expect(live.rtxdi).toBeNull();
        expect(live.lightBVHSampler).toBe(sentinelBvh);
        // A changed LightBVH option drops the LightBVH sampler.
        live.rtxdi = sentinelRtxdi;
        pt.setProperties(new Properties({ lightBVHOptions: { buildOptions: { binCount: 8 } } } as never));
        expect(live.lightBVHSampler).toBeNull();
        expect(live.rtxdi).toBe(sentinelRtxdi);
        // A rejected update keeps the live instances.
        live.lightBVHSampler = sentinelBvh;
        expect(() => pt.setProperties(new Properties({ lightBVHOptions: { buildOptions: { binCount: 0 } }, RTXDIOptions: { biasCorrection: "Bogus" } } as never))).toThrow();
        expect(live.rtxdi).toBe(sentinelRtxdi);
        expect(live.lightBVHSampler).toBe(sentinelBvh);
    });

    it("bounds nested options by their downstream limits (GPU scalar types, leaf packing, buffers, dispatch)", () => {
        const pt = createPass(kStubDevice, "PathTracer", new Properties({ emissiveSampler: "LightBVH", useRTXDI: true }));
        const live = pt as unknown as { rtxdi: unknown; lightBVHSampler: unknown };
        const sentinelRtxdi = { tag: "rtxdi" }, sentinelBvh = { tag: "bvh" };
        live.rtxdi = sentinelRtxdi;
        live.lightBVHSampler = sentinelBvh;
        const before = pt.getProperties().toJSON();
        const bad: Record<string, unknown>[] = [
            { maxDiffuseBounces: 1, lightBVHOptions: { buildOptions: { maxTriangleCountPerLeaf: 17 } } }, // LightBVHTypes: 4-bit leaf count
            { maxDiffuseBounces: 1, lightBVHOptions: { buildOptions: { binCount: 4294967296 } } },
            { maxDiffuseBounces: 1, lightBVHOptions: { buildOptions: { binCount: 65537 } } },
            { maxDiffuseBounces: 1, RTXDIOptions: { localLightCandidateCount: 4294967296 } }, // uint in RTXDI.slang
            { maxDiffuseBounces: 1, RTXDIOptions: { maxHistoryLength: 2 ** 40 } },
            { maxDiffuseBounces: 1, RTXDIOptions: { rayEpsilon: 1e100 } }, // float in RTXDI.slang
            { maxDiffuseBounces: 1, RTXDIOptions: { samplingRadius: 3.5e38 } },
            { maxDiffuseBounces: 1, RTXDIOptions: { presampledTileCount: 65536 } }, // dispatch dimension
            { maxDiffuseBounces: 1, RTXDIOptions: { presampledTileCount: 4096, presampledTileSize: 4096 } }, // 2 GiB of light tiles
        ];
        for (const props of bad) {
            expect(() => pt.setProperties(new Properties(props as never)), JSON.stringify(props)).toThrow();
            expect(pt.getProperties().toJSON()).toEqual(before);
            expect(live.rtxdi).toBe(sentinelRtxdi);
            expect(live.lightBVHSampler).toBe(sentinelBvh);
        }
        // The limits themselves are accepted.
        pt.setProperties(new Properties({ lightBVHOptions: { buildOptions: { maxTriangleCountPerLeaf: 16, binCount: 65536 } }, RTXDIOptions: { localLightCandidateCount: 4294967295, rayEpsilon: 3.4e38 } } as never));
        const json = pt.getProperties().toJSON() as Record<string, Record<string, unknown>>;
        expect((json["lightBVHOptions"]!["buildOptions"] as Record<string, unknown>)["maxTriangleCountPerLeaf"]).toBe(16);
        expect(json["RTXDIOptions"]!["localLightCandidateCount"]).toBe(4294967295);
    });

    it("validates RTXDI resources against the WebGPU default limits on every device", () => {
        const bigDevice = { gpuDevice: { limits: { maxStorageBufferBindingSize: 2 ** 32, maxBufferSize: 2 ** 40, maxComputeWorkgroupsPerDimension: 2 ** 20 } } } as unknown as Device;
        for (const device of [kStubDevice, bigDevice]) {
            const pt = createPass(device, "PathTracer", new Properties());
            expect(() => pt.setProperties(new Properties({ RTXDIOptions: { presampledTileCount: 4096, presampledTileSize: 4096 } } as never))).toThrow(/WebGPU default/);
            expect(() => pt.setProperties(new Properties({ RTXDIOptions: { presampledTileCount: 65536 } } as never))).toThrow(/presampledTileCount/);
            // 1024 x 1024 tiles fill 128 MiB exactly, leaving no room for the mandatory light record.
            expect(() => pt.setProperties(new Properties({ RTXDIOptions: { presampledTileCount: 1024, presampledTileSize: 1024 } } as never))).toThrow(/WebGPU default/);
            // 1023 x 1025 = 1048575 elements: (1 + 4 * 1048575) * 32 bytes fits.
            pt.setProperties(new Properties({ RTXDIOptions: { presampledTileCount: 1023, presampledTileSize: 1025 } } as never));
        }
    });

    it("sizes RTXDI light info with the scene's light records (exact ceiling and scene-dependent remainder)", () => {
        const limit = 134217728;
        // (L + 4 * 1048575) * 32 <= 2^27  <=>  L <= 4.
        expect(rtxdiLightInfoBytes(0, 1023, 1025)).toBe((1 + 4 * 1048575) * 32);
        expect(rtxdiLightInfoBytes(4, 1023, 1025)).toBe(limit);
        expect(rtxdiLightInfoBytes(5, 1023, 1025)).toBe(limit + 32);
        expect(rtxdiLightInfoBytes(0, 1024, 1024)).toBe(limit + 32);
        expect(rtxdiLightInfoBytes(0, 128, 1024)).toBe((1 + 4 * 131072) * 32);
    });

    it("exports LightBVH options set while another emissive sampler is selected", () => {
        const a = createPass(kStubDevice, "PathTracer", new Properties({ emissiveSampler: "Uniform" }));
        // Defaults under a non-LightBVH sampler keep native's dictionary (no lightBVHOptions key).
        expect("lightBVHOptions" in a.getProperties().toJSON()).toBe(false);
        a.setProperties(new Properties({ lightBVHOptions: { buildOptions: { binCount: 8 } } } as never));
        const b = createPass(kStubDevice, "PathTracer", new Properties(a.getProperties().toJSON() as never));
        for (const pt of [a, b]) pt.setProperties(new Properties({ emissiveSampler: "LightBVH" }));
        const bins = (pt: typeof a) => ((pt.getProperties().toJSON()["lightBVHOptions"] as Record<string, unknown>)["buildOptions"] as Record<string, unknown>)["binCount"];
        expect(bins(a)).toBe(8);
        expect(bins(b)).toBe(8);
    });

    it.each(["PathTracer", "MinimalPathTracer"])("%s updates and round-trips the transparent budget atomically", (type) => {
        const pass = createPass(kStubDevice, type, new Properties({ maxTransparentBounces: 4 }));
        expect(pass.getProperties().getOpt("maxTransparentBounces")).toBe(4);
        pass.setProperties(new Properties({ maxTransparentBounces: 0 }));
        const current = pass.getProperties();
        expect(current.getOpt("maxTransparentBounces")).toBe(0);
        expect(createPass(kStubDevice, type, current).getProperties().toJSON()).toEqual(current.toJSON());
        for (const invalid of [-1, 1.5, 255, "2"]) {
            expect(() => pass.setProperties(new Properties({ maxTransmissionBounces: 1, maxTransparentBounces: invalid }))).toThrow(/maxTransparentBounces/);
            expect(pass.getProperties().toJSON()).toEqual(current.toJSON());
        }
    });
});

describe("A186 Step 1: MinimalPathTracer bounce semantics & properties", () => {
    it("omits default maxTransmissionBounces for native parity and round-trips non-defaults", () => {
        const mpt = createPass(kStubDevice, "MinimalPathTracer", new Properties());
        const def = mpt.getProperties().toJSON();
        expect(Object.keys(def)).toEqual(["maxBounces", "computeDirect", "useImportanceSampling"]);
        expect(def["maxBounces"]).toBe(3);

        mpt.setProperties(new Properties({ maxBounces: 2, maxTransmissionBounces: 12 }));
        const updated = mpt.getProperties().toJSON();
        expect(updated["maxBounces"]).toBe(2);
        expect(updated["maxTransmissionBounces"]).toBe(12);
    });
});
