import { describe, expect, it } from "vitest";
import { LightType, Properties, RenderGraph, ResourceFormat, createPass, float3, float4x4, kMaxLeafTriangleCount, type AnalyticLight, type Device, type PropertyValue } from "@web-falcor/falcor";
import { PathLightSampler, PathLightSamplerMode, packPathLightDistribution } from "../src/PathTracer/PathLightSampler.js";
import { kPathLightHeaderBytes, kPathLightNoIndex, kPathLightNodeBytes, kPathLightRowBytes, kPathLightUnboundedIndex, pathLightTreeOffset } from "../src/PathTracer/PathLightTree.js";
import { PathTracer } from "../src/PathTracer/PathTracer.js";

function deviceWithBufferLimits(maxBufferSize = 128 * 1024 ** 2, maxStorageBufferBindingSize = maxBufferSize): Device {
    return { gpuDevice: { limits: { maxBufferSize, maxStorageBufferBindingSize } } } as Device;
}

describe("PathTracer sampling controls", () => {
    it("validates rouletteMode and round-trips it by name", () => {
        const device = deviceWithBufferLimits();
        const pass = new PathTracer(device, new Properties({}));
        expect(pass.getProperties().toJSON()).toMatchObject({ rouletteMode: "throughput" });
        pass.setProperties(new Properties({ rouletteMode: "native" }));
        const properties = pass.getProperties();
        expect(properties.toJSON()).toMatchObject({ rouletteMode: "native" });
        expect(new PathTracer(device, properties).getProperties().toJSON()).toEqual(properties.toJSON());
        expect(() => pass.setProperties(new Properties({ rouletteMode: "falcor" }))).toThrow(/rouletteMode/);
        expect(pass.getProperties().toJSON()).toMatchObject({ rouletteMode: "native" });
    });
    it("leaves both sample clamps off by default (A343) and still accepts an explicit indirect clamp", () => {
        const device = deviceWithBufferLimits();
        const pass = new PathTracer(device, new Properties({}));
        expect(pass.getProperties().toJSON()).toMatchObject({ sampleClampDirect: 0, sampleClampIndirect: 0 });
        pass.setProperties(new Properties({ sampleClampIndirect: 10 }));
        expect(pass.getProperties().toJSON()).toMatchObject({ sampleClampDirect: 0, sampleClampIndirect: 10 });
    });
    it("round-trips controls and rejects updates atomically", () => {
        const device = deviceWithBufferLimits();
        const pass = new PathTracer(device, new Properties({ rrStartBounce: 5, sampleClampDirect: 2 }));
        pass.setProperties(new Properties({ rrMaxSurvival: 0.8, sampleClampIndirect: 3 }));
        const properties = pass.getProperties();
        expect(properties.toJSON()).toMatchObject({
            useRussianRoulette: true, rrStartBounce: 5, rrMaxSurvival: 0.8,
            sampleClampDirect: 2, sampleClampIndirect: 3,
        });
        expect(new PathTracer(device, properties).getProperties().toJSON()).toEqual(properties.toJSON());
        expect(() => pass.setProperties(new Properties({ rrStartBounce: 6, sampleClampIndrect: 2 }))).toThrow(/unknown property/);
        expect(() => pass.setProperties(new Properties({ rrMaxSurvival: 1.1 }))).toThrow(/rrMaxSurvival/);
        expect(() => pass.setProperties(new Properties({ lightBVHOptions: { buildOptions: { mistyped: 1 } } }))).toThrow(/unknown property 'mistyped'/);
        expect(() => pass.setProperties(new Properties({ RTXDIOptions: { mistyped: 1 } }))).toThrow(/unknown property 'mistyped'/);
        expect(pass.getProperties().toJSON()).toEqual(properties.toJSON());
    });

    it("validates nested sampling options before committing any property in the update", () => {
        const device = deviceWithBufferLimits();
        const pass = new PathTracer(device, new Properties({
            RTXDIOptions: { mode: "SpatialResampling", biasCorrection: "RayTraced" },
            lightBVHOptions: { useBoundingCone: false, buildOptions: { binCount: 8 } },
        }));
        pass.setProperties(new Properties({
            RTXDIOptions: { localLightCandidateCount: 4 },
            lightBVHOptions: { solidAngleBoundMethod: 1, buildOptions: { splitHeuristicSelection: "BinnedSAH" } },
        }));
        const properties = pass.getProperties();
        expect(properties.toJSON()).toMatchObject({
            RTXDIOptions: { mode: "SpatialResampling", biasCorrection: "RayTraced", localLightCandidateCount: 4 },
            lightBVHOptions: {
                useBoundingCone: false, solidAngleBoundMethod: "BoxToCenter",
                buildOptions: { binCount: 8, splitHeuristicSelection: "BinnedSAH" },
            },
        });
        expect(new PathTracer(device, properties).getProperties().toJSON()).toEqual(properties.toJSON());

        const invalid: [Record<string, PropertyValue>, RegExp][] = [
            [{ RTXDIOptions: { biasCorrection: "typo" } }, /biasCorrection/],
            [{ RTXDIOptions: { biasCorrection: 4 } }, /biasCorrection/],
            [{ RTXDIOptions: { mode: "typo" } }, /property 'mode'/],
            [{ RTXDIOptions: { localLightCandidateCount: "many" } }, /localLightCandidateCount/],
            [{ RTXDIOptions: { localLightCandidateCount: -1 } }, /localLightCandidateCount/],
            [{ RTXDIOptions: { spatialIterations: 1.5 } }, /spatialIterations/],
            [{ RTXDIOptions: { presampledTileCount: 0 } }, /presampledTileCount/],
            [{ RTXDIOptions: { samplingRadius: Infinity } }, /samplingRadius/],
            [{ RTXDIOptions: { normalThreshold: 1.1 } }, /normalThreshold/],
            [{ RTXDIOptions: { enableVisibilityShortcut: 1 } }, /enableVisibilityShortcut/],
            [{ lightBVHOptions: { buildOptions: { maxTriangleCountPerLeaf: "many" } } }, /maxTriangleCountPerLeaf/],
            [{ lightBVHOptions: { buildOptions: { maxTriangleCountPerLeaf: kMaxLeafTriangleCount + 1 } } }, /maxTriangleCountPerLeaf/],
            [{ lightBVHOptions: { buildOptions: { binCount: 1 } } }, /binCount/],
            [{ lightBVHOptions: { buildOptions: { volumeEpsilon: -1 } } }, /volumeEpsilon/],
            [{ lightBVHOptions: { buildOptions: { allowRefitting: "false" } } }, /allowRefitting/],
            [{ lightBVHOptions: { useBoundingCone: 1 } }, /useBoundingCone/],
            [{ lightBVHOptions: { solidAngleBoundMethod: "typo" } }, /solidAngleBoundMethod/],
        ];
        for (const [options, error] of invalid) {
            expect(() => pass.setProperties(new Properties({ rrStartBounce: 6, ...options }))).toThrow(error);
            expect(pass.getProperties().toJSON()).toEqual(properties.toJSON());
        }
    });

    it("rejects combined RTXDI tile layouts that exceed shader or buffer limits before applying any setting", () => {
        const largeLimit = 1024 ** 4;
        const cases = [
            { limits: [largeLimit, largeLimit], count: 65536, size: 65536, error: /32-bit shader/ },
            { limits: [4 * 1024 ** 2, largeLimit], count: 128, size: 256, error: /4194336 bytes.*4194304/ },
            { limits: [largeLimit, 4 * 1024 ** 2], count: 128, size: 256, error: /4194336 bytes.*4194304/ },
        ];
        for (const { limits, count, size, error } of cases) {
            const pass = new PathTracer(deviceWithBufferLimits(limits[0], limits[1]), new Properties({
                RTXDIOptions: { presampledTileCount: 64, presampledTileSize: 256 },
            }));
            const before = pass.getProperties().toJSON();
            expect(() => pass.setProperties(new Properties({
                useRTXDI: true,
                rrStartBounce: 5,
                RTXDIOptions: { presampledTileCount: count, presampledTileSize: size },
            }))).toThrow(error);
            expect(pass.getProperties().toJSON()).toEqual(before);
        }
    });

    it("round-trips supported LOD modes and rejects RayCones without changing the pass", () => {
        const device = deviceWithBufferLimits();
        const pass = new PathTracer(device, new Properties());
        for (const [mode, name] of [["RayDiffs", "RayDiffs"], [0, "Mip0"], ["Mip0", "Mip0"], [2, "RayDiffs"]] as const) {
            pass.setProperties(new Properties({ primaryLodMode: mode }));
            const properties = pass.getProperties();
            expect(properties.toJSON().primaryLodMode).toBe(name);
            expect(new PathTracer(device, properties).getProperties().toJSON()).toEqual(properties.toJSON());
        }

        const before = pass.getProperties().toJSON();
        for (const mode of ["RayCones", 1]) {
            expect(() => pass.setProperties(new Properties({ primaryLodMode: mode, rrStartBounce: 6 }))).toThrow(/primaryLodMode.*Mip0, RayDiffs/);
            expect(pass.getProperties().toJSON()).toEqual(before);
        }
    });
});

describe("PathLightSampler properties", () => {
    it("round-trips the strategy and reflects the requested environment hierarchy", () => {
        const device = deviceWithBufferLimits();
        const pass = new PathLightSampler(device, new Properties({ mode: "Uniform", environmentResolution: 64 }));
        expect(pass.getProperties().toJSON()).toEqual({ mode: "Uniform", environmentResolution: 64 });
        expect(pass.reflect().getField("environmentImportance")).toMatchObject({
            width: 64, height: 64, mipCount: 7, format_: ResourceFormat.R32Float,
        });
        expect(() => pass.setProperties(new Properties({ mode: "Power", environmentResolution: 63 }))).toThrow(/power of two/);
        expect(() => pass.setProperties(new Properties({ mode: "Power", intensity: 1 }))).toThrow(/unknown property/);
        expect(pass.getProperties().toJSON()).toEqual({ mode: "Uniform", environmentResolution: 64 });
        pass.setProperties(new Properties({ mode: "Tree" }));
        expect(new PathLightSampler(device, pass.getProperties()).getProperties().toJSON()).toEqual({
            mode: "Tree", environmentResolution: 64,
        });
        expect(() => pass.setProperties(new Properties({ mode: 3 }))).toThrow(/mode/);
        expect(() => new PathLightSampler(deviceWithBufferLimits(256, 47), new Properties({})).reflect()).toThrow(/48 bytes/);
    });
});

describe("PathLightSampler distribution", () => {
    it("weights light groups and returns conditional densities for original active indices", () => {
        const data = new DataView(packPathLightDistribution(6, [12, 0, 3], 0, 5, PathLightSamplerMode.Power));
        expect([0, 4, 8].map((i) => data.getFloat32(i, true))).toEqual([0, 0.25, 0.75]);
        expect(data.getUint32(12, true)).toBe(2);
        expect(data.getFloat32(kPathLightHeaderBytes + 0, true)).toBeCloseTo(0.2);
        expect(data.getFloat32(kPathLightHeaderBytes + 4, true)).toBeCloseTo(0.2);
        expect(data.getUint32(kPathLightHeaderBytes + 8, true)).toBe(2);
        expect(data.getFloat32(kPathLightHeaderBytes + 16, true)).toBe(1);
        expect(data.getFloat32(kPathLightHeaderBytes + 20, true)).toBeCloseTo(0.8);
        expect(data.getUint32(kPathLightHeaderBytes + 24, true)).toBe(0);
    });

    it("handles all-black scenes and excludes zero-power entries from uniform mode", () => {
        const dark = new Uint32Array(packPathLightDistribution(2, [0, NaN], 0, 0, PathLightSamplerMode.Power));
        expect([...dark.slice(0, 4)]).toEqual([0, 0, 0, 0]);
        expect(dark[4]).toBe(1);
        const uniform = new DataView(packPathLightDistribution(3, [0, 1, 50], 2, 0, PathLightSamplerMode.Uniform));
        expect([0, 4, 8].map((i) => uniform.getFloat32(i, true))).toEqual([0.5, 0, 0.5]);
        expect(uniform.getFloat32(kPathLightHeaderBytes + 0, true)).toBe(0.5);
        expect(uniform.getFloat32(kPathLightHeaderBytes + 20, true)).toBe(0.5);
    });
});

describe("PathLightSampler tree", () => {
    const light = (type: LightType, x: number): AnalyticLight => ({
        type, posW: new float3(x, 0, 0), intensity: new float3(1, 1, 1),
    });
    const pack = (lights: AnalyticLight[], powers: number[]) =>
        new DataView(packPathLightDistribution(lights.length, powers, 0, 0, PathLightSamplerMode.Tree, lights));
    const reverse = (data: DataView, index: number) => data.getUint32(kPathLightHeaderBytes + kPathLightRowBytes * index + 12, true);

    it("puts bounded emitters in a deterministic tree and unbounded emitters in a conditional CDF", () => {
        const lights = [light(LightType.Point, 0), light(LightType.Directional, 0),
            light(LightType.Point, 50), light(LightType.Point, 100), light(LightType.Distant, 0)];
        const data = pack(lights, [1, 1e-30, 0, 4, 1]);
        expect(data.getUint32(12, true)).toBe(2);
        expect(data.getUint32(32, true)).toBe(3);
        expect(data.getFloat32(36, true)).toBeCloseTo(1 / 6);
        expect(data.getUint32(40, true)).toBe(pathLightTreeOffset(5));
        expect([0, 1, 2, 3, 4].map(index => reverse(data, index))).toEqual([
            1, kPathLightUnboundedIndex, kPathLightNoIndex, 2, kPathLightUnboundedIndex + 1,
        ]);
        const node = (index: number) => pathLightTreeOffset(5) + index * kPathLightNodeBytes;
        expect(data.getFloat32(node(0), true)).toBe(50);
        expect(data.getFloat32(node(0) + 12, true)).toBeGreaterThanOrEqual(50);
        expect(data.getUint32(node(0) + 44, true)).toBe(kPathLightNoIndex);
        expect(data.getUint32(node(1) + 44, true)).toBe(0);
        expect(data.getUint32(node(2) + 48, true)).toBe(3);
        expect(data.getFloat32(kPathLightHeaderBytes + 4, true)).toBeGreaterThan(0);
        expect(data.getFloat32(kPathLightHeaderBytes + kPathLightRowBytes, true)).toBe(1);
        expect(pack(lights, [1, 1e-30, 0, 4, 1]).buffer).toEqual(data.buffer);
    });

    it("bounds a transformed disc in world space with the authored orientation", () => {
        const transform = float4x4.identity();
        transform.set(0, 0, 3);
        transform.set(1, 1, 4);
        transform.set(2, 2, -2);
        transform.set(0, 3, 5);
        const data = pack([{ ...light(LightType.Disc, 0), transMat: transform }], [1]);
        const root = pathLightTreeOffset(1);
        expect(data.getFloat32(root, true)).toBe(5);
        expect(data.getFloat32(root + 12, true)).toBeGreaterThanOrEqual(5);
        expect(data.getFloat32(root + 24, true)).toBe(-1);
        expect(data.getFloat32(root + 28, true)).toBeCloseTo(0);
    });

    it("exports the Tree producer, both declared edges and live legacy selection", () => {
        const device = deviceWithBufferLimits();
        const graph = new RenderGraph(device, "PathLightReplay");
        const producer = createPass(device, "PathLightSampler", { mode: "Tree" });
        graph.addPass(producer, "Lights");
        graph.addPass(createPass(device, "PathTracer", {}), "Trace");
        graph.addEdge("Lights.distribution", "Trace.lightDistribution");
        graph.addEdge("Lights.environmentImportance", "Trace.environmentImportance");
        const script = graph.exportScript();
        expect(script).toContain('createPass("PathLightSampler", {"mode": "Tree"');
        expect(script).toContain('g.addEdge("Lights.distribution", "Trace.lightDistribution")');
        expect(script).toContain('g.addEdge("Lights.environmentImportance", "Trace.environmentImportance")');
        producer.setProperties(new Properties({ mode: "Power" }));
        expect(graph.exportScript()).toContain('createPass("PathLightSampler", {"mode": "Power"');
    });

    it("preserves active indexing when lights are reordered and supports empty and singleton groups", () => {
        const lights = [light(LightType.Point, 25), light(LightType.Point, 0)];
        const data = pack(lights, [9, 1]);
        expect(reverse(data, 0)).toBe(2);
        expect(reverse(data, 1)).toBe(1);
        const empty = pack([], []);
        expect(empty.getUint32(32, true)).toBe(0);
        expect(empty.getFloat32(36, true)).toBe(0);
        expect(pack([lights[0]!], [9]).getUint32(32, true)).toBe(1);
        expect(pack([light(LightType.Distant, 0)], [9]).getFloat32(36, true)).toBe(1);
    });
});
