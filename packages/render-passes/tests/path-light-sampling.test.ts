import { describe, expect, it } from "vitest";
import { Properties, ResourceFormat, kMaxLeafTriangleCount, type Device, type PropertyValue } from "@web-falcor/falcor";
import { PathLightSampler, PathLightSamplerMode, packPathLightDistribution } from "../src/PathTracer/PathLightSampler.js";
import { PathTracer } from "../src/PathTracer/PathTracer.js";

function deviceWithBufferLimits(maxBufferSize = 128 * 1024 ** 2, maxStorageBufferBindingSize = maxBufferSize): Device {
    return { gpuDevice: { limits: { maxBufferSize, maxStorageBufferBindingSize } } } as Device;
}

describe("PathTracer sampling controls", () => {
    it("round-trips controls and rejects updates atomically", () => {
        const device = deviceWithBufferLimits();
        const pass = new PathTracer(device, new Properties({ rrStartBounce: 5, sampleClampDirect: 2 }));
        pass.setProperties(new Properties({ rrMaxSurvival: 0.8, sampleClampIndirect: 0 }));
        const properties = pass.getProperties();
        expect(properties.toJSON()).toMatchObject({
            useRussianRoulette: true, rrStartBounce: 5, rrMaxSurvival: 0.8,
            sampleClampDirect: 2, sampleClampIndirect: 0,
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
        const device = {} as Device;
        const pass = new PathLightSampler(device, new Properties({ mode: "Uniform", environmentResolution: 64 }));
        expect(pass.getProperties().toJSON()).toEqual({ mode: "Uniform", environmentResolution: 64 });
        expect(pass.reflect().getField("environmentImportance")).toMatchObject({
            width: 64, height: 64, mipCount: 7, format_: ResourceFormat.R32Float,
        });
        expect(() => pass.setProperties(new Properties({ mode: "Power", environmentResolution: 63 }))).toThrow(/power of two/);
        expect(() => pass.setProperties(new Properties({ mode: "Power", intensity: 1 }))).toThrow(/unknown property/);
        expect(pass.getProperties().toJSON()).toEqual({ mode: "Uniform", environmentResolution: 64 });
    });
});

describe("PathLightSampler distribution", () => {
    it("weights light groups and returns conditional densities for original active indices", () => {
        const data = new DataView(packPathLightDistribution(6, [12, 0, 3], 0, 5, PathLightSamplerMode.Power));
        expect([0, 4, 8].map((i) => data.getFloat32(i, true))).toEqual([0, 0.25, 0.75]);
        expect(data.getUint32(12, true)).toBe(2);
        expect(data.getFloat32(16, true)).toBeCloseTo(0.2);
        expect(data.getFloat32(20, true)).toBeCloseTo(0.2);
        expect(data.getUint32(24, true)).toBe(2);
        expect(data.getFloat32(32, true)).toBe(1);
        expect(data.getFloat32(36, true)).toBeCloseTo(0.8);
        expect(data.getUint32(40, true)).toBe(0);
    });

    it("handles all-black scenes and excludes zero-power entries from uniform mode", () => {
        const dark = new Uint32Array(packPathLightDistribution(2, [0, NaN], 0, 0, PathLightSamplerMode.Power));
        expect(dark.every((word) => word === 0)).toBe(true);
        const uniform = new DataView(packPathLightDistribution(3, [0, 1, 50], 2, 0, PathLightSamplerMode.Uniform));
        expect([0, 4, 8].map((i) => uniform.getFloat32(i, true))).toEqual([0.5, 0, 0.5]);
        expect(uniform.getFloat32(16, true)).toBe(0.5);
        expect(uniform.getFloat32(36, true)).toBe(0.5);
    });
});
