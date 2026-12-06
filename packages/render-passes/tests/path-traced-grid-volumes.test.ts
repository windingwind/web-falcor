/** PathTracedGridVolume host logic: the `useGridVolumes` property and when the PathTracer kernels trace the medium. */
import { readFileSync } from "node:fs";
import { describe, expect, it } from "vitest";
import { Properties } from "@web-falcor/falcor";
import { PropertyReader } from "../src/Utils/PropertyReader.js";
import {
    GridVolumeTracing,
    gridVolumeDefines,
    gridVolumeTracing,
    heightFogDefines,
    kDefaultPathHeightFog,
    kDefaultUseGridVolumes,
    kGridVolumeDefine,
    kHeightFogDefine,
    kMaxPathGridVolumes,
    pathHeightFogProperties,
    readPathHeightFog,
    readUseGridVolumes,
    reportGridVolumeLimits,
    useGridVolumesProperties,
    type GridVolumeSceneInfo,
} from "../src/PathTracer/PathTracedGridVolume.js";

const kDensityGrid = { voxelCount: 1 };
const kSmokeScene: GridVolumeSceneInfo = { gridVolumes: [{ densityGrid: kDensityGrid }], useGridVolumes: true };
const kEmptyScene: GridVolumeSceneInfo = { gridVolumes: [], useGridVolumes: false };
// A volume that only carries an emission grid has nothing to track (no extinction).
const kEmissionOnlyScene: GridVolumeSceneInfo = { gridVolumes: [{ densityGrid: undefined }], useGridVolumes: true };
// The scene's render settings can switch grid volumes off for every pass (native RenderSettings.useGridVolumes).
const kSettingsOffScene: GridVolumeSceneInfo = { ...kSmokeScene, useGridVolumes: false };

describe("useGridVolumes property", () => {
    it("defaults to on and reads booleans", () => {
        expect(kDefaultUseGridVolumes).toBe(true);
        const read = (props: Record<string, never> | { useGridVolumes: boolean }) =>
            readUseGridVolumes(new PropertyReader("PathTracer", new Properties(props)), kDefaultUseGridVolumes);
        expect(read({})).toBe(true);
        expect(read({ useGridVolumes: false })).toBe(false);
    });

    it("rejects values that are not booleans", () => {
        const reader = new PropertyReader("PathTracer", new Properties({ useGridVolumes: 1 }));
        expect(() => readUseGridVolumes(reader, true)).toThrow("PathTracer: property 'useGridVolumes' must be true or false, got 1");
    });

    it("is serialized only when off, so default configurations match native's PathTracer", () => {
        expect(useGridVolumesProperties(true)).toEqual({});
        expect(useGridVolumesProperties(false)).toEqual({ useGridVolumes: false });
    });
});

describe("gridVolumeTracing", () => {
    it("traces density-bearing grid volumes (including after density-free entries) and refuses RTXDI+GridVolume or over-cap scenes explicitly (A355)", () => {
        expect(gridVolumeTracing(kSmokeScene, true, false)).toBe(GridVolumeTracing.Active);
        expect(gridVolumeTracing(kSmokeScene, true, true)).toBe(GridVolumeTracing.IncompatibleWithRTXDI);
        expect(() => reportGridVolumeLimits(kSmokeScene, GridVolumeTracing.IncompatibleWithRTXDI)).toThrow(/useRTXDI.*GridVolumes/);

        // Density grid following density-free entries is active and accepted within kMaxPathGridVolumes.
        const secondHasDensity: GridVolumeSceneInfo = {
            gridVolumes: [{ densityGrid: undefined }, { densityGrid: kDensityGrid }],
            useGridVolumes: true,
        };
        expect(gridVolumeTracing(secondHasDensity, true, false)).toBe(GridVolumeTracing.Active);
        expect(() => reportGridVolumeLimits(secondHasDensity, GridVolumeTracing.Active)).not.toThrow();

        // Over-cap scene (> kMaxPathGridVolumes) throws explicitly before pipeline creation rather than silently clamping.
        const overCap: GridVolumeSceneInfo = {
            gridVolumes: Array.from({ length: kMaxPathGridVolumes + 1 }, () => ({ densityGrid: kDensityGrid })),
            useGridVolumes: true,
        };
        expect(gridVolumeTracing(overCap, true, false)).toBe(GridVolumeTracing.Active);
        expect(() => reportGridVolumeLimits(overCap, GridVolumeTracing.Active)).toThrow(/kMaxPathGridVolumes/);
        // Disabling useGridVolumes allows over-cap scenes to render without volumes.
        expect(() => reportGridVolumeLimits(overCap, GridVolumeTracing.Disabled)).not.toThrow();
    });

    it("stays off without a volume or when the scene or property disables it", () => {
        expect(gridVolumeTracing(kEmptyScene, true, false)).toBe(GridVolumeTracing.NoVolume);
        expect(gridVolumeTracing(kEmissionOnlyScene, true, false)).toBe(GridVolumeTracing.NoVolume);
        expect(gridVolumeTracing(kSettingsOffScene, true, false)).toBe(GridVolumeTracing.NoVolume);
        expect(gridVolumeTracing(kSmokeScene, false, false)).toBe(GridVolumeTracing.Disabled);
    });

    it("adds the shader define only when active, so volume-free scenes keep their define list", () => {
        expect(gridVolumeDefines(GridVolumeTracing.Active)).toEqual({ [kGridVolumeDefine]: 1 });
        for (const tracing of [GridVolumeTracing.NoVolume, GridVolumeTracing.Disabled, GridVolumeTracing.IncompatibleWithRTXDI]) {
            expect(gridVolumeDefines(tracing)).toEqual({});
        }
    });
});

describe("PathTracer height fog properties (A355)", () => {
    it("defaults to density 0 (no define, empty serialization) and serializes non-default params", () => {
        expect(heightFogDefines(kDefaultPathHeightFog)).toEqual({});
        expect(pathHeightFogProperties(kDefaultPathHeightFog)).toEqual({});
        const fog = readPathHeightFog(
            new PropertyReader("PathTracer", new Properties({
                fogDensity: 0.25,
                fogHeightFalloff: 0.5,
                fogHeightBase: 1.0,
                fogUpAxis: [0, 0, 1],
                fogAlbedo: [0.8, 0.9, 1.0],
                fogAnisotropy: 0.6,
                fogMaxDistance: 50,
            })),
            kDefaultPathHeightFog,
        );
        expect(heightFogDefines(fog)).toEqual({ [kHeightFogDefine]: 1 });
        expect(pathHeightFogProperties(fog)).toEqual({
            fogDensity: 0.25,
            fogHeightFalloff: 0.5,
            fogHeightBase: 1.0,
            fogUpAxis: [0, 0, 1],
            fogAlbedo: [0.8, 0.9, 1.0],
            fogAnisotropy: 0.6,
            fogMaxDistance: 50,
        });
    });

    it("rejects invalid height-fog parameters", () => {
        const read = (p: Record<string, unknown>) =>
            readPathHeightFog(new PropertyReader("PathTracer", new Properties(p as never)), kDefaultPathHeightFog);
        expect(() => read({ fogDensity: -0.1 })).toThrow(/fogDensity/);
        expect(() => read({ fogUpAxis: [0, 0, 0] })).toThrow(/fogUpAxis/);
        expect(() => read({ fogAnisotropy: 1.0 })).toThrow(/fogAnisotropy/);
        expect(() => read({ fogMaxDistance: 0 })).toThrow(/fogMaxDistance/);
    });
});

it("checks the same bounce limit before direct lighting at surface and medium vertices", () => {
    const shaderRoot = new URL("../../falcor/shaders/WebFalcor/Overrides/RenderPasses/PathTracer/", import.meta.url);
    const surface = readFileSync(new URL("PathTracer.slang", shaderRoot), "utf8");
    const medium = readFileSync(new URL("TracePass.rt.slang", shaderRoot), "utf8");

    expect(surface).toMatch(/void handleHit(?:<[^>]+>)?\([\s\S]*?if \(hasFinishedSurfaceBounces\(path\)\)[\s\S]*?if \(applyNEE \|\| applyRTXDI\)/);
    expect(medium).toMatch(/void handleVolumeScatter\([\s\S]*?if \(gPathTracer\.hasFinishedSurfaceBounces\(path\) \|\| all\(path\.thp == 0\.f\)\)[\s\S]*?if \(kUseNEE\)/);
});
