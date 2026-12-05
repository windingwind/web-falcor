/** PathTracedGridVolume host logic: the `useGridVolumes` property and when the PathTracer kernels trace the medium. */
import { readFileSync } from "node:fs";
import { describe, expect, it } from "vitest";
import { Properties } from "@web-falcor/falcor";
import { PropertyReader } from "../src/Utils/PropertyReader.js";
import {
    GridVolumeTracing,
    gridVolumeDefines,
    gridVolumeTracing,
    kDefaultUseGridVolumes,
    kGridVolumeDefine,
    readUseGridVolumes,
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
    it("traces the first grid volume with a density grid by default", () => {
        expect(gridVolumeTracing(kSmokeScene, true, false)).toBe(GridVolumeTracing.Active);
    });

    it("stays off without a volume, when the scene or the property disables it, or with RTXDI", () => {
        expect(gridVolumeTracing(kEmptyScene, true, false)).toBe(GridVolumeTracing.NoVolume);
        expect(gridVolumeTracing(kEmissionOnlyScene, true, false)).toBe(GridVolumeTracing.NoVolume);
        expect(gridVolumeTracing(kSettingsOffScene, true, false)).toBe(GridVolumeTracing.NoVolume);
        expect(gridVolumeTracing(kSmokeScene, false, false)).toBe(GridVolumeTracing.Disabled);
        expect(gridVolumeTracing(kSmokeScene, true, true)).toBe(GridVolumeTracing.IncompatibleWithRTXDI);
    });

    it("adds the shader define only when active, so volume-free scenes keep their define list", () => {
        expect(gridVolumeDefines(GridVolumeTracing.Active)).toEqual({ [kGridVolumeDefine]: 1 });
        for (const tracing of [GridVolumeTracing.NoVolume, GridVolumeTracing.Disabled, GridVolumeTracing.IncompatibleWithRTXDI]) {
            expect(gridVolumeDefines(tracing)).toEqual({});
        }
    });
});

it("checks the same bounce limit before direct lighting at surface and medium vertices", () => {
    const shaderRoot = new URL("../../falcor/shaders/WebFalcor/Overrides/RenderPasses/PathTracer/", import.meta.url);
    const surface = readFileSync(new URL("PathTracer.slang", shaderRoot), "utf8");
    const medium = readFileSync(new URL("TracePass.rt.slang", shaderRoot), "utf8");

    expect(surface).toMatch(/void handleHit(?:<[^>]+>)?\([\s\S]*?if \(hasFinishedSurfaceBounces\(path\)\)[\s\S]*?if \(applyNEE \|\| applyRTXDI\)/);
    expect(medium).toMatch(/void handleVolumeScatter\([\s\S]*?if \(gPathTracer\.hasFinishedSurfaceBounces\(path\) \|\| all\(path\.thp == 0\.f\)\)[\s\S]*?if \(kUseNEE\)/);
});
