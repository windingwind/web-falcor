/**
 * A451: Unit tests for UsdLuxLightAPI inputs:normalize and SphereLight treatAsPoint
 * (matching Blender 4.4 official USD export + Cycles radiance/intensity units).
 */
import { describe, expect, it } from "vitest";
import { LightType, extractUsdCamerasAndLights } from "../src/index.js";

describe("A451: UsdaScene UsdLux inputs:normalize and treatAsPoint", () => {
    it("divides normalized RectLight, DiskLight, and SphereLight intensity by world surface area", () => {
        const power = 100;
        const baseI = power / Math.PI; // Blender USD export writes power / pi with normalize = 1
        const usda = `#usda 1.0
(
    metersPerUnit = 1
    upAxis = "Y"
)
def RectLight "AreaRect"
{
    float inputs:width = 2
    float inputs:height = 3
    float inputs:intensity = ${baseI}
    bool inputs:normalize = 1
}
def DiskLight "AreaDisk"
{
    float inputs:radius = 1
    float inputs:intensity = ${baseI}
    bool inputs:normalize = 1
}
def SphereLight "PointSized"
{
    float inputs:radius = 0.25
    float inputs:intensity = ${baseI}
    bool inputs:normalize = 1
}
def SphereLight "PointZero"
{
    float inputs:radius = 0
    bool treatAsPoint = 1
    float inputs:intensity = ${baseI}
    bool inputs:normalize = 1
}
def SphereLight "SpotNormalized" (
    prepend apiSchemas = ["ShapingAPI"]
)
{
    float inputs:radius = 0.25
    float inputs:intensity = ${baseI}
    bool inputs:normalize = 1
    float inputs:shaping:cone:angle = 30
    float inputs:shaping:cone:softness = 0.25
}
`;
        const { lights } = extractUsdCamerasAndLights(usda);
        expect(lights).toHaveLength(5);

        const rect = lights.find((l) => l.name === "AreaRect")!;
        expect(rect.type).toBe(LightType.Rect);
        expect(rect.intensity.x).toBeCloseTo(power / (Math.PI * 6), 5);

        const disk = lights.find((l) => l.name === "AreaDisk")!;
        expect(disk.type).toBe(LightType.Disc);
        expect(disk.intensity.x).toBeCloseTo(power / (Math.PI * Math.PI), 5);

        const sphere = lights.find((l) => l.name === "PointSized")!;
        expect(sphere.type).toBe(LightType.Sphere);
        expect(sphere.intensity.x).toBeCloseTo(power / (Math.PI * 4 * Math.PI * 0.25 * 0.25), 4);

        const pointZero = lights.find((l) => l.name === "PointZero")!;
        expect(pointZero.type).toBe(LightType.Point);
        expect(pointZero.intensity.x).toBeCloseTo(power / (4 * Math.PI), 5);

        const spot = lights.find((l) => l.name === "SpotNormalized")!;
        expect(spot.type).toBe(LightType.Point);
        expect(spot.intensity.x).toBeCloseTo(power / (4 * Math.PI), 5);
    });

    it("leaves unnormalized lights unchanged (backwards-compatible with native Falcor USD scenes)", () => {
        const usda = `#usda 1.0
(
    metersPerUnit = 1
    upAxis = "Y"
)
def RectLight "RawRect"
{
    float inputs:width = 2
    float inputs:height = 3
    float inputs:intensity = 5
}
def DiskLight "RawDisk"
{
    float inputs:radius = 2
    float inputs:intensity = 7
}
`;
        const { lights } = extractUsdCamerasAndLights(usda);
        expect(lights.find((l) => l.name === "RawRect")!.intensity.x).toBeCloseTo(5, 6);
        expect(lights.find((l) => l.name === "RawDisk")!.intensity.x).toBeCloseTo(7, 6);
    });
});
