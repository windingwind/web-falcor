/** A443: CPU tests for UsdLuxShapingAPI (shaping:cone:angle, shaping:cone:softness, shaping:focus) in UsdaScene. */
import { describe, expect, it } from "vitest";
import { extractUsdCamerasAndLights } from "../src/Scene/Importer/UsdaScene.js";
import { kLightDataSize, LightType, packLights, SpotFalloff } from "../src/Scene/SceneData.js";
import { float3 } from "../src/Utils/Math/Vector.js";

describe("A443 UsdLuxShapingAPI spotlight import and packing", () => {
    it("parses Blender-exported SphereLight with ShapingAPI into SpotFalloff.Falcor", () => {
        const usda = `#usda 1.0
(
    metersPerUnit = 1
    upAxis = "Y"
)
def Xform "SpotXform" {
    double3 xformOp:translate = (0, 2, 0)
    float3 xformOp:rotateXYZ = (-90, 0, 0)
    uniform token[] xformOpOrder = ["xformOp:translate", "xformOp:rotateXYZ"]
    def SphereLight "TestSpot" (
        prepend apiSchemas = ["ShapingAPI"]
    ) {
        color3f inputs:color = (1, 0.8, 0.5)
        float inputs:intensity = 10
        float inputs:radius = 0.25
        float inputs:shaping:cone:angle = 35
        float inputs:shaping:cone:softness = 0.4
    }
}
`;
        const { lights } = extractUsdCamerasAndLights(usda);
        expect(lights).toHaveLength(1);
        const l = lights[0]!;
        expect(l.type).toBe(LightType.Point);
        expect(l.spotFalloff).toBe(SpotFalloff.Falcor);
        expect(l.openingAngle).toBeCloseTo((35 * Math.PI) / 180, 6);
        expect(l.penumbraAngle).toBeCloseTo((35 * 0.4 * Math.PI) / 180, 6);
        expect(l.radius).toBeCloseTo(0.25, 6);
        expect(l.dirW!.y).toBeCloseTo(-1, 5);
        expect(l.posW!.y).toBeCloseTo(2, 5);
        const area = Math.PI * 0.25 * 0.25;
        expect(l.intensity.x).toBeCloseTo(10 * area, 5);

        const packed = new DataView(packLights(lights));
        expect(packed.getUint32(12, true)).toBe(LightType.Sphere); // sized point/spot light (A401)
        expect(packed.getFloat32(64, true)).toBe(0); // tangent.x == 0 marks isSizedPointLight
        expect(packed.getUint32(92, true)).toBe(SpotFalloff.Falcor);
        expect(packed.getFloat32(80, true)).toBe(0); // spotFocus == 0
    });

    it("parses treatAsPoint SphereLight with shaping:focus and packs focus in bitangent.x", () => {
        const usda = `#usda 1.0
(
    metersPerUnit = 1
    upAxis = "Y"
)
def SphereLight "DeltaSpot" (
    prepend apiSchemas = ["ShapingAPI"]
) {
    bool treatAsPoint = true
    float inputs:intensity = 20
    float inputs:shaping:cone:angle = 30
    float inputs:shaping:cone:softness = 0.5
    float inputs:shaping:focus = 2.5
}
`;
        const { lights } = extractUsdCamerasAndLights(usda);
        expect(lights).toHaveLength(1);
        const l = lights[0]!;
        expect(l.type).toBe(LightType.Point);
        expect(l.radius).toBeUndefined();
        expect(l.spotFalloff).toBe(SpotFalloff.Falcor);
        expect(l.spotFocus).toBeCloseTo(2.5, 6);

        const packed = new DataView(packLights(lights));
        expect(packed.byteLength).toBe(kLightDataSize);
        expect(packed.getUint32(12, true)).toBe(LightType.Point);
        expect(packed.getUint32(92, true)).toBe(SpotFalloff.Falcor);
        expect(packed.getFloat32(80, true)).toBeCloseTo(2.5, 6);
    });

    it("keeps unshaped SphereLight as LightType.Sphere and rejects negative spotFocus", () => {
        const usda = `#usda 1.0
(
    metersPerUnit = 1
    upAxis = "Y"
)
def SphereLight "PlainSphere" {
    float inputs:intensity = 5
    float inputs:radius = 0.5
}
`;
        const { lights } = extractUsdCamerasAndLights(usda);
        expect(lights).toHaveLength(1);
        expect(lights[0]!.type).toBe(LightType.Sphere);

        expect(() =>
            packLights([{ type: LightType.Point, intensity: new float3(1, 1, 1), spotFocus: -1 }]),
        ).toThrow(/spotFocus/);
    });
});
