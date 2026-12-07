/** CPU unit tests for A401: light size (point/spot radius, sun angle) packing, validation, and the zero-size bit-exact contract. */
import { describe, expect, it } from "vitest";
import {
    LightType,
    SceneLight,
    checkLightSize,
    effectiveLightType,
    isSoftSun,
    kLightDataSize,
    packLights,
    packedLightView,
    type AnalyticLight,
} from "../src/Scene/SceneData.js";
import { LightBridge } from "../src/Scene/SceneBuilder.js";
import { float3 } from "../src/Utils/Math/Vector.js";

const I = new float3(50, 40, 30);
const pack = (l: AnalyticLight) => new Uint8Array(packLights([l]));
const f32 = (l: AnalyticLight) => new Float32Array(packLights([l]));
const u32 = (l: AnalyticLight) => new Uint32Array(packLights([l]));

describe("A401 light size: zero size is the old light, bit for bit", () => {
    it("a point light packs identically without a radius, with radius 0, and keeps its type", () => {
        const base: AnalyticLight = { type: LightType.Point, posW: new float3(1, 2, 3), intensity: I, openingAngle: 0.7, penumbraAngle: 0.1, range: 9 };
        const plain = pack(base);
        expect(pack({ ...base, radius: 0 })).toEqual(plain);
        expect(pack({ ...base, radius: undefined })).toEqual(plain);
        expect(u32(base)[3]).toBe(LightType.Point);
    });

    it("a directional light packs identically without an angle and with angle 0", () => {
        const base: AnalyticLight = { type: LightType.Directional, dirW: new float3(0.6, -0.8, 0), intensity: I };
        expect(pack({ ...base, angle: 0 })).toEqual(pack(base));
        expect(u32(base)[3]).toBe(LightType.Directional);
    });

    it("distant, rect, disc and sphere lights ignore the new fields", () => {
        const distant: AnalyticLight = { type: LightType.Distant, dirW: new float3(0, -1, 0), intensity: I, angle: 0.01 };
        expect(pack({ ...distant, radius: 5 })).toEqual(pack(distant));
        const sphere: AnalyticLight = { type: LightType.Sphere, intensity: I };
        expect(pack({ ...sphere, radius: 5 })).toEqual(pack(sphere));
        expect(f32(sphere)[16]).toBe(1); // an ordinary sphere keeps tangent = (1, 0, 0)
    });
});

describe("A401 light size: sized lights are packed as the shapes the shaders sample", () => {
    it("a point light with a radius is a Sphere of that radius at its position, radiance intensity / (pi r^2)", () => {
        const r = 0.25;
        const l: AnalyticLight = { type: LightType.Point, posW: new float3(1, 2, 3), intensity: I, radius: r };
        expect(effectiveLightType(l)).toBe(LightType.Sphere);
        const f = f32(l);
        expect(u32(l)[3]).toBe(LightType.Sphere);
        expect([f[0], f[1], f[2]]).toEqual([1, 2, 3]);
        const k = 1 / (Math.PI * r * r);
        expect(f[8]).toBeCloseTo(50 * k, 3);
        expect(f[10]).toBeCloseTo(30 * k, 3);
        // transMat (float offset 24): uniform scale r, translation (1, 2, 3) in the last column.
        expect(f[24]).toBeCloseTo(r, 6);
        expect(f[29]).toBeCloseTo(r, 6);
        expect(f[34]).toBeCloseTo(r, 6);
        expect([f[27], f[31], f[35]]).toEqual([1, 2, 3]);
        expect(f[19]).toBeCloseTo(4 * Math.PI * r * r, 5); // surfaceArea
        expect(f[16]).toBe(0); // tangent.x == 0 marks a sized point light (isSizedPointLight)
    });

    it("far-field intensity is unchanged: radiance * pi r^2 equals the point intensity", () => {
        for (const r of [0.01, 0.3, 2]) {
            const f = f32({ type: LightType.Point, intensity: I, radius: r });
            expect(f[8]! * Math.PI * r * r).toBeCloseTo(50, 2);
        }
    });

    it("a spot light with a radius keeps its cone, falloff model and range", () => {
        const l: AnalyticLight = { type: LightType.Point, posW: new float3(0, 1, 0), dirW: new float3(0, -1, 0), intensity: I, radius: 0.1, openingAngle: 0.6, penumbraAngle: 0.2, range: 7 };
        const f = f32(l);
        expect(f[7]).toBeCloseTo(0.6, 6);
        expect(f[13]).toBeCloseTo(0.2, 6);
        expect(f[14]).toBe(7);
        expect([f[4], f[5], f[6]]).toEqual([0, -1, 0]);
    });

    it("a directional light with an angle is a Distant sun with that half-angle", () => {
        const half = (0.526 * Math.PI) / 360;
        const l: AnalyticLight = { type: LightType.Directional, dirW: new float3(0, -1, 0), intensity: I, angle: half };
        expect(effectiveLightType(l)).toBe(LightType.Distant);
        expect(isSoftSun(l)).toBe(true);
        expect(u32(l)[3]).toBe(LightType.Distant);
        expect(f32(l)[12]).toBeCloseTo(Math.cos(half), 6);
        expect(isSoftSun({ type: LightType.Directional, angle: 0 })).toBe(false);
        expect(isSoftSun({ type: LightType.Directional })).toBe(false);
        expect(isSoftSun({ type: LightType.Distant, angle: 0 })).toBe(false);
    });

    it("the host view used by the path light sampler matches the packed shape", () => {
        const l: AnalyticLight = { type: LightType.Point, posW: new float3(1, 2, 3), intensity: I, radius: 0.5 };
        const v = packedLightView(l);
        expect(v.type).toBe(LightType.Sphere);
        expect(v.intensity.x * Math.PI * 0.25).toBeCloseTo(50, 3);
        expect(packedLightView({ type: LightType.Point, intensity: I })).toEqual({ type: LightType.Point, intensity: I });
    });

    it("the buffer stride stays 224 B (native scene-stats oracle)", () => {
        expect(kLightDataSize).toBe(224);
        expect(packLights([{ type: LightType.Point, intensity: I, radius: 1 }, { type: LightType.Point, intensity: I }]).byteLength).toBe(448);
    });
});

describe("A401 light size: properties are settable and reject bad values", () => {
    it("SceneLight radius / angle / angularDiameter round-trip and mark the buffer dirty", () => {
        let dirty = 0;
        const light = new SceneLight({ type: LightType.Directional, dirW: new float3(0, -1, 0), intensity: I }, () => dirty++);
        light.angularDiameter = (0.526 * Math.PI) / 180;
        expect(light.angle).toBeCloseTo((0.263 * Math.PI) / 180, 8);
        expect(light.angularDiameter).toBeCloseTo((0.526 * Math.PI) / 180, 8);
        light.radius = 0.2;
        expect(light.radius).toBe(0.2);
        expect(dirty).toBe(2);
    });

    it.each([-1, Number.NaN, Number.POSITIVE_INFINITY])("rejects %s", (bad) => {
        expect(() => checkLightSize("radius", bad)).toThrow(RangeError);
        const light = new SceneLight({ type: LightType.Point, intensity: I });
        expect(() => (light.radius = bad)).toThrow(RangeError);
        expect(() => (light.angle = bad)).toThrow(RangeError);
        expect(() => packLights([{ type: LightType.Point, intensity: I, radius: bad }])).toThrow(RangeError);
    });

    it("pyscene lights: a DirectionalLight stays a delta light until its angle is set; a sized PointLight takes its radius", () => {
        const sun = new LightBridge(LightType.Directional, "sun");
        expect(sun.angleExplicit).toBe(false);
        sun.angularDiameter = 0.00918;
        expect(sun.angleExplicit).toBe(true);
        expect(sun.angle).toBeCloseTo(0.00459, 8);
        const point = new LightBridge(LightType.Point, "p");
        expect(point.radius).toBe(0);
        point.radius = 0.1;
        expect(point.radius).toBe(0.1);
        expect(() => (point.radius = -0.1)).toThrow(RangeError);
    });
});
