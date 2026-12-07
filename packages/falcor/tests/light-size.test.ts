/** CPU unit tests for A401: light size (point/spot radius, sun angle) packing, validation, and the zero-size bit-exact contract. */
import { describe, expect, it } from "vitest";
import {
    LightType,
    SceneLight,
    effectiveLightType,
    isSoftSun,
    kLightDataSize,
    packLights,
    packedLightView,
    type AnalyticLight,
} from "../src/Scene/SceneData.js";
import { angularDiameterDegToHalfAngleRad, checkAngularDiameterDeg, checkLightRadius, halfAngleRadToAngularDiameterDeg, kCompatSunAngularDiameterDeg, kDefaultLightRadius, kDefaultSunAngularDiameterDeg } from "../src/Scene/LightSize.js";
import { LightBridge } from "../src/Scene/SceneBuilder.js";
import { GltfImporter } from "../src/Scene/Importer/GltfImporter.js";
import { buildLightAnimationGltf } from "./fixtures/light-animation-gltf.js";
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
        expect(pack({ ...base, angularDiameterDeg: 0 })).toEqual(pack(base));
        expect(u32(base)[3]).toBe(LightType.Directional);
    });

    it("distant, rect, disc and sphere lights ignore the new fields", () => {
        const distant: AnalyticLight = { type: LightType.Distant, dirW: new float3(0, -1, 0), intensity: I, angularDiameterDeg: 0.57 };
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
        const l: AnalyticLight = { type: LightType.Directional, dirW: new float3(0, -1, 0), intensity: I, angularDiameterDeg: kCompatSunAngularDiameterDeg };
        expect(effectiveLightType(l)).toBe(LightType.Distant);
        expect(isSoftSun(l)).toBe(true);
        expect(u32(l)[3]).toBe(LightType.Distant);
        expect(f32(l)[12]).toBeCloseTo(Math.cos(half), 6);
        expect(isSoftSun({ type: LightType.Directional, angularDiameterDeg: 0 })).toBe(false);
        expect(isSoftSun({ type: LightType.Directional })).toBe(false);
        expect(isSoftSun({ type: LightType.Distant, angularDiameterDeg: 0 })).toBe(false);
        // a Distant light without a size keeps its old hard-shadow behaviour: no marker, still covered by the cascaded shadow map
        expect(isSoftSun({ type: LightType.Distant })).toBe(false);
        expect(f32({ type: LightType.Distant, dirW: new float3(0, -1, 0), intensity: I })[16]).toBe(0);
        expect(f32(l)[16]).toBe(1);
        expect(new SceneLight(l).angle).toBeCloseTo(half, 12); // read-only half-angle view for the native parity oracle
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
    it("SceneLight radius / angularDiameterDeg round-trip and mark the buffer dirty", () => {
        let dirty = 0;
        const light = new SceneLight({ type: LightType.Directional, dirW: new float3(0, -1, 0), intensity: I }, () => dirty++);
        light.angularDiameterDeg = kCompatSunAngularDiameterDeg;
        expect(light.angularDiameterDeg).toBe(0.526);
        light.radius = 0.2;
        expect(light.radius).toBe(0.2);
        expect(dirty).toBe(2);
    });

    it.each([-1, Number.NaN, Number.POSITIVE_INFINITY])("rejects %s", (bad) => {
        expect(() => checkLightRadius(bad)).toThrow(RangeError);
        const light = new SceneLight({ type: LightType.Point, intensity: I });
        expect(() => (light.radius = bad)).toThrow(RangeError);
        expect(() => (light.angularDiameterDeg = bad)).toThrow(RangeError);
        expect(() => checkAngularDiameterDeg(bad)).toThrow(RangeError);
        expect(() => packLights([{ type: LightType.Point, intensity: I, radius: bad }])).toThrow(RangeError);
    });

    it("pyscene lights: a DirectionalLight stays a delta light until its angle is set; a sized PointLight takes its radius", () => {
        const sun = new LightBridge(LightType.Directional, "sun");
        expect(sun.angularDiameterExplicit).toBe(false);
        sun.angularDiameterDeg = 0.526;
        expect(sun.angularDiameterExplicit).toBe(true);
        expect(sun.angularDiameterDeg).toBe(0.526);
        expect(sun.angle).toBeCloseTo((0.263 * Math.PI) / 180, 8); // Falcor's half-angle alias, no storage of its own
        sun.angle = (0.5 * Math.PI) / 180;
        expect(sun.angularDiameterDeg).toBeCloseTo(1, 8);
        const point = new LightBridge(LightType.Point, "p");
        expect(point.radius).toBe(0);
        point.radius = 0.1;
        expect(point.radius).toBe(0.1);
        expect(() => (point.radius = -0.1)).toThrow(RangeError);
    });
});

describe("A401 light size: glTF scenes may record a size in light.extras (KHR_lights_punctual has none)", () => {
    const build = (extras: unknown[], types: ("point" | "spot" | "directional")[] = ["point", "directional"]) => {
        const doc = JSON.parse(new TextDecoder().decode(buildLightAnimationGltf({
            lights: types.map((type) => ({ type, intensity: 5, ...(type === "spot" ? { spot: { innerConeAngle: 0.2, outerConeAngle: 0.5 } } : {}) })),
            nodes: types.map((_t, i) => ({ light: i, translation: [i, 2, 0] as const })),
            channels: [],
        })));
        doc.extensions.KHR_lights_punctual.lights.forEach((l: { extras?: unknown }, i: number) => { if (extras[i] !== undefined) l.extras = extras[i]; });
        return new TextEncoder().encode(JSON.stringify(doc));
    };

    it("glTF stays 0 unless the scene records a size", async () => {
        const { lights } = await GltfImporter.parseToDescs(build([undefined, undefined]));
        expect(lights.map((l) => [l.radius, l.angularDiameterDeg])).toEqual([[undefined, undefined], [undefined, undefined]]);
        expect(lights.map((l) => effectiveLightType(l))).toEqual([LightType.Point, LightType.Directional]);
    });

    it("extras.radius sizes a point or spot light and extras.angularDiameterDeg a sun", async () => {
        const { lights } = await GltfImporter.parseToDescs(build([{ radius: 0.25 }, { angularDiameterDeg: 0.526 }, { radius: 0.1 }], ["point", "directional", "spot"]));
        expect(lights[0]!.radius).toBe(0.25);
        expect(effectiveLightType(lights[0]!)).toBe(LightType.Sphere);
        expect(lights[1]!.angularDiameterDeg).toBe(0.526);
        expect(effectiveLightType(lights[1]!)).toBe(LightType.Distant);
        expect(lights[2]!.radius).toBe(0.1);
        expect(lights[2]!.openingAngle).toBeCloseTo(0.5, 6);
    });

    it("a negative size in the scene is an error, not a silent default", async () => {
        await expect(GltfImporter.parseToDescs(build([{ radius: -1 }]))).rejects.toThrow(RangeError);
    });
});

describe("A401 light size: one definition (LightSize.ts)", () => {
    it("defaults are zero and the COMPAT sun is Blender's 0.526 deg", () => {
        expect(kDefaultLightRadius).toBe(0);
        expect(kDefaultSunAngularDiameterDeg).toBe(0);
        expect(kCompatSunAngularDiameterDeg).toBe(0.526);
    });

    it("degrees (full angle) and the half-angle in radians convert both ways", () => {
        expect(angularDiameterDegToHalfAngleRad(0.526)).toBeCloseTo((0.263 * Math.PI) / 180, 12);
        expect(halfAngleRadToAngularDiameterDeg(angularDiameterDegToHalfAngleRad(1.5))).toBeCloseTo(1.5, 12);
    });

    it("the range check rejects a full angle of 180 degrees or more", () => {
        expect(() => checkAngularDiameterDeg(180)).toThrow(RangeError);
        expect(checkAngularDiameterDeg(179.9)).toBe(179.9);
        expect(checkAngularDiameterDeg(undefined)).toBeUndefined();
    });
});
