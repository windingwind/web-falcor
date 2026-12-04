/**
 * Animated glTF punctual lights: KHR_animation_pointer decoding, light property sampling, and the importer's
 * light tracks next to ordinary node-transform channels (GltfImporter.parseToDescs, no GPU).
 */

import { describe, expect, it, vi } from "vitest";
import { GltfImporter } from "../src/Scene/Importer/GltfImporter.js";
import { kLightDataSize, LightType, packLights, SceneLight, SpotFalloff } from "../src/Scene/SceneData.js";
import { parseAnimationPointer } from "../src/Scene/Importer/GltfAnimationPointer.js";
import {
    AnimatedLightProperty,
    lightPropertyTimeRange,
    sampleLightProperties,
    validateLightPropertyTrack,
    type LightPropertyAnimation,
} from "../src/Scene/Animation/LightAnimation.js";
import { Logger } from "../src/Utils/Logger.js";
import { axisAngleQuaternion, buildLightAnimationGltf, multiplyQuaternions } from "./fixtures/light-animation-gltf.js";

// glTF spot lights aim down local -Z; a -90 degree turn about X aims them straight down (-Y).
const kAimDown = axisAngleQuaternion([1, 0, 0], -Math.PI / 2);
const kSpot = { innerConeAngle: 0.25, outerConeAngle: 0.35 };

function track(property: AnimatedLightProperty, times: number[], values: number[], interp: "LINEAR" | "STEP" | "CUBICSPLINE" = "LINEAR") {
    return { property, times: Float32Array.from(times), values: Float32Array.from(values), interp };
}

describe("parseAnimationPointer", () => {
    it("decodes node transform and light property pointers", () => {
        expect(parseAnimationPointer("/nodes/3/rotation")).toEqual({ kind: "node", node: 3, path: "rotation" });
        expect(parseAnimationPointer("/extensions/KHR_lights_punctual/lights/2/intensity")).toEqual({
            kind: "light",
            light: 2,
            property: AnimatedLightProperty.Intensity,
        });
        expect(parseAnimationPointer("/extensions/KHR_lights_punctual/lights/0/spot/outerConeAngle")).toEqual({
            kind: "light",
            light: 0,
            property: AnimatedLightProperty.OuterConeAngle,
        });
    });

    it("reports other pointers as unsupported instead of guessing", () => {
        for (const pointer of [
            "/materials/0/pbrMetallicRoughness/baseColorFactor",
            "/nodes/-1/rotation",
            "/extensions/KHR_lights_punctual/lights/0/range",
            "",
        ]) {
            expect(parseAnimationPointer(pointer)).toEqual({ kind: "unsupported", pointer });
        }
    });
});

describe("sampleLightProperties", () => {
    const spotAnimation: LightPropertyAnimation = {
        color: [1, 0.5, 0.25],
        intensity: 2,
        spot: kSpot,
        tracks: [track(AnimatedLightProperty.Intensity, [0, 1], [2, 6])],
    };

    it("multiplies color by the animated intensity and keeps unanimated members authored", () => {
        const sampled = sampleLightProperties(spotAnimation, 0.5);
        expect(sampled.intensity.x).toBeCloseTo(4, 6);
        expect(sampled.intensity.y).toBeCloseTo(2, 6);
        expect(sampled.intensity.z).toBeCloseTo(1, 6);
        expect(sampled.openingAngle).toBeCloseTo(kSpot.outerConeAngle, 6);
        expect(sampled.penumbraAngle).toBeCloseTo(kSpot.outerConeAngle - kSpot.innerConeAngle, 6);
    });

    it("holds the end keys outside the track range", () => {
        expect(sampleLightProperties(spotAnimation, -1).intensity.x).toBeCloseTo(2, 6);
        expect(sampleLightProperties(spotAnimation, 5).intensity.x).toBeCloseTo(6, 6);
    });

    it("steps color and interpolates cone angles with a cubic spline", () => {
        const animation: LightPropertyAnimation = {
            color: [1, 1, 1],
            intensity: 1,
            spot: kSpot,
            tracks: [
                track(AnimatedLightProperty.Color, [0, 0.5], [1, 0, 0, 0, 0, 1], "STEP"),
                // Zero tangents: the Hermite spline eases from 0.3 to 0.5 with the midpoint exactly halfway.
                track(AnimatedLightProperty.OuterConeAngle, [0, 1], [0, 0.3, 0, 0, 0.5, 0], "CUBICSPLINE"),
            ],
        };
        const early = sampleLightProperties(animation, 0.49);
        const late = sampleLightProperties(animation, 0.5);
        expect([early.intensity.x, early.intensity.z]).toEqual([1, 0]);
        expect([late.intensity.x, late.intensity.z]).toEqual([0, 1]);
        expect(sampleLightProperties(animation, 0.5).openingAngle).toBeCloseTo(0.4, 6);
        expect(sampleLightProperties(animation, 0.25).openingAngle).toBeLessThan(0.35);
    });

    it("never emits negative light and leaves non-spot lights without cone angles", () => {
        const point: LightPropertyAnimation = {
            color: [1, 1, 1],
            intensity: 1,
            tracks: [track(AnimatedLightProperty.Intensity, [0, 1], [1, -3])],
        };
        const sampled = sampleLightProperties(point, 1);
        expect([sampled.intensity.x, sampled.intensity.y, sampled.intensity.z]).toEqual([0, 0, 0]);
        expect(sampled.openingAngle).toBeUndefined();
    });

    it("reports the key range and rejects malformed tracks", () => {
        expect(lightPropertyTimeRange(spotAnimation)).toEqual({ start: 0, end: 1 });
        expect(() => validateLightPropertyTrack(track(AnimatedLightProperty.Color, [0, 1], [1, 0, 0]))).toThrow(/expected 6/);
        expect(() => validateLightPropertyTrack(track(AnimatedLightProperty.Intensity, [0, 1], [1, 2, 3, 4], "CUBICSPLINE"))).toThrow(
            /expected 6/,
        );
    });
});

describe("GltfImporter light animation", () => {
    const tiltedAim = multiplyQuaternions(axisAngleQuaternion([0, 0, 1], Math.PI / 6), kAimDown);

    it("marks only imported spots and preserves the native packed layout", async () => {
        const { lights } = await GltfImporter.parseToDescs(buildLightAnimationGltf({
            lights: [{ type: "spot", spot: kSpot }, { type: "point" }, { type: "directional" }, { type: "spot" }],
            nodes: [{ light: 0 }, { light: 1 }, { light: 2 }, { light: 3 }],
            channels: [],
        }));
        expect(lights.map(light => light.type)).toEqual([LightType.Point, LightType.Point, LightType.Directional, LightType.Point]);
        expect(lights.map(light => light.spotFalloff)).toEqual([SpotFalloff.Khronos, undefined, undefined, SpotFalloff.Khronos]);
        expect(lights[3]).toMatchObject({ openingAngle: Math.PI / 4, penumbraAngle: Math.PI / 4 });

        const imported = new SceneLight(lights[0]!);
        const native = new SceneLight({ ...lights[0]!, spotFalloff: undefined });
        const packed = packLights([native, imported]);
        expect(native.spotFalloff).toBe(SpotFalloff.Falcor);
        expect(packed.byteLength).toBe(2 * kLightDataSize);
        const rows = new DataView(packed);
        expect(rows.getUint32(92, true)).toBe(SpotFalloff.Falcor);
        expect(rows.getUint32(kLightDataSize + 92, true)).toBe(SpotFalloff.Khronos);
        rows.setUint32(kLightDataSize + 92, SpotFalloff.Falcor, true);
        expect(new Uint8Array(packed, kLightDataSize)).toEqual(new Uint8Array(packed, 0, kLightDataSize));
    });

    it("attaches pointer tracks to the light and keeps node rotation as an ordinary channel", async () => {
        const bytes = buildLightAnimationGltf({
            lights: [{ type: "spot", color: [1, 1, 1], intensity: 2, spot: kSpot }],
            nodes: [{ light: 0, translation: [0, 2, 0], rotation: kAimDown }],
            channels: [
                { node: 0, path: "rotation", times: [0, 1], values: [...kAimDown, ...tiltedAim] },
                { pointer: "/extensions/KHR_lights_punctual/lights/0/intensity", times: [0, 1], values: [2, 8] },
            ],
        });
        const parsed = await GltfImporter.parseToDescs(bytes);
        expect(parsed.animations).toHaveLength(1);
        expect(parsed.animations[0]).toMatchObject({ nodeID: 0, path: "rotation", interp: "LINEAR" });
        const light = parsed.lights[0]!;
        expect(light.nodeID).toBe(0);
        expect(light.propertyAnimation?.tracks.map((entry) => entry.property)).toEqual([AnimatedLightProperty.Intensity]);
        expect(light.propertyAnimation?.spot).toEqual(kSpot);
        const sampled = sampleLightProperties(light.propertyAnimation!, 0.5);
        expect(sampled.intensity.x).toBeCloseTo(5, 6);

        const sceneLight = new SceneLight(light);
        sceneLight.openingAngle = sampled.openingAngle;
        sceneLight.penumbraAngle = sampled.penumbraAngle;
        const row = new DataView(packLights([sceneLight]));
        expect(row.getFloat32(28, true)).toBeCloseTo(kSpot.outerConeAngle, 6);
        expect(row.getFloat32(52, true)).toBeCloseTo(kSpot.outerConeAngle - kSpot.innerConeAngle, 6);
        expect(row.getUint32(92, true)).toBe(SpotFalloff.Khronos);
    });

    it("reads a node pointer exactly like the equivalent node/path channel", async () => {
        const common = { lights: [{ type: "point" as const }], nodes: [{ light: 0, translation: [0, 1, 0] as [number, number, number] }] };
        const viaPath = await GltfImporter.parseToDescs(
            buildLightAnimationGltf({ ...common, channels: [{ node: 0, path: "translation", times: [0, 2], values: [0, 1, 0, 3, 1, 0] }] }),
        );
        const viaPointer = await GltfImporter.parseToDescs(
            buildLightAnimationGltf({
                ...common,
                channels: [{ pointer: "/nodes/0/translation", times: [0, 2], values: [0, 1, 0, 3, 1, 0] }],
            }),
        );
        expect(Array.from(viaPointer.animations[0]!.values)).toEqual(Array.from(viaPath.animations[0]!.values));
        expect(viaPointer.animations[0]).toMatchObject({ nodeID: 0, path: "translation" });
        expect(viaPointer.lights[0]!.propertyAnimation).toBeUndefined();
    });

    it("skips unsupported pointers with one warning and still imports the rest", async () => {
        const warn = vi.spyOn(Logger, "warning").mockImplementation(() => {});
        const pointer = "/materials/0/pbrMetallicRoughness/baseColorFactor";
        const parsed = await GltfImporter.parseToDescs(
            buildLightAnimationGltf({
                lights: [{ type: "point" }],
                nodes: [{ light: 0 }],
                channels: [
                    { pointer, times: [0, 1], values: [1, 1, 1, 1, 0, 0, 0, 1] },
                    { pointer, times: [0, 1], values: [1, 1, 1, 1, 0, 0, 0, 1] },
                ],
                floorHalfSize: 1,
            }),
        );
        expect(parsed.animations).toHaveLength(0);
        expect(parsed.meshes.length).toBeGreaterThan(0);
        expect(warn.mock.calls.filter(([message]) => String(message).includes(pointer))).toHaveLength(1);
        warn.mockRestore();
    });

    it("shares one light definition's tracks across every node that references it", async () => {
        const parsed = await GltfImporter.parseToDescs(
            buildLightAnimationGltf({
                lights: [{ type: "point", color: [0, 1, 0] }],
                nodes: [
                    { light: 0, translation: [-1, 1, 0] },
                    { light: 0, translation: [1, 1, 0] },
                ],
                channels: [{ pointer: "/extensions/KHR_lights_punctual/lights/0/intensity", times: [0, 1], values: [0, 4] }],
            }),
        );
        expect(parsed.lights).toHaveLength(2);
        expect(parsed.lights[0]!.propertyAnimation!.tracks).toBe(parsed.lights[1]!.propertyAnimation!.tracks);
        expect(sampleLightProperties(parsed.lights[1]!.propertyAnimation!, 0.25).intensity.y).toBeCloseTo(1, 6);
    });
});
