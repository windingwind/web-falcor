/** FaceSdfShadow CPU side: the procedural threshold map, its lookup, the light threshold and the head-planar projection. */
import { describe, expect, it } from "vitest";
import {
    Properties,
    float3,
    matrixFromRotationAxisAngle,
    matrixFromScaling,
    matrixFromTranslation,
    mulMat,
    type Device,
} from "@web-falcor/falcor";
import { CharacterStyleBindings, type CharacterHeadBinding } from "../src/Stylize/CharacterStyleBindings.js";
import { FaceSdfShadow, FaceShadowLight, FaceShadowMapping, kDefaultFaceSdfShadowSettings } from "../src/Stylize/FaceSdfShadow.js";
import {
    faceShadowCoverage,
    faceShadowThreshold,
    generateFaceShadowMap,
    headAxes,
    headFrameProjection,
    kDefaultFaceShadowShape,
    projectToFace,
    sampleFaceShadowMap,
    worldDirectionToLocal,
    type FaceShadowMap,
} from "../src/Stylize/FaceShadowMap.js";

// A head facing +Z with +Y up, centred 5 cm above its node (as a head joint sits at the neck).
const kHead: CharacterHeadBinding = { node: 0, origin: [0, 0.05, 0], forward: [0, 0, 1], up: [0, 1, 0], faceShadowMap: "" };
const kFaceSize = 0.25;

/** A direction towards the light at `azimuthDegrees` from forward, turned towards +side (the character's left). */
function lightAtAzimuth(azimuthDegrees: number, elevationDegrees = 0): number[] {
    const azimuth = (azimuthDegrees * Math.PI) / 180;
    const elevation = (elevationDegrees * Math.PI) / 180;
    return [Math.sin(azimuth) * Math.cos(elevation), Math.sin(elevation), Math.cos(azimuth) * Math.cos(elevation)];
}

describe("generateFaceShadowMap", () => {
    const map = generateFaceShadowMap(128);

    it("stays inside [minimum, maximum] and increases strictly from the map's left to its right edge on every row", () => {
        let smallestStep = Infinity;
        for (let row = 0; row < map.height; row++) {
            for (let column = 0; column < map.width; column++) {
                const value = map.data[row * map.width + column]!;
                expect(value).toBeGreaterThanOrEqual(kDefaultFaceShadowShape.minimum);
                expect(value).toBeLessThanOrEqual(kDefaultFaceShadowShape.maximum);
                if (column > 0) smallestStep = Math.min(smallestStep, value - map.data[row * map.width + column - 1]!);
            }
        }
        // Strictly increasing rows: each row's shadow boundary is one point that sweeps across as the light turns.
        expect(smallestStep).toBeGreaterThan(0);
    });

    it("is deterministic and carries the painted nose shadow (lower threshold beside the nose than on the brow row)", () => {
        expect(generateFaceShadowMap(128).data).toEqual(map.data);
        const besideNose = sampleFaceShadowMap(map, 0.46, 0.57);
        const sameColumnOnBrow = sampleFaceShadowMap(map, 0.46, 0.3);
        expect(besideNose).toBeLessThan(sameColumnOnBrow - 0.03);
    });

    it("rejects resolutions below two texels", () => {
        expect(() => generateFaceShadowMap(1)).toThrow(/resolution must be an integer >= 2/);
    });
});

describe("sampleFaceShadowMap", () => {
    // 2 x 2 map: 0 1 / 2 3.
    const map: FaceShadowMap = { width: 2, height: 2, data: new Float32Array([0, 1, 2, 3]) };

    it("returns texel values at texel centres, interpolates between them and clamps outside the map", () => {
        expect(sampleFaceShadowMap(map, 0.25, 0.25)).toBe(0);
        expect(sampleFaceShadowMap(map, 0.75, 0.75)).toBe(3);
        expect(sampleFaceShadowMap(map, 0.5, 0.25)).toBeCloseTo(0.5, 12);
        expect(sampleFaceShadowMap(map, 0.5, 0.5)).toBeCloseTo(1.5, 12);
        expect(sampleFaceShadowMap(map, -3, 0.25)).toBe(0);
        expect(sampleFaceShadowMap(map, 4, 7)).toBe(3);
    });
});

describe("faceShadowCoverage", () => {
    it("lights a point whose map value exceeds the threshold, with a symmetric anti-aliasing band", () => {
        expect(faceShadowCoverage(0.6, 0.5, 0)).toBe(0);
        expect(faceShadowCoverage(0.5, 0.5, 0)).toBe(1);
        expect(faceShadowCoverage(0.5, 0.5, 0.1)).toBeCloseTo(0.5, 12);
        expect(faceShadowCoverage(0.56, 0.5, 0.1)).toBe(0);
        expect(faceShadowCoverage(0.44, 0.5, 0.1)).toBe(1);
    });

    it("leaves the whole procedural map lit by a frontal light and shadowed by a light from behind at the default softness", () => {
        const softness = kDefaultFaceSdfShadowSettings.softness;
        expect(faceShadowCoverage(kDefaultFaceShadowShape.minimum, 0, softness)).toBe(0);
        expect(faceShadowCoverage(kDefaultFaceShadowShape.maximum, 1, softness)).toBe(1);
    });
});

describe("faceShadowThreshold", () => {
    const axes = headAxes(kHead);
    const threshold = (light: number[], fadeStart = 60) => faceShadowThreshold(light, axes, fadeStart);

    it("maps the horizontal light angle to [0, 1]: front 0, side 0.5, behind 1", () => {
        expect(threshold(lightAtAzimuth(0)).threshold).toBe(0);
        expect(threshold(lightAtAzimuth(90)).threshold).toBeCloseTo(0.5, 12);
        expect(threshold(lightAtAzimuth(45)).threshold).toBeCloseTo(0.25, 12);
        expect(threshold(lightAtAzimuth(180)).threshold).toBeCloseTo(1, 12);
    });

    it("mirrors the map for light from the character's right and gives both sides the same threshold", () => {
        const left = threshold(lightAtAzimuth(60));
        const right = threshold(lightAtAzimuth(-60));
        expect(left.mirrored).toBe(false);
        expect(right.mirrored).toBe(true);
        expect(right.threshold).toBeCloseTo(left.threshold, 12);
    });

    it("fades the threshold to 0 between the fade start and a vertical light, above and below alike", () => {
        expect(threshold(lightAtAzimuth(90, 45)).threshold).toBeCloseTo(0.5, 12);
        expect(threshold(lightAtAzimuth(90, 75)).threshold).toBeCloseTo(0.25, 12);
        expect(threshold(lightAtAzimuth(90, -75)).threshold).toBeCloseTo(0.25, 12);
        expect(threshold(lightAtAzimuth(90, 90)).threshold).toBeCloseTo(0, 12);
        // A fade start of 90 deg keeps the pure azimuth rule.
        expect(threshold(lightAtAzimuth(90, 80), 90).threshold).toBeCloseTo(0.5, 12);
    });
});

describe("headFrameProjection", () => {
    it("puts the head origin at the map centre, side to the right and up to the top of the map", () => {
        const projection = headFrameProjection(kHead, matrixFromTranslation(new float3(0, 0, 0)), kFaceSize);
        const [centerU, centerV] = projectToFace(projection, [0, 0.05, 0]);
        expect(centerU).toBeCloseTo(0.5, 12);
        expect(centerV).toBeCloseTo(0.5, 12);
        const [u, v] = projectToFace(projection, [0.1, 0.05 + 0.05, 0.3]);
        expect(u).toBeCloseTo(0.5 + 0.1 / kFaceSize, 12);
        expect(v).toBeCloseTo(0.5 - 0.05 / kFaceSize, 12);
    });

    // float4x4 stores float32, so a moved head agrees to float32 precision.
    it("follows the node: a point fixed to a moved, turned and scaled head keeps its map coordinates and light angle", () => {
        const rest = headFrameProjection(kHead, matrixFromTranslation(new float3(0, 0, 0)), kFaceSize);
        const world = mulMat(
            matrixFromTranslation(new float3(1, 1.5, -2)),
            mulMat(matrixFromRotationAxisAngle(0.7, new float3(0.2, 1, 0.1)), matrixFromScaling(new float3(2, 2, 2))),
        );
        const moved = headFrameProjection(kHead, world, kFaceSize);
        const localPoint = [0.04, 0.09, 0.1];
        const worldPoint = [0, 1, 2].map((r) => world.get(r, 0) * 0.04 + world.get(r, 1) * 0.09 + world.get(r, 2) * 0.1 + world.get(r, 3));
        const [restU, restV] = projectToFace(rest, localPoint);
        const [movedU, movedV] = projectToFace(moved, worldPoint);
        expect(movedU).toBeCloseTo(restU, 5);
        expect(movedV).toBeCloseTo(restV, 5);
        // A light turned with the head keeps its threshold.
        const localLight = lightAtAzimuth(50, 20);
        const worldLight = [0, 1, 2].map(
            (r) => world.get(r, 0) * localLight[0]! + world.get(r, 1) * localLight[1]! + world.get(r, 2) * localLight[2]!,
        );
        const turned = faceShadowThreshold(worldDirectionToLocal(world, worldLight), moved.axes, 60);
        expect(turned.threshold).toBeCloseTo(faceShadowThreshold(localLight, rest.axes, 60).threshold, 5);
    });

    it("rebuilds orthonormal axes from a binding within the bindings' tolerance", () => {
        const axes = headAxes({ ...kHead, up: [0.0009, 1, 0] });
        expect(axes.side[0]).toBeCloseTo(1, 5);
        expect(axes.up[0] * axes.forward[0] + axes.up[1] * axes.forward[1] + axes.up[2] * axes.forward[2]).toBeCloseTo(0, 12);
    });
});

describe("FaceSdfShadow properties", () => {
    // setProperties touches no GPU state, so a placeholder device is enough here.
    const device = {} as Device;
    const bindings = { materials: [{ material: "Face", part: "Face", head: 0 }], heads: [{ node: 3, faceShadowMap: "face.png" }] };

    it("reads every property by name and round-trips through getProperties", () => {
        const pass = new FaceSdfShadow(
            device,
            new Properties({
                bindings,
                strength: 0.8,
                shadowColor: [0.7, 0.5, 0.5],
                softness: 0.05,
                faceMapping: "TextureCoordinates",
                faceSize: 0.3,
                light: "Explicit",
                lightDirection: [1, 0, 1],
                elevationFadeStart: 70,
            }),
        );
        expect(pass.settings.mapping).toBe(FaceShadowMapping.TextureCoordinates);
        expect(pass.settings.light).toBe(FaceShadowLight.Explicit);
        expect(pass.bindings.headBindings[0]!.faceShadowMap).toBe("face.png");
        const again = new FaceSdfShadow(device, pass.getProperties());
        expect(again.getProperties().toJSON()).toEqual(pass.getProperties().toJSON());
    });

    it("rejects an invalid update as a whole and keeps the previous settings", () => {
        const pass = new FaceSdfShadow(device, new Properties({ strength: 0.5 }));
        const before = JSON.stringify(pass.getProperties().toJSON());
        const invalid: Record<string, unknown>[] = [
            { strength: 0.2, softness: 0.5 },
            { strength: 0.2, faceMapping: "Spherical" },
            { strength: 0.2, shadowColor: [1.5, 0, 0] },
            { strength: 0.2, lightDirection: [0, 0, 0] },
            { strength: 0.2, faceSize: 0 },
            { strength: 0.2, elevationFadeStart: 91 },
            { strength: 0.2, bindings: { heads: [{ node: 0, forward: [0, 0, 2] }] } },
            { strength: 0.2, strenght: 0.1 },
        ];
        for (const update of invalid) {
            expect(() => pass.setProperties(new Properties(update))).toThrow(/FaceSdfShadow/);
            expect(JSON.stringify(pass.getProperties().toJSON())).toBe(before);
        }
        expect(pass.bindings).toBe(CharacterStyleBindings.kEmpty);
    });
});
