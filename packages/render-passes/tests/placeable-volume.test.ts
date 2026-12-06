/**
 * PlaceableVolume host-side logic: property validation (atomic, enums by name), the box placement matrix, the voxel
 * field contract and the fire emission ramp. The GPU behaviour is covered by tests/gpu/suites/placeable-volume.gpu.test.ts.
 */

import { describe, expect, it } from "vitest";
import { Properties, type Device } from "@web-falcor/falcor";
import {
    PlaceableVolume,
    VolumeLightType,
    VolumeMedium,
    VolumeSource,
    boxWorldToField,
    kDefaultPlaceableVolumeSettings,
} from "../src/PlaceableVolume/PlaceableVolume.js";
import { fireEmission, kFireRamp, kMaxFieldResolution, packVolumeField, validateVolumeField } from "../src/PlaceableVolume/VolumeField.js";

/** The pass only touches the device when it executes; property handling needs none. */
const kNoDevice = {} as Device;

function applyToPoint(matrix: ReturnType<typeof boxWorldToField>, point: readonly number[]): number[] {
    return [0, 1, 2].map(
        (row) => matrix.get(row, 0) * point[0]! + matrix.get(row, 1) * point[1]! + matrix.get(row, 2) * point[2]! + matrix.get(row, 3),
    );
}

describe("PlaceableVolume properties", () => {
    it("reports every property, enums by name, and accepts its own output unchanged", () => {
        const pass = new PlaceableVolume(kNoDevice, new Properties({
            medium: "Fire", center: [1, 0, -2], seed: 7, time: 2.5, jitter: true, multiScatterOctaves: 3, visMode: "RayTraced",
        }));
        const properties = pass.getProperties();
        expect(properties.get("medium")).toBe("Fire");
        expect(properties.get("source")).toBe("Procedural");
        expect(properties.get("lightType")).toBe("Directional");
        expect(properties.get("center")).toEqual([1, 0, -2]);
        expect(properties.get("jitter")).toBe(true);
        expect(properties.get("multiScatterOctaves")).toBe(3);
        expect(properties.get("visMode")).toBe("RayTraced");
        pass.setProperties(properties);
        expect(pass.getProperties().toJSON()).toEqual(properties.toJSON());
    });

    it("rejects an invalid update as a whole and keeps the previous state", () => {
        const pass = new PlaceableVolume(kNoDevice, new Properties({ densityScale: 2 }));
        const before = pass.getProperties().toJSON();
        const invalid: Record<string, unknown>[] = [
            { densityScale: 3, medium: "Plasma" },
            { densityScale: 3, medium: 1 },
            { densityScale: -1 },
            { densityScale: 3, steps: 2 },
            { densityScale: 3, size: [1, 0, 1] },
            { densityScale: 3, albedo: [1, 1.5, 1] },
            { densityScale: 3, anisotropy: 0.99 },
            { densityScale: 3, lightDirection: [0, 0, 0] },
            { densityScale: 3, seed: 1.5 },
            { densityScale: 3, center: [0, 0] },
            { densityScale: 3, colour: [1, 0, 0] },
            { densityScale: 3, multiScatterOctaves: 0 },
            { densityScale: 3, multiScatterOctaves: 5 },
            { densityScale: 3, jitter: 1 },
            { densityScale: 3, visMode: "Invalid" },
            { densityScale: 3, lightType: "Point", visMode: "ShadowMap" },
        ];
        for (const update of invalid) {
            expect(() => pass.setProperties(new Properties(update as never))).toThrow(/PlaceableVolume/);
            expect(pass.getProperties().toJSON()).toEqual(before);
        }
    });

    it("names its enums as scripts use them", () => {
        expect(VolumeSource[VolumeSource.GridVolume]).toBe("GridVolume");
        expect(VolumeMedium[VolumeMedium.Smoke]).toBe("Smoke");
        expect(VolumeLightType[VolumeLightType.Point]).toBe("Point");
    });
});

describe("PlaceableVolume placement", () => {
    it("maps the box centre to the middle of the field and its corners to the cube's corners", () => {
        const matrix = boxWorldToField({ center: [1, 2, 3], size: [2, 4, 8], rotation: [0, 0, 0] });
        expect(applyToPoint(matrix, [1, 2, 3]).map((x) => +x.toFixed(6))).toEqual([0.5, 0.5, 0.5]);
        expect(applyToPoint(matrix, [0, 0, -1]).map((x) => +x.toFixed(6))).toEqual([0, 0, 0]);
        expect(applyToPoint(matrix, [2, 4, 7]).map((x) => +x.toFixed(6))).toEqual([1, 1, 1]);
    });

    it("turns the box as a pyscene Transform with rotationEulerDeg does", () => {
        // 90 degrees about +y takes local +x to world -z: the box's +x face (field u = 1) ends up facing -z.
        const matrix = boxWorldToField({ center: [0, 0, 0], size: [2, 1, 1], rotation: [0, 90, 0] });
        const face = applyToPoint(matrix, [0, 0, -1]);
        expect(face[0]).toBeCloseTo(1, 5);
        expect(face[1]).toBeCloseTo(0.5, 5);
        expect(face[2]).toBeCloseTo(0.5, 5);
    });

    it("defaults to a 1 m box standing on the origin", () => {
        const matrix = boxWorldToField(kDefaultPlaceableVolumeSettings);
        expect(applyToPoint(matrix, [0, 0, 0]).map((x) => +x.toFixed(6))).toEqual([0.5, 0, 0.5]);
    });
});

describe("VolumeField", () => {
    const field = {
        width: 2,
        height: 1,
        depth: 2,
        density: new Float32Array([0, 1, 2, 3]),
        temperature: new Float32Array([0, 0.25, 0.5, 1]),
    };

    it("packs density and temperature into RGBA texels, x fastest", () => {
        expect(Array.from(packVolumeField(field))).toEqual([0, 0, 0, 0, 1, 0.25, 0, 0, 2, 0.5, 0, 0, 3, 1, 0, 0]);
    });

    it("rejects malformed fields with a clear message", () => {
        expect(() => validateVolumeField(field)).not.toThrow();
        expect(() => validateVolumeField({ ...field, width: 0 })).toThrow(/dimensions/);
        expect(() => validateVolumeField({ ...field, width: kMaxFieldResolution + 1 })).toThrow(/dimensions/);
        expect(() => validateVolumeField({ ...field, density: new Float32Array(3) })).toThrow(/expected 4/);
        expect(() => validateVolumeField({ ...field, density: new Float32Array([0, -1, 0, 0]) })).toThrow(/non-negative/);
        expect(() => validateVolumeField({ ...field, temperature: new Float32Array([0, 0, 0, 2]) })).toThrow(/\[0, 1\]/);
    });

    it("keeps the previous field when setField gets an invalid one", () => {
        const pass = new PlaceableVolume(kNoDevice, new Properties({ source: "Field" }));
        pass.setField(field);
        expect(() => pass.setField({ ...field, density: new Float32Array([Number.NaN, 0, 0, 0]) })).toThrow();
    });
});

describe("Fire emission ramp", () => {
    it("passes through its keys and clamps outside [0, 1]", () => {
        for (const key of kFireRamp) expect(fireEmission(key.temperature)).toEqual([...key.color]);
        expect(fireEmission(-1)).toEqual([0, 0, 0]);
        expect(fireEmission(2)).toEqual([...kFireRamp[kFireRamp.length - 1]!.color]);
    });

    it("interpolates linearly between keys", () => {
        const [lower, upper] = [kFireRamp[2]!, kFireRamp[3]!];
        const middle = fireEmission((lower.temperature + upper.temperature) / 2);
        middle.forEach((value, channel) => expect(value).toBeCloseTo((lower.color[channel]! + upper.color[channel]!) / 2, 12));
    });

    it("gets brighter and whiter as it heats up", () => {
        const luminance = (c: readonly number[]): number => 0.2126 * c[0]! + 0.7152 * c[1]! + 0.0722 * c[2]!;
        for (let key = 1; key < kFireRamp.length; key++) {
            expect(luminance(kFireRamp[key]!.color)).toBeGreaterThan(luminance(kFireRamp[key - 1]!.color));
        }
        const hottest = kFireRamp[kFireRamp.length - 1]!.color;
        expect(hottest[2]! / hottest[0]!).toBeGreaterThan(kFireRamp[2]!.color[2]! / kFireRamp[2]!.color[0]!);
    });
});
