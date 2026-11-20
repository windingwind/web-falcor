/**
 * GridVolume placement (the volume -> world transform native GridVolume inherits from Animatable): the default keeps
 * the grid's own index -> world map bit for bit, a placed volume composes its transform after that map (index voxels
 * land where translation, rotation and scale put them, and the inverse maps back), bounds follow the transformed
 * box, and a transform without an inverse is rejected without touching the volume.
 */

import { describe, expect, it } from "vitest";
import type { Device } from "../src/Core/API/Device.js";
import { Grid } from "../src/Scene/Volume/Grid.js";
import { GridVolume } from "../src/Scene/Volume/GridVolume.js";
import { buildBoxGrid, buildNanoVDBGrid } from "../src/Scene/Volume/VDBLoader.js";
import { float4x4, matrixFromRotationAxisAngle, matrixFromScaling, matrixFromTranslation, mulMat } from "../src/Utils/Math/Matrix.js";
import { float3 } from "../src/Utils/Math/Vector.js";

// A 1 x 0.5 x 0.25 m fog box with 5 cm voxels, centred on the origin (Grid.createBox in a pyscene).
const kVoxelSize = 0.05;
const kTolerance = 1e-5;

/** The grid only keeps the device for GPU uploads, which these host-side tests never make. */
const kNoDevice = {} as Device;

function boxVolume(): GridVolume {
    const volume = new GridVolume("box");
    volume.setGrid("density", new Grid(kNoDevice, buildNanoVDBGrid(buildBoxGrid(1, 0.5, 0.25, kVoxelSize))));
    return volume;
}

/** Row-major 4x4 (translation in column 3) applied to a point. */
function applyToPoint(matrix: readonly number[], point: readonly number[]): number[] {
    return [0, 1, 2].map(
        (row) => matrix[row * 4]! * point[0]! + matrix[row * 4 + 1]! * point[1]! + matrix[row * 4 + 2]! * point[2]! + matrix[row * 4 + 3]!,
    );
}

/** Translate by (2, 1, -3), rotate 90 deg about +y, scale x by 2: the order a scene node's TRS applies. */
function placement(): float4x4 {
    const rotation = matrixFromRotationAxisAngle(Math.PI / 2, new float3(0, 1, 0));
    return mulMat(mulMat(matrixFromTranslation(new float3(2, 1, -3)), rotation), matrixFromScaling(new float3(2, 1, 1)));
}

describe("GridVolume transform", () => {
    it("defaults to none, so the GPU matrices are the grid's own (bit for bit)", () => {
        const volume = boxVolume();
        const grid = volume.densityGrid!;
        expect(volume.transform).toBeNull();
        expect(volume.indexToWorldMatrix).toEqual(grid.indexToWorldMatrix);
        expect(volume.worldToIndexMatrix).toEqual(grid.worldToIndexMatrix);
        expect(volume.bounds).toEqual(grid.worldBounds);
    });

    it("places index voxels where the node's translation, rotation and scale put them", () => {
        const volume = boxVolume();
        volume.transform = placement();
        // Index voxel (10, 0, 0) is 0.5 m along the grid's +x; scaled to 1 m, turned onto -z, moved to (2, 1, -3).
        const world = applyToPoint(volume.indexToWorldMatrix!, [10, 0, 0]);
        expect(world[0]).toBeCloseTo(2, 5);
        expect(world[1]).toBeCloseTo(1, 5);
        expect(world[2]).toBeCloseTo(-4, 5);
        const back = applyToPoint(volume.worldToIndexMatrix!, world);
        back.forEach((value, axis) => expect(Math.abs(value - [10, 0, 0][axis]!)).toBeLessThan(kTolerance));
    });

    it("bounds the transformed box", () => {
        const volume = boxVolume();
        const local = volume.bounds!;
        volume.transform = placement();
        const placed = volume.bounds!;
        // x' = 2 + z, y' = 1 + y, z' = -3 - 2x: the extents swap between x and z, and z doubles.
        expect(placed.min[0]).toBeCloseTo(2 + local.min[2], 5);
        expect(placed.max[0]).toBeCloseTo(2 + local.max[2], 5);
        expect(placed.min[1]).toBeCloseTo(1 + local.min[1], 5);
        expect(placed.min[2]).toBeCloseTo(-3 - 2 * local.max[0], 5);
        expect(placed.max[2]).toBeCloseTo(-3 - 2 * local.min[0], 5);
    });

    it("rejects a transform without an inverse and keeps the previous one", () => {
        const volume = boxVolume();
        volume.transform = placement();
        const before = volume.indexToWorldMatrix;
        expect(() => (volume.transform = matrixFromScaling(new float3(1, 0, 1)))).toThrow();
        const nonFinite = float4x4.identity();
        nonFinite.set(0, 3, Number.NaN);
        expect(() => (volume.transform = nonFinite)).toThrow(/finite/);
        expect(volume.indexToWorldMatrix).toEqual(before);
    });

    it("returns to the grid's own map when the transform is cleared", () => {
        const volume = boxVolume();
        volume.transform = placement();
        volume.transform = null;
        expect(volume.indexToWorldMatrix).toEqual(volume.densityGrid!.indexToWorldMatrix);
    });
});
