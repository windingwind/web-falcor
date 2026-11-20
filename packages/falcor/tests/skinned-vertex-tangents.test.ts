/**
 * Vertex tangents of deformed meshes (skinVertices, applyMorph): a skinned or morphed vertex gets its tangent
 * transformed with the deformation and re-orthonormalised against the deformed normal, with the handedness kept;
 * vertices without a tangent keep theirs, and a tangent that collapses onto the normal falls back to
 * perp_stark(normal).
 */

import { describe, expect, it } from "vitest";
import {
    applyMorph,
    deformTangent,
    hasVertexTangent,
    kMinTangentNormalSine,
    skinVertices,
    type MorphDesc,
    type SkinDesc,
} from "../src/Scene/Animation/SceneAnimation.js";
import type { StaticVertex } from "../src/Scene/SceneData.js";
import { perpStark } from "../src/Scene/TangentSpace.js";
import { float4x4, matrixFromRotationAxisAngle, transformVector } from "../src/Utils/Math/Matrix.js";
import { float2, float3, float4 } from "../src/Utils/Math/Vector.js";

type V3 = [number, number, number];

// Skin matrices are float32; the expectations below are float64 math on the same float32 entries.
const kTolerance = 1e-6;

function vertex(normal: V3, tangent: [number, number, number, number]): StaticVertex {
    return { position: new float3(0, 0, 0), normal: new float3(...normal), tangent: new float4(...tangent), texCrd: new float2(0, 0) };
}

/** Skin of `count` vertices; each vertex blends joint 0 and joint 1 with `upperWeights[i]` on joint 1. */
function twoJointSkin(upperWeights: number[]): SkinDesc {
    const boneIDs = new Uint32Array(upperWeights.length * 4);
    const weights = new Float32Array(upperWeights.length * 4);
    upperWeights.forEach((upper, index) => {
        boneIDs[index * 4 + 1] = 1;
        weights[index * 4] = 1 - upper;
        weights[index * 4 + 1] = upper;
    });
    return { boneNodeIDs: [0, 1], inverseBind: [float4x4.identity(), float4x4.identity()], boneIDs, weights };
}

function toArray(v: float3 | float4): V3 {
    return [v.x, v.y, v.z];
}

function dot(a: V3, b: V3): number {
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
}

function normalize(a: V3): V3 {
    const length = Math.hypot(...a);
    return [a[0] / length, a[1] / length, a[2] / length];
}

function expectVectorClose(actual: V3, expected: V3, tolerance = kTolerance): void {
    for (let axis = 0; axis < 3; axis++) expect(Math.abs(actual[axis]! - expected[axis]!)).toBeLessThan(tolerance);
}

describe("skinVertices tangents", () => {
    // A rotation about a generic axis, so that every tangent component changes.
    const rotation = matrixFromRotationAxisAngle(1.1, new float3(1, 2, 3));

    it("rotates the tangent of a vertex bound to one rotated joint with the joint", () => {
        const bind = [vertex([0, 0, 1], [1, 0, 0, 1])];
        const [skinned] = skinVertices(bind, twoJointSkin([1]), [float4x4.identity(), rotation]);
        const expected = toArray(transformVector(rotation, new float3(1, 0, 0)));
        expectVectorClose(toArray(skinned!.tangent), expected);
        expect(skinned!.tangent.w).toBe(1);
    });

    it("keeps the blended tangent a unit vector orthogonal to the blended normal", () => {
        const upperWeights = [0.1, 0.35, 0.5, 0.8];
        const bind = upperWeights.map(() => vertex([0, 0, 1], [1, 0, 0, 1]));
        const skinned = skinVertices(bind, twoJointSkin(upperWeights), [float4x4.identity(), rotation]);
        skinned.forEach((v, index) => {
            const normal = toArray(v.normal);
            const tangent = toArray(v.tangent);
            expect(Math.abs(Math.hypot(...tangent) - 1)).toBeLessThan(kTolerance);
            expect(Math.abs(dot(tangent, normal))).toBeLessThan(kTolerance);
            // The direction is the linear blend of the joint tangents with its normal component removed.
            const upper = upperWeights[index]!;
            const rotated = toArray(transformVector(rotation, new float3(1, 0, 0)));
            const blended: V3 = [1 - upper + upper * rotated[0], upper * rotated[1], upper * rotated[2]];
            const along = dot(blended, normal);
            expectVectorClose(
                tangent,
                normalize([blended[0] - along * normal[0], blended[1] - along * normal[1], blended[2] - along * normal[2]]),
            );
        });
    });

    it("keeps the handedness sign", () => {
        const bind = [vertex([0, 0, 1], [0, 1, 0, -1]), vertex([0, 0, 1], [0, 1, 0, 1])];
        const skinned = skinVertices(bind, twoJointSkin([0.5, 0.5]), [float4x4.identity(), rotation]);
        expect(skinned[0]!.tangent.w).toBe(-1);
        expect(skinned[1]!.tangent.w).toBe(1);
    });

    it("leaves vertices without a tangent unchanged", () => {
        const zeroTangent = vertex([0, 0, 1], [0, 0, 0, 0]);
        const invalidSign = vertex([0, 0, 1], [1, 0, 0, 0]);
        expect(hasVertexTangent(zeroTangent.tangent)).toBe(false);
        expect(hasVertexTangent(invalidSign.tangent)).toBe(false);
        const skinned = skinVertices([zeroTangent, invalidSign], twoJointSkin([1, 1]), [float4x4.identity(), rotation]);
        expect(skinned[0]!.tangent).toBe(zeroTangent.tangent);
        expect(skinned[1]!.tangent).toBe(invalidSign.tangent);
    });
});

describe("deformTangent", () => {
    const normal = new float3(0, 0, 1);

    it("falls back to perp_stark(normal) when the direction collapses onto the normal", () => {
        const fallback = perpStark(normal);
        const parallel = deformTangent(0, 0, 2, new float4(1, 0, 0, -1), normal);
        expect(toArray(parallel)).toEqual(fallback);
        expect(parallel.w).toBe(-1);
        expect(toArray(deformTangent(0, 0, 0, new float4(1, 0, 0, 1), normal))).toEqual(fallback);
        // Just above the threshold the residual direction is still used.
        const slanted = deformTangent(2 * kMinTangentNormalSine, 0, 1, new float4(1, 0, 0, 1), normal);
        expectVectorClose(toArray(slanted), [1, 0, 0]);
    });

    it("returns the bind tangent when both the direction and the normal are zero", () => {
        const bind = new float4(1, 0, 0, 1);
        expect(deformTangent(0, 0, 0, bind, new float3(0, 0, 0))).toBe(bind);
    });
});

describe("applyMorph tangents", () => {
    const bind = [vertex([0, 0, 1], [1, 0, 0, -1])];

    it("adds the weighted tangent deltas, then re-orthonormalises against the morphed normal", () => {
        const morph: MorphDesc = {
            nodeID: 0,
            baseWeights: [0],
            targets: [{ position: new Float32Array(3), normal: new Float32Array([0, 1, 0]), tangent: new Float32Array([0, 0, 1]) }],
        };
        const [morphed] = applyMorph(bind, morph, [0.5]);
        // Normal (0, 0.5, 1) and tangent (1, 0, 0.5) before orthonormalisation.
        const normal = normalize([0, 0.5, 1]);
        expectVectorClose(toArray(morphed!.normal), normal);
        const direction: V3 = [1, 0, 0.5];
        const along = dot(direction, normal);
        expectVectorClose(
            toArray(morphed!.tangent),
            normalize([direction[0] - along * normal[0], -along * normal[1], direction[2] - along * normal[2]]),
        );
        expect(morphed!.tangent.w).toBe(-1);
    });

    it("re-orthonormalises the bind tangent when the targets carry normal deltas only", () => {
        const morph: MorphDesc = {
            nodeID: 0,
            baseWeights: [0],
            targets: [{ position: new Float32Array(3), normal: new Float32Array([1, 0, 0]) }],
        };
        const [morphed] = applyMorph(bind, morph, [1]);
        const normal = toArray(morphed!.normal);
        expectVectorClose(normal, normalize([1, 0, 1]));
        expectVectorClose(toArray(morphed!.tangent), normalize([1, 0, -1]));
        expect(Math.abs(dot(toArray(morphed!.tangent), normal))).toBeLessThan(kTolerance);
    });

    it("leaves vertices without a tangent unchanged, even with tangent deltas", () => {
        const untangented = [vertex([0, 0, 1], [0, 0, 0, 0])];
        const morph: MorphDesc = {
            nodeID: 0,
            baseWeights: [0],
            targets: [{ position: new Float32Array(3), tangent: new Float32Array([1, 0, 0]) }],
        };
        expect(applyMorph(untangented, morph, [1])[0]!.tangent).toBe(untangented[0]!.tangent);
    });
});
