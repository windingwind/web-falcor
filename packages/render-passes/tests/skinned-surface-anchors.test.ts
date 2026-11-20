/** SkinnedSurfaceAnchors: anchor validation, GPU layouts, the CPU reference of the frame math and atomic property updates. */
import { describe, expect, it } from "vitest";
import { Properties } from "@web-falcor/falcor";
import {
    SkinnedSurfaceAnchors,
    SurfaceAnchorFlags,
    decodeSurfaceAnchorRecords,
    isUsableAnchor,
    kMaximumAnchorCount,
    kSurfaceAnchorRecordBytes,
    packSurfaceAnchors,
    parseSurfaceAnchors,
    type SurfaceAnchor,
} from "../src/SurfaceAnchors/SkinnedSurfaceAnchors.js";
import {
    SurfaceFrameFlags,
    barycentricWeights,
    buildSurfaceFrame,
    isDegenerateTriangle,
    orthonormalBasisTangent,
    transferDirection,
    type SurfaceTriangle,
    type SurfaceVec3,
} from "../src/SurfaceAnchors/SurfaceFrame.js";

/** The unit right triangle in the xy plane facing +z, UVs equal to xy. */
const kFlatTriangle: SurfaceTriangle = {
    positions: [
        [0, 0, 0],
        [1, 0, 0],
        [0, 1, 0],
    ],
    normals: [
        [0, 0, 1],
        [0, 0, 1],
        [0, 0, 1],
    ],
    tangents: null,
    texCoords: [
        [0, 0],
        [1, 0],
        [0, 1],
    ],
};

function makePass(properties: Record<string, unknown> = {}): SkinnedSurfaceAnchors {
    // The pass needs a device only to execute; property handling runs without one.
    return new SkinnedSurfaceAnchors(null as never, new Properties(properties as ConstructorParameters<typeof Properties>[0]));
}

function expectClose(actual: readonly number[], expected: readonly number[], digits = 9): void {
    expect(actual.length).toBe(expected.length);
    actual.forEach((value, index) => expect(value).toBeCloseTo(expected[index]!, digits));
}

/** Rotation by `angle` about the unit `axis` (Rodrigues). */
function rotate(vector: SurfaceVec3, axis: SurfaceVec3, angle: number): SurfaceVec3 {
    const [c, s] = [Math.cos(angle), Math.sin(angle)];
    const along = axis[0] * vector[0] + axis[1] * vector[1] + axis[2] * vector[2];
    const across: SurfaceVec3 = [
        axis[1] * vector[2] - axis[2] * vector[1],
        axis[2] * vector[0] - axis[0] * vector[2],
        axis[0] * vector[1] - axis[1] * vector[0],
    ];
    return [0, 1, 2].map((i) => vector[i]! * c + across[i]! * s + axis[i]! * along * (1 - c)) as unknown as SurfaceVec3;
}

describe("SkinnedSurfaceAnchors anchor list", () => {
    it("parses anchors and round-trips them through getProperties", () => {
        const anchors = [
            { instance: 0, triangle: 12, barycentrics: [0.25, 0.5] },
            { instance: 3, triangle: 0, barycentrics: [0, 1] },
        ];
        expect(parseSurfaceAnchors(anchors)).toEqual(anchors);
        const pass = makePass({ anchors, occlusionTolerance: 0.05 });
        expect(pass.anchorRecordCount).toBe(2);
        const properties = pass.getProperties().toJSON();
        expect(properties).toEqual({ anchors, occlusionTolerance: 0.05 });
        const copy = makePass(properties);
        expect(copy.getProperties().toJSON()).toEqual(properties);
    });

    it("rejects malformed anchors with the anchor index in the message", () => {
        const bad: [unknown, string][] = [
            [{ instance: 0 }, "expected a list of anchors"],
            [[7], "anchor 0: expected an object"],
            [[{ instance: -1, triangle: 0, barycentrics: [0, 0] }], "anchor 0: instance must be an integer"],
            [[{ instance: 0, triangle: 1.5, barycentrics: [0, 0] }], "anchor 0: triangle must be an integer"],
            [[{ instance: 0, triangle: 0, barycentrics: [0.6, 0.6] }], "anchor 0: barycentrics must be [u, v]"],
            [[{ instance: 0, triangle: 0, barycentrics: [-0.1, 0.2] }], "barycentrics must be"],
            [[{ instance: 0, triangle: 0, barycentrics: [Number.NaN, 0] }], "barycentrics must be"],
            [[{ instance: 0, triangle: 0, barycentrics: [0.1] }], "barycentrics must be"],
            [[{ instance: 0, triangle: 0, barycentrics: [0.1, 0.1], uv: [0, 0] }], "unknown field 'uv'"],
            [
                Array.from({ length: kMaximumAnchorCount + 1 }, () => ({ instance: 0, triangle: 0, barycentrics: [0, 0] })),
                `at most ${kMaximumAnchorCount} anchors`,
            ],
        ];
        for (const [value, message] of bad) expect(() => parseSurfaceAnchors(value)).toThrow(message);
    });

    it("rejects an invalid update as a whole and keeps the previous state", () => {
        const pass = makePass({ anchors: [{ instance: 0, triangle: 1, barycentrics: [0.2, 0.2] }], occlusionTolerance: 0.02 });
        const before = pass.getProperties().toJSON();
        const updates = [
            { occlusionTolerance: 0.5, anchors: [{ instance: 0, triangle: 0, barycentrics: [1, 1] }] },
            { anchors: [], occlusionTolerance: 1.5 },
            { anchors: [], occlusionTolerence: 0.5 },
        ];
        for (const update of updates) {
            expect(() => pass.setProperties(new Properties(update as ConstructorParameters<typeof Properties>[0]))).toThrow(
                /^SkinnedSurfaceAnchors: /,
            );
            expect(pass.getProperties().toJSON()).toEqual(before);
        }
    });

    it("packs anchors as (instance, triangle, u, v) and never leaves the buffer empty", () => {
        const anchors: SurfaceAnchor[] = [{ instance: 4, triangle: 0xffffffff, barycentrics: [0.25, 0.5] }];
        const bytes = packSurfaceAnchors(anchors);
        expect(Array.from(new Uint32Array(bytes, 0, 2))).toEqual([4, 0xffffffff]);
        expect(Array.from(new Float32Array(bytes, 8, 2))).toEqual([0.25, 0.5]);
        expect(packSurfaceAnchors([]).byteLength).toBe(16);
    });

    it("decodes records in the shader layout", () => {
        const floats = new Float32Array(kSurfaceAnchorRecordBytes / 4);
        floats.set([1, 2, 3, 4.5], 0); // position, view depth
        floats.set([0, 0, 1, 0], 8); // normal
        floats.set([1, 0, 0, -1], 24); // tangent, bitangent sign
        floats.set([10.5, 20.25, 0.9, 4.5], 32); // screen
        floats.set([0.125, 0.75], 36);
        const words = new Uint32Array(floats.buffer);
        words[38] = SurfaceFrameFlags.Valid | SurfaceFrameFlags.TangentFromUv | SurfaceAnchorFlags.DepthTested;
        words[39] = SurfaceFrameFlags.Valid;
        const [record] = decodeSurfaceAnchorRecords(new Uint8Array(floats.buffer), 1);
        expect(record!.positionW).toEqual([1, 2, 3]);
        expect(record!.viewDepth).toBe(4.5);
        expect(record!.normalW).toEqual([0, 0, 1]);
        expect(record!.tangentW).toEqual([1, 0, 0, -1]);
        expect(record!.screen).toEqual([10.5, 20.25]);
        expect(record!.sceneViewDepth).toBe(4.5);
        expect(record!.texC).toEqual([0.125, 0.75]);
        expect(record!.prevFlags).toBe(SurfaceFrameFlags.Valid);
        expect(isUsableAnchor(record!)).toBe(true);
        expect(() => decodeSurfaceAnchorRecords(new Uint8Array(16), 1)).toThrow("1 records need 160 bytes");
    });
});

describe("SurfaceFrame CPU reference", () => {
    it("interpolates position and UV and takes the UV gradient as tangent", () => {
        const frame = buildSurfaceFrame(kFlatTriangle, barycentricWeights([0.25, 0.5]));
        expectClose(frame.positionW, [0.25, 0.5, 0]);
        expectClose(frame.texC, [0.25, 0.5]);
        expectClose(frame.faceNormalW, [0, 0, 1]);
        expectClose(frame.tangentW, [1, 0, 0]);
        expect(frame.bitangentSign).toBe(1);
        expect(frame.flags).toBe(SurfaceFrameFlags.Valid | SurfaceFrameFlags.TangentFromUv);
    });

    it("gives a mirrored UV layout a negative bitangent sign", () => {
        const mirrored: SurfaceTriangle = {
            ...kFlatTriangle,
            texCoords: [
                [0, 0],
                [1, 0],
                [0, -1],
            ],
        };
        const frame = buildSurfaceFrame(mirrored, barycentricWeights([0.3, 0.3]));
        expectClose(frame.tangentW, [1, 0, 0]);
        expect(frame.bitangentSign).toBe(-1);
    });

    it("orthogonalises the vertex tangent against the shading normal and keeps its sign", () => {
        const tilted: SurfaceTriangle = {
            ...kFlatTriangle,
            tangents: [
                [1, 0, 0.5, -1],
                [1, 0, 0.5, -1],
                [1, 0, 0.5, -1],
            ],
        };
        const frame = buildSurfaceFrame(tilted, barycentricWeights([0.2, 0.2]));
        expectClose(frame.tangentW, [1, 0, 0]);
        expect(frame.bitangentSign).toBe(-1);
        expect(frame.flags).toBe(SurfaceFrameFlags.Valid | SurfaceFrameFlags.TangentFromVertex);
    });

    it("flags degenerate triangles and UVs and falls back deterministically", () => {
        const collapsed: SurfaceTriangle = {
            ...kFlatTriangle,
            positions: [
                [0, 0, 0],
                [1, 0, 0],
                [1, 0, 0],
            ],
        };
        const frame = buildSurfaceFrame(collapsed, barycentricWeights([0.5, 0.25]));
        expect(frame.flags).toBe(SurfaceFrameFlags.Valid | SurfaceFrameFlags.DegenerateTriangle);
        expectClose(frame.positionW, [0.75, 0, 0]);
        expectClose(frame.faceNormalW, frame.normalW);
        expectClose(frame.tangentW, orthonormalBasisTangent([0, 0, 1]));

        const flatUv: SurfaceTriangle = {
            ...kFlatTriangle,
            texCoords: [
                [0.5, 0.5],
                [0.5, 0.5],
                [0.5, 0.5],
            ],
        };
        const fallback = buildSurfaceFrame(flatUv, barycentricWeights([0.1, 0.1]));
        expect(fallback.flags).toBe(SurfaceFrameFlags.Valid | SurfaceFrameFlags.DegenerateUv);
        const tangent = fallback.tangentW;
        expect(Math.hypot(...tangent)).toBeCloseTo(1, 12);
        expect(tangent[2]).toBeCloseTo(0, 12);

        const bare: SurfaceTriangle = {
            ...collapsed,
            normals: [
                [0, 0, 0],
                [0, 0, 0],
                [0, 0, 0],
            ],
        };
        const fallbackNormal = buildSurfaceFrame(bare, barycentricWeights([0.1, 0.1]));
        expectClose(fallbackNormal.normalW, [0, 1, 0]);
        expectClose(fallbackNormal.tangentW, [1, 0, 0]);
    });

    it("tests degeneracy by shape, independent of scale", () => {
        const sliver = (scale: number): boolean => isDegenerateTriangle([0, 0, 0], [scale, 0, 0], [0.5 * scale, 1e-7 * scale, 0]);
        expect([1e-3, 1, 1e3].map(sliver)).toEqual([true, true, true]);
        const thin = (scale: number): boolean => isDegenerateTriangle([0, 0, 0], [scale, 0, 0], [0.5 * scale, 1e-4 * scale, 0]);
        expect([1e-3, 1, 1e3].map(thin)).toEqual([false, false, false]);
        expect(isDegenerateTriangle([0, 0, 0], [Number.NaN, 0, 0], [0, 1, 0])).toBe(true);
    });

    it("carries a direction exactly with a rigidly moved triangle, and not at all when it did not move", () => {
        const triangle = kFlatTriangle.positions;
        const axis: SurfaceVec3 = [0.6, 0, 0.8];
        const angle = 1.1;
        const moved = triangle.map((corner) => {
            const turned = rotate(corner, axis, angle);
            return [turned[0] + 2, turned[1] - 1, turned[2] + 0.5] as SurfaceVec3;
        }) as unknown as [SurfaceVec3, SurfaceVec3, SurfaceVec3];
        const direction: SurfaceVec3 = [0.3, -0.5, 0.81];
        expectClose(transferDirection(direction, triangle, moved), rotate(direction, axis, angle), 12);
        expect(transferDirection(direction, triangle, triangle)).toBe(direction);
    });

    it("keeps the tangent orthonormal to the normal over a bent triangle", () => {
        const bent: SurfaceTriangle = {
            positions: [
                [0, 0, 0],
                [1, 0.2, 0],
                [0, 1, 0.3],
            ],
            normals: [
                [0, 0, 1],
                [-0.2, 0, 1],
                [0, -0.3, 1],
            ],
            tangents: null,
            texCoords: [
                [0, 0],
                [1, 0],
                [0, 1],
            ],
        };
        const frame = buildSurfaceFrame(bent, barycentricWeights([0.3, 0.4]));
        const dot = frame.tangentW[0] * frame.normalW[0] + frame.tangentW[1] * frame.normalW[1] + frame.tangentW[2] * frame.normalW[2];
        expect(dot).toBeCloseTo(0, 12);
        expect(Math.hypot(...frame.tangentW)).toBeCloseTo(1, 12);
        expect(Math.hypot(...frame.normalW)).toBeCloseTo(1, 12);
    });
});
