/**
 * ConsistentDeformationStage CPU tests: the bend formula against Barr's geometry, its Jacobian against finite
 * differences, normal and tangent transport, identity cases and parameter validation. They double as usage examples.
 */
import { describe, expect, it } from "vitest";
import {
    BendDeformation,
    BendRegion,
    BendSide,
    DeformationStage,
    deformVertex,
    deformationMovesAny,
    deformedPosition,
    type BendDeformationDesc,
} from "../src/Scene/Deformation/VertexDeformation.js";
import { float2, float3, float4 } from "../src/Utils/Math/Vector.js";
import type { StaticVertex } from "../src/Scene/SceneData.js";

/** A city on the y = 0 ground that folds up (towards +y) beyond z = -4 along -z, over 6 units. */
const kFold: BendDeformationDesc = {
    pivot: new float3(0, 0, -4),
    direction: new float3(0, 0, -1),
    up: new float3(0, 1, 0),
    angle: 0.5 * Math.PI,
    bendLength: 6,
};
// Float64 round-off of a few trigonometric terms on unit-scale inputs.
const kExact = 1e-12;
// Central differences with step 1e-5 on a smooth map: truncation ~1e-10, round-off ~1e-11.
const kFiniteDifferenceTolerance = 1e-7;

const vec = (x: number, y: number, z: number) => new float3(x, y, z);
const length = (v: float3) => Math.hypot(v.x, v.y, v.z);
const distance = (a: float3, b: float3) => Math.hypot(a.x - b.x, a.y - b.y, a.z - b.z);
const dot = (a: float3, b: float3) => a.x * b.x + a.y * b.y + a.z * b.z;
const sameBits = (a: float3, b: float3) => Object.is(a.x, b.x) && Object.is(a.y, b.y) && Object.is(a.z, b.z);

function vertex(position: float3, normal: float3, tangent: float3): StaticVertex {
    return { position, normal, tangent: new float4(tangent.x, tangent.y, tangent.z, 1), texCrd: new float2(0.25, 0.75) };
}

/** Jacobian column j by central differences. */
function numericColumn(bend: BendDeformation, p: float3, j: number): float3 {
    const step = 1e-5;
    const offset = vec(j === 0 ? step : 0, j === 1 ? step : 0, j === 2 ? step : 0);
    const a = bend.deformPoint(vec(p.x + offset.x, p.y + offset.y, p.z + offset.z));
    const b = bend.deformPoint(vec(p.x - offset.x, p.y - offset.y, p.z - offset.z));
    return vec((a.x - b.x) / (2 * step), (a.y - b.y) / (2 * step), (a.z - b.z) / (2 * step));
}

describe("BendDeformation", () => {
    it("leaves points behind the pivot bit-identical and rolls the region onto a cylinder of radius length / angle", () => {
        const fold = BendDeformation.create(kFold);
        const behind = vec(1.5, 2.25, -3.75);
        expect(fold.moves(behind)).toBe(false);
        expect(fold.deformPoint(behind)).toBe(behind);
        expect(fold.radius).toBeCloseTo(12 / Math.PI, 12);

        // Ground points of the region lie on the cylinder around the axis (x, R, -4), at arc length = distance travelled.
        const radius = fold.radius;
        for (const s of [0.5, 2, 4.5, 6]) {
            const q = fold.deformPoint(vec(0.7, 0, -4 - s));
            expect(Math.hypot(q.y - radius, q.z + 4)).toBeCloseTo(radius, 10);
            expect(q.x).toBe(0.7);
            const phi = s / radius;
            expect(q.z).toBeCloseTo(-4 - radius * Math.sin(phi), 10);
            expect(q.y).toBeCloseTo(radius * (1 - Math.cos(phi)), 10);
        }
    });

    it("continues rigidly beyond the region: a quarter fold turns the far ground into a wall", () => {
        const fold = BendDeformation.create(kFold);
        const radius = fold.radius;
        // Beyond the region the ground stands vertical at z = -4 - R, rising with the distance past the region end.
        const q = fold.deformPoint(vec(0, 0, -4 - 6 - 3));
        expect(q.z).toBeCloseTo(-4 - radius, 10);
        expect(q.y).toBeCloseTo(radius + 3, 10);
        // A building of height 1 at the far end leans with the wall: its top points back towards +z.
        const top = fold.deformPoint(vec(0, 1, -4 - 6 - 3));
        expect(top.z - q.z).toBeCloseTo(1, 10);
        expect(top.y - q.y).toBeCloseTo(0, 10);
    });

    it("is continuous across both region boundaries, with continuous tangent directions (C1 on the ground plane h = 0)", () => {
        const fold = BendDeformation.create(kFold);
        const unit = (v: float3) => vec(v.x / length(v), v.y / length(v), v.z / length(v));
        for (const boundary of [0, 6]) {
            for (const h of [0, 0.8]) {
                const p = vec(0.3, h, -4 - boundary);
                const before = fold.deformPoint(vec(p.x, p.y, p.z + 1e-9));
                const after = fold.deformPoint(vec(p.x, p.y, p.z - 1e-9));
                expect(distance(before, after)).toBeLessThan(1e-8);
                // Inside the region lengths along the direction scale by 1 - h k, outside by 1: only the length jumps.
                const inner = numericColumn(fold, vec(p.x, p.y, p.z + (boundary === 0 ? -1e-4 : 1e-4)), 2);
                const outer = numericColumn(fold, vec(p.x, p.y, p.z + (boundary === 0 ? 1e-4 : -1e-4)), 2);
                expect(distance(unit(inner), unit(outer))).toBeLessThan(1e-4);
                const stretch = 1 - h / fold.radius;
                expect(length(inner) / length(outer)).toBeCloseTo(stretch, 4);
            }
        }
    });

    it("mirrors the bend on both sides with BendSide.Symmetric", () => {
        const valley = BendDeformation.create({ ...kFold, side: BendSide.Symmetric });
        const ahead = valley.deformPoint(vec(0, 0.2, -4 - 2.5));
        const behind = valley.deformPoint(vec(0, 0.2, -4 + 2.5));
        expect(ahead.y).toBeCloseTo(behind.y, 12);
        expect(ahead.z + 4).toBeCloseTo(-(behind.z + 4), 12);
        expect(ahead.y).toBeGreaterThan(0.2);
    });

    it("curls away from up for negative angles", () => {
        const down = BendDeformation.create({ ...kFold, angle: -0.5 * Math.PI });
        expect(down.deformPoint(vec(0, 0, -7)).y).toBeLessThan(0);
    });

    it("has the analytic Jacobian of the deformation, inside, outside and in the band falloff", () => {
        const bends = [
            BendDeformation.create(kFold),
            BendDeformation.create({ ...kFold, side: BendSide.Symmetric, angle: -1.1 }),
            BendDeformation.create({ ...kFold, region: BendRegion.Band, bandHalfWidth: 1, bandFalloff: 2 }),
            BendDeformation.create({ ...kFold, direction: vec(1, 0.2, -0.4), up: vec(0.1, 1, 0.3), pivot: vec(0.5, -0.2, 0.1) }),
        ];
        const points = [vec(0.2, 0.4, -5), vec(-0.6, 1.3, -8.5), vec(1.9, 0.7, -12), vec(-2.4, 0.1, -6.2), vec(0.3, 0.5, -1)];
        for (const bend of bends) {
            for (const p of points) {
                const columns = bend.jacobian(p);
                for (let j = 0; j < 3; j++) {
                    expect(distance(columns[j]!, numericColumn(bend, p, j))).toBeLessThan(kFiniteDifferenceTolerance);
                }
            }
        }
    });

    it("blends the band falloff smoothly to no deformation", () => {
        const band = BendDeformation.create({ ...kFold, region: BendRegion.Band, bandHalfWidth: 1, bandFalloff: 2 });
        const full = BendDeformation.create(kFold);
        const inside = vec(0.9, 0, -7);
        expect(sameBits(band.deformPoint(inside), full.deformPoint(inside))).toBe(true);
        const outside = vec(3.01, 0, -7);
        expect(band.moves(outside)).toBe(false);
        expect(band.deformPoint(outside)).toBe(outside);
        // Halfway through the falloff the smoothstep weight is 1/2.
        const half = vec(2, 0, -7);
        const bent = full.deformPoint(half);
        const blended = band.deformPoint(half);
        expect(distance(blended, vec((half.x + bent.x) / 2, (half.y + bent.y) / 2, (half.z + bent.z) / 2))).toBeLessThan(kExact);
    });

    it("is the identity at angle 0, bit for bit", () => {
        const flat = BendDeformation.create({ ...kFold, angle: 0 });
        expect(flat.isIdentity).toBe(true);
        const p = vec(0.1, 0.2, -9);
        expect(flat.moves(p)).toBe(false);
        expect(flat.deformPoint(p)).toBe(p);
        const v = vertex(p, vec(0, 1, 0), vec(1, 0, 0));
        expect(deformVertex(flat, v)).toBe(v);
        expect(deformationMovesAny(flat, [v])).toBe(false);
        expect(DeformationStage.create(flat).isIdentity).toBe(true);
        expect(DeformationStage.create(flat, BendDeformation.create(kFold)).isIdentity).toBe(false);
    });

    it("stays accurate for tiny angles (no cancellation in R sin and R (1 - cos))", () => {
        const tiny = BendDeformation.create({ ...kFold, angle: 1e-9 });
        const q = tiny.deformPoint(vec(0, 0, -7));
        expect(q.z).toBeCloseTo(-7, 9);
        expect(q.y).toBeGreaterThan(0);
        expect(q.y).toBeLessThan(1e-8);
    });

    it("rejects invalid parameters with the field name", () => {
        expect(() => BendDeformation.create({ ...kFold, angle: 7 })).toThrow(/'angle' must be a finite number in/);
        expect(() => BendDeformation.create({ ...kFold, angle: Number.NaN })).toThrow(/'angle'/);
        expect(() => BendDeformation.create({ ...kFold, bendLength: 0 })).toThrow(/'bendLength' must be greater than 0/);
        expect(() => BendDeformation.create({ ...kFold, direction: vec(0, 0, 0) })).toThrow(/'direction' must not be zero/);
        expect(() => BendDeformation.create({ ...kFold, up: vec(0, 0, 2) })).toThrow(/'up' must not be zero or parallel/);
        expect(() => BendDeformation.create({ ...kFold, pivot: vec(Infinity, 0, 0) })).toThrow(/'pivot'/);
        expect(() => BendDeformation.create({ ...kFold, bandFalloff: -1 })).toThrow(/'bandFalloff'/);
        expect(() => BendDeformation.create({ ...kFold, side: 5 as BendSide })).toThrow(/'side' must be a BendSide/);
    });

    it("copies its inputs: later edits of the caller's vectors do not change the bend", () => {
        const pivot = vec(0, 0, -4);
        const fold = BendDeformation.create({ ...kFold, pivot });
        pivot.z = 100;
        expect(fold.desc.pivot.z).toBe(-4);
        expect(fold.moves(vec(0, 0, -5))).toBe(true);
    });
});

describe("deformVertex", () => {
    it("rounds positions to float32 once and transports normals and tangents with the Jacobian", () => {
        const fold = BendDeformation.create(kFold);
        // A ground vertex in the region: the normal follows the cylinder (towards the axis), the tangent along -z turns up.
        const ground = vertex(vec(0.25, 0, -7), vec(0, 1, 0), vec(0, 0, -1));
        const out = deformVertex(fold, ground);
        const exact = fold.deformPoint(ground.position);
        expect(out.position.x).toBe(Math.fround(exact.x));
        expect(out.position.y).toBe(Math.fround(exact.y));
        expect(out.position.z).toBe(Math.fround(exact.z));
        expect(sameBits(out.position, deformedPosition(fold, ground.position))).toBe(true);
        const phi = 3 / fold.radius;
        expect(out.normal.y).toBeCloseTo(Math.cos(phi), 12);
        expect(out.normal.z).toBeCloseTo(Math.sin(phi), 12);
        expect(out.tangent.y).toBeCloseTo(Math.sin(phi), 12);
        expect(out.tangent.z).toBeCloseTo(-Math.cos(phi), 12);
        expect(out.tangent.w).toBe(1);
        expect(out.texCrd).toBe(ground.texCrd);
    });

    it("keeps normals perpendicular to deformed tangent directions, including inside the band falloff", () => {
        const bends = [
            BendDeformation.create(kFold),
            BendDeformation.create({ ...kFold, region: BendRegion.Band, bandHalfWidth: 0.5, bandFalloff: 2 }),
        ];
        // A wall facing +x with tangents along -z and +y: both deformed tangent directions stay orthogonal to the normal.
        for (const bend of bends) {
            for (const p of [vec(1.2, 0.6, -6), vec(-1.4, 1.1, -9.5)]) {
                const along = deformVertex(bend, vertex(p, vec(1, 0, 0), vec(0, 0, -1)));
                const up = deformVertex(bend, vertex(p, vec(1, 0, 0), vec(0, 1, 0)));
                expect(Math.abs(length(along.normal) - 1)).toBeLessThan(kExact);
                expect(Math.abs(dot(along.normal, along.tangent.xyz))).toBeLessThan(1e-12);
                expect(Math.abs(dot(along.normal, up.tangent.xyz))).toBeLessThan(1e-12);
            }
        }
    });
});
