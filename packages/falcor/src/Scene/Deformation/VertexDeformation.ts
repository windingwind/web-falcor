/**
 * Procedural world-space vertex deformations of the ConsistentDeformationStage (docs/consistent-deformation-stage.md).
 *
 * A deformation maps world-space points to world-space points. Scene.animate evaluates it once per vertex on the CPU,
 * in float64, for the current and the previous frame of a DeformationStage and writes the result where the engine's CPU
 * skinning writes skinned vertices: the vertex buffer (raster G-buffer, shadow maps), the previous-position buffer
 * (motion vectors), the software-RT BVH and the emissive light collection. The formula runs once, so all consumers see
 * the same float32 positions bit for bit. Normals and tangents follow the deformation's Jacobian.
 *
 * The family starts with BendDeformation, the bend of A. H. Barr, "Global and local deformations of solid primitives"
 * (SIGGRAPH 1984): a region along a direction is rolled onto a cylinder, the geometry beyond it continues rigidly
 * rotated, and the geometry before it stays untouched. New deformation kinds implement VertexDeformation.
 */

import { cross, dot3, float3, float4, normalize3, type float2 } from "../../Utils/Math/Vector.js";
import type { StaticVertex } from "../SceneData.js";

/** Kinds of the deformation family. */
export enum DeformationKind {
    /** BendDeformation. */
    Bend = 0,
}

/** Jacobian of a deformation at a point: the partial derivatives along world x, y and z (matrix columns). */
export type DeformationJacobian = readonly [float3, float3, float3];

/** A procedural world-space deformation; implementations are immutable. */
export interface VertexDeformation {
    readonly kind: DeformationKind;
    /** True when the deformation moves no point; a stage of identity deformations leaves the scene bit-identical. */
    readonly isIdentity: boolean;
    /** Whether `p` moves; points that do not move keep their position, normal and tangent bit for bit. */
    moves(p: float3): boolean;
    /** The deformed position of `p` (float64; the scene rounds it to float32 once). */
    deformPoint(p: float3): float3;
    /** The Jacobian of deformPoint at `p`. */
    jacobian(p: float3): DeformationJacobian;
}

/** Which side of the pivot the bend region lies on. */
export enum BendSide {
    /** Only points ahead of the pivot (along the direction) bend; points behind it stay put. */
    Positive = 0,
    /** Both sides bend towards the up side, mirrored at the pivot (a valley or a pipe for angles up to pi). */
    Symmetric = 1,
}

/** Lateral extent of a bend (across the bend direction, along the bend axis). */
export enum BendRegion {
    /** The bend spans the whole world across the direction. */
    Unbounded = 0,
    /** Only a band of `bandHalfWidth` around the pivot bends, fading out over `bandFalloff`. */
    Band = 1,
}

/** Parameters of a BendDeformation. */
export interface BendDeformationDesc {
    /** World-space point where the bend region starts. */
    readonly pivot: float3;
    /** World direction along which the bend region extends; normalised, must not be zero. */
    readonly direction: float3;
    /** Side the geometry curls towards; orthogonalised against `direction`, must not be parallel to it. */
    readonly up: float3;
    /** Total bend angle in radians over the bend region, in [-2 pi, 2 pi]; 0 is the identity, negative curls away from `up`. */
    readonly angle: number;
    /** Length of the bend region along `direction` (per side); the cylinder radius is bendLength / |angle|. */
    readonly bendLength: number;
    readonly side?: BendSide;
    readonly region?: BendRegion;
    /** BendRegion.Band: half width of the fully bent band across the direction. */
    readonly bandHalfWidth?: number;
    /** BendRegion.Band: width over which the bend fades out beyond the band (0 = hard edge, which tears the mesh). */
    readonly bandFalloff?: number;
}

// One full roll; larger angles wind the geometry through itself without a visual purpose.
const kMaximumBendAngle = 2 * Math.PI;
// Lengths are world units; the cap rejects unit mistakes (e.g. millimetres) and keeps float64 math far from overflow.
const kMaximumLength = 1e6;
// sin of the smallest angle between direction and up that still gives a well-defined frame.
const kMinimumFrameSine = 1e-6;

/** Barr's bend with an optional lateral band; see the file comment and docs/consistent-deformation-stage.md. */
export class BendDeformation implements VertexDeformation {
    readonly kind = DeformationKind.Bend;
    readonly isIdentity: boolean;
    private readonly mDesc: Required<BendDeformationDesc>;
    // Orthonormal frame: direction D, up U (orthogonalised), axis A = D x U.
    private readonly mDirection: float3;
    private readonly mUp: float3;
    private readonly mAxis: float3;
    /** Curvature angle / bendLength (radians per unit length). */
    private readonly mCurvature: number;
    /** Lower end of the clamped region coordinate: 0 for BendSide.Positive, -bendLength for Symmetric. */
    private readonly mRegionStart: number;

    private constructor(desc: Required<BendDeformationDesc>, direction: float3, up: float3) {
        this.mDesc = desc;
        this.mDirection = direction;
        this.mUp = up;
        this.mAxis = cross(direction, up);
        this.mCurvature = desc.angle / desc.bendLength;
        this.mRegionStart = desc.side === BendSide.Symmetric ? -desc.bendLength : 0;
        this.isIdentity = desc.angle === 0;
    }

    /** Validates `desc` and builds the bend; throws an Error naming the first invalid field. */
    static create(desc: BendDeformationDesc): BendDeformation {
        const full: Required<BendDeformationDesc> = {
            pivot: copy3(desc.pivot),
            direction: copy3(desc.direction),
            up: copy3(desc.up),
            angle: desc.angle,
            bendLength: desc.bendLength,
            side: desc.side ?? BendSide.Positive,
            region: desc.region ?? BendRegion.Unbounded,
            bandHalfWidth: desc.bandHalfWidth ?? 0,
            bandFalloff: desc.bandFalloff ?? 0,
        };
        for (const name of ["pivot", "direction", "up"] as const) {
            const v = full[name];
            if (![v.x, v.y, v.z].every((c) => Number.isFinite(c) && Math.abs(c) <= kMaximumLength)) {
                throw new Error(`BendDeformation: '${name}' must have finite components in [-${kMaximumLength}, ${kMaximumLength}]`);
            }
        }
        checkRange("angle", full.angle, -kMaximumBendAngle, kMaximumBendAngle);
        checkRange("bendLength", full.bendLength, 0, kMaximumLength);
        if (full.bendLength === 0) throw new Error("BendDeformation: 'bendLength' must be greater than 0");
        checkRange("bandHalfWidth", full.bandHalfWidth, 0, kMaximumLength);
        checkRange("bandFalloff", full.bandFalloff, 0, kMaximumLength);
        if (BendSide[full.side] === undefined) throw new Error(`BendDeformation: 'side' must be a BendSide, got ${String(full.side)}`);
        if (BendRegion[full.region] === undefined)
            throw new Error(`BendDeformation: 'region' must be a BendRegion, got ${String(full.region)}`);
        const direction = normalize3(full.direction);
        if (dot3(direction, direction) === 0) throw new Error("BendDeformation: 'direction' must not be zero");
        // Gram-Schmidt: the part of `up` orthogonal to the direction.
        const along = dot3(full.up, direction);
        const upRest = new float3(full.up.x - along * direction.x, full.up.y - along * direction.y, full.up.z - along * direction.z);
        const upLength = Math.hypot(upRest.x, upRest.y, upRest.z);
        if (!(upLength > kMinimumFrameSine * Math.hypot(full.up.x, full.up.y, full.up.z))) {
            throw new Error("BendDeformation: 'up' must not be zero or parallel to 'direction'");
        }
        return new BendDeformation(full, direction, normalize3(upRest));
    }

    /** The validated parameters (defaults filled in). */
    get desc(): Required<BendDeformationDesc> {
        return { ...this.mDesc, pivot: copy3(this.mDesc.pivot), direction: copy3(this.mDesc.direction), up: copy3(this.mDesc.up) };
    }

    /** Radius of the bend cylinder (Infinity for angle 0). */
    get radius(): number {
        return this.mCurvature === 0 ? Infinity : 1 / Math.abs(this.mCurvature);
    }

    moves(p: float3): boolean {
        if (this.isIdentity) return false;
        const { s, w } = this.localCoordinates(p);
        const inRegion = this.mDesc.side === BendSide.Symmetric ? s !== 0 : s > 0;
        return inRegion && this.bandWeight(w).weight > 0;
    }

    deformPoint(p: float3): float3 {
        if (!this.moves(p)) return p;
        const { s, h, w } = this.localCoordinates(p);
        const bent = this.bend(s, h, w);
        const { weight } = this.bandWeight(w);
        if (weight === 1) return bent;
        return new float3(p.x + weight * (bent.x - p.x), p.y + weight * (bent.y - p.y), p.z + weight * (bent.z - p.z));
    }

    jacobian(p: float3): DeformationJacobian {
        if (!this.moves(p)) return [new float3(1, 0, 0), new float3(0, 1, 0), new float3(0, 0, 1)];
        const { s, h, w } = this.localCoordinates(p);
        const clamped = this.clampToRegion(s);
        const phi = this.mCurvature * clamped;
        const sinPhi = Math.sin(phi);
        const cosPhi = Math.cos(phi);
        // Inside the region the bend stretches lengths along D by (1 - h k) (distance to the axis over the radius);
        // outside it the map is a rigid rotation by phi.
        const stretch = clamped === s ? 1 - h * this.mCurvature : 1;
        const D = this.mDirection;
        const U = this.mUp;
        const A = this.mAxis;
        // World images of the local derivatives d/ds and d/dh; d/dw is A.
        const dS = combine(D, stretch * cosPhi, U, stretch * sinPhi);
        const dH = combine(D, -sinPhi, U, cosPhi);
        // Column j = dS * D_j + dH * U_j + A * A_j (chain rule through s = D.r, h = U.r, w = A.r).
        const column = (j: 0 | 1 | 2): float3 => {
            const dj = component(D, j);
            const uj = component(U, j);
            const aj = component(A, j);
            return new float3(dS.x * dj + dH.x * uj + A.x * aj, dS.y * dj + dH.y * uj + A.y * aj, dS.z * dj + dH.z * uj + A.z * aj);
        };
        const bendColumns: DeformationJacobian = [column(0), column(1), column(2)];
        const { weight, slope } = this.bandWeight(w);
        if (weight === 1 && slope === 0) return bendColumns;
        // Blend p + g (bent - p): J = I + g (J_bend - I) + (bent - p) grad(g)^T, grad(g) = g'(|w|) sign(w) A.
        const bent = this.bend(s, h, w);
        const offset = new float3(bent.x - p.x, bent.y - p.y, bent.z - p.z);
        const gradientScale = slope * Math.sign(w);
        const blended = (j: 0 | 1 | 2): float3 => {
            const c = bendColumns[j];
            const g = gradientScale * component(A, j);
            const e = unitColumn(j);
            return new float3(
                e.x + weight * (c.x - e.x) + offset.x * g,
                e.y + weight * (c.y - e.y) + offset.y * g,
                e.z + weight * (c.z - e.z) + offset.z * g,
            );
        };
        return [blended(0), blended(1), blended(2)];
    }

    /** Coordinates of p - pivot along the direction (s), the up side (h) and the axis (w). */
    private localCoordinates(p: float3): { s: number; h: number; w: number } {
        const pivot = this.mDesc.pivot;
        const r = new float3(p.x - pivot.x, p.y - pivot.y, p.z - pivot.z);
        return { s: dot3(r, this.mDirection), h: dot3(r, this.mUp), w: dot3(r, this.mAxis) };
    }

    private clampToRegion(s: number): number {
        return Math.min(Math.max(s, this.mRegionStart), this.mDesc.bendLength);
    }

    /** Barr's bend of local coordinates (s, h, w) to a world position (no band blend). */
    private bend(s: number, h: number, w: number): float3 {
        const clamped = this.clampToRegion(s);
        const phi = this.mCurvature * clamped;
        const sinPhi = Math.sin(phi);
        const cosPhi = Math.cos(phi);
        // R sin(phi) and R (1 - cos(phi)) written with sc = R phi, so they stay accurate for small angles.
        const sinc = phi === 0 ? 1 : sinPhi / phi;
        const halfSin = Math.sin(0.5 * phi);
        const versinc = phi === 0 ? 0 : (2 * halfSin * halfSin) / phi;
        const beyond = s - clamped;
        const along = clamped * sinc - h * sinPhi + beyond * cosPhi;
        const height = clamped * versinc + h * cosPhi + beyond * sinPhi;
        const pivot = this.mDesc.pivot;
        const D = this.mDirection;
        const U = this.mUp;
        const A = this.mAxis;
        return new float3(
            pivot.x + along * D.x + height * U.x + w * A.x,
            pivot.y + along * D.y + height * U.y + w * A.y,
            pivot.z + along * D.z + height * U.z + w * A.z,
        );
    }

    /** Lateral weight g(|w|) of the bend and its derivative dg/d|w|. */
    private bandWeight(w: number): { weight: number; slope: number } {
        if (this.mDesc.region === BendRegion.Unbounded) return { weight: 1, slope: 0 };
        const distance = Math.abs(w) - this.mDesc.bandHalfWidth;
        if (distance <= 0) return { weight: 1, slope: 0 };
        if (distance >= this.mDesc.bandFalloff) return { weight: 0, slope: 0 };
        // Smoothstep from 1 to 0: C1 at both ends, so the blended surface has no crease at the band edges.
        const t = distance / this.mDesc.bandFalloff;
        return { weight: 1 - t * t * (3 - 2 * t), slope: (-6 * t * (1 - t)) / this.mDesc.bandFalloff };
    }
}

/** The deformations of the current and the previous frame, installed with Scene.setDeformationStage. Immutable. */
export class DeformationStage {
    private constructor(
        readonly current: VertexDeformation,
        readonly previous: VertexDeformation,
    ) {}

    /** A stage; `previous` defaults to `current` (no deformation motion, e.g. at a camera cut). */
    static create(current: VertexDeformation, previous: VertexDeformation = current): DeformationStage {
        return new DeformationStage(current, previous);
    }

    /** True when neither deformation moves any point; the scene then renders exactly as without a stage. */
    get isIdentity(): boolean {
        return this.current.isIdentity && this.previous.isIdentity;
    }
}

/** The deformed position of `p`, rounded to float32 as the scene stores it. */
export function deformedPosition(deformation: VertexDeformation, p: float3): float3 {
    if (!deformation.moves(p)) return p;
    const q = deformation.deformPoint(p);
    return new float3(Math.fround(q.x), Math.fround(q.y), Math.fround(q.z));
}

/**
 * The deformed vertex: position rounded to float32, tangent J t and normal cof(J) n, both normalised (tangent handedness
 * kept). Vertices the deformation does not move are returned unchanged.
 */
export function deformVertex(deformation: VertexDeformation, vertex: StaticVertex): StaticVertex {
    const p = vertex.position;
    if (!deformation.moves(p)) return vertex;
    const [c0, c1, c2] = deformation.jacobian(p);
    const n = vertex.normal;
    // cof(J) = det(J) J^-T: columns c1 x c2, c2 x c0, c0 x c1 (no division, valid where J is singular).
    const n0 = cross(c1, c2);
    const n1 = cross(c2, c0);
    const n2 = cross(c0, c1);
    const normal = normalize3(combine3(n0, n.x, n1, n.y, n2, n.z));
    const t = vertex.tangent;
    const tangent = normalize3(combine3(c0, t.x, c1, t.y, c2, t.z));
    const texCrd: float2 = vertex.texCrd;
    const out: StaticVertex = {
        position: deformedPosition(deformation, p),
        normal: dot3(normal, normal) > 0 ? normal : n,
        tangent: new float4(tangent.x, tangent.y, tangent.z, t.w),
        texCrd,
    };
    if (vertex.curveRadius !== undefined) out.curveRadius = vertex.curveRadius;
    return out;
}

/** True when the deformation moves at least one of the vertices. */
export function deformationMovesAny(deformation: VertexDeformation, vertices: readonly StaticVertex[]): boolean {
    if (deformation.isIdentity) return false;
    return vertices.some((v) => deformation.moves(v.position));
}

function copy3(v: float3): float3 {
    return new float3(v.x, v.y, v.z);
}

function checkRange(name: string, value: number, minimum: number, maximum: number): void {
    if (typeof value !== "number" || !Number.isFinite(value) || value < minimum || value > maximum) {
        throw new Error(`BendDeformation: '${name}' must be a finite number in [${minimum}, ${maximum}], got ${String(value)}`);
    }
}

function component(v: float3, index: 0 | 1 | 2): number {
    return index === 0 ? v.x : index === 1 ? v.y : v.z;
}

function unitColumn(index: 0 | 1 | 2): float3 {
    return new float3(index === 0 ? 1 : 0, index === 1 ? 1 : 0, index === 2 ? 1 : 0);
}

function combine(a: float3, wa: number, b: float3, wb: number): float3 {
    return new float3(a.x * wa + b.x * wb, a.y * wa + b.y * wb, a.z * wa + b.z * wb);
}

function combine3(a: float3, wa: number, b: float3, wb: number, c: float3, wc: number): float3 {
    return new float3(a.x * wa + b.x * wb + c.x * wc, a.y * wa + b.y * wb + c.y * wc, a.z * wa + b.z * wb + c.z * wc);
}
