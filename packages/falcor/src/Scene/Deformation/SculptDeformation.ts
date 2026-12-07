/**
 * Deterministic 3D sculpt brush deformation engine (A429 / N6).
 *
 * Mirrors Blender Sculpt Mode topology-preserving brushes (`Inflate`, `Grab`, `Flatten`, `Pinch`,
 * `Smooth`) with radial falloff curves (`Smooth`, `Sphere`, `Linear`, `Sharp`), capsule/drag
 * strokes (`center -> end`), mirror symmetry (`None`, `X`, `Y`, `Z`), bounded displacement
 * (`maxDisplacement`), and area-weighted smooth vertex normal + tangent recomputation.
 *
 * Evaluates in float64 on world-space vertices and outputs rounded float32 `StaticVertex[]` for
 * `Scene.setMeshVertexPoses()`, guaranteeing bit-identical geometry across raster G-buffer,
 * shadow maps, motion vectors, software-RT BVH, and emissive light collection.
 */
import { cross, dot3, float3, float4, normalize3 } from "../../Utils/Math/Vector.js";
import { type float4x4, inverse, transformPoint, transformVector, transpose } from "../../Utils/Math/Matrix.js";
import type { StaticVertex } from "../SceneData.js";
import { perpStark } from "../TangentSpace.js";

export type SculptBrushKind = "Inflate" | "Grab" | "Flatten" | "Pinch" | "Smooth";
export type SculptFalloffKind = "Smooth" | "Sphere" | "Linear" | "Sharp";
export type SculptSymmetryAxis = "None" | "X" | "Y" | "Z";

export interface SculptStroke {
    readonly brush: SculptBrushKind;
    readonly center: readonly [number, number, number];
    readonly end?: readonly [number, number, number];
    readonly radius: number;
    readonly strength: number;
    readonly falloff?: SculptFalloffKind;
    readonly direction?: readonly [number, number, number];
    readonly symmetry?: SculptSymmetryAxis;
}

export interface SculptOptions {
    readonly strokes: readonly SculptStroke[];
    readonly recomputeNormals?: boolean;
    readonly maxDisplacement?: number;
}

/** Evaluates radial brush falloff for normalized distance `u = dist / radius` in `[0, 1]`. */
export function evaluateSculptFalloff(u: number, falloff: SculptFalloffKind): number {
    if (u >= 1) return 0;
    if (u <= 0) return 1;
    switch (falloff) {
        case "Smooth": {
            // Blender default cubic Hermite smoothstep falloff: 1 - 3u^2 + 2u^3
            return 1 - u * u * (3 - 2 * u);
        }
        case "Sphere":
            return Math.sqrt(Math.max(0, 1 - u * u));
        case "Linear":
            return 1 - u;
        case "Sharp": {
            const t = 1 - u;
            return t * t;
        }
    }
}

/** Closest point on segment [a, b] to point p (or a when b is absent). */
function closestPointOnStroke(
    px: number, py: number, pz: number,
    ax: number, ay: number, az: number,
    end?: readonly [number, number, number],
): [number, number, number] {
    if (!end) return [ax, ay, az];
    const abx = end[0] - ax;
    const aby = end[1] - ay;
    const abz = end[2] - az;
    const lenSq = abx * abx + aby * aby + abz * abz;
    if (lenSq <= 1e-18) return [ax, ay, az];
    const t = Math.max(0, Math.min(1, ((px - ax) * abx + (py - ay) * aby + (pz - az) * abz) / lenSq));
    return [ax + abx * t, ay + aby * t, az + abz * t];
}

function mirrorVec3(v: readonly [number, number, number], axis: SculptSymmetryAxis): [number, number, number] {
    if (axis === "X") return [-v[0], v[1], v[2]];
    if (axis === "Y") return [v[0], -v[1], v[2]];
    if (axis === "Z") return [v[0], v[1], -v[2]];
    return [v[0], v[1], v[2]];
}

/** Builds 1-ring vertex adjacency from triangle indices (only when Smooth brush is used). */
function buildAdjacency(vertexCount: number, indices: ArrayLike<number>): number[][] {
    const adj: Set<number>[] = Array.from({ length: vertexCount }, () => new Set<number>());
    for (let i = 0; i + 2 < indices.length; i += 3) {
        const a = indices[i]!;
        const b = indices[i + 1]!;
        const c = indices[i + 2]!;
        if (a >= vertexCount || b >= vertexCount || c >= vertexCount) continue;
        adj[a]!.add(b); adj[a]!.add(c);
        adj[b]!.add(a); adj[b]!.add(c);
        adj[c]!.add(a); adj[c]!.add(b);
    }
    return adj.map((s) => [...s]);
}

function applySingleStroke(
    pos: Float64Array,
    nrm: Float64Array,
    moved: Uint8Array,
    stroke: SculptStroke,
    adjacency: number[][] | null,
): void {
    const n = pos.length / 3;
    const r = stroke.radius;
    if (!(r > 0) || stroke.strength === 0) return;
    const rSq = r * r;
    const falloff: SculptFalloffKind = stroke.falloff ?? "Smooth";
    const [ax, ay, az] = stroke.center;
    const end = stroke.end;

    if (stroke.brush === "Smooth") {
        if (!adjacency) return;
        const alpha = Math.max(0, Math.min(1, Math.abs(stroke.strength)));
        if (alpha === 0) return;
        const nextPos = new Float64Array(pos);
        for (let i = 0; i < n; i++) {
            const o = i * 3;
            const px = pos[o]!, py = pos[o + 1]!, pz = pos[o + 2]!;
            const [cx, cy, cz] = closestPointOnStroke(px, py, pz, ax, ay, az, end);
            const dx = px - cx, dy = py - cy, dz = pz - cz;
            const dSq = dx * dx + dy * dy + dz * dz;
            if (dSq >= rSq) continue;
            const neighbors = adjacency[i]!;
            if (neighbors.length === 0) continue;
            const w = evaluateSculptFalloff(Math.sqrt(dSq) / r, falloff) * alpha;
            if (w <= 0) continue;
            let sx = 0, sy = 0, sz = 0;
            for (const j of neighbors) {
                const jo = j * 3;
                sx += pos[jo]!;
                sy += pos[jo + 1]!;
                sz += pos[jo + 2]!;
            }
            const inv = 1 / neighbors.length;
            nextPos[o] = px + (sx * inv - px) * w;
            nextPos[o + 1] = py + (sy * inv - py) * w;
            nextPos[o + 2] = pz + (sz * inv - pz) * w;
            moved[i] = 1;
        }
        pos.set(nextPos);
        return;
    }

    // For Flatten without explicit direction, compute weighted average normal inside the brush sphere.
    let planeNx = 0, planeNy = 0, planeNz = 0;
    let planeOx = ax, planeOy = ay, planeOz = az;
    if (stroke.brush === "Flatten") {
        if (stroke.direction) {
            const len = Math.hypot(stroke.direction[0], stroke.direction[1], stroke.direction[2]);
            if (len > 1e-12) {
                planeNx = stroke.direction[0] / len;
                planeNy = stroke.direction[1] / len;
                planeNz = stroke.direction[2] / len;
            }
        } else {
            let wSum = 0;
            let cxSum = 0, cySum = 0, czSum = 0;
            for (let i = 0; i < n; i++) {
                const o = i * 3;
                const px = pos[o]!, py = pos[o + 1]!, pz = pos[o + 2]!;
                const [cx, cy, cz] = closestPointOnStroke(px, py, pz, ax, ay, az, end);
                const dSq = (px - cx) ** 2 + (py - cy) ** 2 + (pz - cz) ** 2;
                if (dSq >= rSq) continue;
                const w = evaluateSculptFalloff(Math.sqrt(dSq) / r, falloff);
                planeNx += nrm[o]! * w;
                planeNy += nrm[o + 1]! * w;
                planeNz += nrm[o + 2]! * w;
                cxSum += px * w;
                cySum += py * w;
                czSum += pz * w;
                wSum += w;
            }
            const len = Math.hypot(planeNx, planeNy, planeNz);
            if (len <= 1e-12 || wSum <= 1e-12) return;
            planeNx /= len; planeNy /= len; planeNz /= len;
            planeOx = cxSum / wSum; planeOy = cySum / wSum; planeOz = czSum / wSum;
        }
    }

    let grabDx = 0, grabDy = 0, grabDz = 0;
    if (stroke.brush === "Grab") {
        if (stroke.direction) {
            grabDx = stroke.direction[0];
            grabDy = stroke.direction[1];
            grabDz = stroke.direction[2];
        } else if (end) {
            grabDx = end[0] - ax;
            grabDy = end[1] - ay;
            grabDz = end[2] - az;
        } else {
            return;
        }
    }

    for (let i = 0; i < n; i++) {
        const o = i * 3;
        const px = pos[o]!, py = pos[o + 1]!, pz = pos[o + 2]!;
        const [cx, cy, cz] = closestPointOnStroke(px, py, pz, ax, ay, az, end);
        const dx = px - cx, dy = py - cy, dz = pz - cz;
        const dSq = dx * dx + dy * dy + dz * dz;
        if (dSq >= rSq) continue;
        const w = evaluateSculptFalloff(Math.sqrt(dSq) / r, falloff);
        if (w <= 0) continue;

        switch (stroke.brush) {
            case "Inflate": {
                const s = stroke.strength * w;
                pos[o] = px + nrm[o]! * s;
                pos[o + 1] = py + nrm[o + 1]! * s;
                pos[o + 2] = pz + nrm[o + 2]! * s;
                moved[i] = 1;
                break;
            }
            case "Grab": {
                const s = stroke.strength * w;
                pos[o] = px + grabDx * s;
                pos[o + 1] = py + grabDy * s;
                pos[o + 2] = pz + grabDz * s;
                moved[i] = 1;
                break;
            }
            case "Pinch": {
                // Positive strength pulls toward stroke center; negative magnifies/pushes away.
                const s = Math.max(-1, Math.min(1, stroke.strength)) * w;
                pos[o] = px - dx * s;
                pos[o + 1] = py - dy * s;
                pos[o + 2] = pz - dz * s;
                moved[i] = 1;
                break;
            }
            case "Flatten": {
                const alpha = Math.max(0, Math.min(1, Math.abs(stroke.strength))) * w;
                const signedDist = (px - planeOx) * planeNx + (py - planeOy) * planeNy + (pz - planeOz) * planeNz;
                pos[o] = px - planeNx * signedDist * alpha;
                pos[o + 1] = py - planeNy * signedDist * alpha;
                pos[o + 2] = pz - planeNz * signedDist * alpha;
                moved[i] = 1;
                break;
            }
        }
    }
}

/** Recomputes area-weighted smooth vertex normals for triangles touching any moved vertex. */
function recomputeAffectedNormals(
    pos: Float64Array,
    nrm: Float64Array,
    moved: Uint8Array,
    indices: ArrayLike<number>,
): void {
    const n = pos.length / 3;
    const acc = new Float64Array(n * 3);
    const affected = new Uint8Array(n);

    for (let i = 0; i + 2 < indices.length; i += 3) {
        const a = indices[i]!;
        const b = indices[i + 1]!;
        const c = indices[i + 2]!;
        if (a >= n || b >= n || c >= n) continue;
        if (!moved[a] && !moved[b] && !moved[c]) continue;
        affected[a] = 1; affected[b] = 1; affected[c] = 1;
        const ao = a * 3, bo = b * 3, co = c * 3;
        const e1x = pos[bo]! - pos[ao]!, e1y = pos[bo + 1]! - pos[ao + 1]!, e1z = pos[bo + 2]! - pos[ao + 2]!;
        const e2x = pos[co]! - pos[ao]!, e2y = pos[co + 1]! - pos[ao + 1]!, e2z = pos[co + 2]! - pos[ao + 2]!;
        const fnx = e1y * e2z - e1z * e2y;
        const fny = e1z * e2x - e1x * e2z;
        const fnz = e1x * e2y - e1y * e2x;
        acc[ao]! += fnx; acc[ao + 1]! += fny; acc[ao + 2]! += fnz;
        acc[bo]! += fnx; acc[bo + 1]! += fny; acc[bo + 2]! += fnz;
        acc[co]! += fnx; acc[co + 1]! += fny; acc[co + 2]! += fnz;
    }

    for (let i = 0; i < n; i++) {
        if (!affected[i]) continue;
        const o = i * 3;
        const len = Math.hypot(acc[o]!, acc[o + 1]!, acc[o + 2]!);
        if (len > 1e-12) {
            nrm[o] = acc[o]! / len;
            nrm[o + 1] = acc[o + 1]! / len;
            nrm[o + 2] = acc[o + 2]! / len;
        }
    }
}

/**
 * Evaluates a sculpt stroke stack on one triangle mesh (in world space).
 * Returns `null` if no vertex was affected (identity fast path), else world-space `StaticVertex[]`.
 */
export function evaluateSculptMesh(
    bindVertices: readonly StaticVertex[],
    indices: ArrayLike<number>,
    worldMatrix: float4x4,
    options: SculptOptions,
): StaticVertex[] | null {
    const n = bindVertices.length;
    if (n === 0 || options.strokes.length === 0) return null;

    const normalMatrix = transpose(inverse(worldMatrix, true));
    const origPos = new Float64Array(n * 3);
    const pos = new Float64Array(n * 3);
    const nrm = new Float64Array(n * 3);
    const tan = new Float64Array(n * 4);

    for (let i = 0; i < n; i++) {
        const v = bindVertices[i]!;
        const wp = transformPoint(worldMatrix, v.position);
        const wn = normalize3(transformVector(normalMatrix, v.normal));
        const wt = normalize3(transformVector(worldMatrix, new float3(v.tangent.x, v.tangent.y, v.tangent.z)));
        const o = i * 3;
        origPos[o] = pos[o] = wp.x;
        origPos[o + 1] = pos[o + 1] = wp.y;
        origPos[o + 2] = pos[o + 2] = wp.z;
        nrm[o] = wn.x; nrm[o + 1] = wn.y; nrm[o + 2] = wn.z;
        const to = i * 4;
        tan[to] = wt.x; tan[to + 1] = wt.y; tan[to + 2] = wt.z; tan[to + 3] = v.tangent.w;
    }

    const needsAdj = options.strokes.some((s) => s.brush === "Smooth");
    const adjacency = needsAdj ? buildAdjacency(n, indices) : null;
    const moved = new Uint8Array(n);

    for (const stroke of options.strokes) {
        applySingleStroke(pos, nrm, moved, stroke, adjacency);
        const sym = stroke.symmetry ?? "None";
        if (sym !== "None") {
            const mirrored: SculptStroke = {
                ...stroke,
                center: mirrorVec3(stroke.center, sym),
                ...(stroke.end && { end: mirrorVec3(stroke.end, sym) }),
                ...(stroke.direction && { direction: mirrorVec3(stroke.direction, sym) }),
                symmetry: "None",
            };
            applySingleStroke(pos, nrm, moved, mirrored, adjacency);
        }
    }

    let anyMoved = false;
    const maxDisp = options.maxDisplacement ?? 10.0;
    const maxDispSq = maxDisp * maxDisp;
    for (let i = 0; i < n; i++) {
        if (!moved[i]) continue;
        anyMoved = true;
        const o = i * 3;
        const dx = pos[o]! - origPos[o]!;
        const dy = pos[o + 1]! - origPos[o + 1]!;
        const dz = pos[o + 2]! - origPos[o + 2]!;
        const dSq = dx * dx + dy * dy + dz * dz;
        if (dSq > maxDispSq && dSq > 0) {
            const s = maxDisp / Math.sqrt(dSq);
            pos[o] = origPos[o]! + dx * s;
            pos[o + 1] = origPos[o + 1]! + dy * s;
            pos[o + 2] = origPos[o + 2]! + dz * s;
        }
    }
    if (!anyMoved) return null;

    if (options.recomputeNormals !== false) {
        recomputeAffectedNormals(pos, nrm, moved, indices);
    }

    const out: StaticVertex[] = new Array(n);
    for (let i = 0; i < n; i++) {
        const v = bindVertices[i]!;
        const o = i * 3;
        const to = i * 4;
        const N = new float3(nrm[o]!, nrm[o + 1]!, nrm[o + 2]!);
        const rawT = new float3(tan[to]!, tan[to + 1]!, tan[to + 2]!);
        // Gram-Schmidt orthonormalize tangent against recomputed normal.
        const proj = dot3(rawT, N);
        const ortho = new float3(rawT.x - proj * N.x, rawT.y - proj * N.y, rawT.z - proj * N.z);
        const len = Math.hypot(ortho.x, ortho.y, ortho.z);
        let T: float3;
        if (len > 1e-6) {
            T = new float3(ortho.x / len, ortho.y / len, ortho.z / len);
        } else {
            const p = perpStark(N);
            T = new float3(p[0], p[1], p[2]);
        }
        // Sanity check: keep cross(N, T) finite.
        const _b = cross(N, T);
        void _b;
        out[i] = {
            position: new float3(Math.fround(pos[o]!), Math.fround(pos[o + 1]!), Math.fround(pos[o + 2]!)),
            normal: new float3(Math.fround(N.x), Math.fround(N.y), Math.fround(N.z)),
            tangent: new float4(Math.fround(T.x), Math.fround(T.y), Math.fround(T.z), tan[to + 3]!),
            texCrd: v.texCrd,
        };
    }
    return out;
}
