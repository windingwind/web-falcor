/**
 * Parametric triangle mesh builders for ObjectEdit `add_primitive` (A429 / N6).
 * Generates CCW outward-facing triangles with unit normals, orthonormal tangents, and [0, 1] UVs.
 */
import { float2, float3, float4, normalize3 } from "../Utils/Math/Vector.js";
import type { StaticVertex } from "./SceneData.js";

export type PrimitiveKind = "Box" | "Sphere" | "Cylinder" | "Plane";

export interface PrimitiveMeshData {
    readonly vertices: StaticVertex[];
    readonly indices: number[];
}

function makeVertex(
    px: number, py: number, pz: number,
    nx: number, ny: number, nz: number,
    tx: number, ty: number, tz: number,
    u: number, v: number,
): StaticVertex {
    const n = normalize3(new float3(nx, ny, nz));
    const t = normalize3(new float3(tx, ty, tz));
    return {
        position: new float3(Math.fround(px), Math.fround(py), Math.fround(pz)),
        normal: new float3(Math.fround(n.x), Math.fround(n.y), Math.fround(n.z)),
        tangent: new float4(Math.fround(t.x), Math.fround(t.y), Math.fround(t.z), 1),
        texCrd: new float2(Math.fround(u), Math.fround(v)),
    };
}

/** Builds a centered axis-aligned box of extents `[sx, sy, sz]`. */
export function buildBoxPrimitive(size: readonly [number, number, number]): PrimitiveMeshData {
    const hx = size[0] * 0.5;
    const hy = size[1] * 0.5;
    const hz = size[2] * 0.5;
    const vertices: StaticVertex[] = [];
    const indices: number[] = [];

    const faces: readonly {
        n: [number, number, number];
        t: [number, number, number];
        corners: [[number, number, number], [number, number, number], [number, number, number], [number, number, number]];
    }[] = [
        // +Z
        { n: [0, 0, 1], t: [1, 0, 0], corners: [[-hx, -hy, hz], [hx, -hy, hz], [hx, hy, hz], [-hx, hy, hz]] },
        // -Z
        { n: [0, 0, -1], t: [-1, 0, 0], corners: [[hx, -hy, -hz], [-hx, -hy, -hz], [-hx, hy, -hz], [hx, hy, -hz]] },
        // +X
        { n: [1, 0, 0], t: [0, 0, -1], corners: [[hx, -hy, hz], [hx, -hy, -hz], [hx, hy, -hz], [hx, hy, hz]] },
        // -X
        { n: [-1, 0, 0], t: [0, 0, 1], corners: [[-hx, -hy, -hz], [-hx, -hy, hz], [-hx, hy, hz], [-hx, hy, -hz]] },
        // +Y
        { n: [0, 1, 0], t: [1, 0, 0], corners: [[-hx, hy, hz], [hx, hy, hz], [hx, hy, -hz], [-hx, hy, -hz]] },
        // -Y
        { n: [0, -1, 0], t: [1, 0, 0], corners: [[-hx, -hy, -hz], [hx, -hy, -hz], [hx, -hy, hz], [-hx, -hy, hz]] },
    ];
    const uvs: readonly [number, number][] = [[0, 0], [1, 0], [1, 1], [0, 1]];

    for (const face of faces) {
        const base = vertices.length;
        for (let i = 0; i < 4; i++) {
            const c = face.corners[i]!;
            const uv = uvs[i]!;
            vertices.push(makeVertex(c[0], c[1], c[2], face.n[0], face.n[1], face.n[2], face.t[0], face.t[1], face.t[2], uv[0], uv[1]));
        }
        indices.push(base, base + 1, base + 2, base, base + 2, base + 3);
    }
    return { vertices, indices };
}

/** Builds a centered UV sphere scaled by `[sx, sy, sz]` (diameters along X/Y/Z). */
export function buildSpherePrimitive(size: readonly [number, number, number], segments = 24): PrimitiveMeshData {
    const segU = Math.max(6, Math.min(128, Math.round(segments)));
    const segV = Math.max(4, Math.min(64, Math.round(segU / 2)));
    const rx = size[0] * 0.5;
    const ry = size[1] * 0.5;
    const rz = size[2] * 0.5;
    const vertices: StaticVertex[] = [];
    const indices: number[] = [];

    for (let iv = 0; iv <= segV; iv++) {
        const v = iv / segV;
        const phi = v * Math.PI;
        const sinP = Math.sin(phi);
        const cosP = Math.cos(phi);
        for (let iu = 0; iu <= segU; iu++) {
            const u = iu / segU;
            const theta = u * 2 * Math.PI;
            const sinT = Math.sin(theta);
            const cosT = Math.cos(theta);
            const nx = sinP * cosT;
            const ny = cosP;
            const nz = sinP * sinT;
            const tx = -sinT;
            const ty = 0;
            const tz = cosT;
            vertices.push(makeVertex(rx * nx, ry * ny, rz * nz, nx / (rx || 1), ny / (ry || 1), nz / (rz || 1), tx, ty, tz, u, v));
        }
    }

    const row = segU + 1;
    for (let iv = 0; iv < segV; iv++) {
        for (let iu = 0; iu < segU; iu++) {
            const a = iv * row + iu;
            const b = a + row;
            const c = b + 1;
            const d = a + 1;
            if (iv > 0) indices.push(a, d, b);
            if (iv < segV - 1) indices.push(d, c, b);
        }
    }
    return { vertices, indices };
}

/** Builds a Y-axis capped cylinder of diameters `[sx, _, sz]` and height `sy`. */
export function buildCylinderPrimitive(size: readonly [number, number, number], segments = 24): PrimitiveMeshData {
    const seg = Math.max(6, Math.min(128, Math.round(segments)));
    const rx = size[0] * 0.5;
    const hy = size[1] * 0.5;
    const rz = size[2] * 0.5;
    const vertices: StaticVertex[] = [];
    const indices: number[] = [];

    // Side wall
    for (let i = 0; i <= seg; i++) {
        const u = i / seg;
        const theta = u * 2 * Math.PI;
        const c = Math.cos(theta);
        const s = Math.sin(theta);
        vertices.push(makeVertex(rx * c, -hy, rz * s, c / (rx || 1), 0, s / (rz || 1), -s, 0, c, u, 0));
        vertices.push(makeVertex(rx * c, hy, rz * s, c / (rx || 1), 0, s / (rz || 1), -s, 0, c, u, 1));
    }
    for (let i = 0; i < seg; i++) {
        const a = i * 2;
        const b = a + 1;
        const c = a + 2;
        const d = a + 3;
        indices.push(a, b, d, a, d, c);
    }

    // Top cap (+Y)
    const topCenter = vertices.length;
    vertices.push(makeVertex(0, hy, 0, 0, 1, 0, 1, 0, 0, 0.5, 0.5));
    for (let i = 0; i <= seg; i++) {
        const theta = (i / seg) * 2 * Math.PI;
        const c = Math.cos(theta);
        const s = Math.sin(theta);
        vertices.push(makeVertex(rx * c, hy, rz * s, 0, 1, 0, 1, 0, 0, 0.5 + 0.5 * c, 0.5 + 0.5 * s));
    }
    for (let i = 0; i < seg; i++) {
        indices.push(topCenter, topCenter + 1 + i + 1, topCenter + 1 + i);
    }

    // Bottom cap (-Y)
    const botCenter = vertices.length;
    vertices.push(makeVertex(0, -hy, 0, 0, -1, 0, 1, 0, 0, 0.5, 0.5));
    for (let i = 0; i <= seg; i++) {
        const theta = (i / seg) * 2 * Math.PI;
        const c = Math.cos(theta);
        const s = Math.sin(theta);
        vertices.push(makeVertex(rx * c, -hy, rz * s, 0, -1, 0, 1, 0, 0, 0.5 + 0.5 * c, 0.5 - 0.5 * s));
    }
    for (let i = 0; i < seg; i++) {
        indices.push(botCenter, botCenter + 1 + i, botCenter + 1 + i + 1);
    }

    return { vertices, indices };
}

/** Builds a centered XZ plane (+Y normal) of width `sx` and depth `sz` with `segments × segments` quads (sculpt-friendly). */
export function buildPlanePrimitive(size: readonly [number, number, number], segments = 1): PrimitiveMeshData {
    const n = Math.max(1, Math.min(128, Math.round(segments)));
    const hx = size[0] * 0.5;
    const hz = size[2] * 0.5;
    const vertices: StaticVertex[] = [];
    const indices: number[] = [];

    for (let iz = 0; iz <= n; iz++) {
        const v = iz / n;
        const z = -hz + v * size[2];
        for (let ix = 0; ix <= n; ix++) {
            const u = ix / n;
            const x = -hx + u * size[0];
            vertices.push(makeVertex(x, 0, z, 0, 1, 0, 1, 0, 0, u, v));
        }
    }
    const row = n + 1;
    for (let iz = 0; iz < n; iz++) {
        for (let ix = 0; ix < n; ix++) {
            const a = iz * row + ix;
            const b = a + row;
            const c = b + 1;
            const d = a + 1;
            indices.push(a, b, c, a, c, d);
        }
    }
    return { vertices, indices };
}

/** Builds a parametric triangle mesh for ObjectEdit `add_primitive`. */
export function buildPrimitiveMesh(
    primitive: PrimitiveKind,
    size: readonly [number, number, number],
    segments = 24,
): PrimitiveMeshData {
    switch (primitive) {
        case "Box":
            return buildBoxPrimitive(size);
        case "Sphere":
            return buildSpherePrimitive(size, segments);
        case "Cylinder":
            return buildCylinderPrimitive(size, segments);
        case "Plane":
            return buildPlanePrimitive(size, segments);
    }
}
