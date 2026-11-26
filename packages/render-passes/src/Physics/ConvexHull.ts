import type { Vector3 } from "../Utils/PropertyReader.js";

type Face = [number, number, number];
type Edge = [number, number];
type Rows = [Vector3, Vector3, Vector3];
export type ConvexHullInput = { vertices: Vector3[]; faces: Face[] };

const zero = (): Vector3 => [0, 0, 0];
const scale = (v: Vector3, k: number): Vector3 => [v[0] * k, v[1] * k, v[2] * k];
const add = (a: Vector3, b: Vector3): Vector3 => [a[0] + b[0], a[1] + b[1], a[2] + b[2]];
const subtract = (a: Vector3, b: Vector3): Vector3 => add(a, scale(b, -1));
const dot = (a: Vector3, b: Vector3) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
const cross = (a: Vector3, b: Vector3): Vector3 =>
    [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];

export function readConvexHull(value: unknown): ConvexHullInput {
    const fields = value as Partial<ConvexHullInput> | null;
    if (!fields || Object.keys(fields).some((key) => key !== "vertices" && key !== "faces"))
        throw new Error("Convex hull expects vertices and triangular faces.");
    const { vertices, faces } = fields;
    if (!Array.isArray(vertices) || vertices.length < 4 || vertices.length > 24 ||
        !Array.isArray(faces) || faces.length < 4 || faces.length > 44)
        throw new Error("Convex hull expects 4 to 24 vertices and 4 to 44 triangular faces.");
    const points = vertices.map((vertex) => {
        if (!Array.isArray(vertex) || vertex.length !== 3 || !vertex.every(
            (axis) => typeof axis === "number" && Number.isFinite(axis) && Math.abs(axis) <= 10,
        )) throw new Error("Hull vertices must use local metre coordinates in ±10 m.");
        return vertex.map(Math.fround) as Vector3;
    });
    const triangles = faces.map((face) => {
        if (!Array.isArray(face) || face.length !== 3 || new Set(face).size !== 3 || !face.every(
            (index) => Number.isInteger(index) && index >= 0 && index < points.length,
        )) throw new Error("Each hull face must reference three different vertices.");
        return [...face] as Face;
    });
    return { vertices: points, faces: triangles };
}

/** Uniform-density polyhedron, triangulated on its boundary and centred at its mass centroid. */
export function prepareConvexHull(input: ConvexHullInput, mass: number) {
    const mean = scale(input.vertices.reduce(add, zero()), 1 / input.vertices.length);
    const local = input.vertices.map((vertex) => subtract(vertex, mean));
    const connectivity = new Map<string, { edge: Edge; normals: Vector3[] }>();
    const used = new Set<number>();
    const rawSecond: Rows = [zero(), zero(), zero()];
    let rawFirst = zero();
    let volume = 0;
    const faces: Face[] = [];

    for (const inputFace of input.faces) {
        const face = [...inputFace] as Face;
        const a = local[face[0]]!;
        let b = local[face[1]]!;
        let c = local[face[2]]!;
        let normal = cross(subtract(b, a), subtract(c, a));
        const length = Math.hypot(...normal);
        if (length < 1e-8) throw new Error("Convex hull has a degenerate face.");
        if (dot(normal, a) < 0) {
            [face[1], face[2]] = [face[2], face[1]];
            [b, c] = [c, b];
            normal = scale(normal, -1);
        }
        normal = scale(normal, 1 / length);
        if (local.some((point) => dot(normal, subtract(point, a)) > 1e-5))
            throw new Error("Hull faces must enclose a convex solid.");
        faces.push(face);
        for (let i = 0; i < 3; ++i) {
            const current = face[i]!, next = face[(i + 1) % 3]!;
            used.add(current);
            const edge: Edge = current < next ? [current, next] : [next, current];
            const key = edge.join(",");
            const existing = connectivity.get(key);
            if (existing) existing.normals.push(normal);
            else connectivity.set(key, { edge, normals: [normal] });
        }

        const tetraVolume = dot(a, cross(b, c)) / 6;
        const sum = add(add(a, b), c);
        volume += tetraVolume;
        rawFirst = add(rawFirst, scale(sum, tetraVolume / 4));
        for (let row = 0; row < 3; ++row) {
            for (let column = 0; column < 3; ++column) {
                const moment = sum[row]! * sum[column]! +
                    a[row]! * a[column]! + b[row]! * b[column]! + c[row]! * c[column]!;
                rawSecond[row]![column] = rawSecond[row]![column]! + tetraVolume * moment / 20;
            }
        }
    }
    if (volume <= 1e-8 || used.size !== local.length ||
        [...connectivity.values()].some(({ normals }) => normals.length !== 2))
        throw new Error("Convex hull must be a closed volume and use every supplied vertex.");
    const offset = scale(rawFirst, 1 / volume);
    const centroid = add(mean, offset);
    const vertices = local.map((vertex) => subtract(vertex, offset));
    const edges = [...connectivity.values()].filter(({ normals }) => dot(normals[0]!, normals[1]!) < 0.99998)
        .map(({ edge }) => edge);
    for (let r = 0; r < 3; ++r) {
        for (let c = 0; c < 3; ++c) rawSecond[r]![c] = rawSecond[r]![c]! / volume - offset[r]! * offset[c]!;
    }
    const trace = rawSecond[0][0] + rawSecond[1][1] + rawSecond[2][2];
    const inertia = rawSecond.map((row, r) => row.map((v, c) => mass * ((c === r ? trace : 0) - v))) as Rows;
    const cofactors = [cross(inertia[1], inertia[2]), cross(inertia[2], inertia[0]), cross(inertia[0], inertia[1])] as Rows;
    const determinant = dot(inertia[0], cofactors[0]);
    if (mass > 0 && (!Number.isFinite(determinant) || determinant <= 0))
        throw new Error("A moving hull must have a positive inertia tensor.");
    const inverseInertia = mass > 0
        ? ([0, 1, 2].map((r) => scale(cofactors.map((row) => row[r]!) as Vector3, 1 / determinant)) as Rows)
        : [zero(), zero(), zero()] as Rows;
    const extent = [0, 1, 2].map((axis) => Math.max(...vertices.map((vertex) => Math.abs(vertex[axis]!)))) as Vector3;
    return { vertices, faces, edges, extent, centroid, inertia, inverseInertia };
}
