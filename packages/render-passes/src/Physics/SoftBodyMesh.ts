import type { Vector3 } from "../Utils/PropertyReader.js";

export const kMaxSoftVertices = 256;
const kMaxTetrahedra = 768;
const kTetrahedronWords = 16;

type Tet = [number, number, number, number];

export function readSoftVertices(value: unknown): Vector3[] {
    if (!Array.isArray(value) || value.length < 4 || value.length > kMaxSoftVertices)
        throw new Error("XPBDSoftBody: provide 4 to 256 vertices.");
    return value.map((vertex) => {
        if (!Array.isArray(vertex) || vertex.length !== 3 || !vertex.every(
            (component) => typeof component === "number" && Number.isFinite(component) && Math.abs(component) <= 1000,
        )) throw new Error("XPBDSoftBody: use three finite world coordinates per vertex.");
        return vertex.map(Math.fround) as Vector3;
    });
}

export function readTetrahedra(value: unknown, count: number): Tet[] {
    if (!Array.isArray(value) || value.length < 1 || value.length > kMaxTetrahedra)
        throw new Error("XPBDSoftBody: provide 1 to 768 tetrahedra.");
    const seen = new Set<string>();
    return value.map((entry) => {
        if (!Array.isArray(entry) || entry.length !== 4 || !entry.every(
            (index) => Number.isInteger(index) && index >= 0 && index < count,
        ) || new Set(entry).size !== 4) throw new Error("XPBDSoftBody: tetrahedra need four distinct vertex indices.");
        const key = [...entry].sort((a, b) => a - b).join(",");
        if (seen.has(key)) throw new Error("XPBDSoftBody: duplicate tetrahedron.");
        seen.add(key);
        return [...entry] as Tet;
    });
}

const subtract = (a: Vector3, b: Vector3): Vector3 => [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
const cross = (a: Vector3, b: Vector3): Vector3 =>
    [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
const dot = (a: Vector3, b: Vector3) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];

export function packSoftBodyMesh(vertices: Vector3[], tetrahedra: Tet[], density: number) {
    const masses = new Float64Array(vertices.length);
    type Element = { indices: Tet; rows: Vector3[]; inverseVolume: number };
    const colors: { occupied: Set<number>; elements: Element[] }[] = [];
    for (const input of tetrahedra) {
        const indices = [...input] as Tet;
        const origin = vertices[indices[0]]!;
        const first = subtract(vertices[indices[1]]!, origin);
        let second = subtract(vertices[indices[2]]!, origin);
        let third = subtract(vertices[indices[3]]!, origin);
        let determinant = dot(first, cross(second, third));
        if (Math.abs(determinant) < 6e-10) throw new Error("XPBDSoftBody: degenerate tetrahedron.");
        if (determinant < 0) {
            [second, third] = [third, second];
            [indices[2], indices[3]] = [indices[3], indices[2]];
            determinant = -determinant;
        }
        const rows = [cross(second, third), cross(third, first), cross(first, second)]
            .map((row) => row.map((component) => component / determinant) as Vector3);
        for (const index of indices) masses[index] = masses[index]! + density * determinant / 24;
        let group = colors.find(({ occupied }) => indices.every((index) => !occupied.has(index)));
        if (!group) {
            group = { occupied: new Set<number>(), elements: [] };
            colors.push(group);
        }
        indices.forEach((index) => group.occupied.add(index));
        group.elements.push({ indices, rows, inverseVolume: 6 / determinant });
    }
    if (masses.some((mass) => mass <= 0)) throw new Error("XPBDSoftBody: every vertex must belong to a tetrahedron.");
    const rest = new Float32Array(vertices.flatMap((vertex, i) => [...vertex, 1 / masses[i]!]));
    const elements = new ArrayBuffer(tetrahedra.length * kTetrahedronWords * 4);
    const floats = new Float32Array(elements);
    const integers = new Uint32Array(elements);
    const ranges: number[] = [];
    let id = 0;
    for (const group of colors) {
        ranges.push(id, group.elements.length);
        for (const element of group.elements) {
            const word = id++ * kTetrahedronWords;
            integers.set(element.indices, word);
            for (const [row, values] of element.rows.entries())
                floats.set([...values, row === 0 ? element.inverseVolume : 0], word + 4 + row * 4);
        }
    }
    return { rest, elements, ranges: new Uint32Array(ranges) };
}
