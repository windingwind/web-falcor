/**
 * `buildBvh` is the scene build's hot spot (two thirds of it on a 131k-triangle
 * scene), so it runs over flat index arrays instead of allocating a triangle
 * list per node. The output must stay *byte-identical* to the straightforward
 * recursive formulation: the scene cache compares BVH buffers between a fresh
 * and a cached build, and the oracle image tests assume a fixed triangle order.
 *
 * The reference below is that straightforward formulation, kept here as the
 * thing the fast path must agree with.
 */

import { afterEach, describe, expect, it } from "vitest";
import { buildBvh, buildBvhParallel, buildBvhSubtree, bvhStackDepth, kBvhTraversalStackSize, refitBvh, refitBvhIndexed, PackedBvhTriangleWriter, splitTopLevels, stableSortKeys, refreshStitchedBvh, stitchBvhs, type BvhBuildResult, type BvhTriangle } from "../src/Scene/SoftwareRT/Bvh.js";
import { float3, sub3 } from "../src/Utils/Math/Vector.js";

// These tests are long synchronous builds: yield to the event loop after each, so vitest's worker can read its
// RPC replies. Otherwise a file running past 60 s on a slow runner fails with "Timeout calling onTaskUpdate".
afterEach(() => new Promise<void>((resolve) => setTimeout(resolve, 0)));

/** Median-split BVH written the obvious way: one entry list per node. */
function buildBvhReference(triangles: BvhTriangle[]): { nodes: Float32Array; tris: Float32Array; nodeCount: number } {
    interface Entry {
        triIndex: number;
        centroid: float3;
        min: float3;
        max: float3;
    }
    const entries: Entry[] = triangles.map((t, i) => {
        const min = new float3(Math.min(t.v0.x, t.v1.x, t.v2.x), Math.min(t.v0.y, t.v1.y, t.v2.y), Math.min(t.v0.z, t.v1.z, t.v2.z));
        const max = new float3(Math.max(t.v0.x, t.v1.x, t.v2.x), Math.max(t.v0.y, t.v1.y, t.v2.y), Math.max(t.v0.z, t.v1.z, t.v2.z));
        return { triIndex: i, centroid: new float3((min.x + max.x) / 2, (min.y + max.y) / 2, (min.z + max.z) / 2), min, max };
    });

    const nodes = new Float32Array(2 * triangles.length * 8 + 8);
    const nodesU32 = new Uint32Array(nodes.buffer);
    let nodeCount = 0;
    const orderedTris: number[] = [];

    if (triangles.length === 0) {
        nodesU32[3] = 0;
        nodesU32[7] = 1;
        return { nodes: nodes.subarray(0, 8), tris: new Float32Array(12), nodeCount: 1 };
    }

    const writeNode = (index: number, min: float3, max: float3, leftFirst: number, count: number) => {
        nodes[index * 8 + 0] = min.x;
        nodes[index * 8 + 1] = min.y;
        nodes[index * 8 + 2] = min.z;
        nodesU32[index * 8 + 3] = leftFirst;
        nodes[index * 8 + 4] = max.x;
        nodes[index * 8 + 5] = max.y;
        nodes[index * 8 + 6] = max.z;
        nodesU32[index * 8 + 7] = count;
    };

    const bounds = (list: Entry[]): [float3, float3] => {
        const min = new float3(Infinity, Infinity, Infinity);
        const max = new float3(-Infinity, -Infinity, -Infinity);
        for (const e of list) {
            min.x = Math.min(min.x, e.min.x); min.y = Math.min(min.y, e.min.y); min.z = Math.min(min.z, e.min.z);
            max.x = Math.max(max.x, e.max.x); max.y = Math.max(max.y, e.max.y); max.z = Math.max(max.z, e.max.z);
        }
        return [min, max];
    };

    const kLeafSize = 4;
    const build = (list: Entry[]): number => {
        const nodeIndex = nodeCount++;
        const [min, max] = bounds(list);
        if (list.length <= kLeafSize) {
            writeNode(nodeIndex, min, max, orderedTris.length, list.length);
            for (const e of list) orderedTris.push(e.triIndex);
            return nodeIndex;
        }
        const extent = sub3(max, min);
        const axis = extent.x > extent.y ? (extent.x > extent.z ? "x" : "z") : extent.y > extent.z ? "y" : "z";
        const sorted = [...list].sort((a, b) => a.centroid[axis] - b.centroid[axis]);
        const half = Math.ceil(sorted.length / 2);
        build(sorted.slice(0, half));
        const rightIndex = build(sorted.slice(half));
        writeNode(nodeIndex, min, max, rightIndex, 0);
        return nodeIndex;
    };
    build(entries);

    const tris = new Float32Array(orderedTris.length * 12);
    const trisU32 = new Uint32Array(tris.buffer);
    orderedTris.forEach((triIndex, i) => {
        const t = triangles[triIndex]!;
        tris[i * 12 + 0] = t.v0.x; tris[i * 12 + 1] = t.v0.y; tris[i * 12 + 2] = t.v0.z;
        trisU32[i * 12 + 3] = t.instanceIndex;
        tris[i * 12 + 4] = t.v1.x; tris[i * 12 + 5] = t.v1.y; tris[i * 12 + 6] = t.v1.z;
        trisU32[i * 12 + 7] = t.primitiveIndex;
        tris[i * 12 + 8] = t.v2.x; tris[i * 12 + 9] = t.v2.y; tris[i * 12 + 10] = t.v2.z;
        trisU32[i * 12 + 11] = 0;
    });

    return { nodes: nodes.subarray(0, nodeCount * 8), tris, nodeCount };
}

/** Deterministic pseudo-random triangle soup (mulberry32). */
function makeTriangles(count: number, seed: number, quantize = 0): BvhTriangle[] {
    let s = seed >>> 0;
    const rnd = () => {
        s = (s + 0x6d2b79f5) >>> 0;
        let t = Math.imul(s ^ (s >>> 15), 1 | s);
        t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
        return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
    };
    // `quantize` snaps coordinates onto a coarse lattice, which forces ties in
    // the centroid sort — where a stable and an unstable split would diverge.
    const coord = () => (quantize > 0 ? Math.round(rnd() * quantize) / quantize : rnd() * 10 - 5);
    const vertex = () => new float3(Math.fround(coord()), Math.fround(coord()), Math.fround(coord()));
    return Array.from({ length: count }, (_v, i) => ({ v0: vertex(), v1: vertex(), v2: vertex(), instanceIndex: i % 7, primitiveIndex: i }));
}

const bytes = (a: Float32Array) => new Uint8Array(a.buffer, a.byteOffset, a.byteLength);

describe("buildBvh", () => {
    it("matches the reference build byte for byte", () => {
        for (const count of [1, 4, 5, 17, 64, 1000, 20000]) {
            const triangles = makeTriangles(count, 1234 + count);
            const fast = buildBvh(triangles);
            const reference = buildBvhReference(triangles);
            expect(fast.nodeCount, `node count for ${count} triangles`).toBe(reference.nodeCount);
            expect(bytes(fast.nodes), `nodes for ${count} triangles`).toEqual(bytes(reference.nodes));
            expect(bytes(fast.tris), `triangles for ${count} triangles`).toEqual(bytes(reference.tris));
        }
    });

    it("stays within the shaders' traversal stack (median splits: depth ~ log2 n)", () => {
        for (const count of [1, 1000, 20000]) {
            const depth = bvhStackDepth(buildBvh(makeTriangles(count, 99 + count)).nodes);
            expect(depth).toBeLessThanOrEqual(Math.ceil(Math.log2(count)) + 1);
            expect(depth).toBeLessThanOrEqual(kBvhTraversalStackSize);
        }
    });

    it("keeps the same split when centroids tie", () => {
        // A coarse lattice makes many centroids equal, so an unstable partition
        // would send different triangles left and produce a different tree.
        // The radix sort must be stable too: ties keep their incoming order.
        for (const [count, seed] of [[600, 77], [5000, 78]] as const) {
            const triangles = makeTriangles(count, seed, 4);
            const fast = buildBvh(triangles);
            const reference = buildBvhReference(triangles);
            expect(bytes(fast.nodes)).toEqual(bytes(reference.nodes));
            expect(bytes(fast.tris)).toEqual(bytes(reference.tris));
        }
    });

    it("builds the same tree with parallel subtrees", async () => {
        for (const [count, seed, quantize] of [[3, 1, 0], [9, 2, 0], [20000, 3, 0], [5000, 4, 4]] as const) {
            const triangles = makeTriangles(count, seed, quantize);
            const serial = buildBvh(triangles);
            for (const depth of [0, 1, 3, 6]) {
                const parallel = await buildBvhParallel(triangles, async (input) => buildBvhSubtree(input), depth);
                expect(parallel.nodeCount, `${count} triangles, depth ${depth}`).toBe(serial.nodeCount);
                expect(bytes(parallel.nodes)).toEqual(bytes(serial.nodes));
                expect(bytes(parallel.tris)).toEqual(bytes(serial.tris));
                expect(Array.from(parallel.order)).toEqual(Array.from(serial.order));
            }
        }
    }, 60000);

    it("emits the degenerate leaf for an empty scene", () => {
        const empty = buildBvh([]);
        expect(empty.nodeCount).toBe(1);
        expect(new Uint32Array(empty.nodes.buffer)[7]).toBe(1); // one degenerate triangle
        expect(empty.tris.length).toBe(12);
    });

    it("references every triangle exactly once", () => {
        const triangles = makeTriangles(500, 9);
        const { nodes, tris, nodeCount } = buildBvh(triangles);
        const u = new Uint32Array(nodes.buffer, nodes.byteOffset);
        let leafTotal = 0;
        for (let i = 0; i < nodeCount; i++) leafTotal += u[i * 8 + 7]!;
        expect(leafTotal).toBe(triangles.length);
        expect(tris.length / 12).toBe(triangles.length);
        const seen = new Set<number>();
        for (let i = 0; i < triangles.length; i++) seen.add(new Uint32Array(tris.buffer)[i * 12 + 7]!);
        expect(seen.size).toBe(triangles.length);
    });
});

describe("refitBvh", () => {
    /** Every node's bounds are exactly its subtree's (leaves: their triangles; inner: children). */
    const checkTight = (bvh: ReturnType<typeof buildBvh>, triangles: BvhTriangle[]) => {
        const u = new Uint32Array(bvh.nodes.buffer, bvh.nodes.byteOffset, bvh.nodes.length);
        for (let i = 0; i < bvh.nodeCount; i++) {
            const want = [Infinity, Infinity, Infinity, -Infinity, -Infinity, -Infinity];
            const grow = (x: number, y: number, z: number, X: number, Y: number, Z: number) => {
                want[0] = Math.min(want[0]!, x); want[1] = Math.min(want[1]!, y); want[2] = Math.min(want[2]!, z);
                want[3] = Math.max(want[3]!, X); want[4] = Math.max(want[4]!, Y); want[5] = Math.max(want[5]!, Z);
            };
            const count = u[i * 8 + 7]!;
            if (count > 0) {
                for (let k = u[i * 8 + 3]!; k < u[i * 8 + 3]! + count; k++)
                    for (const v of [triangles[bvh.order[k]!]!.v0, triangles[bvh.order[k]!]!.v1, triangles[bvh.order[k]!]!.v2]) grow(v.x, v.y, v.z, v.x, v.y, v.z);
            } else {
                for (const c of [i + 1, u[i * 8 + 3]!]) grow(bvh.nodes[c * 8]!, bvh.nodes[c * 8 + 1]!, bvh.nodes[c * 8 + 2]!, bvh.nodes[c * 8 + 4]!, bvh.nodes[c * 8 + 5]!, bvh.nodes[c * 8 + 6]!);
            }
            const got = [0, 1, 2, 4, 5, 6].map((k) => bvh.nodes[i * 8 + k]!);
            expect(got, `node ${i}`).toEqual(want.map(Math.fround));
        }
    };
    const moved = (triangles: BvhTriangle[], d: (i: number) => [number, number, number]) =>
        triangles.map((t, i) => {
            const [dx, dy, dz] = d(i);
            const m = (v: float3) => new float3(Math.fround(v.x + dx), Math.fround(v.y + dy), Math.fround(v.z + dz));
            return { ...t, v0: m(t.v0), v1: m(t.v1), v2: m(t.v2) };
        });

    it("keeps the topology and makes the bounds tight again after motion", () => {
        const triangles = makeTriangles(1000, 42);
        const bvh = buildBvh(triangles);
        const topology = new Uint32Array(bvh.nodes.buffer, bvh.nodes.byteOffset, bvh.nodes.length).filter((_v, k) => k % 8 === 3 || k % 8 === 7);
        const next = moved(triangles, (i) => [0.05 * Math.sin(i), 0.05 * Math.cos(i), 0.02]);
        const refit = refitBvh(bvh, next);
        expect(refit).toBe(bvh);
        expect(new Uint32Array(refit.nodes.buffer, refit.nodes.byteOffset, refit.nodes.length).filter((_v, k) => k % 8 === 3 || k % 8 === 7)).toEqual(topology);
        checkTight(refit, next);
        // Triangle data follows the moved vertices in the built order.
        const t = next[refit.order[5]!]!;
        expect(Array.from(refit.tris.subarray(5 * 12, 5 * 12 + 3))).toEqual([t.v0.x, t.v0.y, t.v0.z]);
    });

    it("rebuilds when the refit tree degrades or the triangle count changes", () => {
        const triangles = makeTriangles(1000, 7);
        const bvh = buildBvh(triangles);
        // Scatter every triangle far apart: the old grouping no longer fits.
        const scattered = moved(triangles, (i) => [((i * 7919) % 1000) - 500, ((i * 104729) % 1000) - 500, 0]);
        const rebuilt = refitBvh(bvh, scattered);
        expect(rebuilt).not.toBe(bvh);
        expect(bytes(rebuilt.nodes)).toEqual(bytes(buildBvh(scattered).nodes));
        expect(refitBvh(bvh, triangles.slice(1))).not.toBe(bvh);
    });
});

/** Closest hit along +z from (x, y, -100) by walking the BVH as the shaders do (Moller-Trumbore on the packed tris). */
function traceZ(bvh: BvhBuildResult, x: number, y: number): { t: number; prim: number } {
    const u = new Uint32Array(bvh.nodes.buffer, bvh.nodes.byteOffset, bvh.nodes.length);
    const tu = new Uint32Array(bvh.tris.buffer, bvh.tris.byteOffset, bvh.tris.length);
    let best = { t: Infinity, prim: -1 };
    const stack = [0];
    while (stack.length) {
        const n = stack.pop()!;
        const o = n * 8;
        if (x < bvh.nodes[o]! || x > bvh.nodes[o + 4]! || y < bvh.nodes[o + 1]! || y > bvh.nodes[o + 5]!) continue;
        const count = u[o + 7]!;
        if (count === 0) {
            stack.push(u[o + 3]!, n + 1);
            continue;
        }
        for (let k = u[o + 3]!; k < u[o + 3]! + count; k++) {
            const T = bvh.tris.subarray(k * 12, k * 12 + 12);
            const v0 = [T[0]!, T[1]!, T[2]!];
            const e1 = [T[4]! - v0[0]!, T[5]! - v0[1]!, T[6]! - v0[2]!];
            const e2 = [T[8]! - v0[0]!, T[9]! - v0[1]!, T[10]! - v0[2]!];
            const d = [0, 0, 1];
            const p = [d[1]! * e2[2]! - d[2]! * e2[1]!, d[2]! * e2[0]! - d[0]! * e2[2]!, d[0]! * e2[1]! - d[1]! * e2[0]!];
            const det = e1[0]! * p[0]! + e1[1]! * p[1]! + e1[2]! * p[2]!;
            if (Math.abs(det) < 1e-12) continue;
            const s0 = [x - v0[0]!, y - v0[1]!, -100 - v0[2]!];
            const uu = (s0[0]! * p[0]! + s0[1]! * p[1]! + s0[2]! * p[2]!) / det;
            const q = [s0[1]! * e1[2]! - s0[2]! * e1[1]!, s0[2]! * e1[0]! - s0[0]! * e1[2]!, s0[0]! * e1[1]! - s0[1]! * e1[0]!];
            const vv = (d[0]! * q[0]! + d[1]! * q[1]! + d[2]! * q[2]!) / det;
            const t = (e2[0]! * q[0]! + e2[1]! * q[1]! + e2[2]! * q[2]!) / det;
            if (uu >= 0 && vv >= 0 && uu + vv <= 1 && t > 0 && t < best.t) best = { t, prim: tu[k * 12 + 7]! };
        }
    }
    return best;
}

describe("stitchBvhs", () => {
    it("finds the same closest hits as one BVH over all triangles, also after refitting the dynamic part", () => {
        const all = makeTriangles(3000, 77).map((t, i) => ({ ...t, primitiveIndex: i }));
        const [stat, dyn] = [all.slice(0, 2000), all.slice(2000)];
        const a = buildBvh(stat);
        let b = buildBvh(dyn);
        const st = stitchBvhs(a, b);
        const check = (tris: BvhTriangle[]) => {
            const one = buildBvh(tris);
            for (let i = 0; i < 400; i++) {
                const [x, y] = [((i * 37) % 97) / 9.7 - 5, ((i * 53) % 89) / 8.9 - 5];
                expect(traceZ(st, x, y).prim).toBe(traceZ(one, x, y).prim);
            }
        };
        check(all);
        // Move the dynamic triangles and refit only them.
        const moved = dyn.map((t) => ({ ...t, v0: new float3(t.v0.x + 0.3, t.v0.y, t.v0.z), v1: new float3(t.v1.x + 0.3, t.v1.y, t.v1.z), v2: new float3(t.v2.x + 0.3, t.v2.y, t.v2.z) }));
        const refit = refitBvh(b, moved);
        expect(refit).toBe(b);
        b = refit;
        refreshStitchedBvh(st, a, b);
        check([...stat, ...moved]);
    });
});

describe("refitBvhIndexed", () => {
    it("matches refitBvh byte for byte", () => {
        const tris = makeTriangles(2000, 5);
        const verts = new Float64Array(tris.length * 9);
        const triVerts = Uint32Array.from({ length: tris.length * 3 }, (_v, i) => i);
        const moved = tris.map((t, i) => {
            const m = (v: float3) => new float3(v.x + Math.sin(i) * 0.1, v.y * 1.01, v.z - 0.2);
            const r = { ...t, v0: m(t.v0), v1: m(t.v1), v2: m(t.v2) };
            [r.v0, r.v1, r.v2].forEach((v, j) => verts.set([v.x, v.y, v.z], (i * 3 + j) * 3));
            return r;
        });
        const a = refitBvh(buildBvh(tris), moved);
        const b = refitBvhIndexed(buildBvh(tris), verts, triVerts)!;
        expect(bytes(b.nodes)).toEqual(bytes(a.nodes));
        expect(bytes(b.tris)).toEqual(bytes(a.tris));
    });
});

describe("PackedBvhTriangleWriter", () => {
    it("builds byte-identical trees to BvhTriangle objects, serial and parallel", async () => {
        const tris = makeTriangles(20000, 11).map((t, i) => ({ ...t, flags: i % 2 }));
        const w = new PackedBvhTriangleWriter(tris.length);
        for (const t of tris) w.add(t.v0.x, t.v0.y, t.v0.z, t.v1.x, t.v1.y, t.v1.z, t.v2.x, t.v2.y, t.v2.z, t.instanceIndex, t.primitiveIndex, t.flags);
        const a = buildBvh(tris);
        const b = buildBvh(w.result);
        expect(bytes(b.nodes)).toEqual(bytes(a.nodes));
        expect(bytes(b.tris)).toEqual(bytes(a.tris));
        const run = async (input: Parameters<typeof buildBvhSubtree>[0]) => buildBvhSubtree(input);
        const c = await buildBvhParallel(w.result, run);
        expect(bytes(c.nodes)).toEqual(bytes(a.nodes));
        expect(bytes(c.tris)).toEqual(bytes(a.tris));
    }, 60000);
});

describe("buildBvhParallel with offloaded top levels", () => {
    it("is byte-identical to the serial build", async () => {
        for (const [count, quantize] of [[20000, 0], [5000, 8]] as const) {
            const tris = makeTriangles(count, 3 + count, quantize);
            const serial = buildBvh(tris);
            const run = async (input: Parameters<typeof buildBvhSubtree>[0]) => buildBvhSubtree(input);
            const runTop = async (input: Parameters<typeof splitTopLevels>[0], depth: number) => splitTopLevels(input, depth);
            for (const depth of [2, 3, 4, 6]) {
                const par = await buildBvhParallel(tris, run, depth, runTop, async (keys) => stableSortKeys(keys));
                expect(bytes(par.nodes), `nodes, ${count} tris, depth ${depth}`).toEqual(bytes(serial.nodes));
                expect(bytes(par.tris), `tris, ${count} tris, depth ${depth}`).toEqual(bytes(serial.tris));
            }
        }
    }, 60000);
});
