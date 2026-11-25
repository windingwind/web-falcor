import { Buffer } from "../../Core/API/Buffer.js";
import type { Device } from "../../Core/API/Device.js";
import { ComputePass } from "../../Core/Pass/ComputePass.js";
import { buildBvh, type BvhTriangle } from "./Bvh.js";
import { float4x4, transformPoint } from "../../Utils/Math/Matrix.js";
import type { SceneMeshDesc } from "../Scene.js";

/** Levels are ordered leaves-to-root. A dispatch never reads bounds written by another lane in that dispatch. */
function makeLevels(nodes: Float32Array) {
    const bits = new Uint32Array(nodes.buffer, nodes.byteOffset, nodes.length);
    const levels: number[][] = [];
    const height = new Uint32Array(nodes.length / 8);
    for (let i = height.length - 1; i >= 0; i--) {
        const depth = bits[i * 8 + 7]! > 0 ? 0 : 1 + Math.max(height[i + 1]!, height[bits[i * 8 + 3]!]!);
        height[i] = depth;
        (levels[depth] ??= []).push(i);
    }
    return levels;
}

/** Fixed topology built from the bind pose once. Subsequent bounds and packed triangles are written on the GPU. */
export class GpuBvhRefit {
    readonly triangleOffset: number;
    readonly bindBounds: { min: [number, number, number]; max: [number, number, number] };
    private readonly triangles: Buffer;
    private readonly nodes: Buffer;
    private readonly levelCounts: number[];
    private readonly kernel: ComputePass;

    constructor(
        private readonly device: Device,
        private readonly destination: Buffer,
        meshes: readonly SceneMeshDesc[],
    ) {
        const source: BvhTriangle[] = [];
        const vertexRefs: number[] = [];
        let base = 0;
        for (const [instanceIndex, mesh] of meshes.entries()) {
            const matrix = mesh.transform ?? float4x4.identity();
            const positions = mesh.vertices.map(({ position }) => transformPoint(matrix, position));
            const m = matrix.data;
            const determinant =
                m[0]! * (m[5]! * m[10]! - m[6]! * m[9]!) -
                m[1]! * (m[4]! * m[10]! - m[6]! * m[8]!) +
                m[2]! * (m[4]! * m[9]! - m[5]! * m[8]!);
            for (let i = 0; i < mesh.indices.length; i += 3) {
                const a = mesh.indices[i]!,
                    b = mesh.indices[i + 1]!,
                    c = mesh.indices[i + 2]!;
                source.push({
                    v0: positions[a]!,
                    v1: positions[b]!,
                    v2: positions[c]!,
                    instanceIndex,
                    primitiveIndex: i / 3,
                    flags: Number(determinant < 0),
                });
                vertexRefs.push(base + a, base + b, base + c, instanceIndex);
            }
            base += mesh.vertices.length;
        }
        if (source.length === 0) throw new Error("GPU BVH refit requires triangle geometry.");
        const tree = buildBvh(source);
        this.triangleOffset = tree.nodes.length / 4;
        this.bindBounds = {
            min: [tree.nodes[0]!, tree.nodes[1]!, tree.nodes[2]!],
            max: [tree.nodes[4]!, tree.nodes[5]!, tree.nodes[6]!],
        };
        if ((tree.nodes.length + tree.tris.length) * 4 > destination.size)
            throw new Error("GPU BVH exceeds its buffer.");
        const refs = new Uint32Array(tree.order.length * 4);
        for (const [slot, original] of tree.order.entries()) {
            for (let j = 0; j < 4; j++) refs[4 * slot + j] = vertexRefs[4 * original + j]!;
        }
        const levels = makeLevels(tree.nodes);
        const schedule = Uint32Array.from(levels.flat());
        this.levelCounts = levels.map((level) => level.length);
        this.triangles = new Buffer(device, { size: refs.byteLength });
        this.triangles.setBlob(refs);
        this.nodes = new Buffer(device, { size: schedule.byteLength });
        this.nodes.setBlob(schedule);
        destination.setBlob(tree.nodes);
        destination.setBlob(tree.tris, tree.nodes.byteLength);
        this.kernel = ComputePass.create(device, { path: "WebFalcor/Scene/GpuBvhRefit.cs.slang", csEntry: "refit" });
    }

    refit(vertices: Buffer, matrices: Buffer): void {
        const root = this.kernel.getRootVar();
        root["gLevelNodes"] = this.nodes;
        root["gTriangles"] = this.triangles;
        root["gVertices"] = vertices;
        root["gMatrices"] = matrices;
        root["gTree"] = this.destination;
        const cb = root["CB"]!;
        cb["gTriangleOffset"] = this.triangleOffset;
        let first = 0;
        for (const count of this.levelCounts) {
            cb["gFirst"] = first;
            cb["gCount"] = count;
            this.kernel.execute(this.device.renderContext, count);
            first += count;
        }
    }

    destroy(): void {
        this.device.renderContext.submit();
        this.triangles.destroy();
        this.nodes.destroy();
    }
}
