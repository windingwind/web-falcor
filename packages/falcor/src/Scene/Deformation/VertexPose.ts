/** World-space samples of a fixed-topology triangle mesh, indexed in source vertex order. */
import { cross, dot3, float3, float4, normalize3, sub3 } from "../../Utils/Math/Vector.js";
import { decodeNormal2x16Host } from "../../Rendering/Lights/LightBVHTypes.js";
import type { StaticVertex } from "../SceneData.js";

export interface VertexPose {
    readonly mesh: number;
    readonly current: Float32Array;
    readonly previous: Float32Array;
    /** Optional packed world-space shading normals, one per vertex. */
    readonly normalOct?: Uint32Array;
}

export function unpackPositions(data: Float32Array, vertexCount: number): { position: float3 }[] {
    if (data.length !== vertexCount * 3 || !data.every(Number.isFinite)) {
        throw new Error("A mesh pose needs one finite xyz position per vertex.");
    }
    return Array.from({ length: vertexCount }, (_, i) => ({
        position: new float3(data[3 * i]!, data[3 * i + 1]!, data[3 * i + 2]!),
    }));
}

/** Smooth area-weighted normals, with the bind-pose normal as fallback for collapsed faces. */
export function poseVertices(
    base: readonly StaticVertex[],
    indices: Uint32Array,
    positions: readonly { position: float3 }[],
    normalOct?: Uint32Array,
): StaticVertex[] {
    if (normalOct && normalOct.length !== base.length)
        throw new Error("A mesh pose needs one packed normal per vertex.");
    const sums = normalOct ? undefined : accumulateFaceNormals(base.length, indices, positions);
    return base.map((v, i) => {
        const xyz = sums ? new float3(sums[3 * i]!, sums[3 * i + 1]!, sums[3 * i + 2]!) : undefined;
        const normal = normalOct
            ? new float3(...decodeNormal2x16Host(normalOct[i]!))
            : xyz && dot3(xyz, xyz) > 1e-24
              ? normalize3(xyz)
              : v.normal;
        const t = new float3(v.tangent.x, v.tangent.y, v.tangent.z);
        const d = dot3(t, normal);
        const projected = new float3(t.x - d * normal.x, t.y - d * normal.y, t.z - d * normal.z);
        const reference = Math.abs(normal.y) < 0.9 ? new float3(0, 1, 0) : new float3(1, 0, 0);
        const tangent = normalize3(dot3(projected, projected) > 1e-12 ? projected : cross(reference, normal));
        return {
            position: positions[i]!.position,
            normal,
            tangent: new float4(tangent.x, tangent.y, tangent.z, v.tangent.w),
            texCrd: v.texCrd,
        };
    });
}

function accumulateFaceNormals(count: number, indices: Uint32Array, positions: readonly { position: float3 }[]) {
    const sums = new Float64Array(count * 3);
    for (let i = 0; i < indices.length; i += 3) {
        const a = indices[i]!,
            b = indices[i + 1]!,
            c = indices[i + 2]!;
        const v = positions[a]!.position;
        const n = cross(sub3(positions[b]!.position, v), sub3(positions[c]!.position, v));
        for (const vertex of [a, b, c]) {
            const offset = 3 * vertex;
            sums[offset] = sums[offset]! + n.x;
            sums[offset + 1] = sums[offset + 1]! + n.y;
            sums[offset + 2] = sums[offset + 2]! + n.z;
        }
    }
    return sums;
}
