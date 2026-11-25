import { Buffer, float2, float3, float4, float4x4, packStaticVertices, ResourceBindFlags } from "@web-falcor/falcor";
import { GpuBvhRefit } from "../../../packages/falcor/src/Scene/SoftwareRT/GpuBvhRefit.js";
import { expectEq, gpuTest } from "../harness/registry.js";

const kStorage = ResourceBindFlags.ShaderResource | ResourceBindFlags.UnorderedAccess;

gpuTest("GpuBvhRefit.updatesTriangleAndRootAfterGpuRefits", async ({ device }) => {
    const vertices = Array.from({ length: 18 }, (_, i) => ({
        position: new float3(Math.floor(i / 3) + (i % 3 === 1 ? 0.25 : 0), i % 3 === 2 ? 1 : 0, 0),
        normal: new float3(0, 0, 1),
        tangent: new float4(1, 0, 0, 1),
        texCrd: new float2(0, 0),
    }));
    const indices = Uint32Array.from(vertices.map((_, i) => i));
    const tree = new Buffer(device, { size: 4096, bindFlags: kStorage });
    const vertexBuffer = new Buffer(device, { size: vertices.length * 48, bindFlags: kStorage });
    const matrices = new Buffer(device, { size: 64, bindFlags: kStorage });
    const refit = new GpuBvhRefit(device, tree, [{ vertices, indices, materialID: 0 }]);
    try {
        matrices.setBlob(float4x4.identity().toArray());
        vertexBuffer.setBlob(packStaticVertices(vertices));
        refit.refit(vertexBuffer, matrices);
        const base = await device.renderContext.readBuffer(tree);
        const changed = vertices.map((v) => ({
            ...v,
            position: new float3(v.position.x + 40, v.position.y - 3, v.position.z + 2),
        }));
        vertexBuffer.setBlob(packStaticVertices(changed));
        refit.refit(vertexBuffer, matrices);
        const next = new Float32Array((await device.renderContext.readBuffer(tree)).buffer);
        expectEq(next[0], 40, "root minimum tracks new triangles");
        expectEq(next[1], -3);
        expectEq(next[4], 45.25, "parent bounds reach the last leaf");
        expectEq(next[5], -2);
        expectEq(next[6], 2);
        const originalTriX = new Float32Array(base.buffer)[refit.triangleOffset * 4]!;
        expectEq(next[refit.triangleOffset * 4], originalTriX + 40);
        vertexBuffer.setBlob(packStaticVertices(vertices));
        refit.refit(vertexBuffer, matrices);
        const rewind = await device.renderContext.readBuffer(tree);
        expectEq(
            base.every((byte, index) => byte === rewind[index]),
            true,
            "every tree byte replays exactly",
        );
    } finally {
        refit.destroy();
        tree.destroy();
        vertexBuffer.destroy();
        matrices.destroy();
    }
});
