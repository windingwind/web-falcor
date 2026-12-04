/**
 * GPU test for A216 Fix 3:
 *  Faceless binary_little_endian point-cloud .ply with per-vertex RGB colors and normals
 *  imports via PlyImporter -> oriented micro-surfel quads + color atlas texture and shades
 *  with accurate per-point linear sRGB diffuse color on WebGPU.
 */
import {
    LightType,
    PlyImporter,
    Scene,
    TextureManager,
    float3,
} from "@web-falcor/falcor";
import { gpuTest, expectEq, expectClose } from "../harness/registry.js";
import { buildGraph } from "./fx-helpers.js";
import { readOutput } from "./gltf-finite-read.js";

const kSize = 64;

function makeTwoPointPly(): Uint8Array {
    const header = new TextEncoder().encode(
        [
            "ply",
            "format binary_little_endian 1.0",
            "element vertex 2",
            "property float x",
            "property float y",
            "property float z",
            "property float nx",
            "property float ny",
            "property float nz",
            "property uchar red",
            "property uchar green",
            "property uchar blue",
            "property float radius",
            "end_header",
        ].join("\n") + "\n",
    );
    const stride = 6 * 4 + 3 + 4; // 31 bytes per point
    const payload = new ArrayBuffer(2 * stride);
    const dv = new DataView(payload);
    // Point 0 (left): bright red
    let o = 0;
    dv.setFloat32(o, -0.6, true); o += 4;
    dv.setFloat32(o, 0.0, true); o += 4;
    dv.setFloat32(o, 0.0, true); o += 4;
    dv.setFloat32(o, 0.0, true); o += 4;
    dv.setFloat32(o, 0.0, true); o += 4;
    dv.setFloat32(o, 1.0, true); o += 4;
    dv.setUint8(o++, 255);
    dv.setUint8(o++, 0);
    dv.setUint8(o++, 0);
    dv.setFloat32(o, 0.45, true); o += 4;
    // Point 1 (right): bright blue
    dv.setFloat32(o, 0.6, true); o += 4;
    dv.setFloat32(o, 0.0, true); o += 4;
    dv.setFloat32(o, 0.0, true); o += 4;
    dv.setFloat32(o, 0.0, true); o += 4;
    dv.setFloat32(o, 0.0, true); o += 4;
    dv.setFloat32(o, 1.0, true); o += 4;
    dv.setUint8(o++, 0);
    dv.setUint8(o++, 0);
    dv.setUint8(o++, 255);
    dv.setFloat32(o, 0.45, true);

    const bytes = new Uint8Array(header.length + payload.byteLength);
    bytes.set(header, 0);
    bytes.set(new Uint8Array(payload), header.length);
    return bytes;
}

gpuTest("A216PlyPointCloud.coloredPointCloudRendersPerPointColorOnGpu", async ({ device }) => {
    const manager = new TextureManager();
    const parsed = await PlyImporter.parseToDescs(makeTwoPointPly(), "two_points.ply", manager);
    expectEq(parsed.meshes.length, 1, "single point-cloud mesh");
    expectEq(parsed.materials.length, 1, "single color-atlas material");

    const scene = new Scene(
        device,
        parsed.meshes,
        parsed.materials,
        [{ type: LightType.Directional, dirW: new float3(0, 0, -1), intensity: new float3(1, 1, 1) }],
        manager,
    );
    scene.camera.setPosition(new float3(0, 0, 2.5));
    scene.camera.setTarget(new float3(0, 0, 0));
    scene.camera.setAspectRatio(1);

    const graph = buildGraph(device, scene, [], [], ["G.diffuseOpacity"], kSize, kSize);
    graph.execute(device.renderContext);
    const diff = await readOutput(device, graph, "G.diffuseOpacity");

    // Sample left surfel (red) and right surfel (blue)
    const left = (32 * kSize + 18) * 4;
    const right = (32 * kSize + 46) * 4;
    expectClose(diff[left]!, 1.0, 0.02, "left point red R=1");
    expectClose(diff[left + 2]!, 0.0, 0.02, "left point red B=0");
    expectClose(diff[right]!, 0.0, 0.02, "right point blue R=0");
    expectClose(diff[right + 2]!, 1.0, 0.02, "right point blue B=1");
});
