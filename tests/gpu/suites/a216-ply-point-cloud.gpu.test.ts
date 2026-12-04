/**
 * GPU tests for A216 Fix 3:
 *  1. Mid-tone sRGB colored point-cloud .ply (180, 100, 50) verifies genuine sRGB->linear decoding on GPU.
 *  2. Normal-less point-cloud .ply viewed along the +X axis renders isotropic octahedra (never vanishes edge-on, B2).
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

function srgbToLinear(u8: number): number {
    const c = u8 / 255;
    return c <= 0.04045 ? c / 12.92 : Math.pow((c + 0.055) / 1.055, 2.4);
}

function makeNormalLessMidTonePly(): Uint8Array {
    const header = new TextEncoder().encode(
        [
            "ply",
            "format binary_little_endian 1.0",
            "element vertex 1",
            "property float x",
            "property float y",
            "property float z",
            "property uchar red",
            "property uchar green",
            "property uchar blue",
            "end_header",
        ].join("\n") + "\n",
    );
    const payload = new ArrayBuffer(12 + 3);
    const dv = new DataView(payload);
    dv.setFloat32(0, 0, true);
    dv.setFloat32(4, 0, true);
    dv.setFloat32(8, 0, true);
    // Mid-tone sRGB (180, 100, 50) — clearly distinct from linear (0.706, 0.392, 0.196) vs sRGB-decoded (0.456, 0.127, 0.032)
    dv.setUint8(12, 180);
    dv.setUint8(13, 100);
    dv.setUint8(14, 50);

    const bytes = new Uint8Array(header.length + payload.byteLength);
    bytes.set(header, 0);
    bytes.set(new Uint8Array(payload), header.length);
    return bytes;
}

gpuTest("A216PlyPointCloud.normalLessMidToneColorVisibleFromSideAndSrgbDecoded", async ({ device }) => {
    const manager = new TextureManager();
    const parsed = await PlyImporter.parseToDescs(makeNormalLessMidTonePly(), "midtone.ply", manager, { pointRadius: 0.7 });
    expectEq(parsed.meshes.length, 1, "single point-cloud mesh");
    expectEq(parsed.importNotes.plyPointRadius, 0.7, "explicit pointRadius recorded");

    const scene = new Scene(
        device,
        parsed.meshes,
        parsed.materials,
        [{ type: LightType.Directional, dirW: new float3(-1, 0, 0), intensity: new float3(1, 1, 1) }],
        manager,
    );
    // View along the +X axis (edge-on to +Z) — proves normal-less octahedron never vanishes edge-on (B2)
    scene.camera.setPosition(new float3(2.5, 0, 0));
    scene.camera.setTarget(new float3(0, 0, 0));
    scene.camera.setUpVector(new float3(0, 1, 0));
    scene.camera.setAspectRatio(1);

    const graph = buildGraph(device, scene, [], [], ["G.diffuseOpacity"], kSize, kSize);
    graph.execute(device.renderContext);
    const diff = await readOutput(device, graph, "G.diffuseOpacity");

    const c = (32 * kSize + 32) * 4;
    expectClose(diff[c]!, srgbToLinear(180), 0.015, "mid-tone sRGB R=180 -> linear ~0.456");
    expectClose(diff[c + 1]!, srgbToLinear(100), 0.015, "mid-tone sRGB G=100 -> linear ~0.127");
    expectClose(diff[c + 2]!, srgbToLinear(50), 0.015, "mid-tone sRGB B=50 -> linear ~0.032");
});
