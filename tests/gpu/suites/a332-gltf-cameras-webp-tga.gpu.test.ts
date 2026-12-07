/**
 * GPU tests for A332 (G81 + G82):
 *  1. GltfImporter loads a glTF with two cameras (orthographic + perspective),
 *     an EXT_texture_webp lossless WebP texture, and a TGA texture.
 *  2. Both GBufferRaster (ortho projMat) and GBufferRT (ortho Camera.slang rays)
 *     render the two equal-sized quads at different depths (z=0 vs z=-2) at the
 *     exact same screen height under the orthographic camera, with accurate WebP
 *     green and TGA red shading, while switching to the perspective camera makes
 *     the nearer quad visibly taller than the farther quad.
 */
import { GltfImporter, RenderGraph, createPass } from "@web-falcor/falcor";
import { applyItemCamera, applyPerspectiveFovY } from "../../../v2r/item-camera.js";
import { gpuTest, expectEq, expectClose } from "../harness/registry.js";
import { buildGraph } from "./fx-helpers.js";
import { principledEnergy } from "./principled-energy-ref.js";
import { readOutput } from "./gltf-finite-read.js";

const kSize = 64;
const kRoughness = 0.8;
// GBuffer.diffuseOpacity reports diffuse reflection albedo under the dielectric specular layer.
// The fixture samples are close to normal incidence, with glTF's default dielectric F0 of 0.04.
const kPrimaryDiffuseAlbedo = principledEnergy(0, [1, 1, 1], [0.04, 0.04, 0.04], kRoughness, 1).diffuseWeight;

function toBase64(bytes: Uint8Array): string {
    let s = "";
    for (let i = 0; i < bytes.length; i++) s += String.fromCharCode(bytes[i]!);
    return btoa(s);
}

/** Encodes a minimal 1x1 lossless VP8L WebP image with solid RGBA color (RFC 9649). */
function make1x1LosslessWebp(r: number, g: number, b: number, a = 255): Uint8Array {
    const bits: number[] = [];
    const push = (val: number, n: number) => {
        for (let i = 0; i < n; i++) bits.push((val >> i) & 1);
    };
    push(0, 1); // no transforms
    push(0, 1); // no color cache
    push(0, 1); // no meta huffman
    // 4 single-symbol 8-bit Huffman trees: G, R, B, A
    for (const sym of [g, r, b, a]) {
        push(1, 1); // simple code
        push(0, 1); // 1 symbol
        push(1, 1); // 8-bit symbol
        push(sym, 8);
    }
    // Distance tree: single-symbol 1-bit symbol 0
    push(1, 1);
    push(0, 1);
    push(0, 1);
    push(0, 1);

    while (bits.length % 8 !== 0) bits.push(0);
    const bitBytes = new Uint8Array(bits.length / 8);
    for (let i = 0; i < bitBytes.length; i++) {
        let byte = 0;
        for (let j = 0; j < 8; j++) byte |= bits[i * 8 + j]! << j;
        bitBytes[i] = byte;
    }

    const vp8lLen = 5 + bitBytes.length;
    const paddedVp8lLen = vp8lLen + (vp8lLen % 2);
    const totalLen = 12 + 8 + paddedVp8lLen;
    const out = new Uint8Array(totalLen);
    const dv = new DataView(out.buffer);
    out.set([0x52, 0x49, 0x46, 0x46], 0); // RIFF
    dv.setUint32(4, totalLen - 8, true);
    out.set([0x57, 0x45, 0x42, 0x50], 8); // WEBP
    out.set([0x56, 0x50, 0x38, 0x4c], 12); // VP8L
    dv.setUint32(16, vp8lLen, true);
    out[20] = 0x2f; // VP8L signature
    dv.setUint32(21, 0x10000000, true); // 1x1, alpha_is_used=1, version=0
    out.set(bitBytes, 25);
    return out;
}

/** Encodes a minimal 1x1 uncompressed 32-bit BGRA TGA image with TGA 2.0 footer. */
function make1x1Tga(r: number, g: number, b: number, a = 255): Uint8Array {
    const out = new Uint8Array(18 + 4 + 26);
    out[2] = 2; // uncompressed true-color
    out[12] = 1; // width = 1
    out[14] = 1; // height = 1
    out[16] = 32; // 32 bpp
    out[17] = 0x20 | 8; // top-left origin, 8 alpha bits
    out[18] = b;
    out[19] = g;
    out[20] = r;
    out[21] = a;
    const sig = "TRUEVISION-XFILE.\0";
    for (let i = 0; i < sig.length; i++) out[18 + 4 + 8 + i] = sig.charCodeAt(i);
    return out;
}

function makeQuadBytes(x0: number, x1: number, y0: number, y1: number, z: number): Uint8Array {
    const pos = new Float32Array([x0, y0, z, x1, y0, z, x1, y1, z, x0, y1, z]);
    const norm = new Float32Array([0, 0, 1, 0, 0, 1, 0, 0, 1, 0, 0, 1]);
    const uv = new Float32Array([0, 0, 1, 0, 1, 1, 0, 1]);
    const idx = new Uint16Array([0, 1, 2, 0, 2, 3]);
    const bin = new Uint8Array(pos.byteLength + norm.byteLength + uv.byteLength + idx.byteLength);
    let o = 0;
    bin.set(new Uint8Array(pos.buffer), o); o += pos.byteLength;
    bin.set(new Uint8Array(norm.buffer), o); o += norm.byteLength;
    bin.set(new Uint8Array(uv.buffer), o); o += uv.byteLength;
    bin.set(new Uint8Array(idx.buffer), o);
    return bin;
}

/** Builds a glTF 2.0 scene with 2 cameras (OrthoMain + PerspAlt), WebP left quad (z=0), and TGA right quad (z=-2). */
function makeA332TestGltf(): Uint8Array {
    const qLeft = makeQuadBytes(-1.5, -0.3, -0.8, 0.8, 0.0);
    const qRight = makeQuadBytes(0.3, 1.5, -0.8, 0.8, -2.0);
    const stride = qLeft.byteLength;
    const bin = new Uint8Array(stride * 2);
    bin.set(qLeft, 0);
    bin.set(qRight, stride);

    const webpBytes = make1x1LosslessWebp(0, 255, 0, 255); // pure green
    const tgaBytes = make1x1Tga(255, 0, 0, 255); // pure red

    const gltf = {
        asset: { version: "2.0" },
        extensionsUsed: ["EXT_texture_webp"],
        extensionsRequired: ["EXT_texture_webp"],
        scene: 0,
        scenes: [{ nodes: [0, 1, 2, 3] }],
        nodes: [
            { name: "OrthoCamNode", camera: 0, translation: [0, 0, 5] },
            { name: "PerspCamNode", camera: 1, translation: [0, 0, 5] },
            { name: "WebpQuad", mesh: 0 },
            { name: "TgaQuad", mesh: 1 },
        ],
        cameras: [
            { name: "OrthoMain", type: "orthographic", orthographic: { xmag: 2.0, ymag: 2.0, znear: 0.1, zfar: 50 } },
            { name: "PerspAlt", type: "perspective", perspective: { yfov: Math.PI / 3, aspectRatio: 1.0, znear: 0.1, zfar: 50 } },
        ],
        images: [
            { name: "green.webp", uri: `data:image/webp;base64,${toBase64(webpBytes)}`, mimeType: "image/webp" },
            { name: "red.tga", uri: `data:image/x-tga;base64,${toBase64(tgaBytes)}`, mimeType: "image/x-tga" },
        ],
        textures: [
            { extensions: { EXT_texture_webp: { source: 0 } } },
            { source: 1 },
        ],
        materials: [
            { name: "MatWebP", pbrMetallicRoughness: { baseColorTexture: { index: 0 }, metallicFactor: 0, roughnessFactor: kRoughness } },
            { name: "MatTGA", pbrMetallicRoughness: { baseColorTexture: { index: 1 }, metallicFactor: 0, roughnessFactor: kRoughness } },
        ],
        meshes: [
            { primitives: [{ attributes: { POSITION: 0, NORMAL: 1, TEXCOORD_0: 2 }, indices: 3, material: 0 }] },
            { primitives: [{ attributes: { POSITION: 4, NORMAL: 5, TEXCOORD_0: 6 }, indices: 7, material: 1 }] },
        ],
        buffers: [{ uri: `data:application/octet-stream;base64,${toBase64(bin)}`, byteLength: bin.byteLength }],
        bufferViews: [
            { buffer: 0, byteOffset: 0, byteLength: 48 },
            { buffer: 0, byteOffset: 48, byteLength: 48 },
            { buffer: 0, byteOffset: 96, byteLength: 32 },
            { buffer: 0, byteOffset: 128, byteLength: 12 },
            { buffer: 0, byteOffset: stride + 0, byteLength: 48 },
            { buffer: 0, byteOffset: stride + 48, byteLength: 48 },
            { buffer: 0, byteOffset: stride + 96, byteLength: 32 },
            { buffer: 0, byteOffset: stride + 128, byteLength: 12 },
        ],
        accessors: [
            { bufferView: 0, componentType: 5126, count: 4, type: "VEC3", min: [-1.5, -0.8, 0], max: [-0.3, 0.8, 0] },
            { bufferView: 1, componentType: 5126, count: 4, type: "VEC3" },
            { bufferView: 2, componentType: 5126, count: 4, type: "VEC2" },
            { bufferView: 3, componentType: 5123, count: 6, type: "SCALAR" },
            { bufferView: 4, componentType: 5126, count: 4, type: "VEC3", min: [0.3, -0.8, -2], max: [1.5, 0.8, -2] },
            { bufferView: 5, componentType: 5126, count: 4, type: "VEC3" },
            { bufferView: 6, componentType: 5126, count: 4, type: "VEC2" },
            { bufferView: 7, componentType: 5123, count: 6, type: "SCALAR" },
        ],
    };
    return new TextEncoder().encode(JSON.stringify(gltf));
}

function countCoveredRows(rgba: Float32Array, colX: number, channel: number): number {
    let count = 0;
    for (let y = 0; y < kSize; y++) {
        if (rgba[(y * kSize + colX) * 4 + channel]! > 0.5) count++;
    }
    return count;
}

gpuTest("A332GltfCamerasWebpTga.gltfWebpTgaAndOrthoCamerasRenderOnGpu", async ({ device }) => {
    const scene = await GltfImporter.importFromBytes(device, makeA332TestGltf());
    const cameras = scene.getCameras();
    expectEq(cameras.length, 2, "glTF imports both cameras");
    expectEq(cameras[0]!.name, "OrthoMain", "camera 0 name");
    expectEq(cameras[0]!.isOrthographic(), true, "camera 0 is orthographic");
    expectEq(cameras[1]!.name, "PerspAlt", "camera 1 name");
    expectEq(cameras[1]!.isOrthographic(), false, "camera 1 is perspective");

    // 1. Rasterized orthographic view (camera 0): both quads have identical height despite z=0 vs z=-2.
    const rasterGraph = buildGraph(device, scene, [], [], ["G.diffuseOpacity"], kSize, kSize);
    rasterGraph.execute(device.renderContext);
    const orthoRaster = await readOutput(device, rasterGraph, "G.diffuseOpacity");

    const leftCol = 18; // x = -0.9 in [-2, 2] -> u = 0.275 -> px ~18
    const rightCol = 46; // x = +0.9 in [-2, 2] -> u = 0.725 -> px ~46
    const leftCenter = (32 * kSize + leftCol) * 4;
    const rightCenter = (32 * kSize + rightCol) * 4;

    expectClose(orthoRaster[leftCenter]!, 0.0, 0.02, "EXT_texture_webp green R=0 (raster)");
    expectClose(orthoRaster[leftCenter + 1]!, kPrimaryDiffuseAlbedo, 0.002, "EXT_texture_webp green diffuse albedo (raster)");
    expectClose(orthoRaster[leftCenter + 2]!, 0.0, 0.02, "EXT_texture_webp green B=0 (raster)");

    expectClose(orthoRaster[rightCenter]!, kPrimaryDiffuseAlbedo, 0.002, "TGA red diffuse albedo (raster)");
    expectClose(orthoRaster[rightCenter + 1]!, 0.0, 0.02, "TGA red G=0 (raster)");
    expectClose(orthoRaster[rightCenter + 2]!, 0.0, 0.02, "TGA red B=0 (raster)");

    const orthoLeftH = countCoveredRows(orthoRaster, leftCol, 1);
    const orthoRightH = countCoveredRows(orthoRaster, rightCol, 0);
    expectEq(orthoLeftH >= 24, true, `ortho left quad covered rows (${orthoLeftH}) >= 24`);
    expectEq(Math.abs(orthoLeftH - orthoRightH) <= 1, true, `ortho quads equal height despite z=0 vs z=-2 (${orthoLeftH} vs ${orthoRightH})`);

    // 2. Ray-traced orthographic view (GBufferRT via Camera.slang override): must match rasterized ortho.
    const rtGraph = new RenderGraph(device, "A332OrthoRT");
    rtGraph.onResize(kSize, kSize);
    rtGraph.addPass(createPass(device, "GBufferRT", { samplePattern: "Center" }), "GBufferRT");
    rtGraph.markOutput("GBufferRT.diffuseOpacity");
    rtGraph.setScene(scene);
    rtGraph.execute(device.renderContext);
    const orthoRt = await readOutput(device, rtGraph, "GBufferRT.diffuseOpacity");

    expectClose(orthoRt[leftCenter + 1]!, kPrimaryDiffuseAlbedo, 0.002, "EXT_texture_webp green diffuse albedo (GBufferRT)");
    expectClose(orthoRt[rightCenter]!, kPrimaryDiffuseAlbedo, 0.002, "TGA red diffuse albedo (GBufferRT)");
    const rtLeftH = countCoveredRows(orthoRt, leftCol, 1);
    const rtRightH = countCoveredRows(orthoRt, rightCol, 0);
    expectEq(Math.abs(rtLeftH - rtRightH) <= 1, true, `RT ortho quads equal height (${rtLeftH} vs ${rtRightH})`);
    expectEq(Math.abs(rtLeftH - orthoLeftH) <= 1, true, `RT ortho height matches raster (${rtLeftH} vs ${orthoLeftH})`);

    // 2b. Nonzero asymmetric jitter: GBufferRaster and GBufferRT must agree on the shifted ortho edges in X and Y.
    scene.camera.setJitter(0.075, -0.055);
    rasterGraph.execute(device.renderContext);
    const jitterRaster = await readOutput(device, rasterGraph, "G.diffuseOpacity");
    rtGraph.execute(device.renderContext);
    const jitterRt = await readOutput(device, rtGraph, "GBufferRT.diffuseOpacity");
    let jitterMismatch = 0;
    for (let i = 0; i < kSize * kSize; i++) {
        const rG = jitterRaster[i * 4 + 1]! > 0.5 ? 1 : 0;
        const tG = jitterRt[i * 4 + 1]! > 0.5 ? 1 : 0;
        const rR = jitterRaster[i * 4]! > 0.5 ? 1 : 0;
        const tR = jitterRt[i * 4]! > 0.5 ? 1 : 0;
        if (rG !== tG || rR !== tR) jitterMismatch++;
    }
    expectEq(jitterMismatch <= 4, true, `asymmetric jitter ortho raster vs RT mismatch (${jitterMismatch} px) <= 4`);
    scene.camera.setJitter(0, 0);

    // 3. Switch to camera 1 (PerspAlt): nearer left quad (z=0) must be taller than farther right quad (z=-2).
    scene.selectCamera(1);
    rasterGraph.execute(device.renderContext);
    const perspRaster = await readOutput(device, rasterGraph, "G.diffuseOpacity");
    const perspLeftH = countCoveredRows(perspRaster, 22, 1);
    const perspRightH = countCoveredRows(perspRaster, 40, 0);
    expectEq(perspLeftH > perspRightH + 2, true, `perspective nearer quad (${perspLeftH}) taller than farther quad (${perspRightH})`);
});

gpuTest("A392Camera.explicitFovOverridesImportedOrthographicProjection", async ({ device }) => {
    const scene = await GltfImporter.importFromBytes(device, makeA332TestGltf());
    const camera = scene.camera;
    expectEq(camera.isOrthographic(), true, "using the imported camera directly preserves orthographic mode");
    expectClose(camera.getData().projMat.get(3, 3), 1, 1e-6, "imported projection keeps constant clip w");

    const graph = buildGraph(device, scene, [], [], ["G.diffuseOpacity"], kSize, kSize);
    graph.execute(device.renderContext);
    const ortho = await readOutput(device, graph, "G.diffuseOpacity");
    const orthoNear = countCoveredRows(ortho, 18, 1);
    const orthoFar = countCoveredRows(ortho, 46, 0);
    expectEq(orthoNear >= 24 && Math.abs(orthoNear - orthoFar) <= 1, true,
        "imported ortho preserves equal raster heights at different depths");

    applyPerspectiveFovY(camera, Math.PI / 3);
    expectEq(camera.isOrthographic(), false, "explicit vertical FOV selects perspective");
    expectClose(camera.getData().projMat.get(3, 3), 0, 1e-6, "explicit FOV uses perspective clip w");
    expectClose(camera.getFovY(), Math.PI / 3, 1e-6, "explicit vertical FOV is retained");
    graph.execute(device.renderContext);
    const perspective = await readOutput(device, graph, "G.diffuseOpacity");
    const perspectiveNear = countCoveredRows(perspective, 22, 1);
    const perspectiveFar = countCoveredRows(perspective, 40, 0);
    expectEq(perspectiveFar > 0 && perspectiveNear > perspectiveFar + 2, true,
        "explicit perspective makes the nearer quad taller");
    console.info(`A392 raster heights: ortho ${orthoNear}/${orthoFar}, perspective ${perspectiveNear}/${perspectiveFar}`);

    camera.setOrthographic(2, 2);
    applyItemCamera(camera, { origin: [0, 0, 5], target: [0, 0, 0], fov: 90 }, 2);
    expectEq(camera.isOrthographic(), false, "explicit horizontal item FOV selects perspective");
    expectClose(camera.getFovY(), 2 * Math.atan(0.5), 1e-6, "horizontal FOV converts using the item aspect");
});
