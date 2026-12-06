/**
 * CPU unit tests for A332 (G81 + G82):
 *  - G81: glTF imports every camera node (perspective + orthographic) with transforms, names, and depth ranges.
 *  - G81: Camera orthographic projection matrix, invViewProj round-trip, and ray-gen basis.
 *  - G82: EXT_texture_webp signature/extension support + fallback, and TGA texture detection/decoding.
 */
import { afterEach, describe, expect, it, vi } from "vitest";
import { Camera, fovYToFocalLength } from "../src/Scene/Camera/Camera.js";
import { GltfImporter, validateGltfExtensionsRequired } from "../src/Scene/Importer/GltfImporter.js";
import {
    decodeGltfTgaPixels,
    hasTgaFooterSignature,
    hasWebpSignature,
    isTgaImage,
} from "../src/Scene/Importer/GltfTextureImage.js";
import { TextureManager } from "../src/Scene/Material/TextureManager.js";
import { deserializeScene, serializeScene, type CacheableScene } from "../src/Scene/SceneCache.js";
import { mulMatVec } from "../src/Utils/Math/Matrix.js";
import { float3, float4 } from "../src/Utils/Math/Vector.js";

const closeTo = (a: number, b: number, eps = 1e-4) => expect(Math.abs(a - b)).toBeLessThan(eps);

/** Builds a minimal single-triangle glTF JSON + base64 buffer with custom extra fields. */
function makeMinimalGltf(extra: Record<string, unknown>): Uint8Array {
    // One triangle: (0,0,0), (1,0,0), (0,1,0)
    const positions = new Float32Array([0, 0, 0, 1, 0, 0, 0, 1, 0]);
    const uvs = new Float32Array([0, 0, 1, 0, 0, 1]);
    const buf = new Uint8Array(positions.byteLength + uvs.byteLength);
    buf.set(new Uint8Array(positions.buffer), 0);
    buf.set(new Uint8Array(uvs.buffer), positions.byteLength);
    let bin = "";
    for (let i = 0; i < buf.length; i++) bin += String.fromCharCode(buf[i]!);
    const base = {
        asset: { version: "2.0" },
        scene: 0,
        scenes: [{ nodes: [0] }],
        nodes: [{ name: "Tri", mesh: 0 }],
        meshes: [{ primitives: [{ attributes: { POSITION: 0, TEXCOORD_0: 1 }, material: 0 }] }],
        materials: [{ pbrMetallicRoughness: { baseColorFactor: [1, 1, 1, 1] } }],
        buffers: [{ uri: `data:application/octet-stream;base64,${btoa(bin)}`, byteLength: buf.byteLength }],
        bufferViews: [
            { buffer: 0, byteOffset: 0, byteLength: positions.byteLength },
            { buffer: 0, byteOffset: positions.byteLength, byteLength: uvs.byteLength },
        ],
        accessors: [
            { bufferView: 0, componentType: 5126, count: 3, type: "VEC3" },
            { bufferView: 1, componentType: 5126, count: 3, type: "VEC2" },
        ],
        ...extra,
    };
    return new TextEncoder().encode(JSON.stringify(base));
}

/** Builds a valid uncompressed 2x1 32-bit BGRA TGA (top-left origin), optionally with a TGA 2.0 footer. */
function make2x1RgbaTga(pixelsRgba: number[], withFooter = false): Uint8Array {
    const header = new Uint8Array(18);
    header[2] = 2; // uncompressed true-color
    header[12] = 2; // width = 2
    header[14] = 1; // height = 1
    header[16] = 32; // 32 bpp
    header[17] = 0x20 | 8; // top-left origin + 8 alpha bits
    const body = new Uint8Array(2 * 4);
    for (let i = 0; i < 2; i++) {
        // TGA stores BGRA
        body[i * 4] = pixelsRgba[i * 4 + 2]!;
        body[i * 4 + 1] = pixelsRgba[i * 4 + 1]!;
        body[i * 4 + 2] = pixelsRgba[i * 4]!;
        body[i * 4 + 3] = pixelsRgba[i * 4 + 3]!;
    }
    const footerSize = withFooter ? 26 : 0;
    const out = new Uint8Array(18 + body.length + footerSize);
    out.set(header, 0);
    out.set(body, 18);
    if (withFooter) {
        const sig = "TRUEVISION-XFILE.\0";
        for (let i = 0; i < sig.length; i++) out[18 + body.length + 8 + i] = sig.charCodeAt(i);
    }
    return out;
}

/** Tiny 1x1 opaque red PNG (base64). */
const kRed1x1PngBase64 =
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR4nGP4z8DwHwAFAAH/iZk9HQAAAABJRU5ErkJggg==";

afterEach(() => {
    vi.unstubAllGlobals();
});

describe("A332 G81: glTF multi-camera + orthographic support", () => {
    it("imports every camera node (perspective and orthographic) with transforms, names, and depth ranges", async () => {
        const bytes = makeMinimalGltf({
            scenes: [{ nodes: [0, 1, 2, 4] }],
            nodes: [
                { name: "Tri", mesh: 0 },
                { name: "MainCamNode", camera: 0, translation: [0, 2, 5] },
                { name: "OrthoParent", translation: [10, 0, 0], children: [3] },
                { name: "OrthoChild", camera: 1, translation: [0, 3, 4] },
                { name: "AltPerspNode", camera: 0, translation: [-4, 1, 2] },
            ],
            cameras: [
                {
                    name: "HeroPersp",
                    type: "perspective",
                    perspective: { yfov: Math.PI / 3, aspectRatio: 1.5, znear: 0.25, zfar: 250 },
                },
                {
                    name: "TopOrtho",
                    type: "orthographic",
                    orthographic: { xmag: 4, ymag: 2, znear: 0.5, zfar: 100 },
                },
            ],
        });

        const parsed = await GltfImporter.parseToDescs(bytes);
        expect(parsed.cameras).toHaveLength(3);

        // Camera 0: HeroPersp at (0, 2, 5)
        const c0 = parsed.cameras![0]!;
        expect(c0.name).toBe("HeroPersp");
        expect(c0.nodeID).toBe(1);
        expect(c0.aspectRatio).toBe(1.5);
        expect(c0.pose.orthographic).toBeUndefined();
        closeTo(c0.pose.position.x, 0);
        closeTo(c0.pose.position.y, 2);
        closeTo(c0.pose.position.z, 5);
        closeTo(c0.pose.focalLength, fovYToFocalLength(Math.PI / 3, 24));
        expect(c0.pose.depthRange).toEqual([0.25, 250]);

        // Camera 1: TopOrtho under OrthoParent -> world position (10, 3, 4)
        const c1 = parsed.cameras![1]!;
        expect(c1.name).toBe("TopOrtho");
        expect(c1.nodeID).toBe(3);
        expect(c1.aspectRatio).toBe(2);
        expect(c1.pose.orthographic).toEqual({ xmag: 4, ymag: 2 });
        expect(c1.pose.depthRange).toEqual([0.5, 100]);
        closeTo(c1.pose.position.x, 10);
        closeTo(c1.pose.position.y, 3);
        closeTo(c1.pose.position.z, 4);

        // Camera 2: second node referencing cameras[0] at (-4, 1, 2)
        const c2 = parsed.cameras![2]!;
        expect(c2.name).toBe("HeroPersp");
        expect(c2.nodeID).toBe(4);
        closeTo(c2.pose.position.x, -4);
        closeTo(c2.pose.position.y, 1);
        closeTo(c2.pose.position.z, 2);

        // Backwards compatibility: first camera still exposed on camera / cameraNodeID.
        expect(parsed.cameraNodeID).toBe(1);
        expect(parsed.camera).toEqual(c0.pose);
    });

    it("Camera orthographic projection is parallel, maps depth to [0,1], and round-trips invViewProj", () => {
        const cam = new Camera("Ortho");
        cam.setPosition(new float3(0, 0, 10));
        cam.setTarget(new float3(0, 0, 0));
        cam.setDepthRange(1, 21);
        const perspKey = cam.getChangeKey();

        cam.setOrthographic(4, 2);
        expect(cam.isOrthographic()).toBe(true);
        expect(cam.getOrthographic()).toEqual({ xmag: 4, ymag: 2 });
        expect(cam.getChangeKey()).not.toBe(perspKey);

        const data = cam.getData();
        // projMat[3][3] == 1 signals orthographic mode to Camera.slang.
        closeTo(data.projMat.get(3, 3), 1);
        closeTo(data.projMat.get(3, 2), 0);

        // Two world points at different depths with the same (x, y) project to the exact same NDC (x, y).
        const nearClip = mulMatVec(data.viewProjMat, new float4(2, 1, 9, 1)); // depth = 1 = nearZ
        const farClip = mulMatVec(data.viewProjMat, new float4(2, 1, -11, 1)); // depth = 21 = farZ
        closeTo(nearClip.w, 1);
        closeTo(farClip.w, 1);
        closeTo(nearClip.x, 0.5); // 2 / xmag(4)
        closeTo(nearClip.y, 0.5); // 1 / ymag(2)
        closeTo(farClip.x, 0.5);
        closeTo(farClip.y, 0.5);
        closeTo(nearClip.z, 0);
        closeTo(farClip.z, 1);

        // invViewProj round-trip
        const mid = new float4(-1.5, 0.75, 2, 1);
        const clip = mulMatVec(data.viewProjMat, mid);
        const back = mulMatVec(data.invViewProj, clip);
        closeTo(back.x / back.w, mid.x);
        closeTo(back.y / back.w, mid.y);
        closeTo(back.z / back.w, mid.z);

        // Ray-gen basis: cameraU = right * xmag, cameraV = up * ymag, cameraW = fwd
        closeTo(data.cameraU.x, 4);
        closeTo(data.cameraV.y, 2);
        closeTo(data.cameraW.z, -1);

        // Switching back to perspective restores projMat[3][3] == 0.
        cam.setPerspective();
        expect(cam.isOrthographic()).toBe(false);
        expect(cam.getOrthographic()).toBeNull();
        closeTo(cam.getData().projMat.get(3, 3), 0);
    });

    it("orthographic raster projMat and Camera.slang ray origin cancel under nonzero asymmetric jitter", () => {
        const cam = new Camera("OrthoJitter");
        cam.setPosition(new float3(1.5, -0.5, 10));
        cam.setTarget(new float3(1.5, -0.5, 0));
        cam.setDepthRange(0.5, 50);
        cam.setOrthographic(4, 2.5);
        cam.setJitter(0.017, -0.031);

        const data = cam.getData();
        const frameW = 64;
        const frameH = 40;
        const px = 19;
        const py = 11;

        // Exact Camera.slang computeRayPinhole orthographic ray origin with applyJitter = true:
        const pCenterX = (px + 0.5) / frameW;
        const pCenterY = (py + 0.5) / frameH;
        const ndcCenterX = 2 * pCenterX - 1;
        const ndcCenterY = -2 * pCenterY + 1;

        const pJitterX = pCenterX - data.jitterX;
        const pJitterY = pCenterY + data.jitterY;
        const ndcRayX = 2 * pJitterX - 1;
        const ndcRayY = -2 * pJitterY + 1;

        const rayOrigin = new float4(
            data.posW.x + ndcRayX * data.cameraU.x + ndcRayY * data.cameraV.x + 5 * data.cameraW.x,
            data.posW.y + ndcRayX * data.cameraU.y + ndcRayY * data.cameraV.y + 5 * data.cameraW.y,
            data.posW.z + ndcRayX * data.cameraU.z + ndcRayY * data.cameraV.z + 5 * data.cameraW.z,
            1,
        );

        // Reprojecting any point on the jittered ray through jittered viewProjMat must hit exact pixel center.
        const clip = mulMatVec(data.viewProjMat, rayOrigin);
        closeTo(clip.w, 1);
        closeTo(clip.x / clip.w, ndcCenterX, 1e-5);
        closeTo(clip.y / clip.w, ndcCenterY, 1e-5);
    });

    it("SceneCache v12 round-trips multi-camera orthographic poses and rejects pre-A332 v11 snapshots", () => {
        const scene: CacheableScene = {
            meshes: [],
            materials: [],
            lights: [],
            nodes: [],
            cameras: [
                {
                    name: "HeroPersp",
                    position: [0, 2, 5],
                    target: [0, 2, 4],
                    up: [0, 1, 0],
                    focalLength: 21,
                    focalDistance: 10000,
                    apertureRadius: 0,
                    depthRange: [0.1, 1000],
                    aspectRatio: 1.5,
                },
                {
                    name: "TopOrtho",
                    position: [10, 3, 4],
                    target: [10, 3, 3],
                    up: [0, 1, 0],
                    focalLength: 28.97,
                    focalDistance: 10000,
                    apertureRadius: 0,
                    depthRange: [0.5, 100],
                    aspectRatio: 2,
                    orthographic: [4, 2],
                },
            ],
            selectedCamera: 0,
            animatedCamera: 0,
            textures: [],
            curves: [],
            animations: [],
            weightTracks: [],
            sdfGrids: { recipes: [], instances: [] },
            gridVolumes: [],
        };

        const bytes = serializeScene(scene);
        const reopened = deserializeScene(bytes);
        expect(reopened.cameras).toHaveLength(2);
        expect(reopened.cameras[0]?.name).toBe("HeroPersp");
        expect(reopened.cameras[0]?.orthographic).toBeUndefined();
        expect(reopened.cameras[1]?.name).toBe("TopOrtho");
        expect(reopened.cameras[1]?.orthographic).toEqual([4, 2]);

        // Pre-A332 v11 cache snapshot must be invalidated so warm caches re-invoke the importer.
        const staleV11 = bytes.slice();
        new DataView(staleV11.buffer, staleV11.byteOffset).setUint32(4, 11, true);
        expect(() => deserializeScene(staleV11)).toThrow(/magic\/version/);
    });
});

describe("A332 G82: glTF WebP (EXT_texture_webp) and TGA texture support", () => {
    it("detects RIFF/WEBP signatures and accepts EXT_texture_webp in extensionsRequired", () => {
        const webpHeader = new Uint8Array([
            0x52, 0x49, 0x46, 0x46, // RIFF
            0x1a, 0x00, 0x00, 0x00, // size
            0x57, 0x45, 0x42, 0x50, // WEBP
        ]);
        const wavHeader = new Uint8Array([
            0x52, 0x49, 0x46, 0x46, // RIFF
            0x1a, 0x00, 0x00, 0x00,
            0x57, 0x41, 0x56, 0x45, // WAVE
        ]);
        expect(hasWebpSignature(webpHeader)).toBe(true);
        expect(hasWebpSignature(wavHeader)).toBe(false);
        expect(hasWebpSignature(webpHeader.subarray(0, 8))).toBe(false);
        expect(() => validateGltfExtensionsRequired(["EXT_texture_webp"])).not.toThrow();
    });

    it("detects and decodes TGA images with unpremultiplied RGBA8 pixels", () => {
        const expected = [255, 128, 64, 0, 10, 20, 30, 255];
        const tgaNoFooter = make2x1RgbaTga(expected, false);
        const tgaWithFooter = make2x1RgbaTga(expected, true);

        expect(hasTgaFooterSignature(tgaNoFooter)).toBe(false);
        expect(hasTgaFooterSignature(tgaWithFooter)).toBe(true);
        expect(isTgaImage(tgaNoFooter, "image/x-tga", "img0")).toBe(true);
        expect(isTgaImage(tgaNoFooter, "image/tga", "img0")).toBe(true);
        expect(isTgaImage(tgaNoFooter, "application/octet-stream", "albedo.TGA?v=1")).toBe(true);
        expect(isTgaImage(tgaWithFooter, "application/octet-stream", "bufferView0")).toBe(true);
        expect(isTgaImage(tgaNoFooter, "application/octet-stream", "albedo.png")).toBe(false);

        const decoded = decodeGltfTgaPixels(tgaNoFooter);
        expect(decoded.width).toBe(2);
        expect(decoded.height).toBe(1);
        // Alpha=0 pixel must retain its exact RGB (255, 128, 64).
        expect(Array.from(decoded.pixels)).toEqual(expected);
    });

    it("imports an embedded TGA texture through GltfImporter.parseToDescs", async () => {
        // Minimal Node stubs for ImageData & createImageBitmap (RGBA pixels are decoded on CPU by TGADecoder).
        vi.stubGlobal("ImageData", class {
            constructor(public data: Uint8ClampedArray, public width: number, public height: number) {}
        });
        vi.stubGlobal("createImageBitmap", async (src: { width: number; height: number }) => ({
            width: src.width,
            height: src.height,
            close() {},
        }));

        const tga = make2x1RgbaTga([200, 100, 50, 255, 25, 50, 75, 255], true);
        let bin = "";
        for (let i = 0; i < tga.length; i++) bin += String.fromCharCode(tga[i]!);

        const bytes = makeMinimalGltf({
            images: [{ uri: `data:image/x-tga;base64,${btoa(bin)}` }],
            textures: [{ source: 0 }],
            materials: [{ pbrMetallicRoughness: { baseColorTexture: { index: 0 } } }],
        });

        const tm = new TextureManager();
        const parsed = await GltfImporter.parseToDescs(bytes, "", tm);
        expect(parsed.materials[0]?.basic.texBaseColor).toBeDefined();
        expect(tm.count).toBeGreaterThan(0);
    });

    it("falls back from EXT_texture_webp to core PNG when optional, and throws when required", async () => {
        vi.stubGlobal("ImageData", class {
            constructor(public data: Uint8ClampedArray, public width: number, public height: number) {}
        });
        vi.stubGlobal("createImageBitmap", async (src: unknown) => {
            if (src instanceof Blob) throw new Error("simulated browser WebP decode failure");
            const img = src as { width: number; height: number };
            return { width: img.width, height: img.height, close() {} };
        });

        const fakeWebp = new Uint8Array([0x52, 0x49, 0x46, 0x46, 0x04, 0x00, 0x00, 0x00, 0x57, 0x45, 0x42, 0x50]);
        let webpBin = "";
        for (let i = 0; i < fakeWebp.length; i++) webpBin += String.fromCharCode(fakeWebp[i]!);

        const optionalGltf = makeMinimalGltf({
            extensionsUsed: ["EXT_texture_webp"],
            images: [
                { uri: `data:image/webp;base64,${btoa(webpBin)}`, mimeType: "image/webp" },
                { uri: `data:image/png;base64,${kRed1x1PngBase64}`, mimeType: "image/png" },
            ],
            textures: [{ source: 1, extensions: { EXT_texture_webp: { source: 0 } } }],
            materials: [{ pbrMetallicRoughness: { baseColorTexture: { index: 0 } } }],
        });

        const parsed = await GltfImporter.parseToDescs(optionalGltf);
        expect(parsed.importNotes.webpFallback).toBe(1);
        expect(parsed.materials[0]?.basic.texBaseColor).toBeDefined();

        const requiredGltf = makeMinimalGltf({
            extensionsUsed: ["EXT_texture_webp"],
            extensionsRequired: ["EXT_texture_webp"],
            images: [
                { uri: `data:image/webp;base64,${btoa(webpBin)}`, mimeType: "image/webp" },
                { uri: `data:image/png;base64,${kRed1x1PngBase64}`, mimeType: "image/png" },
            ],
            textures: [{ source: 1, extensions: { EXT_texture_webp: { source: 0 } } }],
            materials: [{ pbrMetallicRoughness: { baseColorTexture: { index: 0 } } }],
        });

        await expect(GltfImporter.parseToDescs(requiredGltf)).rejects.toThrow("simulated browser WebP decode failure");
    });
});
