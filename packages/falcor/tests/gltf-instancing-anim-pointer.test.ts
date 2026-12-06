/**
 * CPU unit tests for A344 (G83 + G84):
 *  - G83: EXT_mesh_gpu_instancing TRS expansion, parent-transform composition,
 *    multi-primitive shared geometry, and malformed-attribute validation.
 *  - G84: KHR_animation_pointer for camera and material targets (parsing,
 *    GltfImporter attachment, and keyframe sampling).
 */
import { describe, expect, it } from "vitest";
import {
    AnimatedCameraProperty,
    AnimatedMaterialProperty,
    sampleCameraProperties,
    sampleMaterialProperties,
} from "../src/Scene/Animation/PointerAnimation.js";
import { parseAnimationPointer } from "../src/Scene/Importer/GltfAnimationPointer.js";
import { GltfImporter, validateGltfExtensionsRequired } from "../src/Scene/Importer/GltfImporter.js";
import { transformPoint } from "../src/Utils/Math/Matrix.js";
import { float3 } from "../src/Utils/Math/Vector.js";

const closeTo = (a: number, b: number, eps = 1e-4) => expect(Math.abs(a - b)).toBeLessThan(eps);

function packFloatBuffer(arrays: Float32Array[]): { uri: string; byteLength: number; views: { buffer: number; byteOffset: number; byteLength: number }[] } {
    const total = arrays.reduce((s, a) => s + a.byteLength, 0);
    const merged = new Uint8Array(total);
    const views: { buffer: number; byteOffset: number; byteLength: number }[] = [];
    let offset = 0;
    for (const arr of arrays) {
        merged.set(new Uint8Array(arr.buffer, arr.byteOffset, arr.byteLength), offset);
        views.push({ buffer: 0, byteOffset: offset, byteLength: arr.byteLength });
        offset += arr.byteLength;
    }
    let bin = "";
    for (let i = 0; i < merged.length; i++) bin += String.fromCharCode(merged[i]!);
    return { uri: `data:application/octet-stream;base64,${btoa(bin)}`, byteLength: total, views };
}

describe("A344 G83: EXT_mesh_gpu_instancing", () => {
    it("accepts EXT_mesh_gpu_instancing in extensionsRequired and expands TRS instances sharing geometry", async () => {
        expect(() => validateGltfExtensionsRequired(["EXT_mesh_gpu_instancing"])).not.toThrow();

        const tri = new Float32Array([0, 0, 0, 1, 0, 0, 0, 1, 0]);
        const translations = new Float32Array([1, 0, 0, 2, 3, 0, -4, 0, 5]);
        // 90 deg around Z for instance 1: (0, 0, sin(45), cos(45))
        const s45 = Math.SQRT1_2;
        const rotations = new Float32Array([0, 0, 0, 1, 0, 0, s45, s45, 0, 0, 0, 1]);
        const scales = new Float32Array([1, 1, 1, 2, 2, 2, 0.5, 1, 1]);
        const customId = new Float32Array([0, 1, 2]);
        const packed = packFloatBuffer([tri, translations, rotations, scales, customId]);

        const gltf = {
            asset: { version: "2.0" },
            extensionsUsed: ["EXT_mesh_gpu_instancing"],
            extensionsRequired: ["EXT_mesh_gpu_instancing"],
            scene: 0,
            scenes: [{ nodes: [0] }],
            nodes: [
                { name: "Parent", translation: [10, 0, 0], children: [1] },
                {
                    name: "InstancedNode",
                    mesh: 0,
                    extensions: {
                        EXT_mesh_gpu_instancing: {
                            attributes: { TRANSLATION: 1, ROTATION: 2, SCALE: 3, _CUSTOM_ID: 4 },
                        },
                    },
                },
            ],
            meshes: [
                {
                    primitives: [
                        { attributes: { POSITION: 0 }, material: 0 },
                        { attributes: { POSITION: 0 }, material: 0 },
                    ],
                },
            ],
            materials: [{ pbrMetallicRoughness: { baseColorFactor: [1, 1, 1, 1] } }],
            buffers: [{ uri: packed.uri, byteLength: packed.byteLength }],
            bufferViews: packed.views,
            accessors: [
                { bufferView: 0, componentType: 5126, count: 3, type: "VEC3" },
                { bufferView: 1, componentType: 5126, count: 3, type: "VEC3" },
                { bufferView: 2, componentType: 5126, count: 3, type: "VEC4" },
                { bufferView: 3, componentType: 5126, count: 3, type: "VEC3" },
                { bufferView: 4, componentType: 5126, count: 3, type: "SCALAR" },
            ],
        };

        const parsed = await GltfImporter.parseToDescs(new TextEncoder().encode(JSON.stringify(gltf)));
        // 3 instances x 2 primitives = 6 mesh instances
        expect(parsed.meshes).toHaveLength(6);
        // 2 original nodes + 3 child instance nodes (shared across both primitives)
        expect(parsed.nodes).toHaveLength(5);
        expect(parsed.nodes[2]!.parent).toBe(1);
        expect(parsed.nodes[3]!.parent).toBe(1);
        expect(parsed.nodes[4]!.parent).toBe(1);

        // Primitive 0's 3 instances share the exact same vertices & indices references
        expect(parsed.meshes[0]!.vertices).toBe(parsed.meshes[1]!.vertices);
        expect(parsed.meshes[0]!.vertices).toBe(parsed.meshes[2]!.vertices);
        expect(parsed.meshes[0]!.indices).toBe(parsed.meshes[1]!.indices);

        // Instance 0: parent (10,0,0) + T(1,0,0) -> origin at (11, 0, 0)
        const p0 = transformPoint(parsed.meshes[0]!.transform!, new float3(0, 0, 0));
        closeTo(p0.x, 11);
        closeTo(p0.y, 0);
        closeTo(p0.z, 0);

        // Instance 1: parent (10,0,0) + T(2,3,0), Rz(90), S(2): local (1,0,0) -> (0,2,0) + (12,3,0) = (12, 5, 0)
        const p1 = transformPoint(parsed.meshes[1]!.transform!, new float3(1, 0, 0));
        closeTo(p1.x, 12);
        closeTo(p1.y, 5);
        closeTo(p1.z, 0);

        // Instance 2: parent (10,0,0) + T(-4,0,5), S(0.5,1,1): local (1,0,0) -> (6.5, 0, 5)
        const p2 = transformPoint(parsed.meshes[2]!.transform!, new float3(1, 0, 0));
        closeTo(p2.x, 6.5);
        closeTo(p2.y, 0);
        closeTo(p2.z, 5);
    });

    it("rejects empty attributes, mismatched counts, and wrong attribute types", async () => {
        const tri = new Float32Array([0, 0, 0, 1, 0, 0, 0, 1, 0]);
        const t2 = new Float32Array([0, 0, 0, 1, 0, 0]);
        const s3 = new Float32Array([1, 1, 1, 1, 1, 1, 1, 1, 1]);
        const packed = packFloatBuffer([tri, t2, s3]);
        const makeDoc = (attributes: Record<string, number>, accType = "VEC3") =>
            new TextEncoder().encode(
                JSON.stringify({
                    asset: { version: "2.0" },
                    scene: 0,
                    scenes: [{ nodes: [0] }],
                    nodes: [{ mesh: 0, extensions: { EXT_mesh_gpu_instancing: { attributes } } }],
                    meshes: [{ primitives: [{ attributes: { POSITION: 0 }, material: 0 }] }],
                    materials: [{}],
                    buffers: [{ uri: packed.uri, byteLength: packed.byteLength }],
                    bufferViews: packed.views,
                    accessors: [
                        { bufferView: 0, componentType: 5126, count: 3, type: "VEC3" },
                        { bufferView: 1, componentType: 5126, count: 2, type: accType },
                        { bufferView: 2, componentType: 5126, count: 3, type: "VEC3" },
                    ],
                }),
            );

        await expect(GltfImporter.parseToDescs(makeDoc({}))).rejects.toThrow(/no attributes/i);
        await expect(GltfImporter.parseToDescs(makeDoc({ TRANSLATION: 1, SCALE: 2 }))).rejects.toThrow(/disagrees/i);
        await expect(GltfImporter.parseToDescs(makeDoc({ TRANSLATION: 1 }, "VEC2"))).rejects.toThrow(/must be VEC3/i);
    });

    it("supports normalized signed SHORT rotation and rejects non-spec componentTypes per Khronos", async () => {
        const tri = new Float32Array([0, 0, 0, 1, 0, 0, 0, 1, 0]);
        // 90 deg around Z: (0, 0, sin(45), cos(45)) encoded as normalized signed INT16 (32767 * sqrt(1/2) = 23170)
        const rotShort = new Int16Array([0, 0, 23170, 23170]);
        const transU16 = new Uint16Array([1, 2, 3]);
        const rotU8 = new Uint8Array([0, 0, 0, 255]);
        const total = tri.byteLength + rotShort.byteLength + transU16.byteLength + rotU8.byteLength;
        const merged = new Uint8Array(total);
        let o = 0;
        const views: { buffer: number; byteOffset: number; byteLength: number }[] = [];
        for (const a of [tri, rotShort, transU16, rotU8]) {
            merged.set(new Uint8Array(a.buffer, a.byteOffset, a.byteLength), o);
            views.push({ buffer: 0, byteOffset: o, byteLength: a.byteLength });
            o += a.byteLength;
        }
        let bin = "";
        for (let i = 0; i < merged.length; i++) bin += String.fromCharCode(merged[i]!);
        const uri = `data:application/octet-stream;base64,${btoa(bin)}`;

        const makeDoc = (attributes: Record<string, number>, extraAccessors: Record<string, unknown>[]) =>
            new TextEncoder().encode(
                JSON.stringify({
                    asset: { version: "2.0" },
                    extensionsUsed: ["EXT_mesh_gpu_instancing"],
                    scene: 0,
                    scenes: [{ nodes: [0] }],
                    nodes: [{ mesh: 0, extensions: { EXT_mesh_gpu_instancing: { attributes } } }],
                    meshes: [{ primitives: [{ attributes: { POSITION: 0 }, material: 0 }] }],
                    materials: [{}],
                    buffers: [{ uri, byteLength: total }],
                    bufferViews: views,
                    accessors: [{ bufferView: 0, componentType: 5126, count: 3, type: "VEC3" }, ...extraAccessors],
                }),
            );

        // Valid normalized SHORT (5122) rotation: local (1, 0, 0) rotates 90 deg around Z -> (0, 1, 0)
        const valid = await GltfImporter.parseToDescs(
            makeDoc({ ROTATION: 1 }, [{ bufferView: 1, componentType: 5122, normalized: true, count: 1, type: "VEC4" }]),
        );
        const p = transformPoint(valid.meshes[0]!.transform!, new float3(1, 0, 0));
        closeTo(p.x, 0, 1e-3);
        closeTo(p.y, 1, 1e-3);
        closeTo(p.z, 0, 1e-3);

        // Unnormalized SHORT rotation must be rejected
        await expect(
            GltfImporter.parseToDescs(
                makeDoc({ ROTATION: 1 }, [{ bufferView: 1, componentType: 5122, normalized: false, count: 1, type: "VEC4" }]),
            ),
        ).rejects.toThrow(/normalized BYTE\/SHORT/i);

        // UNSIGNED_BYTE rotation must be rejected
        await expect(
            GltfImporter.parseToDescs(
                makeDoc({ ROTATION: 1 }, [{ bufferView: 3, componentType: 5121, normalized: true, count: 1, type: "VEC4" }]),
            ),
        ).rejects.toThrow(/normalized BYTE\/SHORT/i);

        // Non-FLOAT TRANSLATION (UNSIGNED_SHORT) must be rejected
        await expect(
            GltfImporter.parseToDescs(
                makeDoc({ TRANSLATION: 1 }, [{ bufferView: 2, componentType: 5123, count: 1, type: "VEC3" }]),
            ),
        ).rejects.toThrow(/FLOAT \(5126\)/i);
    });
});

describe("A344 G84: KHR_animation_pointer for cameras and materials", () => {
    it("parses all supported camera and material JSON pointers", () => {
        expect(parseAnimationPointer("/cameras/0/perspective/yfov")).toEqual({
            kind: "camera",
            camera: 0,
            property: AnimatedCameraProperty.PerspectiveYfov,
        });
        expect(parseAnimationPointer("/cameras/1/orthographic/xmag")).toEqual({
            kind: "camera",
            camera: 1,
            property: AnimatedCameraProperty.OrthographicXmag,
        });
        expect(parseAnimationPointer("/materials/2/pbrMetallicRoughness/baseColorFactor")).toEqual({
            kind: "material",
            material: 2,
            property: AnimatedMaterialProperty.BaseColorFactor,
        });
        expect(parseAnimationPointer("/materials/0/extensions/KHR_materials_emissive_strength/emissiveStrength")).toEqual({
            kind: "material",
            material: 0,
            property: AnimatedMaterialProperty.EmissiveStrength,
        });
        expect(parseAnimationPointer("/materials/0/extensions/KHR_materials_transmission/transmissionFactor")).toEqual({
            kind: "material",
            material: 0,
            property: AnimatedMaterialProperty.TransmissionFactor,
        });
    });

    it("imports and samples camera and material KHR_animation_pointer tracks", async () => {
        const tri = new Float32Array([0, 0, 0, 1, 0, 0, 0, 1, 0]);
        const times = new Float32Array([0, 1]);
        const yfovVals = new Float32Array([Math.PI / 2, Math.PI / 4]);
        const xmagVals = new Float32Array([2, 6]);
        const colorVals = new Float32Array([1, 0, 0, 0.2, 0, 1, 0, 0.8]);
        const roughVals = new Float32Array([0.1, 0.9]);
        const emVals = new Float32Array([0, 0, 0, 2, 1, 0]);
        const strVals = new Float32Array([1, 5]);
        const packed = packFloatBuffer([tri, times, yfovVals, xmagVals, colorVals, roughVals, emVals, strVals]);

        const gltf = {
            asset: { version: "2.0" },
            extensionsUsed: ["KHR_animation_pointer", "KHR_materials_emissive_strength"],
            scene: 0,
            scenes: [{ nodes: [0, 1, 2] }],
            nodes: [
                { mesh: 0 },
                { name: "Persp", camera: 0, translation: [0, 0, 5] },
                { name: "Ortho", camera: 1, translation: [0, 0, 5] },
            ],
            cameras: [
                { name: "Persp", type: "perspective", perspective: { yfov: Math.PI / 3, znear: 0.1, zfar: 100 } },
                { name: "Ortho", type: "orthographic", orthographic: { xmag: 2, ymag: 2, znear: 0.1, zfar: 100 } },
            ],
            meshes: [{ primitives: [{ attributes: { POSITION: 0 }, material: 0 }] }],
            materials: [
                {
                    alphaMode: "BLEND",
                    pbrMetallicRoughness: { baseColorFactor: [1, 1, 1, 1], metallicFactor: 0.2, roughnessFactor: 0.5 },
                    emissiveFactor: [0, 0, 0],
                    extensions: { KHR_materials_emissive_strength: { emissiveStrength: 1 } },
                },
            ],
            animations: [
                {
                    samplers: [
                        { input: 1, output: 2, interpolation: "LINEAR" },
                        { input: 1, output: 3, interpolation: "LINEAR" },
                        { input: 1, output: 4, interpolation: "LINEAR" },
                        { input: 1, output: 5, interpolation: "LINEAR" },
                        { input: 1, output: 6, interpolation: "LINEAR" },
                        { input: 1, output: 7, interpolation: "LINEAR" },
                    ],
                    channels: [
                        { sampler: 0, target: { path: "pointer", extensions: { KHR_animation_pointer: { pointer: "/cameras/0/perspective/yfov" } } } },
                        { sampler: 1, target: { path: "pointer", extensions: { KHR_animation_pointer: { pointer: "/cameras/1/orthographic/xmag" } } } },
                        { sampler: 2, target: { path: "pointer", extensions: { KHR_animation_pointer: { pointer: "/materials/0/pbrMetallicRoughness/baseColorFactor" } } } },
                        { sampler: 3, target: { path: "pointer", extensions: { KHR_animation_pointer: { pointer: "/materials/0/pbrMetallicRoughness/roughnessFactor" } } } },
                        { sampler: 4, target: { path: "pointer", extensions: { KHR_animation_pointer: { pointer: "/materials/0/emissiveFactor" } } } },
                        { sampler: 5, target: { path: "pointer", extensions: { KHR_animation_pointer: { pointer: "/materials/0/extensions/KHR_materials_emissive_strength/emissiveStrength" } } } },
                    ],
                },
            ],
            buffers: [{ uri: packed.uri, byteLength: packed.byteLength }],
            bufferViews: packed.views,
            accessors: [
                { bufferView: 0, componentType: 5126, count: 3, type: "VEC3" },
                { bufferView: 1, componentType: 5126, count: 2, type: "SCALAR" },
                { bufferView: 2, componentType: 5126, count: 2, type: "SCALAR" },
                { bufferView: 3, componentType: 5126, count: 2, type: "SCALAR" },
                { bufferView: 4, componentType: 5126, count: 2, type: "VEC4" },
                { bufferView: 5, componentType: 5126, count: 2, type: "SCALAR" },
                { bufferView: 6, componentType: 5126, count: 2, type: "VEC3" },
                { bufferView: 7, componentType: 5126, count: 2, type: "SCALAR" },
            ],
        };

        const parsed = await GltfImporter.parseToDescs(new TextEncoder().encode(JSON.stringify(gltf)));
        const perspAnim = parsed.cameras![0]!.pose.propertyAnimation!;
        const orthoAnim = parsed.cameras![1]!.pose.propertyAnimation!;
        const matAnim = parsed.materials[0]!.propertyAnimation!;
        expect(perspAnim).toBeDefined();
        expect(orthoAnim).toBeDefined();
        expect(matAnim).toBeDefined();

        // Midpoint sampling at t = 0.5
        const pMid = sampleCameraProperties(perspAnim, 0.5);
        closeTo(pMid.yfov!, (3 * Math.PI) / 8);

        const oMid = sampleCameraProperties(orthoAnim, 0.5);
        closeTo(oMid.orthographic!.xmag, 4);
        closeTo(oMid.orthographic!.ymag, 2);

        const mMid = sampleMaterialProperties(matAnim, 0.5);
        closeTo(mMid.baseColor.x, 0.5);
        closeTo(mMid.baseColor.y, 0.5);
        closeTo(mMid.baseColor.z, 0);
        closeTo(mMid.baseColor.w, 0.5);
        closeTo(mMid.roughness, 0.5);
        closeTo(mMid.metallic, 0.2);
        closeTo(mMid.emissive.x, 1);
        closeTo(mMid.emissive.y, 0.5);
        closeTo(mMid.emissiveFactor, 3);
        expect(mMid.isEmissive).toBe(true);
    });

    it("preserves KHR_materials_unlit emissive semantics and initializes zero-start transmissionFactor animations", async () => {
        const tri = new Float32Array([0, 0, 0, 1, 0, 0, 0, 1, 0]);
        const times = new Float32Array([0, 1]);
        const unlitColors = new Float32Array([1, 0, 0, 0.25, 0, 0.5, 1, 0.75]);
        const transVals = new Float32Array([0, 1]);
        const packed = packFloatBuffer([tri, times, unlitColors, transVals]);

        const gltf = {
            asset: { version: "2.0" },
            extensionsUsed: ["KHR_animation_pointer", "KHR_materials_unlit", "KHR_materials_transmission", "KHR_materials_volume"],
            scene: 0,
            scenes: [{ nodes: [0] }],
            nodes: [{ mesh: 0 }],
            meshes: [
                {
                    primitives: [
                        { attributes: { POSITION: 0 }, material: 0 },
                        { attributes: { POSITION: 0 }, material: 1 },
                    ],
                },
            ],
            materials: [
                {
                    name: "UnlitMat",
                    alphaMode: "BLEND",
                    pbrMetallicRoughness: { baseColorFactor: [1, 0, 0, 0.25] },
                    extensions: { KHR_materials_unlit: {} },
                },
                {
                    name: "ZeroStartGlass",
                    pbrMetallicRoughness: { baseColorFactor: [0.8, 0.9, 1, 1], metallicFactor: 0, roughnessFactor: 0.1 },
                    extensions: {
                        KHR_materials_transmission: { transmissionFactor: 0 },
                        KHR_materials_volume: { thicknessFactor: 1.0, attenuationColor: [0.5, 0.8, 1], attenuationDistance: 2.0 },
                    },
                },
            ],
            animations: [
                {
                    samplers: [
                        { input: 1, output: 2, interpolation: "LINEAR" },
                        { input: 1, output: 3, interpolation: "LINEAR" },
                    ],
                    channels: [
                        { sampler: 0, target: { path: "pointer", extensions: { KHR_animation_pointer: { pointer: "/materials/0/pbrMetallicRoughness/baseColorFactor" } } } },
                        { sampler: 1, target: { path: "pointer", extensions: { KHR_animation_pointer: { pointer: "/materials/1/extensions/KHR_materials_transmission/transmissionFactor" } } } },
                    ],
                },
            ],
            buffers: [{ uri: packed.uri, byteLength: packed.byteLength }],
            bufferViews: packed.views,
            accessors: [
                { bufferView: 0, componentType: 5126, count: 3, type: "VEC3" },
                { bufferView: 1, componentType: 5126, count: 2, type: "SCALAR" },
                { bufferView: 2, componentType: 5126, count: 2, type: "VEC4" },
                { bufferView: 3, componentType: 5126, count: 2, type: "SCALAR" },
            ],
        };

        const parsed = await GltfImporter.parseToDescs(new TextEncoder().encode(JSON.stringify(gltf)));

        // Unlit material: baseColorFactor animates basic.emissive while baseColor.rgb stays 0 and isEmissive stays false.
        const unlitMat = parsed.materials[0]!;
        expect(unlitMat.propertyAnimation?.unlit).toBe(true);
        const uMid = sampleMaterialProperties(unlitMat.propertyAnimation!, 0.5);
        closeTo(uMid.baseColor.x, 0);
        closeTo(uMid.baseColor.y, 0);
        closeTo(uMid.baseColor.z, 0);
        closeTo(uMid.baseColor.w, 0.5);
        closeTo(uMid.emissive.x, 0.5);
        closeTo(uMid.emissive.y, 0.25);
        closeTo(uMid.emissive.z, 0.5);
        expect(uMid.emissiveFactor).toBe(1);
        expect(uMid.isEmissive).toBe(false);

        // Zero-start transmission material: static builder initialized transmission tint, volumeAbsorption, and thinSurface=false.
        const glassMat = parsed.materials[1]!;
        expect(glassMat.header?.thinSurface).toBe(false);
        expect(glassMat.basic.transmission).toBeDefined();
        expect(glassMat.basic.volumeAbsorption).toBeDefined();
        expect(glassMat.basic.specularTransmission).toBe(0);
        const gMid = sampleMaterialProperties(glassMat.propertyAnimation!, 0.5);
        closeTo(gMid.specularTransmission!, 0.5);
    });

    it("retains BLEND routing when a selected baseColorFactor track fades from static alpha=1 to alpha<1", async () => {
        const tri = new Float32Array([0, 0, 0, 1, 0, 0, 0, 1, 0]);
        const times = new Float32Array([0, 1]);
        const fadeVals = new Float32Array([1, 1, 1, 1, 1, 1, 1, 0.2]); // static alpha=1 -> animated alpha=0.2
        const packed = packFloatBuffer([tri, times, fadeVals]);

        const gltf = {
            asset: { version: "2.0" },
            extensionsUsed: ["KHR_animation_pointer", "KHR_materials_unlit"],
            scene: 0,
            scenes: [{ nodes: [0] }],
            nodes: [{ mesh: 0 }],
            meshes: [
                {
                    primitives: [
                        { attributes: { POSITION: 0 }, material: 0 },
                        { attributes: { POSITION: 0 }, material: 1 },
                    ],
                },
            ],
            materials: [
                {
                    name: "FadeStd",
                    alphaMode: "BLEND",
                    pbrMetallicRoughness: { baseColorFactor: [1, 1, 1, 1], metallicFactor: 0, roughnessFactor: 0.5 },
                },
                {
                    name: "FadeUnlit",
                    alphaMode: "BLEND",
                    pbrMetallicRoughness: { baseColorFactor: [1, 1, 1, 1] },
                    extensions: { KHR_materials_unlit: {} },
                },
            ],
            animations: [
                {
                    samplers: [{ input: 1, output: 2, interpolation: "LINEAR" }],
                    channels: [
                        { sampler: 0, target: { path: "pointer", extensions: { KHR_animation_pointer: { pointer: "/materials/0/pbrMetallicRoughness/baseColorFactor" } } } },
                        { sampler: 0, target: { path: "pointer", extensions: { KHR_animation_pointer: { pointer: "/materials/1/pbrMetallicRoughness/baseColorFactor" } } } },
                    ],
                },
            ],
            buffers: [{ uri: packed.uri, byteLength: packed.byteLength }],
            bufferViews: packed.views,
            accessors: [
                { bufferView: 0, componentType: 5126, count: 3, type: "VEC3" },
                { bufferView: 1, componentType: 5126, count: 2, type: "SCALAR" },
                { bufferView: 2, componentType: 5126, count: 2, type: "VEC4" },
            ],
        };

        const parsed = await GltfImporter.parseToDescs(new TextEncoder().encode(JSON.stringify(gltf)));
        for (const mat of [parsed.materials[0]!, parsed.materials[1]!]) {
            expect(mat.header?.alphaBlend).toBe(true);
            expect(mat.basic.applyBaseColorFactor).toBe(true);
            expect(mat.propertyAnimation?.opaque).toBe(false);
            const mid = sampleMaterialProperties(mat.propertyAnimation!, 0.5);
            closeTo(mid.baseColor.w, 0.6);
            const end = sampleMaterialProperties(mat.propertyAnimation!, 1.0);
            closeTo(end.baseColor.w, 0.2);
        }
    });
});
