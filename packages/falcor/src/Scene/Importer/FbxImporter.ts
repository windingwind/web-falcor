/**
 * FBX importer mirroring plugins/importers/AssimpImporter (Default import
 * mode). Parsing runs through Assimp compiled to WASM (see below), emitting the
 * aiScene as JSON; this module ports the
 * native mapping: node-hierarchy flattening, Default-mode material semantics
 * (diffuse/specular/emissive colors, shininess into specular.a, opacity ->
 * specular transmission, ".DoubleSided" name suffix) and the Default-mode
 * texture-slot table (DIFFUSE->BaseColor, SPECULAR->Specular,
 * EMISSIVE->Emissive, NORMALS->Normal).
 *
 * Parsing runs native's Assimp version (5.2.5, compiled to wasm) with native's post-process
 * flags (aiProcessPreset_TargetRealtime_MaxQuality | FlipUVs | RemoveComponent, minus its
 * exclusions; DontMergeMeshes and UseOriginalTangentSpace honoured) and component removal.
 */

import { float2, float3, float4, normalize3, cross, sub3, add3 } from "../../Utils/Math/Vector.js";
import { float4x4, mulMat, transformPoint, transformVector } from "../../Utils/Math/Matrix.js";
import { RuntimeError } from "../../Core/Error.js";
import { Logger } from "../../Utils/Logger.js";
import { TextureLoadError } from "../Material/TextureLoadError.js";
import { MaterialType, ShadingModel, packTextureHandle, TextureHandleMode } from "../Material/MaterialData.js";
import type { MaterialExtensionDesc } from "../Material/MaterialExtension.js";
import { getTextureSlotSrgb } from "../Material/TextureSlots.js";
import { WorkerPool } from "../../Utils/Threading/WorkerPool.js";
import { ddsAnalysisLevel, ddsCompressedPayload } from "./DDSLoader.js";
import type { SceneMaterialDesc, SceneMeshDesc } from "../Scene.js";
import { KeyframeAnimation } from "../Animation/KeyframeAnimation.js";
import { quatf } from "../../Utils/Math/Quaternion.js";
import { decomposeTRS, type SceneNode, type AnimationChannel, type SkinDesc } from "../Animation/SceneAnimation.js";
import { LightType, copyVertex, createPackedVertices, kPackedVertexFloats, type AnalyticLight, type StaticVertex } from "../SceneData.js";
import type { TextureManager } from "../Material/TextureManager.js";
import { Camera } from "../Camera/Camera.js";
import type { GltfCameraPose } from "./GltfImporter.js";

/** A camera from an imported file; `nodeID` is set when an animated node drives it. */
export interface ImportedCamera {
    name: string;
    pose: GltfCameraPose;
    aspectRatio?: number;
    nodeID?: number;
}

interface AiProperty {
    key: string;
    semantic: number;
    index: number;
    type: number;
    value: unknown;
}

interface AiMaterial {
    properties: AiProperty[];
}

/** assjson bone: name matches a node; offsetmatrix is row-major (aiMatrix4x4);
 *  weights are [vertexId, weight] pairs into the (post-process) vertex array. */
interface AiBone {
    name: string;
    offsetmatrix: number[];
    weights: [number, number][];
}

interface AiMesh {
    name: string;
    materialindex: number;
    bones?: AiBone[];
    // From the binary mesh blob (import.cpp packMeshes), not the assjson text.
    vertices: Float32Array;
    normals?: Float32Array;
    texturecoords?: Float32Array[];
    numuvcomponents?: number[];
    /** Indices of the mesh's 3-index faces. */
    triangles: Uint32Array;
}

interface AiNode {
    name: string;
    transformation: number[];
    children?: AiNode[];
    meshes?: number[];
}

/** assjson keyframe: [timeInTicks, [values...]]. Rotation values are [w,x,y,z]. */
type AiKey = [number, number[]];
interface AiNodeAnim {
    name: string; // animated node's name
    positionkeys?: AiKey[];
    rotationkeys?: AiKey[];
    scalingkeys?: AiKey[];
}
interface AiAnimation {
    name: string;
    tickspersecond?: number;
    duration?: number;
    channels: AiNodeAnim[];
}

export interface AiLight {
    name: string; // matches a node in the hierarchy (gives the light's world transform)
    type: number; // aiLightSource: 1=directional, 2=point, 3=spot, 4=ambient, 5=area
    diffusecolor?: number[];
    specularcolor?: number[];
    position?: number[];
    direction?: number[];
    up?: number[];
    size?: number[]; // aiVector2D: [width, height] for aiLightSource_AREA (type 5)
    angleinnercone?: number;
    angleoutercone?: number;
}

interface AiScene {
    rootnode: AiNode;
    meshes: AiMesh[];
    materials: AiMaterial[];
    animations?: AiAnimation[];
    lights?: AiLight[];
    cameras?: AiCamera[];
}

interface AiCamera {
    name: string;
    aspect?: number;
    clipplanenear?: number;
    clipplanefar?: number;
    position?: number[];
    up?: number[];
    lookat?: number[];
}

interface AssimpModule {
    HEAPU8: Uint8Array;
    _malloc(bytes: number): number;
    _free(ptr: number): void;
    _ai_clear_files(): void;
    _ai_add_file(name: number, data: number, size: number): void;
    _ai_import(mainFile: number, flags: number, removeComponents: number): number;
    _ai_result(): number;
    _ai_result_size(): number;
    _ai_mesh_blob(): number;
    _ai_mesh_blob_size(): number;
    _ai_light_blob(): number;
    _ai_light_blob_size(): number;
    _ai_error(): number;
    _ai_free_result(): void;
    UTF8ToString(ptr: number): string;
    stringToNewUTF8(s: string): number;
}

let assimpModule: Promise<AssimpModule> | null = null;
/** Heap size beyond which the assimp module is recycled after an import. */
const kAssimpHeapRecycleBytes = 256 << 20;

/** Assimp 5.2.5 (native's version) compiled to wasm (packages/falcor/wasm, scripts/build-assimp-wasm.mjs). */
function getAssimp(): Promise<AssimpModule> {
    // Literal URLs so bundlers emit both files; the wasm is located explicitly.
    const wasmUrl = new URL("../../../wasm/assimp.wasm", import.meta.url).href;
    assimpModule ??= import(/* @vite-ignore */ new URL("../../../wasm/assimp.mjs", import.meta.url).href).then((m: { default: (opts: object) => Promise<AssimpModule> }) =>
        m.default({ locateFile: () => wasmUrl }),
    );
    return assimpModule;
}

/** aiPostProcessSteps (assimp/postprocess.h). */
const aiProcess = {
    CalcTangentSpace: 0x1, JoinIdenticalVertices: 0x2, Triangulate: 0x8, RemoveComponent: 0x10, GenNormals: 0x20, GenSmoothNormals: 0x40,
    SplitLargeMeshes: 0x80, PreTransformVertices: 0x100, LimitBoneWeights: 0x200, ValidateDataStructure: 0x400, ImproveCacheLocality: 0x800,
    RemoveRedundantMaterials: 0x1000, SortByPType: 0x8000, FindDegenerates: 0x10000, FindInvalidData: 0x20000, GenUVCoords: 0x40000,
    FindInstances: 0x100000, OptimizeMeshes: 0x200000, OptimizeGraph: 0x400000, FlipUVs: 0x800000,
} as const;
const kTargetRealtimeMaxQuality =
    aiProcess.CalcTangentSpace | aiProcess.GenSmoothNormals | aiProcess.JoinIdenticalVertices | aiProcess.ImproveCacheLocality | aiProcess.LimitBoneWeights |
    aiProcess.RemoveRedundantMaterials | aiProcess.SplitLargeMeshes | aiProcess.Triangulate | aiProcess.GenUVCoords | aiProcess.SortByPType |
    aiProcess.FindDegenerates | aiProcess.FindInvalidData | aiProcess.FindInstances | aiProcess.ValidateDataStructure | aiProcess.OptimizeMeshes;

/** Runs assimp over `files` (the first is the scene) with the given flags and AI_CONFIG_PP_RVC_FLAGS; returns the assjson scene. */
async function assimpImport(files: { name: string; bytes: Uint8Array }[], flags: number, removeComponents: number, what: string): Promise<AiScene> {
    const ai = await getAssimp();
    ai._ai_clear_files();
    for (const f of files) {
        const name = ai.stringToNewUTF8(f.name);
        const data = ai._malloc(Math.max(1, f.bytes.length));
        ai.HEAPU8.set(f.bytes, data);
        ai._ai_add_file(name, data, f.bytes.length);
        ai._free(data);
        ai._free(name);
    }
    const main = ai.stringToNewUTF8(files[0]!.name);
    const ok = ai._ai_import(main, flags >>> 0, removeComponents >>> 0);
    ai._free(main);
    ai._ai_clear_files();
    if (!ok) throw new RuntimeError(`${what}: assimp failed (${ai.UTF8ToString(ai._ai_error())})`);
    const json = new TextDecoder().decode(ai.HEAPU8.subarray(ai._ai_result(), ai._ai_result() + ai._ai_result_size()));
    // Copy the mesh and light (mUp/mSize) blobs out of the wasm heap before freeing it.
    // _ai_light_blob is mandatory (F1): fail loudly if a stale assimp.wasm binary is ever loaded.
    if (typeof ai._ai_light_blob !== "function" || typeof ai._ai_light_blob_size !== "function") {
        ai._ai_free_result();
        throw new RuntimeError("FbxImporter: assimp.wasm is missing required _ai_light_blob export; rebuild with scripts/build-assimp-wasm.mjs");
    }
    const blob = new Uint32Array(ai.HEAPU8.buffer.slice(ai._ai_mesh_blob(), ai._ai_mesh_blob() + ai._ai_mesh_blob_size() * 4));
    const lightBlobSize = ai._ai_light_blob_size();
    const lightBlob =
        lightBlobSize > 0
            ? new Float32Array(ai.HEAPU8.buffer.slice(ai._ai_light_blob(), ai._ai_light_blob() + lightBlobSize * 4))
            : undefined;
    ai._ai_free_result();
    // Wasm memory never shrinks: after a large import drop the module so the heap is reclaimed
    // (a fresh instance serves the next import); otherwise several big scenes exhaust the tab.
    if (ai.HEAPU8.buffer.byteLength > kAssimpHeapRecycleBytes) assimpModule = null;
    const scene = JSON.parse(json) as AiScene;
    attachMeshArrays(scene, blob);
    if (lightBlob && scene.lights) {
        for (let i = 0; i < scene.lights.length && i * 5 + 4 < lightBlob.length; i++) {
            const L = scene.lights[i]!;
            const o = i * 5;
            L.up = [lightBlob[o]!, lightBlob[o + 1]!, lightBlob[o + 2]!];
            L.size = [lightBlob[o + 3]!, lightBlob[o + 4]!];
        }
    }
    return scene;
}

/** Attaches the binary mesh arrays (layout: import.cpp packMeshes) as views into `blob`. */
function attachMeshArrays(scene: AiScene, blob: Uint32Array): void {
    const floats = new Float32Array(blob.buffer, blob.byteOffset, blob.length);
    let at = 0;
    const meshCount = blob[at++]!;
    for (let m = 0; m < meshCount; m++) {
        const n = blob[at++]!;
        const hasNormals = blob[at++]! !== 0;
        const channels = blob[at++]!;
        const comps = Array.from(blob.subarray(at, at + channels));
        at += channels;
        const triIndices = blob[at++]!;
        const mesh = scene.meshes[m]!;
        mesh.vertices = floats.subarray(at, (at += n * 3));
        mesh.normals = hasNormals ? floats.subarray(at, (at += n * 3)) : undefined;
        mesh.texturecoords = comps.map((c) => floats.subarray(at, (at += n * c)));
        mesh.numuvcomponents = comps;
        mesh.triangles = blob.subarray(at, (at += triIndices));
    }
}

function decodeProp(p: AiProperty): unknown {
    // assjson types: 1=float(s), 3=string, 4=int(s), 5=binary (base64 of raw bytes).
    if (p.type === 5 && typeof p.value === "string") {
        const bin = atob((p.value as string).trim());
        if (bin.length >= 4) {
            return (bin.charCodeAt(0) | (bin.charCodeAt(1) << 8) | (bin.charCodeAt(2) << 16) | (bin.charCodeAt(3) << 24)) >>> 0;
        }
        return 0;
    }
    return p.value;
}

function findProp(mat: AiMaterial, key: string, semantic = 0): unknown {
    const p = mat.properties.find((q) => q.key === key && (semantic === 0 || q.semantic === semantic));
    return p ? decodeProp(p) : undefined;
}

function textureFile(mat: AiMaterial, aiType: number): string | undefined {
    const p = mat.properties.find((q) => q.key === "$tex.file" && q.semantic === aiType && q.index === 0);
    return p ? String(p.value) : undefined;
}

/** Mirrors AssimpImporter's ImportMode: OBJ gets its own material semantics. */
enum ImportMode {
    Default,
    OBJ,
}

/** aiTextureType values (assimp/material.h), including PBR texture types for OBJ/MTL PBR and FBX PBR (A216). */
export const aiTextureType = {
    DIFFUSE: 1,
    SPECULAR: 2,
    AMBIENT: 3,
    EMISSIVE: 4,
    HEIGHT: 5,
    NORMALS: 6,
    SHININESS: 7,
    OPACITY: 8,
    DISPLACEMENT: 9,
    BASE_COLOR: 12,
    NORMAL_CAMERA: 13,
    EMISSION_COLOR: 14,
    METALNESS: 15,
    DIFFUSE_ROUGHNESS: 16,
    AMBIENT_OCCLUSION: 17,
    SHEEN: 19,
    CLEARCOAT: 20,
    TRANSMISSION: 21,
} as const;

/**
 * True when an Assimp material carries explicitly authored PBR Metallic-Roughness properties (A216).
 *
 * - For OBJ/MTL (`isObj === true`): requires authored PBR MTL keywords (`Pr`, `Pm`, `Pc`, `Pcr`, `Ps`,
 *   `map_Pr`, `map_Pm`, clearcoat/sheen/transmission/baseColor/emissiveColor/AO maps). Classic Phong
 *   MTLs (`Kd`, `Ks`, `Ns`, `map_Kd`, `map_Bump`, `norm`) stay in `SpecGloss` mode.
 * - For FBX / non-OBJ (`isObj === false`): Assimp's `FBXConverter` synthesizes `$mat.roughnessFactor`
 *   from `ShininessExponent` and maps `ReflectionFactor` to `aiTextureType.METALNESS` on every legacy
 *   Phong FBX, so those two keys alone MUST NOT trigger PBR (R6). Only keys Assimp emits exclusively
 *   for authored PBR (`$clr.base`, clearcoat/sheen/transmission, PBR texture slots, or `$raw.*`
 *   3dsMax Physical / StingrayPBS / Maya StandardSurface properties) select `MetalRough`.
 */
export function hasAssimpPbrProperties(mat: AiMaterial, isObj: boolean): boolean {
    // Exact Assimp 5.2.5 material.h keys (AI_MATKEY_CLEARCOAT*, AI_MATKEY_SHEEN*, AI_MATKEY_TRANSMISSION_FACTOR).
    const sharedPbrKeys = [
        "$clr.base",
        "$mat.clearcoat.factor",
        "$mat.clearcoat.roughnessFactor",
        "$clr.sheen.factor",
        "$mat.sheen.roughnessFactor",
        "$mat.transmission.factor",
    ];
    for (const key of sharedPbrKeys) {
        if (findProp(mat, key) !== undefined) return true;
    }
    if (isObj) {
        // Assimp's ObjFileImporter only emits $mat.metallicFactor / $mat.roughnessFactor when Pm/Pr are authored.
        if (findProp(mat, "$mat.metallicFactor") !== undefined || findProp(mat, "$mat.roughnessFactor") !== undefined) {
            return true;
        }
        // Assimp's OBJ loader always emits $mat.anisotropyFactor = 0 on classic Phong MTLs; only > 0 is authored.
        const aniso = findProp(mat, "$mat.anisotropyFactor");
        if (typeof aniso === "number" && aniso > 0) return true;
        const objPbrTexTypes: number[] = [
            aiTextureType.BASE_COLOR,
            aiTextureType.NORMAL_CAMERA,
            aiTextureType.EMISSION_COLOR,
            aiTextureType.METALNESS,
            aiTextureType.DIFFUSE_ROUGHNESS,
            aiTextureType.AMBIENT_OCCLUSION,
            aiTextureType.SHEEN,
            aiTextureType.CLEARCOAT,
            aiTextureType.TRANSMISSION,
        ];
        return objPbrTexTypes.some((t) => textureFile(mat, t) !== undefined);
    }
    // Non-OBJ (FBX, DAE, etc.): ignore synthesized $mat.roughnessFactor, ReflectionFactor->METALNESS,
    // and unmapped $raw.* PBR keys (F2: never select MetalRough when only Phong-synthesized scalars exist).
    const fbxPbrTexTypes: number[] = [
        aiTextureType.BASE_COLOR,
        aiTextureType.NORMAL_CAMERA,
        aiTextureType.EMISSION_COLOR,
        aiTextureType.DIFFUSE_ROUGHNESS,
        aiTextureType.AMBIENT_OCCLUSION,
        aiTextureType.SHEEN,
        aiTextureType.CLEARCOAT,
        aiTextureType.TRANSMISSION,
    ];
    return fbxPbrTexTypes.some((t) => textureFile(mat, t) !== undefined);
}

/**
 * Maps an Assimp aiLight list to Falcor AnalyticLights (Directional, Point/Spot, and Area -> LightType.Rect, A216).
 * Exported for direct CPU unit testing.
 */
export function buildAssimpLights(
    aiLights: readonly AiLight[],
    nameToWorld: ReadonlyMap<string, float4x4>,
    isFbx: boolean,
): AnalyticLight[] {
    const lights: AnalyticLight[] = [];
    const vec = (v: number[] | undefined, fallback: float3) =>
        v && Math.hypot(v[0]!, v[1]!, v[2]!) > 0 ? normalize3(new float3(v[0]!, v[1]!, v[2]!)) : fallback;
    for (const L of aiLights) {
        const nodeWorld = nameToWorld.get(L.name) ?? float4x4.identity();
        const c = L.specularcolor ?? L.diffusecolor ?? [1, 1, 1];
        const intensity = new float3(c[0]!, c[1]!, c[2]!);
        if (L.type === 1) {
            const direction = vec(L.direction, new float3(0, 0, -1));
            lights.push({ type: LightType.Directional, name: L.name, dirW: normalize3(transformVector(nodeWorld, direction)), intensity });
        } else if (L.type === 2 || L.type === 3) {
            const p = L.position ?? [0, 0, 0];
            // assjson omits a point light's direction; Assimp's FBX converter sets (0, -1, 0) for every light.
            const direction = vec(L.direction, isFbx ? new float3(0, -1, 0) : new float3(0, 0, -1));
            const outer = L.angleoutercone ?? Math.PI,
                inner = L.angleinnercone ?? outer;
            const opening = Math.min(Math.max(outer, 0), Math.PI);
            lights.push({
                type: LightType.Point,
                name: L.name,
                posW: transformPoint(nodeWorld, new float3(p[0]!, p[1]!, p[2]!)),
                dirW: normalize3(transformVector(nodeWorld, direction)),
                openingAngle: opening,
                penumbraAngle: Math.min(Math.max(outer - inner, 0), opening),
                intensity,
            });
        } else if (L.type === 5) {
            // aiLightSource_AREA -> Falcor LightType.Rect (local [-1, 1] x [-1, 1], +Z emission, surfaceArea = 4 * rx * ry = w * h).
            // Strict R7/P9 validation: never silently invent a 1x1 size when mSize is absent or non-positive.
            if (
                !L.size ||
                L.size.length < 2 ||
                !Number.isFinite(L.size[0]) ||
                !Number.isFinite(L.size[1]) ||
                L.size[0]! <= 0 ||
                L.size[1]! <= 0
            ) {
                throw new RuntimeError(
                    `FbxImporter: area light '${L.name}' is missing valid positive size [width, height] (got ${JSON.stringify(L.size)})`,
                );
            }
            const p = L.position ?? [0, 0, 0];
            const posW = transformPoint(nodeWorld, new float3(p[0]!, p[1]!, p[2]!));
            const localDir = vec(L.direction, isFbx ? new float3(0, -1, 0) : new float3(0, 0, -1));
            const localUpFallback = Math.abs(localDir.y) < 0.99 ? new float3(0, 1, 0) : new float3(1, 0, 0);
            const localRawUp =
                L.up && Math.hypot(L.up[0]!, L.up[1]!, L.up[2]!) > 0 ? normalize3(new float3(L.up[0]!, L.up[1]!, L.up[2]!)) : localUpFallback;
            const localRightCross = cross(localRawUp, localDir);
            const localRight =
                Math.hypot(localRightCross.x, localRightCross.y, localRightCross.z) > 1e-6
                    ? normalize3(localRightCross)
                    : normalize3(cross(localUpFallback, localDir));
            const localUp = normalize3(cross(localDir, localRight));
            // Transform local axes into world space so non-uniform node scale & rotation both apply accurately.
            const dirW = normalize3(transformVector(nodeWorld, localDir));
            const worldRight = transformVector(nodeWorld, localRight);
            const worldUp = transformVector(nodeWorld, localUp);
            const scaleX = Math.hypot(worldRight.x, worldRight.y, worldRight.z) || 1;
            const scaleY = Math.hypot(worldUp.x, worldUp.y, worldUp.z) || 1;
            const right = normalize3(worldRight);
            const up = normalize3(cross(dirW, right));
            const rx = L.size[0]! * 0.5 * scaleX;
            const ry = L.size[1]! * 0.5 * scaleY;
            const transMat = new float4x4();
            transMat.set(0, 0, right.x * rx); transMat.set(0, 1, up.x * ry); transMat.set(0, 2, dirW.x); transMat.set(0, 3, posW.x);
            transMat.set(1, 0, right.y * rx); transMat.set(1, 1, up.y * ry); transMat.set(1, 2, dirW.y); transMat.set(1, 3, posW.y);
            transMat.set(2, 0, right.z * rx); transMat.set(2, 1, up.z * ry); transMat.set(2, 2, dirW.z); transMat.set(2, 3, posW.z);
            transMat.set(3, 0, 0);            transMat.set(3, 1, 0);         transMat.set(3, 2, 0);      transMat.set(3, 3, 1);
            lights.push({ type: LightType.Rect, name: L.name, posW, dirW, intensity, transMat });
        } else {
            Logger.warning(`FbxImporter: light '${L.name}' has unsupported aiLightSourceType ${L.type} (skipped)`);
        }
    }
    return lights;
}

/**
 * Mirrors kTextureMappings (Default and OBJ; glTF has its own importer here).
 * Later entries win when two map onto the same slot, as they do natively.
 */
const kTextureMappings: Record<ImportMode, { aiType: number; slot: "BaseColor" | "Specular" | "Emissive" | "Normal" }[]> = {
    [ImportMode.Default]: [
        { aiType: aiTextureType.DIFFUSE, slot: "BaseColor" },
        { aiType: aiTextureType.SPECULAR, slot: "Specular" },
        { aiType: aiTextureType.EMISSIVE, slot: "Emissive" },
        { aiType: aiTextureType.NORMALS, slot: "Normal" },
    ],
    [ImportMode.OBJ]: [
        { aiType: aiTextureType.DIFFUSE, slot: "BaseColor" },
        { aiType: aiTextureType.SPECULAR, slot: "Specular" },
        { aiType: aiTextureType.EMISSIVE, slot: "Emissive" },
        // OBJ has no normal map, so the bump map stands in for it.
        { aiType: aiTextureType.HEIGHT, slot: "Normal" },
        { aiType: aiTextureType.DISPLACEMENT, slot: "Normal" },
    ],
};

/** Mirrors convertSpecPowerToRoughness (OBJ/MTL Phong exponent -> roughness). */
export function convertSpecPowerToRoughness(specPower: number): number {
    return Math.min(Math.max(Math.sqrt(2 / (specPower + 2)), 0), 1);
}

/**
 * The extensions AssimpImporter registers, minus glTF (its own TS importer),
 * USD and pbrt (separate importers here as natively).
 */
export const kAssimpSceneExtensions = [
    "fbx", "obj", "dae", "x", "md5mesh", "ply", "3ds", "blend", "ase", "ifc", "xgl", "zgl", "dxf", "lwo", "lws",
    "lxo", "stl", "ac", "ms3d", "cob", "scn", "3d", "mdl", "mdl2", "pk3", "smd", "vta", "raw", "ter",
];

export interface AssimpImportOptions {
    assumeLinearSpaceTextures?: boolean;
    /** SceneBuilderFlags::UseSpecGlossMaterials. */
    useSpecGloss?: boolean;
    /** SceneBuilderFlags::UseMetalRoughMaterials. */
    useMetalRough?: boolean;
    /** The scene file's name; its extension picks assimp's loader and the import mode. */
    fileName?: string;
    /** Side files assimp reads next to the scene (an OBJ's `mtllib` files). */
    extraFiles?: { name: string; bytes: Uint8Array }[];
    /** SceneBuilderFlags::DontMergeMeshes (keeps aiProcess_OptimizeMeshes off). */
    dontMergeMeshes?: boolean;
    /** SceneBuilderFlags::UseOriginalTangentSpace (keeps the file's tangents). */
    useOriginalTangentSpace?: boolean;
}

/** `mtllib` references of an OBJ, which assimp resolves by file name. */
export function objMaterialLibraries(source: string): string[] {
    const libs: string[] = [];
    for (const line of source.split(/\r?\n/)) {
        const m = /^\s*mtllib\s+(.+?)\s*$/.exec(line);
        if (m) libs.push(...m[1]!.split(/\s+/));
    }
    return libs;
}

/**
 * Exported helper for building one SceneMaterialDesc from an Assimp AiMaterial (A216).
 * Handles:
 *  - Wavefront OBJ/MTL PBR extensions (Pm/Pr/Ke/Ni/Tf/Pc/Pcr/Ps + map_Pr/map_Pm/map_Ke/norm/map_ao -> MetalRough)
 *  - FBX PBR ($clr.base, $mat.metallicFactor, $mat.roughnessFactor, BASE_COLOR/METALNESS/DIFFUSE_ROUGHNESS/AO/CLEARCOAT/SHEEN/TRANSMISSION)
 *  - Legacy OBJ Phong (SpecGloss) and legacy FBX Default mode (100% backward-compatible with ORCA scenes).
 */
export async function buildAssimpMaterialDesc(
    mat: AiMaterial,
    isObj: boolean,
    defaultShadingModel: ShadingModel,
    forceSpecGloss: boolean,
    loadSlotTexture: (file: string, srgb: boolean) => Promise<number | undefined>,
    packMetalRoughFiles: (roughFile: string | undefined, metalFile: string | undefined) => Promise<number | undefined>,
): Promise<{ name: string; desc: SceneMaterialDesc }> {
    const name = String(findProp(mat, "?mat.name") ?? "unnamed");
    const isPbr = !forceSpecGloss && hasAssimpPbrProperties(mat, isObj);
    const shadingModel = isPbr ? ShadingModel.MetalRough : defaultShadingModel;

    const baseProp = findProp(mat, "$clr.base") as number[] | undefined;
    const diffuse = (isPbr && baseProp ? baseProp : (findProp(mat, "$clr.diffuse") as number[] | undefined)) ?? [1, 1, 1];
    const specular = (findProp(mat, "$clr.specular") as number[] | undefined) ?? [0, 0, 0];
    const emissiveRaw = (findProp(mat, "$clr.emissive") as number[] | undefined) ?? [0, 0, 0];
    const opacity = (findProp(mat, "$mat.opacity") as number | undefined) ?? 1;
    const refracti = findProp(mat, "$mat.refracti") as number | undefined;
    const twosided = findProp(mat, "$mat.twosided") as number | undefined;

    // Name suffix flags (tokens after '.').
    let doubleSided = twosided !== undefined && twosided !== 0;
    for (const token of name.split(".").slice(1)) {
        if (token.toLowerCase() === "doublesided") doubleSided = true;
    }

    if (isPbr) {
        const baseFile = textureFile(mat, aiTextureType.BASE_COLOR) ?? textureFile(mat, aiTextureType.DIFFUSE);
        const roughFile = textureFile(mat, aiTextureType.DIFFUSE_ROUGHNESS);
        const metalFile = textureFile(mat, aiTextureType.METALNESS);
        const emissiveFile = textureFile(mat, aiTextureType.EMISSION_COLOR) ?? textureFile(mat, aiTextureType.EMISSIVE);
        // Normal map priority matches native "later wins": DISPLACEMENT -> HEIGHT -> NORMALS -> NORMAL_CAMERA.
        const normalFile =
            textureFile(mat, aiTextureType.NORMAL_CAMERA) ??
            textureFile(mat, aiTextureType.NORMALS) ??
            textureFile(mat, aiTextureType.DISPLACEMENT) ??
            textureFile(mat, aiTextureType.HEIGHT);
        const aoFile = textureFile(mat, aiTextureType.AMBIENT_OCCLUSION);

        const baseId = baseFile !== undefined ? await loadSlotTexture(baseFile, true) : undefined;
        const specId =
            roughFile !== undefined || metalFile !== undefined ? await packMetalRoughFiles(roughFile, metalFile) : undefined;
        const emissiveId = emissiveFile !== undefined ? await loadSlotTexture(emissiveFile, true) : undefined;
        const normalId = normalFile !== undefined ? await loadSlotTexture(normalFile, false) : undefined;
        const aoId = aoFile !== undefined ? await loadSlotTexture(aoFile, false) : undefined;

        const roughProp = findProp(mat, "$mat.roughnessFactor") as number | undefined;
        const shininessForFallback = findProp(mat, "$mat.shininess") as number | undefined;
        const metalProp = findProp(mat, "$mat.metallicFactor") as number | undefined;
        // When Pr is absent: if a roughness texture is present use factor 1.0 (unfactored), else derive from Ns if > 0, else 1.0 (glTF/PBR spec default).
        const defaultRoughness =
            roughFile !== undefined
                ? 1
                : shininessForFallback !== undefined && shininessForFallback > 0
                  ? convertSpecPowerToRoughness(shininessForFallback)
                  : 1;
        const roughness = Math.min(Math.max(roughProp ?? defaultRoughness, 0), 1);
        const metallic = Math.min(Math.max(metalProp ?? (metalFile !== undefined ? 1 : 0), 0), 1);

        // Per OBJ/MTL and FBX convention, an emissive texture without an explicit non-zero Ke still emits at factor 1.
        const emissiveHasColor = emissiveRaw.some((c) => c !== 0);
        const emissive = emissiveId !== undefined && !emissiveHasColor ? [1, 1, 1] : emissiveRaw;

        // Exact Assimp 5.2.5 material.h keys (AI_MATKEY_TRANSMISSION_FACTOR, AI_MATKEY_CLEARCOAT*, AI_MATKEY_SHEEN*).
        const transFactorProp = findProp(mat, "$mat.transmission.factor") as number | undefined;
        const specTransmission = Math.min(
            Math.max(transFactorProp !== undefined && transFactorProp > 0 ? transFactorProp : opacity < 1 ? 1 - opacity : 0, 0),
            1,
        );
        const transColorProp = findProp(mat, "$clr.transparent") as number[] | undefined;
        const transColor =
            transColorProp && transColorProp.some((c) => c > 0) ? new float3(transColorProp[0]!, transColorProp[1]!, transColorProp[2]!) : undefined;

        const coatFactor = (findProp(mat, "$mat.clearcoat.factor") as number | undefined) ?? 0;
        const coatRoughness = (findProp(mat, "$mat.clearcoat.roughnessFactor") as number | undefined) ?? 0;
        const sheenColorProp = findProp(mat, "$clr.sheen.factor") as number[] | undefined;
        const sheenRoughness = (findProp(mat, "$mat.sheen.roughnessFactor") as number | undefined) ?? 0;
        const sheenColor: [number, number, number] | undefined =
            sheenColorProp && sheenColorProp.some((c) => c > 0)
                ? [sheenColorProp[0]!, sheenColorProp[1]!, sheenColorProp[2]!]
                : undefined;

        const extension: MaterialExtensionDesc | undefined =
            aoId !== undefined || coatFactor > 0 || sheenColor !== undefined
                ? {
                      ...(aoId !== undefined && { occlusion: { strength: 1, texture: packTextureHandle(TextureHandleMode.Texture, aoId) } }),
                      ...(coatFactor > 0 && { clearcoat: { factor: Math.min(Math.max(coatFactor, 0), 1), roughness: Math.min(Math.max(coatRoughness, 0), 1) } }),
                      ...(sheenColor !== undefined && { sheen: { color: sheenColor, roughness: Math.min(Math.max(sheenRoughness, 0), 1) } }),
                  }
                : undefined;

        return {
            name,
            desc: {
                name,
                extension,
                header: {
                    doubleSided,
                    emissive: emissiveHasColor || emissiveId !== undefined,
                    ...(refracti !== undefined && Number.isFinite(refracti) && refracti >= 1 ? { ior: refracti } : {}),
                },
                basic: {
                    baseColor: new float4(diffuse[0]!, diffuse[1]!, diffuse[2]!, opacity),
                    specular: new float4(0, roughness, metallic, 0),
                    emissive: new float3(emissive[0]!, emissive[1]!, emissive[2]!),
                    shadingModel: ShadingModel.MetalRough,
                    ...(specTransmission > 0 ? { specularTransmission: specTransmission, ...(transColor ? { transmission: transColor } : {}) } : {}),
                    texBaseColor: baseId !== undefined ? packTextureHandle(TextureHandleMode.Texture, baseId) : undefined,
                    ...(baseId !== undefined ? { applyBaseColorFactor: true } : {}),
                    texSpecular: specId !== undefined ? packTextureHandle(TextureHandleMode.Texture, specId) : undefined,
                    ...(specId !== undefined ? { applyMetalRoughFactors: true } : {}),
                    texEmissive: emissiveId !== undefined ? packTextureHandle(TextureHandleMode.Texture, emissiveId) : undefined,
                    ...(emissiveId !== undefined ? { applyEmissiveFactor: true } : {}),
                    texNormalMap: normalId !== undefined ? packTextureHandle(TextureHandleMode.Texture, normalId) : undefined,
                },
            },
        };
    }

    // Legacy non-PBR path (OBJ Phong SpecGloss or FBX Default mode — exact Falcor upstream behavior).
    const importMode = isObj ? ImportMode.OBJ : ImportMode.Default;
    const shininessProp = findProp(mat, "$mat.shininess") as number | undefined;
    const shininess =
        shininessProp === undefined ? 0 : isObj ? 1 - convertSpecPowerToRoughness(shininessProp) : shininessProp;
    const slotFiles: Partial<Record<"BaseColor" | "Specular" | "Emissive" | "Normal", string>> = {};
    for (const { aiType, slot } of kTextureMappings[importMode]) {
        const file = textureFile(mat, aiType);
        if (file) slotFiles[slot] = file;
    }
    const load = async (slot: "BaseColor" | "Specular" | "Emissive" | "Normal") => {
        const file = slotFiles[slot];
        return file === undefined ? undefined : loadSlotTexture(file, getTextureSlotSrgb(MaterialType.Standard, shadingModel, slot) ?? false);
    };
    const ids = {
        baseColor: await load("BaseColor"),
        specular: await load("Specular"),
        emissive: await load("Emissive"),
        normal: await load("Normal"),
    };
    return {
        name,
        desc: {
            name,
            header: {
                doubleSided,
                emissive: emissiveRaw.some((c) => c !== 0) || ids.emissive !== undefined,
                ...(refracti !== undefined ? { ior: refracti } : {}),
            },
            basic: {
                baseColor: new float4(diffuse[0]!, diffuse[1]!, diffuse[2]!, opacity),
                specular: new float4(specular[0]!, specular[1]!, specular[2]!, shininess),
                emissive: new float3(emissiveRaw[0]!, emissiveRaw[1]!, emissiveRaw[2]!),
                shadingModel,
                ...(opacity < 1 ? { specularTransmission: 1 - opacity } : {}),
                texBaseColor: ids.baseColor !== undefined ? packTextureHandle(TextureHandleMode.Texture, ids.baseColor) : undefined,
                texSpecular: ids.specular !== undefined ? packTextureHandle(TextureHandleMode.Texture, ids.specular) : undefined,
                texEmissive: ids.emissive !== undefined ? packTextureHandle(TextureHandleMode.Texture, ids.emissive) : undefined,
                texNormalMap: ids.normal !== undefined ? packTextureHandle(TextureHandleMode.Texture, ids.normal) : undefined,
            },
        },
    };
}

/** Combine separate grayscale/linear roughness (G) and metallic (B) ImageBitmaps into one MetalRough RGBA8 ImageBitmap (A216). */
async function combineMetalRoughBitmaps(rough: ImageBitmap | undefined, metal: ImageBitmap | undefined): Promise<ImageBitmap> {
    const w = Math.max(rough?.width ?? 1, metal?.width ?? 1);
    const h = Math.max(rough?.height ?? 1, metal?.height ?? 1);
    const readRgba = (bmp: ImageBitmap): Uint8ClampedArray => {
        const canvas = typeof OffscreenCanvas !== "undefined" ? new OffscreenCanvas(w, h) : Object.assign(document.createElement("canvas"), { width: w, height: h });
        const ctx = canvas.getContext("2d") as OffscreenCanvasRenderingContext2D | CanvasRenderingContext2D;
        ctx.drawImage(bmp, 0, 0, w, h);
        return ctx.getImageData(0, 0, w, h).data;
    };
    const rData = rough ? readRgba(rough) : undefined;
    const mData = metal ? readRgba(metal) : undefined;
    const out = new Uint8ClampedArray(w * h * 4);
    for (let i = 0; i < out.length; i += 4) {
        out[i] = 255;
        // Read G from roughness map (works for both grayscale R=G=B and ORM), B from metalness map.
        out[i + 1] = rData ? rData[i + 1]! : 255;
        out[i + 2] = mData ? mData[i + 2]! : 255;
        out[i + 3] = 255;
    }
    return createImageBitmap(new ImageData(out, w, h), { premultiplyAlpha: "none", colorSpaceConversion: "none" });
}

type DecodedTexture = Parameters<TextureManager["addTexture"]>[0];

/** Fetches and decodes one texture file. Throws TextureLoadError when it cannot (missing file, HTTP error, undecodable format). */
export async function fetchAndDecodeTexture(baseUrl: string, norm: string, srgb: boolean): Promise<DecodedTexture> {
    const url = baseUrl ? `${baseUrl}/${norm}` : norm;
    let res: Response;
    try {
        res = await fetch(url);
    } catch (e) {
        throw new TextureLoadError(`FbxImporter: can't load texture '${norm}': ${e instanceof Error ? e.message : String(e)}`);
    }
    if (!res.ok) throw new TextureLoadError(`FbxImporter: can't load texture '${norm}': ${url} answered HTTP ${res.status}`);
    const ext = norm.slice(norm.lastIndexOf(".")).toLowerCase();
    // The browser's createImageBitmap decodes png/jpg/webp/bmp only.
    // BC-compressed DDS (the common game-asset format — Bistro, Sponza,
    // SunTemple) is decoded here on the CPU to RGBA8 at a bounded size
    // (decodeDDSToRGBA caps the mip) so it feeds the existing RGBA8
    // texture-array path, and TGA goes through the CPU decoder. Other
    // undecodable formats throw a TextureLoadError (a texture the scene asks for is never dropped silently).
    let bitmap: ImageBitmap;
    let compressed: ReturnType<typeof ddsCompressedPayload>;
    let ddsBytes: Uint8Array | undefined;
    try {
        if (ext === ".tga") {
            // Browsers cannot decode TGA; native reads it through FreeImage.
            const buffer = await res.arrayBuffer();
            const image = await WorkerPool.get().run("decodeTGA", { buffer }, [buffer]);
            bitmap = await createImageBitmap(new ImageData(new Uint8ClampedArray(image.rgba), image.width, image.height), {
                premultiplyAlpha: "none",
                colorSpaceConversion: "none",
            });
        } else if (ext === ".dds") {
            const buffer = await res.arrayBuffer();
            // The GPU gets the full-resolution BC chain; the capped decode serves CPU analysis.
            compressed = ddsCompressedPayload(buffer, srgb);
            ddsBytes = new Uint8Array(buffer);
            const level = ddsAnalysisLevel(buffer, srgb, 512);
            level.data = level.data.slice();
            const { width, height, rgba } = await WorkerPool.get().run("decodeDDSLevel", { level }, [level.data.buffer]);
            // ImageData holds raw RGBA already — no colour-space/premultiply
            // decode step applies, so createImageBitmap needs no options.
            const imageData = new ImageData(new Uint8ClampedArray(rgba), width, height);
            bitmap = await createImageBitmap(imageData, { premultiplyAlpha: "none" });
        } else {
            // Same decode options as the pyscene path and the scene cache (a cached scene must render the same).
            bitmap = await createImageBitmap(await res.blob(), { colorSpaceConversion: "none", premultiplyAlpha: "none" });
        }
    } catch (e) {
        throw new TextureLoadError(`FbxImporter: can't load texture '${norm}' (${ext || "no extension"}): ${e instanceof Error ? e.message : String(e)}`);
    }
    return { bitmap, srgb, compressed, bytes: ddsBytes, dds: ddsBytes !== undefined };
}

/**
 * Materials a mesh with triangles references, like native (a material enters the scene only when createMeshes adds a
 * mesh using it). The others (OBJ's DefaultMaterial, unreferenced FBX materials) load no textures, so a missing
 * texture on one cannot fail the import; they are reported by count and name instead (A249 N2).
 */
export function usedMaterialIndices(meshes: readonly { materialindex: number; triangles: { length: number } }[]): Set<number> {
    return new Set(meshes.filter((m) => m.triangles.length > 0).map((m) => m.materialindex));
}

/** The import report line for materials no mesh references; undefined when there are none. */
export function unusedMaterialReport(names: readonly string[], used: ReadonlySet<number>): string | undefined {
    const unused = names.filter((_, i) => !used.has(i));
    if (unused.length === 0) return undefined;
    return `FbxImporter: ${unused.length} material(s) are referenced by no mesh and were not loaded (no textures fetched): ${unused.map((n) => `'${n}'`).join(", ")}`;
}

export class FbxImporter {
    /**
     * Parses an assimp-readable scene into scene descs (mirrors
     * AssimpImporter::importInternal). Every format goes through the Default
     * mode except `.obj`, which gets OBJ mode like it does natively.
     */
    static async parseToDescs(
        bytes: Uint8Array,
        baseUrl: string,
        textureManager: TextureManager,
        options: AssimpImportOptions = {},
    ): Promise<{ meshes: SceneMeshDesc[]; materials: SceneMaterialDesc[]; materialNames: string[]; nodes: SceneNode[]; animations: AnimationChannel[]; lights: AnalyticLight[]; cameras: ImportedCamera[] }> {
        if (options.useSpecGloss && options.useMetalRough) {
            throw new RuntimeError("AssimpImporter: UseSpecGlossMaterials and UseMetalRoughMaterials are mutually exclusive");
        }
        const fileName = options.fileName ?? "scene.fbx";
        const importMode = fileName.toLowerCase().endsWith(".obj") ? ImportMode.OBJ : ImportMode.Default;
        // MetalRough everywhere except OBJ, unless a flag says otherwise.
        const shadingModel =
            options.useSpecGloss || (importMode === ImportMode.OBJ && !options.useMetalRough) ? ShadingModel.SpecGloss : ShadingModel.MetalRough;

        // AssimpImporter::importInternal's flags and component removal.
        let flags = kTargetRealtimeMaxQuality | aiProcess.FlipUVs | aiProcess.RemoveComponent;
        flags &= ~(aiProcess.CalcTangentSpace | aiProcess.FindDegenerates | aiProcess.OptimizeGraph | aiProcess.RemoveRedundantMaterials | aiProcess.SplitLargeMeshes);
        if (options.dontMergeMeshes) flags &= ~aiProcess.OptimizeMeshes;
        // aiComponent_COLORS | aiComponent_TEXCOORDSn(1..7) (n = 7 shifts out of 32 bits), plus tangents.
        let removeComponents = 0x8;
        for (let layer = 1; layer < 7; layer++) removeComponents |= 1 << (layer + 25);
        if (!options.useOriginalTangentSpace) removeComponents |= 0x4;
        const json = await assimpImport([{ name: fileName, bytes }, ...(options.extraFiles ?? [])], flags, removeComponents, "FbxImporter");

        // Textures (loaded per unique path; slot decides sRGB like loadMaterialTexture).
        const textureIDs = new Map<string, number>();
        // Fetch + decode run concurrently (a few at a time); registration below stays in load order,
        // so texture IDs match a sequential load.
        const decodes = new Map<string, Promise<DecodedTexture>>();
        let inFlight = 0;
        const waiting: (() => void)[] = [];
        const limited = async <T>(job: () => Promise<T>): Promise<T> => {
            if (inFlight >= 8) await new Promise<void>((resolve) => waiting.push(resolve));
            inFlight++;
            try {
                return await job();
            } finally {
                inFlight--;
                waiting.shift()?.();
            }
        };
        const textureKey = (path: string, slotSrgb: boolean) => {
            const srgb = slotSrgb && !options.assumeLinearSpaceTextures;
            const norm = path.replace(/\\/g, "/");
            return { norm, srgb, key: `${norm}|${srgb}` };
        };
        const decodeTexture = (path: string, slotSrgb: boolean): Promise<DecodedTexture> => {
            const { norm, srgb, key } = textureKey(path, slotSrgb);
            let pending = decodes.get(key);
            if (!pending) {
                pending = limited(() => fetchAndDecode(norm, srgb));
                decodes.set(key, pending);
            }
            return pending;
        };
        const loadTexture = async (path: string, slotSrgb: boolean): Promise<number | undefined> => {
            const { key } = textureKey(path, slotSrgb);
            if (textureIDs.has(key)) return textureIDs.get(key);
            const decoded = await decodeTexture(path, slotSrgb);
            const id = textureManager.addTexture(decoded);
            textureIDs.set(key, id);
            return id;
        };
        const fetchAndDecode = (norm: string, srgb: boolean) => fetchAndDecodeTexture(baseUrl, norm, srgb);

        // Helper to pack separate OBJ/FBX roughness + metallic maps into one linear MetalRough texture (reuses if identical).
        const packedMetalRoughIDs = new Map<string, number>();
        const packMetalRoughFiles = async (roughFile: string | undefined, metalFile: string | undefined): Promise<number | undefined> => {
            if (!roughFile && !metalFile) return undefined;
            if (roughFile && metalFile && roughFile === metalFile) return loadTexture(roughFile, false);
            const key = `${roughFile ?? ""}|${metalFile ?? ""}`;
            if (packedMetalRoughIDs.has(key)) return packedMetalRoughIDs.get(key);
            const [rDec, mDec] = await Promise.all([
                roughFile ? decodeTexture(roughFile, false) : Promise.resolve(undefined),
                metalFile ? decodeTexture(metalFile, false) : Promise.resolve(undefined),
            ]);
            if (!rDec && !mDec) return undefined;
            const bitmap = await combineMetalRoughBitmaps(rDec?.bitmap, mDec?.bitmap);
            const id = textureManager.addTexture({ bitmap, srgb: false });
            packedMetalRoughIDs.set(key, id);
            return id;
        };

        // Start every used material's texture fetch + decode up front (legacy + PBR texture types).
        const isObj = importMode === ImportMode.OBJ;
        const usedIndices = usedMaterialIndices(json.meshes);
        for (const [mi, mat] of json.materials.entries()) {
            if (!usedIndices.has(mi)) continue;
            for (const { aiType, slot } of kTextureMappings[importMode]) {
                const file = textureFile(mat, aiType);
                // Prefetch only: the failure is rethrown where loadTexture awaits the same promise.
                if (file) decodeTexture(file, getTextureSlotSrgb(MaterialType.Standard, shadingModel, slot) ?? false).catch(() => undefined);
            }
            for (const [aiType, srgb] of [
                [aiTextureType.BASE_COLOR, true],
                [aiTextureType.EMISSION_COLOR, true],
                [aiTextureType.NORMAL_CAMERA, false],
                [aiTextureType.NORMALS, false],
                [aiTextureType.METALNESS, false],
                [aiTextureType.DIFFUSE_ROUGHNESS, false],
                [aiTextureType.AMBIENT_OCCLUSION, false],
            ] as const) {
                const file = textureFile(mat, aiType);
                if (file) void decodeTexture(file, srgb);
            }
        }

        // Materials (createMaterial; supports OBJ/MTL PBR, FBX PBR, and legacy Default/OBJ modes, A216).
        const materials: SceneMaterialDesc[] = [];
        const materialNames: string[] = [];
        for (const [mi, mat] of json.materials.entries()) {
            // A material no mesh references loads no textures (A249 N2).
            const used = usedIndices.has(mi);
            const built = await buildAssimpMaterialDesc(
                mat,
                isObj,
                shadingModel,
                Boolean(options.useSpecGloss),
                used ? loadTexture : async () => undefined,
                used ? packMetalRoughFiles : async () => undefined,
            );
            materialNames.push(built.name);
            materials.push(built.desc);
        }

        // Node hierarchy -> mesh instances (aiMatrix4x4 is row-major).
        const meshDescs: SceneMeshDesc[] = [];
        const meshVertices = new Map<number, { vertices: StaticVertex[]; indices: Uint32Array; hasTexCrds: boolean }>();
        const getMesh = (mi: number) => {
            let cached = meshVertices.get(mi);
            if (!cached) {
                const mesh = json.meshes[mi]!;
                const count = mesh.vertices.length / 3;
                const uvs = mesh.texturecoords?.[0];
                const uvStride = mesh.numuvcomponents?.[0] ?? 2;
                // Packed f32 vertices (assimp's data is f32): large scenes stay within the JS heap.
                const data = new Float32Array(count * kPackedVertexFloats);
                for (let i = 0; i < count; i++) {
                    const o = i * kPackedVertexFloats;
                    data[o] = mesh.vertices[i * 3]!;
                    data[o + 1] = mesh.vertices[i * 3 + 1]!;
                    data[o + 2] = mesh.vertices[i * 3 + 2]!;
                    if (mesh.normals) data.set(mesh.normals.subarray(i * 3, i * 3 + 3), o + 3);
                    else data[o + 5] = 1;
                    // aiProcess_FlipUVs already flipped V.
                    if (uvs) {
                        data[o + 10] = uvs[i * uvStride]!;
                        data[o + 11] = uvs[i * uvStride + 1]!;
                    }
                }
                const vertices = createPackedVertices(count, data);
                const idx = new Uint32Array(mesh.triangles);
                cached = { vertices, indices: idx, hasTexCrds: !!uvs };
                meshVertices.set(mi, cached);
            }
            return cached;
        };

        // Retained node graph for animation (assimp channels target nodes by name).
        const nodes: SceneNode[] = [];
        const nameToNodeID = new Map<string, number>(); // the first node of a name (getFalcorNodeID(name, 0))
        const nameToNodeIDs = new Map<string, number[]>(); // every instance, for animations
        const nodeNames: string[] = [];
        const nameToWorld = new Map<string, float4x4>(); // for placing lights on their nodes
        const visit = (node: AiNode, parentWorld: float4x4, parentID: number) => {
            const local = new float4x4();
            for (let r = 0; r < 4; r++) for (let c = 0; c < 4; c++) local.set(r, c, node.transformation[r * 4 + c]!);
            const world = mulMat(parentWorld, local);
            const nodeID = nodes.length;
            nodes.push({ parent: parentID, ...(node.name ? { name: node.name } : {}), ...decomposeTRS(local) });
            nodeNames[nodeID] = node.name;
            if (node.name) {
                if (!nameToNodeID.has(node.name)) nameToNodeID.set(node.name, nodeID);
                if (!nameToWorld.has(node.name)) nameToWorld.set(node.name, world);
                nameToNodeIDs.set(node.name, [...(nameToNodeIDs.get(node.name) ?? []), nodeID]);
            }
            // SceneBuilder::addMeshInstance keeps a set of instancing nodes: a repeated mesh is one instance.
            for (const mi of new Set(node.meshes ?? [])) {
                const { vertices, indices, hasTexCrds } = getMesh(mi);
                meshDescs.push({ vertices, indices, materialID: json.meshes[mi]!.materialindex, transform: world, nodeID, tangentSpace: hasTexCrds ? "generate" : "noTexCrds" });
                skinnedDescs.push({ desc: meshDescs[meshDescs.length - 1]!, mi });
            }
            for (const child of node.children ?? []) visit(child, world, nodeID);
        };
        // Deferred skin attach: bone->node lookup needs the full node graph first.
        const skinnedDescs: { desc: SceneMeshDesc; mi: number }[] = [];
        visit(json.rootnode, float4x4.identity(), -1);
        if (meshDescs.length === 0) throw new RuntimeError("FbxImporter: no triangle meshes found");

        // Skinning: assjson bones carry a node name, mesh-space inverse-bind
        // (offsetmatrix, row-major) and [vertexId, weight] lists. Build one
        // SkinDesc per skinned mesh (top-4 influences per vertex, renormalized)
        // — the same CPU linear-blend path glTF skins use in Scene.animate().
        const skinCache = new Map<number, SkinDesc | undefined>();
        const buildSkin = (mi: number): SkinDesc | undefined => {
            if (skinCache.has(mi)) return skinCache.get(mi);
            const bones = json.meshes[mi]!.bones;
            const vertCount = json.meshes[mi]!.vertices.length / 3;
            let skin: SkinDesc | undefined;
            if (bones && bones.length > 0) {
                const influences: { bone: number; weight: number }[][] = Array.from({ length: vertCount }, () => []);
                bones.forEach((bone, bi) => {
                    for (const [vid, w] of bone.weights) if (w > 0 && influences[vid]) influences[vid]!.push({ bone: bi, weight: w });
                });
                const boneIDs = new Uint32Array(vertCount * 4);
                const weights = new Float32Array(vertCount * 4);
                for (let v = 0; v < vertCount; v++) {
                    const inf = influences[v]!.sort((a, b) => b.weight - a.weight).slice(0, 4);
                    const sum = inf.reduce((s, x) => s + x.weight, 0) || 1;
                    for (let k = 0; k < inf.length; k++) {
                        boneIDs[v * 4 + k] = inf[k]!.bone;
                        weights[v * 4 + k] = inf[k]!.weight / sum;
                    }
                }
                skin = {
                    boneNodeIDs: bones.map((b) => nameToNodeID.get(b.name) ?? 0),
                    inverseBind: bones.map((b) => {
                        const m = new float4x4();
                        for (let r = 0; r < 4; r++) for (let c = 0; c < 4; c++) m.set(r, c, b.offsetmatrix[r * 4 + c]!);
                        return m;
                    }),
                    boneIDs,
                    weights,
                };
            }
            skinCache.set(mi, skin);
            return skin;
        };
        for (const { desc, mi } of skinnedDescs) {
            const skin = buildSkin(mi);
            if (skin) desc.skin = skin;
        }

        // createAnimation: one Animation per assimp node-anim and node instance, with keyframes merged as natively
        // (the next time is the latest pending key; a track only takes a key at that exact time).
        const animations: AnimationChannel[] = [];
        // Clip ordinal mirrors native (one Animation per assimp node-anim, in
        // order) so pyscene `sceneBuilder.animations[i]` behavior writes land.
        let clip = 0;
        for (const anim of json.animations ?? []) {
            const tps = anim.tickspersecond && anim.tickspersecond > 0 ? anim.tickspersecond : 25;
            const duration = (anim.duration ?? 0) / tps;
            for (const ch of anim.channels ?? []) {
                const thisClip = clip++; // count every node-anim (native creates an Animation even for unmatched nodes)
                const instances = nameToNodeIDs.get(ch.name);
                if (!instances) continue;
                // resetNegativeKeyframeTimes: a negative first key moves to 0.
                const tracks = [ch.positionkeys ?? [], ch.rotationkeys ?? [], ch.scalingkeys ?? []].map((keys) => keys.map((k, i) => [i === 0 && k[0] < 0 ? 0 : k[0], k[1]] as AiKey));
                const idx = [0, 0, 0];
                let translation = new float3(0, 0, 0), rotation = quatf.identity(), scaling = new float3(1, 1, 1);
                const keyframes: { time: number; translation: float3; rotation: quatf; scaling: float3 }[] = [];
                for (let done = false; !done; ) {
                    let time = -Number.MAX_VALUE;
                    tracks.forEach((keys, t) => idx[t]! < keys.length && (time = Math.max(time, keys[idx[t]!]![0])));
                    const take = (t: number) => {
                        const keys = tracks[t]!;
                        if (idx[t]! >= keys.length) return true;
                        const k = keys[idx[t]!]!;
                        if (k[0] === time) {
                            const v = k[1];
                            if (t === 0) translation = new float3(v[0]!, v[1]!, v[2]!);
                            else if (t === 1) rotation = new quatf(v[1]!, v[2]!, v[3]!, v[0]!); // assimp [w,x,y,z]
                            else scaling = new float3(v[0]!, v[1]!, v[2]!);
                            idx[t]!++;
                        }
                        return idx[t]! >= keys.length;
                    };
                    done = take(0);
                    done = take(1) && done;
                    done = take(2) && done;
                    keyframes.push({ time: time / tps, translation, rotation, scaling });
                }
                instances.forEach((nodeID, j) => {
                    const ka = new KeyframeAnimation(`${ch.name}.${j}`, nodeID, duration);
                    for (const k of keyframes) ka.addKeyframe({ ...k });
                    animations.push({ nodeID, path: "transform", times: new Float32Array([0, duration]), values: new Float32Array(0), interp: "LINEAR", clip: thisClip, keyframes: ka });
                });
            }
        }

        // Cameras (createCameras): the pose is the aiCamera's local one; an animated camera node
        // drives it through a local child node holding the camera's view matrix.
        const cameras: ImportedCamera[] = [];
        for (const C of json.cameras ?? []) {
            const v = (a: number[] | undefined, d: float3) => (a ? new float3(a[0]!, a[1]!, a[2]!) : d);
            const position = v(C.position, new float3(0, 0, 0));
            const look = v(C.lookat, new float3(0, 0, -1));
            const cam = new Camera(C.name);
            cam.setPosition(position);
            cam.setUpVector(v(C.up, new float3(0, 1, 0)));
            cam.setTarget(new float3(look.x + position.x, look.y + position.y, look.z + position.z));
            const imported: ImportedCamera = {
                name: C.name,
                // FBX keeps a fixed 35mm focal length (native backwards compatibility).
                pose: { position, target: cam.getTarget(), up: cam.getUpVector(), focalLength: 35, depthRange: [C.clipplanenear ?? 0.1, C.clipplanefar ?? 1000] },
                aspectRatio: C.aspect || undefined,
            };
            const nodeID = nameToNodeID.get(C.name);
            const nodeWorld = nameToWorld.get(C.name);
            if (nodeWorld && !(nodeID !== undefined && animations.some((a) => a.nodeID === nodeID))) {
                // Static cameras too take their node's transform (Camera::updateFromAnimation of
                // the node world * the camera's local view-matrix node): up, -forward, position columns.
                const g = mulMat(nodeWorld, cam.getViewMatrix());
                const pos = new float3(g.get(0, 3), g.get(1, 3), g.get(2, 3));
                imported.pose.position = pos;
                imported.pose.up = new float3(g.get(0, 1), g.get(1, 1), g.get(2, 1));
                imported.pose.target = new float3(pos.x - g.get(0, 2), pos.y - g.get(1, 2), pos.z - g.get(2, 2));
            }
            if (nodeID !== undefined && animations.some((a) => a.nodeID === nodeID)) {
                // setNodeInterpolationMode(kCameraInterpolationMode = Linear, kCameraEnableWarping = true).
                for (const a of animations) if (a.nodeID === nodeID && a.keyframes) a.keyframes.enableWarping = true;
                imported.nodeID = nodes.length;
                nodes.push({ parent: nodeID, ...decomposeTRS(cam.getViewMatrix()) });
                // fixFbxCameraAnimation: the animation already holds the pivot helpers' transforms.
                const prefix = `${C.name}_$AssimpFbx$_`;
                for (let p = nodes[nodeID]!.parent; p >= 0 && nodeNames[p]?.startsWith(prefix); p = nodes[p]!.parent) Object.assign(nodes[p]!, decomposeTRS(float4x4.identity()));
            }
            cameras.push(imported);
        }

        // Analytic lights (directional/point/spot/area), placed by their node's world transform (A216).
        const lights = buildAssimpLights(json.lights ?? [], nameToWorld, fileName.toLowerCase().endsWith(".fbx"));

        const unusedReport = unusedMaterialReport(materialNames, usedIndices);
        if (unusedReport) Logger.warning(unusedReport);
        // Natively a material enters the scene only when createMeshes adds a mesh using it, in aiScene
        // mesh order (instanced or not); assimp's unused ones (OBJ's DefaultMaterial) never do.
        const remap = new Map<number, number>();
        const usedMaterials: SceneMaterialDesc[] = [];
        const usedNames: string[] = [];
        for (const mesh of json.meshes) {
            if (mesh.triangles.length === 0 || remap.has(mesh.materialindex)) continue;
            remap.set(mesh.materialindex, usedMaterials.length);
            usedMaterials.push(materials[mesh.materialindex]!);
            usedNames.push(materialNames[mesh.materialindex]!);
        }
        for (const mesh of meshDescs) mesh.materialID = remap.get(mesh.materialID)!;
        return { meshes: meshDescs, materials: usedMaterials, materialNames: usedNames, nodes, animations, lights, cameras };
    }

    /** Parses a single mesh asset (.obj/.ply/etc. via assimp) into one merged
     *  TriangleMesh, for TriangleMesh.createFromFile(). Mirrors native
     *  TriangleMesh::createFromFile postprocessing: node transforms baked
     *  (aiProcess_PreTransformVertices), V flipped (aiProcess_FlipUVs), and
     *  missing normals generated — flat per-face by default, smooth when
     *  smoothNormals is set (aiProcess_GenNormals / GenSmoothNormals).
     *  Materials are ignored (the caller assigns its own material/instance).
     *  `filename` must keep the real extension so assimp picks the right importer. */
    static async parseMeshOnly(bytes: Uint8Array, filename: string, smoothNormals = false, joinIdenticalVertices = false): Promise<{ vertices: StaticVertex[]; indices: Uint32Array }> {
        // TriangleMesh::createFromFile's flags (ImportFlags GenSmoothNormals / JoinIdenticalVertices).
        const flags = aiProcess.FlipUVs | aiProcess.Triangulate | aiProcess.PreTransformVertices | (smoothNormals ? aiProcess.GenSmoothNormals : aiProcess.GenNormals) | (joinIdenticalVertices ? aiProcess.JoinIdenticalVertices : 0);
        const json = await assimpImport([{ name: filename.split("/").pop()!, bytes }], flags, 0, `TriangleMesh.createFromFile('${filename}')`);

        // Bake node transforms (native aiProcess_PreTransformVertices).
        const meshWorld = new Map<number, float4x4>();
        const visit = (node: AiNode, parentWorld: float4x4) => {
            const local = new float4x4();
            for (let r = 0; r < 4; r++) for (let c = 0; c < 4; c++) local.set(r, c, node.transformation[r * 4 + c]!);
            const world = mulMat(parentWorld, local);
            for (const mi of node.meshes ?? []) meshWorld.set(mi, world);
            for (const child of node.children ?? []) visit(child, world);
        };
        if (json.rootnode) visit(json.rootnode, float4x4.identity());

        const vertices: StaticVertex[] = [];
        const indices: number[] = [];
        (json.meshes ?? []).forEach((mesh, mi) => {
            const base = vertices.length;
            const count = mesh.vertices.length / 3;
            const uvs = mesh.texturecoords?.[0];
            const uvStride = mesh.numuvcomponents?.[0] ?? 2;
            const world = meshWorld.get(mi) ?? float4x4.identity();
            for (let i = 0; i < count; i++) {
                const p = transformPoint(world, new float3(mesh.vertices[i * 3]!, mesh.vertices[i * 3 + 1]!, mesh.vertices[i * 3 + 2]!));
                const n = mesh.normals
                    ? normalize3(transformVector(world, new float3(mesh.normals[i * 3]!, mesh.normals[i * 3 + 1]!, mesh.normals[i * 3 + 2]!)))
                    : new float3(0, 0, 1); // regenerated below when absent
                vertices.push({
                    position: p,
                    normal: n,
                    tangent: new float4(0, 0, 0, 0),
                    // aiProcess_FlipUVs already flipped V.
                    texCrd: uvs ? new float2(uvs[i * uvStride]!, uvs[i * uvStride + 1]!) : new float2(0, 0),
                });
            }
            for (const i of mesh.triangles) indices.push(base + i);
        });
        if (vertices.length === 0) throw new RuntimeError(`TriangleMesh.createFromFile('${filename}'): no geometry`);

        // aiProcess_GenNormals / GenSmoothNormals normally leave none missing; kept as a fallback.
        const missingNormals = (json.meshes ?? []).some((m) => !m.normals);
        let idx = new Uint32Array(indices);
        if (missingNormals && !smoothNormals) {
            // Flat per-face normals (aiProcess_GenNormals): split vertices per face.
            const flat: StaticVertex[] = [];
            for (let f = 0; f < idx.length; f += 3) {
                const [a, b, c] = [vertices[idx[f]!]!, vertices[idx[f + 1]!]!, vertices[idx[f + 2]!]!];
                const n = normalize3(cross(sub3(b.position, a.position), sub3(c.position, a.position)));
                for (const v of [a, b, c]) flat.push(copyVertex(v, { normal: n }));
            }
            vertices.length = 0;
            vertices.push(...flat);
            idx = new Uint32Array(flat.length);
            for (let i = 0; i < flat.length; i++) idx[i] = i;
        } else if (missingNormals) {
            // Smooth normals (aiProcess_GenSmoothNormals): area-weighted average
            // over the faces sharing each vertex (assimp already joined
            // identical vertices).
            const acc = vertices.map(() => new float3(0, 0, 0));
            for (let f = 0; f < idx.length; f += 3) {
                const [a, b, c] = [idx[f]!, idx[f + 1]!, idx[f + 2]!];
                const n = cross(sub3(vertices[b]!.position, vertices[a]!.position), sub3(vertices[c]!.position, vertices[a]!.position));
                for (const vi of [a, b, c]) acc[vi] = add3(acc[vi]!, n);
            }
            vertices.forEach((v, i) => (v.normal = normalize3(acc[i]!)));
        }
        // Tangents come from SceneBuilder, as for any TriangleMesh.
        return { vertices, indices: idx };
    }
}
