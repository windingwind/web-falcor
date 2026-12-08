/**
 * glTF 2.0 importer (Scene/Importer) — the web-native scene format
 * (native Falcor loads the same files via Assimp, enabling oracle comparison).
 *
 * v1 scope: static triangle meshes (POSITION/NORMAL/TANGENT/TEXCOORD_0,
 * u16/u32 indices), node-hierarchy transforms, pbrMetallicRoughness factors.
 * Textures land with the TextureManager packing work; skinning in M7.
 */

import { selectGltfAnimationIndices, type GltfAnimationSelection } from "./GltfAnimationSelection.js";
import { parseGltfSampler, type GltfSampler } from "./GltfSampler.js";
import { decodeGltfTextureImage, type GltfDecodedTexture } from "./GltfTextureImage.js";
import { KTX2UnsupportedError } from "./KTX2Loader.js";
import {
    buildGltfMaterials,
    planGltfMaterialUv,
    applyGltfMaterialUvTransform,
    type GltfMaterialInput,
    type VolumeAbsorptionMode,
} from "./GltfMaterialTextures.js";

import type { Device } from "../../Core/API/Device.js";
import { Scene, type SceneMaterialDesc, type SceneMeshDesc } from "../Scene.js";
import { float2, float3, float4, normalize3 } from "../../Utils/Math/Vector.js";
import { float4x4, mulMat, matrixFromTranslation, matrixFromScaling, transformPoint, transformVector } from "../../Utils/Math/Matrix.js";
import { matrixFromQuat, quatf } from "../../Utils/Math/Quaternion.js";
import { RuntimeError } from "../../Core/Error.js";
import { Logger } from "../../Utils/Logger.js";
import { checkAngularDiameterDeg, checkLightRadius } from "../LightSize.js";
import { LightType, SpotFalloff, createPackedVertices, kPackedVertexFloats, type AnalyticLight, type StaticVertex } from "../SceneData.js";
import { decomposeTRS, type SceneNode, type AnimationChannel, type AnimationPath, type SkinDesc, type MorphDesc, type WeightTrack } from "../Animation/SceneAnimation.js";
import { validateLightPropertyTrack, type LightPropertyAnimation, type LightPropertyTrack } from "../Animation/LightAnimation.js";
import {
    AnimatedMaterialProperty,
    validateCameraPropertyTrack,
    validateMaterialPropertyTrack,
    type CameraPropertyAnimation,
    type CameraPropertyTrack,
    type MaterialPropertyAnimation,
    type MaterialPropertyTrack,
} from "../Animation/PointerAnimation.js";
import { parseAnimationPointer } from "./GltfAnimationPointer.js";
import { TextureManager } from "../Material/TextureManager.js";
import { Camera, fovYToFocalLength } from "../Camera/Camera.js";

interface GltfLight {
    name?: string;
    type: "point" | "directional" | "spot";
    color?: number[];
    intensity?: number;
    range?: number;
    spot?: { innerConeAngle?: number; outerConeAngle?: number };
    /**
     * A401: light size recorded by the scene (KHR_lights_punctual has none, so the importer does not guess one). `radius` (scene
     * units) for point and spot lights, `angularDiameterDeg` (degrees, full angle, Blender's sun angle) for directional lights; absent = 0 (see LightSize.ts).
     */
    extras?: { radius?: number; angularDiameterDeg?: number };
}

interface GltfJson {
    asset: { version: string };
    extensionsUsed?: string[];
    extensionsRequired?: string[];
    scene?: number;
    scenes?: { nodes: number[] }[];
    nodes?: {
        name?: string;
        mesh?: number;
        skin?: number;
        camera?: number;
        children?: number[];
        matrix?: number[];
        translation?: number[];
        rotation?: number[];
        scale?: number[];
        weights?: number[];
        extensions?: {
            KHR_lights_punctual?: { light: number };
            EXT_mesh_gpu_instancing?: { attributes?: Record<string, number> };
        };
    }[];
    extensions?: { KHR_lights_punctual?: { lights: GltfLight[] } };
    skins?: { joints: number[]; inverseBindMatrices?: number }[];
    animations?: {
        name?: string;
        channels: { target: { node?: number; path: string; extensions?: { KHR_animation_pointer?: { pointer: string } } }; sampler: number }[];
        samplers: { input: number; output: number; interpolation?: string }[];
    }[];
    meshes?: { primitives: GltfPrimitive[]; weights?: number[] }[];
    accessors?: { bufferView?: number; byteOffset?: number; componentType: number; count: number; type: string; normalized?: boolean }[];
    bufferViews?: { buffer: number; byteOffset?: number; byteLength: number; byteStride?: number }[];
    buffers?: { uri?: string; byteLength: number }[];
    materials?: GltfMaterialInput[];
    samplers?: GltfSampler[];
    textures?: {
        source?: number;
        sampler?: number;
        extensions?: {
            EXT_texture_webp?: { source?: number };
            MSFT_texture_dds?: { source?: number };
            KHR_texture_basisu?: { source?: number };
        };
    }[];
    images?: { uri?: string; bufferView?: number; mimeType?: string }[];
    cameras?: {
        name?: string;
        type?: string;
        perspective?: { yfov?: number; aspectRatio?: number; znear?: number; zfar?: number };
        orthographic?: { xmag?: number; ymag?: number; znear?: number; zfar?: number };
    }[];
}

/** Camera pose extracted from a glTF camera node (bind pose). */
export interface GltfCameraPose {
    position: float3;
    target: float3;
    up: float3;
    focalLength: number;
    /** Near/far planes, when the importer provides them. */
    depthRange?: [number, number];
    /** Depth of field and film size, when the importer provides them (USD cameras). */
    focalDistance?: number;
    apertureRadius?: number;
    frameWidth?: number;
    frameHeight?: number;
    /** Orthographic half-extents in world units (glTF 2.0 `camera.orthographic`). */
    orthographic?: { xmag: number; ymag: number };
    /** KHR_animation_pointer tracks targeting this camera's lens/frustum parameters. */
    propertyAnimation?: CameraPropertyAnimation;
    name?: string;
}

/** One imported glTF camera node (matches SceneBuilder's ImportedCamera shape). */
export interface GltfImportedCamera {
    name: string;
    pose: GltfCameraPose;
    aspectRatio?: number;
    nodeID?: number;
}

interface GltfPrimitive {
    attributes: Record<string, number>;
    indices?: number;
    material?: number;
    mode?: number;
    targets?: Record<string, number>[]; // morph targets (POSITION/NORMAL deltas)
    extensions?: { KHR_draco_mesh_compression?: { bufferView: number; attributes: Record<string, number> } };
}

/** Decodes a primitive's `KHR_draco_mesh_compression` payload into plain arrays. */
async function decodeDracoPrimitive(
    json: { bufferViews?: { buffer: number; byteOffset?: number; byteLength: number }[] },
    buffers: Uint8Array[],
    ext: { bufferView: number; attributes: Record<string, number> },
) {
    const { decodeDracoMesh } = await import("./DracoDecoder.js");
    const view = json.bufferViews![ext.bufferView]!;
    const buffer = buffers[view.buffer]!;
    const start = buffer.byteOffset + (view.byteOffset ?? 0);
    return decodeDracoMesh(new Uint8Array(buffer.buffer, start, view.byteLength), ext.attributes);
}

const kComponentSize: Record<number, number> = { 5120: 1, 5121: 1, 5122: 2, 5123: 2, 5125: 4, 5126: 4 };
const kTypeComponents: Record<string, number> = { SCALAR: 1, VEC2: 2, VEC3: 3, VEC4: 4, MAT4: 16 };
/** Bone influences per vertex: glTF's JOINTS_0/WEIGHTS_0 are VEC4 (Scene::kMaxBonesPerVertex). */
const kMaxBonesPerVertex = 4;

/** Opt-in controls for one glTF import; unspecified clip keeps legacy behavior. */
export interface GltfImportOptions {
    readonly assumeLinearSpaceTextures?: boolean;
    readonly useOriginalTangentSpace?: boolean;
    readonly animationClip?: GltfAnimationSelection;
    /** Formula for KHR_materials_volume absorption ('Cycles' default or 'GltfSpec'). */
    readonly volumeAbsorptionMode?: VolumeAbsorptionMode;
    /** Per-material-name nested dielectric priority (integer in [0, 15]). */
    readonly nestedPriorities?: Readonly<Record<string, number>>;
}

/**
 * glTF 2.0 extensions fully implemented by GltfImporter.
 * Note: KHR_texture_basisu is intentionally NOT listed here because Basis Universal (ETC1S/UASTC)
 * transcoding is not yet bundled; assets listing it in `extensionsRequired` fail per glTF 2.0 spec,
 * while assets listing it only in `extensionsUsed` fall back to MSFT_texture_dds or core `source`.
 */
export const kSupportedGltfExtensions = new Set<string>([
    "KHR_draco_mesh_compression",
    "KHR_mesh_quantization",
    "KHR_lights_punctual",
    "KHR_animation_pointer",
    "KHR_texture_transform",
    "KHR_materials_emissive_strength",
    "KHR_materials_unlit",
    "KHR_materials_ior",
    "KHR_materials_specular",
    "KHR_materials_pbrSpecularGlossiness",
    "KHR_materials_clearcoat",
    "KHR_materials_sheen",
    "KHR_materials_anisotropy",
    "KHR_materials_transmission",
    "KHR_materials_volume",
    "KHR_materials_diffuse_transmission",
    "KHR_materials_iridescence",
    "KHR_materials_dispersion",
    "EXT_mesh_gpu_instancing",
    "EXT_texture_webp",
    "MSFT_texture_dds",
]);

/** Validates glTF 2.0 `extensionsRequired`; throws RuntimeError if any required extension is unsupported (R7). */
export function validateGltfExtensionsRequired(extensionsRequired?: readonly string[]): void {
    if (!extensionsRequired || extensionsRequired.length === 0) return;
    const unsupported = extensionsRequired.filter((ext) => !kSupportedGltfExtensions.has(ext));
    if (unsupported.length > 0) {
        throw new RuntimeError(`GltfImporter: unsupported required glTF extension(s): ${unsupported.join(", ")}`);
    }
}

export class GltfImporter {
    /** Imports a .gltf (JSON, embedded/external buffers) or .glb from a URL. */
    static async importFromUrl(device: Device, url: string, lights: AnalyticLight[] = [], options: GltfImportOptions = {}): Promise<Scene> {
        const response = await fetch(url);
        if (!response.ok) throw new RuntimeError(`GltfImporter: failed to fetch '${url}' (${response.status})`);
        const bytes = new Uint8Array(await response.arrayBuffer());
        return GltfImporter.importFromBytes(device, bytes, url, lights, options);
    }

    static async importFromBytes(
        device: Device,
        bytes: Uint8Array,
        baseUrl = "",
        lights: AnalyticLight[] = [],
        options: GltfImportOptions = {},
    ): Promise<Scene> {
        const textureManager = new TextureManager();
        const parsed = await GltfImporter.parseToDescs(bytes, baseUrl, textureManager, options);
        // Tangents matter for normal maps and for KHR_materials_anisotropy (its direction lives in the tangent plane):
        // without a TANGENT attribute both use generated MikkTSpace tangents, as glTF requires.
        if (parsed.materials.some((material) => material.basic.texNormalMap !== undefined || material.extension?.anisotropy !== undefined)) {
            // The direct importer must use the same seam/skeleton remapping as
            // SceneBuilder, rather than the placeholder tangent in parsed data.
            const { SceneBuilderBridge, SceneBuilderFlags } = await import("../SceneBuilder.js");
            const builder = new SceneBuilderBridge(
                options.useOriginalTangentSpace ? SceneBuilderFlags.UseOriginalTangentSpace : SceneBuilderFlags.Default,
            );
            await builder.prepareImportedMeshTangents(parsed.meshes);
        }
        await Scene.prepareEmissiveTextures(device, parsed.materials, textureManager);
        const scene = new Scene(device, parsed.meshes, parsed.materials, [...lights, ...parsed.lights], textureManager, [], parsed.nodes, parsed.animations, parsed.cameraNodeID, parsed.weightTracks);
        scene.importNotes = parsed.importNotes;
        const importedCameras = parsed.cameras && parsed.cameras.length > 0
            ? parsed.cameras
            : parsed.camera
                ? [{ name: parsed.camera.name ?? "", pose: parsed.camera, nodeID: parsed.cameraNodeID }]
                : [];
        if (importedCameras.length > 0) {
            const cameraList = importedCameras.map(({ name, pose, aspectRatio }) => {
                const cam = new Camera(name);
                cam.setPosition(pose.position);
                cam.setTarget(pose.target);
                cam.setUpVector(pose.up);
                cam.setFocalLength(pose.focalLength);
                if (pose.depthRange) cam.setDepthRange(...pose.depthRange);
                if (pose.orthographic) cam.setOrthographic(pose.orthographic.xmag, pose.orthographic.ymag);
                else if (aspectRatio) cam.setAspectRatio(aspectRatio);
                if (pose.propertyAnimation) {
                    cam.propertyAnimation = pose.propertyAnimation;
                    cam.hasAnimation = true;
                }
                return cam;
            });
            const animatedIndex = importedCameras.findIndex((c) => c.nodeID !== undefined);
            scene.setCameraList(cameraList, 0, Math.max(animatedIndex, 0));
        }
        return scene;
    }

    /** Parses glTF into scene descriptors without constructing GPU resources
     *  (shared by importFromBytes and the pyscene SceneBuilder bridge). */
    static async parseToDescs(
        bytes: Uint8Array,
        baseUrl = "",
        textureManager = new TextureManager(),
        options: GltfImportOptions = {},
    ): Promise<{ meshes: SceneMeshDesc[]; materials: SceneMaterialDesc[]; nodes: SceneNode[]; animations: AnimationChannel[]; lights: AnalyticLight[]; cameraNodeID?: number; camera?: GltfCameraPose; cameras?: GltfImportedCamera[]; weightTracks: WeightTrack[]; importNotes: Record<string, number> }> {
        const rawOpts = options as Record<string, unknown>;
        if ("importSpecular" in rawOpts) {
            throw new Error("GltfImporter: 'importSpecular' was removed (KHR_materials_specular is always mapped). Remove this option.");
        }
        if ("importTransmission" in rawOpts) {
            throw new Error("GltfImporter: 'importTransmission' was removed (KHR_materials_transmission is always mapped). Remove this option.");
        }
        let json: GltfJson;
        let binChunk: Uint8Array | null = null;

        if (bytes[0] === 0x67 && bytes[1] === 0x6c && bytes[2] === 0x54 && bytes[3] === 0x46) {
            // GLB container: 12-byte header, then chunks (JSON, BIN).
            const dv = new DataView(bytes.buffer, bytes.byteOffset);
            let offset = 12;
            let jsonText = "";
            while (offset < bytes.byteLength) {
                const chunkLength = dv.getUint32(offset, true);
                const chunkType = dv.getUint32(offset + 4, true);
                const chunk = bytes.subarray(offset + 8, offset + 8 + chunkLength);
                if (chunkType === 0x4e4f534a) jsonText = new TextDecoder().decode(chunk);
                else if (chunkType === 0x004e4942) binChunk = chunk;
                offset += 8 + chunkLength + ((4 - (chunkLength % 4)) % 4);
            }
            json = JSON.parse(jsonText);
        } else {
            json = JSON.parse(new TextDecoder().decode(bytes));
        }

        // glTF 2.0 spec §3.12: fail immediately if any extension in extensionsRequired is unsupported.
        validateGltfExtensionsRequired(json.extensionsRequired);

        // Resolve buffers (GLB bin chunk, data: URIs, or relative fetches).
        const buffers: Uint8Array[] = [];
        for (const buf of json.buffers ?? []) {
            if (!buf.uri) {
                if (!binChunk) throw new RuntimeError("GltfImporter: buffer without uri and no GLB bin chunk");
                buffers.push(binChunk);
            } else if (buf.uri.startsWith("data:")) {
                const base64 = buf.uri.slice(buf.uri.indexOf(",") + 1);
                const bin = atob(base64);
                const out = new Uint8Array(bin.length);
                for (let i = 0; i < bin.length; i++) out[i] = bin.charCodeAt(i);
                buffers.push(out);
            } else {
                const bufUrl = new URL(buf.uri, new URL(baseUrl, "http://x/")).pathname;
                const res = await fetch(bufUrl);
                if (!res.ok) throw new RuntimeError(`GltfImporter: failed to fetch buffer '${bufUrl}'`);
                buffers.push(new Uint8Array(await res.arrayBuffer()));
            }
        }

        /** Quantized attributes arrive as integers; downstream code wants floats. */
        const toFloats = (data: Float32Array | Uint32Array): Float32Array => (data instanceof Float32Array ? data : Float32Array.from(data));

        const readAccessor = (index: number): Float32Array | Uint32Array => {
            const acc = json.accessors![index]!;
            const view = json.bufferViews![acc.bufferView!]!;
            const buffer = buffers[view.buffer]!;
            const components = kTypeComponents[acc.type]!;
            const compSize = kComponentSize[acc.componentType]!;
            const stride = view.byteStride ?? components * compSize;
            const base = buffer.byteOffset + (view.byteOffset ?? 0) + (acc.byteOffset ?? 0);

            const dv = new DataView(buffer.buffer);
            // Reads one component in its declared type. Signed types matter for
            // KHR_mesh_quantization, which stores normals/uvs as byte/short.
            const component = (at: number): number => {
                switch (acc.componentType) {
                    case 5126: return dv.getFloat32(at, true); // float
                    case 5125: return dv.getUint32(at, true); // unsigned int
                    case 5123: return dv.getUint16(at, true); // unsigned short
                    case 5122: return dv.getInt16(at, true); // short
                    case 5121: return dv.getUint8(at); // unsigned byte
                    case 5120: return dv.getInt8(at); // byte
                    default: throw new RuntimeError(`glTF: unsupported componentType ${acc.componentType}`);
                }
            };
            // Normalized integers map onto [0,1] or [-1,1] (glTF 3.11 / KHR_mesh_quantization).
            const normalize = (v: number): number => {
                switch (acc.componentType) {
                    case 5121: return v / 255;
                    case 5123: return v / 65535;
                    case 5120: return Math.max(v / 127, -1);
                    case 5122: return Math.max(v / 32767, -1);
                    default: return v;
                }
            };

            if (acc.componentType === 5126 || acc.normalized) {
                const out = new Float32Array(acc.count * components);
                for (let i = 0; i < acc.count; i++) {
                    for (let c = 0; c < components; c++) {
                        const raw = component(base + i * stride + c * compSize);
                        out[i * components + c] = acc.normalized ? normalize(raw) : raw;
                    }
                }
                return out;
            }
            const out = new Uint32Array(acc.count * components);
            for (let i = 0; i < acc.count; i++) {
                for (let c = 0; c < components; c++) out[i * components + c] = component(base + i * stride + c * compSize);
            }
            return out;
        };

        // Decode images -> TextureManager (baseColor textures are sRGB).
        // Each image is an independent fetch + decode, so they run concurrently;
        // registration stays in declaration order, which keeps texture IDs (and
        // the material handles built from them) independent of completion order.
        const loadImageBlob = async (imgIndex: number, texIndex: number): Promise<{ blob: Blob; label: string }> => {
            const img = json.images![imgIndex]!;
            let blob: Blob;
            if (img.uri?.startsWith("data:")) {
                const comma = img.uri.indexOf(",");
                const header = img.uri.slice(5, comma);
                const dataMime = header.split(";")[0]?.trim() || undefined;
                const b64 = img.uri.slice(comma + 1);
                const bin = atob(b64);
                const bytesArr = new Uint8Array(bin.length);
                for (let i = 0; i < bin.length; i++) bytesArr[i] = bin.charCodeAt(i);
                blob = new Blob([bytesArr], { type: img.mimeType ?? dataMime ?? "application/octet-stream" });
            } else if (img.bufferView !== undefined) {
                const view = json.bufferViews![img.bufferView]!;
                const buf = buffers[view.buffer]!;
                blob = new Blob([buf.slice(view.byteOffset ?? 0, (view.byteOffset ?? 0) + view.byteLength) as Uint8Array<ArrayBuffer>], {
                    type: img.mimeType ?? "application/octet-stream",
                });
            } else {
                const imgUrl = new URL(img.uri!, new URL(baseUrl, "http://x/")).pathname;
                const res = await fetch(imgUrl);
                if (!res.ok) throw new RuntimeError(`GltfImporter: failed to fetch image '${imgUrl}' (${res.status})`);
                blob = await res.blob();
            }
            const label =
                (img as { name?: string }).name ??
                (img.uri && !img.uri.startsWith("data:") ? img.uri : `texture[${texIndex}]/image[${imgIndex}]`);
            return { blob, label };
        };
        const importNotes: Record<string, number> = {};
        const decodeTexture = async (t: number): Promise<GltfDecodedTexture | null> => {
            const tex = json.textures![t]!;
            const sampler = tex.sampler === undefined ? undefined : json.samplers?.[tex.sampler];
            if (tex.sampler !== undefined && !sampler) throw new Error(`glTF texture ${t} references missing sampler ${tex.sampler}`);
            const samplerState = sampler && parseGltfSampler(sampler);
            const basisuSource = tex.extensions?.KHR_texture_basisu?.source;
            const ddsSource = tex.extensions?.MSFT_texture_dds?.source;
            const webpSource = tex.extensions?.EXT_texture_webp?.source;
            const candidates: { imgIndex: number; kind: "basisu" | "dds" | "webp" | "core" }[] = [];
            const seen = new Set<number>();
            const pushCandidate = (imgIndex: number | undefined, kind: "basisu" | "dds" | "webp" | "core") => {
                if (imgIndex === undefined || seen.has(imgIndex)) return;
                seen.add(imgIndex);
                candidates.push({ imgIndex, kind });
            };
            pushCandidate(basisuSource, "basisu");
            pushCandidate(ddsSource, "dds");
            pushCandidate(webpSource, "webp");
            pushCandidate(tex.source, "core");
            if (candidates.length === 0) return null;

            for (let i = 0; i < candidates.length; i++) {
                const { imgIndex, kind } = candidates[i]!;
                const { blob, label } = await loadImageBlob(imgIndex, t);
                try {
                    return { ...(await decodeGltfTextureImage(blob, label)), sampler: samplerState };
                } catch (err) {
                    const hasFallback = i + 1 < candidates.length;
                    if (kind === "basisu" && err instanceof KTX2UnsupportedError && hasFallback) {
                        importNotes.basisuFallback = (importNotes.basisuFallback ?? 0) + 1;
                        Logger.warning(
                            `GltfImporter: KHR_texture_basisu image '${label}' unsupported (${err.message}); falling back to image[${candidates[i + 1]!.imgIndex}]`,
                        );
                        continue;
                    }
                    if (kind === "dds" && hasFallback && !(json.extensionsRequired ?? []).includes("MSFT_texture_dds")) {
                        importNotes.ddsFallback = (importNotes.ddsFallback ?? 0) + 1;
                        Logger.warning(
                            `GltfImporter: MSFT_texture_dds image '${label}' failed (${err instanceof Error ? err.message : String(err)}); falling back to image[${candidates[i + 1]!.imgIndex}]`,
                        );
                        continue;
                    }
                    if (kind === "webp" && hasFallback && !(json.extensionsRequired ?? []).includes("EXT_texture_webp")) {
                        importNotes.webpFallback = (importNotes.webpFallback ?? 0) + 1;
                        Logger.warning(
                            `GltfImporter: EXT_texture_webp image '${label}' failed (${err instanceof Error ? err.message : String(err)}); falling back to image[${candidates[i + 1]!.imgIndex}]`,
                        );
                        continue;
                    }
                    throw err;
                }
            }
            return null;
        };
        const decoded = await Promise.all(Array.from({ length: (json.textures ?? []).length }, (_v, t) => decodeTexture(t)));
        // Pre-scan selected clips for material pointer tracks that affect static material setup:
        //  - transmissionFactor: initialize thin/volume/texture fields even when static transmissionFactor === 0
        //  - baseColorFactor: retain alphaMode === "BLEND" even when static alpha === 1 with no alpha texture
        const clips = json.animations ?? [];
        const selectedClipIndices = selectGltfAnimationIndices(clips, options.animationClip);
        const animatedTransmissionMaterials = new Set<number>();
        const animatedBaseColorMaterials = new Set<number>();
        for (const clipIndex of selectedClipIndices) {
            for (const ch of clips[clipIndex]!.channels) {
                if (ch.target.path !== "pointer") continue;
                const target = parseAnimationPointer(ch.target.extensions?.KHR_animation_pointer?.pointer ?? "");
                if (target.kind === "material") {
                    if (target.property === AnimatedMaterialProperty.TransmissionFactor) {
                        animatedTransmissionMaterials.add(target.material);
                    } else if (target.property === AnimatedMaterialProperty.BaseColorFactor) {
                        animatedBaseColorMaterials.add(target.material);
                    }
                }
            }
        }
        const materials = await buildGltfMaterials(
            json.materials ?? [],
            decoded,
            textureManager,
            options.assumeLinearSpaceTextures,
            importNotes,
            {
                volumeAbsorptionMode: options.volumeAbsorptionMode,
                nestedPriorities: options.nestedPriorities,
                animatedTransmissionMaterials,
                animatedBaseColorMaterials,
            },
        );
        if (materials.length === 0) materials.push({ basic: { baseColor: new float4(1, 1, 1, 1) } });

        // Retained node graph (indexed by glTF node index) for animation: parent
        // links from children lists, plus each node's bind-pose local TRS.
        const gltfNodes = json.nodes ?? [];
        const parentOf = new Array<number>(gltfNodes.length).fill(-1);
        gltfNodes.forEach((nd, i) => (nd.children ?? []).forEach((c) => (parentOf[c] = i)));
        const sceneNodes: SceneNode[] = gltfNodes.map((nd, i) => {
            const nameField = nd.name ? { name: nd.name } : {};
            if (nd.matrix) {
                const m = new float4x4();
                for (let c = 0; c < 4; c++) for (let r = 0; r < 4; r++) m.set(r, c, nd.matrix[c * 4 + r]!);
                return { parent: parentOf[i]!, ...nameField, ...decomposeTRS(m) };
            }
            const t = nd.translation ?? [0, 0, 0];
            const r = nd.rotation ?? [0, 0, 0, 1];
            const s = nd.scale ?? [1, 1, 1];
            return { parent: parentOf[i]!, ...nameField, t: new float3(t[0]!, t[1]!, t[2]!), r: new quatf(r[0]!, r[1]!, r[2]!, r[3]!), s: new float3(s[0]!, s[1]!, s[2]!) };
        });

        // Animation channels (translation/rotation/scale keyframe tracks per node)
        // plus morph "weights" tracks (numTargets weights per keyframe).
        const animations: AnimationChannel[] = [];
        const weightTracks: WeightTrack[] = [];
        // KHR_animation_pointer: node pointers join the channels above; light, camera and material
        // pointers become per-object property tracks attached where each object is created below.
        // Only the selected clips contribute, pointer tracks included.
        const lightTracks = new Map<number, LightPropertyTrack[]>();
        const cameraTracks = new Map<number, CameraPropertyTrack[]>();
        const materialTracks = new Map<number, MaterialPropertyTrack[]>();
        const unsupportedPointers = new Set<string>();
        for (const clipIndex of selectedClipIndices) {
            const anim = clips[clipIndex]!;
            for (const ch of anim.channels) {
                let path = ch.target.path;
                let nodeID = ch.target.node;
                const sampler = anim.samplers[ch.sampler]!;
                const interp = sampler.interpolation === "STEP" ? "STEP" : sampler.interpolation === "CUBICSPLINE" ? "CUBICSPLINE" : "LINEAR";
                if (path === "pointer") {
                    const target = parseAnimationPointer(ch.target.extensions?.KHR_animation_pointer?.pointer ?? "");
                    if (target.kind === "unsupported") {
                        unsupportedPointers.add(target.pointer);
                        continue;
                    }
                    if (target.kind === "light") {
                        const track: LightPropertyTrack = { property: target.property, times: toFloats(readAccessor(sampler.input)), values: toFloats(readAccessor(sampler.output)), interp };
                        validateLightPropertyTrack(track);
                        lightTracks.set(target.light, [...(lightTracks.get(target.light) ?? []), track]);
                        continue;
                    }
                    if (target.kind === "camera") {
                        const track: CameraPropertyTrack = { property: target.property, times: toFloats(readAccessor(sampler.input)), values: toFloats(readAccessor(sampler.output)), interp };
                        validateCameraPropertyTrack(track);
                        cameraTracks.set(target.camera, [...(cameraTracks.get(target.camera) ?? []), track]);
                        continue;
                    }
                    if (target.kind === "material") {
                        const track: MaterialPropertyTrack = { property: target.property, times: toFloats(readAccessor(sampler.input)), values: toFloats(readAccessor(sampler.output)), interp };
                        validateMaterialPropertyTrack(track);
                        materialTracks.set(target.material, [...(materialTracks.get(target.material) ?? []), track]);
                        continue;
                    }
                    path = target.path;
                    nodeID = target.node;
                }
                if (nodeID === undefined) continue;
                if (path === "translation" || path === "rotation" || path === "scale") {
                    animations.push({ nodeID, path: path as AnimationPath, times: readAccessor(sampler.input) as Float32Array, values: readAccessor(sampler.output) as Float32Array, interp });
                } else if (path === "weights") {
                    const meshIdx = gltfNodes[nodeID]?.mesh;
                    const numTargets = meshIdx !== undefined ? (json.meshes![meshIdx]!.primitives[0]?.targets?.length ?? 0) : 0;
                    if (numTargets > 0) {
                        weightTracks.push({ nodeID, times: readAccessor(sampler.input) as Float32Array, values: readAccessor(sampler.output) as Float32Array, numTargets, interp });
                    }
                }
            }
        }
        for (const pointer of unsupportedPointers) Logger.warning(`GltfImporter: KHR_animation_pointer target '${pointer}' is not supported; its channels are ignored`);

        // Attach KHR_animation_pointer material tracks to their SceneMaterialDesc entries.
        for (const [matIdx, tracks] of materialTracks) {
            const matDesc = materials[matIdx];
            const srcMat = json.materials?.[matIdx];
            if (!matDesc || !srcMat || tracks.length === 0) continue;
            const pbr = srcMat.pbrMetallicRoughness ?? {};
            const bc = pbr.baseColorFactor ?? [1, 1, 1, 1];
            const em = srcMat.emissiveFactor ?? [0, 0, 0];
            const ext = srcMat.extensions;
            const unlit = ext?.KHR_materials_unlit !== undefined;
            const hasTransmission = ext?.KHR_materials_transmission !== undefined || animatedTransmissionMaterials.has(matIdx);
            const matAnim: MaterialPropertyAnimation = {
                baseColor: [bc[0] ?? 1, bc[1] ?? 1, bc[2] ?? 1, bc[3] ?? 1],
                opaque: (srcMat.alphaMode ?? "OPAQUE") === "OPAQUE",
                ...(unlit ? { unlit: true } : {}),
                metallic: pbr.metallicFactor ?? 1,
                roughness: pbr.roughnessFactor ?? 1,
                emissive: [em[0] ?? 0, em[1] ?? 0, em[2] ?? 0],
                emissiveStrength: ext?.KHR_materials_emissive_strength?.emissiveStrength ?? 1,
                alphaCutoff: srcMat.alphaCutoff ?? 0.5,
                ior: ext?.KHR_materials_ior?.ior ?? 1.5,
                ...(!unlit && hasTransmission
                    ? { transmissionFactor: ext?.KHR_materials_transmission?.transmissionFactor ?? 0 }
                    : {}),
                tracks,
            };
            matDesc.propertyAnimation = matAnim;
        }

        // Flatten the node hierarchy, collecting world transforms per mesh instance.
        const meshDescs: SceneMeshDesc[] = [];
        const nodeTransform = (node: NonNullable<GltfJson["nodes"]>[number]): float4x4 => {
            if (node.matrix) {
                // glTF matrices are column-major.
                const m = new float4x4();
                for (let c = 0; c < 4; c++) for (let r = 0; r < 4; r++) m.set(r, c, node.matrix[c * 4 + r]!);
                return m;
            }
            const t = node.translation ?? [0, 0, 0];
            const r = node.rotation ?? [0, 0, 0, 1];
            const s = node.scale ?? [1, 1, 1];
            return mulMat(
                matrixFromTranslation(new float3(t[0]!, t[1]!, t[2]!)),
                mulMat(matrixFromQuat(new quatf(r[0]!, r[1]!, r[2]!, r[3]!)), matrixFromScaling(new float3(s[0]!, s[1]!, s[2]!))),
            );
        };

        // KHR_lights_punctual: light shapes defined at document scope, referenced
        // per-node; placed by the node's world transform (glTF lights aim down -Z).
        const lightDefs = json.extensions?.KHR_lights_punctual?.lights ?? [];
        const lights: AnalyticLight[] = [];
        const cameras: GltfImportedCamera[] = [];

        // Async because Draco-compressed primitives decode through a wasm module.
        const visit = async (nodeIndex: number, parent: float4x4): Promise<void> => {
            const node = json.nodes![nodeIndex]!;
            const world = mulMat(parent, nodeTransform(node));
            const lightRef = node.extensions?.KHR_lights_punctual?.light;
            if (lightRef !== undefined && lightDefs[lightRef]) {
                const L = lightDefs[lightRef]!;
                const color = L.color ?? [1, 1, 1];
                const intensity = new float3(color[0]! * (L.intensity ?? 1), color[1]! * (L.intensity ?? 1), color[2]! * (L.intensity ?? 1));
                const dirW = normalize3(transformVector(world, new float3(0, 0, -1)));
                const propertyAnimation = lightPropertyAnimation(L, lightTracks.get(lightRef));
                if (L.type === "directional") {
                    const angularDiameterDeg = checkAngularDiameterDeg(L.extras?.angularDiameterDeg, "extras.angularDiameterDeg");
                    lights.push({ type: LightType.Directional, name: L.name, dirW, intensity, nodeID: nodeIndex, propertyAnimation, ...(angularDiameterDeg ? { angularDiameterDeg } : {}) });
                } else {
                    // point and spot are both Falcor PointLight (spot = cone cutoff).
                    const radius = checkLightRadius(L.extras?.radius, "extras.radius");
                    const light: AnalyticLight = { type: LightType.Point, name: L.name, range: L.range, posW: transformPoint(world, new float3(0, 0, 0)), dirW, intensity, nodeID: nodeIndex, propertyAnimation, ...(radius ? { radius } : {}) };
                    if (L.type === "spot") {
                        const openingAngle = L.spot?.outerConeAngle ?? Math.PI / 4;
                        const penumbraAngle = Math.max(0, openingAngle - (L.spot?.innerConeAngle ?? 0));
                        lights.push({ ...light, openingAngle, penumbraAngle, spotFalloff: SpotFalloff.Khronos });
                    } else {
                        lights.push(light);
                    }
                }
            }
            if (node.camera !== undefined) {
                const camDef = json.cameras?.[node.camera];
                const pos = transformPoint(world, new float3(0, 0, 0));
                const fwd = normalize3(transformVector(world, new float3(0, 0, -1)));
                const up = normalize3(transformVector(world, new float3(0, 1, 0)));
                const camName = camDef?.name ?? node.name ?? "";
                const target = new float3(pos.x + fwd.x, pos.y + fwd.y, pos.z + fwd.z);
                const camTrackList = cameraTracks.get(node.camera);
                if (camDef?.type === "orthographic" && camDef.orthographic) {
                    const xmag = camDef.orthographic.xmag !== undefined && camDef.orthographic.xmag > 0 ? camDef.orthographic.xmag : 1;
                    const ymag = camDef.orthographic.ymag !== undefined && camDef.orthographic.ymag > 0 ? camDef.orthographic.ymag : 1;
                    const znear = camDef.orthographic.znear ?? 0.1;
                    const zfar = camDef.orthographic.zfar ?? Math.max(1000, znear * 10000);
                    const propertyAnimation: CameraPropertyAnimation | undefined =
                        camTrackList && camTrackList.length > 0
                            ? { orthographic: { xmag, ymag, znear, zfar }, tracks: camTrackList }
                            : undefined;
                    const pose: GltfCameraPose = {
                        position: pos,
                        target,
                        up,
                        focalLength: fovYToFocalLength(Math.PI / 4, 24),
                        depthRange: [znear, zfar],
                        orthographic: { xmag, ymag },
                        ...(propertyAnimation ? { propertyAnimation } : {}),
                        ...(camName ? { name: camName } : {}),
                    };
                    cameras.push({ name: camName, pose, aspectRatio: xmag / ymag, nodeID: nodeIndex });
                } else {
                    const persp = camDef?.perspective;
                    const yfov = persp?.yfov ?? Math.PI / 4;
                    const znear = persp?.znear ?? 0.1;
                    const zfar = persp?.zfar ?? Math.max(1000, znear * 10000);
                    const depthRange: [number, number] | undefined =
                        persp?.znear !== undefined ? [znear, zfar] : undefined;
                    const aspectRatio = persp?.aspectRatio !== undefined && persp.aspectRatio > 0 ? persp.aspectRatio : undefined;
                    const propertyAnimation: CameraPropertyAnimation | undefined =
                        camTrackList && camTrackList.length > 0
                            ? { perspective: { yfov, ...(aspectRatio !== undefined ? { aspectRatio } : {}), znear, zfar }, tracks: camTrackList }
                            : undefined;
                    const pose: GltfCameraPose = {
                        position: pos,
                        target,
                        up,
                        focalLength: fovYToFocalLength(yfov, 24),
                        ...(depthRange ? { depthRange } : {}),
                        ...(propertyAnimation ? { propertyAnimation } : {}),
                        ...(camName ? { name: camName } : {}),
                    };
                    cameras.push({ name: camName, pose, ...(aspectRatio !== undefined ? { aspectRatio } : {}), nodeID: nodeIndex });
                }
            }
            if (node.mesh !== undefined) {
                // EXT_mesh_gpu_instancing: resolve per-instance TRS once per node (shared across all primitives)
                // and parent each instance under `nodeIndex` in sceneNodes so parent animations ride along.
                const gpuInst = node.extensions?.EXT_mesh_gpu_instancing;
                let gpuInstances: { transform: float4x4; nodeID: number }[] | null = null;
                if (gpuInst) {
                    const attrs = gpuInst.attributes ?? {};
                    const attrEntries = Object.entries(attrs);
                    if (attrEntries.length === 0) {
                        throw new RuntimeError(`GltfImporter: EXT_mesh_gpu_instancing on node ${nodeIndex} has no attributes`);
                    }
                    let instanceCount = -1;
                    for (const [sem, accIdx] of attrEntries) {
                        const acc = json.accessors?.[accIdx];
                        if (!acc) throw new RuntimeError(`GltfImporter: EXT_mesh_gpu_instancing attribute '${sem}' references missing accessor ${accIdx}`);
                        if (instanceCount === -1) instanceCount = acc.count;
                        else if (acc.count !== instanceCount) {
                            throw new RuntimeError(
                                `GltfImporter: EXT_mesh_gpu_instancing attribute '${sem}' count (${acc.count}) disagrees with ${instanceCount}`,
                            );
                        }
                    }
                    if (instanceCount <= 0) {
                        throw new RuntimeError(`GltfImporter: EXT_mesh_gpu_instancing on node ${nodeIndex} has 0 instances`);
                    }
                    const readInstAttr = (
                        sem: string,
                        expectedType: string,
                        allowNormalizedSignedInt = false,
                    ): Float32Array | null => {
                        const accIdx = attrs[sem];
                        if (accIdx === undefined) return null;
                        const acc = json.accessors![accIdx]!;
                        if (acc.type !== expectedType) {
                            throw new RuntimeError(
                                `GltfImporter: EXT_mesh_gpu_instancing '${sem}' must be ${expectedType}, got ${acc.type}`,
                            );
                        }
                        const isFloat = acc.componentType === 5126;
                        const isNormSignedInt =
                            allowNormalizedSignedInt &&
                            (acc.componentType === 5120 || acc.componentType === 5122) &&
                            acc.normalized === true;
                        if (!isFloat && !isNormSignedInt) {
                            throw new RuntimeError(
                                allowNormalizedSignedInt
                                    ? `GltfImporter: EXT_mesh_gpu_instancing '${sem}' must be FLOAT (5126) or normalized BYTE/SHORT (5120/5122), got componentType=${acc.componentType} normalized=${String(acc.normalized ?? false)}`
                                    : `GltfImporter: EXT_mesh_gpu_instancing '${sem}' must be FLOAT (5126), got componentType=${acc.componentType}`,
                            );
                        }
                        return toFloats(readAccessor(accIdx));
                    };
                    const translations = readInstAttr("TRANSLATION", "VEC3", false);
                    const rotations = readInstAttr("ROTATION", "VEC4", true);
                    const scales = readInstAttr("SCALE", "VEC3", false);
                    gpuInstances = [];
                    for (let inst = 0; inst < instanceCount; inst++) {
                        const tx = translations ? translations[inst * 3]! : 0;
                        const ty = translations ? translations[inst * 3 + 1]! : 0;
                        const tz = translations ? translations[inst * 3 + 2]! : 0;
                        let rx = rotations ? rotations[inst * 4]! : 0;
                        let ry = rotations ? rotations[inst * 4 + 1]! : 0;
                        let rz = rotations ? rotations[inst * 4 + 2]! : 0;
                        let rw = rotations ? rotations[inst * 4 + 3]! : 1;
                        const rLen = Math.hypot(rx, ry, rz, rw);
                        if (rLen > 0) { rx /= rLen; ry /= rLen; rz /= rLen; rw /= rLen; }
                        else { rx = 0; ry = 0; rz = 0; rw = 1; }
                        const sx = scales ? scales[inst * 3]! : 1;
                        const sy = scales ? scales[inst * 3 + 1]! : 1;
                        const sz = scales ? scales[inst * 3 + 2]! : 1;
                        const instT = new float3(tx, ty, tz);
                        const instR = new quatf(rx, ry, rz, rw);
                        const instS = new float3(sx, sy, sz);
                        const instLocal = mulMat(
                            matrixFromTranslation(instT),
                            mulMat(matrixFromQuat(instR), matrixFromScaling(instS)),
                        );
                        const instNodeID = sceneNodes.length;
                        sceneNodes.push({ parent: nodeIndex, t: instT, r: instR, s: instS });
                        gpuInstances.push({ transform: mulMat(world, instLocal), nodeID: instNodeID });
                    }
                }
                for (const prim of json.meshes![node.mesh]!.primitives) {
                    if ((prim.mode ?? 4) !== 4) continue; // triangles only
                    // KHR_draco_mesh_compression: the geometry lives in a compressed
                    // buffer view; the accessors only describe the decoded result.
                    const dracoExt = prim.extensions?.KHR_draco_mesh_compression;
                    const draco = dracoExt ? await decodeDracoPrimitive(json, buffers, dracoExt) : null;
                    // KHR_mesh_quantization may store positions as (unsigned) shorts or
                    // bytes; the node's scale/translation puts them back in place.
                    const attribute = (semantic: string): Float32Array | null => {
                        if (draco) return draco.attributes.get(semantic) ?? null;
                        return prim.attributes[semantic] !== undefined ? toFloats(readAccessor(prim.attributes[semantic]!)) : null;
                    };
                    const rawPos = attribute("POSITION");
                    if (!rawPos) continue; // a primitive without positions has no geometry
                    const rawIndices =
                        draco ? draco.indices
                        : prim.indices !== undefined ? new Uint32Array(readAccessor(prim.indices))
                        : Uint32Array.from({ length: rawPos.length / 3 }, (_v, i) => i);
                    const material = prim.material !== undefined ? json.materials?.[prim.material] : undefined;
                    const uvPlan = material ? planGltfMaterialUv(material) : undefined;
                    // TEXCOORD_1 only for materials whose slots read it (glTF requires the attribute then; a missing one
                    // falls back to TEXCOORD_0 in the Scene).
                    const rawUv1 = uvPlan?.needsUv1 ? attribute("TEXCOORD_1") : null;
                    // Native imports glTF with Assimp's JoinIdenticalVertices (tangents only compared when kept).
                    const join = joinIdenticalVertices(rawIndices, rawPos, attribute("NORMAL"), attribute("TEXCOORD_0"), options.useOriginalTangentSpace ? attribute("TANGENT") : null, rawUv1);
                    const pick = (a: Float32Array | null, n: number) => a && gather(a, join.source, n);
                    const pos = pick(rawPos, 3)!;
                    const count = pos.length / 3;
                    // glTF 2.0: without NORMAL the client must generate normals. Native imports through Assimp with
                    // aiProcess_GenSmoothNormals (TargetRealtime_MaxQuality), so smooth normals are generated here too.
                    const normals = pick(attribute("NORMAL"), 3) ?? generateSmoothNormals(join.indices, pos);
                    const tangents = pick(attribute("TANGENT"), 4);
                    const uvs = pick(attribute("TEXCOORD_0"), 2);
                    // KHR_texture_transform: when all of the material's slots share one transform on TEXCOORD_0 it is
                    // baked into the vertices (quantized assets rely on it to rescale integer uvs; a primitive has
                    // exactly one material, so baking is exact). Otherwise the vertices stay raw and the material's
                    // extension record maps each slot in the shader.
                    if (uvs && uvPlan) applyGltfMaterialUvTransform(uvs, uvPlan.bake);
                    const texCrd1 = pick(rawUv1, 2) ?? undefined;

                    // Packed f32 vertices (glTF's data is f32): large scenes stay within the JS heap.
                    const data = new Float32Array(count * kPackedVertexFloats);
                    for (let i = 0; i < count; i++) {
                        const o = i * kPackedVertexFloats;
                        data[o] = pos[i * 3]!;
                        data[o + 1] = pos[i * 3 + 1]!;
                        data[o + 2] = pos[i * 3 + 2]!;
                        if (normals) [data[o + 3], data[o + 4], data[o + 5]] = [normals[i * 3]!, normals[i * 3 + 1]!, normals[i * 3 + 2]!];
                        else data[o + 5] = 1;
                        if (tangents) [data[o + 6], data[o + 7], data[o + 8], data[o + 9]] = [tangents[i * 4]!, tangents[i * 4 + 1]!, tangents[i * 4 + 2]!, tangents[i * 4 + 3]!];
                        else [data[o + 6], data[o + 9]] = [1, 1];
                        if (uvs) [data[o + 10], data[o + 11]] = [uvs[i * 2]!, uvs[i * 2 + 1]!];
                    }
                    const vertices: StaticVertex[] = createPackedVertices(count, data);
                    const indices = join.indices;

                    // Skinning: per-vertex joints/weights + the skin's joint→node
                    // mapping and inverse-bind matrices (node indices are offset by
                    // the SceneBuilder; boneIDs are local indices into skin.joints).
                    // Weights are normalized per vertex, as native does on import.
                    let skin: SkinDesc | undefined;
                    if (node.skin !== undefined && prim.attributes["JOINTS_0"] !== undefined && prim.attributes["WEIGHTS_0"] !== undefined) {
                        const gltfSkin = json.skins![node.skin]!;
                        const ibm = readAccessor(gltfSkin.inverseBindMatrices!) as Float32Array;
                        const inverseBind = gltfSkin.joints.map((_j, ji) => {
                            const m = new float4x4();
                            for (let c = 0; c < 4; c++) for (let r = 0; r < 4; r++) m.set(r, c, ibm[ji * 16 + c * 4 + r]!);
                            return m;
                        });
                        skin = {
                            boneNodeIDs: gltfSkin.joints.slice(),
                            inverseBind,
                            // Through attribute(): with KHR_draco_mesh_compression the JOINTS_0/WEIGHTS_0 accessors have
                            // no bufferView; the values live in the decoded Draco attributes like POSITION does.
                            boneIDs: gather(Uint32Array.from(attribute("JOINTS_0")!), join.source, 4),
                            weights: normalizeSkinWeights(gather(attribute("WEIGHTS_0")!, join.source, kMaxBonesPerVertex)),
                        };
                    }
                    // Morph targets: per-target POSITION (and optional NORMAL)
                    // deltas, blended by the node/mesh weights each animated frame.
                    let morph: MorphDesc | undefined;
                    if (prim.targets && prim.targets.length > 0) {
                        const targets = prim.targets.map((t) => ({
                            position: gather(readAccessor(t["POSITION"]!) as Float32Array, join.source, 3),
                            normal: t["NORMAL"] !== undefined ? gather(readAccessor(t["NORMAL"]) as Float32Array, join.source, 3) : undefined,
                        }));
                        const baseWeights = node.weights ?? json.meshes![node.mesh]!.weights ?? new Array(targets.length).fill(0);
                        morph = { targets, nodeID: nodeIndex, baseWeights };
                    }
                    // SceneBuilder generates MikkTSpace tangents unless UseOriginalTangentSpace keeps the asset's.
                    const tangentSpace = tangents ? "asset" : uvs ? "generate" : "noTexCrds";
                    if (gpuInstances) {
                        for (const inst of gpuInstances) {
                            meshDescs.push({ vertices, indices, materialID: prim.material ?? 0, transform: inst.transform, nodeID: inst.nodeID, skin, morph, tangentSpace, texCrd1 });
                        }
                    } else {
                        meshDescs.push({ vertices, indices, materialID: prim.material ?? 0, transform: world, nodeID: nodeIndex, skin, morph, tangentSpace, texCrd1 });
                    }
                }
            }
            for (const child of node.children ?? []) await visit(child, world);
        };

        const sceneDef = json.scenes?.[json.scene ?? 0];
        for (const rootNode of sceneDef?.nodes ?? []) await visit(rootNode, float4x4.identity());
        if (meshDescs.length === 0) throw new RuntimeError("GltfImporter: no triangle meshes found");

        const firstCamera = cameras[0];
        return {
            meshes: meshDescs,
            materials,
            nodes: sceneNodes,
            animations,
            lights,
            cameraNodeID: firstCamera?.nodeID,
            camera: firstCamera?.pose,
            cameras,
            weightTracks,
            importNotes,
        };
    }
}

/**
 * Rescales every vertex's bone weights to sum to one, in place, and returns `weights`. glTF only asks exporters for
 * normalized weights; RobotExpressive's hands sum to up to 1.75, and linear blend skinning then scales those vertices
 * away from their joints. Mirrors AssimpImporter::loadBones, which native applies to glTF too (float sum, then
 * w /= sum), so already normalized weights stay bit-identical; three.js normalizes the same way. A vertex without
 * influences keeps its zero weights (native would divide by zero). Exported for tests.
 */
export function normalizeSkinWeights(weights: Float32Array): Float32Array {
    for (let first = 0; first < weights.length; first += kMaxBonesPerVertex) {
        let sum = 0;
        for (let k = 0; k < kMaxBonesPerVertex; k++) sum = Math.fround(sum + weights[first + k]!);
        if (sum === 0) continue;
        for (let k = 0; k < kMaxBonesPerVertex; k++) weights[first + k] = weights[first + k]! / sum;
    }
    return weights;
}

/** Copies the `n`-component elements `source[i]` of `data` in order. */
function gather<T extends Float32Array | Uint32Array>(data: T, source: Uint32Array, n: number): T {
    const out = new (data.constructor as { new (len: number): T })(source.length * n);
    source.forEach((src, i) => out.set(data.subarray(src * n, src * n + n), i * n));
    return out;
}

/**
 * Smooth vertex normals for a triangle list without normals (glTF 2.0: "When normals are not specified, client
 * implementations MUST calculate" them). Mirrors Assimp's aiProcess_GenSmoothNormals with its default 175 degree limit,
 * which native Falcor applies on import: every vertex gets the normalized sum of the unit normals of all faces that
 * touch its position (vertices that share a position but differ in other attributes get the same normal). Degenerate
 * faces contribute nothing; a vertex whose faces are all degenerate gets (0, 0, 1).
 */
/**
 * The authored values of a KHR_lights_punctual light plus its KHR_animation_pointer tracks, or undefined when nothing
 * animates its color, intensity or cone. Several nodes may reference one light; they share the tracks.
 */
function lightPropertyAnimation(light: GltfLight, tracks: LightPropertyTrack[] | undefined): LightPropertyAnimation | undefined {
    if (!tracks?.length) return undefined;
    const color = light.color ?? [1, 1, 1];
    const animation: LightPropertyAnimation = {
        color: [color[0]!, color[1]!, color[2]!],
        intensity: light.intensity ?? 1,
        spot: light.type === "spot" ? { innerConeAngle: light.spot?.innerConeAngle ?? 0, outerConeAngle: light.spot?.outerConeAngle ?? Math.PI / 4 } : undefined,
        tracks,
    };
    return animation;
}

export function generateSmoothNormals(indices: Uint32Array, pos: Float32Array): Float32Array {
    const count = pos.length / 3;
    const key = (v: number) => `${pos[v * 3]},${pos[v * 3 + 1]},${pos[v * 3 + 2]}`;
    const sums = new Map<string, [number, number, number]>();
    for (let t = 0; t + 2 < indices.length; t += 3) {
        const [a, b, c] = [indices[t]!, indices[t + 1]!, indices[t + 2]!];
        const e1 = [pos[b * 3]! - pos[a * 3]!, pos[b * 3 + 1]! - pos[a * 3 + 1]!, pos[b * 3 + 2]! - pos[a * 3 + 2]!];
        const e2 = [pos[c * 3]! - pos[a * 3]!, pos[c * 3 + 1]! - pos[a * 3 + 1]!, pos[c * 3 + 2]! - pos[a * 3 + 2]!];
        const n = [e1[1]! * e2[2]! - e1[2]! * e2[1]!, e1[2]! * e2[0]! - e1[0]! * e2[2]!, e1[0]! * e2[1]! - e1[1]! * e2[0]!];
        const len = Math.hypot(n[0]!, n[1]!, n[2]!);
        if (!(len > 0)) continue;
        // each position once per face (a face may reference the same position twice)
        for (const k of new Set([key(a), key(b), key(c)])) {
            const s = sums.get(k) ?? [0, 0, 0];
            s[0] += n[0]! / len; s[1] += n[1]! / len; s[2] += n[2]! / len;
            sums.set(k, s);
        }
    }
    const out = new Float32Array(count * 3);
    for (let v = 0; v < count; v++) {
        const s = sums.get(key(v));
        const len = s ? Math.hypot(s[0], s[1], s[2]) : 0;
        if (s && len > 0) [out[v * 3], out[v * 3 + 1], out[v * 3 + 2]] = [s[0] / len, s[1] / len, s[2] / len];
        else out[v * 3 + 2] = 1;
    }
    return out;
}

/**
 * Mirrors Assimp 5.2.5's JoinVerticesProcess: used vertices in order, one per exact position whose normal, uv and
 * tangent lie within 1e-5 of an earlier one's (bone weights are not compared; the first vertex's are kept).
 */
export function joinIdenticalVertices(
    indices: Uint32Array,
    pos: Float32Array,
    normals: Float32Array | null,
    uvs: Float32Array | null,
    tangents: Float32Array | null,
    uvs1: Float32Array | null = null,
): { indices: Uint32Array; source: Uint32Array } {
    const count = pos.length / 3;
    const used = new Uint8Array(count);
    for (const i of indices) used[i] = 1;
    const kEps2 = Math.fround(1e-5 * 1e-5);
    const f = Math.fround;
    const far = (a: Float32Array | null, n: number, i: number, j: number) => {
        if (!a) return false;
        let d = 0;
        for (let c = 0; c < Math.min(n, 3); c++) d = f(d + f(f(a[i * n + c]! - a[j * n + c]!) ** 2));
        return d > kEps2;
    };
    const buckets = new Map<string, number[]>();
    const remap = new Uint32Array(count);
    const source: number[] = [];
    for (let v = 0; v < count; v++) {
        if (!used[v]) continue;
        const key = `${pos[v * 3]},${pos[v * 3 + 1]},${pos[v * 3 + 2]}`;
        const bucket = buckets.get(key) ?? [];
        buckets.set(key, bucket);
        const hit = bucket.find((u) => !far(pos, 3, v, source[u]!) && !far(normals, 3, v, source[u]!) && !far(uvs, 2, v, source[u]!) && !far(tangents, 4, v, source[u]!) && !far(uvs1, 2, v, source[u]!));
        if (hit !== undefined) remap[v] = hit;
        else {
            remap[v] = source.length;
            bucket.push(source.length);
            source.push(v);
        }
    }
    return { indices: indices.map((i) => remap[i]!), source: Uint32Array.from(source) };
}
