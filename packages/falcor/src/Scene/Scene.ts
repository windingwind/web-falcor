/**
 * Scene host class mirroring Falcor/Scene/Scene.h (v1: static triangle meshes,
 * basic materials, single camera; grows toward full parity per milestone).
 *
 * Owns the GPU buffers laid out per SceneTypes.slang and binds the gScene
 * parameter block (upstream Scene.slang via WebFalcor overrides).
 */

import { encodeMaterialTextureSampler, MaterialTextureSamplerFeatures, type MaterialTextureSampler } from "./Material/MaterialTextureSampler.js";
import { ScriptWriter } from "../Utils/Scripting/ScriptWriter.js";
import type { Device } from "../Core/API/Device.js";
import { Buffer } from "../Core/API/Buffer.js";
import { Texture } from "../Core/API/Texture.js";
import { Sampler, TextureFilteringMode, TextureAddressingMode } from "../Core/API/Sampler.js";
import { ResourceBindFlags, MemoryType, ResourceType } from "../Core/API/Types.js";
import { ResourceFormat } from "../Core/API/Formats.js";
import { DefineList } from "../Core/Program/DefineList.js";
import type { ShaderVar } from "../Core/Program/ParameterBlock.js";
import { Camera, fovYToFocalLength } from "./Camera/Camera.js";
import { FirstPersonCameraController, OrbiterCameraController, SixDoFCameraController, UpDirection, toControllerKeyEvent, toControllerMouseEvent, type CameraController } from "./Camera/CameraController.js";
import { KeyboardEventType, ModifierFlags, type GamepadEvent, type GamepadState, type KeyboardEvent, type MouseEvent } from "../Utils/UI/InputTypes.js";
import { float4x4, transpose, inverse, mulMat } from "../Utils/Math/Matrix.js";
import { buildBvh, buildBvhParallel, buildAabbBvh, buildMotionBvh, bvhTriangleCount, PackedBvhTriangleWriter, type PackedBvhTriangles, refitBvh, refitBvhIndexed, refreshStitchedBvh, stitchBvhs, bvhStackDepth, kBvhTraversalStackSize, type BvhBuildResult, type BvhTriangle } from "./SoftwareRT/Bvh.js";
import { computeSweptRigidBounds, decomposeRowMajorMatrixTRS, sampleShutterStepTimes, validateMotionSteps, type DecomposedTRS } from "./SoftwareRT/MotionBlur.js";
import { GpuBvhRefit } from "./SoftwareRT/GpuBvhRefit.js";
import { WorkerPool } from "../Utils/Threading/WorkerPool.js";
import { packLights, kLightDataSize, LightType, PackedVertex, SceneLight, effectiveLightType, type AnalyticLight } from "./SceneData.js";
import { TextureManager, kMaxTextureBuckets } from "./Material/TextureManager.js";
import type { EnvMap } from "./Lights/EnvMap.js";
import { buildLightCollection } from "./Lights/LightCollection.js";
import { evaluateGlobals, computeSkinMatrices, skinVertices, sampleMorphWeights, applyMorph, quantizeTime, resolveNodeQuantization, type TimeQuantization, type SceneAnimations, type SceneNode, type AnimationChannel, type SkinDesc, type MorphDesc, type WeightTrack } from "./Animation/SceneAnimation.js";
import { lightPropertyTimeRange, sampleLightProperties } from "./Animation/LightAnimation.js";
import {
    cameraPropertyTimeRange,
    materialPropertyTimeRange,
    sampleCameraProperties,
    sampleMaterialProperties,
    type MaterialPropertyAnimation,
} from "./Animation/PointerAnimation.js";
export type { TimeQuantization } from "./Animation/SceneAnimation.js";
import type { AnimationNodePose } from "./Animation/AnimationNodePose.js";
import { decodeNormal2x16Host, type Vec3 } from "../Rendering/Lights/LightBVHTypes.js";
import type { EmissiveTriangleInput } from "../Rendering/Lights/LightBVHBuilder.js";
import { transformPoint, transformVector } from "../Utils/Math/Matrix.js";
import { poseVertices, unpackPositions, type VertexPose } from "./Deformation/VertexPose.js";
import { deformVertex, deformedPosition, deformationMovesAny, type DeformationStage } from "./Deformation/VertexDeformation.js";
import { float2, float3, float4, normalize3 } from "../Utils/Math/Vector.js";
import { quatf, rotateVector } from "../Utils/Math/Quaternion.js";
import { float16ToFloat32, float32ToFloat16 } from "../Utils/Math/Float16.js";
import {
    GeometryType,
    packGeometryInstances,
    packMeshDescs,
    packStaticVertices,
    packPrevVertices,
    type GeometryInstance,
    type MeshDescData,
    type StaticVertex,
} from "./SceneData.js";
import { packBasicMaterialBlob, packMERLMaterialBlob, packMERLMixMaterialBlob, packRGLMaterialBlob, writeDiffuseSpecularData, kDiffuseSpecularDataSize, AlphaMode, MaterialType, ShadingModel, TextureHandleMode, NormalMapType, type BasicMaterialDesc, type MaterialHeaderDesc } from "./Material/MaterialData.js";
import { kMERLAlbedoLUTSize, type MERLBRDF, type MERLMixData } from "./Material/MERLFile.js";
import { kRGLAlbedoLUTSize, type RGLMeasurement } from "./Material/RGLFile.js";
import { TextureSlot, packMaterialExtension, textureSlotAffine, usesSecondUvSet, type MaterialExtensionDesc } from "./Material/MaterialExtension.js";
import { kBsdfLutTables } from "./Material/BsdfLutTables.js";
import type { LightProfile } from "./Lights/LightProfile.js";
import type { RenderContext } from "../Core/API/RenderContext.js";
import { assert, RuntimeError } from "../Core/Error.js";
import { formatByteSize } from "../Utils/StringUtils.js";
import { Logger } from "../Utils/Logger.js";
import { decodeBC4Volume } from "./Volume/GridConverter.js";
import { SceneMaterial } from "./Material/SceneMaterial.js";
import { AABB } from "../Utils/Math/AABB.js";
import { Rectangle } from "../Utils/Math/Rectangle.js";
import { AssetCategory, resolveAssetUrl } from "../Core/AssetResolver.js";
import { getFormatChannelCount } from "../Core/API/Formats.js";
import type { NDSDFGrid } from "./SDFs/NDSDFGrid.js";
import { SDFSBS, packSBSGrids, type PackedSBS } from "./SDFs/SDFSBS.js";
import { encodeBC4Texture } from "./SDFs/BC4Encode.js";
import { SDFSVS } from "./SDFs/SDFSVS.js";
import { SDFSVO } from "./SDFs/SDFSVO.js";

/** Mirrors Scene::CameraControllerType. */
export enum CameraControllerType {
    FirstPerson,
    Orbiter,
    SixDOF,
}

/** Mirrors Scene::SDFGridIntersectionMethod. */
export enum SDFGridIntersectionMethod {
    None = 0,
    GridSphereTracing = 1,
    VoxelSphereTracing = 2,
}

/** Mirrors Scene::SDFGridGradientEvaluationMethod. */
export enum SDFGridGradientEvaluationMethod {
    None = 0,
    NumericDiscontinuous = 1,
    NumericContinuous = 2,
}

/** One SDF grid instance (mirrors Scene::mSDFGrids + mSDFGridDesc + instance). */
export interface SceneSDFGridDesc {
    grid: NDSDFGrid | SDFSBS | SDFSVS | SDFSVO;
    materialID: number;
    /** Software ray-query mask, an unsigned byte. Defaults to Falcor's 0xff. */
    instanceMask?: number;
    transform?: float4x4;
}

/** Vertex arrays already rounded to f32 (Scene.create rounds before the constructor). */
const roundedVertexArrays = new WeakSet<StaticVertex[]>();

/** Segment-AABB BVH over curves (prim entries encode instance << 24 | segment), plus its node word count. */
function buildCurveBvh(curves: SceneCurveDesc[]): { data: Float32Array; nodeWords: number } {
    const segAabbs: { min: [number, number, number]; max: [number, number, number] }[] = [];
    curves.forEach((curve) => {
        const m = curve.transform ?? float4x4.identity();
        const scale = Math.hypot(m.get(0, 0), m.get(0, 1), m.get(0, 2));
        for (const seg of curve.indices) {
            const lo: [number, number, number] = [Infinity, Infinity, Infinity];
            const hi: [number, number, number] = [-Infinity, -Infinity, -Infinity];
            for (const v of [seg, seg + 1]) {
                const p = transformPoint(m, new float3(curve.positionsRadii[v * 4]!, curve.positionsRadii[v * 4 + 1]!, curve.positionsRadii[v * 4 + 2]!));
                const r = curve.positionsRadii[v * 4 + 3]! * scale;
                for (const [a, c] of [[0, p.x], [1, p.y], [2, p.z]] as const) {
                    lo[a] = Math.min(lo[a], c - r);
                    hi[a] = Math.max(hi[a], c + r);
                }
            }
            segAabbs.push({ min: lo, max: hi });
        }
    });
    const curveBvh = buildAabbBvh(segAabbs);
    const encoded = new Uint32Array(curveBvh.primIndices.length);
    const segToEnc: number[] = [];
    curves.forEach((curve, ci) => {
        for (let sIdx = 0; sIdx < curve.indices.length; sIdx++) segToEnc.push(((ci & 0xff) << 24) | sIdx);
    });
    for (let i = 0; i < curveBvh.primIndices.length; i++) encoded[i] = segToEnc[curveBvh.primIndices[i]!] ?? 0;
    const primWords = Math.ceil(encoded.length / 4) * 4;
    const data = new Float32Array(curveBvh.nodes.length + primWords);
    data.set(curveBvh.nodes, 0);
    new Uint32Array(data.buffer, curveBvh.nodes.length * 4).set(encoded);
    return { data, nodeWords: curveBvh.nodes.length };
}

/** Displaced-triangle AABB BVH (nodes, then encoded prim entries) and its node word count. */
function buildDisplacedBvh(aabbs: { min: [number, number, number]; max: [number, number, number] }[], entries: number[]): { data: Float32Array; nodeWords: number } {
    if (aabbs.length === 0) return { data: new Float32Array(0), nodeWords: 0 };
    const dbvh = buildAabbBvh(aabbs);
    const encoded = new Uint32Array(dbvh.primIndices.length);
    for (let i = 0; i < dbvh.primIndices.length; i++) encoded[i] = entries[dbvh.primIndices[i]!]!;
    const data = new Float32Array(dbvh.nodes.length + Math.ceil(encoded.length / 4) * 4);
    data.set(dbvh.nodes, 0);
    new Uint32Array(data.buffer, dbvh.nodes.length * 4).set(encoded);
    return { data, nodeWords: dbvh.nodes.length / 4 };
}

/** Curve vertex/index/metadata buffers. */
function packCurves(curves: SceneCurveDesc[]): { cv: Float32Array; ci: Uint32Array; cd: Uint32Array } {
            // StaticCurveVertexData WGSL layout: position@0, radius@12, texCrd@16, stride 32.
    const totalVerts = curves.reduce((acc, c) => acc + c.positionsRadii.length / 4, 0);
    const cv = new Float32Array(totalVerts * 8);
    const totalSegs = curves.reduce((acc, c) => acc + c.indices.length, 0);
    const ci = new Uint32Array(totalSegs);
    const cd = new Uint32Array(curves.length * 6);
    let vtx = 0;
    let seg = 0;
    curves.forEach((curve, i) => {
        const count = curve.positionsRadii.length / 4;
        for (let v = 0; v < count; v++) {
            cv.set(curve.positionsRadii.subarray(v * 4, v * 4 + 4), (vtx + v) * 8);
            if (curve.texCrds) cv.set(curve.texCrds.subarray(v * 2, v * 2 + 2), (vtx + v) * 8 + 4);
        }
        ci.set(curve.indices, seg);
        cd.set([vtx, seg, count, curve.indices.length, 1, curve.materialID], i * 6);
        vtx += count;
        seg += curve.indices.length;
    });
    return { cv, ci, cd };
}

/** calculateInterpolation for curve caches (post-infinity Constant): keyframes a, b and fraction t. */
function curveInterpolation(ts: number[], time: number, preCycle: boolean): [number, number, number] {
    let [a, b, t] = [0, 0, 0];
    time = Math.max(time, 0);
    if (time > ts[ts.length - 1]!) [a, b] = [ts.length - 1, ts.length - 1];
    else if (time <= ts[0]!) {
        if (preCycle) [a, b, t] = [ts.length - 1, 0, time / ts[0]!];
    } else {
        b = ts.findIndex((x) => x >= time);
        a = b - 1;
        t = (time - ts[a]!) / (ts[b]! - ts[a]!);
    }
    return [a, b, t];
}

/**
 * UpdateCurvePolyTubeVertices: each tube vertex's ring center follows the interpolated curve, its
 * normal turns by the rotation from its tangent to the curve's (forward difference, backward at a
 * strand's end) and it sits at center + radius * normal. Native applies this frame to frame; after
 * a load it first poses time 0, then the current time, which this reproduces from the base mesh.
 */
function posePolytube(mesh: SceneMeshDesc, time: number, preCycle: boolean): StaticVertex[] {
    return stepPolytube(mesh, stepPolytube(mesh, mesh.vertices, 0, preCycle), time, preCycle);
}

function stepPolytube(mesh: SceneMeshDesc, from: StaticVertex[], time: number, preCycle: boolean): StaticVertex[] {
    const { times, curvePoints, strandLast } = mesh.polytubeCache!;
    const [a, b, t] = curveInterpolation(times, time, preCycle);
    const [pa, pb] = [curvePoints[a]!, curvePoints[b]!];
    const center = (v: number) => new float3(pa[v * 3]! + (pb[v * 3]! - pa[v * 3]!) * t, pa[v * 3 + 1]! + (pb[v * 3 + 1]! - pa[v * 3 + 1]!) * t, pa[v * 3 + 2]! + (pb[v * 3 + 2]! - pa[v * 3 + 2]!) * t);
    const unit = (v: float3) => {
        const l = Math.hypot(v.x, v.y, v.z);
        return new float3(v.x / l, v.y / l, v.z / l);
    };
    return from.map((base, i) => {
        const cv = Math.floor(i / 4);
        const p = center(cv);
        const q = strandLast[cv] ? center(cv - 1) : center(cv + 1);
        const tangent = strandLast[cv] ? unit(new float3(p.x - q.x, p.y - q.y, p.z - q.z)) : unit(new float3(q.x - p.x, q.y - p.y, q.z - p.z));
        const normal = rotateVector(fromToRotation(unit(new float3(base.tangent.x, base.tangent.y, base.tangent.z)), tangent), base.normal);
        const r = base.curveRadius ?? 0;
        let position = new float3(p.x + r * normal.x, p.y + r * normal.y, p.z + r * normal.z);
        if (![position.x, position.y, position.z].every(Number.isFinite)) position = p;
        return { ...base, position, normal, tangent: new float4(tangent.x, tangent.y, tangent.z, 1) };
    });
}

/** from_to_rotation (Utils/Math/Quaternion.slang). */
function fromToRotation(v1: float3, v2: float3): quatf {
    const d = v1.x * v2.x + v1.y * v2.y + v1.z * v2.z;
    if (d < -0.999999) {
        let tmp = new float3(0, -v1.z, v1.y); // cross((1, 0, 0), v1)
        if (Math.hypot(tmp.x, tmp.y, tmp.z) < 0.000001) tmp = new float3(v1.z, 0, -v1.x); // cross((0, 1, 0), v1)
        const l = Math.hypot(tmp.x, tmp.y, tmp.z);
        return new quatf(tmp.x / l, tmp.y / l, tmp.z / l, 0); // rotate_angle_axis(pi, tmp)
    }
    if (d > 0.999999) return new quatf(0, 0, 0, 1);
    const c = new float3(v1.y * v2.z - v1.z * v2.y, v1.z * v2.x - v1.x * v2.z, v1.x * v2.y - v1.y * v2.x);
    const l = Math.hypot(c.x, c.y, c.z, 1 + d);
    return new quatf(c.x / l, c.y / l, c.z / l, (1 + d) / l);
}

/** A cached curve's positions at `time` (calculateInterpolation, post-infinity Constant); radii and texcoords stay. */
function sampleCurveCache(curve: SceneCurveDesc, time: number, preCycle: boolean): Float32Array {
    const { times: ts, positions } = curve.vertexCache!;
    const [a, b, t] = curveInterpolation(ts, time, preCycle);
    const out = curve.positionsRadii.slice();
    const [pa, pb] = [positions[a]!, positions[b]!];
    for (let v = 0; v < out.length / 4; v++) for (let k = 0; k < 3; k++) out[v * 4 + k] = pa[v * 3 + k]! + (pb[v * 3 + k]! - pa[v * 3 + k]!) * t;
    return out;
}

/**
 * AnimatedVertexCache's mesh interpolation (calculateInterpolation + UpdateMeshVertices): looped
 * past the last sample, held or cycled before the first; positions and tangents lerp, normals and
 * tangent directions renormalize, texcoords stay the base mesh's.
 */
export function sampleVertexCache(cache: { times: number[]; frames: StaticVertex[][] }, time: number, preCycle: boolean, base: StaticVertex[], loop = true): StaticVertex[] {
    const ts = cache.times;
    let [a, b, t] = [0, 0, 0];
    if (Number.isFinite(time)) {
        time = Math.max(time, 0);
        const last = ts[ts.length - 1]!;
        // Post-infinity: Cycle while looping, else Constant (AnimatedVertexCache::updateMeshInterpolation).
        if (time > last) time = loop ? time % last : last;
        if (time <= ts[0]!) {
            if (preCycle) [a, b, t] = [ts.length - 1, 0, time / ts[0]!];
        } else {
            b = ts.findIndex((x) => x >= time);
            a = b - 1;
            t = (time - ts[a]!) / (ts[b]! - ts[a]!);
        }
    }
    const [fa, fb] = [cache.frames[a]!, cache.frames[b]!];
    const lerp3 = (x: float3, y: float3) => new float3(x.x + (y.x - x.x) * t, x.y + (y.y - x.y) * t, x.z + (y.z - x.z) * t);
    const unit = (v: float3) => {
        const l = Math.hypot(v.x, v.y, v.z) || 1;
        return new float3(v.x / l, v.y / l, v.z / l);
    };
    return base.map((v, i) => {
        const [va, vb] = [fa[i]!, fb[i]!];
        const tan = unit(lerp3(new float3(va.tangent.x, va.tangent.y, va.tangent.z), new float3(vb.tangent.x, vb.tangent.y, vb.tangent.z)));
        return {
            position: lerp3(va.position, vb.position),
            normal: unit(lerp3(va.normal, vb.normal)),
            tangent: new float4(tan.x, tan.y, tan.z, va.tangent.w + (vb.tangent.w - va.tangent.w) * t),
            texCrd: v.texCrd,
        };
    });
}

/** Mirrors Scene::Metadata: optional settings an importer found in the asset. */
export interface SceneMetadata {
    fNumber?: number;
    filmISO?: number;
    shutterSpeed?: number;
    samplesPerPixel?: number;
    maxDiffuseBounces?: number;
    maxSpecularBounces?: number;
    maxTransmissionBounces?: number;
    maxVolumeBounces?: number;
}

export interface SceneMeshDesc {
    vertices: StaticVertex[];
    indices: Uint32Array;
    materialID: number;
    /** Software ray-query mask, an unsigned byte. Defaults to Falcor's 0xff. */
    instanceMask?: number;
    /** World transform (row-major float4x4); identity if omitted. */
    transform?: float4x4;
    /** Animated scenes: index into the node graph whose global matrix drives this
     *  mesh's world transform (overrides `transform` each animated frame). */
    nodeID?: number;
    /** Skinned meshes: per-vertex joint binding; skinned to world in animate(). */
    skin?: SkinDesc;
    /** Morph-target meshes: blend-shape deltas applied before skinning in animate(). */
    morph?: MorphDesc;
    /** Vertex cache (AnimatedVertexCache's CachedMesh): per-sample vertices, times in seconds. */
    vertexCache?: { times: number[]; frames: StaticVertex[][] };
    /** Poly-tube curve cache (CachedCurve, PolyTube): per-sample ring centers, 4 tube vertices per center. */
    polytubeCache?: { times: number[]; curvePoints: Float32Array[]; strandLast: Uint8Array };
    /** Tangents SceneBuilder.resolve still has to generate (MikkTSpace + vertex merge); unset keeps them. */
    tangentSpace?: import("./TangentSpace.js").TangentSpaceMode;
    /** WebFalcor: TEXCOORD_1 per vertex (2 floats each), for materials whose texture slots read the second UV set. */
    texCrd1?: Float32Array;
}

/** Tessellated curve geometry (linear swept spheres; CurveTessellation). */
export interface SceneCurveDesc {
    /** xyz position + radius per vertex, concatenated (4 floats/vertex). */
    positionsRadii: Float32Array;
    /** uv per vertex (2 floats/vertex); zeros if absent. */
    texCrds: Float32Array | null;
    /** Segment-start indices (local to this curve's vertices). */
    indices: Uint32Array;
    materialID: number;
    /** Software ray-query mask, an unsigned byte. Defaults to Falcor's 0xff. */
    instanceMask?: number;
    /** World transform; identity if omitted. */
    transform?: float4x4;
    /** Curve vertex cache (CachedCurve): per-sample positions (xyz per vertex), times in seconds. */
    vertexCache?: { times: number[]; positions: Float32Array[] };
}

/** Named scene objects (graph nodes with meshes) and the material indices they use. */
export interface SceneObjectMaterials {
    /** Node name -> sorted unique material IDs. Nodes without a name are not addressable. */
    readonly objects: ReadonlyMap<string, readonly number[]>;
    /** Material ID -> how many named or unnamed mesh nodes use it (> 1 means an edit also changes other objects). */
    readonly users: ReadonlyMap<number, number>;
}

/** Derive object-to-material mapping directly from the scene's node graph and mesh descriptors. */
export function deriveObjectMaterials(
    nodes: readonly Pick<SceneNode, "name">[],
    meshes: readonly Pick<SceneMeshDesc, "nodeID" | "materialID">[],
): SceneObjectMaterials {
    const byNode = new Map<number, Set<number>>();
    const users = new Map<number, number>();
    for (const mesh of meshes) {
        if (mesh.nodeID !== undefined) {
            let ids = byNode.get(mesh.nodeID);
            if (!ids) {
                ids = new Set<number>();
                byNode.set(mesh.nodeID, ids);
            }
            ids.add(mesh.materialID);
        } else {
            users.set(mesh.materialID, (users.get(mesh.materialID) ?? 0) + 1);
        }
    }
    const objects = new Map<string, Set<number>>();
    for (const [nodeID, ids] of byNode) {
        for (const id of ids) users.set(id, (users.get(id) ?? 0) + 1);
        const name = nodes[nodeID]?.name;
        if (name && ids.size > 0) {
            let entry = objects.get(name);
            if (!entry) {
                entry = new Set<number>();
                objects.set(name, entry);
            }
            for (const id of ids) entry.add(id);
        }
    }
    return {
        objects: new Map([...objects].map(([name, ids]) => [name, [...ids].sort((a, b) => a - b)])),
        users,
    };
}

/** Mirrors MaterialSystem::MaterialStats. */
export interface MaterialStats {
    materialTypeCount: number;
    materialCount: number;
    materialOpaqueCount: number;
    materialMemoryInBytes: number;
    textureCount: number;
    textureCompressedCount: number;
    textureTexelCount: number;
    textureTexelChannelCount: number;
    textureMemoryInBytes: number;
}

/** Mirrors Scene::SceneStats (see Scene.getSceneStats). */
export interface SceneStats {
    meshCount: number;
    meshInstanceCount: number;
    meshInstanceOpaqueCount: number;
    transformCount: number;
    uniqueTriangleCount: number;
    uniqueVertexCount: number;
    instancedTriangleCount: number;
    instancedVertexCount: number;
    indexMemoryInBytes: number;
    vertexMemoryInBytes: number;
    geometryMemoryInBytes: number;
    animationMemoryInBytes: number;
    curveCount: number;
    curveInstanceCount: number;
    uniqueCurveSegmentCount: number;
    uniqueCurvePointCount: number;
    instancedCurveSegmentCount: number;
    instancedCurvePointCount: number;
    curveIndexMemoryInBytes: number;
    curveVertexMemoryInBytes: number;
    sdfGridCount: number;
    sdfGridDescriptorCount: number;
    sdfGridInstancesCount: number;
    sdfGridMemoryInBytes: number;
    customPrimitiveCount: number;
    materials: MaterialStats;
    blasGroupCount: number;
    blasCount: number;
    blasCompactedCount: number;
    blasOpaqueCount: number;
    blasGeometryCount: number;
    blasOpaqueGeometryCount: number;
    blasMemoryInBytes: number;
    blasScratchMemoryInBytes: number;
    tlasCount: number;
    tlasMemoryInBytes: number;
    tlasScratchMemoryInBytes: number;
    activeLightCount: number;
    totalLightCount: number;
    pointLightCount: number;
    directionalLightCount: number;
    rectLightCount: number;
    discLightCount: number;
    sphereLightCount: number;
    distantLightCount: number;
    lightsMemoryInBytes: number;
    envMapMemoryInBytes: number;
    emissiveMemoryInBytes: number;
    gridVolumeCount: number;
    gridVolumeMemoryInBytes: number;
    gridCount: number;
    gridVoxelCount: number;
    gridMemoryInBytes: number;
}

/** Mirrors LightCollection::MeshLightStats. */
export interface MeshLightStats {
    meshLightCount: number;
    triangleCount: number;
    meshesTextured: number;
    trianglesTextured: number;
    trianglesCulled: number;
    trianglesActiveUniform: number;
    trianglesActiveTextured: number;
    trianglesActive: number;
}

export interface SceneMaterialDesc {
    /** Material name; used by Scene.getMaterial(name). */
    name?: string;
    header?: Partial<MaterialHeaderDesc>;
    /** Parameters of a basic (standard/cloth/hair/PBRT) material. */
    basic: BasicMaterialDesc;
    /** Measured MERL BRDF; its table and albedo LUT live in the shared material buffer. */
    merl?: MERLBRDF;
    /** WebFalcor: data beyond the 128-byte blob (per-slot UV set/transform, ...); see MaterialExtension.ts. */
    extension?: MaterialExtensionDesc;
    /** Measured RGL BSDF; its tables, CDFs and albedo LUT live in the shared material buffer. */
    rgl?: RGLMeasurement;
    /** Several MERL BRDFs selected per texel by an index map (MERLMixMaterial). */
    merlMix?: MERLMixData;
    /** KHR_animation_pointer tracks targeting this material's scalar/color properties. */
    propertyAnimation?: MaterialPropertyAnimation;
}

/** Read-only snapshot of one imported material (owned by Scene, read by MaterialEdit / LightEdit). */
export interface ImportedMaterialBaseline {
    readonly index: number;
    readonly name: string;
    readonly header: Readonly<Partial<MaterialHeaderDesc>>;
    readonly basic: Readonly<BasicMaterialDesc>;
    readonly extension?: Readonly<MaterialExtensionDesc>;
}

/** Read-only snapshot of one imported analytic light (owned by Scene, read by LightEdit). */
export interface ImportedLightBaseline {
    readonly id: string;
    readonly index: number;
    readonly light: Readonly<AnalyticLight>;
}

/** Read-only snapshot of the imported environment map state (owned by Scene, read by LightEdit). */
export interface ImportedEnvironmentBaseline {
    readonly envMap: EnvMap | null;
    readonly intensity: number;
    readonly rotationDeg: readonly [number, number, number];
}

/** Read-only snapshot of the imported camera pose and optics (owned by Scene, read by CameraEdit/CameraShake/DollyZoom; A418). */
export interface ImportedCameraBaseline {
    readonly position: readonly [number, number, number];
    readonly target: readonly [number, number, number];
    readonly up: readonly [number, number, number];
    readonly focalLength: number;
    readonly frameHeight: number;
    readonly aspectRatio: number;
    readonly nearPlane: number;
    readonly farPlane: number;
    readonly projectionShift: readonly [number, number];
    readonly focalDistance: number;
    readonly apertureRadius: number;
    readonly orthographic: { readonly xmag: number; readonly ymag: number } | null;
}

/**
 * Documented read-only snapshot of the scene's imported materials, lights, environment, and camera (A223 / A418).
 * Owned by the Scene/loader; edit nodes only read it to restore baseline or layer non-destructive overrides.
 */
export interface SceneImportedBaseline {
    readonly materials: readonly ImportedMaterialBaseline[];
    readonly lights: readonly ImportedLightBaseline[];
    readonly environment: ImportedEnvironmentBaseline;
    readonly camera: ImportedCameraBaseline;
}

function snapshotCameraBaseline(cam: Camera): ImportedCameraBaseline {
    const p = cam.getPosition();
    const t = cam.getTarget();
    const u = cam.getUpVector();
    const shift = cam.getProjectionShift();
    const ortho = cam.getOrthographic();
    return Object.freeze({
        position: Object.freeze([p.x, p.y, p.z] as const),
        target: Object.freeze([t.x, t.y, t.z] as const),
        up: Object.freeze([u.x, u.y, u.z] as const),
        focalLength: cam.getFocalLength(),
        frameHeight: cam.getFrameHeight(),
        aspectRatio: cam.getAspectRatio(),
        nearPlane: cam.getNearPlane(),
        farPlane: cam.getFarPlane(),
        projectionShift: Object.freeze([shift.x, shift.y] as const),
        focalDistance: cam.getFocalDistance(),
        apertureRadius: cam.getApertureRadius(),
        orthographic: ortho ? Object.freeze({ xmag: ortho.xmag, ymag: ortho.ymag }) : null,
    });
}

function applyCameraBaseline(cam: Camera, snap: ImportedCameraBaseline): void {
    cam.setPosition(new float3(snap.position[0], snap.position[1], snap.position[2]));
    cam.setTarget(new float3(snap.target[0], snap.target[1], snap.target[2]));
    cam.setUpVector(new float3(snap.up[0], snap.up[1], snap.up[2]));
    cam.setFrameHeight(snap.frameHeight);
    cam.setAspectRatio(snap.aspectRatio);
    if (snap.orthographic) {
        cam.setOrthographic(snap.orthographic.xmag, snap.orthographic.ymag);
    } else {
        cam.setPerspective();
        cam.setFocalLength(snap.focalLength);
    }
    cam.setDepthRange(snap.nearPlane, snap.farPlane);
    cam.setProjectionShift(snap.projectionShift[0], snap.projectionShift[1]);
    cam.setFocalDistance(snap.focalDistance);
    cam.setApertureRadius(snap.apertureRadius);
}

function cloneBasicDesc(b: BasicMaterialDesc): BasicMaterialDesc {
    return {
        ...b,
        ...(b.baseColor && { baseColor: new float4(b.baseColor.x, b.baseColor.y, b.baseColor.z, b.baseColor.w) }),
        ...(b.specular && { specular: new float4(b.specular.x, b.specular.y, b.specular.z, b.specular.w) }),
        ...(b.emissive && { emissive: new float3(b.emissive.x, b.emissive.y, b.emissive.z) }),
        ...(b.transmission && { transmission: new float3(b.transmission.x, b.transmission.y, b.transmission.z) }),
        ...(b.volumeAbsorption && { volumeAbsorption: new float3(b.volumeAbsorption.x, b.volumeAbsorption.y, b.volumeAbsorption.z) }),
        ...(b.volumeScattering && { volumeScattering: new float3(b.volumeScattering.x, b.volumeScattering.y, b.volumeScattering.z) }),
    };
}

function cloneAnalyticLight(l: AnalyticLight): AnalyticLight {
    return {
        type: l.type,
        name: l.name,
        active: l.active,
        animated: l.animated,
        intensity: l.intensity.clone(),
        posW: l.posW?.clone(),
        dirW: l.dirW?.clone(),
        angularDiameterDeg: l.angularDiameterDeg,
        openingAngle: l.openingAngle,
        penumbraAngle: l.penumbraAngle,
        radius: l.radius,
        spotFalloff: l.spotFalloff,
        spotFocus: l.spotFocus,
        range: l.range,
        castShadow: l.castShadow,
        transMat: l.transMat?.clone(),
        nodeID: l.nodeID,
        propertyAnimation: l.propertyAnimation,
    };
}

/** The textureID of a Texture-mode handle, else undefined (uniform and invalid handles have none). */
const textureIDOf = (handle: number | undefined): number | undefined =>
    handle !== undefined && ((handle >>> 29) & 0x3) === TextureHandleMode.Texture ? handle & 0x1fffffff : undefined;

/**
 * Mirrors StandardMaterial::updateDeltaSpecularFlag: a material is delta
 * specular when it has no rough lobe and nothing diffuse (or is fully
 * transmissive). Only StandardMaterial computes it; the flag feeds the path
 * tracer's coherence hints.
 */
function isDeltaSpecularStandard(header: MaterialHeaderDesc, basic: BasicMaterialDesc): boolean {
    if ((header.materialType ?? MaterialType.Standard) !== MaterialType.Standard) return false;
    const base = basic.baseColor;
    let isNonDiffuse = textureIDOf(basic.texBaseColor) === undefined && (base ? base.x === 0 && base.y === 0 && base.z === 0 : false) && (basic.diffuseTransmission ?? 0) === 0;
    // A transmission-weight texture can make parts of the surface opaque, so only an untextured weight of 1 counts.
    const isFullyTransmissive = (basic.specularTransmission ?? 0) >= 1 && textureIDOf(basic.texSpecularTransmission) === undefined;
    let isDelta = false;
    if ((basic.shadingModel ?? ShadingModel.MetalRough) === ShadingModel.MetalRough && textureIDOf(basic.texSpecular) === undefined) {
        // Specular green is roughness and blue is metallic in metal-rough mode.
        const spec = basic.specular ?? new float4(0, 0.5, 0, 0);
        isDelta = f16Round(spec.y) === 0;
        if (f16Round(spec.z) >= 1) isNonDiffuse = true;
    }
    return isDelta && (isNonDiffuse || isFullyTransmissive);
}

/** The value a parameter has after the float16 packing native compares. */
function f16Round(v: number): number {
    return float16ToFloat32(float32ToFloat16(v));
}

/** BasicMaterial::adjustDoubleSidedFlag: transmissive or displaced materials are double-sided. */
export function isEffectivelyDoubleSided(header: Partial<MaterialHeaderDesc>, basic: BasicMaterialDesc): boolean {
    return !!header.doubleSided || (basic.diffuseTransmission ?? 0) > 0 || (basic.specularTransmission ?? 0) > 0 || basic.texDisplacement !== undefined;
}

/** Material types whose base color slot has an alpha channel (BasicMaterial::isAlphaSupported). */
const kAlphaSupportedMaterials = new Set([MaterialType.Standard, MaterialType.Cloth, MaterialType.PBRTDiffuse, MaterialType.PBRTConductor, MaterialType.PBRTCoatedConductor, MaterialType.PBRTCoatedDiffuse, MaterialType.PBRTDiffuseTransmission]);

/** BvhTriangle flags bit 0: the transform mirrors, so DXR's object-space facing is the world winding reversed. */
function windingFlipFlag(m: float4x4): number {
    const d = m.data;
    const det = d[0]! * (d[5]! * d[10]! - d[6]! * d[9]!) - d[1]! * (d[4]! * d[10]! - d[6]! * d[8]!) + d[2]! * (d[4]! * d[9]! - d[5]! * d[8]!);
    return det < 0 ? 1 : 0;
}

/** GeometryInstanceFlags::IsDynamic (SceneTypes.slang): the raster and getPrevPosW read previous positions from prevVertices. */
const kGeometryInstanceIsDynamic = 0x2;

/** Writes node `index`'s world matrix and its inverse transpose into a worldMatrices blob of `nodeCount` nodes. */
function putNodeMatrix(blob: Float32Array, nodeCount: number, index: number, m: float4x4): void {
    blob.set(m.toArray(), index * 16);
    blob.set(transpose(inverse(m, true)).toArray(), (nodeCount + index) * 16);
}

/**
 * Posed object-space vertices in world space: positions by `m`, tangents by its upper 3x3, normals by its inverse
 * transpose (both normalised). The deformation stage evaluates on these; identity matrices return the input as is.
 */
function worldVerticesOf(vertices: StaticVertex[], m: float4x4): StaticVertex[] {
    if (m.toArray().every((value, i) => value === (i % 5 === 0 ? 1 : 0))) return vertices;
    const normalMatrix = transpose(inverse(m, true));
    return vertices.map((v) => {
        const tangent = normalize3(transformVector(m, new float3(v.tangent.x, v.tangent.y, v.tangent.z)));
        const out: StaticVertex = {
            position: transformPoint(m, v.position),
            normal: normalize3(transformVector(normalMatrix, v.normal)),
            tangent: new float4(tangent.x, tangent.y, tangent.z, v.tangent.w),
            texCrd: v.texCrd,
        };
        if (v.curveRadius !== undefined) out.curveRadius = v.curveRadius;
        return out;
    });
}

export class Scene {
    /**
     * WebFalcor (A478), opt-in, default off: scene-independent hit-info bit widths (29 instance bits, 31 primitive bits,
     * so HitInfo always uses its two-word layout) instead of the per-scene minimum. The per-scene widths are part of
     * every scene program's define key, so with this off each new scene recompiles VBuffer/PathTracer programs even when
     * nothing else differs. Viewers that swap scenes into one live graph set it before importing any scene; it must
     * not change while a scene is in use (programs and VBuffers of that scene keep the layout they were built with).
     */
    static stableHitInfoLayout = false;

    /** Mirrors Scene's camera list; `camera` is the selected one (Scene::getCamera/selectCamera). */
    private cameraList: Camera[] = [new Camera()];
    private activeCameraIndex = 0;
    /** Index of the camera bound to cameraNodeID (the imported, animated one). */
    private animatedCameraIndex = 0;

    /**
     * Cameras rendering in place of the selected one while withCameraOverride() runs, innermost last. They never join
     * the camera list, so the selected camera, its pose, jitter and previous-frame matrix stay untouched.
     */
    private readonly cameraOverrides: Camera[] = [];

    /** The selected camera, or the innermost override while withCameraOverride() runs. */
    get camera(): Camera {
        return this.cameraOverrides[this.cameraOverrides.length - 1] ?? this.cameraList[this.activeCameraIndex]!;
    }

    /** Mirrors the Python `scene.camera = cam` property: selects `cam` from the camera list. */
    set camera(camera: Camera) {
        this.selectCamera(camera);
    }

    /**
     * Runs `render` with `camera` as the scene camera and restores the previous one afterwards, also when `render`
     * throws. Everything that reads `scene.camera` meanwhile sees `camera`: passes, bindShaderData and
     * RenderGraph.execute, whose beginFrame() then advances `camera`, so a derived view keeps its own previous-frame
     * matrix. Calls nest (a portal view inside a cube face). Web addition for MultiViewSubgraph; no native counterpart.
     */
    withCameraOverride<T>(camera: Camera, render: () => T): T {
        this.cameraOverrides.push(camera);
        try {
            return render();
        } finally {
            this.cameraOverrides.pop();
        }
    }

    /** True while withCameraOverride() runs, i.e. `camera` is a derived view rather than the selected camera. */
    hasCameraOverride(): boolean {
        return this.cameraOverrides.length > 0;
    }

    /** Mirrors Scene::getCameras. */
    getCameras(): Camera[] {
        return [...this.cameraList];
    }

    /** Python-facing alias (`scene.cameras`). */
    get cameras(): Camera[] {
        return this.getCameras();
    }

    /** Mirrors Scene::selectCamera (by index or instance); the new camera keeps the frame's aspect ratio. */
    selectCamera(camera: Camera | number): void {
        // Selecting would copy the override's aspect ratio and change the camera the override returns to.
        if (this.hasCameraOverride()) throw new RuntimeError("Scene.selectCamera: not allowed while a camera override renders");
        const index = typeof camera === "number" ? camera : this.cameraList.indexOf(camera);
        if (index < 0 || index >= this.cameraList.length) throw new RuntimeError(`Scene.selectCamera: camera ${typeof camera === "number" ? camera : "instance"} is not in the scene`);
        if (index === this.activeCameraIndex) return;
        const aspect = this.camera.getAspectRatio();
        this.activeCameraIndex = index;
        this.camera.setAspectRatio(aspect);
    }

    /** Index of the selected camera in getCameras() (Scene::mSelectedCamera). */
    getSelectedCameraIndex(): number {
        return this.activeCameraIndex;
    }

    /** Saved camera poses (Scene::Viewpoint); index 0 is the default one. */
    private readonly viewpoints: { index: number; position: float3; target: float3; up: float3 }[] = [];
    private currentViewpoint = 0;

    /** Mirrors Scene::addViewpoint: the current camera pose, or the given one, becomes the current viewpoint. */
    addViewpoint(position?: float3, target?: float3, up?: float3, cameraIndex = this.activeCameraIndex): void {
        const camera = this.camera;
        const v = (p: { x: number; y: number; z: number }) => new float3(Number(p.x), Number(p.y), Number(p.z));
        this.viewpoints.push({ index: cameraIndex, position: v(position ?? camera.getPosition()), target: v(target ?? camera.getTarget()), up: v(up ?? camera.getUpVector()) });
        this.currentViewpoint = this.viewpoints.length - 1;
    }
    /** Mirrors Scene::removeViewpoint (the default viewpoint stays). */
    removeViewpoint(): void {
        if (this.currentViewpoint === 0) {
            Logger.warning("Cannot remove default viewpoint.");
            return;
        }
        this.viewpoints.splice(this.currentViewpoint, 1);
        this.currentViewpoint = Math.min(this.currentViewpoint, this.viewpoints.length - 1);
    }
    /** Mirrors Scene::selectViewpoint: selects its camera and moves it to the saved pose. */
    selectViewpoint(index: number): void {
        const vp = this.viewpoints[index];
        if (!vp) {
            Logger.warning("Viewpoint does not exist.");
            return;
        }
        this.selectCamera(vp.index);
        this.camera.setPosition(vp.position);
        this.camera.setTarget(vp.target);
        this.camera.setUpVector(vp.up);
        this.currentViewpoint = index;
    }
    getViewpointCount(): number {
        return this.viewpoints.length;
    }
    getCurrentViewpoint(): number {
        return this.currentViewpoint;
    }
    /** The "Save Viewpoints" text: one camera keyframe per viewpoint over `animationLength`, closing on the first. */
    getViewpointsScript(animationLength: number): string {
        const f = (v: float3) => `float3(${v.x}, ${v.y}, ${v.z})`;
        const line = (t: number, vp: (typeof this.viewpoints)[number]) => `${t}, Transform(position = ${f(vp.position)}, target = ${f(vp.target)}, up = ${f(vp.up)})`;
        const lines = this.viewpoints.map((vp, i) => line((animationLength * i) / this.viewpoints.length, vp));
        lines.push(line(animationLength, this.viewpoints[0]!));
        return lines.join("\n") + "\n";
    }

    getAnimatedCameraIndex(): number {
        return this.animatedCameraIndex;
    }

    /** SceneBuilder hookup: every camera the scene defines, the selected one, and which one the node animates. */
    setCameraList(cameras: Camera[], active: number, animated = 0): void {
        if (cameras.length === 0) return;
        this.cameraList = cameras;
        this.activeCameraIndex = Math.min(Math.max(active, 0), cameras.length - 1);
        this.animatedCameraIndex = animated;
        // Native adds the default viewpoint (the selected camera's pose) at scene creation.
        this.viewpoints.length = 0;
        this.addViewpoint();
        this._importedCamera = snapshotCameraBaseline(this.camera);
        if (this.cameraNodeID !== undefined && cameras[animated]) cameras[animated]!.hasAnimation = true;
        // Fold KHR_animation_pointer camera property tracks into the scene's animation range.
        const cameraPropertyRanges = cameras.flatMap((cam) => (cam.propertyAnimation ? [cameraPropertyTimeRange(cam.propertyAnimation)] : []));
        if (cameraPropertyRanges.length > 0) {
            this.hasAnimatedCameraOrLights = true;
            const cStart = Math.min(...cameraPropertyRanges.map((r) => r.start));
            const cEnd = Math.max(...cameraPropertyRanges.map((r) => r.end));
            if (!this.animData) {
                this.animData = { nodes: [], channels: [], start: cStart, duration: cEnd, weightTracks: [] };
            } else {
                this.animData.start = Math.min(this.animData.start, cStart);
                this.animData.duration = Math.max(this.animData.duration, cEnd);
            }
        }
        // Native's first scene update poses animated cameras, lights, and materials at time 0.
        if (this.animData && (this.hasAnimatedCameraOrLights || this.hasAnimatedMaterials) && this.animationEnabled) {
            this.updateAnimatedCameraAndLights(evaluateGlobals(this.animData, 0), 0);
        }
    }
    readonly gridVolumes: import("./Volume/GridVolume.js").GridVolume[] = [];

    /**
     * Python `scene.stats`: native's flat SceneStats dict (materials fields inlined), plus the
     * web's own short counters (instances, materials, textures, vertices, triangles).
     */
    get stats(): { instances: number; materials: number; textures: number; vertices: number; triangles: number } & Omit<SceneStats, "materials"> & MaterialStats {
        const { materials, ...rest } = this.getSceneStats();
        return {
            ...rest,
            ...materials,
            instances: this.instanceCount,
            materials: this.materialCount,
            textures: this.textureCount,
            vertices: this.vertexTotal,
            triangles: this.triangleTotal,
        };
    }

    /**
     * Mirrors Scene::getSceneStats (native field names). §9: the web has no BLAS/TLAS; its software
     * BVH is reported as one TLAS-less BLAS group, and memory figures are packed resource sizes.
     */
    getSceneStats(): SceneStats {
        const size = (...names: string[]) => names.reduce((sum, n) => sum + (this.buffers[n]?.size ?? 0), 0);
        const meshes = this.lcMeshes;
        const firstOfMesh = new Map<number, number>();
        this.meshIDs.forEach((id, i) => firstOfMesh.has(id) || firstOfMesh.set(id, i));
        const opaque = this.materialDescs.map((m) => {
            const header: MaterialHeaderDesc = { materialType: MaterialType.Standard, ...m.header };
            return (header.alphaMode ?? this.deriveAlphaMode(header, m.basic)) === AlphaMode.Opaque;
        });
        const lightsOf = (t: LightType) => this.analyticLights.filter((l) => l.type === t).length;
        // Textures as loaded (TextureManager sources); memory is what the bucket arrays take.
        const tm = this.lcTextureManager;
        let texelCount = 0, channelCount = 0, compressed = 0;
        for (let id = 0; id < tm.count; id++) {
            const src = tm.getSource(id)!;
            const c = src.compressed;
            const levels = c ? c.levels.length : src.mips ? src.mips.length + 1 : Math.floor(Math.log2(Math.max(src.bitmap.width, src.bitmap.height))) + 1;
            const [w, h] = c ? [c.width, c.height] : [src.bitmap.width, src.bitmap.height];
            let texels = 0;
            for (let mip = 0; mip < levels; mip++) texels += Math.max(1, w >> mip) * Math.max(1, h >> mip);
            texelCount += texels;
            channelCount += texels * (c ? getFormatChannelCount(c.format) : 4);
            if (c) compressed++;
        }
        const grids = [...new Set(this.gridVolumes.flatMap((v) => [...v.getGridSequence("density"), ...v.getGridSequence("emission")]))];
        const curveSegments = this.sceneCurves.reduce((n, c) => n + c.indices.length, 0);
        const curvePoints = this.sceneCurves.reduce((n, c) => n + c.positionsRadii.length / 4, 0);
        const bvhMemory = size("bvhNodes");
        return {
            meshCount: firstOfMesh.size,
            meshInstanceCount: meshes.length,
            meshInstanceOpaqueCount: meshes.filter((m) => opaque[m.materialID] ?? true).length,
            transformCount: meshes.length + this.sdfGrids.length + this.sceneCurves.length,
            uniqueTriangleCount: [...firstOfMesh.values()].reduce((n, i) => n + meshes[i]!.indices.length / 3, 0),
            uniqueVertexCount: [...firstOfMesh.values()].reduce((n, i) => n + meshes[i]!.vertices.length, 0),
            instancedTriangleCount: this.triangleTotal,
            instancedVertexCount: this.vertexTotal,
            indexMemoryInBytes: size("indices"),
            vertexMemoryInBytes: size("vertices", "prevVertices"),
            geometryMemoryInBytes: size("meshes", "geometryInstances", "drawIDs"),
            animationMemoryInBytes: size("worldMatrices", "prevWorldMatrices"),
            curveCount: this.sceneCurves.length,
            curveInstanceCount: this.sceneCurves.length,
            uniqueCurveSegmentCount: curveSegments,
            uniqueCurvePointCount: curvePoints,
            instancedCurveSegmentCount: curveSegments,
            instancedCurvePointCount: curvePoints,
            curveIndexMemoryInBytes: size("curveIndices"),
            curveVertexMemoryInBytes: size("curveVertices", "curves"),
            sdfGridCount: new Set(this.sdfGrids.map((d) => d.grid)).size,
            sdfGridDescriptorCount: new Set(this.sdfGrids.map((d) => d.grid)).size,
            sdfGridInstancesCount: this.sdfGrids.length,
            sdfGridMemoryInBytes: Object.keys(this.buffers).filter((n) => n.startsWith("sdf")).reduce((n, k) => n + this.buffers[k]!.size, 0) + (this.sdfAtlasTexture?.getTextureSizeInBytes() ?? 0),
            customPrimitiveCount: this.customPrimitives.length,
            materials: {
                materialTypeCount: this.materialTypes.size,
                materialCount: this.materialDescs.length,
                materialOpaqueCount: opaque.filter(Boolean).length,
                materialMemoryInBytes: size("materialData"),
                // Native also registers measured materials' albedo LUTs and MERLMix index maps as textures.
                textureCount: tm.count + this.measuredTextures.count,
                textureCompressedCount: compressed,
                textureTexelCount: texelCount + this.measuredTextures.texels,
                textureTexelChannelCount: channelCount + this.measuredTextures.texels * 4,
                textureMemoryInBytes: this.builtTextureCount > 0 ? this.textureBuckets.reduce((n, t) => n + t.getTextureSizeInBytes(), 0) : 0,
            },
            blasGroupCount: bvhMemory > 0 ? 1 : 0,
            blasCount: bvhMemory > 0 ? 1 : 0,
            blasCompactedCount: 0,
            blasOpaqueCount: bvhMemory > 0 && meshes.every((m) => opaque[m.materialID] ?? true) ? 1 : 0,
            blasGeometryCount: meshes.length,
            blasOpaqueGeometryCount: meshes.filter((m) => opaque[m.materialID] ?? true).length,
            blasMemoryInBytes: bvhMemory,
            blasScratchMemoryInBytes: 0,
            tlasCount: 0,
            tlasMemoryInBytes: 0,
            tlasScratchMemoryInBytes: 0,
            activeLightCount: this.activeLights.length,
            totalLightCount: this.analyticLights.length,
            pointLightCount: lightsOf(LightType.Point),
            directionalLightCount: lightsOf(LightType.Directional),
            rectLightCount: lightsOf(LightType.Rect),
            discLightCount: lightsOf(LightType.Disc),
            sphereLightCount: lightsOf(LightType.Sphere),
            distantLightCount: lightsOf(LightType.Distant),
            lightsMemoryInBytes: size("lights"),
            envMapMemoryInBytes: this.mEnvMap?.texture.getTextureSizeInBytes() ?? 0,
            emissiveMemoryInBytes: size("emissiveTriangles", "emissiveFlux", "emissiveActiveTriangles", "emissiveTriToActive", "emissiveMeshData", "emissivePerMeshInstanceOffset"),
            gridVolumeCount: this.gridVolumes.length,
            gridVolumeMemoryInBytes: this.gridVolumes.length > 0 ? size("gridVolumesData") : 0,
            gridCount: grids.length,
            gridVoxelCount: grids.reduce((n, g) => n + g.voxelCount, 0),
            gridMemoryInBytes: grids.reduce((n, g) => n + g.getGridSizeInBytes(), 0),
        };
    }

    /** Mirrors LightCollection::getStats (MeshLightStats). */
    getMeshLightStats(): MeshLightStats {
        const stats: MeshLightStats = { meshLightCount: this.emissiveMeshCount, triangleCount: this.emissiveTriangleCount, meshesTextured: 0, trianglesTextured: 0, trianglesCulled: 0, trianglesActiveUniform: 0, trianglesActiveTextured: 0, trianglesActive: 0 };
        const textured = (materialID: number) => this.materialDescs[materialID]?.basic.texEmissive !== undefined;
        for (let i = 0; i < this.emissiveMeshCount; i++) {
            const [triOffset, triCount, materialID] = [this.emissiveMeshData[i * 4 + 1]!, this.emissiveMeshData[i * 4 + 2]!, this.emissiveMeshData[i * 4 + 3]!];
            if (textured(materialID)) {
                stats.meshesTextured++;
                stats.trianglesTextured += triCount;
            }
            for (let t = triOffset; t < triOffset + triCount; t++) {
                if (this.emissiveFluxes[t] === 0) stats.trianglesCulled++;
                else if (textured(materialID)) stats.trianglesActiveTextured++;
                else stats.trianglesActiveUniform++;
            }
        }
        stats.trianglesActive = stats.trianglesActiveUniform + stats.trianglesActiveTextured;
        return stats;
    }

    /** The "Statistics" text of Scene::renderUI. */
    getSceneStatsText(): string {
        const s = this.getSceneStats();
        const m = s.materials;
        const b = formatByteSize;
        const bounds = this.worldBounds;
        const total =
            s.indexMemoryInBytes + s.vertexMemoryInBytes + s.geometryMemoryInBytes + s.animationMemoryInBytes + s.curveIndexMemoryInBytes + s.curveVertexMemoryInBytes + s.sdfGridMemoryInBytes +
            m.materialMemoryInBytes + m.textureMemoryInBytes + s.blasMemoryInBytes + s.blasScratchMemoryInBytes + s.tlasMemoryInBytes + s.tlasScratchMemoryInBytes +
            s.lightsMemoryInBytes + s.envMapMemoryInBytes + s.emissiveMemoryInBytes + s.gridVolumeMemoryInBytes + s.gridMemoryInBytes;
        const lines = [
            `Path: ${this.importPaths.at(-1) ?? ""}`,
            `Bounds: (${bounds?.min.join(",") ?? "0,0,0"})-(${bounds?.max.join(",") ?? "0,0,0"})`,
            `Total scene memory: ${b(total)}`,
            "Geometry stats:",
            `  Mesh count: ${s.meshCount}`,
            `  Mesh instance count (total): ${s.meshInstanceCount}`,
            `  Mesh instance count (opaque): ${s.meshInstanceOpaqueCount}`,
            `  Mesh instance count (non-opaque): ${s.meshInstanceCount - s.meshInstanceOpaqueCount}`,
            `  Transform matrix count: ${s.transformCount}`,
            `  Unique triangle count: ${s.uniqueTriangleCount}`,
            `  Unique vertex count: ${s.uniqueVertexCount}`,
            `  Instanced triangle count: ${s.instancedTriangleCount}`,
            `  Instanced vertex count: ${s.instancedVertexCount}`,
            `  Index  buffer memory: ${b(s.indexMemoryInBytes)}`,
            `  Vertex buffer memory: ${b(s.vertexMemoryInBytes)}`,
            `  Geometry data memory: ${b(s.geometryMemoryInBytes)}`,
            `  Animation data memory: ${b(s.animationMemoryInBytes)}`,
            `  Curve count: ${s.curveCount}`,
            `  Curve instance count: ${s.curveInstanceCount}`,
            `  Unique curve segment count: ${s.uniqueCurveSegmentCount}`,
            `  Unique curve point count: ${s.uniqueCurvePointCount}`,
            `  Instanced curve segment count: ${s.instancedCurveSegmentCount}`,
            `  Instanced curve point count: ${s.instancedCurvePointCount}`,
            `  Curve index buffer memory: ${b(s.curveIndexMemoryInBytes)}`,
            `  Curve vertex buffer memory: ${b(s.curveVertexMemoryInBytes)}`,
            `  SDF grid count: ${s.sdfGridCount}`,
            `  SDF grid descriptor count: ${s.sdfGridDescriptorCount}`,
            `  SDF grid instances count: ${s.sdfGridInstancesCount}`,
            `  SDF grid memory: ${b(s.sdfGridMemoryInBytes)}`,
            `  Custom primitive count: ${s.customPrimitiveCount}`,
            "",
            "Raytracing stats (software BVH):",
            `  BLAS groups: ${s.blasGroupCount}`,
            `  BLAS count (total): ${s.blasCount}`,
            `  BLAS count (compacted): ${s.blasCompactedCount}`,
            `  BLAS count (opaque): ${s.blasOpaqueCount}`,
            `  BLAS count (non-opaque): ${s.blasCount - s.blasOpaqueCount}`,
            `  BLAS geometries (total): ${s.blasGeometryCount}`,
            `  BLAS geometries (opaque): ${s.blasOpaqueGeometryCount}`,
            `  BLAS geometries (non-opaque): ${s.blasGeometryCount - s.blasOpaqueGeometryCount}`,
            `  BLAS memory (final): ${b(s.blasMemoryInBytes)}`,
            `  BLAS memory (scratch): ${b(s.blasScratchMemoryInBytes)}`,
            `  TLAS count: ${s.tlasCount}`,
            `  TLAS memory (final): ${b(s.tlasMemoryInBytes)}`,
            `  TLAS memory (scratch): ${b(s.tlasScratchMemoryInBytes)}`,
            "",
            "Materials stats:",
            `  Material types: ${m.materialTypeCount}`,
            `  Material count (total): ${m.materialCount}`,
            `  Material count (opaque): ${m.materialOpaqueCount}`,
            `  Material count (non-opaque): ${m.materialCount - m.materialOpaqueCount}`,
            `  Material memory: ${b(m.materialMemoryInBytes)}`,
            `  Texture count (total): ${m.textureCount}`,
            `  Texture count (compressed): ${m.textureCompressedCount}`,
            `  Texture texel count: ${m.textureTexelCount}`,
            `  Texture memory: ${b(m.textureMemoryInBytes)}`,
            `  Bytes/texel (average): ${(m.textureTexelCount > 0 ? m.textureMemoryInBytes / m.textureTexelCount : 0).toFixed(2)}`,
            // Native divides by zero here for texture-less scenes (prints nan).
            `  Channels/texel (average): ${(m.textureTexelChannelCount / m.textureTexelCount).toFixed(2)}`,
            "",
            "Analytic light stats:",
            `  Active light count: ${s.activeLightCount}`,
            `  Total light count: ${s.totalLightCount}`,
            `  Point light count: ${s.pointLightCount}`,
            `  Directional light count: ${s.directionalLightCount}`,
            `  Rect light count: ${s.rectLightCount}`,
            `  Disc light count: ${s.discLightCount}`,
            `  Sphere light count: ${s.sphereLightCount}`,
            `  Distant light count: ${s.distantLightCount}`,
            `  Analytic lights memory: ${b(s.lightsMemoryInBytes)}`,
            "",
            "Emissive light stats:",
        ];
        if (this.emissiveMeshCount > 0) {
            const e = this.getMeshLightStats();
            lines.push(
                `  Active triangle count: ${e.trianglesActive}`,
                `  Active uniform triangle count: ${e.trianglesActiveUniform}`,
                `  Active textured triangle count: ${e.trianglesActiveTextured}`,
                "  Details:",
                `    Total mesh count: ${e.meshLightCount}`,
                `    Textured mesh count: ${e.meshesTextured}`,
                `    Total triangle count: ${e.triangleCount}`,
                `    Texture triangle count: ${e.trianglesTextured}`,
                `    Culled triangle count: ${e.trianglesCulled}`,
                `  Emissive lights memory: ${b(s.emissiveMemoryInBytes)}`,
            );
        } else lines.push("  N/A");
        lines.push("", "Environment map:");
        if (this.mEnvMap) lines.push(`  Filename: ${this.mEnvMap.path}`, `  Resolution: ${this.mEnvMap.texture.width}x${this.mEnvMap.texture.height}`, `  Texture memory: ${b(s.envMapMemoryInBytes)}`);
        else lines.push("  N/A");
        lines.push(
            "",
            "Grid volume stats:",
            `  Grid volume count: ${s.gridVolumeCount}`,
            `  Grid volume memory: ${b(s.gridVolumeMemoryInBytes)}`,
            "",
            "Grid stats:",
            `  Grid count: ${s.gridCount}`,
            `  Grid voxel count: ${s.gridVoxelCount}`,
            `  Grid memory: ${b(s.gridMemoryInBytes)}`,
            "",
        );
        return lines.join("\n");
    }

    /** World-space geometry AABB (BVH root); null for geometry-less scenes. */
    worldBounds: { min: [number, number, number]; max: [number, number, number] } | null = null;

    private gridCount = 0;
    private grid0Stats: { minIndex: [number, number, number]; minValue: number; maxIndex: [number, number, number]; maxValue: number } | null = null;

    /** Stats of grid 0 (diagnostics/tests). */
    get gridStats(): { minIndex: [number, number, number]; minValue: number; maxIndex: [number, number, number]; maxValue: number } | null {
        return this.grid0Stats;
    }
    private buffers: Record<string, Buffer> = {};
    /** Material texture arrays (TextureManager buckets); the shader binds kMaxTextureBuckets. */
    private textureBuckets: Texture[] = [];
    private texInfoTexture!: Texture;
    private dummyTexture: Texture;
    /** IES profile shared by materials with `lightProfileEnabled` (MaterialSystem::mpLightProfile). */
    lightProfile: LightProfile | null = null;
    private texture3D: Texture;
    private sampler: Sampler;
    private materialCount = 0;
    /** Mirrors Scene::getMaterialCount. */
    getMaterialCount(): number {
        return this.materialCount;
    }
    /** Named scene objects (graph nodes with meshes) and the material IDs they reference. */
    getObjectMaterials(): SceneObjectMaterials {
        return this.objectMaterials;
    }
    /**
     * Whether any StandardMaterial has specularTransmission > 0: the materials GlassRefraction shows as glass, and the
     * ones DeferredLighting then composites see-through (checked per frame, so material edits take effect).
     */
    hasSpecularTransmission(): boolean {
        return this.materialDescs.some(
            (material) =>
                (material.header?.materialType ?? MaterialType.Standard) === MaterialType.Standard &&
                (material.basic.specularTransmission ?? 0) > 0,
        );
    }
    /** Whether any material uses glTF alphaMode BLEND (excluded from opaque G-buffer/CSM, drawn in ForwardAlphaBlend). */
    hasAlphaBlend(): boolean {
        return this.materialDescs.some((material) => material.header?.alphaBlend === true);
    }
    /** Whether any material is KHR_materials_unlit (camera-only: secondary rays pass through it; A387). */
    hasUnlit(): boolean {
        return this.materialDescs.some((material) => material.header?.unlit === true);
    }
    /** Whether mesh instance `instanceID` uses a KHR_materials_unlit material (no shadow caster, A387). */
    isUnlitInstance(instanceID: number): boolean {
        const materialID = this.meshMaterialIDs[instanceID];
        return materialID !== undefined && this.materialDescs[materialID]?.header?.unlit === true;
    }
    /** Whether mesh instance `instanceID` uses an alpha-blended material. */
    isAlphaBlendInstance(instanceID: number): boolean {
        const materialID = this.meshMaterialIDs[instanceID];
        return materialID !== undefined && this.materialDescs[materialID]?.header?.alphaBlend === true;
    }
    /** Uses the same effective double-sided flag as the packed shader material header. */
    isDoubleSidedInstance(instanceID: number): boolean {
        const materialID = this.meshMaterialIDs[instanceID];
        const material = materialID === undefined ? undefined : this.materialDescs[materialID];
        return material !== undefined && isEffectivelyDoubleSided(material.header ?? {}, material.basic);
    }
    /** A mesh that needs forward specular transmission, even when some of its texels are opaque. */
    isSpecularTransmissionInstance(instanceID: number): boolean {
        const materialID = this.meshMaterialIDs[instanceID];
        const material = materialID === undefined ? undefined : this.materialDescs[materialID];
        if (!material || (material.header?.materialType ?? MaterialType.Standard) !== MaterialType.Standard) return false;
        const { basic } = material;
        return (basic.specularTransmission ?? 0) > 0
            || (!basic.applyTransmissionWeightFactor && textureIDOf(basic.texSpecularTransmission) !== undefined);
    }
    /** Alpha-blended mesh draws sorted back-to-front by world-space AABB center distance to `eyeW`. */
    getAlphaBlendDrawsSorted(eyeW: { x: number; y: number; z: number }, includeTransmission = false): { indexCount: number; firstIndex: number; baseVertex: number; firstInstance: number }[] {
        const blendDraws = this.drawList.filter((d) => this.isAlphaBlendInstance(d.firstInstance)
            || (includeTransmission && this.isSpecularTransmissionInstance(d.firstInstance)));
        if (blendDraws.length <= 1) return blendDraws;
        const dist2 = (i: number) => {
            const c = this.meshWorldCenters[i] ?? [0, 0, 0];
            const dx = c[0] - eyeW.x, dy = c[1] - eyeW.y, dz = c[2] - eyeW.z;
            return dx * dx + dy * dy + dz * dz;
        };
        return blendDraws.sort((a, b) => dist2(b.firstInstance) - dist2(a.firstInstance));
    }
    private meshWorldCenters: [number, number, number][] = [];
    private instanceCount = 0;
    /** Native mesh ID per triangle instance (instances of one builder mesh share it). */
    private meshIDs = new Uint32Array(0);
    /** Per web mesh (instance): material ID and counts, for getGeometryIDsForMaterial / get_mesh. */
    private meshMaterialIDs: number[] = [];
    private meshCounts: { vertexCount: number; indexCount: number }[] = [];
    /** Mesh vertices/triangles uploaded (Scene::getSceneStats meshVertexCount / meshTriangleCount). */
    private vertexTotal = 0;
    private triangleTotal = 0;
    private maxPrimitiveCount = 0;
    private textureCount = 1;
    /** Textures in the built buckets (textureCount is clamped to 1). */
    private builtTextureCount = 0;
    private materialSamplerFeatures = 0;
    private materialTextureInfo!: Float32Array;
    private drawList: { indexCount: number; firstIndex: number; baseVertex: number; firstInstance: number }[] = [];

    private lightCount = 0;
    /** Analytic light descriptors (RTXDI needs types/order). */
    readonly analyticLights: AnalyticLight[] = [];
    /** Mirrors Scene::getImportPaths: the scene file, then nested imports. */
    readonly importPaths: string[] = [];
    emissiveActiveTriangleCount = 0;
    private bvhTrisOffset = 0;
    /** Last animated-frame BVH, refit on the next animation step. */
    private animatedBvh: import("./SoftwareRT/Bvh.js").BvhBuildResult | null = null;
    /** The BVH whose full layout is in the bvhNodes buffer (partial uploads update it in place). */
    private uploadedBvh: import("./SoftwareRT/Bvh.js").BvhBuildResult | null = null;
    private invTransposeOffset = 0;
    /** Geometry instance (and node) index of SDF grid 0; mesh instances come first. */
    private sdfInstanceBase = 0;
    /** Mirrors Scene::setCameraControlsEnabled (the viewer's camera controller checks it). */
    cameraControlsEnabled = true;
    // Animation state (retained only for animated scenes; null otherwise).
    private sourceMeshes: SceneMeshDesc[] | null = null;
    /** Triangle meshes as passed to the constructor (bind pose), one per mesh instance; see getTriangleMeshSources(). */
    private mTriangleMeshSources: readonly SceneMeshDesc[] = [];
    /** Authored scene-graph nodes as passed to the constructor (for object-name lookup in KeyframeAnimation / ObjectEdit / Sculpt). */
    private mImportedNodes: readonly SceneNode[] = [];
    /** Active mesh list when ObjectEdit adds duplicated or primitive meshes; equals `mTriangleMeshSources` otherwise. */
    private mActiveTriangleMeshes: readonly SceneMeshDesc[] = [];
    private animData: SceneAnimations | null = null;
    private animNodeCount = 0;
    /** Optional CPU snapshots only; default scenes retain no additional poses. */
    private mTrackAnimationPoses = false;
    private mAnimationGlobals: readonly float4x4[] | null = null;
    private mPreviousAnimationGlobals: readonly float4x4[] | null = null;
    private mAnimationPoseTime: number | null = null;
    private mPreviousAnimationPoseTime: number | null = null;
    // Prev-frame motion state: matrices/deformed verts as uploaded last frame.
    private lastWorldMats: Float32Array | null = null;
    private pendingPrevVerts = new Map<number, Float32Array>();
    // ConsistentDeformationStage (docs/consistent-deformation-stage.md).
    /** The installed stage; null when none was installed or it was removed. */
    private deformationStage: DeformationStage | null = null;
    /** True once a stage was installed: animate() then poses every mesh on each call (see enableDeformation). */
    private deformationEnabled = false;
    private gpuRefitRequested = false;
    private gpuBvhRefit: GpuBvhRefit | null = null;
    private vertexPoses = new Map<number, { current: StaticVertex[]; previous: { position: float3 }[] }>();
    /** Per mesh: whether the last animate() wrote it deformed (world-space vertices, identity matrices, dynamic flag). */
    private deformedMeshes: boolean[] = [];
    /** Per mesh: whether it animates by itself (skin, morph, caches, animated node); fixed when the stage is enabled. */
    private selfAnimatedMeshes: boolean[] = [];
    /** Undeformed world matrices of the previous animate() (the previous-frame matrices of meshes left undeformed). */
    private lastBaseWorldMats: float4x4[] | null = null;
    /** Undeformed world-space vertices of self-animated meshes in the previous animate() (their previous base pose). */
    private lastBaseWorldVerts = new Map<number, StaticVertex[]>();
    /** Geometry instances as built; deformed meshes upload them with the dynamic flag added. */
    private geometryInstanceList: GeometryInstance[] = [];
    private hasCustomInstanceMasks = false;
    /** Node whose animated global drives the camera (glTF camera); undefined if none. */
    private cameraNodeID?: number;
    /** True once any analytic light or the camera is bound to an animated node. */
    private hasAnimatedCameraOrLights = false;
    private hasAnimatedMaterials = false;
    private bvhCapacityBytes = 0;
    readonly sdfGrids: SceneSDFGridDesc[];
    private sdfInstanceFirst = 0;
    private sdfAtlasTexture: Texture | null = null;
    private sdfSampler: Sampler | null = null;
    private sbsResources: { aabbs: Buffer; indirection: Texture; bricks: Texture; sampler: Sampler } | null = null;
    private svsResources: { voxels: Buffer } | null = null;
    private svoResources: { svo: Buffer } | null = null;
    private sdfBvhBuffers: { buf: Buffer; primOffset: number } | null = null;
    /** Distinct SBS grids packed into the one sdfGrid0 binding (built with the SBS resources). */
    private sbsPacked: { grids: SDFSBS[]; packed: PackedSBS } | null = null;
    private displacementTexture: Texture | null = null;
    private curveInstanceFirst = 0;
    private curveDescs: SceneCurveDesc[] = [];
    private curveBvhOffset = 0;
    private curvePrimOffset = 0;
    private curveBvhBytes: Float32Array | null = null;
    private sceneCurves: SceneCurveDesc[] = [];
    private displacedBvhOffset = 0;
    private displacedPrimOffset = 0;
    /** A409: active object motion blur BVH state (packed inside merged `bvhNodes` buffer). */
    private motionBlurActive = false;
    private motionSteps = 0;
    private motionInstanceOffset = 0;
    private motionEmissiveOffset = 0;
    private motionFrameTimeNormalized = 0.5;
    private motionBufferBytes = 0;
    private lastMotionKey = "";
    private hasDisplaced = false;
    private mEnvMap: EnvMap | null = null;
    private hasEmissiveMaterials = false;
    private materialTypes = new Set<MaterialType>();
    private measuredTextures = { count: 0, texels: 0 };
    private materialDescs: SceneMaterialDesc[] = [];
    private readonly objectMaterials: SceneObjectMaterials;
    /** Byte offsets of each MERL material's table and albedo LUT in materialBuffer0. */
    private readonly merlOffsets = new Map<number, { data: number; lut: number }>();
    /** Element offsets of each RGL material's tables in materialBuffer0. */
    private readonly rglOffsets = new Map<number, Record<string, number>>();
    /** Byte offsets of each MERLMix material's regions in materialBuffer0. */
    private readonly merlMixOffsets = new Map<number, { data: number; stride: number; extra: number; indexMap: number; lut: number }>();
    private lcMeshes: SceneMeshDesc[] = [];
    private lcTextureManager: TextureManager = new TextureManager();
    private emissiveTriangleCount = 0;
    private emissiveMeshCount = 0;
    /** MeshLightData per mesh light: instance, triangle offset, triangle count, material. */
    private emissiveMeshData: Uint32Array = new Uint32Array(0);
    /** Bumped whenever the LightCollection buffers are rebuilt (native ILightCollection::UpdateFlags). */
    emissiveVersion = 0;
    /** Emissive-mesh world matrices of the last animate() (change detection, mirrors isMatrixChanged). */
    private lastEmissiveMats = new Map<number, Float32Array>();
    private emissiveFluxes = new Float32Array(0);
    private emissiveTriangles: EmissiveTriangleInput[] = [];

    /** Vertices normalize to f32 up front (native holds f32 StaticVertexData), in place, once per vertex array. */
    private static roundVertices(meshes: SceneMeshDesc[]): void {
        const fr = Math.fround;
        for (const mesh of meshes) {
            if (roundedVertexArrays.has(mesh.vertices)) continue;
            roundedVertexArrays.add(mesh.vertices);
            for (const v of mesh.vertices) {
                const { position: p, normal: n, tangent: t, texCrd: uv } = v;
                p.x = fr(p.x); p.y = fr(p.y); p.z = fr(p.z);
                n.x = fr(n.x); n.y = fr(n.y); n.z = fr(n.z);
                t.x = fr(t.x); t.y = fr(t.y); t.z = fr(t.z); t.w = fr(t.w);
                uv.x = fr(uv.x); uv.y = fr(uv.y);
                if (v.curveRadius !== undefined) v.curveRadius = fr(v.curveRadius);
            }
        }
    }

    /** The BVH's world-space triangles; displaced meshes are excluded (they intersect via their own AABB region). */
    static collectBvhGeometry(meshes: SceneMeshDesc[], materials: SceneMaterialDesc[], displacedOnly = false) {
        const displacedAabbs: { min: [number, number, number]; max: [number, number, number] }[] = [];
        const displacedEntries: number[] = [];
        const identity = float4x4.identity();
        const isDisplaced = (mesh: SceneMeshDesc) => materials[mesh.materialID]?.basic.texDisplacement !== undefined;
        // Flat builder input (no per-triangle objects): the triangle count sizes it up front.
        let count = 0;
        for (const mesh of meshes) if (!isDisplaced(mesh) && !displacedOnly) count += mesh.indices.length / 3;
        const writer = new PackedBvhTriangleWriter(count);
        meshes.forEach((mesh, meshID) => {
            // A prebuilt tree (scene cache) only needs the displaced meshes' AABBs.
            if (displacedOnly && !isDisplaced(mesh)) return;
            const m = mesh.transform ?? identity;
            // Pretransformed (identity) meshes use their positions as is.
            const isIdentity = m === identity || m.data.every((v, i) => v === identity.data[i]);
            const flags = isIdentity ? 0 : windingFlipFlag(m);
            // World positions in float64, as transformPoint computes them (packed stores read without allocating).
            const n = mesh.vertices.length;
            const world = new Float64Array(n * 3);
            const d = m.data;
            for (let i = 0; i < n; i++) {
                const v = mesh.vertices[i]!;
                let x: number, y: number, z: number;
                if (v instanceof PackedVertex) [x, y, z] = [v.data[v.offset]!, v.data[v.offset + 1]!, v.data[v.offset + 2]!];
                else ({ x, y, z } = v.position);
                if (isIdentity) [world[i * 3], world[i * 3 + 1], world[i * 3 + 2]] = [x, y, z];
                else {
                    world[i * 3] = d[0]! * x + d[1]! * y + d[2]! * z + d[3]! * 1;
                    world[i * 3 + 1] = d[4]! * x + d[5]! * y + d[6]! * z + d[7]! * 1;
                    world[i * 3 + 2] = d[8]! * x + d[9]! * y + d[10]! * z + d[11]! * 1;
                }
            }
            const displaced = isDisplaced(mesh);
            const mat = materials[mesh.materialID];
            // Conservative displacement range along the normal: mapValue([0,1]).
            const scaleD = mat?.basic.displacementScale ?? 0;
            const biasD = mat?.basic.displacementOffset ?? 0;
            const margin = Math.max(Math.abs(biasD), Math.abs(scaleD + biasD)) + 1e-3;
            for (let p = 0; p < mesh.indices.length / 3; p++) {
                const [a, b, c] = [mesh.indices[p * 3]! * 3, mesh.indices[p * 3 + 1]! * 3, mesh.indices[p * 3 + 2]! * 3];
                if (displaced) {
                    const axis = (k: number) => [world[a + k]!, world[b + k]!, world[c + k]!];
                    displacedAabbs.push({
                        min: [Math.min(...axis(0)) - margin, Math.min(...axis(1)) - margin, Math.min(...axis(2)) - margin],
                        max: [Math.max(...axis(0)) + margin, Math.max(...axis(1)) + margin, Math.max(...axis(2)) + margin],
                    });
                    displacedEntries.push(((meshID & 0xff) << 24) | p);
                } else {
                    writer.add(world[a]!, world[a + 1]!, world[a + 2]!, world[b]!, world[b + 1]!, world[b + 2]!, world[c]!, world[c + 1]!, world[c + 2]!, meshID, p, flags);
                }
            }
        });
        return { bvhTris: writer.result, displacedAabbs, displacedEntries };
    }

    /**
     * `new Scene(...)` with the triangle BVH built on the worker pool for large scenes (native
     * builds the scene with TaskManager); the tree is byte-identical to the serial build.
     */
    static async create(...args: ConstructorParameters<typeof Scene>): Promise<Scene> {
        return (await Scene.createWithBvh(undefined, ...args)).scene;
    }

    /**
     * Reads the emissive textures of `materials` from the GPU before a Scene is constructed: LightCollection integrates
     * them per triangle on the CPU in the (synchronous) constructor and emissive rebuilds, and TextureManager has no CPU
     * image read (readLinearPixels throws for a texture that was not read). Scene.create / createWithBvh and the glTF
     * importer call it; code that constructs a Scene directly must await it first.
     */
    static async prepareEmissiveTextures(device: Device, materials: readonly SceneMaterialDesc[], textureManager: TextureManager): Promise<void> {
        const ids = new Set<number>();
        for (const m of materials) {
            const id = textureIDOf(m.basic?.texEmissive);
            if (id !== undefined) ids.add(id);
        }
        await textureManager.prepareLinearPixels(device, ids);
    }

    /** Scene.create that also returns the triangle BVH (for the scene cache), or reuses a cached one. */
    static async createWithBvh(cachedBvh: BvhBuildResult | undefined, ...args: ConstructorParameters<typeof Scene>): Promise<{ scene: Scene; bvh: BvhBuildResult }> {
        const [device, meshes, materials = [], , textureManager, , nodes = [], animations = [], , weightTracks = [], curves = []] = args;
        if (textureManager) await Scene.prepareEmissiveTextures(device, materials, textureManager);
        Scene.roundVertices(meshes);
        const withBvh = [...args] as ConstructorParameters<typeof Scene>;
        const dynamic = Scene.dynamicMeshesOf(meshes, nodes, animations, weightTracks, curves);
        if (dynamic) {
            // Scenes with dynamic geometry get animate()'s tree: static geometry (cached as is) and the dynamic
            // meshes (bind pose until animate() poses them) under one root.
            const globals = evaluateGlobals({ nodes, channels: animations, start: 0, duration: 0, weightTracks }, 0);
            const identity = float4x4.identity();
            const staticBvh = cachedBvh ?? (await Scene.buildBvhOnPool(Scene.collectPosedTriangles(meshes, (i) => !dynamic[i], (m) => (m.nodeID !== undefined && globals[m.nodeID]) || m.transform || identity)));
            const dynamicBvh = await Scene.buildBvhOnPool(Scene.collectPosedTriangles(meshes, (i) => dynamic[i]!, (m) => m.transform ?? identity));
            const bvh = staticBvh.order.length === 0 ? dynamicBvh : stitchBvhs(staticBvh, dynamicBvh);
            withBvh[11] = { geometry: Scene.collectBvhGeometry(meshes, materials, true), bvh };
            const scene = new Scene(...withBvh);
            scene.staticBvh = staticBvh;
            return { scene, bvh: staticBvh };
        }
        if (cachedBvh) {
            withBvh[11] = { bvh: cachedBvh };
            return { scene: new Scene(...withBvh), bvh: cachedBvh };
        }
        const geometry = Scene.collectBvhGeometry(meshes, materials);
        const bvh = await Scene.buildBvhOnPool(geometry.bvhTris);
        withBvh[11] = { geometry, bvh };
        return { scene: new Scene(...withBvh), bvh };
    }

    /** buildBvh, on the worker pool for large inputs (byte-identical tree). */
    private static async buildBvhOnPool(tris: PackedBvhTriangles): Promise<BvhBuildResult> {
        const pool = WorkerPool.get();
        if (bvhTriangleCount(tris) < 100_000 || pool.threadCount <= 1) return buildBvh(tris);
        return buildBvhParallel(
            tris,
            (input) => pool.run("buildBvhSubtree", input, [input.bmin.buffer, input.bmax.buffer, input.cent.buffer]),
            5, // 32 subtree jobs keep the pool busy; the splits above them run in parallel too
            (input, depth) => pool.run("splitTopLevels", { input, depth }, [input.bmin.buffer, input.bmax.buffer, input.cent.buffer]),
            (keys) => pool.run("stableSortKeys", { keys }, [keys.buffer]),
        );
    }

    /** animate()'s BVH input for the meshes `include` picks, posed by `matrixOf` (transformPoint in float64, winding flags). */
    private static collectPosedTriangles(meshes: SceneMeshDesc[], include: (meshID: number) => boolean, matrixOf: (mesh: SceneMeshDesc) => float4x4): PackedBvhTriangles {
        let count = 0;
        meshes.forEach((mesh, meshID) => {
            if (include(meshID)) count += mesh.indices.length / 3;
        });
        const writer = new PackedBvhTriangleWriter(count);
        meshes.forEach((mesh, meshID) => {
            if (!include(meshID)) return;
            const m = matrixOf(mesh);
            const flags = windingFlipFlag(m);
            const d = m.data;
            const world = new Float64Array(mesh.vertices.length * 3);
            mesh.vertices.forEach((v, i) => {
                let x: number, y: number, z: number;
                if (v instanceof PackedVertex) [x, y, z] = [v.data[v.offset]!, v.data[v.offset + 1]!, v.data[v.offset + 2]!];
                else ({ x, y, z } = v.position);
                world[i * 3] = d[0]! * x + d[1]! * y + d[2]! * z + d[3]! * 1;
                world[i * 3 + 1] = d[4]! * x + d[5]! * y + d[6]! * z + d[7]! * 1;
                world[i * 3 + 2] = d[8]! * x + d[9]! * y + d[10]! * z + d[11]! * 1;
            });
            const idx = mesh.indices;
            for (let p = 0; p < idx.length / 3; p++) {
                const [a, b, c] = [idx[p * 3]! * 3, idx[p * 3 + 1]! * 3, idx[p * 3 + 2]! * 3];
                writer.add(world[a]!, world[a + 1]!, world[a + 2]!, world[b]!, world[b + 1]!, world[b + 2]!, world[c]!, world[c + 1]!, world[c + 2]!, meshID, p, flags);
            }
        });
        return writer.result;
    }

    constructor(
        public readonly device: Device,
        meshes: SceneMeshDesc[],
        materials: SceneMaterialDesc[],
        lights: AnalyticLight[] = [],
        textureManager: TextureManager = new TextureManager(),
        sdfGrids: SceneSDFGridDesc[] = [],
        nodes: SceneNode[] = [],
        animations: AnimationChannel[] = [],
        cameraNodeID?: number,
        weightTracks: WeightTrack[] = [],
        curves: SceneCurveDesc[] = [],
        /** From Scene.create: the gathered BVH geometry and the tree built off the main thread. */
        prebuilt?: { geometry?: ReturnType<typeof Scene.collectBvhGeometry>; bvh?: BvhBuildResult },
    ) {
        this.cameraNodeID = cameraNodeID;
        this.sdfGrids = sdfGrids;
        this.objectMaterials = deriveObjectMaterials(nodes, meshes);
        this.mImportedNodes = nodes;
        // Vertices normalize to f32 up front (native holds f32 StaticVertexData):
        // vertex packing, the BVH build, and the scene cache then agree bit-exactly.
        Scene.roundVertices(meshes);
        this.mTriangleMeshSources = meshes;
        this.mActiveTriangleMeshes = meshes;
        // Geometry-less scenes are legal (pure-volume scenes like smoke.pyscene):
        // buffers pad to one zeroed struct and ray queries simply miss.
        this.hasEmissiveMaterials = materials.some((m) => m.header?.emissive ?? false);

        // Concatenate mesh geometry into global vertex/index buffers.
        const allVertices: StaticVertex[] = [];
        const allIndices: number[] = [];
        const meshDescs: MeshDescData[] = [];
        const instances: GeometryInstance[] = [];
        meshes.forEach((mesh, meshID) => {
            const vbOffset = allVertices.length;
            const ibOffset = allIndices.length;
            // A loop, not push(...): spreading a large mesh overflows the call stack.
            for (const v of mesh.vertices) allVertices.push(v);
            for (const i of mesh.indices) allIndices.push(i);
            meshDescs.push({
                vbOffset,
                ibOffset,
                vertexCount: mesh.vertices.length,
                indexCount: mesh.indices.length,
                // Prev-position buffer is laid out parallel to the vertex buffer.
                prevVbOffset: vbOffset,
                materialID: mesh.materialID,
            });
            // Materials with a displacement map turn the mesh into displaced
            // geometry (procedural AABBs; excluded from the triangle BVH).
            const displaced = materials[mesh.materialID]?.basic.texDisplacement !== undefined;
            if (displaced) this.hasDisplaced = true;
            instances.push({
                type: displaced ? GeometryType.DisplacedTriangleMesh : GeometryType.TriangleMesh,
                globalMatrixID: meshID,
                materialID: mesh.materialID,
                instanceMask: mesh.instanceMask,
                geometryID: meshID,
                vbOffset,
                ibOffset,
                instanceIndex: meshID,
                geometryIndex: 0,
                // IsDynamic routes getPrevPosW to the prevVertices buffer.
                flags: mesh.skin || mesh.morph ? 0x2 : 0,
            });
        });
        // The web scene flattens instances; native meshes are recovered from shared vertex data.
        const meshIDOf = new Map<StaticVertex[], number>();
        this.meshIDs = Uint32Array.from(meshes, (m) => {
            let id = meshIDOf.get(m.vertices);
            if (id === undefined) meshIDOf.set(m.vertices, (id = meshIDOf.size));
            return id;
        });
        this.meshMaterialIDs = meshDescs.map((d) => d.materialID);
        this.meshCounts = meshDescs.map((d) => ({ vertexCount: d.vertexCount, indexCount: d.indexCount }));
        this.vertexTotal = allVertices.length;
        this.triangleTotal = allIndices.length / 3;
        // HitInfo::init: the largest per-geometry primitive count sizes the primitive-index field.
        this.maxPrimitiveCount = Math.max(0, ...meshes.map((m) => m.indices.length / 3), ...curves.map((c) => c.indices.length));
        // SDF grid instances append after the triangle instances (they are
        // not in the triangle BVH; SBS/SVS use a separate primitive-AABB BVH).
        this.sdfInstanceFirst = instances.length;
        sdfGrids.forEach((desc, i) => {
            instances.push({
                type: GeometryType.SDFGrid,
                globalMatrixID: meshes.length + i,
                materialID: desc.materialID,
                instanceMask: desc.instanceMask,
                geometryID: i,
                vbOffset: 0,
                ibOffset: 0,
                instanceIndex: meshes.length + i,
                geometryIndex: 0,
            });
        });
        // Curve instances append after SDF instances (not in the triangle BVH;
        // intersected via the curve segment-AABB path).
        this.curveInstanceFirst = instances.length;
        this.curveDescs = curves;
        let curveVbOffset = 0;
        let curveIbOffset = 0;
        curves.forEach((curve, i) => {
            instances.push({
                type: GeometryType.Curve,
                globalMatrixID: meshes.length + sdfGrids.length + i,
                materialID: curve.materialID,
                instanceMask: curve.instanceMask,
                geometryID: i,
                vbOffset: curveVbOffset,
                ibOffset: curveIbOffset,
                instanceIndex: meshes.length + sdfGrids.length + i,
                geometryIndex: 0,
            });
            curveVbOffset += curve.positionsRadii.length / 4;
            curveIbOffset += curve.indices.length;
        });
        this.instanceCount = instances.length;
        this.drawList = meshDescs.map((m, i) => ({
            indexCount: m.indexCount,
            firstIndex: m.ibOffset,
            baseVertex: m.vbOffset,
            firstInstance: i,
        }));
        this.meshWorldCenters = meshes.map((mesh) => {
            if (mesh.vertices.length === 0) return [0, 0, 0] as [number, number, number];
            let minX = Infinity, minY = Infinity, minZ = Infinity;
            let maxX = -Infinity, maxY = -Infinity, maxZ = -Infinity;
            const m = (mesh.transform ?? float4x4.identity()).toArray();
            for (const v of mesh.vertices) {
                const px = v.position.x, py = v.position.y, pz = v.position.z;
                // Row-major float4x4 (row 0 = m[0..3], row 1 = m[4..7], row 2 = m[8..11]).
                const wx = m[0]! * px + m[1]! * py + m[2]! * pz + m[3]!;
                const wy = m[4]! * px + m[5]! * py + m[6]! * pz + m[7]!;
                const wz = m[8]! * px + m[9]! * py + m[10]! * pz + m[11]!;
                if (wx < minX) minX = wx; if (wx > maxX) maxX = wx;
                if (wy < minY) minY = wy; if (wy > maxY) maxY = wy;
                if (wz < minZ) minZ = wz; if (wz > maxZ) maxZ = wz;
            }
            return [(minX + maxX) * 0.5, (minY + maxY) * 0.5, (minZ + maxZ) * 0.5] as [number, number, number];
        });

        const storage = ResourceBindFlags.ShaderResource | ResourceBindFlags.UnorderedAccess;
        const make = (name: string, data: ArrayBufferView | ArrayBuffer, structSize: number, extraFlags = ResourceBindFlags.None) => {
            let bytes = data instanceof ArrayBuffer ? new Uint8Array(data) : new Uint8Array(data.buffer, data.byteOffset, data.byteLength);
            // WebGPU forbids zero-size storage bindings: pad empty buffers to
            // one zeroed struct (counts gate all shader-side access).
            if (bytes.byteLength === 0) bytes = new Uint8Array(Math.max(structSize, 4));
            const buf = new Buffer(this.device, { size: bytes.byteLength, structSize, bindFlags: storage | extraFlags, memoryType: MemoryType.DeviceLocal, name: `Scene::${name}` });
            buf.setBlob(bytes);
            this.buffers[name] = buf;
            return buf;
        };

        make("vertices", packStaticVertices(allVertices), 48, ResourceBindFlags.Vertex);
        // TEXCOORD_1 lives in its own buffer, parallel to the vertex buffer, only when some material reads it; meshes
        // without the attribute repeat TEXCOORD_0. Every other scene keeps its buffers and programs unchanged.
        this.hasUv1 = materials.some((m) => usesSecondUvSet(m.extension));
        if (this.hasUv1) {
            const uv1 = new Float32Array(Math.max(allVertices.length, 1) * 2);
            meshDescs.forEach((desc, meshID) => {
                const mesh = meshes[meshID]!;
                for (let i = 0; i < desc.vertexCount; i++) {
                    const at = (desc.vbOffset + i) * 2;
                    if (mesh.texCrd1) [uv1[at], uv1[at + 1]] = [mesh.texCrd1[i * 2]!, mesh.texCrd1[i * 2 + 1]!];
                    else [uv1[at], uv1[at + 1]] = [mesh.vertices[i]!.texCrd.x, mesh.vertices[i]!.texCrd.y];
                }
            });
            make("texCrd1", uv1, 8);
        }
        make("indices", new Uint32Array(allIndices), 4, ResourceBindFlags.Index);
        make("drawIDs", new Uint32Array(instances.map((inst) => inst.instanceIndex)), 4, ResourceBindFlags.Vertex);
        make("meshes", packMeshDescs(meshDescs), 32);
        make("geometryInstances", packGeometryInstances(instances), 32);
        this.geometryInstanceList = instances;
        this.hasCustomInstanceMasks = instances.some((instance) => (instance.instanceMask ?? 0xff) !== 0xff);

        // Node transforms: one node per mesh, then one per SDF grid instance
        // (globalMatrixID indexes this order). One merged buffer
        // (16-storage-buffer budget, same pattern as the BVH merge): world
        // matrices then inverse-transpose matrices.
        const nodeCount = meshes.length + sdfGrids.length + curves.length;
        const world = new Float32Array(nodeCount * 2 * 16);
        const putNode = (i: number, m: float4x4) => {
            world.set(m.toArray(), i * 16);
            world.set(transpose(inverse(m, true)).toArray(), (nodeCount + i) * 16);
        };
        meshes.forEach((mesh, i) => putNode(i, mesh.transform ?? float4x4.identity()));
        sdfGrids.forEach((desc, i) => putNode(meshes.length + i, desc.transform ?? float4x4.identity()));
        curves.forEach((desc, i) => putNode(meshes.length + sdfGrids.length + i, desc.transform ?? float4x4.identity()));
        make("worldMatrices", world, 64);
        this.invTransposeOffset = nodeCount;
        this.sdfInstanceBase = meshes.length;

        // Software RT BVH over world-space triangles (docs §5); displaced meshes use their own AABB region.
        const { bvhTris, displacedAabbs, displacedEntries } = prebuilt?.geometry ?? Scene.collectBvhGeometry(meshes, materials, prebuilt?.bvh !== undefined);
        const bvh = prebuilt?.bvh ?? buildBvh(bvhTris);
        const triCount = bvh.order.length;
        // Deeper trees would silently drop subtrees in the shaders' fixed-size traversal stack.
        const stackDepth = triCount > 0 ? bvhStackDepth(bvh.nodes) : 0;
        if (stackDepth > kBvhTraversalStackSize) Logger.warning(`Scene BVH needs a traversal stack of ${stackDepth} (> ${kBvhTraversalStackSize}); rays may miss geometry.`);

        // Whole-scene AABB = BVH root node bounds (nodes[0] = [min.xyz, _][max.xyz, _]).
        if (triCount > 0) {
            this.worldBounds = {
                min: [bvh.nodes[0]!, bvh.nodes[1]!, bvh.nodes[2]!],
                max: [bvh.nodes[4]!, bvh.nodes[5]!, bvh.nodes[6]!],
            };
        }
        // Curve segment-AABB BVH appended into the same merged buffer (16-
        // storage-buffer budget): prim entries encode (instance << 24 | segment).
        let curveBvhData: Float32Array = new Float32Array(0);
        this.sceneCurves = curves;
        if (curves.length > 0) {
            const built = buildCurveBvh(curves);
            curveBvhData = built.data;
            this.curveBvhOffset = 0; // patched after the triangle merge below
            this.curvePrimOffset = built.nodeWords / 4;
        }

        // Displaced-triangle AABB BVH rides in the same merged buffer.
        const { data: displacedBvhData, nodeWords: displacedNodeWords } = buildDisplacedBvh(displacedAabbs, displacedEntries);

        // One merged buffer (16-storage-buffer budget): nodes then triangles.
        const bvhMerged = new Float32Array(bvh.nodes.length + bvh.tris.length + curveBvhData.length + displacedBvhData.length);
        bvhMerged.set(bvh.nodes, 0);
        bvhMerged.set(bvh.tris, bvh.nodes.length);
        this.bvhTrisOffset = bvh.nodes.length / 4;
        if (curveBvhData.length > 0) {
            bvhMerged.set(curveBvhData, bvh.nodes.length + bvh.tris.length);
            this.curveBvhOffset = (bvh.nodes.length + bvh.tris.length) / 4;
            this.curvePrimOffset += this.curveBvhOffset;
            this.curveBvhBytes = curveBvhData;
        }
        if (displacedBvhData.length > 0) {
            const base = bvh.nodes.length + bvh.tris.length + curveBvhData.length;
            bvhMerged.set(displacedBvhData, base);
            this.displacedBvhOffset = base / 4;
            this.displacedPrimOffset = this.displacedBvhOffset + displacedNodeWords;
        }
        // A scene animates if it has keyframe channels, morph-weight tracks, morph
        // meshes (weights may be static-but-nonzero) or skinned meshes (posed even
        // without clips) — all rebuild per frame.
        // Lights/materials whose properties are keyframed animate even when no node or mesh does.
        const lightPropertyRanges = lights.flatMap((light) => (light.propertyAnimation ? [lightPropertyTimeRange(light.propertyAnimation)] : []));
        const materialPropertyRanges = materials.flatMap((mat) => (mat.propertyAnimation ? [materialPropertyTimeRange(mat.propertyAnimation)] : []));
        const hasAnimation =
            Scene.hasAnimationOf(meshes, nodes, animations, weightTracks, curves) ||
            lightPropertyRanges.length > 0 ||
            materialPropertyRanges.length > 0;
        if (hasAnimation) {
            // Animated scenes rebuild the BVH every frame; over-allocate to the
            // worst-case size (≤2N nodes + N tris) so animate() setBlobs in place —
            // destroying/recreating a buffer still referenced by an in-flight submit
            // is illegal.
            const numTris = allIndices.length / 3;
            // Curve caches rebuild their BVH too: reserve its worst case (2n nodes + prim words).
            const curveSegs = curves.reduce((n, c) => n + c.indices.length, 0);
            const curveWorst = curves.some((c) => c.vertexCache) ? (2 * curveSegs * 8 + Math.ceil(curveSegs / 4) * 4) * 4 : 0;
            this.bvhCapacityBytes = ((2 * numTris + 2) * 8 + numTris * 12) * 4 + Math.max(curveBvhData.byteLength, curveWorst);
            const buf = new Buffer(this.device, { size: Math.max(this.bvhCapacityBytes, 16), structSize: 16, bindFlags: storage, memoryType: MemoryType.DeviceLocal, name: "Scene::bvhNodes" });
            buf.setBlob(bvhMerged);
            this.buffers["bvhNodes"] = buf;
        } else {
            make("bvhNodes", bvhMerged, 16);
        }

        // Retain source geometry + node graph for per-frame animation. Only for
        // animated scenes, so static scenes (e.g. Bistro) keep zero overhead.
        if (hasAnimation) {
            // Prev-frame buffers for motion vectors (static scenes alias the
            // current buffers in bindShaderData = zero motion).
            const prevWorld = new Buffer(this.device, { size: world.byteLength, structSize: 64, bindFlags: storage, memoryType: MemoryType.DeviceLocal, name: "Scene::prevWorldMatrices" });
            prevWorld.setBlob(world);
            this.buffers["prevWorldMatrices"] = prevWorld;
            this.lastWorldMats = world;
            const prevVerts = packPrevVertices(allVertices);
            const prevBuf = new Buffer(this.device, { size: Math.max(prevVerts.byteLength, 16), structSize: 16, bindFlags: storage, memoryType: MemoryType.DeviceLocal, name: "Scene::prevVertices" });
            prevBuf.setBlob(prevVerts);
            this.buffers["prevVertices"] = prevBuf;

            const allTimes = [...animations, ...weightTracks];
            const start = Math.min(
                allTimes.reduce((s, ch) => Math.min(s, ch.times[0] ?? 0), Infinity),
                ...lightPropertyRanges.map((range) => range.start),
                ...materialPropertyRanges.map((range) => range.start),
            );
            const duration = Math.max(
                allTimes.reduce((d, ch) => Math.max(d, ch.times[ch.times.length - 1] ?? 0), 0),
                ...lightPropertyRanges.map((range) => range.end),
                ...materialPropertyRanges.map((range) => range.end),
            );
            this.sourceMeshes = meshes;
            this.animData = { nodes, channels: animations, start: Number.isFinite(start) ? start : 0, duration, weightTracks };
            this.animNodeCount = nodeCount;
        }

        // Analytic lights.
        this.analyticLights = lights.map((l) => (l instanceof SceneLight ? l : new SceneLight(l, () => (this.lightsDirty = true))));
        this.lightCount = this.activeLights.length;
        make("lights", packLights(this.activeLights), kLightDataSize);
        // Camera/light/material Animatable: recompute their pose/properties each frame.
        this.hasAnimatedCameraOrLights = cameraNodeID !== undefined || lights.some((l) => l.nodeID !== undefined || l.propertyAnimation !== undefined);
        this.hasAnimatedMaterials = materials.some((m) => m.propertyAnimation !== undefined);
        this.addViewpoint(); // the default viewpoint (setCameraList redoes it for the scene's cameras)

        // Emissive geometry (LightCollection); inputs retained so runtime
        // emissive edits can rebuild the flux tables. materialDescs must be
        // assigned first — the rebuild reads it.
        this.lcMeshes = meshes;
        this.lcTextureManager = textureManager;
        materials = materials.map((m) => this.wrapMaterial(m));
        materials.forEach((m, i) => m.header?.emissive && this.emissiveMaterialIDs.add(i));
        this.materialDescs = materials;
        this.rebuildLightCollection();

        // Materials. Measured BRDFs carry bulk data (the MERL table plus its
        // albedo LUT); it all lands in the one shared material buffer, and each
        // material records its byte offsets (§9: no binding arrays in WGSL).
        this.materialCount = materials.length;
        this.materialDescs = materials;
        // Capture read-only imported baseline (A223) before any graph edit nodes execute.
        this._importedMaterials = Object.freeze(
            materials.map((m, index) =>
                Object.freeze({
                    index,
                    name: m.name ?? "",
                    header: Object.freeze({ ...(m.header ?? {}) }),
                    basic: Object.freeze(cloneBasicDesc(m.basic)),
                    ...(m.extension && { extension: Object.freeze({ ...m.extension }) }),
                }),
            ),
        );
        this._importedLights = Object.freeze(
            this.analyticLights.map((l, index) =>
                Object.freeze({
                    id: `scene:${index}`,
                    index,
                    light: Object.freeze(cloneAnalyticLight(l)),
                }),
            ),
        );
        this.analyticLightIds = this.analyticLights.map((_, index) => `scene:${index}`);
        this._importedCamera = snapshotCameraBaseline(this.camera);
        // Every measured material appends its arrays; offsets are handed to the shader.
        const regions: { at: number; data: ArrayBufferView }[] = [];
        let bufferSize = 0;
        const append = (data: ArrayBufferView) => {
            const at = bufferSize;
            regions.push({ at, data });
            // ByteAddressBuffer loads are 4-byte addressed, so every region starts aligned.
            bufferSize += (data.byteLength + 3) & ~3;
            return at;
        };
        const reserve = (floats: number) => {
            const at = bufferSize;
            bufferSize += floats * 4;
            return at;
        };
        // Textures native keeps in its TextureManager but the web in the material buffer (for getSceneStats).
        this.measuredTextures = { count: 0, texels: 0 };
        const addMeasuredTexture = (w: number, h: number, mips = false) => {
            this.measuredTextures.count++;
            for (let [x, y] = [w, h]; ; [x, y] = [Math.max(1, x >> 1), Math.max(1, y >> 1)]) {
                this.measuredTextures.texels += x * y;
                if (!mips || (x === 1 && y === 1)) break;
            }
        };
        materials.forEach((m, i) => {
            if (m.merl) addMeasuredTexture(kMERLAlbedoLUTSize, 1);
            else if (m.rgl) addMeasuredTexture(kRGLAlbedoLUTSize, 1);
            else if (m.merlMix) {
                addMeasuredTexture(kMERLAlbedoLUTSize, m.merlMix.brdfs.length);
                if (m.merlMix.indexMap.fromTexture) addMeasuredTexture(m.merlMix.indexMap.width, m.merlMix.indexMap.height, true);
            }
        });
        materials.forEach((m, i) => {
            if (m.merl) {
                const data = append(m.merl.data);
                this.merlOffsets.set(i, { data, lut: reserve(kMERLAlbedoLUTSize * 4) });
            } else if (m.rgl) {
                const r = m.rgl;
                // RGL addresses its tables by element index (see packRGLMaterialBlob).
                const offsets: Record<string, number> = {};
                const put = (key: string, data: Float32Array) => (offsets[key] = append(data) / 4);
                put("theta", r.thetaI);
                put("phi", r.phiI);
                put("sigma", r.sigma);
                put("ndf", r.ndf);
                put("vndf", r.vndf);
                put("lumi", r.luminance);
                put("rgb", r.rgb);
                put("vndfMarginal", r.vndfMarginal);
                put("lumiMarginal", r.lumiMarginal);
                put("vndfConditional", r.vndfConditional);
                put("lumiConditional", r.lumiConditional);
                offsets["albedoLUT"] = reserve(kRGLAlbedoLUTSize * 4) / 4;
                this.rglOffsets.set(i, offsets);
            } else if (m.merlMix) {
                const mix = m.merlMix;
                if (mix.brdfs.length === 0) throw new RuntimeError("MERLMix material has no BRDFs");
                // The BRDFs sit back to back at a common stride, as MERLMixMaterial.cpp checks.
                const stride = mix.brdfs[0]!.data.byteLength;
                let dataOffset = -1;
                for (const brdf of mix.brdfs) {
                    if (brdf.data.byteLength !== stride) throw new RuntimeError("MERLMix: every BRDF must have the same sample count");
                    const at = append(brdf.data);
                    if (dataOffset < 0) dataOffset = at;
                }
                // Per-BRDF fitted approximation used for sampling.
                const extra = new Uint8Array(mix.brdfs.length * kDiffuseSpecularDataSize);
                const extraView = new DataView(extra.buffer);
                mix.brdfs.forEach((b, k) => writeDiffuseSpecularData(extraView, k * kDiffuseSpecularDataSize, b.extraData));
                // Index map: width, height, then one byte per texel (§9: point-sampled
                // indices cannot go through the shared linear material sampler).
                const map = mix.indexMap;
                const mapBytes = new Uint8Array(8 + ((map.indices.length + 3) & ~3));
                const mapView = new DataView(mapBytes.buffer);
                mapView.setUint32(0, map.width, true);
                mapView.setUint32(4, map.height, true);
                mapBytes.set(map.indices, 8);
                this.merlMixOffsets.set(i, {
                    data: dataOffset,
                    stride,
                    extra: append(extra),
                    indexMap: append(mapBytes),
                    // One 256-entry float4 LUT per BRDF, stacked (upstream's 2D texture).
                    lut: reserve(kMERLAlbedoLUTSize * 4 * mix.brdfs.length),
                });
            }
        });
        // Extension records go last, 16-byte aligned, so scenes without any keep this buffer byte for byte.
        this.extensionIndices.clear();
        this.extensionLengths.clear();
        materials.forEach((m, i) => {
            const record = packMaterialExtension(m.extension);
            if (!record) return;
            bufferSize = (bufferSize + 15) & ~15;
            this.extensionIndices.set(i, append(record) / 16 + 1);
            this.extensionLengths.set(i, record.byteLength);
        });
        // A211 (P0-4): the BSDF energy tables are constant material data of every scene (MaterialSystem.bsdfLutLoad),
        // appended last so the measured-material and extension offsets above are unchanged.
        bufferSize = (bufferSize + 15) & ~15;
        this.bsdfLutByteOffset = append(kBsdfLutTables);
        const materialBuffer = new Uint8Array(Math.max(bufferSize, 16));
        for (const r of regions) materialBuffer.set(new Uint8Array(r.data.buffer, r.data.byteOffset, r.data.byteLength), r.at);
        this.materialBufferBytes = materialBuffer;
        // Material textures in per-format/size arrays (docs §6.2); packing reads their final formats.
        this.buildMaterialTextures(textureManager);
        const blobBytes = new Uint8Array(materials.length * 128);
        materials.forEach((m, i) => {
            this.materialTypes.add(
                m.merl ? MaterialType.MERL : m.rgl ? MaterialType.RGL : m.merlMix ? MaterialType.MERLMix : (m.header?.materialType ?? MaterialType.Standard),
            );
            blobBytes.set(this.packMaterial(m, i), i * 128);
        });
        make("materialData", blobBytes, 128);
        make("materialBuffer0", materialBuffer, 4);
        make("curveDummy", new Uint32Array(16), 32); // StaticCurveVertexData-sized dummy
        if (curves.length > 0) {
            const { cv, ci, cd } = packCurves(curves);
            make("curveVertices", cv, 32);
            make("curveIndices", ci, 4);
            make("curves", cd, 24);
        }
        make("gridVolumeDummy", new Uint32Array(64), 256); // GridVolumeData-sized dummy (2x float4x4 + params)

        this.dummyTexture = this.device.createTexture2D(1, 1, ResourceFormat.RGBA32Float, 1, 1, new Float32Array([0, 0, 0, 0]));
        // Standalone displacement texture (v1: one displaced material per scene).
        const dispHandle = materials.map((m) => m.basic.texDisplacement).find((h) => h !== undefined);
        if (dispHandle !== undefined) {
            const source = textureManager.getSource(dispHandle & 0x1fffffff);
            if (source) {
                const tex = this.device.createTexture2D(
                    source.bitmap.width,
                    source.bitmap.height,
                    ResourceFormat.RGBA8Unorm,
                    1,
                    1,
                    undefined,
                    ResourceBindFlags.ShaderResource | ResourceBindFlags.RenderTarget,
                );
                this.device.renderContext.submitBeforeQueueWrite();
                this.device.gpuDevice.queue.copyExternalImageToTexture({ source: source.bitmap }, { texture: tex.gpuTexture }, [source.bitmap.width, source.bitmap.height]);
                this.displacementTexture = tex;
            }
        }
        this.texture3D = this.device.createTexture3D(1, 1, 1, ResourceFormat.RGBA32Float, 1);
        this.gridRangeTex = this.device.createTexture3D(1, 1, 1, ResourceFormat.RG32Float, 1);
        this.gridIndirectionTex = this.device.createTexture3D(1, 1, 1, ResourceFormat.RGBA32Uint, 1);
        this.gridAtlasTex = this.device.createTexture3D(1, 1, 1, ResourceFormat.R32Float, 1);
        // Mirrors MaterialSystem's default texture sampler: trilinear + anisotropy 8.
        this.sampler = this.device.createSampler({ maxAnisotropy: 8 });
    }

    private gridRangeTex: Texture;
    private gridIndirectionTex: Texture;
    private gridAtlasTex: Texture;

    /** Uploads the texture manager's textures as per-format/size arrays (docs §6.2). */
    private buildMaterialTextures(textureManager: TextureManager): void {
        const packed = textureManager.build(this.device);
        this.materialSamplerFeatures = textureManager.samplerFeatures;
        this.materialTextureInfo = packed.texInfo;
        this.textureBuckets = packed.buckets.map((b) => b.texture);
        // Mip chains for texture-LOD (uploads are queue-ordered before the blits); BC arrays carry theirs.
        for (const b of packed.buckets) if (b.generateMips) b.texture.generateMips(this.device.renderContext);

        this.textureCount = Math.max(textureManager.count, 1);
        this.builtTextureCount = textureManager.count;
        // 1-row texture (16-storage-buffer budget: frees a slot in every scene-bound kernel).
        this.texInfoTexture = new Texture(this.device, {
            type: ResourceType.Texture2D,
            width: packed.texInfo.length / 4,
            height: 1,
            format: ResourceFormat.RGBA32Float,
            bindFlags: ResourceBindFlags.ShaderResource,
            name: "Scene::materialTextureUvScale",
        });
        this.texInfoTexture.setSubresourceBlob(0, 0, new Uint8Array(packed.texInfo.buffer, packed.texInfo.byteOffset, packed.texInfo.byteLength));
    }

    /** The material system's texture manager (Scene::getMaterialSystem().getTextureManager()). */
    get textureManager(): TextureManager {
        return this.lcTextureManager;
    }

    /** Sampler of a packed material texture handle, e.g. getMaterial(name).basic.texBaseColor. */
    getMaterialTextureSampler(handle: number | undefined): MaterialTextureSampler | undefined {
        const id = textureIDOf(handle);
        const sampler = id === undefined ? undefined : this.lcTextureManager.getSource(id)?.sampler;
        return sampler && { ...sampler };
    }

    /** Updates a texture's sampling state without changing the image or the other material slots. */
    setMaterialTextureSampler(handle: number, sampler: MaterialTextureSampler | undefined): void {
        const id = textureIDOf(handle);
        const source = id === undefined ? undefined : this.lcTextureManager.getSource(id);
        if (!source || id === undefined || id >= this.builtTextureCount) throw new RuntimeError("Invalid material texture handle.");
        const packed = encodeMaterialTextureSampler(sampler);
        const offset = id * 4 + 2;
        const old = this.materialTextureInfo[offset]!;
        if ((old >>> 5) === (packed >>> 5)) return;
        source.sampler = sampler && { ...sampler };
        this.materialSamplerFeatures = this.lcTextureManager.samplerFeatures;
        this.materialTextureInfo[offset] = (old & 31) | packed;
        this.texInfoTexture.setSubresourceBlob(0, 0, this.materialTextureInfo);
        this.bumpUpdates();
    }

    /**
     * Mirrors Scene::replaceMaterial (MaterialSystem::replaceMaterial): material `index` becomes
     * `desc`, whose textures must already be in `textureManager`. Returns true when the scene
     * defines changed (a new material type or texture count), i.e. passes must recompile.
     */
    replaceMaterial(index: number, desc: SceneMaterialDesc): boolean {
        if (!(index >= 0 && index < this.materialDescs.length)) throw new RuntimeError("Material ID is invalid.");
        if (desc.merl || desc.rgl || desc.merlMix) throw new RuntimeError("Scene.replaceMaterial: measured materials can't replace at runtime (their data lives in the shared material buffer)");
        const definesBefore = this.getSceneDefines().key();
        this.materialDescs[index] = this.wrapMaterial(desc);
        if (this.lcTextureManager.count !== this.builtTextureCount) this.buildMaterialTextures(this.lcTextureManager);
        this.materialTypes = new Set(this.materialDescs.map((m) => (m.merl ? MaterialType.MERL : m.rgl ? MaterialType.RGL : m.merlMix ? MaterialType.MERLMix : (m.header?.materialType ?? MaterialType.Standard))));
        this.materialDescs.forEach((m, i) => this.buffers["materialData"]!.setBlob(this.packMaterial(m, i), i * 128));
        this.rebuildLightCollection();
        this.bumpUpdates();
        return this.getSceneDefines().key() !== definesBefore;
    }

    /** Mirrors Scene::setEnvMap; python's setEnvMap(path) (Scene::loadEnvMap) loads asynchronously. */
    setEnvMap(envMap: EnvMap | string | null, options?: { readonly isOverride?: boolean }): boolean | void {
        if (typeof envMap !== "string") {
            this.mEnvMap = envMap;
            if (!options?.isOverride && !this._importedEnvCaptured && envMap !== null) {
                this._importedEnvCaptured = true;
                this._importedEnvironment = Object.freeze({
                    envMap,
                    intensity: envMap.intensity,
                    rotationDeg: Object.freeze([...envMap.rotationDeg] as [number, number, number]),
                });
            }
            this.bumpUpdates();
            return;
        }
        const path = envMap;
        this.pendingEnvMap = (async () => {
            const { EnvMap } = await import("./Lights/EnvMap.js");
            const loaded = await EnvMap.createFromUrl(this.device, await resolveAssetUrl(path, "", AssetCategory.Any));
            this.setEnvMap(loaded, options);
        })().catch((err) => Logger.warning(`Failed to load environment map from '${path}': ${err}`));
        return true;
    }
    /** The envMap load a python setEnvMap(path) started (awaitable by callers). */
    pendingEnvMap: Promise<void> | null = null;

    /**
     * Releases the scene's GPU memory now (native frees a scene when Mogwai loads the next one;
     * garbage collection alone lets several large scenes pile up and exhaust the device).
     * The scene must not be bound again afterwards.
     */
    destroy(): void {
        // Recorded but unsubmitted work (e.g. mip generation) may still use these resources.
        this.device.renderContext.submit();
        const resources = new Set<{ destroy(): void }>([
            ...Object.values(this.buffers),
            ...this.textureBuckets,
            this.texInfoTexture,
            this.dummyTexture,
            this.texture3D,
            this.gridRangeTex,
            this.gridIndirectionTex,
            this.gridAtlasTex,
        ]);
        for (const r of [this.sdfAtlasTexture, this.displacementTexture, this.sbsResources?.aabbs, this.sbsResources?.indirection, this.sbsResources?.bricks, this.svsResources?.voxels, this.svoResources?.svo, this.sdfBvhBuffers?.buf, this.mEnvMap?.texture]) if (r) resources.add(r);
        for (const r of resources) r?.destroy();
        // Decoded source images live outside the JS heap: GC alone frees them too late.
        for (let i = 0; i < this.lcTextureManager.count; i++) this.lcTextureManager.getSource(i)?.bitmap?.close?.();
        this.buffers = {};
        this.textureBuckets = [];
        // Host copies too: a destroyed scene still referenced (e.g. by a pass) must not pin them.
        this.lcMeshes = [];
        this.mTriangleMeshSources = [];
        this.sourceMeshes = null;
        this.animatedBvh = this.uploadedBvh = this.staticBvh = this.dynamicBvh = null;
        this.staticWorldMats = this.staticLcInputs = null;
        this.dynamicVerts = this.dynamicTriVerts = null;
        this.lcTextureManager = new TextureManager();
    }

    /** Mirrors Scene::setCameraBounds; the camera controller clamps its position to the box. */
    setCameraBounds(minPoint: { x: number; y: number; z: number }, maxPoint: { x: number; y: number; z: number }): void {
        this.cameraBounds = new AABB(minPoint, maxPoint);
        this.camCtrl?.setCameraBounds(this.cameraBounds.minPoint, this.cameraBounds.maxPoint);
    }
    cameraBounds: AABB | null = null;

    /** Python `scene.memory_usage` (Scene::getMemoryUsageInBytes: SceneStats::getTotalMemory). */
    get memory_usage(): number {
        const sum = (o: object): number => Object.entries(o).reduce((n, [k, v]) => n + (typeof v === "object" && v ? sum(v) : k.endsWith("MemoryInBytes") ? Number(v) : 0), 0);
        return sum(this.getSceneStats());
    }

    /** Python `scene.get_material(index | name)`. */
    get_material(ref: number | string): SceneMaterialDesc {
        return this.getMaterial(ref);
    }

    /** Mirrors Scene::getGeometryIDs(material): global geometry IDs (meshes, curves, SDF grids) using it. */
    getGeometryIDsForMaterial(material: SceneMaterialDesc | number): number[] {
        const id = typeof material === "number" ? material : this.materialDescs.indexOf(material);
        const ids: number[] = [];
        const meshCount = this.meshIDs.length ? Math.max(...this.meshIDs) + 1 : 0;
        const seen = new Set<number>();
        this.meshMaterialIDs.forEach((m, i) => {
            const meshID = this.meshIDs[i]!;
            if (m === id && !seen.has(meshID)) (seen.add(meshID), ids.push(meshID));
        });
        ids.sort((a, b) => a - b);
        this.curveDescs.forEach((c, i) => c.materialID === id && ids.push(meshCount + i));
        this.sdfGrids.forEach((g, i) => g.materialID === id && ids.push(meshCount + this.curveDescs.length + i));
        return ids;
    }

    /**
     * Mirrors Scene::getGeometryUVTiles (createMeshUVTiles): per unit UV square, the bounds of the
     * triangles inside it, plus one tile for triangles spanning squares (which absorbs contained tiles).
     */
    getGeometryUVTiles(geometryID: number): Rectangle[] {
        const cached = this.uvTiles.get(geometryID);
        if (cached) return cached;
        const i = this.meshIDs.indexOf(geometryID);
        if (i < 0) return [];
        const { vertices, indices } = this.lcMeshes[i]!;
        const large = new Rectangle();
        const tiles = new Map<string, { key: [number, number]; tile: Rectangle }>();
        for (let t = 0; t + 2 < indices.length; t += 3) {
            const uv = [0, 1, 2].map((k) => vertices[indices[t + k]!]!.texCrd);
            const cells = uv.map((c) => [Math.floor(c.x), Math.floor(c.y)] as [number, number]);
            const same = cells.every((c) => c[0] === cells[0]![0] && c[1] === cells[0]![1]);
            let tile = large;
            if (same) {
                const id = cells[0]!.join();
                const entry = tiles.get(id) ?? { key: cells[0]!, tile: new Rectangle() };
                tiles.set(id, entry);
                tile = entry.tile;
            }
            for (const c of uv) tile.include(c);
        }
        // std::map<int2> order: by x, then y.
        const sorted = [...tiles.values()].sort((a, b) => a.key[0] - b.key[0] || a.key[1] - b.key[1]);
        const result = sorted.filter((e) => !large.contains(e.tile)).map((e) => e.tile);
        if (large.valid) result.push(large);
        this.uvTiles.set(geometryID, result);
        return result;
    }
    private uvTiles = new Map<number, Rectangle[]>();

    /** Python `scene.get_mesh(mesh_id)` (MeshDesc vertex_count / triangle_count). */
    get_mesh(meshID: number): { vertex_count: number; triangle_count: number } {
        const i = this.meshIDs.indexOf(meshID);
        if (i < 0) throw new RuntimeError(`Scene.get_mesh: no mesh ${meshID}`);
        const d = this.meshCounts[i]!;
        return { vertex_count: d.vertexCount, triangle_count: d.indexCount / 3 };
    }

    /** Web meshes (instances) of a native mesh ID, with their vertex-buffer offsets. */
    private meshInstancesOf(meshID: number): { mesh: SceneMeshDesc; vbOffset: number }[] {
        const meshes = this.sourceMeshes ?? this.lcMeshes;
        const out = [...this.meshIDs.keys()].filter((i) => this.meshIDs[i] === meshID).map((i) => ({ mesh: meshes[i]!, vbOffset: this.drawList[i]!.baseVertex }));
        if (out.length === 0) throw new RuntimeError(`Mesh ID ${meshID} is invalid.`);
        return out;
    }

    /** Mirrors Scene::getMeshVerticesAndIndices: fills positions/texcrds (float3) and triangleIndices (uint3). */
    getMeshVerticesAndIndices(meshID: number, buffers: Record<string, Buffer>): void {
        const { mesh } = this.meshInstancesOf(meshID)[0]!;
        for (const name of ["triangleIndices", "positions", "texcrds"]) if (!buffers[name]) throw new RuntimeError(`Mesh data buffer '${name}' is missing.`);
        const n = mesh.vertices.length;
        const pos = new Float32Array(n * 3);
        const uv = new Float32Array(n * 3);
        mesh.vertices.forEach((v, i) => {
            pos.set([v.position.x, v.position.y, v.position.z], i * 3);
            uv.set([v.texCrd.x, v.texCrd.y, 0], i * 3);
        });
        buffers["positions"]!.setBlob(pos);
        buffers["texcrds"]!.setBlob(uv);
        buffers["triangleIndices"]!.setBlob(Uint32Array.from(mesh.indices));
    }

    /** Mirrors Scene::setMeshVertices: replaces the mesh's vertices (tangent w = 1) and rebuilds its BVH. */
    async setMeshVertices(meshID: number, buffers: Record<string, Buffer>): Promise<void> {
        const instances = this.meshInstancesOf(meshID);
        const names = ["positions", "normals", "tangents", "texcrds"] as const;
        for (const name of names) if (!buffers[name]) throw new RuntimeError(`Mesh data buffer '${name}' is missing.`);
        const [pos, nrm, tan, uv] = await Promise.all(names.map(async (name) => new Float32Array((await buffers[name]!.getBlob()).slice().buffer)));
        const vertices = instances[0]!.mesh.vertices;
        for (let i = 0; i < vertices.length; i++) {
            const f = (a: Float32Array, k: number) => a[i * 3 + k]!;
            vertices[i] = { ...vertices[i]!, position: new float3(f(pos!, 0), f(pos!, 1), f(pos!, 2)), normal: new float3(f(nrm!, 0), f(nrm!, 1), f(nrm!, 2)), tangent: new float4(f(tan!, 0), f(tan!, 1), f(tan!, 2), 1), texCrd: new float2(f(uv!, 0), f(uv!, 1)) };
        }
        const packed = packStaticVertices(vertices);
        for (const { vbOffset } of instances) this.buffers["vertices"]!.setBlob(packed, vbOffset * 48);
        // Animated scenes rebuild the BVH from the source vertices on their next step.
        if (!this.animData) this.rebuildStaticBvh();
        if (instances.some(({ mesh }) => this.emissiveMaterialIDs.has(mesh.materialID))) this.rebuildLightCollection();
        this.bumpUpdates();
    }

    /** Rebuilds the merged software-RT BVH of a static scene after a geometry edit (updateForInverseRendering). */
    private rebuildStaticBvh(): void {
        // Geometry changed: animate() must re-pose and rebuild its BVH halves from scratch.
        this.animatedBvh = this.uploadedBvh = this.staticBvh = this.dynamicBvh = null;
        this.staticWorldMats = this.staticLcInputs = null;
        this.dynamicVerts = this.dynamicTriVerts = null;
        this.dynamicVertBase.clear();
        this.invalidateAnimation();
        const { bvhTris, displacedAabbs, displacedEntries } = Scene.collectBvhGeometry(this.lcMeshes, this.materialDescs);
        const bvh = buildBvh(bvhTris);
        if (bvhTriangleCount(bvhTris) > 0) this.worldBounds = { min: [bvh.nodes[0]!, bvh.nodes[1]!, bvh.nodes[2]!], max: [bvh.nodes[4]!, bvh.nodes[5]!, bvh.nodes[6]!] };
        const curve = this.curveBvhBytes ?? new Float32Array(0);
        const displaced = buildDisplacedBvh(displacedAabbs, displacedEntries);
        const merged = new Float32Array(bvh.nodes.length + bvh.tris.length + curve.length + displaced.data.length);
        merged.set(bvh.nodes, 0);
        merged.set(bvh.tris, bvh.nodes.length);
        this.bvhTrisOffset = bvh.nodes.length / 4;
        if (curve.length > 0) {
            const nodeWords = this.curvePrimOffset - this.curveBvhOffset;
            merged.set(curve, bvh.nodes.length + bvh.tris.length);
            this.curveBvhOffset = (bvh.nodes.length + bvh.tris.length) / 4;
            this.curvePrimOffset = this.curveBvhOffset + nodeWords;
        }
        if (displaced.data.length > 0) {
            const base = bvh.nodes.length + bvh.tris.length + curve.length;
            merged.set(displaced.data, base);
            this.displacedBvhOffset = base / 4;
            this.displacedPrimOffset = this.displacedBvhOffset + displaced.nodeWords;
        }
        // Replaced, not resized in place: in-flight submits keep the old buffer.
        const buf = new Buffer(this.device, { size: Math.max(merged.byteLength, 16), structSize: 16, bindFlags: ResourceBindFlags.ShaderResource | ResourceBindFlags.UnorderedAccess, memoryType: MemoryType.DeviceLocal, name: "Scene::bvhNodes" });
        buf.setBlob(merged);
        this.buffers["bvhNodes"] = buf;
    }

    /** Mirrors Scene::getLightCount. */
    getLightCount(): number {
        return this.analyticLights.length;
    }

    /** Mirrors Scene::getLight / getLightByName (live object; call updateLights() after edits). */
    getLight(ref: number | string): AnalyticLight {
        const light = typeof ref === "number" ? this.analyticLights[ref] : this.analyticLights.find((l) => l.name === ref);
        if (!light) throw new RuntimeError(`Scene.getLight: no light '${ref}'`);
        return light;
    }

    /** Re-packs analytic lights after runtime property edits (mirrors Light change tracking in Scene::update). */
    updateLights(): void {
        this.lightsDirty = false;
        this.bumpUpdates();
        const active = this.activeLights;
        this.lightCount = active.length;
        const packed = packLights(active);
        if (packed.byteLength > this.buffers["lights"]!.size) {
            this.buffers["lights"] = new Buffer(this.device, {
                size: packed.byteLength,
                structSize: kLightDataSize,
                bindFlags: ResourceBindFlags.ShaderResource,
                name: "Scene:lights",
            });
        }
        this.buffers["lights"]!.setBlob(packed);
    }

    /**
     * True when a packed analytic light is a finite emitter (Distant, Rect, Disc, Sphere), i.e. the shaders' HAS_FINITE_EMITTERS.
     * It uses the packed type (A401): a point light with a radius is a Sphere and a Directional light with an angle is Distant.
     */
    get hasFiniteEmitters(): boolean {
        return this.activeLights.some((light) => effectiveLightType(light) >= LightType.Distant);
    }

    /** Mirrors Scene::getActiveLights: the lights in the light buffer, in its order. */
    get activeLights(): AnalyticLight[] {
        return this.analyticLights.filter((l) => (l as SceneLight).active !== false);
    }

    /** Python `scene.bounds` (Scene::getSceneBounds): the world-space geometry bounds. */
    get bounds(): AABB {
        const b = this.worldBounds;
        return b ? new AABB({ x: b.min[0], y: b.min[1], z: b.min[2] }, { x: b.max[0], y: b.max[1], z: b.max[2] }) : new AABB();
    }

    /** Mirrors Scene::getGridVolume / getGridVolumeByName (python also `getVolume`). */
    getGridVolume(ref: number | string): import("./Volume/GridVolume.js").GridVolume | undefined {
        return typeof ref === "number" ? this.gridVolumes[ref] : this.gridVolumes.find((v) => v.name === ref);
    }
    getVolume(ref: number | string): import("./Volume/GridVolume.js").GridVolume | undefined {
        return this.getGridVolume(ref);
    }
    /** Python `scene.volumes` (deprecated alias of gridVolumes). */
    get volumes(): import("./Volume/GridVolume.js").GridVolume[] {
        return this.gridVolumes;
    }

    /** Python `scene.lights` (Scene::getLights). */
    get lights(): AnalyticLight[] {
        return this.analyticLights;
    }

    /** Set by SceneLight edits; the buffer is repacked before the next bind. */
    private lightsDirty = false;
    private readonly _importedMaterials: readonly ImportedMaterialBaseline[];
    private readonly _importedLights: readonly ImportedLightBaseline[];
    private _importedEnvCaptured = false;
    private _importedEnvironment: ImportedEnvironmentBaseline = Object.freeze({
        envMap: null,
        intensity: 1,
        rotationDeg: Object.freeze([0, 0, 0] as const),
    });
    private _importedCamera: ImportedCameraBaseline;
    /** Pre-chain camera state captured on first CameraEdit/CameraShake/DollyZoom mutation (A418). */
    private ownedCameraBeforeChain: ImportedCameraBaseline | null = null;
    /** Pre-chain deformation state captured on first WorldBend / Sculpt node mutation (A418 / A429). */
    private ownedDeformationBeforeChain: {
        readonly stage: DeformationStage | null;
        readonly vertexPoses: Map<number, { current: StaticVertex[]; previous: { position: float3 }[] }>;
        readonly poseTime: number;
    } | null = null;
    /** Per-mesh transform overrides owned by KeyframeAnimation nodes (A429). */
    private ownedMeshTransformOverrides = new Map<number, { readonly matrix: float4x4; readonly mode: "Additive" | "Replace" }>();
    private ownedAnimationApplied = false;
    /** ObjectEdit owned state (A429): transforms, hidden instances, user-added mesh IDs, and added-geometry cache signature. */
    private ownedObjectTransforms = new Map<number, { readonly matrix: float4x4; readonly mode: "Additive" | "Replace" }>();
    private ownedHiddenMeshes = new Set<number>();
    private ownedUserObjectMeshIndex = new Map<string, number>();
    private ownedAddedMeshSignature = "";
    private ownedObjectEditApplied = false;
    /** Stable light IDs (`scene:N` or `user:<name>`) aligned 1:1 with `this.analyticLights` (A223). */
    private analyticLightIds: string[] = [];
    /** Per-target ownership sets tracking only state mutated by MaterialEdit / LightEdit nodes (A223). */
    private readonly ownedMaterialEditIndices = new Set<number>();
    private readonly ownedAddedLightIds = new Set<string>();
    private readonly ownedModifiedLights = new Map<string, { readonly index: number; readonly light: AnalyticLight }>();
    /** Stable pre-chain light ID order captured on the first LightEdit mutation so multi-remove restores exact order. */
    private ownedLightOrderBeforeChain: string[] | null = null;
    private readonly ownedEmissiveEditIndices = new Set<number>();
    private ownedEnvEdit = false;

    /** Documented read-only snapshot of the scene's imported materials, lights, environment, and camera (A223 / A418). */
    get importedBaseline(): SceneImportedBaseline {
        return Object.freeze({
            materials: this._importedMaterials,
            lights: this._importedLights,
            environment: this._importedEnvironment,
            camera: this._importedCamera,
        });
    }

    /** Captures pre-chain camera state before the first camera-edit node mutates `scene.camera` (A418). */
    markCameraEditApplied(): void {
        if (this.ownedCameraBeforeChain === null) {
            this.ownedCameraBeforeChain = snapshotCameraBaseline(this.camera);
        }
    }
    /** True when a CameraEdit / CameraShake / DollyZoom node mutated `scene.camera` in the prior execution. */
    get hasCameraEditOverrides(): boolean { return this.ownedCameraBeforeChain !== null; }
    /** Restores ONLY camera state owned by prior camera-edit nodes (preserving unrelated live/API camera edits). */
    restoreOwnedCameraEdit(): void {
        if (this.ownedCameraBeforeChain === null) return;
        const prev = this.ownedCameraBeforeChain;
        this.ownedCameraBeforeChain = null;
        applyCameraBaseline(this.camera, prev);
    }

    /** Captures pre-chain deformation state before the first WorldBend / Sculpt node mutates `scene.deformationStage` / `vertexPoses` (A418 / A429). */
    markDeformationEditApplied(poseTime = 0): void {
        if (this.ownedDeformationBeforeChain === null) {
            this.ownedDeformationBeforeChain = {
                stage: this.deformationStage,
                vertexPoses: new Map(this.vertexPoses),
                poseTime,
            };
        }
    }
    /** True when a WorldBend / Sculpt graph node installed a deformation stage or vertex poses in the prior execution. */
    get hasDeformationEditOverrides(): boolean { return this.ownedDeformationBeforeChain !== null; }
    /** Restores ONLY deformation state owned by prior WorldBend / Sculpt / PhysicsMeshWriteback nodes (preserving unrelated API deformation stages). */
    restoreOwnedDeformationEdit(): void {
        if (this.ownedDeformationBeforeChain === null) return;
        const prev = this.ownedDeformationBeforeChain;
        this.ownedDeformationBeforeChain = null;
        if (this.gpuRefitRequested) {
            this.gpuBvhRefit?.destroy();
            this.gpuBvhRefit = null;
            this.gpuRefitRequested = false;
            this.animatedBvh = this.uploadedBvh = this.staticBvh = this.dynamicBvh = null;
            this.dynamicVerts = this.dynamicTriVerts = null;
            this.dynamicVertBase.clear();
        }
        this.setDeformationStage(prev.stage);
        this.vertexPoses = new Map(prev.vertexPoses);
        this.invalidateAnimation();
        this.bumpUpdates();
        // Re-pose twice so both current and previous vertex buffers immediately reflect the restored (undeformed) stage.
        if (this.isAnimated()) {
            this.animate(prev.poseTime);
            this.animate(prev.poseTime);
        }
    }

    /**
     * Evaluates imported light animations (`KHR_animation_pointer` property tracks and node-bound
     * light transforms) at `timeSec`, recording owned light edits so outermost `RenderGraph.execute()`
     * restores pre-graph light state cleanly. Returns the number of animated lights updated.
     */
    evaluateLightAnimationAt(timeSec: number, loop = true): number {
        if (!Number.isFinite(timeSec)) throw new Error("Scene.evaluateLightAnimationAt: time must be finite.");
        let sampleTime = timeSec;
        let globals: float4x4[] | null = null;
        if (this.animData) {
            const start = this.animData.start;
            const duration = this.animData.duration;
            if (loop && duration > 0) {
                const shifted = timeSec - start;
                sampleTime = start + (((shifted % duration) + duration) % duration);
            }
            globals = evaluateGlobals(this.animData, sampleTime);
        }
        const ZERO = new float3(0, 0, 0);
        const FWD = new float3(0, 0, -1);
        let updated = 0;
        for (let i = 0; i < this.analyticLights.length; i++) {
            const light = this.analyticLights[i]!;
            const hasProp = light.propertyAnimation !== undefined;
            const hasNode = light.nodeID !== undefined && globals !== null && globals[light.nodeID] !== undefined;
            if (!hasProp && !hasNode) continue;
            const lightId = this.analyticLightIds[i] ?? `scene:${i}`;
            this.markLightEditModified(lightId, i, light);
            if (hasProp) {
                const sampled = sampleLightProperties(light.propertyAnimation!, sampleTime);
                light.intensity = sampled.intensity;
                if (sampled.openingAngle !== undefined) light.openingAngle = sampled.openingAngle;
                if (sampled.penumbraAngle !== undefined) light.penumbraAngle = sampled.penumbraAngle;
            }
            if (hasNode) {
                const g = globals![light.nodeID!]!;
                const isArea = light.type === LightType.Rect || light.type === LightType.Disc || light.type === LightType.Sphere;
                if (isArea) {
                    light.transMat = g;
                } else {
                    light.posW = transformPoint(g, ZERO);
                    light.dirW = normalize3(transformVector(g, FWD));
                }
            }
            updated++;
        }
        if (updated > 0) this.updateLights();
        return updated;
    }

    /**
     * Prepares GPU-resident vertex and BVH buffers for synchronous graph-node physics writeback
     * (`PhysicsMeshWriteback`, A437). Captures pre-chain deformation state so outermost
     * `RenderGraph.execute()` restores undeformed geometry if the node is removed or disabled.
     */
    prepareGpuPhysicsWriteback(meshIndices: readonly number[]): {
        vertices: Buffer;
        prevVertices: Buffer;
        meshInfos: Map<number, { vbOffset: number; vertexCount: number; sourceVertices: readonly StaticVertex[] }>;
    } {
        this.markDeformationEditApplied(0);
        if (!this.deformationEnabled) this.enableDeformation();
        const meshes = this.sourceMeshes ?? this.lcMeshes;
        const meshInfos = new Map<number, { vbOffset: number; vertexCount: number; sourceVertices: readonly StaticVertex[] }>();
        const targetSet = new Set(meshIndices);
        let vbOffset = 0;
        let dirtyFlags = false;
        for (let i = 0; i < meshes.length; i++) {
            const mesh = meshes[i]!;
            if (targetSet.has(i)) {
                const src = this.mTriangleMeshSources[i];
                if (!src || src.skin || src.morph || src.vertexCache || src.polytubeCache) {
                    throw new Error(`Scene.prepareGpuPhysicsWriteback: mesh ${i} is not a fixed-topology triangle mesh.`);
                }
                meshInfos.set(i, { vbOffset, vertexCount: mesh.vertices.length, sourceVertices: src.vertices });
                if (!this.deformedMeshes[i]) {
                    this.deformedMeshes[i] = true;
                    dirtyFlags = true;
                }
            }
            vbOffset += mesh.vertices.length;
        }
        for (const m of meshIndices) {
            if (!meshInfos.has(m)) throw new Error(`Scene.prepareGpuPhysicsWriteback: unknown mesh index ${m}.`);
        }
        if (dirtyFlags) {
            this.uploadDeformedInstanceFlags();
            // Posed meshes store world-space vertices directly, so their world/prevWorld matrices are identity.
            const nodeCount = this.invTransposeOffset;
            const world = this.lastWorldMats ? new Float32Array(this.lastWorldMats) : new Float32Array(nodeCount * 2 * 16);
            const id = float4x4.identity();
            for (const m of targetSet) putNodeMatrix(world, nodeCount, m, id);
            this.buffers["worldMatrices"]!.setBlob(world);
            if (this.buffers["prevWorldMatrices"]) this.buffers["prevWorldMatrices"]!.setBlob(world);
            this.lastWorldMats = world;
        }
        return {
            vertices: this.buffers["vertices"]!,
            prevVertices: this.buffers["prevVertices"]!,
            meshInfos,
        };
    }

    /** Refits the GPU ray-tracing BVH after `PhysicsMeshWriteback` updates `Scene::vertices` on the GPU. */
    refitGpuPhysicsBvh(): void {
        const meshes = this.sourceMeshes ?? this.lcMeshes;
        const gpu = (this.gpuBvhRefit ??= new GpuBvhRefit(this.device, this.buffers["bvhNodes"]!, meshes));
        this.bvhTrisOffset = gpu.triangleOffset;
        gpu.refit(this.buffers["vertices"]!, this.buffers["worldMatrices"]!);
        this.gpuRefitRequested = true;
        this.bumpUpdates();
    }

    /** Installs world-space sculpted vertex poses (A429) on the deformation pipeline without requiring physics-only constraints. */
    setSculptVertexPoses(poses: ReadonlyMap<number, { current: StaticVertex[]; previous: { position: float3 }[] }>): void {
        if (poses.size === 0 && this.vertexPoses.size === 0) return;
        if (poses.size > 0 && !this.deformationEnabled) this.enableDeformation();
        const next = new Map(this.vertexPoses);
        for (const [meshIdx, pose] of poses) {
            next.set(meshIdx, pose);
        }
        this.gpuRefitRequested = false;
        this.vertexPoses = next;
        this.invalidateAnimation();
        this.bumpUpdates();
    }

    /** Stable object IDs (`scene:0..N-1` plus any active `user:<name>` instances from ObjectEdit). */
    getObjectIds(): readonly string[] {
        const ids = Array.from({ length: this.mTriangleMeshSources.length }, (_, i) => `scene:${i}`);
        for (const id of this.ownedUserObjectMeshIndex.keys()) ids.push(id);
        return ids;
    }

    /**
     * Resolves an object target (`"All"`, `"scene:<idx>"`, `"user:<name>"`, or authored node name)
     * to active mesh instance indices. Throws on unknown targets so typos never silently no-op.
     */
    resolveMeshTargetIndices(target: string, caller = "Scene"): number[] {
        const active = this.mActiveTriangleMeshes;
        if (target === "All") {
            return Array.from({ length: active.length }, (_, i) => i);
        }
        if (target.startsWith("scene:")) {
            const raw = target.slice("scene:".length);
            if (!/^\d+$/.test(raw)) throw new RuntimeError(`${caller}: invalid scene object id '${target}'`);
            const idx = Number(raw);
            if (idx < 0 || idx >= this.mTriangleMeshSources.length) {
                throw new RuntimeError(`${caller}: object id '${target}' out of range [0, ${this.mTriangleMeshSources.length - 1}]`);
            }
            return [idx];
        }
        if (target.startsWith("user:")) {
            const idx = this.ownedUserObjectMeshIndex.get(target);
            if (idx === undefined) throw new RuntimeError(`${caller}: unknown user object id '${target}'`);
            return [idx];
        }
        // Match authored scene-graph node name (direct or ancestor node).
        const nodes = this.mImportedNodes;
        const matchingNodes = new Set<number>();
        for (let i = 0; i < nodes.length; i++) {
            if (nodes[i]?.name === target) matchingNodes.add(i);
        }
        if (matchingNodes.size > 0) {
            const matches: number[] = [];
            for (let meshIdx = 0; meshIdx < active.length; meshIdx++) {
                let cur = active[meshIdx]!.nodeID;
                while (cur !== undefined && cur >= 0 && cur < nodes.length) {
                    if (matchingNodes.has(cur)) { matches.push(meshIdx); break; }
                    cur = nodes[cur]!.parent;
                }
            }
            if (matches.length > 0) return matches;
        }
        throw new RuntimeError(`${caller}: unknown object target '${target}'`);
    }

    /** Applies KeyframeAnimation-owned per-mesh transform overrides (A429) and promotes static scenes if needed. */
    applyOwnedMeshTransforms(
        entries: ReadonlyMap<number, { readonly matrix: float4x4; readonly mode: "Additive" | "Replace" }>,
        merge = false,
    ): void {
        if (!this.deformationEnabled) this.enableDeformation();
        if (!merge) this.ownedMeshTransformOverrides.clear();
        for (const [meshIdx, entry] of entries) {
            this.ownedMeshTransformOverrides.set(meshIdx, entry);
        }
        this.ownedAnimationApplied = true;
        this.invalidateAnimation();
        this.bumpUpdates();
    }

    /** True when a KeyframeAnimation node applied transform overrides in the prior execution. */
    get hasAnimationEditOverrides(): boolean { return this.ownedAnimationApplied; }

    /** Restores ONLY transform overrides owned by prior KeyframeAnimation nodes. */
    restoreOwnedAnimationEdit(): void {
        if (!this.ownedAnimationApplied) return;
        this.ownedAnimationApplied = false;
        this.ownedMeshTransformOverrides.clear();
        this.invalidateAnimation();
        this.bumpUpdates();
        if (this.isAnimated()) {
            const t = Number.isFinite(this.lastAnimateTime) ? this.lastAnimateTime : 0;
            this.animate(t);
            this.animate(t);
        }
    }

    /** True when an ObjectEdit node mutated scene instances in the prior execution. */
    get hasObjectEditOverrides(): boolean { return this.ownedObjectEditApplied; }

    /**
     * Applies ObjectEdit-owned scene instance edits (A429): transforms, visibility/removals, and
     * optional duplicated/primitive meshes with stable `user:<name>` IDs. Rebuilds GPU geometry buffers
     * only when `addedSignature` changes, avoiding redundant allocations on steady-state frames.
     */
    applyOwnedObjectEdits(spec: {
        readonly transforms: ReadonlyMap<number, { readonly matrix: float4x4; readonly mode: "Additive" | "Replace" }>;
        readonly hidden: ReadonlySet<number>;
        readonly addedMeshes: readonly { readonly id: string; readonly mesh: SceneMeshDesc }[];
        readonly addedSignature: string;
    }): void {
        if (spec.addedSignature !== this.ownedAddedMeshSignature) {
            const augmented: SceneMeshDesc[] = [...this.mTriangleMeshSources];
            const userMap = new Map<string, number>();
            for (const entry of spec.addedMeshes) {
                const idx = augmented.length;
                augmented.push(entry.mesh);
                userMap.set(entry.id, idx);
            }
            this.ownedUserObjectMeshIndex = userMap;
            this.ownedAddedMeshSignature = spec.addedSignature;
            this.rebuildTriangleGeometry(augmented);
        } else if (!this.deformationEnabled) {
            this.enableDeformation();
        }
        this.ownedObjectTransforms = new Map(spec.transforms);
        this.ownedHiddenMeshes = new Set(spec.hidden);
        this.ownedObjectEditApplied = true;
        this.invalidateAnimation();
        this.bumpUpdates();
        const t = Number.isFinite(this.lastAnimateTime) ? this.lastAnimateTime : 0;
        this.animate(t);
        this.animate(t);
    }

    /** Restores ONLY instance edits owned by prior ObjectEdit nodes. */
    restoreOwnedObjectEdits(): void {
        if (!this.ownedObjectEditApplied && this.ownedAddedMeshSignature === "") return;
        this.ownedObjectEditApplied = false;
        this.ownedObjectTransforms.clear();
        this.ownedHiddenMeshes.clear();
        this.ownedUserObjectMeshIndex.clear();
        if (this.ownedAddedMeshSignature !== "") {
            this.ownedAddedMeshSignature = "";
            this.rebuildTriangleGeometry([...this.mTriangleMeshSources]);
        } else {
            this.invalidateAnimation();
            this.bumpUpdates();
            if (this.isAnimated()) {
                const t = Number.isFinite(this.lastAnimateTime) ? this.lastAnimateTime : 0;
                this.animate(t);
                this.animate(t);
            }
        }
    }

    /** Rebuilds triangle mesh GPU buffers, draw list, world matrices, and BVH for ObjectEdit add/duplicate/restore (A429). */
    private rebuildTriangleGeometry(meshes: SceneMeshDesc[]): void {
        Scene.roundVertices(meshes);
        this.mActiveTriangleMeshes = meshes;
        const allVertices: StaticVertex[] = [];
        const allIndices: number[] = [];
        const meshDescs: MeshDescData[] = [];
        const instances: GeometryInstance[] = [];
        meshes.forEach((mesh, meshID) => {
            const vbOffset = allVertices.length;
            const ibOffset = allIndices.length;
            for (const v of mesh.vertices) allVertices.push(v);
            for (const i of mesh.indices) allIndices.push(i);
            meshDescs.push({
                vbOffset,
                ibOffset,
                vertexCount: mesh.vertices.length,
                indexCount: mesh.indices.length,
                prevVbOffset: vbOffset,
                materialID: mesh.materialID,
            });
            const displaced = this.materialDescs[mesh.materialID]?.basic.texDisplacement !== undefined;
            instances.push({
                type: displaced ? GeometryType.DisplacedTriangleMesh : GeometryType.TriangleMesh,
                globalMatrixID: meshID,
                materialID: mesh.materialID,
                instanceMask: mesh.instanceMask,
                geometryID: meshID,
                vbOffset,
                ibOffset,
                instanceIndex: meshID,
                geometryIndex: 0,
                flags: mesh.skin || mesh.morph ? 0x2 : 0,
            });
        });
        const meshIDOf = new Map<StaticVertex[], number>();
        this.meshIDs = Uint32Array.from(meshes, (m) => {
            let id = meshIDOf.get(m.vertices);
            if (id === undefined) meshIDOf.set(m.vertices, (id = meshIDOf.size));
            return id;
        });
        this.meshMaterialIDs = meshDescs.map((d) => d.materialID);
        this.meshCounts = meshDescs.map((d) => ({ vertexCount: d.vertexCount, indexCount: d.indexCount }));
        this.vertexTotal = allVertices.length;
        this.triangleTotal = allIndices.length / 3;
        this.maxPrimitiveCount = Math.max(0, ...meshes.map((m) => m.indices.length / 3), ...this.sceneCurves.map((c) => c.indices.length));

        this.sdfInstanceFirst = instances.length;
        this.sdfGrids.forEach((desc, i) => {
            instances.push({
                type: GeometryType.SDFGrid,
                globalMatrixID: meshes.length + i,
                materialID: desc.materialID,
                instanceMask: desc.instanceMask,
                geometryID: i,
                vbOffset: 0,
                ibOffset: 0,
                instanceIndex: meshes.length + i,
                geometryIndex: 0,
            });
        });
        this.curveInstanceFirst = instances.length;
        let curveVbOffset = 0;
        let curveIbOffset = 0;
        this.sceneCurves.forEach((curve, i) => {
            instances.push({
                type: GeometryType.Curve,
                globalMatrixID: meshes.length + this.sdfGrids.length + i,
                materialID: curve.materialID,
                instanceMask: curve.instanceMask,
                geometryID: i,
                vbOffset: curveVbOffset,
                ibOffset: curveIbOffset,
                instanceIndex: meshes.length + this.sdfGrids.length + i,
                geometryIndex: 0,
            });
            curveVbOffset += curve.positionsRadii.length / 4;
            curveIbOffset += curve.indices.length;
        });
        this.instanceCount = instances.length;
        this.drawList = meshDescs.map((m, i) => ({
            indexCount: m.indexCount,
            firstIndex: m.ibOffset,
            baseVertex: m.vbOffset,
            firstInstance: i,
        }));
        this.meshWorldCenters = meshes.map((mesh) => {
            if (mesh.vertices.length === 0) return [0, 0, 0] as [number, number, number];
            let minX = Infinity, minY = Infinity, minZ = Infinity;
            let maxX = -Infinity, maxY = -Infinity, maxZ = -Infinity;
            const m = (mesh.transform ?? float4x4.identity()).toArray();
            for (const v of mesh.vertices) {
                const px = v.position.x, py = v.position.y, pz = v.position.z;
                const wx = m[0]! * px + m[1]! * py + m[2]! * pz + m[3]!;
                const wy = m[4]! * px + m[5]! * py + m[6]! * pz + m[7]!;
                const wz = m[8]! * px + m[9]! * py + m[10]! * pz + m[11]!;
                if (wx < minX) minX = wx; if (wx > maxX) maxX = wx;
                if (wy < minY) minY = wy; if (wy > maxY) maxY = wy;
                if (wz < minZ) minZ = wz; if (wz > maxZ) maxZ = wz;
            }
            return [(minX + maxX) * 0.5, (minY + maxY) * 0.5, (minZ + maxZ) * 0.5] as [number, number, number];
        });

        const storage = ResourceBindFlags.ShaderResource | ResourceBindFlags.UnorderedAccess;
        const make = (name: string, data: ArrayBufferView | ArrayBuffer, structSize: number, extraFlags = ResourceBindFlags.None) => {
            let bytes = data instanceof ArrayBuffer ? new Uint8Array(data) : new Uint8Array(data.buffer, data.byteOffset, data.byteLength);
            if (bytes.byteLength === 0) bytes = new Uint8Array(Math.max(structSize, 4));
            const buf = new Buffer(this.device, { size: bytes.byteLength, structSize, bindFlags: storage | extraFlags, memoryType: MemoryType.DeviceLocal, name: `Scene::${name}` });
            buf.setBlob(bytes);
            this.buffers[name] = buf;
            return buf;
        };

        make("vertices", packStaticVertices(allVertices), 48, ResourceBindFlags.Vertex);
        if (this.hasUv1) {
            const uv1 = new Float32Array(Math.max(allVertices.length, 1) * 2);
            meshDescs.forEach((desc, meshID) => {
                const mesh = meshes[meshID]!;
                for (let i = 0; i < desc.vertexCount; i++) {
                    const at = (desc.vbOffset + i) * 2;
                    if (mesh.texCrd1) [uv1[at], uv1[at + 1]] = [mesh.texCrd1[i * 2]!, mesh.texCrd1[i * 2 + 1]!];
                    else [uv1[at], uv1[at + 1]] = [mesh.vertices[i]!.texCrd.x, mesh.vertices[i]!.texCrd.y];
                }
            });
            make("texCrd1", uv1, 8);
        }
        make("indices", new Uint32Array(allIndices), 4, ResourceBindFlags.Index);
        make("drawIDs", new Uint32Array(instances.map((inst) => inst.instanceIndex)), 4, ResourceBindFlags.Vertex);
        make("meshes", packMeshDescs(meshDescs), 32);
        make("geometryInstances", packGeometryInstances(instances), 32);
        this.geometryInstanceList = instances;

        const nodeCount = meshes.length + this.sdfGrids.length + this.sceneCurves.length;
        const world = new Float32Array(nodeCount * 2 * 16);
        meshes.forEach((mesh, i) => putNodeMatrix(world, nodeCount, i, mesh.transform ?? float4x4.identity()));
        this.sdfGrids.forEach((desc, i) => putNodeMatrix(world, nodeCount, meshes.length + i, desc.transform ?? float4x4.identity()));
        this.sceneCurves.forEach((desc, i) => putNodeMatrix(world, nodeCount, meshes.length + this.sdfGrids.length + i, desc.transform ?? float4x4.identity()));
        make("worldMatrices", world, 64);
        make("prevWorldMatrices", world, 64);
        this.lastWorldMats = world;
        this.invTransposeOffset = nodeCount;
        this.sdfInstanceBase = meshes.length;

        const prevVerts = packPrevVertices(allVertices);
        make("prevVertices", prevVerts, 16);

        const { bvhTris } = Scene.collectBvhGeometry(meshes, this.materialDescs, false);
        const bvh = buildBvh(bvhTris);
        const curveBytes = this.curveBvhBytes;
        const bvhMerged = new Float32Array(bvh.nodes.length + bvh.tris.length + (curveBytes?.length ?? 0));
        bvhMerged.set(bvh.nodes, 0);
        bvhMerged.set(bvh.tris, bvh.nodes.length);
        this.bvhTrisOffset = bvh.nodes.length / 4;
        if (curveBytes && curveBytes.length > 0) {
            bvhMerged.set(curveBytes, bvh.nodes.length + bvh.tris.length);
            this.curveBvhOffset = (bvh.nodes.length + bvh.tris.length) / 4;
        }
        const numTris = this.triangleTotal;
        this.bvhCapacityBytes = ((2 * numTris + 2) * 8 + numTris * 12) * 4 + (curveBytes?.byteLength ?? 0);
        const bvhBuf = new Buffer(this.device, {
            size: Math.max(this.bvhCapacityBytes, bvhMerged.byteLength, 16),
            structSize: 16,
            bindFlags: storage,
            memoryType: MemoryType.DeviceLocal,
            name: "Scene::bvhNodes",
        });
        bvhBuf.setBlob(bvhMerged);
        this.buffers["bvhNodes"] = bvhBuf;

        this.lcMeshes = meshes;
        this.sourceMeshes = meshes;
        this.animNodeCount = nodeCount;
        if (!this.animData) {
            this.animData = { nodes: [], channels: [], start: 0, duration: 0, weightTracks: [] };
        }
        this.selfAnimatedMeshes = this.computeDynamicMeshes();
        this.deformedMeshes = this.selfAnimatedMeshes.map(() => false);
        this.dynamicMeshes = this.selfAnimatedMeshes.map(() => true);
        this.hasDynamicGeometry = undefined;
        this.animatedBvh = this.uploadedBvh = this.staticBvh = this.dynamicBvh = null;
        this.staticWorldMats = this.staticLcInputs = null;
        this.dynamicVerts = this.dynamicTriVerts = null;
        this.dynamicVertBase.clear();
        this.deformationEnabled = true;
        if (this.hasEmissiveMaterials) {
            this.rebuildLightCollection();
        }
        this.invalidateAnimation();
        this.bumpUpdates();
    }

    /** Marks that a MaterialEdit graph node applied overrides to `materialIndex` (restored on next frame start). */
    markMaterialEditApplied(materialIndex: number): void { this.ownedMaterialEditIndices.add(materialIndex); }
    /** Marks that a LightEdit graph node added a `user:<name>` light. */
    markLightEditAdded(lightId: string): void {
        if (this.ownedLightOrderBeforeChain === null) this.ownedLightOrderBeforeChain = [...this.analyticLightIds];
        this.ownedAddedLightIds.add(lightId);
    }
    /** Captures pre-edit state and stable pre-chain position of an existing light (`scene:N` or API-added `user:<name>`). */
    markLightEditModified(lightId: string, fallbackIndex: number, preEditLight: AnalyticLight): void {
        if (this.ownedLightOrderBeforeChain === null) this.ownedLightOrderBeforeChain = [...this.analyticLightIds];
        if (this.ownedAddedLightIds.has(lightId) || this.ownedModifiedLights.has(lightId)) return;
        const preChainIdx = this.ownedLightOrderBeforeChain.indexOf(lightId);
        this.ownedModifiedLights.set(lightId, {
            index: preChainIdx >= 0 ? preChainIdx : fallbackIndex,
            light: cloneAnalyticLight(preEditLight),
        });
    }
    /** Marks that a LightEdit graph node modified an `emissive:N` material's emissive factor. */
    markEmissiveEditApplied(materialIndex: number): void { this.ownedEmissiveEditIndices.add(materialIndex); }
    /** Marks that a LightEdit graph node modified `env:world`. */
    markEnvEditApplied(): void { this.ownedEnvEdit = true; }
    /** True when any MaterialEdit overrides are currently active on this scene. */
    get hasMaterialEditOverrides(): boolean { return this.ownedMaterialEditIndices.size > 0; }
    /** True when any LightEdit overrides are currently active on this scene. */
    get hasLightingEditOverrides(): boolean {
        return this.ownedAddedLightIds.size > 0 || this.ownedModifiedLights.size > 0 || this.ownedEmissiveEditIndices.size > 0 || this.ownedEnvEdit;
    }

    /** Restores ONLY materials owned by prior MaterialEdit nodes (preserving unrelated live/API material edits). */
    restoreImportedMaterials(): void {
        if (this.ownedMaterialEditIndices.size === 0) return;
        const owned = [...this.ownedMaterialEditIndices];
        this.ownedMaterialEditIndices.clear();
        for (const i of owned) {
            if (i < 0 || i >= this._importedMaterials.length || i >= this.materialDescs.length) continue;
            const snap = this._importedMaterials[i]!;
            const mat = this.materialDescs[i]!;
            mat.header = { ...snap.header };
            mat.basic = cloneBasicDesc(snap.basic);
            mat.extension = snap.extension ? { ...snap.extension } : undefined;
            this.updateMaterial(i);
        }
    }

    /** Restores ONLY lights, emissives, and environment owned by prior LightEdit nodes (preserving unrelated live/API edits). */
    restoreImportedLighting(): void {
        if (!this.hasLightingEditOverrides) return;
        if (this.ownedAddedLightIds.size > 0 || this.ownedModifiedLights.size > 0) {
            const added = new Set(this.ownedAddedLightIds);
            const modified = new Map(this.ownedModifiedLights);
            this.ownedAddedLightIds.clear();
            this.ownedModifiedLights.clear();
            this.ownedLightOrderBeforeChain = null;
            // Keep all lights NOT added by LightEdit; restore any modified light (scene:N or pre-existing user:<name>) in place.
            const kept: { id: string; light: AnalyticLight }[] = [];
            const presentIds = new Set<string>();
            for (let i = 0; i < this.analyticLights.length; i++) {
                const id = this.analyticLightIds[i] ?? `scene:${i}`;
                if (added.has(id)) continue;
                const saved = modified.get(id);
                if (saved) {
                    kept.push({ id, light: cloneAnalyticLight(saved.light) });
                    presentIds.add(id);
                    continue;
                }
                kept.push({ id, light: this.analyticLights[i]! });
                presentIds.add(id);
            }
            // Re-insert any lights removed by LightEdit at their original pre-edit positions (in ascending index order).
            const removedEntries = [...modified.entries()]
                .filter(([id]) => !presentIds.has(id))
                .sort((a, b) => a[1].index - b[1].index);
            for (const [id, saved] of removedEntries) {
                const insertAt = Math.min(saved.index, kept.length);
                kept.splice(insertAt, 0, { id, light: cloneAnalyticLight(saved.light) });
            }
            this.replaceAnalyticLights(kept);
        }
        if (this.ownedEmissiveEditIndices.size > 0) {
            const emissives = [...this.ownedEmissiveEditIndices];
            this.ownedEmissiveEditIndices.clear();
            for (const idx of emissives) {
                const snap = this._importedMaterials[idx];
                const mat = this.materialDescs[idx];
                if (!snap || !mat) continue;
                mat.basic.emissiveFactor = snap.basic.emissiveFactor ?? 1;
                if (mat.header) mat.header.emissive = Boolean(snap.header.emissive);
                this.updateMaterial(idx);
            }
        }
        if (this.ownedEnvEdit) {
            this.ownedEnvEdit = false;
            const envBase = this._importedEnvironment;
            if (envBase.envMap) {
                envBase.envMap.intensity = envBase.intensity;
                envBase.envMap.setRotation([envBase.rotationDeg[0], envBase.rotationDeg[1], envBase.rotationDeg[2]]);
            }
            this.setEnvMap(envBase.envMap, { isOverride: true });
        }
    }

    /** Stable light IDs aligned with `scene.lights` (`scene:N` for imported lights, `user:<name>` for added lights). */
    getLightIds(): readonly string[] {
        return this.analyticLightIds;
    }

    /** Replaces the scene's analytic light list with explicit stable IDs and repacks the GPU light buffer (A223). */
    replaceAnalyticLights(entries: readonly { readonly id: string; readonly light: AnalyticLight }[]): void {
        this.analyticLights.length = 0;
        this.analyticLightIds = [];
        for (const entry of entries) {
            const wrapped = entry.light instanceof SceneLight
                ? entry.light
                : new SceneLight(entry.light, () => (this.lightsDirty = true));
            this.analyticLights.push(wrapped);
            this.analyticLightIds.push(entry.id);
        }
        this.updateLights();
    }

    /** A material record as a SceneMaterial (native property names; edits repack it). */
    private wrapMaterial(m: SceneMaterialDesc): SceneMaterial {
        return m instanceof SceneMaterial ? m : new SceneMaterial(m, (self) => this.updateMaterial(self), (h, b) => this.deriveAlphaMode(h, b));
    }

    /** Python `scene.materials` (Scene::getMaterials). */
    get materials(): SceneMaterialDesc[] {
        return this.materialDescs;
    }

    /** Mirrors Scene::getMaterial / getMaterialByName (live descriptor; call updateMaterial() after edits). */
    getMaterial(ref: number | string): SceneMaterialDesc {
        const mat = typeof ref === "number" ? this.materialDescs[ref] : this.materialDescs.find((m) => m.name === ref);
        if (!mat) throw new RuntimeError(`Scene.getMaterial: no material '${ref}'`);
        return mat;
    }

    /** Re-packs one material blob after runtime property edits (mirrors
     *  MaterialSystem::update); emissive edits also rebuild the
     *  LightCollection flux tables. */
    updateMaterial(ref: number | string | SceneMaterialDesc): void {
        const index = typeof ref === "object" ? this.materialDescs.indexOf(ref) : typeof ref === "number" ? ref : this.materialDescs.findIndex((m) => m.name === ref);
        const m = this.materialDescs[index];
        if (!m) throw new RuntimeError(`Scene.updateMaterial: no material '${String(ref)}'`);
        this.bumpUpdates();
        // Sync per-material extension record in materialBuffer0 when extension fields are edited at runtime.
        const record = packMaterialExtension(m.extension);
        const prevIdx = this.extensionIndices.get(index);
        const prevLen = this.extensionLengths.get(index) ?? 0;
        if (!record) {
            if (prevIdx !== undefined) {
                this.extensionIndices.delete(index);
                this.extensionLengths.delete(index);
            }
        } else if (prevIdx !== undefined && record.byteLength <= prevLen) {
            const byteOffset = (prevIdx - 1) * 16;
            this.materialBufferBytes.set(record, byteOffset);
            this.buffers["materialBuffer0"]!.setBlob(record, byteOffset);
        } else {
            const at = (this.materialBufferBytes.byteLength + 15) & ~15;
            const next = new Uint8Array(at + record.byteLength);
            next.set(this.materialBufferBytes);
            next.set(record, at);
            this.materialBufferBytes = next;
            this.extensionIndices.set(index, at / 16 + 1);
            this.extensionLengths.set(index, record.byteLength);
            const buf = new Buffer(this.device, {
                size: next.byteLength,
                structSize: 4,
                bindFlags: ResourceBindFlags.ShaderResource | ResourceBindFlags.UnorderedAccess,
                memoryType: MemoryType.DeviceLocal,
                name: "Scene::materialBuffer0",
            });
            buf.setBlob(next);
            this.buffers["materialBuffer0"] = buf;
        }
        this.buffers["materialData"]!.setBlob(this.packMaterial(m, index), index * 128);
        // Emissive edits change the NEE flux distribution (mirrors native
        // MaterialsChanged handling). Presence toggles that flip scene defines
        // still require pass recreation by the caller.
        if (m.header?.emissive || this.emissiveMaterialIDs.has(index)) this.rebuildLightCollection();
        if (m.header?.emissive) this.emissiveMaterialIDs.add(index);
        else this.emissiveMaterialIDs.delete(index);
    }
    /** Byte offset of the BSDF energy tables (BsdfLutTables.ts) in materialBuffer0 (A211). */
    private bsdfLutByteOffset = 0;
    /** CPU shadow copy of materialBuffer0 so runtime extension edits can update or append records cleanly. */
    private materialBufferBytes: Uint8Array = new Uint8Array(16);
    /** Extension record index (byte offset / 16 + 1 in materialBuffer0) per material that has one. */
    private readonly extensionIndices = new Map<number, number>();
    /** Allocated byte length of each material's extension record in materialBuffer0. */
    private readonly extensionLengths = new Map<number, number>();
    /** A material reads TEXCOORD_1, so the scene binds the texCrd1 buffer and defines SCENE_HAS_UV1. */
    private hasUv1 = false;
    /** Materials emissive at their last update (an edit turning emission off must rebuild too). */
    private emissiveMaterialIDs = new Set<number>();

    /** Packs one material blob; the alpha mode follows native updateAlphaMode unless given explicitly. */
    /** Material::detectNormalMapType: 2-channel formats (BC5) are RG, 3/4 channels RGB, others unsupported. */
    private normalMapTypeOf(handle: number | undefined): NormalMapType {
        if (handle === undefined || ((handle >>> 29) & 0x3) !== TextureHandleMode.Texture) return NormalMapType.None;
        const format = this.lcTextureManager.getGpuFormat(handle & 0x1fffffff);
        if (format === undefined) return NormalMapType.RGB;
        const channels = getFormatChannelCount(format);
        if (channels === 2) return NormalMapType.RG;
        if (channels >= 3) return NormalMapType.RGB;
        Logger.warning(`Unsupported normal map format: ${ResourceFormat[format]}`);
        return NormalMapType.None;
    }

    private packMaterial(m: SceneMaterialDesc, index: number): Uint8Array {
        const header: MaterialHeaderDesc = { materialType: MaterialType.Standard, ...m.header };
        if (m.merl) {
            const offsets = this.merlOffsets.get(index)!;
            return packMERLMaterialBlob(header, { dataOffset: offsets.data, albedoLUTOffset: offsets.lut, extraData: m.merl.extraData });
        }
        if (m.merlMix) {
            const o = this.merlMixOffsets.get(index)!;
            return packMERLMixMaterialBlob(header, {
                brdfCount: m.merlMix.brdfs.length,
                byteStride: o.stride,
                dataOffset: o.data,
                extraDataOffset: o.extra,
                indexMapOffset: o.indexMap,
                albedoLUTOffset: o.lut,
                texNormalMap: m.merlMix.texNormalMap,
                normalMapType: this.normalMapTypeOf(m.merlMix.texNormalMap),
            });
        }
        if (m.rgl) {
            const o = this.rglOffsets.get(index)!;
            return packRGLMaterialBlob(header, {
                phiSize: m.rgl.phiI.length,
                thetaSize: m.rgl.thetaI.length,
                sigmaSize: m.rgl.sigmaSize,
                ndfSize: m.rgl.ndfSize,
                vndfSize: m.rgl.vndfSize,
                lumiSize: m.rgl.lumiSize,
                offsets: o as unknown as Parameters<typeof packRGLMaterialBlob>[1]["offsets"],
            });
        }
        if (header.alphaMode === undefined) header.alphaMode = this.deriveAlphaMode(header, m.basic);
        if (header.deltaSpecular === undefined) header.deltaSpecular = isDeltaSpecularStandard(header, m.basic);
        header.doubleSided = isEffectivelyDoubleSided(header, m.basic);
        return packBasicMaterialBlob(header, {
            ...m.basic,
            normalMapType: this.normalMapTypeOf(m.basic.texNormalMap),
            extensionIndex: this.extensionIndices.get(index) ?? 0,
        });
    }

    /**
     * Mirrors MERLFile::computeAlbedoLUT: integrates each measured BRDF over the
     * hemisphere at cosTheta = (1..N)/N and writes the table into the material
     * buffer. Native precomputes this per material (and caches it as a `.dds`);
     * the web integrates the live scene, which is the same BSDFIntegrator run.
     */
    async computeMeasuredAlbedoLUTs(ctx: RenderContext): Promise<void> {
        const targets: [number, number][] = [
            ...[...this.merlOffsets].map(([id, o]) => [id, o.lut] as [number, number]),
            ...[...this.rglOffsets].map(([id, o]) => [id, o["albedoLUT"]! * 4] as [number, number]),
        ];
        if (targets.length === 0 && this.merlMixOffsets.size === 0) return;
        const { BSDFIntegrator } = await import("../Rendering/Materials/BSDFIntegrator.js");
        const size = kMERLAlbedoLUTSize; // MERL and RGL both use 256
        const cosThetas = Array.from({ length: size }, (_v, i) => (i + 1) / size);
        /** Integrates one material of `scene` and writes the 256-entry float4 table. */
        const writeLUT = async (integrator: InstanceType<typeof BSDFIntegrator>, materialID: number, byteOffset: number) => {
            const albedos = await integrator.integrateIsotropic(ctx, materialID, cosThetas);
            const lut = new Float32Array(size * 4);
            albedos.forEach((a, i) => lut.set([a.x, a.y, a.z, 1], i * 4));
            this.buffers["materialBuffer0"]!.setBlob(new Uint8Array(lut.buffer), byteOffset);
        };

        // MERLFile::prepareAlbedoLUT: BRDFs with a cached table skip the integration.
        const cached = (merl: { albedoLUT?: Float32Array } | undefined, byteOffset: number) => {
            if (!merl?.albedoLUT) return false;
            this.buffers["materialBuffer0"]!.setBlob(new Uint8Array(merl.albedoLUT.buffer, merl.albedoLUT.byteOffset, merl.albedoLUT.byteLength), byteOffset);
            return true;
        };
        const remaining = targets.filter(([id, o]) => !cached(this.materialDescs[id]?.merl ?? this.materialDescs[id]?.rgl, o));
        if (remaining.length > 0) {
            const integrator = new BSDFIntegrator(this.device, this);
            for (const [materialID, byteOffset] of remaining) await writeLUT(integrator, materialID, byteOffset);
        }

        // MERLMix stacks one table per BRDF. Each row is that BRDF's own albedo,
        // which native gets from a dummy scene holding the single MERL material
        // (MERLFile::computeAlbedoLUT); one temporary scene per mix does the same.
        for (const [materialID, offsets] of this.merlMixOffsets) {
            const mix = this.materialDescs[materialID]!.merlMix!;
            const temp = new Scene(
                this.device,
                [],
                mix.brdfs.map((merl) => ({ name: merl.name, basic: {}, merl, header: { materialType: MaterialType.MERL } })),
            );
            const integrator = new BSDFIntegrator(this.device, temp);
            for (let k = 0; k < mix.brdfs.length; k++) if (!cached(mix.brdfs[k], offsets.lut + k * size * 16)) await writeLUT(integrator, k, offsets.lut + k * size * 16);
        }
    }

    /**
     * Mirrors BasicMaterial::updateAlphaMode: alpha testing is enabled only when the
     * base color alpha can fall below the threshold — the texture's alpha range
     * (TextureAnalyzer parity via a CPU scan) when textured, else the constant alpha.
     * Alpha is supported where the base color slot has an alpha channel (isAlphaSupported): Standard, Cloth and
     * the PBRT diffuse/conductor/coated/diffuse-transmission materials, not Hair.
     */
    deriveAlphaMode(header: Partial<MaterialHeaderDesc>, basic: BasicMaterialDesc): AlphaMode {
        if (!kAlphaSupportedMaterials.has(header.materialType ?? MaterialType.Standard)) return AlphaMode.Opaque;
        const threshold = header.alphaThreshold ?? 0.5;
        let minAlpha = basic.baseColor?.w ?? 1;
        const tex = basic.texBaseColor;
        if (tex !== undefined && ((tex >>> 29) & 0x3) === TextureHandleMode.Texture) {
            // Native assumes the full [0,1] range until the texture is analyzed.
            minAlpha = this.lcTextureManager.getAlphaRange(tex & 0x1fffffff)?.[0] ?? 0;
        }
        return minAlpha < threshold ? AlphaMode.Mask : AlphaMode.Opaque;
    }

    /** (Re)builds the LightCollection buffers (mirrors Scene::updateLights on
     *  MaterialsChanged: emissive flux tables follow runtime material edits).
     *  Old buffers are replaced, not destroyed — in-flight submits stay valid. */
    private rebuildLightCollection(): void {
        const lc = buildLightCollection(
            this.lcMeshes,
            this.materialDescs.map((m) => {
                const em = m.basic.emissive;
                const factor = m.basic.emissiveFactor ?? 1;
                // Textured emissives integrate per triangle (EmissiveIntegrator
                // semantics); texture handle low bits = textureID (mode bits high).
                const texEmissive = textureIDOf(m.basic.texEmissive);
                const emissiveTexture = texEmissive !== undefined ? (this.lcTextureManager.readLinearPixels(texEmissive) ?? undefined) : undefined;
                const emissiveSlot = m.extension?.textureSlots?.[TextureSlot.Emissive];
                return {
                    emissive: m.header?.emissive ?? false,
                    radiance: [(em?.x ?? 0) * factor, (em?.y ?? 0) * factor, (em?.z ?? 0) * factor] as [number, number, number],
                    emissiveTexture,
                    emissiveFactor: factor,
                    ...(m.basic.applyEmissiveFactor && em && { emissiveColorFactor: [em.x, em.y, em.z] as [number, number, number] }),
                    emissiveUv: emissiveSlot && { uvSet: emissiveSlot.uvSet, affine: textureSlotAffine(emissiveSlot) },
                };
            }),
        );
        this.emissiveTriangleCount = lc.triangleCount;
        this.emissiveActiveTriangleCount = lc.activeTriangleCount;
        this.emissiveMeshCount = lc.meshCount;
        this.emissiveMeshData = lc.meshData;
        this.emissiveFluxes = new Float32Array(lc.triangleCount);
        const fluxView = new DataView(lc.fluxData);
        for (let i = 0; i < lc.triangleCount; i++) this.emissiveFluxes[i] = fluxView.getFloat32(i * 32, true);
        // Retain builder inputs for the LightBVH sampler (native builds from the
        // UNPACKED emissive triangles: octahedral-decoded normals).
        const triView = new DataView(lc.triangleData);
        this.emissiveTriangles = Array.from({ length: lc.triangleCount }, (_v, i) => ({
            posW: [0, 1, 2].map((k) => [
                triView.getFloat32(i * 64 + k * 16, true),
                triView.getFloat32(i * 64 + k * 16 + 4, true),
                triView.getFloat32(i * 64 + k * 16 + 8, true),
            ]) as [Vec3, Vec3, Vec3],
            normal: decodeNormal2x16Host(triView.getUint32(i * 64 + 48, true)),
            flux: this.emissiveFluxes[i]!,
        }));
        const storage = ResourceBindFlags.ShaderResource | ResourceBindFlags.UnorderedAccess;
        const remake = (name: string, data: ArrayBufferView | ArrayBuffer, structSize: number) => {
            let bytes = data instanceof ArrayBuffer ? new Uint8Array(data) : new Uint8Array(data.buffer, data.byteOffset, data.byteLength);
            if (bytes.byteLength === 0) bytes = new Uint8Array(Math.max(structSize, 4));
            const buf = new Buffer(this.device, { size: bytes.byteLength, structSize, bindFlags: storage, memoryType: MemoryType.DeviceLocal, name: `Scene::${name}` });
            buf.setBlob(bytes);
            this.buffers[name] = buf;
        };
        remake("emissiveTriangles", lc.triangleData, 64);
        remake("emissiveFlux", lc.fluxData, 32);
        remake("emissiveActiveTriangles", lc.activeTriangles, 4);
        remake("emissiveTriToActive", lc.triToActiveMapping, 4);
        // Keep the MeshLightData prefix intact, including its empty-collection dummy.
        // Offsets follow in groups of four uints, using the same 16-byte stride.
        const offsetWords = Math.ceil(lc.perMeshInstanceOffset.length / 4) * 4;
        const packedMeshData = new Uint32Array(lc.meshData.length + offsetWords);
        packedMeshData.fill(0xffffffff, lc.meshData.length);
        packedMeshData.set(lc.meshData);
        packedMeshData.set(lc.perMeshInstanceOffset, lc.meshData.length);
        remake("emissiveMeshData", packedMeshData, 16);
        this.emissiveVersion++;
    }

    /** Python `scene.updateCallback`: called as (scene, time) at the start of every frame's update (Scene::update). */
    updateCallback: ((scene: Scene, time: number) => void) | null = null;
    /** Runs updateCallback for this frame; the frame loops call it before animate(). */
    runUpdateCallback(time: number): void {
        try {
            this.updateCallback?.(this, time);
        } catch (e) {
            // A failing script callback is dropped (logged once) rather than stopping every frame.
            Logger.error(`Scene.updateCallback failed and was removed: ${String(e).split("\n").slice(-2).join(" ")}`);
            this.updateCallback = null;
        }
    }

    /** Mirrors Scene::hasAnimation: the scene has keyframe animations. */
    hasAnimation(): boolean {
        return this.animData !== null;
    }

    /** Mirrors Scene::isAnimated: it has animations and they are enabled (setIsAnimated). */
    isAnimated(): boolean {
        return this.hasAnimation() && this.animationEnabled;
    }

    /** Number of retained imported animation nodes, including joints and parents. */
    getAnimationNodeCount(): number {
        return this.animData?.nodes.length ?? 0;
    }

    /**
     * Opt into current/previous CPU node-pose snapshots. Nothing changes on the
     * GPU; enabling invalidates the animation cache so the next animate() records
     * even a paused timestamp. Disabling releases all retained snapshot matrices.
     */
    setAnimationPoseTracking(enabled: boolean): void {
        if (enabled === this.mTrackAnimationPoses) return;
        this.mTrackAnimationPoses = enabled;
        this.mAnimationGlobals = null;
        this.mPreviousAnimationGlobals = null;
        this.mAnimationPoseTime = null;
        this.mPreviousAnimationPoseTime = null;
        if (enabled) this.invalidateAnimation();
    }

    /**
     * Query the last evaluated world pose by source node index. Call animate()
     * first: null means tracking is off or no pose has been evaluated since it
     * was enabled. Returned matrices are copies; edits cannot affect the scene.
     */
    getAnimationNodePose(nodeID: number): AnimationNodePose | null {
        if (!Number.isSafeInteger(nodeID) || nodeID < 0 || nodeID >= this.getAnimationNodeCount()) {
            throw new RuntimeError("Scene.getAnimationNodePose: nodeID is outside the retained animation graph");
        }
        if (!this.mAnimationGlobals || this.mAnimationPoseTime === null) return null;
        return {
            world: this.mAnimationGlobals[nodeID]!.clone(),
            previousWorld: this.mPreviousAnimationGlobals?.[nodeID]?.clone() ?? null,
            animationTime: this.mAnimationPoseTime,
            previousAnimationTime: this.mPreviousAnimationPoseTime,
        };
    }

    /** Mirrors Scene::setIsAnimated (python `scene.animated`): pauses or resumes the animations. */
    setIsAnimated(animated: boolean): void {
        if (animated !== this.animationEnabled) this.invalidateAnimation();
        this.animationEnabled = animated;
    }
    get animated(): boolean {
        return this.animationEnabled;
    }
    set animated(v: boolean) {
        this.setIsAnimated(v);
    }

    private animationEnabled = true;

    /** Mirrors Scene::setIsLooped (python `scene.loopAnimations`): time wraps at the longest animation. */
    loopAnimations = true;
    setIsLooped(looped: boolean): void {
        this.loopAnimations = looped;
    }
    isLooped(): boolean {
        return this.loopAnimations;
    }

    /** Per-node animation time quantisation (scene-graph node index -> hold); null = off (the default). */
    private animTimeQuant: Map<number, TimeQuantization> | null = null;
    private animTimeQuantResolved: (TimeQuantization | undefined)[] | null = null;

    /**
     * Quantises the animation time per scene-graph node ("on twos/threes", stop-motion): a node with
     * an entry, and every descendant without its own entry, holds its pose for `hold` seconds
     * (e.g. 2 / fps), then jumps. Applies to node transforms, skinning by those nodes, and morph weights
     * and vertex caches of meshes on those nodes. Other nodes, and every node when the map is empty or
     * null (the default), animate exactly as before.
     */
    setAnimationTimeQuantization(q: ReadonlyMap<number, TimeQuantization> | Record<number, TimeQuantization> | null): void {
        const m = q instanceof Map ? new Map(q) : new Map(Object.entries(q ?? {}).map(([k, v]) => [Number(k), v] as [number, TimeQuantization]));
        for (const [k, v] of m) if (!(v.hold > 0)) m.delete(k);
        this.animTimeQuant = m.size > 0 ? m : null;
        this.animTimeQuantResolved = null;
        this.invalidateAnimation();
    }
    getAnimationTimeQuantization(): Map<number, TimeQuantization> {
        return new Map(this.animTimeQuant ?? []);
    }
    private _cameraSpeed = 1;
    /** Mirrors Scene::getCameraSpeed / setCameraSpeed (the camera controller's speed). */
    get cameraSpeed(): number {
        return this._cameraSpeed;
    }
    set cameraSpeed(speed: number) {
        this._cameraSpeed = Math.max(speed, 0);
        this.camCtrl?.setCameraSpeed(speed);
    }
    /** Mirrors Scene::getMetadata (camera and render settings from the imported asset). */
    metadata: SceneMetadata = {};
    /** Counts of approximations the importer made (e.g. glTF droppedTransmissionTextures); empty when none. */
    importNotes: Record<string, number> = {};

    /** Mirrors Scene::getScript: render settings, animation state, camera selection and pose, camera speed. */
    getScript(sceneVar: string): string {
        let c = "";
        for (const [k, v] of Object.entries(this.renderSettings)) c += ScriptWriter.makeSetProperty(`${sceneVar}.renderSettings`, k, v);
        if (this.hasAnimation() && !this.animationEnabled) c += ScriptWriter.makeSetProperty(sceneVar, "animated", false);
        if (this.activeCameraIndex !== 0) c += `${sceneVar}.camera = ${sceneVar}.cameras[${this.activeCameraIndex}]\n`;
        c += this.camera.getScript(`${sceneVar}.camera`);
        c += ScriptWriter.makeSetProperty(sceneVar, "cameraSpeed", this.cameraSpeed);
        return c;
    }

    /**
     * Installs the ConsistentDeformationStage (docs/consistent-deformation-stage.md): a procedural world-space vertex
     * deformation of the current and the previous frame, applied by the next animate() consistently to the vertex buffer
     * (raster passes, shadow maps), the previous positions (motion vectors), the software-RT BVH and the light collection.
     * The first installation switches the scene to per-frame posing of every mesh (a static scene becomes animated);
     * `null` afterwards renders the undeformed scene on that path. Throws for scenes with displaced meshes.
     */
    setDeformationStage(stage: DeformationStage | null): void {
        if (stage && !this.deformationEnabled) this.enableDeformation();
        this.deformationStage = stage;
        // The geometry changes even if the next animate() time does not.
        this.invalidateAnimation();
        this.bumpUpdates();
    }

    /**
     * Overrides the selected fixed-topology meshes with explicit world-space poses.
     * The next animate() publishes them to raster vertices, previous vertices, lights and the ray-tracing BVH.
     * Poses replace any procedural deformation on the same mesh for that sample.
     */
    setVertexPoses(poses: readonly VertexPose[], refitMode: "auto" | "gpu" | "cpu" = "cpu"): void {
        if (poses.length === 0 && this.vertexPoses.size === 0) return;
        const next = new Map<number, { current: StaticVertex[]; previous: { position: float3 }[] }>();
        for (const pose of poses) {
            const source = this.mTriangleMeshSources[pose.mesh];
            if (!source || next.has(pose.mesh) || source.skin || source.morph || source.vertexCache || source.polytubeCache) {
                throw new Error(`Invalid or repeated physics pose mesh ${pose.mesh}.`);
            }
            const current = unpackPositions(pose.current, source.vertices.length);
            const previous = unpackPositions(pose.previous, source.vertices.length);
            next.set(pose.mesh, { current: poseVertices(source.vertices, source.indices, current, pose.normalOct), previous });
        }
        if (next.size > 0 && !this.deformationEnabled) this.enableDeformation();
        const supportsGpu =
            this.sceneCurves.length === 0 && !this.selfAnimatedMeshes.some(Boolean) && !this.deformationStage &&
            [...next.keys()].every((mesh) => windingFlipFlag(this.mTriangleMeshSources[mesh]?.transform ?? float4x4.identity()) === 0);
        if (next.size > 0 && refitMode === "gpu" && !supportsGpu) {
            throw new Error("GPU BVH refit requires fixed triangle meshes and unmirrored physics bindings.");
        }
        const enabled = next.size > 0 && refitMode !== "cpu" && supportsGpu;
        if (!enabled && this.gpuRefitRequested) {
            this.gpuBvhRefit?.destroy();
            this.gpuBvhRefit = null;
            this.animatedBvh = this.uploadedBvh = this.staticBvh = this.dynamicBvh = null;
            this.dynamicVerts = this.dynamicTriVerts = null;
            this.dynamicVertBase.clear();
        }
        this.gpuRefitRequested = enabled;
        this.vertexPoses = next;
        this.invalidateAnimation();
        this.bumpUpdates();
    }

    /** The installed deformation stage, or null. */
    getDeformationStage(): DeformationStage | null {
        return this.deformationStage;
    }

    /**
     * Prepares the per-frame path the stage rides on, as the constructor does for animated scenes: previous-frame
     * matrices and vertices, a worst-case BVH buffer, retained source meshes, and every mesh posed (and its BVH part
     * refit) on each animate().
     */
    private enableDeformation(): void {
        if (this.hasDisplaced) throw new RuntimeError("Scene.setDeformationStage: scenes with displaced meshes are not supported (their AABB tree is not refit)");
        if (!this.animData || !this.sourceMeshes) {
            const meshes = this.lcMeshes;
            const storage = ResourceBindFlags.ShaderResource | ResourceBindFlags.UnorderedAccess;
            const nodeCount = this.invTransposeOffset;
            const world = new Float32Array(nodeCount * 2 * 16);
            meshes.forEach((mesh, i) => putNodeMatrix(world, nodeCount, i, mesh.transform ?? float4x4.identity()));
            this.sdfGrids.forEach((desc, i) => putNodeMatrix(world, nodeCount, meshes.length + i, desc.transform ?? float4x4.identity()));
            this.sceneCurves.forEach((desc, i) => putNodeMatrix(world, nodeCount, meshes.length + this.sdfGrids.length + i, desc.transform ?? float4x4.identity()));
            const prevWorld = new Buffer(this.device, { size: world.byteLength, structSize: 64, bindFlags: storage, memoryType: MemoryType.DeviceLocal, name: "Scene::prevWorldMatrices" });
            prevWorld.setBlob(world);
            this.buffers["prevWorldMatrices"] = prevWorld;
            this.lastWorldMats = world;
            const prevVerts = packPrevVertices(meshes.flatMap((mesh) => mesh.vertices));
            const prevBuf = new Buffer(this.device, { size: Math.max(prevVerts.byteLength, 16), structSize: 16, bindFlags: storage, memoryType: MemoryType.DeviceLocal, name: "Scene::prevVertices" });
            prevBuf.setBlob(prevVerts);
            this.buffers["prevVertices"] = prevBuf;
            // Worst-case BVH size, as for animated scenes (<= 2N + 2 nodes of 8 words, N triangles of 12 words, the
            // static curve tree); the current tree is copied so rendering before the next animate() is unchanged.
            const numTris = this.triangleTotal;
            this.bvhCapacityBytes = ((2 * numTris + 2) * 8 + numTris * 12) * 4 + (this.curveBvhBytes?.byteLength ?? 0);
            const current = this.buffers["bvhNodes"]!;
            const bvh = new Buffer(this.device, { size: Math.max(this.bvhCapacityBytes, current.size, 16), structSize: 16, bindFlags: storage, memoryType: MemoryType.DeviceLocal, name: "Scene::bvhNodes" });
            this.device.renderContext.copyBufferRegion(bvh, 0, current, 0, current.size);
            this.buffers["bvhNodes"] = bvh;
            this.sourceMeshes = meshes;
            this.animData = { nodes: [], channels: [], start: 0, duration: 0, weightTracks: [] };
            this.animNodeCount = nodeCount;
        }
        this.selfAnimatedMeshes = this.computeDynamicMeshes();
        this.deformedMeshes = this.selfAnimatedMeshes.map(() => false);
        // Every mesh is posed per frame from now on; the BVH halves are rebuilt for the new static/dynamic split.
        this.dynamicMeshes = this.selfAnimatedMeshes.map(() => true);
        this.hasDynamicGeometry = undefined;
        this.animatedBvh = this.uploadedBvh = this.staticBvh = this.dynamicBvh = null;
        this.staticWorldMats = this.staticLcInputs = null;
        this.dynamicVerts = this.dynamicTriVerts = null;
        this.dynamicVertBase.clear();
        this.deformationEnabled = true;
    }

    /** Uploads the geometry instances with the dynamic flag on the deformed meshes (prevVertices holds their previous positions). */
    private uploadDeformedInstanceFlags(): void {
        const instances = this.geometryInstanceList.map((instance, i) =>
            this.deformedMeshes[i] ? { ...instance, flags: (instance.flags ?? 0) | kGeometryInstanceIsDynamic } : instance,
        );
        this.buffers["geometryInstances"]!.setBlob(packGeometryInstances(instances));
    }

    /**
     * Advances keyframe animation to `timeSec` (looped over the clip duration),
     * re-uploading node world matrices and rebuilding the software-RT BVH over the
     * new world-space triangles. Returns true if the scene animated (so the caller
     * can reset accumulation); no-op for static scenes and while animations are
     * disabled (setIsAnimated). The software-RT BVH is refit (see refitBvh).
     */
    animate(timeSec: number): boolean {
        if (!this.animData || !this.sourceMeshes || !this.animationEnabled) return false;
        // AnimationController::animate: matrices change when the time does.
        if (timeSec !== this.lastAnimateTime) this.bumpUpdates();
        this.lastAnimateTime = timeSec;
        const meshes = this.sourceMeshes;
        // Mirrors AnimationController: loop raw time over the clip length.
        // Clips needn't start at t=0 (e.g. FBX): before the first key the
        // samplers clamp to it (native Constant pre-behavior).
        const sampleTime = this.animData.duration > 0 ? (this.loopAnimations ? timeSec % this.animData.duration : timeSec) : 0;
        // AnimationController::animate updates only when the (looped) time moves, plus once more so the previous
        // frame's matrices catch up; a paused clock no longer re-poses and refits the scene every frame.
        const key = `${sampleTime}|${timeSec}`;
        if (key === this.lastAnimateKey && key === this.prevAnimateKey) return false;
        this.prevAnimateKey = this.lastAnimateKey;
        this.lastAnimateKey = key;
        // Time quantisation: quantised nodes sample the start of their hold (looped like sampleTime); others sample sampleTime.
        let nodeTime: ((nodeID: number) => number) | undefined;
        if (this.animTimeQuant && this.animData.duration > 0) {
            const resolved = (this.animTimeQuantResolved ??= resolveNodeQuantization(this.animData.nodes, this.animTimeQuant));
            const duration = this.animData.duration;
            nodeTime = (nodeID) => {
                const q = resolved[nodeID];
                if (!q) return sampleTime;
                const t = quantizeTime(timeSec, q);
                return this.loopAnimations ? t % duration : t;
            };
        }
        const globals = evaluateGlobals(this.animData, sampleTime, nodeTime);
        if (this.mTrackAnimationPoses) {
            this.mPreviousAnimationGlobals = this.mAnimationGlobals;
            this.mPreviousAnimationPoseTime = this.mAnimationPoseTime;
            // Copies also isolate snapshots from area-light transform objects
            // which may otherwise share a node-global matrix with application code.
            this.mAnimationGlobals = globals.map((matrix) => matrix.clone());
            this.mAnimationPoseTime = timeSec;
        }
        // AnimationController: vertex caches take the looped time, or the raw time without node animations,
        // and cycle before their first sample when they are shorter than the node animations.
        const cacheTime = this.animData.duration > 0 ? sampleTime : timeSec;
        const cacheLength = meshes.reduce((d, m) => Math.max(d, m.vertexCache?.times.at(-1) ?? 0), 0);
        const cachePreCycle = cacheLength < this.animData.duration;
        // Curves (LSS and poly-tube) loop over their own length.
        const curveLength = Math.max(
            this.sceneCurves.reduce((d, c) => Math.max(d, c.vertexCache?.times.at(-1) ?? 0), 0),
            meshes.reduce((d, m) => Math.max(d, m.polytubeCache?.times.at(-1) ?? 0), 0),
        );
        const curveTime = curveLength > 0 && this.loopAnimations ? cacheTime % curveLength : cacheTime;

        // Animatable camera/lights/materials: rederive poses and pointer-animated properties.
        if (this.hasAnimatedCameraOrLights || this.hasAnimatedMaterials) this.updateAnimatedCameraAndLights(globals, sampleTime);
        // Only the camera/lights animate (EmeraldSquare, BistroInterior): geometry, matrices and the BVH stay as built.
        this.dynamicMeshes ??= this.computeDynamicMeshes();
        this.hasDynamicGeometry ??= this.dynamicMeshes.some((d) => d) || this.sceneCurves.some((c) => c.vertexCache);
        if (!this.hasDynamicGeometry) return true;
        const dynamicMeshes = this.dynamicMeshes;

        // Per mesh: current world matrix + world-space vertex positions. Skinned
        // meshes deform to world space on the CPU (identity world matrix, skinned
        // verts written into the shared vertex buffer); rigid meshes ride their
        // node's global matrix (object-space verts unchanged, matrix updated).
        const worldMats: float4x4[] = [];
        const worldPos: float3[][] = [];
        // LightCollection inputs for this frame: deformed verts ride an identity matrix.
        const lcInputs: SceneMeshDesc[] = [];
        // Deformation stage: per mesh the undeformed world matrix and whether it is written deformed this call.
        const baseWorldMats: float4x4[] = [];
        const deformedNow: boolean[] = [];
        let emissiveChanged = false;
        let vbOffset = 0;
        const staticMats = this.staticWorldMats;
        for (const [meshID, mesh] of meshes.entries()) {
            if (staticMats && !dynamicMeshes[meshID]) {
                worldMats.push(staticMats[meshID]!);
                worldPos.push([]);
                lcInputs.push(this.staticLcInputs![meshID]!);
                vbOffset += mesh.vertices.length;
                continue;
            }
            // Morph (blend shapes) deform the bind pose first (glTF applies morph
            // before skinning); the morphed object-space verts feed skin or matrix.
            const base = mesh.polytubeCache
                ? posePolytube(mesh, curveTime, curveLength < this.animData.duration)
                : mesh.vertexCache
                ? sampleVertexCache(mesh.vertexCache, nodeTime && mesh.nodeID !== undefined ? nodeTime(mesh.nodeID) : cacheTime, cachePreCycle, mesh.vertices, this.loopAnimations)
                : mesh.morph
                  ? applyMorph(mesh.vertices, mesh.morph, sampleMorphWeights(mesh.morph, this.animData.weightTracks, nodeTime ? nodeTime(mesh.morph.nodeID) : sampleTime))
                  : mesh.vertices;
            const isEmissive = this.materialDescs[mesh.materialID]?.header?.emissive === true;
            if (this.ownedHiddenMeshes.has(meshID)) {
                // Hidden by ObjectEdit: collapse BVH triangles to degenerate (0,0,0) and omit from emissive light collection.
                if (this.deformationEnabled) {
                    baseWorldMats.push(float4x4.identity());
                    deformedNow.push(false);
                }
                worldMats.push(float4x4.identity());
                if (this.gpuRefitRequested) worldPos.push([]);
                else if (this.dynamicVerts) {
                    const b = this.dynamicVertBase.get(meshID)! * 3;
                    this.dynamicVerts.fill(0, b, b + mesh.vertices.length * 3);
                    worldPos.push([]);
                } else worldPos.push(mesh.vertices.map(() => new float3(0, 0, 0)));
                lcInputs.push({ ...mesh, vertices: [], indices: new Uint32Array(0), transform: undefined });
                if (isEmissive) emissiveChanged = true;
                vbOffset += mesh.vertices.length;
                continue;
            }
            const skinned = mesh.skin ? skinVertices(base, mesh.skin, computeSkinMatrices(mesh.skin, globals)) : null;
            let nodeMatrix = mesh.nodeID !== undefined && globals[mesh.nodeID] ? globals[mesh.nodeID]! : (mesh.transform ?? float4x4.identity());
            const objOv = this.ownedObjectTransforms.get(meshID);
            if (objOv) nodeMatrix = objOv.mode === "Replace" ? objOv.matrix : mulMat(objOv.matrix, nodeMatrix);
            const animOv = this.ownedMeshTransformOverrides.get(meshID);
            if (animOv) nodeMatrix = animOv.mode === "Replace" ? animOv.matrix : mulMat(animOv.matrix, nodeMatrix);
            if (this.deformationEnabled) {
                const baseMatrix = skinned ? float4x4.identity() : nodeMatrix;
                baseWorldMats.push(baseMatrix);
                const deformed = this.deformMesh(meshID, mesh, vbOffset, base, skinned, baseMatrix);
                deformedNow.push(deformed !== null);
                if (deformed) {
                    // Like a skinned mesh: world-space vertices on an identity matrix; the BVH reads the stored float32 positions.
                    worldMats.push(float4x4.identity());
                    if (this.gpuRefitRequested) worldPos.push([]);
                    else if (this.dynamicVerts) {
                        const b = this.dynamicVertBase.get(meshID)! * 3;
                        deformed.forEach((v, i) => this.dynamicVerts!.set([Math.fround(v.position.x), Math.fround(v.position.y), Math.fround(v.position.z)], b + i * 3));
                        worldPos.push([]);
                    } else worldPos.push(deformed.map((v) => new float3(Math.fround(v.position.x), Math.fround(v.position.y), Math.fround(v.position.z))));
                    lcInputs.push({ ...mesh, vertices: deformed, transform: undefined });
                    if (isEmissive) emissiveChanged = true;
                    vbOffset += mesh.vertices.length;
                    continue;
                }
                // Leaving the deformed state changes the emissive triangles even if the matrix does not change.
                if (isEmissive && this.deformedMeshes[meshID]) emissiveChanged = true;
            }
            if (skinned) {
                this.rollPrevVertices(meshID, vbOffset, skinned);
                this.buffers["vertices"]!.setBlob(packStaticVertices(skinned), vbOffset * 48);
                worldMats.push(float4x4.identity());
                if (this.dynamicVerts) {
                    const b = this.dynamicVertBase.get(meshID)! * 3;
                    skinned.forEach((v, i) => this.dynamicVerts!.set([v.position.x, v.position.y, v.position.z], b + i * 3));
                    worldPos.push([]);
                } else worldPos.push(skinned.map((v) => v.position));
                lcInputs.push({ ...mesh, vertices: skinned, transform: undefined });
                if (isEmissive) emissiveChanged = true; // deformed every frame
            } else {
                const m = nodeMatrix;
                // Morphed / vertex-cached non-skinned meshes: re-upload deformed object-space verts.
                if (mesh.morph || mesh.vertexCache || mesh.polytubeCache) {
                    this.rollPrevVertices(meshID, vbOffset, base);
                    this.buffers["vertices"]!.setBlob(packStaticVertices(base), vbOffset * 48);
                    if (isEmissive) emissiveChanged = true;
                }
                worldMats.push(m);
                if (this.gpuRefitRequested) worldPos.push([]);
                else if (this.dynamicVerts) {
                    // transformPoint inlined into the flat refit input (same float64 arithmetic).
                    const [out, d] = [this.dynamicVerts, m.data];
                    let o = this.dynamicVertBase.get(meshID)! * 3;
                    for (const v of base) {
                        const { x, y, z } = v.position;
                        out[o++] = d[0]! * x + d[1]! * y + d[2]! * z + d[3]!;
                        out[o++] = d[4]! * x + d[5]! * y + d[6]! * z + d[7]!;
                        out[o++] = d[8]! * x + d[9]! * y + d[10]! * z + d[11]!;
                    }
                    worldPos.push([]);
                } else worldPos.push(base.map((v) => transformPoint(m, v.position)));
                lcInputs.push({ ...mesh, vertices: base, transform: m });
                if (isEmissive) {
                    // Mirrors LightCollection::update's isMatrixChanged check per mesh light.
                    const cur = Float32Array.from(m.toArray());
                    // First frame compares against the build-time transform (the LightCollection's state).
                    const prev = this.lastEmissiveMats.get(meshID) ?? (mesh.transform ?? float4x4.identity()).toArray();
                    if (prev.some((v, i) => v !== cur[i])) emissiveChanged = true;
                    this.lastEmissiveMats.set(meshID, cur);
                }
            }
            vbOffset += mesh.vertices.length;
        }
        if (!staticMats) {
            this.staticWorldMats = worldMats.slice();
            this.staticLcInputs = lcInputs.slice();
        }
        // Mirrors LightCollection::update (UpdateTriangleVertices): emissive triangles follow
        // their animated instances; samplers refit/rebuild off emissiveVersion.
        if (emissiveChanged && this.hasEmissiveMaterials) {
            this.lcMeshes = lcInputs;
            this.rebuildLightCollection();
        }

        // Rebuild the worldMatrices buffer (world + inverse-transpose halves) in place.
        const nodeCount = this.animNodeCount;
        const world = new Float32Array(nodeCount * 2 * 16);
        const putNode = (i: number, m: float4x4) => {
            world.set(m.toArray(), i * 16);
            world.set(transpose(inverse(m, true)).toArray(), (nodeCount + i) * 16);
        };
        meshes.forEach((_m, i) => putNode(i, worldMats[i]!));
        this.sdfGrids.forEach((desc, i) => putNode(meshes.length + i, desc.transform ?? float4x4.identity()));
        this.sceneCurves.forEach((desc, i) => putNode(meshes.length + this.sdfGrids.length + i, desc.transform ?? float4x4.identity()));
        if (this.deformationEnabled) {
            // Deformed meshes upload identity matrices, so the uploaded blob is no history: previous matrices are identity
            // for deformed meshes (prevVertices holds their world positions) and the previous undeformed ones otherwise.
            const prevWorld = world.slice();
            const lastBase = this.lastBaseWorldMats ?? baseWorldMats;
            meshes.forEach((_m, i) => putNodeMatrix(prevWorld, nodeCount, i, deformedNow[i] ? float4x4.identity() : lastBase[i]!));
            this.buffers["prevWorldMatrices"]!.setBlob(prevWorld);
            this.lastBaseWorldMats = baseWorldMats;
            if (deformedNow.some((d, i) => d !== this.deformedMeshes[i])) {
                this.deformedMeshes = deformedNow;
                this.uploadDeformedInstanceFlags();
            }
        } else if (this.lastWorldMats && this.buffers["prevWorldMatrices"]) {
            // Prev matrices = the ones used last frame (mirrors Scene::updateMatrices).
            this.buffers["prevWorldMatrices"]!.setBlob(this.lastWorldMats);
        }
        this.lastWorldMats = world;
        this.buffers["worldMatrices"]!.setBlob(world);

        if (this.gpuRefitRequested) {
            const gpu = (this.gpuBvhRefit ??= new GpuBvhRefit(this.device, this.buffers["bvhNodes"]!, meshes));
            this.bvhTrisOffset = gpu.triangleOffset;
            gpu.refit(this.buffers["vertices"]!, this.buffers["worldMatrices"]!);
            // The CPU shadow camera uses conservative world bounds. The traversal reads the GPU's tighter root bounds.
            const min: [number, number, number] = [...gpu.bindBounds.min];
            const max: [number, number, number] = [...gpu.bindBounds.max];
            for (const pose of this.vertexPoses.values()) {
                for (const { position } of pose.current) {
                    min[0] = Math.min(min[0], position.x); max[0] = Math.max(max[0], position.x);
                    min[1] = Math.min(min[1], position.y); max[1] = Math.max(max[1], position.y);
                    min[2] = Math.min(min[2], position.z); max[2] = Math.max(max[2], position.z);
                }
            }
            this.worldBounds = { min, max };
            return true;
        }

        // The world-space triangle BVH: static geometry is built once, dynamic geometry refit per frame
        // (rebuilt when the refit degrades; see refitBvh), both under one root (stitchBvhs).
        const trianglesOf = (dynamic: boolean): BvhTriangle[] => {
            const out: BvhTriangle[] = [];
            meshes.forEach((mesh, meshID) => {
                if (dynamicMeshes[meshID] !== dynamic) return;
                const wp = worldPos[meshID]!;
                const flags = windingFlipFlag(worldMats[meshID]!);
                for (let p = 0; p < mesh.indices.length / 3; p++) {
                    out.push({ v0: wp[mesh.indices[p * 3]!]!, v1: wp[mesh.indices[p * 3 + 1]!]!, v2: wp[mesh.indices[p * 3 + 2]!]!, instanceIndex: meshID, primitiveIndex: p, flags });
                }
            });
            return out;
        };
        this.staticBvh ??= buildBvh(trianglesOf(false));
        const prevDynamic = this.dynamicBvh;
        let dynamic = prevDynamic && this.dynamicVerts ? refitBvhIndexed(prevDynamic, this.dynamicVerts, this.dynamicTriVerts!) : null;
        if (!dynamic) {
            // First frame, or the refit degraded: (re)build from triangle objects (positions from the flat array).
            if (this.dynamicVerts) {
                meshes.forEach((mesh, meshID) => {
                    if (!dynamicMeshes[meshID]) return;
                    const b = this.dynamicVertBase.get(meshID)! * 3;
                    worldPos[meshID] = Array.from({ length: mesh.vertices.length }, (_v, i) => new float3(this.dynamicVerts![b + i * 3]!, this.dynamicVerts![b + i * 3 + 1]!, this.dynamicVerts![b + i * 3 + 2]!));
                });
            }
            dynamic = buildBvh(trianglesOf(true));
            if (!this.dynamicTriVerts) {
                // Topology is fixed: record each dynamic triangle's vertices in the flat position array.
                let base = 0;
                const triVerts: number[] = [];
                meshes.forEach((mesh, meshID) => {
                    if (!dynamicMeshes[meshID]) return;
                    this.dynamicVertBase.set(meshID, base);
                    for (let i = 0; i < mesh.indices.length; i++) triVerts.push(base + mesh.indices[i]!);
                    base += mesh.vertices.length;
                });
                this.dynamicTriVerts = Uint32Array.from(triVerts);
                this.dynamicVerts = new Float64Array(base * 3);
            }
        }
        this.dynamicBvh = dynamic;
        const staticOnlyEmpty = this.staticBvh.order.length === 0;
        let changed: { nodes: [number, number]; tris: [number, number] } | null = null;
        let bvh: import("./SoftwareRT/Bvh.js").BvhBuildResult;
        if (staticOnlyEmpty) bvh = dynamic;
        else if (this.animatedBvh && dynamic === prevDynamic) {
            changed = refreshStitchedBvh(this.animatedBvh, this.staticBvh, dynamic);
            bvh = this.animatedBvh;
        } else bvh = stitchBvhs(this.staticBvh, dynamic);
        this.animatedBvh = bvh;
        const bvhTris = { length: bvh.order.length };
        if (bvhTris.length > 0) {
            this.worldBounds = { min: [bvh.nodes[0]!, bvh.nodes[1]!, bvh.nodes[2]!], max: [bvh.nodes[4]!, bvh.nodes[5]!, bvh.nodes[6]!] };
        }
        // Curve vertex caches (AnimatedVertexCache's curves): positions lerp, radii stay; curves loop
        // over their own length and hold after the last sample; their BVH is rebuilt.
        if (this.sceneCurves.some((c) => c.vertexCache)) {
            const posed = this.sceneCurves.map((c) => (c.vertexCache ? { ...c, positionsRadii: sampleCurveCache(c, curveTime, curveLength < (this.animData?.duration ?? 0)) } : c));
            this.buffers["curveVertices"]!.setBlob(packCurves(posed).cv);
            const built = buildCurveBvh(posed);
            this.curveBvhBytes = built.data;
            this.curvePrimOffset = this.curveBvhOffset + built.nodeWords / 4;
        }
        // A refit keeps the layout: upload only the root, the dynamic nodes and the dynamic triangles.
        if (changed && !this.sceneCurves.some((c) => c.vertexCache) && this.uploadedBvh === bvh) {
            const buf = this.buffers["bvhNodes"]!;
            buf.setBlob(bvh.nodes.subarray(0, 8), 0);
            buf.setBlob(bvh.nodes.subarray(changed.nodes[0], changed.nodes[0] + changed.nodes[1]), changed.nodes[0] * 4);
            buf.setBlob(bvh.tris.subarray(changed.tris[0], changed.tris[0] + changed.tris[1]), (bvh.nodes.length + changed.tris[0]) * 4);
            return true;
        }
        this.uploadedBvh = bvh;
        const curveExtra = this.curveBvhBytes ?? new Float32Array(0);
        const bvhMerged = new Float32Array(bvh.nodes.length + bvh.tris.length + curveExtra.length);
        bvhMerged.set(bvh.nodes, 0);
        bvhMerged.set(bvh.tris, bvh.nodes.length);
        this.bvhTrisOffset = bvh.nodes.length / 4;
        if (curveExtra.length > 0) {
            // Static curve BVH rides after the rebuilt triangle data.
            bvhMerged.set(curveExtra, bvh.nodes.length + bvh.tris.length);
            const nodeWords = this.curvePrimOffset - this.curveBvhOffset; // this frame's curve BVH node words
            this.curveBvhOffset = (bvh.nodes.length + bvh.tris.length) / 4;
            this.curvePrimOffset = this.curveBvhOffset + nodeWords;
        }
        // Setblob in place into the worst-case-sized buffer (allocated in the ctor).
        this.buffers["bvhNodes"]!.setBlob(bvhMerged.subarray(0, Math.min(bvhMerged.length, this.bvhCapacityBytes / 4)));
        return true;
    }

    /** True when the scene currently has an active motion-blurred BVH (A409). */
    isMotionBlurActive(): boolean {
        return this.motionBlurActive;
    }

    /** Memory in bytes occupied by the A409 motion payload inside the merged BVH buffer. */
    getMotionBlurMemoryBytes(): number {
        return this.motionBufferBytes;
    }

    /** Disables motion-blur BVH state (restoring static defines on next bind). */
    clearMotionBlur(): void {
        if (!this.motionBlurActive) return;
        this.motionBlurActive = false;
        this.motionSteps = 0;
        this.motionInstanceOffset = 0;
        this.motionEmissiveOffset = 0;
        this.motionBufferBytes = 0;
        this.lastMotionKey = "";
    }

    /**
     * Builds/updates the A409 object motion-blur BVH and packed motion payload across `[openTime, closeTime]`
     * for odd `motionSteps >= 3`:
     *  - Rigid node-animated instances: decomposed TRS per step + 128-step swept AABBs (A2, A3).
     *  - Deforming meshes (skin/morph/vertexCache/WorldBend/vertexPoses): per-step world positions & smooth normals
     *    packed tightly as float3 + union AABBs (A2, A4).
     *  - Emissive triangles: `(instanceID, primitiveIndex)` map for ray-time NEE consistency (A6).
     * Returns true when at least one mesh moves across the shutter (`SCENE_HAS_MOTION_BLUR = 1`); returns false
     * when nothing moves (`SCENE_HAS_MOTION_BLUR = 0`, zero extra work, off-path byte-identical to main).
     */
    prepareMotionBlur(
        openTime: number,
        closeTime: number,
        motionSteps: number,
        frameTimeNormalized = 0.5,
        frameTime?: number,
        frameDuration?: number,
        sampleSourceTime?: (u: number) => number,
    ): boolean {
        validateMotionSteps(motionSteps);
        if (!Number.isFinite(openTime) || !Number.isFinite(closeTime)) {
            this.clearMotionBlur();
            return false;
        }
        const stepTimes = sampleSourceTime
            ? Array.from({ length: motionSteps }, (_, s) => sampleSourceTime(s / (motionSteps - 1)))
            : sampleShutterStepTimes(openTime, closeTime, motionSteps);
        const hasTimeSpan = stepTimes.some((t) => Math.abs(t - stepTimes[0]!) >= 1e-9);
        if (!hasTimeSpan) {
            this.clearMotionBlur();
            return false;
        }
        const meshes = this.sourceMeshes ?? this.lcMeshes;
        const hasAnim = Boolean(this.animData && meshes.length > 0);
        const hasDeform = Boolean(this.deformationStage || this.vertexPoses.size > 0);
        if (!hasAnim && !hasDeform) {
            this.clearMotionBlur();
            return false;
        }
        const effectiveFrameTime = frameTime ?? (openTime + (closeTime - openTime) * frameTimeNormalized);
        const effectiveFrameDuration = frameDuration ?? (closeTime - openTime);
        const stepSig = sampleSourceTime ? stepTimes.map((t) => t.toFixed(6)).join(",") : `${openTime.toFixed(6)}|${closeTime.toFixed(6)}`;
        const key = `${stepSig}|${motionSteps}|${frameTimeNormalized.toFixed(4)}|${effectiveFrameTime.toFixed(6)}|${effectiveFrameDuration.toFixed(6)}|${this.updateVersion}`;
        if (this.motionBlurActive && this.lastMotionKey === key) return true;

        const frameKeyIdx = Math.min(motionSteps - 1, Math.max(0, Math.round(frameTimeNormalized * (motionSteps - 1))));
        const anim = this.animData;
        const wrapTime = (t: number): number => {
            if (!anim || anim.duration <= 0) return t;
            const end = anim.start + anim.duration;
            if (!this.loopAnimations || (t >= anim.start && t <= end)) {
                return Math.min(Math.max(t, anim.start), end);
            }
            const rel = ((t - anim.start) % anim.duration + anim.duration) % anim.duration;
            return anim.start + rel;
        };
        const globalsByStep: float4x4[][] = stepTimes.map((t) => (anim ? evaluateGlobals(anim, wrapTime(t)) : []));

        const identity = float4x4.identity();
        const instanceCount = meshes.length;
        const motionKind = new Uint32Array(instanceCount); // 0 = static, 1 = rigid TRS, 2 = deform verts
        const rigidTrsSteps: (DecomposedTRS[] | null)[] = new Array(instanceCount).fill(null);
        const deformStepVerts: (StaticVertex[][] | null)[] = new Array(instanceCount).fill(null);
        const frameMats: float4x4[] = [];
        let anyMoving = false;
        let totalTris = 0;

        for (let meshID = 0; meshID < instanceCount; meshID++) {
            const mesh = meshes[meshID]!;
            totalTris += (mesh.indices.length / 3) | 0;
            const isDeforming = Boolean(
                mesh.skin || mesh.morph || mesh.vertexCache || mesh.polytubeCache || this.vertexPoses.has(meshID) || this.deformationStage,
            );
            if (!isDeforming) {
                const stepMats = stepTimes.map((_, s) => {
                    const g = globalsByStep[s]!;
                    return mesh.nodeID !== undefined && g[mesh.nodeID] ? g[mesh.nodeID]! : (mesh.transform ?? identity);
                });
                const fMat = stepMats[frameKeyIdx]!;
                frameMats.push(fMat);
                const d0 = stepMats[0]!.data;
                let moved = false;
                for (let s = 1; s < motionSteps && !moved; s++) {
                    const ds = stepMats[s]!.data;
                    for (let k = 0; k < 16; k++) {
                        if (Math.abs(ds[k]! - d0[k]!) > 1e-7) {
                            moved = true;
                            break;
                        }
                    }
                }
                if (moved) {
                    motionKind[meshID] = 1;
                    rigidTrsSteps[meshID] = stepMats.map((m) => decomposeRowMajorMatrixTRS(m.data));
                    anyMoving = true;
                }
            } else {
                frameMats.push(identity);
                const pose = this.vertexPoses.get(meshID);
                const lerpVertexPair = (pv: StaticVertex, cv: StaticVertex, alpha: number): StaticVertex => {
                    const nx = pv.normal.x + (cv.normal.x - pv.normal.x) * alpha;
                    const ny = pv.normal.y + (cv.normal.y - pv.normal.y) * alpha;
                    const nz = pv.normal.z + (cv.normal.z - pv.normal.z) * alpha;
                    const nLen = Math.hypot(nx, ny, nz) || 1;
                    const nnx = nx / nLen, nny = ny / nLen, nnz = nz / nLen;
                    const tx = pv.tangent.x + (cv.tangent.x - pv.tangent.x) * alpha;
                    const ty = pv.tangent.y + (cv.tangent.y - pv.tangent.y) * alpha;
                    const tz = pv.tangent.z + (cv.tangent.z - pv.tangent.z) * alpha;
                    const dotTN = tx * nnx + ty * nny + tz * nnz;
                    const ox = tx - nnx * dotTN, oy = ty - nny * dotTN, oz = tz - nnz * dotTN;
                    const tLen = Math.hypot(ox, oy, oz);
                    const tangent = tLen > 1e-6
                        ? new float4(ox / tLen, oy / tLen, oz / tLen, cv.tangent.w)
                        : cv.tangent;
                    return {
                        ...cv,
                        position: new float3(
                            pv.position.x + (cv.position.x - pv.position.x) * alpha,
                            pv.position.y + (cv.position.y - pv.position.y) * alpha,
                            pv.position.z + (cv.position.z - pv.position.z) * alpha,
                        ),
                        normal: new float3(nnx, nny, nnz),
                        tangent,
                    };
                };
                const perStep: StaticVertex[][] = stepTimes.map((t, s) => {
                    // B4: previous/current poses are one frame apart, so alpha(t) = 1 + (t - frameTime)/frameDuration
                    // guarantees alpha(frameTime) === 1 (exact current pose at frameKeyIdx) and scales blur with shutterTime.
                    const alpha = Math.abs(effectiveFrameDuration) > 1e-12
                        ? 1 + (t - effectiveFrameTime) / effectiveFrameDuration
                        : 1;
                    if (pose) {
                        return pose.current.map((curV, vi) => {
                            const prevP = pose.previous[vi]!.position;
                            return {
                                ...curV,
                                position: new float3(
                                    prevP.x + (curV.position.x - prevP.x) * alpha,
                                    prevP.y + (curV.position.y - prevP.y) * alpha,
                                    prevP.z + (curV.position.z - prevP.z) * alpha,
                                ),
                            };
                        });
                    }
                    const g = globalsByStep[s]!;
                    const wt = wrapTime(t);
                    const base = mesh.vertexCache
                        ? sampleVertexCache(mesh.vertexCache, wt, false, mesh.vertices, this.loopAnimations)
                        : mesh.morph && anim
                          ? applyMorph(mesh.vertices, mesh.morph, sampleMorphWeights(mesh.morph, anim.weightTracks, wt))
                          : mesh.vertices;
                    const skinned = mesh.skin ? skinVertices(base, mesh.skin, computeSkinMatrices(mesh.skin, g)) : null;
                    const nodeMat = mesh.nodeID !== undefined && g[mesh.nodeID] ? g[mesh.nodeID]! : (mesh.transform ?? identity);
                    const worldVerts = skinned ?? worldVerticesOf(base, nodeMat);
                    if (this.deformationStage) {
                        const prevDef = worldVerts.map((v) => deformVertex(this.deformationStage!.previous, v));
                        const curDef = worldVerts.map((v) => deformVertex(this.deformationStage!.current, v));
                        return curDef.map((cv, vi) => lerpVertexPair(prevDef[vi]!, cv, alpha));
                    }
                    return worldVerts;
                });
                let moved = false;
                const v0s = perStep[0]!;
                for (let s = 1; s < motionSteps && !moved; s++) {
                    const vs = perStep[s]!;
                    for (let vi = 0; vi < v0s.length; vi++) {
                        const a = v0s[vi]!.position;
                        const b = vs[vi]!.position;
                        if (Math.abs(a.x - b.x) > 1e-7 || Math.abs(a.y - b.y) > 1e-7 || Math.abs(a.z - b.z) > 1e-7) {
                            moved = true;
                            break;
                        }
                    }
                }
                if (moved) {
                    motionKind[meshID] = 2;
                    deformStepVerts[meshID] = perStep;
                    anyMoving = true;
                }
            }
        }

        if (!anyMoving) {
            this.clearMotionBlur();
            return false;
        }

        const bvhTris: BvhTriangle[] = [];
        const triMin = new Float32Array(totalTris * 3);
        const triMax = new Float32Array(totalTris * 3);
        let triCursor = 0;

        for (let meshID = 0; meshID < instanceCount; meshID++) {
            const mesh = meshes[meshID]!;
            const idx = mesh.indices;
            const kind = motionKind[meshID]!;
            const fMat = frameMats[meshID]!;
            const flip = windingFlipFlag(fMat);
            const trsSteps = rigidTrsSteps[meshID];
            const defSteps = deformStepVerts[meshID];
            const frameVerts = defSteps ? defSteps[frameKeyIdx]! : mesh.vertices;

            for (let t = 0; t < idx.length; t += 3) {
                const i0 = idx[t]!, i1 = idx[t + 1]!, i2 = idx[t + 2]!;
                const fv0 = defSteps ? frameVerts[i0]!.position : transformPoint(fMat, mesh.vertices[i0]!.position);
                const fv1 = defSteps ? frameVerts[i1]!.position : transformPoint(fMat, mesh.vertices[i1]!.position);
                const fv2 = defSteps ? frameVerts[i2]!.position : transformPoint(fMat, mesh.vertices[i2]!.position);
                bvhTris.push({
                    v0: fv0,
                    v1: fv1,
                    v2: fv2,
                    instanceIndex: meshID,
                    primitiveIndex: t / 3,
                    flags: flip,
                });

                const o = triCursor * 3;
                if (kind === 1 && trsSteps) {
                    const lv0 = mesh.vertices[i0]!.position;
                    const lv1 = mesh.vertices[i1]!.position;
                    const lv2 = mesh.vertices[i2]!.position;
                    const b = computeSweptRigidBounds(
                        [[lv0.x, lv0.y, lv0.z], [lv1.x, lv1.y, lv1.z], [lv2.x, lv2.y, lv2.z]],
                        trsSteps,
                    );
                    triMin[o] = b.min[0]; triMin[o + 1] = b.min[1]; triMin[o + 2] = b.min[2];
                    triMax[o] = b.max[0]; triMax[o + 1] = b.max[1]; triMax[o + 2] = b.max[2];
                } else if (kind === 2 && defSteps) {
                    let minX = Infinity, minY = Infinity, minZ = Infinity;
                    let maxX = -Infinity, maxY = -Infinity, maxZ = -Infinity;
                    for (let s = 0; s < motionSteps; s++) {
                        const sv = defSteps[s]!;
                        for (const vi of [i0, i1, i2]) {
                            const p = sv[vi]!.position;
                            if (p.x < minX) minX = p.x; if (p.x > maxX) maxX = p.x;
                            if (p.y < minY) minY = p.y; if (p.y > maxY) maxY = p.y;
                            if (p.z < minZ) minZ = p.z; if (p.z > maxZ) maxZ = p.z;
                        }
                    }
                    triMin[o] = minX; triMin[o + 1] = minY; triMin[o + 2] = minZ;
                    triMax[o] = maxX; triMax[o + 1] = maxY; triMax[o + 2] = maxZ;
                } else {
                    triMin[o] = Math.min(fv0.x, fv1.x, fv2.x);
                    triMin[o + 1] = Math.min(fv0.y, fv1.y, fv2.y);
                    triMin[o + 2] = Math.min(fv0.z, fv1.z, fv2.z);
                    triMax[o] = Math.max(fv0.x, fv1.x, fv2.x);
                    triMax[o + 1] = Math.max(fv0.y, fv1.y, fv2.y);
                    triMax[o + 2] = Math.max(fv0.z, fv1.z, fv2.z);
                }
                triCursor++;
            }
        }

        const bvh = buildMotionBvh(bvhTris, triMin, triMax);

        const headerFloat4s = instanceCount;
        let payloadFloat4s = 0;
        const instDataOffset = new Uint32Array(instanceCount);
        const instTriOrVertCount = new Uint32Array(instanceCount);
        for (let meshID = 0; meshID < instanceCount; meshID++) {
            const kind = motionKind[meshID]!;
            if (kind === 1) {
                instDataOffset[meshID] = payloadFloat4s;
                // B2: Cycles DecomposedTransform = 4 float4s per step (quat + 3x3 scale/shear + translation).
                payloadFloat4s += motionSteps * 4;
            } else if (kind === 2) {
                instDataOffset[meshID] = payloadFloat4s;
                const vCount = meshes[meshID]!.vertices.length;
                instTriOrVertCount[meshID] = vCount;
                // B3: 10 floats/vertex/step = pos.xyz (3) + normal.xyz (3) + tangent.xyzw (4).
                payloadFloat4s += Math.ceil((vCount * motionSteps * 10) / 4);
            }
        }

        const emissivePairs: number[] = [];
        for (let meshID = 0; meshID < instanceCount; meshID++) {
            const mesh = meshes[meshID]!;
            if (this.materialDescs[mesh.materialID]?.header?.emissive !== true) continue;
            const nTri = (mesh.indices.length / 3) | 0;
            for (let prim = 0; prim < nTri; prim++) {
                emissivePairs.push(meshID, prim);
            }
        }
        const emissiveMapFloat4s = Math.ceil(emissivePairs.length / 4);

        const curveExtra = this.curveBvhBytes ?? new Float32Array(0);
        const baseFloats = bvh.nodes.length + bvh.tris.length + curveExtra.length;
        const motionInstanceOffsetFloat4 = baseFloats / 4;
        const payloadStartFloat4 = motionInstanceOffsetFloat4 + headerFloat4s;
        const emissiveStartFloat4 = payloadStartFloat4 + payloadFloat4s;
        const totalMotionFloat4s = headerFloat4s + payloadFloat4s + emissiveMapFloat4s;
        const totalFloats = baseFloats + totalMotionFloat4s * 4;

        const bvhMerged = new Float32Array(totalFloats);
        const bvhMergedU32 = new Uint32Array(bvhMerged.buffer);
        bvhMerged.set(bvh.nodes, 0);
        bvhMerged.set(bvh.tris, bvh.nodes.length);
        if (curveExtra.length > 0) {
            bvhMerged.set(curveExtra, bvh.nodes.length + bvh.tris.length);
            const nodeWords = this.curvePrimOffset - this.curveBvhOffset;
            this.curveBvhOffset = (bvh.nodes.length + bvh.tris.length) / 4;
            this.curvePrimOffset = this.curveBvhOffset + nodeWords;
        }

        for (let meshID = 0; meshID < instanceCount; meshID++) {
            const kind = motionKind[meshID]!;
            const hBase = (motionInstanceOffsetFloat4 + meshID) * 4;
            bvhMergedU32[hBase + 0] = kind;
            bvhMergedU32[hBase + 1] = kind !== 0 ? payloadStartFloat4 + instDataOffset[meshID]! : 0;
            bvhMergedU32[hBase + 2] = instTriOrVertCount[meshID]!;
            bvhMergedU32[hBase + 3] = windingFlipFlag(frameMats[meshID]!);

            if (kind === 1 && rigidTrsSteps[meshID]) {
                let f = (payloadStartFloat4 + instDataOffset[meshID]!) * 4;
                for (const trs of rigidTrsSteps[meshID]!) {
                    const sm = trs.scaleMatrix ?? [
                        trs.scale[0], 0, 0,
                        0, trs.scale[1], 0,
                        0, 0, trs.scale[2],
                    ];
                    bvhMerged[f++] = trs.rotation[0];
                    bvhMerged[f++] = trs.rotation[1];
                    bvhMerged[f++] = trs.rotation[2];
                    bvhMerged[f++] = trs.rotation[3];
                    bvhMerged[f++] = sm[0];
                    bvhMerged[f++] = sm[1];
                    bvhMerged[f++] = sm[2];
                    bvhMerged[f++] = trs.translation[0];
                    bvhMerged[f++] = sm[3];
                    bvhMerged[f++] = sm[4];
                    bvhMerged[f++] = sm[5];
                    bvhMerged[f++] = trs.translation[1];
                    bvhMerged[f++] = sm[6];
                    bvhMerged[f++] = sm[7];
                    bvhMerged[f++] = sm[8];
                    bvhMerged[f++] = trs.translation[2];
                }
            } else if (kind === 2 && deformStepVerts[meshID]) {
                let f = (payloadStartFloat4 + instDataOffset[meshID]!) * 4;
                for (let s = 0; s < motionSteps; s++) {
                    for (const v of deformStepVerts[meshID]![s]!) {
                        bvhMerged[f++] = v.position.x;
                        bvhMerged[f++] = v.position.y;
                        bvhMerged[f++] = v.position.z;
                        bvhMerged[f++] = v.normal.x;
                        bvhMerged[f++] = v.normal.y;
                        bvhMerged[f++] = v.normal.z;
                        bvhMerged[f++] = v.tangent.x;
                        bvhMerged[f++] = v.tangent.y;
                        bvhMerged[f++] = v.tangent.z;
                        bvhMerged[f++] = v.tangent.w;
                    }
                }
            }
        }

        for (let i = 0; i < emissivePairs.length; i++) {
            bvhMergedU32[emissiveStartFloat4 * 4 + i] = emissivePairs[i]!;
        }

        const neededBytes = bvhMerged.byteLength;
        if (neededBytes > this.bvhCapacityBytes || !this.buffers["bvhNodes"]) {
            // Do not call destroy() synchronously: an earlier command encoder in the same submit may still reference it.
            this.bvhCapacityBytes = Math.max(neededBytes, 64);
            this.buffers["bvhNodes"] = new Buffer(this.device, {
                size: this.bvhCapacityBytes,
                structSize: 16,
                bindFlags: ResourceBindFlags.ShaderResource,
                memoryType: MemoryType.DeviceLocal,
                name: "Scene::bvhNodes",
            });
        }
        this.buffers["bvhNodes"]!.setBlob(bvhMerged);
        this.bvhTrisOffset = bvh.nodes.length / 4;
        this.uploadedBvh = bvh;
        this.motionBlurActive = true;
        this.motionSteps = motionSteps;
        this.motionInstanceOffset = motionInstanceOffsetFloat4;
        this.motionEmissiveOffset = emissiveStartFloat4;
        this.motionFrameTimeNormalized = frameTimeNormalized;
        this.motionBufferBytes = totalMotionFloat4s * 16;
        this.lastMotionKey = key;
        return true;
    }

    /**
     * Deformation stage for one posed mesh: when the current or the previous deformation moves any of its vertices, writes
     * the deformed world-space vertices and previous positions and returns the current ones; otherwise returns null
     * (the engine path poses the mesh) after restoring the object-space vertices of a static mesh that was deformed.
     */
    private deformMesh(meshID: number, mesh: SceneMeshDesc, vbOffset: number, base: StaticVertex[], skinned: StaticVertex[] | null, baseMatrix: float4x4): StaticVertex[] | null {
        const pose = this.vertexPoses.get(meshID);
        if (pose) {
            this.buffers["prevVertices"]!.setBlob(packPrevVertices(pose.previous), vbOffset * 16);
            this.buffers["vertices"]!.setBlob(packStaticVertices(pose.current), vbOffset * 48);
            return pose.current;
        }
        const stage = this.deformationStage;
        if (!stage && !this.deformedMeshes[meshID] && !this.selfAnimatedMeshes[meshID]) return null;
        const baseWorld = skinned ?? worldVerticesOf(base, baseMatrix);
        // Previous base pose: static meshes have none of their own, so their motion comes from the two deformations alone.
        const selfAnimated = this.selfAnimatedMeshes[meshID] === true;
        const previousBase = selfAnimated ? (this.lastBaseWorldVerts.get(meshID) ?? baseWorld) : baseWorld;
        if (selfAnimated) this.lastBaseWorldVerts.set(meshID, baseWorld);
        const moved = stage !== null && (deformationMovesAny(stage.current, baseWorld) || deformationMovesAny(stage.previous, previousBase));
        const selfPosed = mesh.skin || mesh.morph || mesh.vertexCache || mesh.polytubeCache;
        if (!moved) {
            if (this.deformedMeshes[meshID] && !selfPosed) this.buffers["vertices"]!.setBlob(packStaticVertices(base), vbOffset * 48);
            return null;
        }
        // Keep the engine's rolling previous pose in step, for the frames after the stage leaves the mesh.
        if (skinned) this.rollPrevVertices(meshID, vbOffset, skinned);
        else if (selfPosed) this.rollPrevVertices(meshID, vbOffset, base);
        const current = baseWorld.map((v) => deformVertex(stage.current, v));
        const previous = previousBase.map((v) => ({ position: deformedPosition(stage.previous, v.position) }));
        this.buffers["prevVertices"]!.setBlob(packPrevVertices(previous), vbOffset * 16);
        this.buffers["vertices"]!.setBlob(packStaticVertices(current), vbOffset * 48);
        return current;
    }

    /** Uploads last frame's deformed positions to prevVertices, then remembers
     *  the current ones for the next frame (first frame keeps the bind pose). */
    private rollPrevVertices(meshID: number, vbOffset: number, deformed: StaticVertex[]): void {
        const prevBuf = this.buffers["prevVertices"];
        if (!prevBuf) return;
        const pending = this.pendingPrevVerts.get(meshID);
        if (pending) prevBuf.setBlob(pending, vbOffset * 16);
        this.pendingPrevVerts.set(meshID, packPrevVertices(deformed));
    }

    /**
     * Mirrors Animatable::updateFromAnimation for the camera and analytic lights:
     * re-poses each from its bound node's current global matrix. glTF cameras and
     * lights look down local -Z with local +Y up; point-light position is the node
     * origin. Area lights (Rect/Disc/Sphere) ride the full node transform.
     */
    private updateAnimatedCameraAndLights(globals: float4x4[], sampleTime: number): void {
        const ZERO = new float3(0, 0, 0);
        const FWD = new float3(0, 0, -1);
        const UP = new float3(0, 1, 0);
        const animatedCamera = this.cameraList[this.animatedCameraIndex];
        if (this.cameraNodeID !== undefined && globals[this.cameraNodeID] && animatedCamera?.animated !== false) {
            // Camera::updateFromAnimation takes the raw (unnormalized) up/-forward columns, in float32: with a
            // node scale of 0.01 the rounding of target = pos + fwd visibly turns the view, as natively.
            const g = globals[this.cameraNodeID]!;
            const f = Math.fround;
            const f3 = (v: float3) => new float3(f(v.x), f(v.y), f(v.z));
            const pos = f3(transformPoint(g, ZERO));
            const fwd = f3(transformVector(g, FWD));
            const camera = animatedCamera!;
            camera.setPosition(pos);
            camera.setTarget(new float3(f(pos.x + fwd.x), f(pos.y + fwd.y), f(pos.z + fwd.z)));
            camera.setUpVector(f3(transformVector(g, UP)));
        }
        // KHR_animation_pointer camera property tracks (yfov, aspectRatio, znear/zfar, ortho xmag/ymag).
        for (const cam of this.cameraList) {
            if (!cam.propertyAnimation || cam.animated === false) continue;
            const sampled = sampleCameraProperties(cam.propertyAnimation, sampleTime);
            if (sampled.depthRange) cam.setDepthRange(sampled.depthRange[0], sampled.depthRange[1]);
            if (sampled.orthographic) {
                cam.setOrthographic(sampled.orthographic.xmag, sampled.orthographic.ymag);
            } else {
                if (sampled.yfov !== undefined) cam.setFocalLength(fovYToFocalLength(sampled.yfov, cam.getFrameHeight()));
                if (sampled.aspectRatio !== undefined) cam.setAspectRatio(sampled.aspectRatio);
            }
        }
        let lightsDirty = false;
        for (const light of this.analyticLights) {
            if ((light as SceneLight).animated === false) continue;
            if (light.propertyAnimation) {
                // KHR_animation_pointer tracks: color/intensity/cone at the same (looped) time as the node transforms.
                const sampled = sampleLightProperties(light.propertyAnimation, sampleTime);
                light.intensity = sampled.intensity;
                if (sampled.openingAngle !== undefined) light.openingAngle = sampled.openingAngle;
                if (sampled.penumbraAngle !== undefined) light.penumbraAngle = sampled.penumbraAngle;
                lightsDirty = true;
            }
            if (light.nodeID === undefined || !globals[light.nodeID]) continue;
            const g = globals[light.nodeID]!;
            const isArea = light.type === LightType.Rect || light.type === LightType.Disc || light.type === LightType.Sphere;
            if (isArea) {
                light.transMat = g;
            } else {
                light.posW = transformPoint(g, ZERO);
                light.dirW = normalize3(transformVector(g, FWD));
            }
            lightsDirty = true;
        }
        if (lightsDirty) this.updateLights();
        // KHR_animation_pointer material property tracks (baseColorFactor, metallic, roughness, emissive, alphaCutoff, ior, transmission).
        if (this.hasAnimatedMaterials && this.buffers["materialData"]) {
            for (let i = 0; i < this.materialDescs.length; i++) {
                const m = this.materialDescs[i]!;
                if (!m.propertyAnimation) continue;
                const sampled = sampleMaterialProperties(m.propertyAnimation, sampleTime);
                m.basic.baseColor = sampled.baseColor;
                if (m.basic.specular) {
                    m.basic.specular = new float4(m.basic.specular.x, sampled.roughness, sampled.metallic, m.basic.specular.w);
                } else {
                    m.basic.specular = new float4(0, sampled.roughness, sampled.metallic, 0);
                }
                m.basic.emissive = sampled.emissive;
                m.basic.emissiveFactor = sampled.emissiveFactor;
                if (m.basic.transmission) {
                    m.basic.transmission = new float3(sampled.baseColor.x, sampled.baseColor.y, sampled.baseColor.z);
                }
                if (sampled.specularTransmission !== undefined) {
                    m.basic.specularTransmission = sampled.specularTransmission;
                }
                m.header = m.propertyAnimation.unlit
                    ? {
                          ...m.header,
                          alphaThreshold: sampled.alphaThreshold,
                          emissive: false,
                      }
                    : {
                          ...m.header,
                          alphaThreshold: sampled.alphaThreshold,
                          ior: sampled.ior,
                          emissive: sampled.isEmissive,
                      };
                this.updateMaterial(i);
            }
        }
    }

    /** Per-emissive-triangle flux in LightCollection order (for power sampling). */
    getEmissiveFluxes(): Float32Array {
        return this.emissiveFluxes;
    }

    /** Emissive triangles as LightBVH builder inputs (LightCollection order). */
    getEmissiveTriangles(): EmissiveTriangleInput[] {
        return this.emissiveTriangles;
    }

    getEnvMap(): EnvMap | null {
        return this.mEnvMap;
    }
    /** Python `scene.envMap` (Scene::getEnvMap/setEnvMap). */
    get envMap(): EnvMap | null {
        return this.mEnvMap;
    }
    set envMap(envMap: EnvMap | null) {
        this.setEnvMap(envMap);
    }

    /** Mirrors Scene::hasGeometryType(Curve). */
    get hasCurves(): boolean {
        return this.curveDescs.length > 0;
    }

    /** Mirrors Scene::getMaterialCountByType. */
    getMaterialCountByType(type: MaterialType): number {
        return this.materialDescs.filter((m) => (m.merl ? MaterialType.MERL : m.rgl ? MaterialType.RGL : m.merlMix ? MaterialType.MERLMix : (m.header?.materialType ?? MaterialType.Standard)) === type).length;
    }

    /** Mirrors Scene::hasGeometryType. */
    hasGeometryType(type: GeometryType): boolean {
        switch (type) {
            case GeometryType.TriangleMesh:
                return this.triangleTotal > 0;
            case GeometryType.DisplacedTriangleMesh:
                return this.hasDisplaced;
            case GeometryType.Curve:
                return this.curveDescs.length > 0;
            case GeometryType.SDFGrid:
                return this.sdfGrids.length > 0;
            case GeometryType.Custom:
                return this.customPrimitives.length > 0;
            default:
                return false;
        }
    }

    // ---- Custom primitives (Scene::addCustomPrimitive and friends) ----
    //
    // Like native, these are user IDs plus AABBs for passes that bring their
    // own intersection code; they never enter the triangle BVH, so the shipped
    // passes (which have no intersection shader for them) pass straight through.

    private customPrimitives: { userID: number; aabb: { min: [number, number, number]; max: [number, number, number] } }[] = [];

    /** Mirrors Scene::getCustomPrimitiveCount. */
    getCustomPrimitiveCount(): number {
        return this.customPrimitives.length;
    }

    /** Mirrors Scene::getCustomPrimitive: each primitive has exactly one AABB, at its own index. */
    getCustomPrimitive(index: number): { userID: number; aabbOffset: number } {
        const p = this.customPrimitives[index];
        if (!p) throw new RuntimeError(`Scene.getCustomPrimitive: 'index' (${index}) is out of range`);
        return { userID: p.userID, aabbOffset: index };
    }

    /** Mirrors Scene::getCustomPrimitiveAABB. */
    getCustomPrimitiveAABB(index: number): { min: [number, number, number]; max: [number, number, number] } {
        const p = this.customPrimitives[index];
        if (!p) throw new RuntimeError(`Scene.getCustomPrimitiveAABB: 'index' (${index}) is out of range`);
        return { min: [...p.aabb.min], max: [...p.aabb.max] };
    }

    /** Mirrors Scene::addCustomPrimitive; returns the new primitive's index. */
    addCustomPrimitive(userID: number, aabb: { min: [number, number, number]; max: [number, number, number] }): number {
        this.customPrimitives.push({ userID, aabb: { min: [...aabb.min], max: [...aabb.max] } });
        return this.customPrimitives.length - 1;
    }

    /** Mirrors Scene::removeCustomPrimitives (half-open [first, last)). */
    removeCustomPrimitives(first: number, last: number): void {
        if (!(first >= 0 && first <= last && last <= this.customPrimitives.length)) {
            throw new RuntimeError(`Scene.removeCustomPrimitives: invalid range [${first}, ${last})`);
        }
        this.customPrimitives.splice(first, last - first);
    }

    /** Mirrors Scene::updateCustomPrimitive. */
    updateCustomPrimitive(index: number, aabb: { min: [number, number, number]; max: [number, number, number] }): void {
        const p = this.customPrimitives[index];
        if (!p) throw new RuntimeError(`Scene.updateCustomPrimitive: 'index' (${index}) is out of range`);
        p.aabb = { min: [...aabb.min], max: [...aabb.max] };
    }

    /**
     * Mirrors Scene::RenderSettings (python `scene.renderSettings.useEnvLight = False`,
     * Mogwai "Render Settings"): master switches ANDed with resource presence below.
     * The RenderGraph recompiles passes when these change (native RenderSettingsChanged).
     */
    private _renderSettings = { useEnvLight: true, useAnalyticLights: true, useEmissiveLights: true, useGridVolumes: true, diffuseAlbedoMultiplier: 1 };
    get renderSettings(): { useEnvLight: boolean; useAnalyticLights: boolean; useEmissiveLights: boolean; useGridVolumes: boolean; diffuseAlbedoMultiplier: number } {
        return this._renderSettings;
    }
    /** Mirrors Scene::setRenderSettings (python `scene.renderSettings = SceneRenderSettings(...)`). */
    set renderSettings(v: Partial<{ useEnvLight: boolean; useAnalyticLights: boolean; useEmissiveLights: boolean; useGridVolumes: boolean; diffuseAlbedoMultiplier: number }>) {
        const r = this._renderSettings;
        for (const k of Object.keys(r) as (keyof typeof r)[]) {
            const x = (v as Record<string, unknown>)[k];
            if (x !== undefined) (r as Record<string, unknown>)[k] = k === "diffuseAlbedoMultiplier" ? Number(x) : Boolean(x);
        }
    }
    setRenderSettings(v: Partial<Scene["renderSettings"]>): void {
        this.renderSettings = v;
        this.bumpUpdates();
    }

    /**
     * Counts scene changes other than camera ones (native IScene::UpdateFlags besides
     * CameraPropertiesChanged): animation steps, light/material/env map/render-settings edits,
     * grid playback and SDF edits. Passes compare it across frames, as they test getUpdates().
     */
    updateVersion = 0;
    private lastAnimateTime = NaN;
    private lastAnimateKey = "";
    private hasDynamicGeometry: boolean | undefined;

    private dynamicMeshes: boolean[] | null = null;
    /** Static meshes' world matrices and LightCollection inputs, cached by the first animate(). */
    private staticWorldMats: float4x4[] | null = null;
    private staticLcInputs: SceneMeshDesc[] | null = null;
    /** Animated scenes' BVH halves: static geometry (built once) and dynamic geometry (refit per frame). */
    private staticBvh: import("./SoftwareRT/Bvh.js").BvhBuildResult | null = null;
    private dynamicBvh: import("./SoftwareRT/Bvh.js").BvhBuildResult | null = null;
    /** Flat refit input: dynamic meshes' world positions and each dynamic triangle's vertices in it. */
    private dynamicVerts: Float64Array | null = null;
    private dynamicTriVerts: Uint32Array | null = null;
    private dynamicVertBase = new Map<number, number>();

    /** Per mesh: whether it deforms or rides an animated node (else animate() leaves it as built). */
    private computeDynamicMeshes(): boolean[] {
        const anim = this.animData!;
        return Scene.meshDynamics(this.sourceMeshes!, anim.nodes, anim.channels, anim.weightTracks ?? []);
    }

    /**
     * Whether animate() must pose the scene. Morph and skinned meshes need it even without clips: their vertices hold
     * the undeformed mesh, and animate() applies the base weights and the bind pose (native skins at scene init).
     */
    private static hasAnimationOf(meshes: SceneMeshDesc[], nodes: SceneNode[], animations: AnimationChannel[], weightTracks: WeightTrack[], curves: SceneCurveDesc[]): boolean {
        return ((animations.length > 0 || weightTracks.length > 0 || meshes.some((m) => m.morph || m.skin)) && nodes.length > 0) || meshes.some((m) => m.vertexCache || m.polytubeCache) || curves.some((c) => c.vertexCache);
    }

    /** Per mesh: whether animate() poses it per frame (skinned, morphed, cached, or under an animated node). */
    private static meshDynamics(meshes: SceneMeshDesc[], nodes: SceneNode[], animations: AnimationChannel[], weightTracks: WeightTrack[]): boolean[] {
        const animated = new Set(animations.map((c) => c.nodeID));
        for (const w of weightTracks) animated.add(w.nodeID);
        const underAnimated = (n: number | undefined) => {
            for (; n !== undefined && n >= 0; n = nodes[n]?.parent) if (animated.has(n)) return true;
            return false;
        };
        return meshes.map((m) => !!(m.skin || m.morph || m.vertexCache || m.polytubeCache || underAnimated(m.nodeID)));
    }

    /** meshDynamics for a scene with dynamic geometry (animate() rebuilds its BVH), else null. */
    private static dynamicMeshesOf(meshes: SceneMeshDesc[], nodes: SceneNode[], animations: AnimationChannel[], weightTracks: WeightTrack[], curves: SceneCurveDesc[]): boolean[] | null {
        if (!Scene.hasAnimationOf(meshes, nodes, animations, weightTracks, curves)) return null;
        const dynamic = Scene.meshDynamics(meshes, nodes, animations, weightTracks);
        return dynamic.some((d) => d) || curves.some((c) => c.vertexCache) ? dynamic : null;
    }
    private prevAnimateKey = "";

    /** Forces the next animate() to re-pose the scene (animation data or enabled state changed). */
    invalidateAnimation(): void {
        this.lastAnimateKey = this.prevAnimateKey = "";
    }
    private bumpUpdates(): void {
        this.updateVersion++;
    }

    /**
     * Snapshot key for change detection (native compares mRenderSettings != mPrevRenderSettings); the SDF grid
     * config is in it too, since it changes the scene defines as well (UpdateFlags::SDFGridConfigChanged).
     */
    getRenderSettingsKey(): string {
        // Graph producers of analytic distributions must see the same active
        // ordering and revision as the scene's GPU light buffer.
        if (this.lightsDirty) this.updateLights();
        const r = this.renderSettings;
        const c = this.sdfGridConfig;
        // useEnvLight: an env map set or cleared at runtime (UpdateFlags::EnvMapChanged) changes the passes' defines;
        // the scene defines' own key covers UpdateFlags::RecompileNeeded (any scene define that changed).
        return `${+r.useEnvLight}${+r.useAnalyticLights}${+r.useEmissiveLights}${+r.useGridVolumes}|${r.diffuseAlbedoMultiplier}|${c.intersectionMethod}${c.gradientEvaluationMethod}${c.solverMaxIterations}${+c.optimizeVisibilityRays}|${+this.useEnvLight}${+this.useAnalyticLights}${+this.useEmissiveLights}|${this.getSceneDefines().key()}`;
    }

    /** Mirrors Scene::SDFGridConfig (native defaults for every grid type); the UI edits it, the defines follow. */
    readonly sdfGridConfig = {
        intersectionMethod: SDFGridIntersectionMethod.VoxelSphereTracing,
        gradientEvaluationMethod: SDFGridGradientEvaluationMethod.NumericDiscontinuous,
        solverMaxIterations: 256,
        optimizeVisibilityRays: true,
    };

    /** Mirrors SDFGridConfig::implementation (all grids in a scene share one type). */
    getSDFGridImplementation(): "None" | "NormalizedDenseGrid" | "SparseVoxelSet" | "SparseBrickSet" | "SparseVoxelOctree" {
        const grid = this.sdfGrids[0]?.grid;
        if (!grid) return "None";
        return grid instanceof SDFSBS ? "SparseBrickSet" : grid instanceof SDFSVS ? "SparseVoxelSet" : grid instanceof SDFSVO ? "SparseVoxelOctree" : "NormalizedDenseGrid";
    }

    /** Mirrors Scene::getSDFGridIntersectionMethod etc. */
    getSDFGridIntersectionMethod(): SDFGridIntersectionMethod {
        return this.sdfGridConfig.intersectionMethod;
    }
    getSDFGridGradientEvaluationMethod(): SDFGridGradientEvaluationMethod {
        return this.sdfGridConfig.gradientEvaluationMethod;
    }

    /** Mirrors Scene::useAnalyticLights(). */
    get useAnalyticLights(): boolean {
        return this.renderSettings.useAnalyticLights && this.lightCount > 0;
    }

    /** Mirrors Scene::useGridVolumes(). */
    get useGridVolumes(): boolean {
        return this.renderSettings.useGridVolumes && this.gridCount > 0;
    }

    /** Mirrors Scene::useEmissiveLights(). v1 checks material flags; the
     *  LightCollection active-triangle count refines this when NEE lands. */
    get useEmissiveLights(): boolean {
        return this.renderSettings.useEmissiveLights && this.hasEmissiveMaterials;
    }

    /** Mirrors Scene::useEnvBackground(). */
    get useEnvBackground(): boolean {
        return this.mEnvMap !== null;
    }

    /** Mirrors Scene::useEnvLight(). */
    get useEnvLight(): boolean {
        return this.renderSettings.useEnvLight && this.mEnvMap !== null && this.mEnvMap.intensity > 0;
    }

    /** Mirrors Scene::getSceneDefines(). */
    /** Binds gScene.sdfGrid0 for the NormalizedDenseGrid implementation. */
    private bindSdfNd(scene: ShaderVar, grid: NDSDFGrid): void {
        if (!this.sdfAtlasTexture) {
            const atlas = grid.buildAtlas();
            this.sdfAtlasTexture = new Texture(this.device, {
                type: ResourceType.Texture3D,
                width: atlas.width,
                height: atlas.height,
                depth: atlas.depth,
                format: ResourceFormat.R8Snorm,
                bindFlags: ResourceBindFlags.ShaderResource,
                name: "Scene::sdfGrid0Atlas",
            });
            this.sdfAtlasTexture.setSubresourceBlob(0, 0, new Uint8Array(atlas.data.buffer));
            // Native NDSDFGrid::SharedData sampler: linear min/mag/mip, clamp.
            this.sdfSampler = new Sampler(this.device, {
                magFilter: TextureFilteringMode.Linear,
                minFilter: TextureFilteringMode.Linear,
                mipFilter: TextureFilteringMode.Linear,
                addressModeU: TextureAddressingMode.Clamp,
                addressModeV: TextureAddressingMode.Clamp,
                addressModeW: TextureAddressingMode.Clamp,
            });
        }
        try {
            const v = scene["sdfGrid0"] as ShaderVar;
            v["atlasTexture"] = this.sdfAtlasTexture;
            v["sampler"] = this.sdfSampler!;
            v["lodCount"] = grid.lodCount;
            v["coarsestLODAsLevel"] = grid.coarsestLODAsLevel;
            v["coarsestLODGridWidth"] = grid.coarsestLODGridWidth;
            v["coarsestLODNormalizationFactor"] = grid.coarsestLODNormalizationFactor;
            v["narrowBandThickness"] = grid.narrowBandThickness;
        } catch (e) {
            console.error(`# sdfGrid0 (ND) bind failed: ${e}`);
        }
    }

    /**
     * One merged float4 buffer (16-storage-buffer budget): a 2-float4 header per SDF instance
     * (BVH root node, and for SBS its grid's virtualGridWidth, virtualBricksPerAxis, indirection
     * z offset, normalizationFactor), then every distinct grid's BVH nodes (2 float4/node), then
     * prim indices packed 4-per-float4.
     */
    private buildSdfBvhBuffer(sbs: { grids: SDFSBS[]; packed: PackedSBS } | null, aabbs: { min: [number, number, number]; max: [number, number, number] }[]): { buf: Buffer; primOffset: number } {
        const gridsOf = sbs ? sbs.grids : [this.sdfGrids[0]!.grid];
        const ranges = sbs ? sbs.grids.map((g, i) => [sbs.packed.brickOffsets[i]!, g.brickCount] as const) : [[0, aabbs.length] as const];
        const bvhs = ranges.map(([first, count]) => buildAabbBvh(aabbs.slice(first, first + count)));
        const header = this.sdfGrids.length * 2;
        const nodeTotal = bvhs.reduce((n, b) => n + b.nodeCount, 0);
        const primTotal = bvhs.reduce((n, b) => n + b.primIndices.length, 0);
        const primOffset = header + nodeTotal * 2;
        const merged = new Float32Array((primOffset + Math.ceil(primTotal / 4)) * 4);
        const u32 = new Uint32Array(merged.buffer);
        const roots: number[] = [];
        let [nodeBase, primBase] = [0, 0];
        bvhs.forEach((bvh, g) => {
            roots.push(nodeBase);
            const nodes = new Uint32Array(bvh.nodes.buffer, bvh.nodes.byteOffset, bvh.nodeCount * 8);
            const at = (header + nodeBase * 2) * 4;
            u32.set(nodes, at);
            for (let n = 0; n < bvh.nodeCount; n++) {
                // Leaves index the prim list, interior nodes their left child.
                u32[at + n * 8 + 3]! += u32[at + n * 8 + 7]! > 0 ? primBase : header / 2 + nodeBase;
            }
            const first = ranges[g]![0];
            for (let i = 0; i < bvh.primIndices.length; i++) u32[primOffset * 4 + primBase + i] = bvh.primIndices[i]! + first;
            nodeBase += bvh.nodeCount;
            primBase += bvh.primIndices.length;
        });
        this.sdfGrids.forEach((d, i) => {
            const g = gridsOf.indexOf(d.grid);
            u32[i * 8] = header / 2 + roots[g]!;
            if (sbs) {
                const grid = sbs.grids[g]!;
                u32.set([grid.gridWidth, grid.virtualBricksPerAxis, sbs.packed.zOffsets[g]!], i * 8 + 1);
                merged[i * 8 + 4] = grid.normalizationFactor;
            }
        });
        const storage = ResourceBindFlags.ShaderResource | ResourceBindFlags.UnorderedAccess;
        const buf = new Buffer(this.device, { size: merged.byteLength, structSize: 16, bindFlags: storage, memoryType: MemoryType.DeviceLocal, name: "Scene::sdfBvh" });
        buf.setBlob(new Uint8Array(merged.buffer));
        return { buf, primOffset };
    }

    /** Distinct SBS grids of the scene, packed (see packSBSGrids). */
    private getPackedSBS(): { grids: SDFSBS[]; packed: PackedSBS } {
        if (!this.sbsPacked) {
            const grids = [...new Set(this.sdfGrids.map((d) => d.grid))] as SDFSBS[];
            this.sbsPacked = { grids, packed: packSBSGrids(grids) };
        }
        return this.sbsPacked;
    }

    /** Binds gScene.sdfGrid0 for the SparseBrickSet implementation (all grids packed; per-grid
     *  fields are patched per instance by the Scene.slang override's getSDFGrid). */
    private bindSdfSbs(scene: ShaderVar, grid: SDFSBS): void {
        const { packed } = this.getPackedSBS();
        if (!this.sbsResources) {
            const storage = ResourceBindFlags.ShaderResource;
            // AABB StructuredBuffer: 32-byte stride (min.xyz @0, max.xyz @16).
            const aabbData = new Float32Array(packed.aabbs.length * 8);
            packed.aabbs.forEach((a, i) => {
                aabbData.set(a.min, i * 8);
                aabbData.set(a.max, i * 8 + 4);
            });
            const aabbs = new Buffer(this.device, {
                size: Math.max(aabbData.byteLength, 32),
                structSize: 32,
                bindFlags: storage | ResourceBindFlags.UnorderedAccess,
                memoryType: MemoryType.DeviceLocal,
                name: "Scene::sdfGrid0Aabbs",
            });
            aabbs.setBlob(new Uint8Array(aabbData.buffer));

            const [iw, ih, id] = packed.indirectionDims;
            const indirection = new Texture(this.device, {
                type: ResourceType.Texture3D,
                width: iw,
                height: ih,
                depth: id,
                format: ResourceFormat.R32Uint,
                bindFlags: storage,
                name: "Scene::sdfGrid0Indirection",
            });
            indirection.setSubresourceBlob(0, 0, new Uint8Array(packed.indirection.buffer));

            // Compressed SBS: a BC4Snorm texture, as natively (SDFSBS::mCompressed).
            const [bw, bh] = packed.brickTextureDimensions;
            const bricks = new Texture(this.device, {
                type: ResourceType.Texture2D,
                width: bw,
                height: bh,
                format: packed.compressed ? ResourceFormat.BC4Snorm : ResourceFormat.R32Float,
                bindFlags: packed.compressed ? ResourceBindFlags.ShaderResource : storage,
                name: "Scene::sdfGrid0Bricks",
            });
            bricks.setSubresourceBlob(0, 0, packed.compressed ? encodeBC4Texture(packed.brickTexture, bw, bh) : new Uint8Array(packed.brickTexture.buffer));
            // Native SDFSBS::SharedData sampler: linear, clamp (brick edges).
            const sampler = new Sampler(this.device, {
                magFilter: TextureFilteringMode.Linear,
                minFilter: TextureFilteringMode.Linear,
                mipFilter: TextureFilteringMode.Linear,
                addressModeU: TextureAddressingMode.Clamp,
                addressModeV: TextureAddressingMode.Clamp,
                addressModeW: TextureAddressingMode.Clamp,
            });
            this.sbsResources = { aabbs, indirection, bricks, sampler };
        }
        try {
            const v = scene["sdfGrid0"] as ShaderVar;
            v["aabbs"] = this.sbsResources.aabbs;
            v["indirectionBuffer"] = this.sbsResources.indirection;
            v["bricks"] = this.sbsResources.bricks;
            v["sampler"] = this.sbsResources.sampler;
            v["virtualGridWidth"] = grid.gridWidth;
            v["virtualBricksPerAxis"] = grid.virtualBricksPerAxis;
            v["bricksPerAxis"] = packed.bricksPerAxis;
            v["brickTextureDimensions"] = packed.brickTextureDimensions;
            v["brickWidth"] = grid.brickWidth;
            v["normalizationFactor"] = grid.normalizationFactor;
            v["indirectionZOffset"] = 0;
        } catch (e) {
            console.error(`# sdfGrid0 (SBS) bind failed: ${e}`);
        }
    }

    /** Binds gScene.sdfGrid0 for the SparseVoxelSet implementation. */
    private bindSdfSvs(scene: ShaderVar, grid: SDFSVS): void {
        if (!this.svsResources) {
            const storage = ResourceBindFlags.ShaderResource | ResourceBindFlags.UnorderedAccess;
            // WebFalcorSVSVoxel StructuredBuffer: AABB (32B) + SDFSVSVoxel (80B)
            // merged, 112-byte stride (the SVS.slang override reads .aabb/.voxel).
            const n = Math.max(grid.voxelCount, 1);
            const combined = new Float32Array(n * 28); // 112 bytes = 28 words
            const combinedU = new Uint32Array(combined.buffer);
            for (let i = 0; i < grid.voxelCount; i++) {
                const a = grid.aabbs[i]!;
                combined.set(a.min, i * 28); // aabb.min @0
                combined.set(a.max, i * 28 + 4); // aabb.max @16
                combinedU.set(grid.voxelData.subarray(i * 20, i * 20 + 20), i * 28 + 8); // voxel @32
            }
            const voxels = new Buffer(this.device, {
                size: combined.byteLength,
                structSize: 112,
                bindFlags: storage,
                memoryType: MemoryType.DeviceLocal,
                name: "Scene::sdfGrid0Voxels",
            });
            voxels.setBlob(new Uint8Array(combined.buffer));
            this.svsResources = { voxels };
        }
        try {
            const v = scene["sdfGrid0"] as ShaderVar;
            v["voxels"] = this.svsResources.voxels;
            v["virtualGridWidth"] = grid.gridWidth;
            v["oneDivVirtualGridWidth"] = 1 / grid.gridWidth;
            v["normalizationFactor"] = grid.normalizationFactor;
        } catch (e) {
            console.error(`# sdfGrid0 (SVS) bind failed: ${e}`);
        }
    }

    /** Binds gScene.sdfGrid0 for the SparseVoxelOctree implementation. */
    private bindSdfSvo(scene: ShaderVar, grid: SDFSVO): void {
        if (!this.svoResources) {
            const storage = ResourceBindFlags.ShaderResource | ResourceBindFlags.UnorderedAccess;
            // SDFSVOVoxel StructuredBuffer: 24-byte stride (relationData + pad +
            // uint2 locationCode + uint2 packedValues).
            const svo = new Buffer(this.device, {
                size: Math.max(grid.svoData.byteLength, 24),
                structSize: 24,
                bindFlags: storage,
                memoryType: MemoryType.DeviceLocal,
                name: "Scene::sdfGrid0Svo",
            });
            svo.setBlob(new Uint8Array(grid.svoData.buffer, grid.svoData.byteOffset, grid.svoData.byteLength));
            this.svoResources = { svo };
        }
        try {
            const v = scene["sdfGrid0"] as ShaderVar;
            v["svo"] = this.svoResources.svo;
            v["levelCount"] = grid.levelCount;
        } catch (e) {
            console.error(`# sdfGrid0 (SVO) bind failed: ${e}`);
        }
    }

    getSceneDefines(): DefineList {
        return new DefineList().addAll({
            SCENE_GEOMETRY_TYPES:
                (1 << GeometryType.TriangleMesh) |
                (this.sdfGrids.length > 0 ? 1 << GeometryType.SDFGrid : 0) |
                (this.curveDescs.length > 0 ? 1 << GeometryType.Curve : 0) |
                (this.hasDisplaced ? 1 << GeometryType.DisplacedTriangleMesh : 0),
            SCENE_GRID_COUNT: this.gridCount,
            // Mirrors Scene::getSceneSDFGridDefines (the method choices come from sdfGridConfig).
            SCENE_SDF_GRID_COUNT: this.sdfGrids.length,
            SCENE_SDF_GRID_MAX_LOD_COUNT: this.sdfGrids.length > 0 ? Math.max(...this.sdfGrids.map((g) => (g.grid instanceof SDFSBS || g.grid instanceof SDFSVS ? 32 - Math.clz32(g.grid.gridWidth) : g.grid instanceof SDFSVO ? g.grid.levelCount : g.grid.lodCount))) : 0,
            // 1 = NormalizedDenseGrid, 2 = SparseVoxelSet, 3 = SparseBrickSet (all grids in a scene share a type).
            SCENE_SDF_GRID_IMPLEMENTATION: this.sdfGrids.length > 0 ? (this.sdfGrids[0]!.grid instanceof SDFSBS ? 3 : this.sdfGrids[0]!.grid instanceof SDFSVS ? 2 : this.sdfGrids[0]!.grid instanceof SDFSVO ? 4 : 1) : 0,
            SCENE_SDF_GRID_IMPLEMENTATION_NDSDF: 1,
            SCENE_SDF_GRID_IMPLEMENTATION_SVS: 2,
            SCENE_SDF_GRID_IMPLEMENTATION_SBS: 3,
            SCENE_SDF_GRID_IMPLEMENTATION_SVO: 4,
            SCENE_SDF_NO_INTERSECTION_METHOD: 0,
            SCENE_SDF_NO_VOXEL_SOLVER: 1,
            SCENE_SDF_VOXEL_SPHERE_TRACING: 2,
            SCENE_SDF_NO_GRADIENT_EVALUATION_METHOD: 0,
            SCENE_SDF_GRADIENT_NUMERIC_DISCONTINUOUS: 1,
            SCENE_SDF_GRADIENT_NUMERIC_CONTINUOUS: 2,
            SCENE_SDF_VOXEL_INTERSECTION_METHOD: this.sdfGridConfig.intersectionMethod,
            SCENE_SDF_GRADIENT_EVALUATION_METHOD: this.sdfGridConfig.gradientEvaluationMethod,
            SCENE_SDF_SOLVER_MAX_ITERATION_COUNT: this.sdfGridConfig.solverMaxIterations,
            SCENE_SDF_OPTIMIZE_VISIBILITY_RAYS: this.sdfGridConfig.optimizeVisibilityRays ? 1 : 0,
            SCENE_HAS_INDEXED_VERTICES: 1,
            SCENE_HAS_16BIT_INDICES: 0,
            SCENE_HAS_32BIT_INDICES: 1,
            SCENE_INDEX_BUFFER_COUNT: 1,
            SCENE_INDEX_BUFFER_INDEX_BITS: 1,
            SCENE_VERTEX_BUFFER_COUNT: 1,
            SCENE_VERTEX_BUFFER_INDEX_BITS: 1,
            HIT_INFO_DEFINES: 1,
            HIT_INFO_USE_COMPRESSION: 0,
            ...this.hitInfoDefines(),
            MATERIAL_SYSTEM_SAMPLER_DESC_COUNT: 16,
            // WebFalcor (A478): the WGSL material system (WebFalcor/Overrides/.../MaterialSystem.slang, which always
            // replaces the upstream file) only checks that this define exists; textures live in buckets
            // (MATERIAL_SYSTEM_BUCKET_COUNT). A per-scene texture count here changed the define key of every scene
            // program, so each scene swap recompiled VBuffer/PathTracer although the emitted code was identical.
            MATERIAL_SYSTEM_TEXTURE_DESC_COUNT: 1,
            ...(this.materialSamplerFeatures & MaterialTextureSamplerFeatures.Authored ? { MATERIAL_SYSTEM_HAS_AUTHORED_SAMPLERS: 1 } : {}),
            ...(this.materialSamplerFeatures & MaterialTextureSamplerFeatures.Linear ? { MATERIAL_SYSTEM_AUTHORED_LINEAR: 1 } : {}),
            ...(this.materialSamplerFeatures & MaterialTextureSamplerFeatures.LinearMip ? { MATERIAL_SYSTEM_AUTHORED_LINEAR_MIP: 1 } : {}),
            // WebFalcor (A452): tier the populated texture bucket count (0, 1, 4, 8, 16) so
            // sampleBucket() does not emit a 16-way textureSample switch at every call site
            // for scenes with 0 or 1 texture bucket.
            MATERIAL_SYSTEM_BUCKET_COUNT:
                this.builtTextureCount === 0
                    ? 0
                    : this.textureBuckets.length <= 1
                        ? 1
                        : this.textureBuckets.length <= 4
                            ? 4
                            : this.textureBuckets.length <= 8
                                ? 8
                                : 16,
            MATERIAL_SYSTEM_BUFFER_DESC_COUNT: 1,
            MATERIAL_SYSTEM_TEXTURE_3D_DESC_COUNT: 1,
            MATERIAL_SYSTEM_UDIM_INDIRECTION_ENABLED: 0,
            MATERIAL_SYSTEM_HAS_SPEC_GLOSS_MATERIALS: this.materialDescs.some(
                (m) => (m.header?.materialType ?? MaterialType.Standard) === MaterialType.Standard && m.basic.shadingModel === ShadingModel.SpecGloss,
            )
                ? 1
                : 0,
            MATERIAL_SYSTEM_USE_LIGHT_PROFILE: this.lightProfile ? 1 : 0,
            FALCOR_MATERIAL_INSTANCE_SIZE: 256,
            // Static material dispatch (MaterialFactory override) — mirrors
            // MaterialSystem::getTypeConformances() type registration.
            // Material-less scenes (pure volumes) still need one registered type:
            // the factory's fallback return must exist for WGSL (E41009).
            WEBFALCOR_MTL_STANDARD: this.materialTypes.has(MaterialType.Standard) || this.materialTypes.size === 0 ? 1 : 0,
            WEBFALCOR_MTL_CLOTH: this.materialTypes.has(MaterialType.Cloth) ? 1 : 0,
            WEBFALCOR_MTL_MERL: this.materialTypes.has(MaterialType.MERL) ? 1 : 0,
            WEBFALCOR_MTL_MERLMIX: this.materialTypes.has(MaterialType.MERLMix) ? 1 : 0,
            WEBFALCOR_MTL_RGL: this.materialTypes.has(MaterialType.RGL) ? 1 : 0,
            WEBFALCOR_MTL_HAIR: this.materialTypes.has(MaterialType.Hair) ? 1 : 0,
            WEBFALCOR_MTL_PBRT_DIFFUSE: this.materialTypes.has(MaterialType.PBRTDiffuse) ? 1 : 0,
            SCENE_HAS_UV1: this.hasUv1 ? 1 : 0,
            ...(this.materialDescs.some((m) => m.header?.twoSidedEmission) && { SCENE_HAS_TWO_SIDED_EMISSION: 1 }),
            ...((this.hasAlphaBlend() || this.hasUnlit()) && { SCENE_HAS_ALPHA_BLEND: 1 }),
            ...(this.hasCustomInstanceMasks && { WEBFALCOR_HAS_INSTANCE_MASKS: 1 }),
            ...(this.motionBlurActive && { SCENE_HAS_MOTION_BLUR: 1 }),
            ...(this.materialDescs.some((m) => m.extension?.anisotropy !== undefined) && { SCENE_HAS_ANISOTROPY: 1 }),
            ...(this.materialDescs.some((m) => (m.extension?.iridescence?.factor ?? 0) > 0) && { SCENE_HAS_IRIDESCENCE: 1 }),
            ...(this.materialDescs.some((m) => (m.extension?.dispersion ?? 0) > 0) && { SCENE_HAS_DISPERSION: 1 }),
            WEBFALCOR_MTL_PBRT_DIFFUSE_TRANSMISSION: this.materialTypes.has(MaterialType.PBRTDiffuseTransmission) ? 1 : 0,
            WEBFALCOR_MTL_PBRT_CONDUCTOR: this.materialTypes.has(MaterialType.PBRTConductor) ? 1 : 0,
            WEBFALCOR_MTL_PBRT_DIELECTRIC: this.materialTypes.has(MaterialType.PBRTDielectric) ? 1 : 0,
            WEBFALCOR_MTL_PBRT_COATED_CONDUCTOR: this.materialTypes.has(MaterialType.PBRTCoatedConductor) ? 1 : 0,
            WEBFALCOR_MTL_PBRT_COATED_DIFFUSE: this.materialTypes.has(MaterialType.PBRTCoatedDiffuse) ? 1 : 0,
            // std::to_string(float), as natively.
            SCENE_DIFFUSE_ALBEDO_MULTIPLIER: this.renderSettings.diffuseAlbedoMultiplier.toFixed(6),
            FALCOR_NVAPI_AVAILABLE: 0,
            SAMPLE_GENERATOR_TYPE: 0, // TinyUniform (SampleGeneratorType.slangh)
        });
    }

    /**
     * Uploads grid-volume GPU data after resolve() populates gridVolumes
     * (web divergence: volumes load asynchronously after construction).
     * WGSL has no binding arrays: all grids share one NanoVDB buffer (gScene.gridData, each at a
     * 32-byte aligned offset) described by gScene.gridInfos.
     */
    finalizeGridVolumes(): void {
        if (this.gridVolumes.length === 0) return;
        const grids: import("./Volume/Grid.js").Grid[] = [];
        const gridIndex = (g: import("./Volume/Grid.js").Grid | undefined): number => {
            if (!g) return 0xffffffff;
            let i = grids.indexOf(g);
            if (i < 0) {
                i = grids.length;
                grids.push(g);
            }
            return i;
        };

        // GridVolumeData: 192 B per volume (2x float4x4 + 4x 16 B rows).
        const data = new ArrayBuffer(this.gridVolumes.length * 192);
        const f32 = new Float32Array(data);
        const u32 = new Uint32Array(data);
        this.gridVolumes.forEach((vol, vi) => {
            const o = vi * 48; // floats
            // Mirrors Scene::updateGridVolumes: the uploaded transform merges the
            // volume transform (GridVolume.transform; identity unless the volume
            // was placed on a node) with the density grid's index->world map, so
            // invTransform maps world -> INDEX space.
            const identity = [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1];
            f32.set(vol.indexToWorldMatrix ?? identity, o);
            f32.set(vol.worldToIndexMatrix ?? identity, o + 16);
            const b = vol.bounds ?? { min: [0, 0, 0], max: [0, 0, 0] };
            f32.set(b.min, o + 32);
            f32[o + 35] = vol.densityScale;
            f32.set(b.max, o + 36);
            f32[o + 39] = vol.emissionScale;
            u32[o + 40] = gridIndex(vol.densityGrid);
            u32[o + 41] = gridIndex(vol.emissionGrid);
            u32[o + 42] = 0; // flags (emission mode Direct)
            f32[o + 43] = vol.anisotropy;
            f32[o + 44] = vol.albedo.x;
            f32[o + 45] = vol.albedo.y;
            f32[o + 46] = vol.albedo.z;
            f32[o + 47] = vol.emissionTemperature;
        });
        const storage = ResourceBindFlags.ShaderResource | ResourceBindFlags.UnorderedAccess;
        const volBuf = new Buffer(this.device, { size: data.byteLength, structSize: 192, bindFlags: storage, memoryType: MemoryType.DeviceLocal, name: "Scene::gridVolumes" });
        volBuf.setBlob(new Uint8Array(data));
        this.buffers["gridVolumesData"] = volBuf;

        if (grids.length > 0) {
            const offsets: number[] = [];
            let size = 0;
            for (const g of grids) {
                offsets.push(size);
                size = Math.ceil((size + g.gridBuffer.byteLength) / 32) * 32;
            }
            const gridData = new Uint8Array(size);
            // GridInfo: 48 B (minIndex, minValue, maxIndex, maxValue, baseAddress, pad).
            const info = new ArrayBuffer(grids.length * 48);
            const infoF = new Float32Array(info);
            const infoI = new Int32Array(info);
            grids.forEach((g, i) => {
                gridData.set(new Uint8Array(g.gridBuffer.buffer, g.gridBuffer.byteOffset, g.gridBuffer.byteLength), offsets[i]!);
                infoI.set(g.minIndex, i * 12);
                infoF[i * 12 + 3] = g.minValue;
                infoI.set(g.maxIndex, i * 12 + 4);
                infoF[i * 12 + 7] = g.maxValue;
                infoI[i * 12 + 8] = offsets[i]!;
            });
            const dataBuf = new Buffer(this.device, { size, structSize: 4, bindFlags: storage, memoryType: MemoryType.DeviceLocal, name: "Scene::gridData" });
            dataBuf.setBlob(gridData);
            this.buffers["gridData"] = dataBuf;
            this.uploadBrickedGrids(grids, new Uint32Array(info));
            const infoBuf = new Buffer(this.device, { size: info.byteLength, structSize: 48, bindFlags: storage, memoryType: MemoryType.DeviceLocal, name: "Scene::gridInfos" });
            infoBuf.setBlob(new Uint8Array(info));
            this.buffers["gridInfos"] = infoBuf;
            const g = grids[0]!;
            this.grid0Stats = { minIndex: g.minIndex, minValue: g.minValue, maxIndex: g.maxIndex, maxValue: g.maxValue };
        }
        this.gridCount = grids.length;
    }

    /**
     * Uploads every grid's BrickedGrid (Grid::setShaderData binds its range/indirection/atlas textures). WGSL has
     * no arrays of textures, so the grids stack along z in shared textures and GridInfo holds each one's z offsets.
     */
    private uploadBrickedGrids(grids: import("./Volume/Grid.js").Grid[], infoU: Uint32Array): void {
        const bricks = grids.map((g) => g.brickedGrid);
        const maxDim = this.device.gpuDevice.limits.maxTextureDimension3D;
        let [rw, rh, rd, aw, ah, ad] = [8, 8, 0, 8, 8, 0];
        const zOffsets: ([number, number] | null)[] = bricks.map((b, i) => {
            const [lx, ly, lz] = b.leafDim;
            const [ax, ay, az] = b.atlasSize;
            if (Math.max(lx, ly, rd + lz, ax, ay, ad + az) > maxDim) {
                Logger.warning(`Grid ${i}'s bricks exceed the 3D texture limit (${maxDim}); its brick lookups read grid 0.`);
                return null;
            }
            const at: [number, number] = [rd, ad];
            [rw, rh, rd, aw, ah, ad] = [Math.max(rw, lx), Math.max(rh, ly), rd + lz, Math.max(aw, ax), Math.max(ah, ay), ad + az];
            infoU[i * 12 + 9] = at[0];
            infoU[i * 12 + 10] = at[1];
            return at;
        });
        rd = Math.max(rd, 8);
        ad = Math.max(ad, 8);
        for (const t of [this.gridRangeTex, this.gridIndirectionTex, this.gridAtlasTex]) t.destroy();

        // Range (4 mips) and indirection: each grid's rows copied into its z range.
        const place = (dst: Uint32Array, dims: number[], src: Uint32Array, srcDims: number[], z0: number) => {
            const [w, h, sx, sy, sz] = [dims[0]!, dims[1]!, srcDims[0]!, srcDims[1]!, srcDims[2]!];
            for (let z = 0; z < sz; z++) for (let y = 0; y < sy; y++) dst.set(src.subarray((z * sy + y) * sx, (z * sy + y + 1) * sx), ((z0 + z) * h + y) * w);
        };
        this.gridRangeTex = this.device.createTexture3D(rw, rh, rd, ResourceFormat.RG16Float, 4);
        for (let mip = 0; mip < 4; mip++) {
            const dims = [rw >> mip, rh >> mip, rd >> mip];
            const data = new Uint32Array(dims[0]! * dims[1]! * dims[2]!);
            bricks.forEach((b, i) => zOffsets[i] && place(data, dims, b.rangeMips[mip]!, b.leafDim.map((v) => v >> mip), zOffsets[i]![0] >> mip));
            this.gridRangeTex.setSubresourceBlob(mip, 0, data);
        }
        this.gridIndirectionTex = this.device.createTexture3D(rw, rh, rd, ResourceFormat.RGBA8Uint, 1);
        const ind = new Uint32Array(rw * rh * rd);
        bricks.forEach((b, i) => zOffsets[i] && place(ind, [rw, rh], b.indirection, b.leafDim, zOffsets[i]![0]));
        this.gridIndirectionTex.setSubresourceBlob(0, 0, ind);

        // The atlas stays BC4 where the adapter has BC 3D textures; otherwise it is decoded to R32Float.
        const bc4 = this.device.gpuDevice.features.has("texture-compression-bc-sliced-3d" as GPUFeatureName);
        if (bc4) {
            // Rows of 4x4 blocks (8 bytes each) per z slice.
            const atlas = new Uint8Array((aw / 4) * (ah / 4) * ad * 8);
            bricks.forEach((b, i) => {
                if (!zOffsets[i]) return;
                const [ax, ay, az] = b.atlasSize;
                for (let z = 0; z < az; z++)
                    for (let by = 0; by < ay / 4; by++) {
                        const src = ((z * ay) / 4 + by) * (ax / 4) * 8;
                        atlas.set(b.atlas.subarray(src, src + (ax / 4) * 8), (((zOffsets[i]![1] + z) * ah) / 4 + by) * (aw / 4) * 8);
                    }
            });
            this.gridAtlasTex = this.device.createTexture3D(aw, ah, ad, ResourceFormat.BC4Unorm, 1);
            this.gridAtlasTex.setSubresourceBlob(0, 0, atlas);
        } else {
            const atlas = new Float32Array(aw * ah * ad);
            bricks.forEach((b, i) => {
                if (!zOffsets[i]) return;
                const [ax, ay, az] = b.atlasSize;
                const texels = decodeBC4Volume(b.atlas, ax, ay, az);
                for (let z = 0; z < az; z++) for (let y = 0; y < ay; y++) atlas.set(texels.subarray((z * ay + y) * ax, (z * ay + y + 1) * ax), ((zOffsets[i]![1] + z) * ah + y) * aw);
            });
            this.gridAtlasTex = this.device.createTexture3D(aw, ah, ad, ResourceFormat.R32Float, 1);
            this.gridAtlasTex.setSubresourceBlob(0, 0, atlas);
        }
    }

    /**
     * Mirrors Scene::updateSDFGrids: re-bakes any grid whose primitive list was
     * edited and drops the GPU resources built from it, so the next bind
     * rebuilds them. Returns true if anything changed (reset accumulation).
     */
    updateSDFGrids(): boolean {
        let changed = false;
        for (const desc of this.sdfGrids) changed = (desc.grid.primitives?.rebuild() ?? false) || changed;
        if (changed) (this.invalidateSDFResources(), this.bumpUpdates());
        return changed;
    }

    /** Drops the lazily built SDF GPU resources; bindShaderData recreates them.
     *  Old objects are replaced, not destroyed, so in-flight submits stay valid. */
    private invalidateSDFResources(): void {
        this.sdfAtlasTexture = null;
        this.sbsResources = null;
        this.sbsPacked = null;
        this.svsResources = null;
        this.svoResources = null;
        this.sdfBvhBuffers = null;
    }

    /**
     * Mirrors Scene::updateGridVolumes' playback step: advances every volume's
     * grid sequence to `timeSec` and rebuilds the grid bindings when a frame
     * changed. Returns true if anything moved (the caller can reset accumulation).
     */
    updateGridVolumePlayback(timeSec: number): boolean {
        let changed = false;
        for (const volume of this.gridVolumes) changed = volume.updatePlayback(timeSec) || changed;
        if (changed) (this.finalizeGridVolumes(), this.bumpUpdates());
        return changed;
    }

    /** Mirrors Scene::bindShaderData: fills the gScene parameter block. */
    bindShaderData(root: ShaderVar): void {
        if (this.lightsDirty) this.updateLights();
        const scene = root["gScene"];

        // Camera (uniforms in the block's default buffer; statically-unused sets no-op).
        const cam = this.camera.getData();
        const c = scene["camera"]["data"];
        c["viewMat"] = cam.viewMat;
        c["projMat"] = cam.projMat;
        c["viewProjMat"] = cam.viewProjMat;
        c["viewProjMatNoJitter"] = cam.viewProjMatNoJitter;
        c["prevViewProjMatNoJitter"] = cam.prevViewProjMatNoJitter;
        c["invViewProj"] = cam.invViewProj;
        c["posW"] = cam.posW.toArray();
        c["focalLength"] = cam.focalLength;
        c["up"] = cam.up.toArray();
        c["aspectRatio"] = cam.aspectRatio;
        c["target"] = cam.target.toArray();
        c["nearZ"] = cam.nearZ;
        c["cameraU"] = cam.cameraU.toArray();
        c["farZ"] = cam.farZ;
        c["cameraV"] = cam.cameraV.toArray();
        c["jitterX"] = cam.jitterX;
        c["cameraW"] = cam.cameraW.toArray();
        c["jitterY"] = cam.jitterY;
        c["focalDistance"] = cam.focalDistance;
        c["apertureRadius"] = cam.apertureRadius;
        c["shutterSpeed"] = cam.shutterSpeed;
        c["ISOSpeed"] = cam.ISOSpeed;

        // Geometry.
        scene["worldMatrices"] = this.buffers["worldMatrices"]!;
        scene["prevWorldMatrices"] = this.buffers["prevWorldMatrices"] ?? this.buffers["worldMatrices"]!;
        scene["webfalcorInvTransposeOffset"] = this.invTransposeOffset;
        scene["geometryInstances"] = this.buffers["geometryInstances"]!;
        scene["meshes"] = this.buffers["meshes"]!;
        scene["vertices"]["data0"] = this.buffers["vertices"]!;
        if (this.hasUv1) scene["texCrd1"] = this.buffers["texCrd1"]!;
        scene["webfalcorBvhNodes"] = this.buffers["bvhNodes"]!;
        scene["webfalcorBvhTrisOffset"] = this.bvhTrisOffset;
        scene["lights"] = this.buffers["lights"]!;
        scene["lightCount"] = this.lightCount;
        scene["prevVertices"] = this.buffers["prevVertices"] ?? this.buffers["vertices"]!;
        // Curve buffers (dummies keep DCE survivors bound in curve-less scenes).
        scene["curveVertices"] = this.buffers["curveVertices"] ?? this.buffers["curveDummy"]!;
        scene["prevCurveVertices"] = this.buffers["curveVertices"] ?? this.buffers["curveDummy"]!;
        scene["curveIndices"] = this.buffers["curveIndices"] ?? this.buffers["curveDummy"]!;
        if (this.buffers["curves"]) scene["curves"] = this.buffers["curves"]!;
        try {
            // Only referenced by volume-aware passes (binding absent otherwise).
            scene["gridVolumeCount"] = this.gridVolumes.length;
            scene["gridVolumes"] = this.buffers["gridVolumesData"] ?? this.buffers["gridVolumeDummy"]!;
        } catch (e) {
            if (this.gridVolumes.length > 0) console.error(`# gridVolumes bind failed: ${e}`);
        }
        scene["indexData"]["data0"] = this.buffers["indices"]!;

        // SDF grids (one instance set; sdfGrid0 bindings survive only with
        // SCENE_SDF_GRID_COUNT > 0 — trySet semantics via try/catch).
        const grid0 = this.sdfGrids.length > 0 ? this.sdfGrids[0]!.grid : null;
        const sbsGrid = grid0 instanceof SDFSBS ? grid0 : null;
        const svsGrid = grid0 instanceof SDFSVS ? grid0 : null;
        const svoGrid = grid0 instanceof SDFSVO ? grid0 : null;
        // SBS/SVS traverse a BVH over their primitive AABBs (bricks/voxels).
        const distinctGrids = new Set(this.sdfGrids.map((d) => d.grid)).size;
        if (distinctGrids > 1 && !sbsGrid) throw new RuntimeError("Scene: several distinct SDF grids are supported for SBS only (gScene.sdfGrid0; WGSL has no binding arrays)");
        const sdfAabbs = sbsGrid ? this.getPackedSBS().packed.aabbs : svsGrid ? svsGrid.aabbs : null;
        try {
            scene["webfalcorSdfInstanceFirst"] = this.sdfInstanceFirst;
            scene["webfalcorSdfInstanceCount"] = this.sdfGrids.length;
            scene["webfalcorSdfBrickCount"] = sdfAabbs ? sdfAabbs.length : 0;
        } catch {
            /* SDF-less kernel variant */
        }
        try {
            scene["webfalcorCurveInstanceFirst"] = this.curveInstanceFirst;
            scene["webfalcorCurveInstanceCount"] = this.curveDescs.length;
            scene["webfalcorCurveBvhOffset"] = this.curveBvhOffset;
            scene["webfalcorCurvePrimOffset"] = this.curvePrimOffset;
        } catch {
            /* curve-less kernel variant */
        }
        try {
            scene["webfalcorDisplacedBvhOffset"] = this.displacedBvhOffset;
            scene["webfalcorDisplacedPrimOffset"] = this.displacedPrimOffset;
        } catch {
            /* curve-less kernel variant */
        }
        if (this.motionBlurActive) {
            scene["webfalcorMotionSteps"] = this.motionSteps;
            scene["webfalcorMotionInstanceOffset"] = this.motionInstanceOffset;
            scene["webfalcorMotionEmissiveOffset"] = this.motionEmissiveOffset;
            scene["webfalcorMotionFrameTime"] = this.motionFrameTimeNormalized;
        }
        if (sdfAabbs) {
            if (!this.sdfBvhBuffers) this.sdfBvhBuffers = this.buildSdfBvhBuffer(sbsGrid ? this.getPackedSBS() : null, sdfAabbs);
            try {
                scene["webfalcorSdfBvh"] = this.sdfBvhBuffers.buf;
                scene["webfalcorSdfPrimOffset"] = this.sdfBvhBuffers.primOffset;
            } catch {
                /* bindings absent in NDSDF/SVO kernel variant */
            }
        }
        if (this.sdfGrids.length > 0) {
            if (sbsGrid) this.bindSdfSbs(scene, sbsGrid);
            else if (svsGrid) this.bindSdfSvs(scene, svsGrid);
            else if (svoGrid) this.bindSdfSvo(scene, svoGrid);
            else this.bindSdfNd(scene, this.sdfGrids[0]!.grid as NDSDFGrid);
        }

        // Env map (dummy black texture + zeroed uniforms when absent).
        if (this.mEnvMap) {
            this.mEnvMap.bindShaderData(scene["envMap"] as ShaderVar);
        } else {
            scene["envMap"]["envMap"] = this.dummyTexture;
            scene["envMap"]["envSampler"] = this.sampler;
        }

        // Emissive geometry (LightCollection.slang).
        const lightCollection = scene["lightCollection"];
        lightCollection["triangleCount"] = this.emissiveTriangleCount;
        lightCollection["activeTriangleCount"] = this.emissiveActiveTriangleCount;
        lightCollection["meshCount"] = this.emissiveMeshCount;
        lightCollection["triangleData"] = this.buffers["emissiveTriangles"]!;
        lightCollection["activeTriangles"] = this.buffers["emissiveActiveTriangles"]!;
        lightCollection["triToActiveMapping"] = this.buffers["emissiveTriToActive"]!;
        lightCollection["fluxData"] = this.buffers["emissiveFlux"]!;
        lightCollection["meshData"] = this.buffers["emissiveMeshData"]!;

        // Grids: the shared NanoVDB buffer and per-grid infos (dummies keep SCENE_GRID_COUNT=0
        // variants bindable). Bricked-grid textures stay dummies: the upstream consumers use the
        // NanoVDB lookup path.
        scene["gridData"] = this.buffers["gridData"] ?? this.buffers["materialBuffer0"]!;
        this.buffers["gridInfos"] ??= new Buffer(this.device, { size: 48, structSize: 48, bindFlags: ResourceBindFlags.ShaderResource | ResourceBindFlags.UnorderedAccess, memoryType: MemoryType.DeviceLocal, name: "Scene::gridInfos(empty)" });
        scene["gridInfos"] = this.buffers["gridInfos"];
        scene["gridRangeTex"] = this.gridRangeTex;
        scene["gridIndirectionTex"] = this.gridIndirectionTex;
        scene["gridAtlasTex"] = this.gridAtlasTex;

        // Light profile (disabled; dummy bindings).
        if (this.lightProfile) {
            this.lightProfile.bindShaderData(scene["materials"]["lightProfile"] as ShaderVar);
        } else {
            scene["materials"]["lightProfile"]["texture"] = this.dummyTexture;
            scene["materials"]["lightProfile"]["sampler"] = this.sampler;
        }

        // Material system.
        const materials = scene["materials"];
        materials["materialCount"] = this.materialCount;
        materials["materialData"] = this.buffers["materialData"]!;
        materials["materialSampler0"] = this.sampler;
        for (let i = 0; i < kMaxTextureBuckets; i++) materials[`materialTextures${i}`] = this.textureBuckets[i] ?? this.textureBuckets[0]!;
        (materials["materialTextureUvScale"] as ShaderVar)["tex"] = this.texInfoTexture;
        materials["webfalcorDummyTexture"] = this.dummyTexture;
        try {
            materials["webfalcorDisplacementTexture"] = this.displacementTexture ?? this.dummyTexture;
        } catch {
            /* displacement member absent in this kernel variant */
        }
        materials["materialBuffer0"] = this.buffers["materialBuffer0"]!;
        materials["materialTexture3D0"] = this.texture3D;
        materials["bsdfLutByteOffset"] = this.bsdfLutByteOffset;
    }

    /**
     * HitInfo::init's bit allocation (128-bit format): hit type, instance ID over every geometry
     * instance, primitive index over the largest mesh/curve (SDF grids keep their primitive-ID bits).
     */
    private hitInfoDefines(): { HIT_INFO_TYPE_BITS: number; HIT_INFO_INSTANCE_ID_BITS: number; HIT_INFO_PRIMITIVE_INDEX_BITS: number } {
        const allocateBits = (count: number) => (count <= 1 ? 0 : Math.floor(Math.log2(count - 1)) + 1);
        const kHitTypeCount = 7;
        const instances = this.instanceCount + this.sdfGrids.length + this.sceneCurves.length + this.customPrimitives.length;
        let primitiveBits = allocateBits(this.maxPrimitiveCount);
        for (const d of this.sdfGrids) primitiveBits = Math.max(primitiveBits, 12, "maxPrimitiveIDBits" in d.grid ? (d.grid as { maxPrimitiveIDBits: number }).maxPrimitiveIDBits : 0);
        // Packed SBS grids hit with global brick IDs.
        const sbsBricks = [...new Set(this.sdfGrids.map((d) => d.grid))].reduce((n, g) => n + (g instanceof SDFSBS ? g.brickCount : 0), 0);
        if (sbsBricks > 0) primitiveBits = Math.max(primitiveBits, allocateBits(sbsBricks));
        const typeBits = allocateBits(kHitTypeCount);
        let instanceBits = allocateBits(instances);
        if (Scene.stableHitInfoLayout) {
            if (primitiveBits > 31) throw new RuntimeError("Scene.stableHitInfoLayout: primitive index needs > 31 bits.");
            instanceBits = 32 - typeBits;
            primitiveBits = 31;
        }
        if (primitiveBits > 32 || typeBits + instanceBits > 32) throw new RuntimeError("Scene requires > 64 bits for encoding hit info header. This is currently not supported.");
        return { HIT_INFO_TYPE_BITS: typeBits, HIT_INFO_INSTANCE_ID_BITS: instanceBits, HIT_INFO_PRIMITIVE_INDEX_BITS: primitiveBits };
    }

    /** Mirrors Scene::setCameraControlsEnabled; disabling resets the controller's input state. */
    setCameraControlsEnabled(enabled: boolean): void {
        this.cameraControlsEnabled = enabled;
        if (!enabled) this.camCtrl?.resetInputState();
    }

    private camCtrl: CameraController | null = null;
    private camCtrlCamera: Camera | null = null;
    private camCtrlType = CameraControllerType.FirstPerson;
    private upDirection = UpDirection.YPos;

    getCameraControllerType(): CameraControllerType {
        return this.camCtrlType;
    }
    /** Mirrors Scene::setCameraController (also rerun when the selected camera changes). */
    setCameraController(type: CameraControllerType): void {
        if (this.camCtrl && this.camCtrlCamera === this.camera && this.camCtrlType === type) return;
        const camera = this.camera;
        if (type === CameraControllerType.Orbiter) {
            const orbiter = new OrbiterCameraController(camera);
            const bb = this.bounds;
            orbiter.setModelParams(bb.valid ? bb.center : new float3(0, 0, 0), bb.valid ? bb.radius : 1, 3.5);
            this.camCtrl = orbiter;
        } else {
            this.camCtrl = type === CameraControllerType.SixDOF ? new SixDoFCameraController(camera) : new FirstPersonCameraController(camera);
        }
        this.camCtrl.setUpDirection(this.upDirection);
        this.camCtrl.setCameraSpeed(this._cameraSpeed);
        if (this.cameraBounds) this.camCtrl.setCameraBounds(this.cameraBounds.minPoint, this.cameraBounds.maxPoint);
        this.camCtrlType = type;
        this.camCtrlCamera = camera;
    }
    /** The selected camera's controller (Scene::mpCamCtrl). */
    getCameraController(): CameraController {
        this.setCameraController(this.camCtrlType);
        return this.camCtrl!;
    }
    getUpDirection(): UpDirection {
        return this.upDirection;
    }
    /** Mirrors Scene::setUpDirection. */
    setUpDirection(up: UpDirection): void {
        this.upDirection = up;
        this.camCtrl?.setUpDirection(up);
    }

    /** Mirrors Scene::onMouseEvent: a handled event stops the camera's animation. */
    onMouseEvent(mouseEvent: MouseEvent): boolean {
        if (this.cameraControlsEnabled && this.getCameraController().onMouseEvent(toControllerMouseEvent(mouseEvent))) {
            this.camera.animated = false;
            return true;
        }
        return false;
    }
    /** Mirrors Scene::onKeyEvent: F3 adds a viewpoint, C/F7 with a modifier re-enables camera animation. */
    onKeyEvent(keyEvent: KeyboardEvent): boolean {
        if (keyEvent.type === KeyboardEventType.KeyPressed) {
            if (keyEvent.mods === ModifierFlags.None) {
                if (keyEvent.key === "F3") {
                    this.addViewpoint();
                    return true;
                }
            } else if (keyEvent.key === "C" || keyEvent.key === "F7") {
                this.camera.animated = true;
                return true;
            }
        }
        const ev = toControllerKeyEvent(keyEvent);
        if (this.cameraControlsEnabled && ev && this.getCameraController().onKeyEvent(ev)) {
            this.camera.animated = false;
            return true;
        }
        return false;
    }
    /** Mirrors Scene::onGamepadEvent. */
    onGamepadEvent(_gamepadEvent: GamepadEvent): boolean {
        return false;
    }
    /** Mirrors Scene::onGamepadState. */
    onGamepadState(gamepadState: GamepadState): boolean {
        return this.cameraControlsEnabled ? this.getCameraController().onGamepadState(gamepadState) : false;
    }
    /** Scene::updateSelectedCamera's controller step: moves a non-animated camera; returns whether it changed. */
    updateCamera(nowSeconds?: number): boolean {
        const camera = this.camera;
        if (camera.hasAnimation && camera.animated) return false;
        return this.getCameraController().update(nowSeconds);
    }

    /** Mirrors getGeometryInstanceIDsByType(SDFGrid): one instance per SDF grid, after the meshes. */
    getSDFGridInstanceIDs(): number[] {
        return this.sdfGrids.map((_g, i) => this.sdfInstanceBase + i);
    }

    /** Mirrors findSDFGridIDFromGeometryInstanceID; -1 if the instance is not an SDF grid. */
    findSDFGridIDFromGeometryInstanceID(instanceID: number): number {
        const id = instanceID - this.sdfInstanceBase;
        return id >= 0 && id < this.sdfGrids.length ? id : -1;
    }

    /** The SDF grid instance's world matrix (AnimationController::getGlobalMatrices()[globalMatrixID]). */
    getSDFGridTransform(gridID: number): float4x4 {
        return this.sdfGrids[gridID]!.transform ?? float4x4.identity();
    }

    /**
     * Mirrors updateNodeTransform for an SDF grid instance: rewrites its world and
     * inverse-transpose matrices and drops the SDF acceleration data built from them.
     */
    updateSDFGridTransform(gridID: number, transform: float4x4): void {
        this.sdfGrids[gridID]!.transform = transform;
        const node = this.sdfInstanceBase + gridID;
        const buffer = this.buffers["worldMatrices"];
        if (buffer) {
            buffer.setBlob(new Float32Array(transform.toArray()), node * 64);
            buffer.setBlob(new Float32Array(transpose(inverse(transform, true)).toArray()), (this.invTransposeOffset + node) * 64);
        }
        this.invalidateSDFResources();
    }

    /** Buffers required by a material-aware triangle visibility query. */
    hasTriangleVisibilityData(): boolean {
        return !!this.buffers["bvhNodes"] && !!this.buffers["materialData"] && this.worldBounds !== null;
    }

    getGeometryInstanceCount(): number {
        return this.instanceCount;
    }

    /**
     * Native mesh ID (GeometryInstanceData::geometryID) for each triangle instance.
     * Instances of one mesh share it, unlike the web's one-mesh-per-instance layout.
     */
    getMeshIDs(): Uint32Array {
        return this.meshIDs;
    }

    /**
     * The triangle meshes as passed to the constructor, indexed by geometry instance (mesh instances come first, one
     * mesh per instance). Positions are the bind pose in object space and `transform` is the build-time world matrix;
     * animate() never changes them. Read-only CPU data for samplers that must not depend on the animated pose (e.g.
     * PointCloudLayer); the GPU vertex buffer holds the current pose.
     */
    getTriangleMeshSources(): readonly Readonly<SceneMeshDesc>[] {
        return this.mTriangleMeshSources;
    }

    /** Active triangle meshes including any ObjectEdit-added `user:<name>` meshes (A429). */
    getActiveTriangleMeshes(): readonly Readonly<SceneMeshDesc>[] {
        return this.mActiveTriangleMeshes;
    }

    /** Raster draw data (mirrors Scene::rasterize): buffers + per-mesh indexed draws. */
    getMeshDrawData(): {
        vertexBuffer: Buffer;
        drawIDBuffer: Buffer;
        indexBuffer: Buffer;
        draws: { indexCount: number; firstIndex: number; baseVertex: number; firstInstance: number }[];
    } {
        return {
            vertexBuffer: this.buffers["vertices"]!,
            drawIDBuffer: this.buffers["drawIDs"]!,
            indexBuffer: this.buffers["indices"]!,
            draws: this.ownedHiddenMeshes.size === 0
                ? this.drawList
                : this.drawList.filter((d) => !this.ownedHiddenMeshes.has(d.firstInstance)),
        };
    }
}
