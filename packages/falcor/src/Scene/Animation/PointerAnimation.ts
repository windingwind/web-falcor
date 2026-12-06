/**
 * Animated camera and material properties driven by keyframe tracks
 * (glTF KHR_animation_pointer targeting `/cameras/{i}/...` and `/materials/{i}/...`).
 * Mirrors LightAnimation.ts: each track samples via SceneAnimation's `sampleKeyframes`
 * on top of the authored static values and folds its time range into Scene animation.
 */

import { float3, float4 } from "../../Utils/Math/Vector.js";
import { sampleKeyframes, type KeyframeInterpolation } from "./SceneAnimation.js";

/** glTF camera properties drivable via KHR_animation_pointer (`/cameras/{i}/...`). */
export enum AnimatedCameraProperty {
    PerspectiveYfov = "perspective/yfov",
    PerspectiveAspectRatio = "perspective/aspectRatio",
    PerspectiveZnear = "perspective/znear",
    PerspectiveZfar = "perspective/zfar",
    OrthographicXmag = "orthographic/xmag",
    OrthographicYmag = "orthographic/ymag",
    OrthographicZnear = "orthographic/znear",
    OrthographicZfar = "orthographic/zfar",
}

/** One keyframe track of one camera property (times in seconds, ascending; always SCALAR). */
export interface CameraPropertyTrack {
    readonly property: AnimatedCameraProperty;
    readonly times: Float32Array;
    /** Flattened values; CUBICSPLINE stores [inTangent, value, outTangent] per key. */
    readonly values: Float32Array;
    readonly interp: KeyframeInterpolation;
}

/** Authored static camera parameters plus the KHR_animation_pointer tracks overriding them. */
export interface CameraPropertyAnimation {
    readonly perspective?: {
        readonly yfov: number;
        readonly aspectRatio?: number;
        readonly znear: number;
        readonly zfar: number;
    };
    readonly orthographic?: {
        readonly xmag: number;
        readonly ymag: number;
        readonly znear: number;
        readonly zfar: number;
    };
    readonly tracks: readonly CameraPropertyTrack[];
}

/** Sampled camera parameters at one animation timestamp. */
export interface SampledCameraProperties {
    readonly yfov?: number;
    readonly aspectRatio?: number;
    readonly orthographic?: { readonly xmag: number; readonly ymag: number };
    readonly depthRange?: readonly [number, number];
}

/** Throws when a camera track's value count does not match its key count and interpolation. */
export function validateCameraPropertyTrack(track: CameraPropertyTrack): void {
    const blocksPerKey = track.interp === "CUBICSPLINE" ? 3 : 1;
    const expected = track.times.length * blocksPerKey;
    if (track.times.length === 0 || track.values.length !== expected) {
        throw new Error(
            `Camera '${track.property}' track has ${track.values.length} values for ${track.times.length} keys (expected ${expected})`,
        );
    }
}

/** Samples every camera property track at `time` (seconds) on top of the authored values. */
export function sampleCameraProperties(animation: CameraPropertyAnimation, time: number): SampledCameraProperties {
    if (animation.orthographic) {
        let xmag = animation.orthographic.xmag;
        let ymag = animation.orthographic.ymag;
        let znear = animation.orthographic.znear;
        let zfar = animation.orthographic.zfar;
        for (const track of animation.tracks) {
            const v = sampleKeyframes(track.times, track.values, 1, track.interp, time)[0]!;
            switch (track.property) {
                case AnimatedCameraProperty.OrthographicXmag:
                    if (v > 0) xmag = v;
                    break;
                case AnimatedCameraProperty.OrthographicYmag:
                    if (v > 0) ymag = v;
                    break;
                case AnimatedCameraProperty.OrthographicZnear:
                    if (v > 0) znear = v;
                    break;
                case AnimatedCameraProperty.OrthographicZfar:
                    if (v > 0) zfar = v;
                    break;
            }
        }
        return {
            orthographic: { xmag: Math.max(xmag, 1e-4), ymag: Math.max(ymag, 1e-4) },
            depthRange: [Math.max(znear, 1e-5), Math.max(zfar, znear + 1e-4)],
        };
    }

    const p = animation.perspective ?? { yfov: Math.PI / 4, znear: 0.1, zfar: 1000 };
    let yfov = p.yfov;
    let aspectRatio = p.aspectRatio;
    let znear = p.znear;
    let zfar = p.zfar;
    for (const track of animation.tracks) {
        const v = sampleKeyframes(track.times, track.values, 1, track.interp, time)[0]!;
        switch (track.property) {
            case AnimatedCameraProperty.PerspectiveYfov:
                yfov = Math.min(Math.max(v, 1e-3), Math.PI - 1e-3);
                break;
            case AnimatedCameraProperty.PerspectiveAspectRatio:
                if (v > 0) aspectRatio = v;
                break;
            case AnimatedCameraProperty.PerspectiveZnear:
                if (v > 0) znear = v;
                break;
            case AnimatedCameraProperty.PerspectiveZfar:
                if (v > 0) zfar = v;
                break;
        }
    }
    return {
        yfov,
        ...(aspectRatio !== undefined ? { aspectRatio } : {}),
        depthRange: [Math.max(znear, 1e-5), Math.max(zfar, znear + 1e-4)],
    };
}

/** First and last key time over all camera property tracks. */
export function cameraPropertyTimeRange(animation: CameraPropertyAnimation): { start: number; end: number } {
    let start = Infinity;
    let end = 0;
    for (const track of animation.tracks) {
        start = Math.min(start, track.times[0]!);
        end = Math.max(end, track.times[track.times.length - 1]!);
    }
    return { start: Number.isFinite(start) ? start : 0, end };
}

/** glTF material properties drivable via KHR_animation_pointer (`/materials/{i}/...`). */
export enum AnimatedMaterialProperty {
    BaseColorFactor = "pbrMetallicRoughness/baseColorFactor",
    MetallicFactor = "pbrMetallicRoughness/metallicFactor",
    RoughnessFactor = "pbrMetallicRoughness/roughnessFactor",
    EmissiveFactor = "emissiveFactor",
    EmissiveStrength = "extensions/KHR_materials_emissive_strength/emissiveStrength",
    AlphaCutoff = "alphaCutoff",
    Ior = "extensions/KHR_materials_ior/ior",
    TransmissionFactor = "extensions/KHR_materials_transmission/transmissionFactor",
}

const kMaterialPropertyComponents: Readonly<Record<AnimatedMaterialProperty, number>> = {
    [AnimatedMaterialProperty.BaseColorFactor]: 4,
    [AnimatedMaterialProperty.MetallicFactor]: 1,
    [AnimatedMaterialProperty.RoughnessFactor]: 1,
    [AnimatedMaterialProperty.EmissiveFactor]: 3,
    [AnimatedMaterialProperty.EmissiveStrength]: 1,
    [AnimatedMaterialProperty.AlphaCutoff]: 1,
    [AnimatedMaterialProperty.Ior]: 1,
    [AnimatedMaterialProperty.TransmissionFactor]: 1,
};

/** Components per keyframe value for one animated material property. */
export function materialPropertyComponents(property: AnimatedMaterialProperty): number {
    return kMaterialPropertyComponents[property];
}

/** One keyframe track of one material property (times in seconds, ascending). */
export interface MaterialPropertyTrack {
    readonly property: AnimatedMaterialProperty;
    readonly times: Float32Array;
    /** Flattened values; CUBICSPLINE stores [inTangent, value, outTangent] per key. */
    readonly values: Float32Array;
    readonly interp: KeyframeInterpolation;
}

/** Authored static material values plus the KHR_animation_pointer tracks overriding them. */
export interface MaterialPropertyAnimation {
    readonly baseColor: readonly [number, number, number, number];
    readonly opaque: boolean;
    /** True for KHR_materials_unlit: baseColorFactor drives basic.emissive while basic.baseColor.rgb stays 0. */
    readonly unlit?: boolean;
    readonly metallic: number;
    readonly roughness: number;
    readonly emissive: readonly [number, number, number];
    readonly emissiveStrength: number;
    readonly alphaCutoff: number;
    readonly ior: number;
    readonly transmissionFactor?: number;
    readonly tracks: readonly MaterialPropertyTrack[];
}

/** Sampled material values at one animation timestamp. */
export interface SampledMaterialProperties {
    readonly baseColor: float4;
    readonly metallic: number;
    readonly roughness: number;
    readonly emissive: float3;
    readonly emissiveFactor: number;
    readonly isEmissive: boolean;
    readonly alphaThreshold: number;
    readonly ior: number;
    readonly specularTransmission?: number;
}

/** Throws when a material track's value count does not match its key count and interpolation. */
export function validateMaterialPropertyTrack(track: MaterialPropertyTrack): void {
    const blocksPerKey = track.interp === "CUBICSPLINE" ? 3 : 1;
    const expected = track.times.length * blocksPerKey * materialPropertyComponents(track.property);
    if (track.times.length === 0 || track.values.length !== expected) {
        throw new Error(
            `Material '${track.property}' track has ${track.values.length} values for ${track.times.length} keys (expected ${expected})`,
        );
    }
}

const clamp01 = (v: number) => Math.min(Math.max(v, 0), 1);

/** Samples every material property track at `time` (seconds) on top of the authored values. */
export function sampleMaterialProperties(animation: MaterialPropertyAnimation, time: number): SampledMaterialProperties {
    let baseColor: readonly number[] = animation.baseColor;
    let metallic = animation.metallic;
    let roughness = animation.roughness;
    let emissive: readonly number[] = animation.emissive;
    let emissiveStrength = animation.emissiveStrength;
    let alphaCutoff = animation.alphaCutoff;
    let ior = animation.ior;
    let transmissionFactor = animation.transmissionFactor;

    for (const track of animation.tracks) {
        const val = sampleKeyframes(track.times, track.values, materialPropertyComponents(track.property), track.interp, time);
        switch (track.property) {
            case AnimatedMaterialProperty.BaseColorFactor:
                baseColor = val;
                break;
            case AnimatedMaterialProperty.MetallicFactor:
                metallic = clamp01(val[0]!);
                break;
            case AnimatedMaterialProperty.RoughnessFactor:
                roughness = clamp01(val[0]!);
                break;
            case AnimatedMaterialProperty.EmissiveFactor:
                emissive = val;
                break;
            case AnimatedMaterialProperty.EmissiveStrength:
                emissiveStrength = Math.max(0, val[0]!);
                break;
            case AnimatedMaterialProperty.AlphaCutoff:
                alphaCutoff = clamp01(val[0]!);
                break;
            case AnimatedMaterialProperty.Ior:
                ior = Math.max(1.0, val[0]!);
                break;
            case AnimatedMaterialProperty.TransmissionFactor:
                transmissionFactor = clamp01(val[0]!);
                break;
        }
    }

    if (animation.unlit) {
        // Preserve buildUnlitMaterial semantics: visible color lives in basic.emissive (factor 1, header.emissive = false),
        // basic.baseColor carries (0, 0, 0, alpha), and metallic/roughness stay (1, 1) with no active BSDF lobes.
        return {
            baseColor: new float4(0, 0, 0, animation.opaque ? 1 : clamp01(baseColor[3]!)),
            metallic: 1,
            roughness: 1,
            emissive: new float3(Math.max(0, baseColor[0]!), Math.max(0, baseColor[1]!), Math.max(0, baseColor[2]!)),
            emissiveFactor: 1,
            isEmissive: false,
            alphaThreshold: alphaCutoff,
            ior,
        };
    }

    const er = Math.max(0, emissive[0]!);
    const eg = Math.max(0, emissive[1]!);
    const eb = Math.max(0, emissive[2]!);
    const isEmissive = emissiveStrength > 0 && (er > 0 || eg > 0 || eb > 0);
    return {
        baseColor: new float4(
            Math.max(0, baseColor[0]!),
            Math.max(0, baseColor[1]!),
            Math.max(0, baseColor[2]!),
            animation.opaque ? 1 : clamp01(baseColor[3]!),
        ),
        metallic,
        roughness,
        emissive: new float3(er, eg, eb),
        emissiveFactor: emissiveStrength,
        isEmissive,
        alphaThreshold: alphaCutoff,
        ior,
        ...(transmissionFactor !== undefined ? { specularTransmission: transmissionFactor } : {}),
    };
}

/** First and last key time over all material property tracks. */
export function materialPropertyTimeRange(animation: MaterialPropertyAnimation): { start: number; end: number } {
    let start = Infinity;
    let end = 0;
    for (const track of animation.tracks) {
        start = Math.min(start, track.times[0]!);
        end = Math.max(end, track.times[track.times.length - 1]!);
    }
    return { start: Number.isFinite(start) ? start : 0, end };
}
