/**
 * KHR_animation_pointer targets understood by the glTF importer.
 *
 * The extension replaces a channel's `node`/`path` target with a JSON pointer into the glTF document:
 *  - `/nodes/{i}/(translation|rotation|scale|weights)` -> ordinary node / morph channels.
 *  - `/extensions/KHR_lights_punctual/lights/{i}/...` -> light property tracks (LightAnimation.ts).
 *  - `/cameras/{i}/...` -> camera property tracks (PointerAnimation.ts).
 *  - `/materials/{i}/...` -> material property tracks (PointerAnimation.ts).
 * Any other pointer is reported as unsupported so the importer can warn once and skip the channel.
 */

import { AnimatedLightProperty } from "../Animation/LightAnimation.js";
import { AnimatedCameraProperty, AnimatedMaterialProperty } from "../Animation/PointerAnimation.js";

/** Node paths a pointer may address; identical to the core glTF channel paths. */
export type PointerNodePath = "translation" | "rotation" | "scale" | "weights";

/** The decoded meaning of one animation pointer. */
export type AnimationPointerTarget =
    | { readonly kind: "node"; readonly node: number; readonly path: PointerNodePath }
    | { readonly kind: "light"; readonly light: number; readonly property: AnimatedLightProperty }
    | { readonly kind: "camera"; readonly camera: number; readonly property: AnimatedCameraProperty }
    | { readonly kind: "material"; readonly material: number; readonly property: AnimatedMaterialProperty }
    | { readonly kind: "unsupported"; readonly pointer: string };

// RFC 6901 pointers as written by glTF exporters; array indices are decimal without leading signs.
const kNodePointer = /^\/nodes\/(\d+)\/(translation|rotation|scale|weights)$/;
const kLightPointer = /^\/extensions\/KHR_lights_punctual\/lights\/(\d+)\/(color|intensity|spot\/innerConeAngle|spot\/outerConeAngle)$/;
const kCameraPointer = /^\/cameras\/(\d+)\/(perspective\/(?:yfov|aspectRatio|znear|zfar)|orthographic\/(?:xmag|ymag|znear|zfar))$/;
const kMaterialPointer =
    /^\/materials\/(\d+)\/(pbrMetallicRoughness\/(?:baseColorFactor|metallicFactor|roughnessFactor)|emissiveFactor|alphaCutoff|extensions\/KHR_materials_emissive_strength\/emissiveStrength|extensions\/KHR_materials_ior\/ior|extensions\/KHR_materials_transmission\/transmissionFactor)$/;

const kLightPropertyBySuffix: Readonly<Record<string, AnimatedLightProperty>> = {
    color: AnimatedLightProperty.Color,
    intensity: AnimatedLightProperty.Intensity,
    "spot/innerConeAngle": AnimatedLightProperty.InnerConeAngle,
    "spot/outerConeAngle": AnimatedLightProperty.OuterConeAngle,
};

const kCameraPropertyBySuffix: Readonly<Record<string, AnimatedCameraProperty>> = {
    "perspective/yfov": AnimatedCameraProperty.PerspectiveYfov,
    "perspective/aspectRatio": AnimatedCameraProperty.PerspectiveAspectRatio,
    "perspective/znear": AnimatedCameraProperty.PerspectiveZnear,
    "perspective/zfar": AnimatedCameraProperty.PerspectiveZfar,
    "orthographic/xmag": AnimatedCameraProperty.OrthographicXmag,
    "orthographic/ymag": AnimatedCameraProperty.OrthographicYmag,
    "orthographic/znear": AnimatedCameraProperty.OrthographicZnear,
    "orthographic/zfar": AnimatedCameraProperty.OrthographicZfar,
};

const kMaterialPropertyBySuffix: Readonly<Record<string, AnimatedMaterialProperty>> = {
    "pbrMetallicRoughness/baseColorFactor": AnimatedMaterialProperty.BaseColorFactor,
    "pbrMetallicRoughness/metallicFactor": AnimatedMaterialProperty.MetallicFactor,
    "pbrMetallicRoughness/roughnessFactor": AnimatedMaterialProperty.RoughnessFactor,
    emissiveFactor: AnimatedMaterialProperty.EmissiveFactor,
    "extensions/KHR_materials_emissive_strength/emissiveStrength": AnimatedMaterialProperty.EmissiveStrength,
    alphaCutoff: AnimatedMaterialProperty.AlphaCutoff,
    "extensions/KHR_materials_ior/ior": AnimatedMaterialProperty.Ior,
    "extensions/KHR_materials_transmission/transmissionFactor": AnimatedMaterialProperty.TransmissionFactor,
};

/** Decodes a KHR_animation_pointer `pointer` string. */
export function parseAnimationPointer(pointer: string): AnimationPointerTarget {
    const node = kNodePointer.exec(pointer);
    if (node) return { kind: "node", node: Number(node[1]), path: node[2] as PointerNodePath };
    const light = kLightPointer.exec(pointer);
    if (light) return { kind: "light", light: Number(light[1]), property: kLightPropertyBySuffix[light[2]!]! };
    const camera = kCameraPointer.exec(pointer);
    if (camera) return { kind: "camera", camera: Number(camera[1]), property: kCameraPropertyBySuffix[camera[2]!]! };
    const material = kMaterialPointer.exec(pointer);
    if (material) return { kind: "material", material: Number(material[1]), property: kMaterialPropertyBySuffix[material[2]!]! };
    return { kind: "unsupported", pointer };
}
