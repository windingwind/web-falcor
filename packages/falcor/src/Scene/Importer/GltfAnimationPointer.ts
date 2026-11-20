/**
 * KHR_animation_pointer targets understood by the glTF importer.
 *
 * The extension replaces a channel's `node`/`path` target with a JSON pointer into the glTF document. Node
 * transforms and morph weights map onto the importer's ordinary channels; KHR_lights_punctual color, intensity and
 * spot cone angles become light property tracks (LightAnimation.ts). Any other pointer (materials, cameras, ...) is
 * reported as unsupported so the importer can warn once and skip the channel instead of failing the import.
 */

import { AnimatedLightProperty } from "../Animation/LightAnimation.js";

/** Node paths a pointer may address; identical to the core glTF channel paths. */
export type PointerNodePath = "translation" | "rotation" | "scale" | "weights";

/** The decoded meaning of one animation pointer. */
export type AnimationPointerTarget =
    | { readonly kind: "node"; readonly node: number; readonly path: PointerNodePath }
    | { readonly kind: "light"; readonly light: number; readonly property: AnimatedLightProperty }
    | { readonly kind: "unsupported"; readonly pointer: string };

// RFC 6901 pointers as written by glTF exporters; array indices are decimal without leading signs.
const kNodePointer = /^\/nodes\/(\d+)\/(translation|rotation|scale|weights)$/;
const kLightPointer = /^\/extensions\/KHR_lights_punctual\/lights\/(\d+)\/(color|intensity|spot\/innerConeAngle|spot\/outerConeAngle)$/;

const kLightPropertyBySuffix: Readonly<Record<string, AnimatedLightProperty>> = {
    color: AnimatedLightProperty.Color,
    intensity: AnimatedLightProperty.Intensity,
    "spot/innerConeAngle": AnimatedLightProperty.InnerConeAngle,
    "spot/outerConeAngle": AnimatedLightProperty.OuterConeAngle,
};

/** Decodes a KHR_animation_pointer `pointer` string. */
export function parseAnimationPointer(pointer: string): AnimationPointerTarget {
    const node = kNodePointer.exec(pointer);
    if (node) return { kind: "node", node: Number(node[1]), path: node[2] as PointerNodePath };
    const light = kLightPointer.exec(pointer);
    if (light) return { kind: "light", light: Number(light[1]), property: kLightPropertyBySuffix[light[2]!]! };
    return { kind: "unsupported", pointer };
}
