/**
 * Thin-lens model shared by the camera passes: which lens is in effect (the scene camera, or explicit overrides as in
 * DepthOfField), the frame that defines view depth, and the scale of the signed circle of confusion (CoC).
 *
 * For Falcor's thin-lens camera (lens radius A, focal plane at view depth zf) a point at view depth z is imaged as a
 * disc whose radius, in pixels of a frame H pixels high with vertical field of view fovY, is
 *     coc(z) = A * H / (2 tan(fovY / 2)) * (1 / zf - 1 / z) = cocScale * (focusPower - 1 / z).
 * |coc| is DepthOfField's circle of confusion; the sign separates the near field (negative, in front of the focal
 * plane) from the far field (positive, behind it). Written with the focus power 1 / zf (dioptres when depth is in
 * metres) the CoC is linear in the focus, so a focus that varies per pixel stays a simple per-pixel term.
 *
 * View depth follows DepthOfField: z = (posW - camera position) . camera forward, and `farDepth` where posW.w = 0.
 * ThinLens.slang holds the shader side; bindThinLens fills its ThinLens struct.
 */

import type { PropertyValue, Scene, ShaderVar } from "@web-falcor/falcor";
import { cameraFrame } from "../DepthOfField/DepthOfField.js";
import type { PropertyReader } from "./PropertyReader.js";

// A lens radius of 100 scene units is far beyond any physical lens; it leaves room for the exaggerated apertures of
// miniature looks on full-scale scenes (the CoC is clamped by the passes' maxCoC anyway).
const kMaximumApertureRadius = 100;
// One millimetre to a thousand kilometres in metre-scaled scenes: closer focus than any macro lens, farther than any
// set; float32 keeps 1 / z accurate over the whole range.
export const kMinimumDistance = 1e-3;
export const kMaximumDistance = 1e6;
// float32 can hold depths up to 3.4e38; 1e30 is "infinitely far" for the CoC (1 / z underflows the focus power).
const kMaximumFarDepth = 1e30;
// A pinhole field of view must stay strictly between 0 and 180 degrees.
const kMinimumFovYDegrees = 1;
const kMaximumFovYDegrees = 179;
const kRadiansPerDegree = Math.PI / 180;

/** Lens settings a camera pass owns as properties. */
export interface ThinLensSettings {
    /** Take apertureRadius and focalDistance from the scene camera (when there is a scene). */
    readonly useCamera: boolean;
    /** Lens radius in scene units, used when useCamera is false or there is no scene. */
    readonly apertureRadius: number;
    /** View depth of the focal plane in scene units, used when useCamera is false or there is no scene. */
    readonly focalDistance: number;
    /** Vertical field of view in degrees, used only without a scene (the camera's otherwise). */
    readonly fovY: number;
    /** View depth given to pixels without geometry (posW.w = 0). */
    readonly farDepth: number;
}

/** DepthOfField's defaults. */
export const kDefaultThinLens: ThinLensSettings = Object.freeze({
    useCamera: true,
    apertureRadius: 0.05,
    focalDistance: 5,
    fovY: 45,
    farDepth: 1e6,
});

/** Property names of ThinLensSettings, in getProperties order. */
export const kThinLensPropertyNames: readonly string[] = ["useCamera", "apertureRadius", "focalDistance", "fovY", "farDepth"];

/** Validates the lens part of a property update; throws on the first invalid value. */
export function readThinLens(reader: PropertyReader, current: ThinLensSettings): ThinLensSettings {
    return {
        useCamera: reader.boolean("useCamera", current.useCamera),
        apertureRadius: reader.number("apertureRadius", current.apertureRadius, 0, kMaximumApertureRadius),
        focalDistance: reader.number("focalDistance", current.focalDistance, kMinimumDistance, kMaximumDistance),
        fovY: reader.number("fovY", current.fovY, kMinimumFovYDegrees, kMaximumFovYDegrees),
        farDepth: reader.number("farDepth", current.farDepth, kMinimumDistance, kMaximumFarDepth),
    };
}

/** The lens part of getProperties. */
export function thinLensProperties(settings: ThinLensSettings): Record<string, PropertyValue> {
    return {
        useCamera: settings.useCamera,
        apertureRadius: settings.apertureRadius,
        focalDistance: settings.focalDistance,
        fovY: settings.fovY,
        farDepth: settings.farDepth,
    };
}

/** The lens in effect for one frame, in the form the shaders need. */
export interface ResolvedThinLens {
    /** A * H / (2 tan(fovY / 2)): pixels of CoC radius per unit of (focusPower - 1 / depth). */
    readonly cocScale: number;
    /** 1 / focal distance. */
    readonly focusPower: number;
    /** Vertical field of view in radians. */
    readonly fovY: number;
    readonly cameraPosition: readonly number[];
    /** Unit vector along the view axis. */
    readonly cameraForward: readonly number[];
    readonly farDepth: number;
}

/** Resolves the settings against the scene camera for a frame `frameHeight` pixels high. */
export function resolveThinLens(scene: Scene | null, settings: ThinLensSettings, frameHeight: number): ResolvedThinLens {
    const camera = scene?.camera ?? null;
    const fromCamera = settings.useCamera && camera !== null;
    const apertureRadius = fromCamera ? camera.getApertureRadius() : settings.apertureRadius;
    // A scene camera may carry a zero or negative focal distance; clamp it like the property range.
    const focalDistance = fromCamera ? Math.max(camera.getFocalDistance(), kMinimumDistance) : settings.focalDistance;
    const fovY = camera ? camera.getFovY() : settings.fovY * kRadiansPerDegree;
    const [cameraPosition, cameraForward] = cameraFrame(scene);
    return {
        cocScale: (Math.max(apertureRadius, 0) * frameHeight) / (2 * Math.tan(0.5 * fovY)),
        focusPower: 1 / focalDistance,
        fovY,
        cameraPosition,
        cameraForward,
        farDepth: settings.farDepth,
    };
}

/** Fills a ThinLens shader struct (ThinLens.slang). */
export function bindThinLens(variable: ShaderVar, lens: ResolvedThinLens): void {
    variable["cameraPosition"] = [...lens.cameraPosition];
    variable["cocScale"] = lens.cocScale;
    variable["cameraForward"] = [...lens.cameraForward];
    variable["focusPower"] = lens.focusPower;
    variable["farDepth"] = lens.farDepth;
}
