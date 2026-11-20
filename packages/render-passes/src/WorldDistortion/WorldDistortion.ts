/**
 * Shared host side of the world-anchored distortion passes (WorldHeatHaze, WorldShockwave): the graph channels, the
 * composite settings both passes expose (march steps, largest shift, shimmer blur), 3-vector properties, and the
 * camera constants of WorldDistortion.slang (which documents the refraction model).
 *
 * Graph contract of a distortion pass:
 *   inputs : color (linear scene colour), posW (GBufferRaster posW; w = 0 without geometry)
 *   outputs: dst        RGBA32Float  colour seen through the distortion (alpha = color alpha)
 *            offset?    RG32Float    screen shift in pixels (x right, y down); 0 where no ray crosses the volume
 *            deflection? RGBA32Float world-space ray deflection theta in radians (xyz) and the length of the visible
 *                                    ray inside the volume (w)
 * Pixels whose visible ray does not cross the volume copy `color` bit for bit, and so do all pixels without a scene.
 */

import {
    FieldFlags,
    Properties,
    type RenderPassReflection,
    ResourceBindFlags,
    ResourceFormat,
    type Device,
    type PropertyValue,
    type RenderData,
    type Scene,
    type ShaderVar,
    type Texture,
} from "@web-falcor/falcor";
import { addColorOutput, addTexInput, dummyTexture } from "../Stylize/StyleCommon.js";
import type { PropertyReader } from "../Utils/PropertyReader.js";

/** Input and output names of a distortion pass's render-graph node. */
export enum DistortionChannel {
    Color = "color",
    Position = "posW",
    Destination = "dst",
    Offset = "offset",
    Deflection = "deflection",
}

/** A world-space 3-vector property, e.g. a position or a velocity. */
export type WorldVector3 = [number, number, number];

/** Composite settings shared by the distortion passes; see docs/world-heat-haze.md. */
export interface DistortionCompositeSettings {
    /** Midpoint-rule samples per ray interval inside the volume. */
    readonly stepCount: number;
    /** Largest screen shift in pixels; bounds the reach of a refracted lookup. */
    readonly maxOffset: number;
    /** Blur radius in pixels for a ray that crosses the whole volume (0 = off). */
    readonly shimmerBlur: number;
}

// 16 samples resolve the default noise cells (a quarter of a world unit) over a two-unit path; 128 bounds the cost.
const kMaximumStepCount = 128;
// Shifts beyond 64 pixels no longer read as refraction, and every shifted tap is a texture read far from the pixel.
const kMaximumOffsetPixels = 64;
const kMaximumShimmerBlurPixels = 16;

/** Defaults: 16 steps, at most 16 px of shift, no blur. */
export const kDefaultDistortionComposite: DistortionCompositeSettings = Object.freeze({
    stepCount: 16,
    maxOffset: 16,
    shimmerBlur: 0,
});

// Formats of the data outputs: the item renderer reads rg32float and rgba32float.
const kOffsetFormat = ResourceFormat.RG32Float;

/** Validates the composite part of a property update; throws on the first invalid value. */
export function readDistortionComposite(reader: PropertyReader, current: DistortionCompositeSettings): DistortionCompositeSettings {
    return {
        stepCount: reader.integer("stepCount", current.stepCount, 1, kMaximumStepCount),
        maxOffset: reader.number("maxOffset", current.maxOffset, 0, kMaximumOffsetPixels),
        shimmerBlur: reader.number("shimmerBlur", current.shimmerBlur, 0, kMaximumShimmerBlurPixels),
    };
}

/** The composite part of getProperties. */
export function distortionCompositeProperties(settings: DistortionCompositeSettings): Record<string, PropertyValue> {
    return { stepCount: settings.stepCount, maxOffset: settings.maxOffset, shimmerBlur: settings.shimmerBlur };
}

/**
 * Splits an update into the 3-vector properties named in `vectorNames` and the rest, which goes to a PropertyReader
 * (the shared reader on this base has no 3-vector read; its unknown-name check still covers everything else).
 */
export function splitVectorProperties(
    properties: Properties,
    vectorNames: readonly string[],
): { vectors: ReadonlyMap<string, PropertyValue>; scalars: Properties } {
    const vectors = new Map<string, PropertyValue>();
    const scalars = new Properties();
    for (const [name, value] of properties.entries()) {
        if (vectorNames.includes(name)) vectors.set(name, value);
        else scalars.set(name, value);
    }
    return { vectors, scalars };
}

/** A 3-vector property with every component in [minimum, maximum], worded like PropertyReader's errors. */
export function readVector3(
    passName: string,
    vectors: ReadonlyMap<string, PropertyValue>,
    name: string,
    current: WorldVector3,
    minimum: number,
    maximum: number,
): WorldVector3 {
    const value = vectors.get(name);
    if (value === undefined) return [current[0], current[1], current[2]];
    const valid =
        Array.isArray(value) &&
        value.length === 3 &&
        value.every(
            (component) => typeof component === "number" && Number.isFinite(component) && component >= minimum && component <= maximum,
        );
    if (!valid) {
        throw new Error(
            `${passName}: property '${name}' must be three finite numbers, each in [${minimum}, ${maximum}], got ${JSON.stringify(value)}`,
        );
    }
    return [value[0] as number, value[1] as number, value[2] as number];
}

/** Declares the distortion graph contract (see the file comment). */
export function reflectDistortionPass(
    reflection: RenderPassReflection,
    width: number,
    height: number,
    destinationDescription: string,
): void {
    addTexInput(reflection, DistortionChannel.Color, "Linear scene colour");
    addTexInput(reflection, DistortionChannel.Position, "Scene world position (GBufferRaster posW; w = 0 without geometry)");
    addColorOutput(reflection, DistortionChannel.Destination, destinationDescription, width, height);
    reflection
        .addOutput(DistortionChannel.Offset, "Screen shift in pixels (x right, y down)")
        .texture2D(width, height)
        .format(kOffsetFormat)
        .bindFlags(ResourceBindFlags.UnorderedAccess | ResourceBindFlags.ShaderResource)
        .flags(FieldFlags.Optional);
    addColorOutput(
        reflection,
        DistortionChannel.Deflection,
        "World-space ray deflection in radians (xyz), visible ray length inside the volume (w)",
        width,
        height,
        true,
    );
}

/** The textures of one execution; undefined when a required one is missing. */
export interface DistortionTextures {
    readonly color: Texture;
    readonly position: Texture;
    readonly destination: Texture;
    readonly offset: Texture | undefined;
    readonly deflection: Texture | undefined;
}

/** Fetches the graph textures and checks that every one matches the output size (the kernels address them by pixel). */
export function distortionTextures(passName: string, renderData: RenderData): DistortionTextures | undefined {
    const color = renderData.getTexture(DistortionChannel.Color);
    const position = renderData.getTexture(DistortionChannel.Position);
    const destination = renderData.getTexture(DistortionChannel.Destination);
    if (!color || !position || !destination) return undefined;
    const offset = renderData.getTexture(DistortionChannel.Offset);
    const deflection = renderData.getTexture(DistortionChannel.Deflection);
    for (const texture of [color, position, offset, deflection]) {
        if (texture && (texture.width !== destination.width || texture.height !== destination.height)) {
            throw new Error(
                `${passName}: an input or output is ${texture.width}x${texture.height} but dst is ${destination.width}x${destination.height}`,
            );
        }
    }
    return { color, position, destination, offset, deflection };
}

/** Binds the textures of WorldDistortion's graph contract; unconnected outputs get per-slot placeholders. */
export function bindDistortionTextures(device: Device, root: ShaderVar, passName: string, textures: DistortionTextures): void {
    root["gColor"] = textures.color;
    root["gPosW"] = textures.position;
    root["gOutput"] = textures.destination;
    root["gOffset"] = textures.offset ?? dummyTexture(device, `${passName}:out:offset`);
    root["gDeflection"] = textures.deflection ?? dummyTexture(device, `${passName}:out:deflection`);
}

/** Fills a DistortionView shader struct from the scene camera (or marks the frame camera-less). */
export function bindDistortionView(
    variable: ShaderVar,
    scene: Scene | null,
    width: number,
    height: number,
    composite: DistortionCompositeSettings,
): void {
    const camera = scene?.camera.getData();
    const u: WorldVector3 = camera ? [camera.cameraU.x, camera.cameraU.y, camera.cameraU.z] : [1, 0, 0];
    const v: WorldVector3 = camera ? [camera.cameraV.x, camera.cameraV.y, camera.cameraV.z] : [0, 1, 0];
    const w: WorldVector3 = camera ? [camera.cameraW.x, camera.cameraW.y, camera.cameraW.z] : [0, 0, -1];
    variable["cameraPosition"] = camera ? [camera.posW.x, camera.posW.y, camera.posW.z] : [0, 0, 0];
    variable["focalPixels"] = (0.5 * height * Math.hypot(...w)) / Math.hypot(...v);
    variable["cameraU"] = u;
    variable["hasCamera"] = camera ? 1 : 0;
    variable["cameraV"] = v;
    variable["maxOffset"] = composite.maxOffset;
    variable["cameraW"] = w;
    variable["shimmerBlur"] = composite.shimmerBlur;
    variable["screenRight"] = normalized(u);
    variable["frameDim"] = [width, height];
    variable["screenUp"] = normalized(v);
}

function normalized(vector: WorldVector3): WorldVector3 {
    const length = Math.hypot(...vector);
    return [vector[0] / length, vector[1] / length, vector[2] / length];
}
