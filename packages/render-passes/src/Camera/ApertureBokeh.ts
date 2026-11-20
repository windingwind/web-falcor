/**
 * ApertureBokeh: thin-lens depth of field whose bokeh takes the shape of the aperture, with a defocused foreground that
 * spreads over sharp background and a defocused background kept off sharp foreground. It complements DepthOfField
 * (a single normalised circular gather, which lets sharp pixels swallow foreground blur) with a signed circle of
 * confusion, a two-layer composite and shaped apertures: a disc, an n-blade iris, or the vertical ovals of anamorphic
 * lenses (as in The Grand Budapest Hotel or Star Trek, 2009).
 *
 * The lens and CoC follow DepthOfField (ThinLens.ts): the scene camera's apertureRadius and focalDistance, or explicit
 * overrides; view depth from posW. The CoC can instead come from a CoC field (FocusField.ts), e.g. SpatialFocusField's
 * tilted or split focus, connected to `cocField`; the lens properties are then unused. Four dispatches per frame:
 *  1. BokehCoc     : the CoC field, signed CoC and view depth per pixel (skipped when `cocField` is connected);
 *  2. BokehPrepare : the scatter source (colour with optional highlight emphasis, CoC clamped to maxCoC) and the
 *                    largest CoC of every 16 x 16 tile;
 *  3. BokehDilate  : the gather reach of every tile;
 *  4. BokehGather  : scatter-as-gather into a veil (defocused foreground) and a background layer (BokehGather.cs.slang
 *                    documents the layer rules), composited with the veil's coverage as opacity.
 * The gather visits every pixel within reach, so the tap budget is about pi (maxCoC + 0.5)^2 per pixel where the
 * frame is defocused (maxCoC 16: about 860) and one tap where no footprint reaches.
 *
 * Inputs : color    (linear HDR)
 *          posW     (GBufferRaster posW; w = 0 where there is no geometry; needed unless cocField is connected)
 *          cocField (optional CoC field, RG32Float: r = signed CoC in pixels, g = view depth)
 * Output : dst      (RGBA32Float; alpha = color alpha)
 */

import {
    ComputePass,
    Properties,
    RenderPass,
    RenderPassReflection,
    ResourceBindFlags,
    ResourceFormat,
    getFormatBytesPerBlock,
    registerRenderPass,
    type CompileData,
    type Device,
    type RenderContext,
    type RenderData,
    type ShaderVar,
    type Texture,
} from "@web-falcor/falcor";
import { addColorOutput, addTexInput } from "../Stylize/StyleCommon.js";
import { CocFieldKernel, kCocFieldFormat, kUniformFocusField } from "./FocusField.js";
import { PropertyReader } from "./PropertyReader.js";
import {
    kDefaultThinLens,
    kThinLensPropertyNames,
    readThinLens,
    resolveThinLens,
    thinLensProperties,
    type ThinLensSettings,
} from "./ThinLens.js";

const kPassName = "ApertureBokeh";
const kPrepareShader = "RenderPasses/Camera/BokehPrepare.cs.slang";
const kDilateShader = "RenderPasses/Camera/BokehDilate.cs.slang";
const kGatherShader = "RenderPasses/Camera/BokehGather.cs.slang";

// Mirrors kTileSize in BokehTiling.slang (the thread-group edge of the prepare and gather kernels).
const kTileSize = 16;
// The gather cost grows with maxCoC^2: 64 pixels is about 13000 taps per defocused pixel, the most we allow.
const kMaximumCoC = 64;
// Real photographic and cine irises have 5 to 9 blades. Mirrors kMaxBlades in ApertureFootprint.slang.
const kMinimumBladeCount = 5;
const kMaximumBladeCount = 9;
const kMaximumRotationDegrees = 360;
// Anamorphic lenses squeeze 1.33x to 2x; up to 4x leaves room for stylised looks.
const kMaximumAnamorphicSqueeze = 4;
// Emphasis multiplies highlight energy by up to 1 + gain; 8 already turns faint highlights into dominant discs.
const kMaximumHighlightGain = 8;
// The threshold divides the emphasis ramp, so it must stay positive; 65504 is the largest half-float HDR value.
const kMinimumHighlightThreshold = 1e-3;
const kMaximumHighlightThreshold = 65504;
const kRadiansPerDegree = Math.PI / 180;

// The scatter source keeps full float precision (like the CoC field): the in-focus pass-through is bit exact.
const kScatterSourceFormat = ResourceFormat.RGBA32Float;
const kTileFormat = ResourceFormat.R32Float;

/** Shape of the lens aperture, which is the shape of every bokeh footprint. Values mirror kShape* in ApertureFootprint.slang. */
export enum ApertureShape {
    /** A round aperture: circular bokeh. */
    Disc = 0,
    /** An iris of bladeCount straight blades: regular polygons, rotated by `rotation`. */
    Polygon = 1,
    /** An anamorphic lens: ovals anamorphicSqueeze times taller than wide (rotated by `rotation`). */
    Anamorphic = 2,
}

/** ApertureShapeParams in ApertureFootprint.slang. */
interface ApertureShapeConstants {
    readonly kind: ApertureShape;
    readonly bladeCount: number;
    readonly areaPerSquaredRadius: number;
    readonly polygonGaugeScale: number;
    readonly axisX: readonly [number, number];
    readonly axisY: readonly [number, number];
    readonly squeeze: number;
    readonly bladeNormals: readonly (readonly number[])[];
}

/** Textures the pass owns, sized to the frame. */
interface BokehTargets {
    /** Only when the pass computes the CoC itself (no `cocField` input). */
    readonly cocField: Texture | null;
    readonly scatterSource: Texture;
    readonly tileMax: Texture;
    readonly tileReach: Texture;
}

/** Thin-lens depth of field with shaped bokeh, near-field spread and far-field occlusion; see the file comment. */
export class ApertureBokeh extends RenderPass {
    private mLens: ThinLensSettings = kDefaultThinLens;
    /** Largest CoC radius in pixels; bounds the gather. */
    private mMaxCoC = 16;
    private mShape = ApertureShape.Disc;
    private mBladeCount = 6;
    /** Degrees, counter-clockwise; at 0 a polygon has a vertex at the top and an anamorphic oval stands upright. */
    private mRotation = 0;
    private mAnamorphicSqueeze = 2;
    // A modest default: highlights at twice the threshold scatter 1.5x their energy once defocused by 2.5 px or more.
    private mHighlightGain = 0.5;
    private mHighlightThreshold = 1;

    private readonly mCocKernel: CocFieldKernel;
    private mPreparePass: ComputePass | null = null;
    private mDilatePass: ComputePass | null = null;
    private mGatherPass: ComputePass | null = null;
    private mTargets: BokehTargets | null = null;

    constructor(device: Device, properties: Properties) {
        super(device);
        this.mCocKernel = new CocFieldKernel(device);
        this.setProperties(properties);
    }

    /** Validates the whole update before applying any of it; an invalid value throws and keeps the previous state. */
    override setProperties(properties: Properties): void {
        const reader = new PropertyReader(kPassName, properties);
        reader.rejectUnknown(kPropertyNames);
        const lens = readThinLens(reader, this.mLens);
        const maxCoC = reader.number("maxCoC", this.mMaxCoC, 1, kMaximumCoC);
        const shape = reader.enumeration("shape", ApertureShape, this.mShape);
        const bladeCount = reader.integer("bladeCount", this.mBladeCount, kMinimumBladeCount, kMaximumBladeCount);
        const rotation = reader.number("rotation", this.mRotation, -kMaximumRotationDegrees, kMaximumRotationDegrees);
        const squeeze = reader.number("anamorphicSqueeze", this.mAnamorphicSqueeze, 1, kMaximumAnamorphicSqueeze);
        const highlightGain = reader.number("highlightGain", this.mHighlightGain, 0, kMaximumHighlightGain);
        const highlightThreshold = reader.number(
            "highlightThreshold",
            this.mHighlightThreshold,
            kMinimumHighlightThreshold,
            kMaximumHighlightThreshold,
        );
        this.mLens = lens;
        this.mMaxCoC = maxCoC;
        this.mShape = shape;
        this.mBladeCount = bladeCount;
        this.mRotation = rotation;
        this.mAnamorphicSqueeze = squeeze;
        this.mHighlightGain = highlightGain;
        this.mHighlightThreshold = highlightThreshold;
    }

    /** Every property, enums by name; feeding it back to setProperties is a no-op. */
    override getProperties(): Properties {
        return new Properties({
            ...thinLensProperties(this.mLens),
            maxCoC: this.mMaxCoC,
            shape: ApertureShape[this.mShape]!,
            bladeCount: this.mBladeCount,
            rotation: this.mRotation,
            anamorphicSqueeze: this.mAnamorphicSqueeze,
            highlightGain: this.mHighlightGain,
            highlightThreshold: this.mHighlightThreshold,
        });
    }

    /** Bytes of GPU memory owned by the pass (the per-frame working textures). */
    get allocatedBytes(): number {
        if (!this.mTargets) return 0;
        return ownedTextures(this.mTargets).reduce((total, texture) => total + textureBytes(texture), 0);
    }

    /** Releases the working textures; the pass stays usable and recreates them on its next execute. */
    dispose(context: RenderContext): void {
        this.releaseTargets(context);
    }

    override reflect(compileData: CompileData): RenderPassReflection {
        const reflection = new RenderPassReflection();
        addTexInput(reflection, "color", "Linear HDR color");
        addTexInput(reflection, "posW", "World position (GBufferRaster posW; w = 0 without geometry); unused with cocField", true);
        addTexInput(reflection, "cocField", "CoC field (RG32Float: signed CoC in pixels, view depth), e.g. SpatialFocusField", true);
        addColorOutput(reflection, "dst", "Color with shaped-aperture depth of field", ...compileData.defaultTexDims);
        return reflection;
    }

    override execute(context: RenderContext, renderData: RenderData): void {
        const color = renderData.getTexture("color");
        const destination = renderData.getTexture("dst");
        if (!color || !destination) return;
        const position = renderData.getTexture("posW") ?? null;
        const suppliedCocField = renderData.getTexture("cocField") ?? null;
        if (!position && !suppliedCocField) throw new Error(`${kPassName}: connect posW (thin-lens CoC) or cocField (a CoC field)`);
        validateInputSizes(destination, [color, position, suppliedCocField]);
        if (suppliedCocField && suppliedCocField.format !== kCocFieldFormat) {
            throw new Error(
                `${kPassName}: cocField must be ${ResourceFormat[kCocFieldFormat]}, got ${ResourceFormat[suppliedCocField.format]}`,
            );
        }

        const targets = this.prepareTargets(context, destination.width, destination.height, suppliedCocField === null);
        let cocField = suppliedCocField;
        if (!cocField) {
            cocField = targets.cocField!;
            const lens = resolveThinLens(this.scene, this.mLens, destination.height);
            this.mCocKernel.execute(context, position!, cocField, lens, kUniformFocusField);
        }
        this.prepareScatterSource(context, color, cocField, targets);
        this.dilateTiles(context, targets);
        this.gather(context, color, cocField, targets, destination);
    }

    /** BokehPrepare.cs.slang: scattered colour and clamped CoC per pixel, largest CoC per tile. */
    private prepareScatterSource(context: RenderContext, color: Texture, cocField: Texture, targets: BokehTargets): void {
        this.mPreparePass ??= ComputePass.create(this.device, { path: kPrepareShader });
        const root = this.mPreparePass.getRootVar();
        const constants = root["CB"];
        constants["gFrameDim"] = [color.width, color.height];
        constants["gMaxCoC"] = this.mMaxCoC;
        constants["gHighlightGain"] = this.mHighlightGain;
        constants["gHighlightThreshold"] = this.mHighlightThreshold;
        root["gColor"] = color;
        root["gCocField"] = cocField;
        root["gScatterSource"] = targets.scatterSource;
        root["gTileMax"] = targets.tileMax;
        this.mPreparePass.execute(context, color.width, color.height);
    }

    /** BokehDilate.cs.slang: the gather reach of every tile. */
    private dilateTiles(context: RenderContext, targets: BokehTargets): void {
        this.mDilatePass ??= ComputePass.create(this.device, { path: kDilateShader });
        const root = this.mDilatePass.getRootVar();
        const tileWidth = targets.tileMax.width;
        const tileHeight = targets.tileMax.height;
        root["CB"]["gTileDim"] = [tileWidth, tileHeight];
        root["CB"]["gTileSearchRadius"] = tileSearchRadius(this.mMaxCoC);
        root["gTileMax"] = targets.tileMax;
        root["gTileReach"] = targets.tileReach;
        this.mDilatePass.execute(context, tileWidth, tileHeight);
    }

    /** BokehGather.cs.slang: the two-layer scatter-as-gather and composite. */
    private gather(context: RenderContext, color: Texture, cocField: Texture, targets: BokehTargets, destination: Texture): void {
        this.mGatherPass ??= ComputePass.create(this.device, { path: kGatherShader });
        const root = this.mGatherPass.getRootVar();
        root["CB"]["gFrameDim"] = [destination.width, destination.height];
        bindApertureShape(
            root["CB"]["gAperture"],
            apertureShapeConstants(this.mShape, this.mBladeCount, this.mRotation, this.mAnamorphicSqueeze),
        );
        root["gColor"] = color;
        root["gScatterSource"] = targets.scatterSource;
        root["gCocField"] = cocField;
        root["gTileReach"] = targets.tileReach;
        root["gDestination"] = destination;
        this.mGatherPass.execute(context, destination.width, destination.height);
    }

    /** The working textures for a frame size; reallocated when the size changes or the CoC source switches. */
    private prepareTargets(context: RenderContext, width: number, height: number, ownsCocField: boolean): BokehTargets {
        const current = this.mTargets;
        const sameSize = current?.scatterSource.width === width && current.scatterSource.height === height;
        if (current && sameSize && (current.cocField !== null) === ownsCocField) return current;
        this.releaseTargets(context);
        const tileWidth = Math.ceil(width / kTileSize);
        const tileHeight = Math.ceil(height / kTileSize);
        const create = (textureWidth: number, textureHeight: number, format: ResourceFormat): Texture =>
            this.device.createTexture2D(
                textureWidth,
                textureHeight,
                format,
                1,
                1,
                undefined,
                ResourceBindFlags.ShaderResource | ResourceBindFlags.UnorderedAccess,
            );
        this.mTargets = {
            cocField: ownsCocField ? create(width, height, kCocFieldFormat) : null,
            scatterSource: create(width, height, kScatterSourceFormat),
            tileMax: create(tileWidth, tileHeight, kTileFormat),
            tileReach: create(tileWidth, tileHeight, kTileFormat),
        };
        return this.mTargets;
    }

    private releaseTargets(context: RenderContext): void {
        if (!this.mTargets) return;
        // Recorded commands may still reference the textures; submit before destroying them.
        context.submit();
        for (const texture of ownedTextures(this.mTargets)) texture.destroy();
        this.mTargets = null;
    }
}

/**
 * The shape constants for the gather. Polygon vertices sit at 90 deg + rotation + k * 360 deg / n on the unit circle
 * (y up), so their edge normals lie halfway between, and the edges are cos(pi / n) from the centre.
 */
function apertureShapeConstants(
    shape: ApertureShape,
    bladeCount: number,
    rotationDegrees: number,
    squeeze: number,
): ApertureShapeConstants {
    const rotation = rotationDegrees * kRadiansPerDegree;
    const halfSector = Math.PI / bladeCount;
    const bladeNormals: number[][] = [];
    for (let blade = 0; blade < kMaximumBladeCount; blade++) {
        const angle = 0.5 * Math.PI + rotation + (2 * blade + 1) * halfSector;
        bladeNormals.push(blade < bladeCount ? [Math.cos(angle), Math.sin(angle), 0, 0] : [0, 0, 0, 0]);
    }
    const areaPerSquaredRadius = {
        [ApertureShape.Disc]: Math.PI,
        [ApertureShape.Polygon]: 0.5 * bladeCount * Math.sin(2 * halfSector),
        [ApertureShape.Anamorphic]: Math.PI / squeeze,
    }[shape];
    return {
        kind: shape,
        bladeCount,
        areaPerSquaredRadius,
        polygonGaugeScale: 1 / Math.cos(halfSector),
        axisX: [Math.cos(rotation), Math.sin(rotation)],
        axisY: [-Math.sin(rotation), Math.cos(rotation)],
        squeeze,
        bladeNormals,
    };
}

/** Fills an ApertureShapeParams shader struct. */
function bindApertureShape(variable: ShaderVar, constants: ApertureShapeConstants): void {
    variable["kind"] = constants.kind;
    variable["bladeCount"] = constants.bladeCount;
    variable["areaPerSquaredRadius"] = constants.areaPerSquaredRadius;
    variable["polygonGaugeScale"] = constants.polygonGaugeScale;
    variable["axisX"] = [...constants.axisX];
    variable["axisY"] = [...constants.axisY];
    variable["squeeze"] = constants.squeeze;
    variable["bladeNormals"] = constants.bladeNormals.map((normal) => [...normal]);
}

/**
 * Neighbour tiles BokehDilate searches per axis: tiles k apart have nearest pixel centres k * 16 - 15 pixels apart, and
 * a footprint reaches at most maxCoC + 0.5 pixels (the coverage ramp).
 */
function tileSearchRadius(maxCoC: number): number {
    return Math.max(Math.ceil((maxCoC + 0.5 + (kTileSize - 1)) / kTileSize) - 1, 0);
}

function ownedTextures(targets: BokehTargets): Texture[] {
    return [targets.cocField, targets.scatterSource, targets.tileMax, targets.tileReach].filter((texture) => texture !== null);
}

function textureBytes(texture: Texture): number {
    return texture.width * texture.height * getFormatBytesPerBlock(texture.format);
}

/** Every connected input must match the output size: the kernels address all of them by the same pixel. */
function validateInputSizes(destination: Texture, inputs: readonly (Texture | null)[]): void {
    for (const input of inputs) {
        if (!input) continue;
        if (input.width !== destination.width || input.height !== destination.height) {
            throw new Error(
                `${kPassName}: an input is ${input.width}x${input.height} but the output is ${destination.width}x${destination.height}`,
            );
        }
    }
}

const kPropertyNames: readonly string[] = [
    ...kThinLensPropertyNames,
    "maxCoC",
    "shape",
    "bladeCount",
    "rotation",
    "anamorphicSqueeze",
    "highlightGain",
    "highlightThreshold",
];

registerRenderPass(kPassName, (device, properties) => new ApertureBokeh(device, properties), {
    desc: "Thin-lens depth of field with disc, polygon or anamorphic bokeh, near-field spread and far-field occlusion",
});
