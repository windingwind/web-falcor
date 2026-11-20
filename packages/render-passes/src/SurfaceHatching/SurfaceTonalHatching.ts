/**
 * SurfaceTonalHatching (D04): inked hatching whose stroke density follows the lighting tone and whose strokes are
 * attached to the surface, so they stay put on a moving, skinned body and do not swim under a camera orbit (the inked
 * hatching of Spider-Man: Into the Spider-Verse or Teenage Mutant Ninja Turtles: Mutant Mayhem). Unlike screen-space
 * hatching textures, the strokes live in UV space.
 *
 * Per pixel, the V-buffer hit is decoded with the H06 hook (evalSurfaceFrameFromPackedHit / evalSurfaceFrameFromHit
 * in SurfaceAnchors/SurfaceFrame.slang). The darkness comes from the luminance of the lit `color` input through a
 * named tone curve with exposure and contrast. The strokes come from a procedural tonal art map (TonalArtMap.ts /
 * .slang, after Praun et al. 2001): nested stroke sets per tone level, cross-hatching from level 2, the two levels
 * around the tone blended. Stroke directions are functions of the rotated UV coordinate, not of the H06 tangent: on
 * skinned meshes that tangent is the per-triangle UV gradient and jumps between triangles, while the UV map is
 * continuous. The stroke octave is chosen from the per-pixel UV footprint (differences of the texture coordinate to
 * the neighbouring V-buffer pixels of the same instance) and blended between two octaves, so strokes keep about
 * `strokeSpacing` pixels apart and `lineWidth` pixels wide at any distance without popping.
 *
 * Scope: tone-driven hatching only. It is not a general line-width field (D01 LineWidthField is reserved), has no
 * boiling or time-jittered lines (D02 SurfaceBoilingLines is reserved) and keeps no persistent stroke objects
 * (D06 PersistentSurfaceStrokes is reserved). Deterministic; no history, no time input.
 *
 * Inputs : color (linear lit colour, e.g. a path-traced beauty or DeferredLighting color);
 *          vbuffer (GBufferRaster / VBufferRaster vbuffer of the same frame and size).
 * Outputs: dst (RGBA32Float; alpha = color alpha);
 *          inkMask (optional, RGBA32Float): (ink, darkness, primary octave, 1) on hatched pixels, 0 elsewhere.
 */

import {
    ComputePass,
    Properties,
    RenderPass,
    RenderPassReflection,
    registerRenderPass,
    type CompileData,
    type Device,
    type RenderContext,
    type RenderData,
    type Scene,
    type ShaderVar,
    type Texture,
} from "@web-falcor/falcor";
import { addColorOutput, addTexInput, dummyTexture } from "../Stylize/StyleCommon.js";
import { PropertyReader } from "../Utils/PropertyReader.js";
import { HatchingToneCurve, type HatchingColor, type HatchingStrokeSettings, type HatchingToneSettings } from "./TonalArtMap.js";

const kPassName = "SurfaceTonalHatching";
const kShaderFile = "RenderPasses/SurfaceHatching/SurfaceTonalHatching.cs.slang";
const kPassThroughShaderFile = "RenderPasses/SurfaceHatching/HatchingPassThrough.cs.slang";

// 2^16 = 65536x: beyond it the tone is clipped for any input that is not already black or white.
const kMaximumExposure = 16;
// Contrast 4 already maps tones 0.375 .. 0.625 onto the full range.
const kMaximumContrast = 4;
// Blank paper plus 1 .. 7 inked levels; Praun et al. use 6 tones. Above 8 neighbouring levels differ by one row or less.
const kMinimumLevelCount = 2;
const kMaximumLevelCount = 8;
// A full turn either way; angles outside it repeat a direction already reachable.
const kMaximumAngleDegrees = 360;
// Below 2 px rows merge into grey; above 64 px a full level is too sparse to read as a tone.
const kMinimumStrokeSpacing = 2;
const kMaximumStrokeSpacing = 64;
// The box filter integrates to the stroke width only from 1 px on; strokes wider than the spacing are clamped (see below).
const kMinimumLineWidth = 1;
const kMaximumLineWidth = 16;
// Seeds are uint32 (WebFalcor SeededNoise).
const kMaximumSeed = 0xffffffff;
// Colours are linear RGB; 65504 is the largest half-float value, so HDR ink or paper stays representable downstream.
const kMaximumColorComponent = 65504;
const kRadiansPerDegree = Math.PI / 180;

/** Every parameter of the pass; HatchingToneSettings and HatchingStrokeSettings feed the CPU reference directly. */
export interface SurfaceTonalHatchingSettings extends HatchingToneSettings, HatchingStrokeSettings {
    /** 0 = identity (dst = color bit for bit), 1 = full hatching. */
    readonly strength: number;
    /** Linear RGB colour of the strokes. */
    readonly inkColor: HatchingColor;
    /** Linear RGB colour of the paper. */
    readonly paperColor: HatchingColor;
    /** How much of the lit colour is replaced by the paper colour (0 = strokes over the lit colour). */
    readonly paperMix: number;
}

/** Defaults: six tones on the sRGB-encoded luminance, 45 / -45 degree strokes 1.5 px wide and 6 px apart. */
export const kDefaultSurfaceTonalHatching: SurfaceTonalHatchingSettings = {
    strength: 1,
    toneCurve: HatchingToneCurve.Srgb,
    exposure: 0,
    contrast: 1,
    levelCount: 6,
    angle: 45,
    crossAngle: -45,
    strokeSpacing: 6,
    lineWidth: 1.5,
    irregularity: 0.5,
    seed: 0,
    inkColor: [0.02, 0.02, 0.03],
    paperColor: [1, 0.97, 0.9],
    paperMix: 0,
};

/** Parses a colour property: three finite numbers in [0, 65504] (linear RGB). */
export function parseHatchingColor(value: unknown): HatchingColor {
    const valid =
        Array.isArray(value) &&
        value.length === 3 &&
        value.every(
            (component) =>
                typeof component === "number" && Number.isFinite(component) && component >= 0 && component <= kMaximumColorComponent,
        );
    if (!valid) throw new Error(`expected three finite numbers in [0, ${kMaximumColorComponent}] (linear RGB)`);
    return [value[0] as number, value[1] as number, value[2] as number];
}

/**
 * Reads and validates one update against `current`; throws on any invalid value, unknown name, or a lineWidth wider
 * than strokeSpacing (the shader visits two rows on each side of the nearest one, which covers strokes up to one
 * spacing wide at the densest octave blend, where rows are half the spacing apart).
 */
export function readSurfaceTonalHatchingSettings(
    properties: Properties,
    current: SurfaceTonalHatchingSettings,
): SurfaceTonalHatchingSettings {
    const reader = new PropertyReader(kPassName, properties);
    const settings: SurfaceTonalHatchingSettings = {
        strength: reader.number("strength", current.strength, 0, 1),
        toneCurve: reader.enumeration("toneCurve", current.toneCurve, HatchingToneCurve),
        exposure: reader.number("exposure", current.exposure, -kMaximumExposure, kMaximumExposure),
        contrast: reader.number("contrast", current.contrast, 0, kMaximumContrast),
        levelCount: reader.integer("levelCount", current.levelCount, kMinimumLevelCount, kMaximumLevelCount),
        angle: reader.number("angle", current.angle, -kMaximumAngleDegrees, kMaximumAngleDegrees),
        crossAngle: reader.number("crossAngle", current.crossAngle, -kMaximumAngleDegrees, kMaximumAngleDegrees),
        strokeSpacing: reader.number("strokeSpacing", current.strokeSpacing, kMinimumStrokeSpacing, kMaximumStrokeSpacing),
        lineWidth: reader.number("lineWidth", current.lineWidth, kMinimumLineWidth, kMaximumLineWidth),
        irregularity: reader.number("irregularity", current.irregularity, 0, 1),
        seed: reader.integer("seed", current.seed, 0, kMaximumSeed),
        inkColor: reader.structured("inkColor", current.inkColor, parseHatchingColor),
        paperColor: reader.structured("paperColor", current.paperColor, parseHatchingColor),
        paperMix: reader.number("paperMix", current.paperMix, 0, 1),
    };
    reader.rejectUnknown();
    if (settings.lineWidth > settings.strokeSpacing) {
        throw new Error(`${kPassName}: lineWidth (${settings.lineWidth}) must not exceed strokeSpacing (${settings.strokeSpacing})`);
    }
    return settings;
}

/** Tone-driven hatching attached to the surface's UV map; see the file comment. */
export class SurfaceTonalHatching extends RenderPass {
    private mSettings: SurfaceTonalHatchingSettings = kDefaultSurfaceTonalHatching;
    private mKernel: ComputePass | null = null;
    private mKernelKey = "";
    private mPassThroughKernel: ComputePass | null = null;

    constructor(device: Device, properties: Properties) {
        super(device);
        this.setProperties(properties);
    }

    /** Validates the whole update before applying any of it; an invalid value throws and keeps the previous state. */
    override setProperties(properties: Properties): void {
        this.mSettings = readSurfaceTonalHatchingSettings(properties, this.mSettings);
    }

    /** Every property, the tone curve by name; feeding it back to setProperties is a no-op. */
    override getProperties(): Properties {
        const settings = this.mSettings;
        return new Properties({
            strength: settings.strength,
            toneCurve: HatchingToneCurve[settings.toneCurve]!,
            exposure: settings.exposure,
            contrast: settings.contrast,
            levelCount: settings.levelCount,
            angle: settings.angle,
            crossAngle: settings.crossAngle,
            strokeSpacing: settings.strokeSpacing,
            lineWidth: settings.lineWidth,
            irregularity: settings.irregularity,
            seed: settings.seed,
            inkColor: [...settings.inkColor],
            paperColor: [...settings.paperColor],
            paperMix: settings.paperMix,
        });
    }

    /** The validated settings, as the CPU reference (TonalArtMap.ts) takes them. */
    get settings(): SurfaceTonalHatchingSettings {
        return this.mSettings;
    }

    override reflect(compileData: CompileData): RenderPassReflection {
        const reflection = new RenderPassReflection();
        const [width, height] = compileData.defaultTexDims;
        addTexInput(reflection, "color", "Linear lit colour whose luminance drives the tone");
        addTexInput(reflection, "vbuffer", "V-buffer (GBufferRaster / VBufferRaster vbuffer) of the same frame");
        addColorOutput(reflection, "dst", "Colour with surface-attached tonal hatching", width, height);
        addColorOutput(reflection, "inkMask", "(ink, darkness, primary octave, 1) on hatched pixels, 0 elsewhere", width, height, true);
        return reflection;
    }

    override setScene(scene: Scene | null): void {
        super.setScene(scene);
        this.mKernel = null;
        this.mKernelKey = "";
    }

    override execute(context: RenderContext, renderData: RenderData): void {
        const color = renderData.getTexture("color");
        const vbuffer = renderData.getTexture("vbuffer");
        const destination = renderData.getTexture("dst");
        if (!color || !vbuffer || !destination) return;
        validateSizes(destination, [color, vbuffer]);
        const inkMask = renderData.getTexture("inkMask") ?? dummyTexture(this.device, "out:inkMask");
        if (!this.scene) {
            this.passThrough(context, color, destination, inkMask);
            return;
        }
        const kernel = this.prepareKernel(this.scene);
        const root = kernel.getRootVar();
        this.scene.bindShaderData(root);
        bindHatchingConstants(root["HatchingCB"]!, this.mSettings, destination);
        root["gColor"] = color;
        root["gVBuffer"] = vbuffer;
        root["gDestination"] = destination;
        root["gInkMask"] = inkMask;
        kernel.execute(context, destination.width, destination.height);
    }

    /** The hatching kernel for the scene's defines; rebuilt when they change. */
    private prepareKernel(scene: Scene): ComputePass {
        const defines = scene.getSceneDefines();
        const key = defines.key();
        if (this.mKernel && this.mKernelKey === key) return this.mKernel;
        this.mKernel = ComputePass.create(this.device, { path: kShaderFile, csEntry: "main", defines });
        this.mKernelKey = key;
        return this.mKernel;
    }

    /** Without a scene there is no surface: dst = color, inkMask = 0. */
    private passThrough(context: RenderContext, color: Texture, destination: Texture, inkMask: Texture): void {
        this.mPassThroughKernel ??= ComputePass.create(this.device, { path: kPassThroughShaderFile });
        const root = this.mPassThroughKernel.getRootVar();
        root["PassThroughCB"]!["gFrameDim"] = [destination.width, destination.height];
        root["gColor"] = color;
        root["gDestination"] = destination;
        root["gInkMask"] = inkMask;
        this.mPassThroughKernel.execute(context, destination.width, destination.height);
    }
}

/** Fills HatchingCB (SurfaceTonalHatching.cs.slang), including its HatchingToneParams and HatchingStrokeParams. */
function bindHatchingConstants(constants: ShaderVar, settings: SurfaceTonalHatchingSettings, destination: Texture): void {
    constants["gFrameDim"] = [destination.width, destination.height];
    constants["gStrength"] = settings.strength;
    constants["gPaperMix"] = settings.paperMix;
    constants["gInkColor"] = [...settings.inkColor];
    constants["gPaperColor"] = [...settings.paperColor];
    const tone = constants["gTone"]!;
    tone["curve"] = settings.toneCurve;
    tone["exposureScale"] = Math.pow(2, settings.exposure);
    tone["contrast"] = settings.contrast;
    const strokes = constants["gStrokes"]!;
    strokes["primaryAlong"] = directionInUv(settings.angle);
    strokes["crossAlong"] = directionInUv(settings.crossAngle);
    strokes["levelCount"] = settings.levelCount;
    strokes["strokeSpacing"] = settings.strokeSpacing;
    strokes["lineWidth"] = settings.lineWidth;
    strokes["irregularity"] = settings.irregularity;
    strokes["seed"] = settings.seed;
}

/** (cos, sin) of an angle in degrees: the stroke direction in UV space. */
function directionInUv(angleDegrees: number): [number, number] {
    const angle = angleDegrees * kRadiansPerDegree;
    return [Math.cos(angle), Math.sin(angle)];
}

/** Inputs and the output must share one size: the kernel addresses all of them by the same pixel. */
function validateSizes(destination: Texture, inputs: readonly Texture[]): void {
    for (const input of inputs) {
        if (input.width !== destination.width || input.height !== destination.height) {
            throw new Error(
                `${kPassName}: an input is ${input.width}x${input.height} but the output is ${destination.width}x${destination.height}`,
            );
        }
    }
}

registerRenderPass(kPassName, (device, properties) => new SurfaceTonalHatching(device, properties), {
    desc: "Tone-driven hatching attached to the surface UVs (nested tonal art map), stable on skinned meshes and under camera motion",
});
