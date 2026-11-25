/**
 * ParticleEmitterBindings: the emitter-binding hook as a render pass. It draws the particles of one emitter that is
 * bound to a point, a box volume, the surface of a mesh instance or the transform of a scene instance (node binding),
 * as a colour + depth layer for DepthComposite, the same layer contract as ParticleLayer.
 *
 * ParticleLayer integrates its particles frame by frame (a history, re-seeded at cuts); this pass extends it with
 * bound emitters whose state is a pure function of the explicit `time` and the seeds (ParticleEmitter.ts): continuous
 * emission plus burst events with their own seeds, the emitter's local wind and drag in closed form, and soft depth
 * fade. Any time renders directly, after any other frames or on a fresh graph with the same bits, and the particles of
 * a mesh-surface or node-bound emitter follow the instance's current pose. The particle evaluation
 * (ParticleEmitterEvaluator) and the splat target are shared with the effects built on the hook.
 *
 * Each particle is a soft disc sprite, profile (1 - s^2)^2, of world diameter lerp(size, sizeEnd, life) x
 * 2^(sizeVariation (2u - 1)) (life = age / lifetime), at least kMinimumParticleSpriteRadius pixels with its coverage scaled down
 * then, at most maxSpriteRadius; colour lerp(colour, colourEnd, life) x brightness; opacity faded in over the first
 * `fadeIn` and out over the last `fadeOut` of the life. Samples are depth-tested per pixel against posW with a soft
 * fade over `softDepthFade` world units in front of the surface (a hard test at 0).
 *
 * Identity: no particles (rate 0 and no bursts) or opacity 0 gives an empty layer, which DepthComposite passes through
 * bit for bit.
 *
 * Inputs : posW? (scene world position); records? (external simulator records, in place of the emitter)
 * Outputs: color (premultiplied rgb radiance, coverage a), depth (r = nearest particle view depth) (RGBA32Float)
 * Cost   : one thread per slot for the evaluation, one per slot for the splat (at most (2 maxSpriteRadius + 1)^2 pixels
 *          each); MeshSurface adds one thread per triangle and a serial prefix sum over the triangles.
 */

import {
    ComputePass,
    FieldFlags,
    ResourceBindFlags,
    Properties,
    RenderPass,
    RenderPassReflection,
    registerRenderPass,
    seededUniform,
    type Buffer,
    type CompileData,
    type Device,
    type PropertyValue,
    type RenderContext,
    type RenderData,
    type Texture,
} from "@web-falcor/falcor";
import { addColorOutput, addTexInput, dummyTexture } from "../Stylize/StyleCommon.js";
import { PropertyReader, type Vector3 } from "../Utils/PropertyReader.js";
import {
    kDefaultParticleEmitter,
    kFirstRenderStream,
    kParticleRecordBytes,
    particleEmitterProperties,
    readParticleEmitterSettings,
    type ParticleEmitterSettings,
    type ParticleRecordData,
} from "./ParticleEmitter.js";
import { ParticleEmitterEvaluator } from "./ParticleEmitterEvaluator.js";
import { ParticleSplatTarget } from "./ParticleSplatTarget.js";
import { bindParticleView, particleView, particleToPixel, particleViewDepth, type ParticleView } from "./ParticleView.js";

const kPassName = "ParticleEmitterBindings";
const kShaderFile = "RenderPasses/Particles/ParticleEmitterBindings.cs.slang";

/** Compute entry points of ParticleEmitterBindings.cs.slang, in frame order. */
enum Kernel {
    ClearAccumulators = "clearAccumulators",
    Splat = "splat",
    Resolve = "resolve",
}

/** How the particles look (the sprite part of the pass properties). */
export interface ParticleSpriteSettings {
    /** World diameter at birth. */
    readonly size: number;
    /** World diameter at the end of the life. */
    readonly sizeEnd: number;
    /** Octaves of the log-uniform per-particle size spread. */
    readonly sizeVariation: number;
    /** Linear RGB colour at birth and at the end of the life. */
    readonly colour: Vector3;
    readonly colourEnd: Vector3;
    /** Multiplier of the colour (emitted radiance scale of the layer). */
    readonly brightness: number;
    /** Peak coverage of a sprite in [0, 1]. */
    readonly opacity: number;
    /** Shares of the life over which the opacity fades in (start) and out (end); fadeIn + fadeOut <= 1. */
    readonly fadeIn: number;
    readonly fadeOut: number;
    /** Depth range (world units) in front of a surface over which particles fade out; 0 = hard depth test. */
    readonly softDepthFade: number;
    /** Largest sprite radius in pixels; bounds the cost of near particles. */
    readonly maxSpriteRadius: number;
    /** Particles nearer to the camera than this view depth are not drawn (world units). */
    readonly near: number;
}

/** Defaults: warm sparks of 3 cm shrinking to 1 cm, a short fade at both ends, a 5 cm soft depth fade. */
export const kDefaultParticleSprite: ParticleSpriteSettings = Object.freeze({
    size: 0.03,
    sizeEnd: 0.01,
    sizeVariation: 0.5,
    colour: [1, 0.8, 0.5] as Vector3,
    colourEnd: [1, 0.3, 0.1] as Vector3,
    brightness: 1,
    opacity: 1,
    fadeIn: 0.05,
    fadeOut: 0.3,
    softDepthFade: 0.05,
    maxSpriteRadius: 16,
    near: 0.05,
});

// ---- sprite property ranges ----

const kMaximumSize = 10;
// Four octaves either way spans a factor of 256 between the smallest and the largest particle.
const kMaximumSizeVariation = 4;
// Colour x brightness is accumulated in 16.16 fixed point; 64 leaves room for about 1000 full sprites per pixel.
const kMaximumBrightness = 64;
const kMaximumSoftDepthFade = 100;
const kMinimumSpriteRadiusBound = 1;
const kMaximumSpriteRadiusBound = 32;
const kMinimumNear = 1e-3;
const kMaximumNear = 10;

/** Smallest sprite radius in pixels: a smaller particle is drawn at this radius with its coverage scaled down. */
export const kMinimumParticleSpriteRadius = 0.75;
/** H09 identity stream of the per-particle size factor; mirrors kStreamSize in ParticleEmitterBindings.cs.slang. */
const kStreamSize = kFirstRenderStream;

/** Reads every sprite property present in `reader`. */
export function readParticleSpriteSettings(reader: PropertyReader, current: ParticleSpriteSettings): ParticleSpriteSettings {
    const settings: ParticleSpriteSettings = {
        size: reader.number("size", current.size, 0, kMaximumSize),
        sizeEnd: reader.number("sizeEnd", current.sizeEnd, 0, kMaximumSize),
        sizeVariation: reader.number("sizeVariation", current.sizeVariation, 0, kMaximumSizeVariation),
        colour: reader.vector3("colour", current.colour, 0, 1),
        colourEnd: reader.vector3("colourEnd", current.colourEnd, 0, 1),
        brightness: reader.number("brightness", current.brightness, 0, kMaximumBrightness),
        opacity: reader.number("opacity", current.opacity, 0, 1),
        fadeIn: reader.number("fadeIn", current.fadeIn, 0, 1),
        fadeOut: reader.number("fadeOut", current.fadeOut, 0, 1),
        softDepthFade: reader.number("softDepthFade", current.softDepthFade, 0, kMaximumSoftDepthFade),
        maxSpriteRadius: reader.number("maxSpriteRadius", current.maxSpriteRadius, kMinimumSpriteRadiusBound, kMaximumSpriteRadiusBound),
        near: reader.number("near", current.near, kMinimumNear, kMaximumNear),
    };
    if (settings.fadeIn + settings.fadeOut > 1) {
        throw new Error(`${kPassName}: fadeIn + fadeOut must be at most 1, got ${settings.fadeIn} + ${settings.fadeOut}`);
    }
    return settings;
}

/** The sprite settings as pass properties. */
export function particleSpriteProperties(settings: ParticleSpriteSettings): Record<string, PropertyValue> {
    return { ...settings, colour: [...settings.colour], colourEnd: [...settings.colourEnd] };
}

/** A particle's sprite on screen (pixel coordinates, y down). */
export interface ParticleSprite {
    readonly center: [number, number];
    readonly depth: number;
    /** Projected particle radius r (pixels), before the minimum. */
    readonly projectedRadius: number;
    /** Sprite radius R (pixels). */
    readonly radius: number;
    /** Weight at the centre (before the depth test). */
    readonly peakWeight: number;
    /** Radiance per unit weight (colour x brightness). */
    readonly radiance: Vector3;
}

/** The sprite of a live record as ParticleEmitterBindings.cs.slang draws it, or null when it is culled. */
export function particleSprite(settings: ParticleSpriteSettings, view: ParticleView, record: ParticleRecordData): ParticleSprite | null {
    if (!(record.lifetime > 0)) return null;
    const depth = particleViewDepth(view, record.position);
    if (depth < settings.near) return null;
    const life = Math.min(Math.max(record.age / record.lifetime, 0), 1);
    const sizeFactor = 2 ** (settings.sizeVariation * (2 * seededUniform(record.identity, 0, kStreamSize) - 1));
    const diameter = (settings.size + (settings.sizeEnd - settings.size) * life) * sizeFactor;
    const projectedRadius = (0.5 * diameter * view.focalPixels) / depth;
    const radius = Math.min(Math.max(projectedRadius, kMinimumParticleSpriteRadius), settings.maxSpriteRadius);
    const center = particleToPixel(view, record.position);
    const margin = radius + 1;
    if (center[0] < -margin || center[1] < -margin || center[0] > view.width + margin || center[1] > view.height + margin) return null;
    const sizeRatio = Math.min(1, (projectedRadius * projectedRadius) / (radius * radius));
    return {
        center,
        depth,
        projectedRadius,
        radius,
        peakWeight: settings.opacity * particleLifeFade(settings, life) * sizeRatio,
        radiance: [0, 1, 2].map(
            (channel) =>
                (settings.colour[channel]! + (settings.colourEnd[channel]! - settings.colour[channel]!) * life) * settings.brightness,
        ) as Vector3,
    };
}

/** Opacity factor of the fade-in and fade-out at life share `life`. */
export function particleLifeFade(settings: ParticleSpriteSettings, life: number): number {
    const fadeIn = settings.fadeIn > 0 ? Math.min(life / settings.fadeIn, 1) : 1;
    const fadeOut = settings.fadeOut > 0 ? Math.min((1 - life) / settings.fadeOut, 1) : 1;
    return Math.max(fadeIn * fadeOut, 0);
}

/** Emitter-bound particles as a colour + depth layer; see the file comment. */
export class ParticleEmitterBindings extends RenderPass {
    private mEmitter: ParticleEmitterSettings = kDefaultParticleEmitter;
    private mSprite: ParticleSpriteSettings = kDefaultParticleSprite;
    private readonly mKernels = new Map<Kernel, ComputePass>();
    private readonly mEvaluator: ParticleEmitterEvaluator;
    private readonly mTarget: ParticleSplatTarget;
    private mExternalRecords: Buffer | null = null;

    constructor(device: Device, properties: Properties) {
        super(device);
        this.mEvaluator = new ParticleEmitterEvaluator(device, kPassName);
        this.mTarget = new ParticleSplatTarget(device, kPassName);
        this.setProperties(properties);
    }

    /** Validates the whole update before applying any of it; an invalid value throws and keeps the previous settings. */
    override setProperties(properties: Properties): void {
        const reader = new PropertyReader(kPassName, properties);
        const emitter = readParticleEmitterSettings(reader, this.mEmitter);
        const sprite = readParticleSpriteSettings(reader, this.mSprite);
        reader.rejectUnknown();
        this.mEmitter = emitter;
        this.mSprite = sprite;
    }

    /** Every property, enums by name; feeding it back to setProperties is a no-op. */
    override getProperties(): Properties {
        return new Properties({ ...particleEmitterProperties(this.mEmitter), ...particleSpriteProperties(this.mSprite) });
    }

    /** The emitter settings (read-only). */
    get emitter(): ParticleEmitterSettings {
        return this.mEmitter;
    }

    /** The sprite settings (read-only). */
    get sprite(): ParticleSpriteSettings {
        return this.mSprite;
    }

    /** Sets the evaluation time in seconds; the same as setProperties({ time }). */
    setTime(seconds: number): void {
        this.setProperties(new Properties({ time: seconds }));
    }

    /** The particle records of the last frame (ParticleRecord, kParticleRecordBytes per slot), for tests and tools. */
    get records(): Buffer | null {
        return this.mExternalRecords ?? this.mEvaluator.records;
    }

    /** Slots evaluated in the last frame. */
    get slotCount(): number {
        return this.mExternalRecords ? this.mExternalRecords.size / kParticleRecordBytes : this.mEvaluator.slotCount;
    }

    /** Triangle area prefix sums of the last MeshSurface frame, for tests. */
    get triangleCdf(): Buffer | null {
        return this.mEvaluator.triangleCdf;
    }

    override reflect(compileData: CompileData): RenderPassReflection {
        const reflection = new RenderPassReflection();
        const [width, height] = compileData.defaultTexDims;
        addTexInput(reflection, "posW", "Scene world position (depth test and soft depth fade)", true);
        reflection
            .addInput("records", "Optional ParticleRecord buffer from a simulator")
            .rawBuffer(0)
            .bindFlags(ResourceBindFlags.ShaderResource)
            .flags(FieldFlags.Optional);
        addColorOutput(reflection, "color", "Particle layer: radiance (rgb, premultiplied), coverage (a)", width, height);
        addColorOutput(reflection, "depth", "Nearest particle view depth (r)", width, height, true);
        return reflection;
    }

    override execute(context: RenderContext, renderData: RenderData): void {
        const color = renderData.getTexture("color");
        if (!color) return;
        const width = color.width;
        const height = color.height;
        const posW = renderData.getTexture("posW");
        const external = renderData.getBuffer("records");
        if (external && external.size % kParticleRecordBytes !== 0) {
            throw new Error(`${kPassName}: records must contain whole ParticleRecord entries.`);
        }
        this.mExternalRecords = external ?? null;
        const records = external ?? this.mEvaluator.evaluate(context, this.scene, this.mEmitter);
        const slots = this.slotCount;
        this.mTarget.prepare(width, height);

        const bindings: KernelBindings = {
            view: particleView(this.scene, width, height),
            hasPosW: !!posW,
            posW: posW ?? dummyTexture(this.device),
            color,
            depth: renderData.getTexture("depth") ?? dummyTexture(this.device, "out:depth"),
            records,
            slots,
        };
        this.run(context, Kernel.ClearAccumulators, bindings, width, height);
        // Without a camera there is nothing to project the particles with: the layer stays empty.
        if (slots > 0 && this.mSprite.opacity > 0 && this.scene) this.run(context, Kernel.Splat, bindings, slots, 1);
        this.run(context, Kernel.Resolve, bindings, width, height);
    }

    private run(context: RenderContext, kernel: Kernel, bindings: KernelBindings, x: number, y: number): void {
        let pass = this.mKernels.get(kernel);
        if (!pass) {
            pass = ComputePass.create(this.device, { path: kShaderFile, csEntry: kernel });
            this.mKernels.set(kernel, pass);
        }
        const root = pass.getRootVar();
        const constants = root["CB"]!;
        bindParticleView(constants["gView"]!, bindings.view, bindings.hasPosW);
        const sprite = this.mSprite;
        constants["gSlotCount"] = bindings.slots;
        constants["gSize"] = sprite.size;
        constants["gSizeEnd"] = sprite.sizeEnd;
        constants["gSizeVariation"] = sprite.sizeVariation;
        constants["gColour"] = sprite.colour.map((channel) => channel * sprite.brightness);
        constants["gColourEnd"] = sprite.colourEnd.map((channel) => channel * sprite.brightness);
        constants["gOpacity"] = sprite.opacity;
        constants["gFadeIn"] = sprite.fadeIn;
        constants["gFadeOut"] = sprite.fadeOut;
        constants["gSoftDepthFade"] = sprite.softDepthFade;
        constants["gMaxSpriteRadius"] = sprite.maxSpriteRadius;
        constants["gNear"] = sprite.near;
        this.mTarget.bind(root);
        root["gRecords"] = bindings.records;
        root["gPosW"] = bindings.posW;
        root["gColor"] = bindings.color;
        root["gDepth"] = bindings.depth;
        pass.execute(context, x, y);
    }
}

/** Per-frame resources shared by every kernel of a frame. */
interface KernelBindings {
    readonly view: ParticleView;
    readonly hasPosW: boolean;
    readonly posW: Texture;
    readonly color: Texture;
    readonly depth: Texture;
    readonly records: Buffer;
    readonly slots: number;
}

registerRenderPass(kPassName, (device, properties) => new ParticleEmitterBindings(device, properties), {
    desc: "Particles of a point, box, mesh-surface or node-bound emitter (closed-form in time, seeded events) as a colour + depth layer",
});
