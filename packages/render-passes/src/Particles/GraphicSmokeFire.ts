/**
 * GraphicSmokeFire: hard-edged, scalloped, hand-drawn-looking smoke and fire in 3D depth, as in the drawn effects of
 * Arcane or Puss in Boots: The Last Wish. World-space puffs from an emitter-binding hook emitter (ParticleEmitter.ts:
 * point, box, mesh surface or node-bound; stream and seeded bursts, local wind) are drawn as procedural scalloped
 * silhouettes (own-work shapes, no atlases) with flat fills - an outline band, a fire core shrinking inside the body
 * colour, then smoke - that bulge towards the camera like spheres, so they cut each other and are cut by the scene along
 * moving, curved silhouettes. The nearest puff wins each pixel: an opaque union of drawn shapes. Drawings can hold for
 * 1 / drawingRate seconds ("on twos"). GraphicSmokeFireModel.ts has the formulas and the CPU reference.
 *
 * Reserved neighbours: no comic glyph or burst shapes (G01) and no cel or toon lighting under any name (A01); the fill
 * is flat colour by life, not shading.
 *
 * Determinism: no history. The layer is a pure function of the settings (time and seeds included), the camera and
 * posW; the nearest-puff choice is an order-independent atomic argmin (depth bits, then the lowest slot on ties).
 * Identity: no particles or opacity 0 gives an empty layer, which DepthComposite passes through bit for bit.
 *
 * Inputs : posW? (scene world position: depth test; without it every puff is in front)
 * Outputs: color (premultiplied rgb, coverage a; composite with DepthComposite premultiplied), depth (r = nearest puff
 *          surface depth) (RGBA32Float)
 * Cost   : per slot one evaluation thread and two splat threads covering the puff's square of side 2 maxRadius + 2 at
 *          most; one resolve thread per pixel.
 */

import {
    Buffer,
    ComputePass,
    MemoryType,
    Properties,
    RenderPass,
    RenderPassReflection,
    ResourceBindFlags,
    registerRenderPass,
    type CompileData,
    type Device,
    type RenderContext,
    type RenderData,
    type Texture,
} from "@web-falcor/falcor";
import { addColorOutput, addTexInput, dummyTexture } from "../Stylize/StyleCommon.js";
import { PropertyReader, type Vector3 } from "../Utils/PropertyReader.js";
import {
    drawingTime,
    graphicPuffProperties,
    kDefaultGraphicPuff,
    readGraphicPuffSettings,
    type GraphicPuffSettings,
} from "./GraphicSmokeFireModel.js";
import {
    EmitterShape,
    kDefaultParticleEmitter,
    particleEmitterProperties,
    readParticleEmitterSettings,
    type ParticleEmitterSettings,
} from "./ParticleEmitter.js";
import { ParticleEmitterEvaluator } from "./ParticleEmitterEvaluator.js";
import { bindParticleView, particleView, type ParticleView } from "./ParticleView.js";

const kPassName = "GraphicSmokeFire";
const kShaderFile = "RenderPasses/Particles/GraphicSmokeFire.cs.slang";
// One uint32 depth key and one uint32 winner slot per pixel.
const kKeyBytesPerPixel = 4;

/** Compute entry points of GraphicSmokeFire.cs.slang, in frame order (splat runs twice). */
enum Kernel {
    ClearTargets = "clearTargets",
    Splat = "splat",
    Resolve = "resolve",
}

/** The two steps of the splat kernel. Values mirror kStep* in GraphicSmokeFire.cs.slang. */
enum SplatStep {
    /** Nearest puff depth per pixel. */
    Depth = 0,
    /** Lowest slot among the puffs at that depth. */
    Winner = 1,
}

/**
 * Emitter defaults for a fire: a small box at the origin emitting 30 puffs per second that rise at 0.8 m/s (a buoyant
 * plume: upward "gravity" 0.5 m/s^2) and live 1.6 s, with a slight sideways wind.
 */
export const kDefaultFireEmitter: ParticleEmitterSettings = Object.freeze({
    ...kDefaultParticleEmitter,
    shape: EmitterShape.Box,
    boxHalfExtent: [0.15, 0.05, 0.15] as Vector3,
    spreadAngle: 15,
    speed: 0.8,
    speedVariation: 0.3,
    rate: 30,
    lifetime: 1.6,
    lifetimeVariation: 0.25,
    gravity: [0, 0.5, 0] as Vector3,
    wind: [0.2, 0, 0] as Vector3,
    drag: 0.8,
    turbulence: 0.05,
    turbulenceFrequency: 1,
});

/** Graphic smoke and fire puffs in depth; see the file comment. */
export class GraphicSmokeFire extends RenderPass {
    private mEmitter: ParticleEmitterSettings = kDefaultFireEmitter;
    private mPuff: GraphicPuffSettings = kDefaultGraphicPuff;
    private readonly mKernels = new Map<Kernel, ComputePass>();
    private readonly mEvaluator: ParticleEmitterEvaluator;
    private mDepthKey: Buffer | null = null;
    private mWinner: Buffer | null = null;

    constructor(device: Device, properties: Properties) {
        super(device);
        this.mEvaluator = new ParticleEmitterEvaluator(device, kPassName);
        this.setProperties(properties);
    }

    /** Validates the whole update before applying any of it; an invalid value throws and keeps the previous settings. */
    override setProperties(properties: Properties): void {
        const reader = new PropertyReader(kPassName, properties);
        const emitter = readParticleEmitterSettings(reader, this.mEmitter);
        const puff = readGraphicPuffSettings(reader, this.mPuff);
        reader.rejectUnknown();
        this.mEmitter = emitter;
        this.mPuff = puff;
    }

    /** Every property, enums by name; feeding it back to setProperties is a no-op. */
    override getProperties(): Properties {
        return new Properties({ ...particleEmitterProperties(this.mEmitter), ...graphicPuffProperties(this.mPuff) });
    }

    /** The emitter settings (read-only). */
    get emitter(): ParticleEmitterSettings {
        return this.mEmitter;
    }

    /** The puff settings (read-only). */
    get puff(): GraphicPuffSettings {
        return this.mPuff;
    }

    /** Sets the evaluation time in seconds; the same as setProperties({ time }). */
    setTime(seconds: number): void {
        this.setProperties(new Properties({ time: seconds }));
    }

    /** The particle records of the last frame (evaluated at the drawing time), for tests and tools. */
    get records(): Buffer | null {
        return this.mEvaluator.records;
    }

    /** Slots evaluated in the last frame. */
    get slotCount(): number {
        return this.mEvaluator.slotCount;
    }

    override reflect(compileData: CompileData): RenderPassReflection {
        const reflection = new RenderPassReflection();
        const [width, height] = compileData.defaultTexDims;
        addTexInput(reflection, "posW", "Scene world position (depth test)", true);
        addColorOutput(reflection, "color", "Puff layer: flat fill (rgb, premultiplied), coverage (a)", width, height);
        addColorOutput(reflection, "depth", "Nearest puff surface view depth (r)", width, height, true);
        return reflection;
    }

    override execute(context: RenderContext, renderData: RenderData): void {
        const color = renderData.getTexture("color");
        if (!color) return;
        const width = color.width;
        const height = color.height;
        const posW = renderData.getTexture("posW");
        // Drawings hold between drawing times: the emitter is evaluated at the time the current drawing shows.
        const emitter = { ...this.mEmitter, time: drawingTime(this.mEmitter.time, this.mPuff.drawingRate) };
        const records = this.mEvaluator.evaluate(context, this.scene, emitter);
        this.allocateTargets(width * height);
        const bindings: KernelBindings = {
            view: particleView(this.scene, width, height),
            hasPosW: !!posW,
            posW: posW ?? dummyTexture(this.device),
            color,
            depth: renderData.getTexture("depth") ?? dummyTexture(this.device, "out:depth"),
            records,
            slots: this.mEvaluator.slotCount,
        };
        this.run(context, Kernel.ClearTargets, bindings, SplatStep.Depth, width, height);
        // Without a camera there is nothing to project the puffs with: the layer stays empty.
        if (bindings.slots > 0 && this.mPuff.opacity > 0 && this.scene) {
            this.run(context, Kernel.Splat, bindings, SplatStep.Depth, bindings.slots, 1);
            this.run(context, Kernel.Splat, bindings, SplatStep.Winner, bindings.slots, 1);
        }
        this.run(context, Kernel.Resolve, bindings, SplatStep.Depth, width, height);
    }

    private allocateTargets(pixels: number): void {
        const size = pixels * kKeyBytesPerPixel;
        if (this.mDepthKey && this.mDepthKey.size === size) return;
        const create = (name: string): Buffer =>
            new Buffer(this.device, {
                size,
                structSize: kKeyBytesPerPixel,
                bindFlags: ResourceBindFlags.ShaderResource | ResourceBindFlags.UnorderedAccess,
                memoryType: MemoryType.DeviceLocal,
                name: `${kPassName}::${name}`,
            });
        this.mDepthKey = create("depthKey");
        this.mWinner = create("winner");
    }

    private run(context: RenderContext, kernel: Kernel, bindings: KernelBindings, step: SplatStep, x: number, y: number): void {
        let pass = this.mKernels.get(kernel);
        if (!pass) {
            pass = ComputePass.create(this.device, { path: kShaderFile, csEntry: kernel });
            this.mKernels.set(kernel, pass);
        }
        const root = pass.getRootVar();
        const constants = root["CB"]!;
        const puff = this.mPuff;
        bindParticleView(constants["gView"]!, bindings.view, bindings.hasPosW);
        constants["gSlotCount"] = bindings.slots;
        constants["gSplatStep"] = step;
        constants["gSizeStart"] = puff.sizeStart;
        constants["gSizeEnd"] = puff.sizeEnd;
        constants["gSizeVariation"] = puff.sizeVariation;
        constants["gLobesMin"] = puff.lobesMin;
        constants["gLobesMax"] = puff.lobesMax;
        constants["gScallop"] = puff.scallop;
        constants["gSpin"] = puff.spin;
        constants["gCoreColour"] = [...puff.coreColour];
        constants["gBodyColour"] = [...puff.bodyColour];
        constants["gSmokeColour"] = [...puff.smokeColour];
        constants["gOutlineColour"] = [...puff.outlineColour];
        constants["gCoreSize"] = puff.coreSize;
        constants["gSmokeStart"] = puff.smokeStart;
        constants["gOutlineWidth"] = puff.outlineWidth;
        constants["gOpacity"] = puff.opacity;
        constants["gMaxRadius"] = puff.maxRadius;
        constants["gNear"] = puff.near;
        root["gRecords"] = bindings.records;
        root["gPosW"] = bindings.posW;
        root["gDepthKey"] = this.mDepthKey!;
        root["gWinner"] = this.mWinner!;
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

registerRenderPass(kPassName, (device, properties) => new GraphicSmokeFire(device, properties), {
    desc: "Hard-edged scalloped smoke and fire puffs in 3D depth (procedural silhouettes, flat fills, nearest puff wins, on twos)",
});
