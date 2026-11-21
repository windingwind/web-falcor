/**
 * SparkRibbonTrails: fast sparks drawn as continuous ribbon trails of their analytic trajectory over the exposure
 * interval, depth-tested against the scene, with screen-space collision against the scene depth that ends a trail and
 * leaves a cooling ember at the impact point. The output is a colour + depth layer for DepthComposite (additive).
 *
 * The sparks are the particles of an emitter-binding hook emitter (ParticleEmitter.ts: point, box, mesh surface or
 * node-bound; stream and seeded bursts; gravity, local wind and drag in closed form). Unlike ParticleLayer or the
 * hook's own sprites, a spark is not a dot recoloured orange: its trajectory x(s) is sampled over [age - shutter, age]
 * and drawn as a polyline ribbon whose coverage integrates the exposure (slow parts bright, fast parts faint, the same
 * total as a still spark), and it cools from hotColour to coolColour along its life. SparkRibbonTrailsModel.ts has the
 * formulas and the CPU reference.
 *
 * Determinism: no history. The trails and embers are a pure function of the settings (time and seeds included), the
 * camera and posW - the collision march re-runs from the birth every frame instead of remembering impacts - so any time
 * renders directly, in any order, with the same bits. Identity: no particles, opacity 0 or intensity and emberIntensity
 * both 0 give an empty layer, which DepthComposite passes through bit for bit.
 *
 * Inputs : posW? (scene world position: depth test, collision; without it every spark is in front and none collides)
 * Outputs: color (premultiplied rgb radiance, coverage a), depth (r = nearest spark view depth) (RGBA32Float)
 * Cost   : per slot one evaluation thread and one splat thread; the splat marches collisionSteps + kRefineIterations
 *          trajectory samples, evaluates trailSamples more and covers each segment's capsule of radius <= maxRadius.
 */

import {
    ComputePass,
    Properties,
    RenderPass,
    RenderPassReflection,
    registerRenderPass,
    type Buffer,
    type CompileData,
    type Device,
    type RenderContext,
    type RenderData,
    type Texture,
} from "@web-falcor/falcor";
import { addColorOutput, addTexInput, dummyTexture } from "../Stylize/StyleCommon.js";
import { PropertyReader } from "../Utils/PropertyReader.js";
import {
    kDefaultParticleEmitter,
    particleEmitterProperties,
    readParticleEmitterSettings,
    type ParticleEmitterSettings,
} from "./ParticleEmitter.js";
import { ParticleEmitterEvaluator, bindParticleMotion } from "./ParticleEmitterEvaluator.js";
import { ParticleSplatTarget } from "./ParticleSplatTarget.js";
import { bindParticleView, particleView, type ParticleView } from "./ParticleView.js";
import { kDefaultSparkTrail, readSparkTrailSettings, sparkTrailProperties, type SparkTrailSettings } from "./SparkRibbonTrailsModel.js";

const kPassName = "SparkRibbonTrails";
const kShaderFile = "RenderPasses/Particles/SparkRibbonTrails.cs.slang";

/** Compute entry points of SparkRibbonTrails.cs.slang, in frame order. */
enum Kernel {
    ClearAccumulators = "clearAccumulators",
    Splat = "splat",
    Resolve = "resolve",
}

/**
 * Emitter defaults for sparks: a burst-friendly point emitter launching fast (12 m/s) in a wide cone under gravity,
 * with little drag, living long enough for embers to cool.
 */
export const kDefaultSparkEmitter: ParticleEmitterSettings = Object.freeze({
    ...kDefaultParticleEmitter,
    spreadAngle: 45,
    speed: 12,
    speedVariation: 0.4,
    rate: 120,
    lifetime: 1.5,
    lifetimeVariation: 0.4,
    drag: 0.3,
});

/** Spark ribbon trails with depth collision and embers; see the file comment. */
export class SparkRibbonTrails extends RenderPass {
    private mEmitter: ParticleEmitterSettings = kDefaultSparkEmitter;
    private mTrail: SparkTrailSettings = kDefaultSparkTrail;
    private readonly mKernels = new Map<Kernel, ComputePass>();
    private readonly mEvaluator: ParticleEmitterEvaluator;
    private readonly mTarget: ParticleSplatTarget;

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
        const trail = readSparkTrailSettings(reader, this.mTrail);
        reader.rejectUnknown();
        this.mEmitter = emitter;
        this.mTrail = trail;
    }

    /** Every property, enums by name; feeding it back to setProperties is a no-op. */
    override getProperties(): Properties {
        return new Properties({ ...particleEmitterProperties(this.mEmitter), ...sparkTrailProperties(this.mTrail) });
    }

    /** The emitter settings (read-only). */
    get emitter(): ParticleEmitterSettings {
        return this.mEmitter;
    }

    /** The trail settings (read-only). */
    get trail(): SparkTrailSettings {
        return this.mTrail;
    }

    /** Sets the evaluation time in seconds; the same as setProperties({ time }). */
    setTime(seconds: number): void {
        this.setProperties(new Properties({ time: seconds }));
    }

    /** The particle records of the last frame (ParticleRecord), for tests and tools. */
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
        addTexInput(reflection, "posW", "Scene world position (depth test and collision)", true);
        addColorOutput(reflection, "color", "Spark layer: radiance (rgb, premultiplied), coverage (a)", width, height);
        addColorOutput(reflection, "depth", "Nearest spark view depth (r)", width, height, true);
        return reflection;
    }

    override execute(context: RenderContext, renderData: RenderData): void {
        const color = renderData.getTexture("color");
        if (!color) return;
        const width = color.width;
        const height = color.height;
        const posW = renderData.getTexture("posW");
        const records = this.mEvaluator.evaluate(context, this.scene, this.mEmitter);
        this.mTarget.prepare(width, height);
        const bindings: KernelBindings = {
            view: particleView(this.scene, width, height),
            hasPosW: !!posW,
            posW: posW ?? dummyTexture(this.device),
            color,
            depth: renderData.getTexture("depth") ?? dummyTexture(this.device, "out:depth"),
            records,
            slots: this.mEvaluator.slotCount,
        };
        this.run(context, Kernel.ClearAccumulators, bindings, width, height);
        const trail = this.mTrail;
        const visible = trail.opacity > 0 && (trail.intensity > 0 || (trail.collide && trail.emberIntensity > 0));
        // Without a camera there is nothing to project the sparks with: the layer stays empty.
        if (bindings.slots > 0 && visible && this.scene) this.run(context, Kernel.Splat, bindings, bindings.slots, 1);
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
        const trail = this.mTrail;
        bindParticleView(constants["gView"]!, bindings.view, bindings.hasPosW);
        bindParticleMotion(constants["gMotion"]!, this.mEmitter);
        constants["gSlotCount"] = bindings.slots;
        constants["gShutter"] = trail.shutter;
        constants["gTrailSamples"] = trail.trailSamples;
        constants["gWidth"] = trail.width;
        constants["gMaxRadius"] = trail.maxRadius;
        constants["gHotColour"] = trail.hotColour.map((channel) => channel * trail.intensity);
        constants["gCoolColour"] = trail.coolColour.map((channel) => channel * trail.intensity);
        constants["gOpacity"] = trail.opacity;
        constants["gSoftDepthFade"] = trail.softDepthFade;
        constants["gCollide"] = trail.collide && bindings.hasPosW ? 1 : 0;
        constants["gCollisionSteps"] = trail.collisionSteps;
        constants["gCollisionThickness"] = trail.collisionThickness;
        constants["gEmberLifetime"] = trail.emberLifetime;
        constants["gEmberSize"] = trail.emberSize;
        constants["gEmberColour"] = trail.emberColour.map((channel) => channel * trail.emberIntensity);
        constants["gEmberLift"] = trail.emberLift;
        constants["gNear"] = trail.near;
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

registerRenderPass(kPassName, (device, properties) => new SparkRibbonTrails(device, properties), {
    desc: "Fast sparks as exposure-integrated ribbon trails of their analytic path, depth-tested, colliding with scene depth into embers",
});
