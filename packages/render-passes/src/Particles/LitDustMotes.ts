/**
 * LitDustMotes: drifting dust motes whose brightness follows the scene's light: each mote scatters the visibility light
 * (a spot light's cone and a point light's falloff included) through the shared visibility service (shadow map or a
 * ray through the scene BVH), so motes light up inside light shafts and go dark in shadow, and tumbling flakes glint
 * while they are lit. The output is a colour + depth layer for DepthComposite (additive).
 *
 * The motes are the particles of an emitter-binding hook emitter (ParticleEmitter.ts; by default a box volume with a
 * slow local wind and turbulence). The lighting reuses FroxelFog's light data and conventions: the visibility light
 * (VisibilityService; `lightIndex` -1 = the first directional light, ShadowMap = the CascadedShadowMap light), the
 * scene light's evalLightApproximate, lightColor x lightIntensity, a Henyey-Greenstein phase with `anisotropy` and an
 * isotropic `ambient`, so motes and froxel fog lit by the same light agree. LitDustMotesModel.ts has the formulas and
 * the CPU reference.
 *
 * Determinism: no history. The layer is a pure function of the settings (time and seeds included), the scene's lights
 * and geometry (visibility), the camera and posW. Identity: no particles or opacity 0 gives an empty layer, which
 * DepthComposite passes through bit for bit.
 *
 * Inputs : posW? (scene world position: depth test), shadowMap? (CascadedShadowMap.shadowMap for visibility ShadowMap)
 * Outputs: color (premultiplied rgb radiance, coverage a), depth (r = nearest mote view depth) (RGBA32Float)
 * Cost   : per slot one evaluation thread, one lighting thread (one shadow-map lookup or one BVH ray) and one splat
 *          thread covering at most (2 maxSpriteRadius + 1)^2 pixels.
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
    type Scene,
    type ShaderVar,
    type Texture,
} from "@web-falcor/falcor";
import { kCascadeDataField } from "../RasterLighting/CascadedShadowMap.js";
import { VisibilityService, type ResolvedVisibility, type VisibilityMode } from "../RasterLighting/VisibilityService.js";
import { addColorOutput, addTexInput, dummyTexture } from "../Stylize/StyleCommon.js";
import { PropertyReader, type Vector3 } from "../Utils/PropertyReader.js";
import {
    DustVisibility,
    dustLightingProperties,
    kDefaultDustLighting,
    readDustLightingSettings,
    type DustLightingSettings,
} from "./LitDustMotesModel.js";
import {
    EmitterShape,
    kDefaultParticleEmitter,
    particleEmitterProperties,
    readParticleEmitterSettings,
    type ParticleEmitterSettings,
} from "./ParticleEmitter.js";
import { ParticleEmitterEvaluator } from "./ParticleEmitterEvaluator.js";
import { ParticleSplatTarget } from "./ParticleSplatTarget.js";
import { bindParticleView, particleView, type ParticleView } from "./ParticleView.js";

const kPassName = "LitDustMotes";
const kShaderFile = "RenderPasses/Particles/LitDustMotes.cs.slang";
// One float4 (radiance, visibility) per slot.
const kRadianceBytesPerSlot = 16;
// The shader's "no light" index.
const kNoLight = 0xffffffff;

/** Compute entry points of LitDustMotes.cs.slang, in frame order. */
enum Kernel {
    ClearAccumulators = "clearAccumulators",
    LightMotes = "lightMotes",
    Splat = "splat",
    Resolve = "resolve",
}

/**
 * Emitter defaults for dust: a 4 x 2 x 4 m box, 200 motes per second living 10 s (2000 motes), nearly at rest with a
 * slow drift and a gentle turbulence wobble, no gravity (motes this small settle at millimetres per second).
 */
export const kDefaultDustEmitter: ParticleEmitterSettings = Object.freeze({
    ...kDefaultParticleEmitter,
    shape: EmitterShape.Box,
    position: [0, 1, 0] as Vector3,
    boxHalfExtent: [2, 1, 2] as Vector3,
    spreadAngle: 180,
    speed: 0.02,
    speedVariation: 0.5,
    rate: 200,
    lifetime: 10,
    lifetimeVariation: 0.2,
    gravity: [0, 0, 0] as Vector3,
    wind: [0.03, 0, 0.01] as Vector3,
    drag: 0.5,
    turbulence: 0.05,
    turbulenceFrequency: 0.2,
});

/** The VisibilityService mode of a DustVisibility value. */
function visibilityMode(visibility: DustVisibility): VisibilityMode {
    return DustVisibility[visibility] as VisibilityMode;
}

/** Light-scattering dust motes; see the file comment. */
export class LitDustMotes extends RenderPass {
    private mEmitter: ParticleEmitterSettings = kDefaultDustEmitter;
    private mLighting: DustLightingSettings = kDefaultDustLighting;
    private readonly mKernels = new Map<Kernel, ComputePass>();
    /** Define key of the cached lighting kernel (scene defines + VIS_MODE); it is rebuilt when they change. */
    private mLightingDefinesKey = "";
    private readonly mEvaluator: ParticleEmitterEvaluator;
    private readonly mTarget: ParticleSplatTarget;
    private mMoteRadiance: Buffer | null = null;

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
        const lighting = readDustLightingSettings(reader, this.mLighting);
        reader.rejectUnknown();
        this.mEmitter = emitter;
        this.mLighting = lighting;
    }

    /** Every property, enums by name; feeding it back to setProperties is a no-op. */
    override getProperties(): Properties {
        return new Properties({ ...particleEmitterProperties(this.mEmitter), ...dustLightingProperties(this.mLighting) });
    }

    /** The emitter settings (read-only). */
    get emitter(): ParticleEmitterSettings {
        return this.mEmitter;
    }

    /** The lighting settings (read-only). */
    get lighting(): DustLightingSettings {
        return this.mLighting;
    }

    /** Sets the evaluation time in seconds; the same as setProperties({ time }). */
    setTime(seconds: number): void {
        this.setProperties(new Properties({ time: seconds }));
    }

    /** The particle records of the last frame (ParticleRecord), for tests and tools. */
    get records(): Buffer | null {
        return this.mEvaluator.records;
    }

    /** Per-slot mote radiance of the last frame (float4: rgb radiance, light visibility or -1 without a light sample). */
    get moteRadiance(): Buffer | null {
        return this.mMoteRadiance;
    }

    /** Slots evaluated in the last frame. */
    get slotCount(): number {
        return this.mEvaluator.slotCount;
    }

    override setScene(scene: Scene | null): void {
        super.setScene(scene);
        // The lighting kernel is compiled with the scene's defines.
        this.mKernels.delete(Kernel.LightMotes);
        this.mLightingDefinesKey = "";
    }

    override reflect(compileData: CompileData): RenderPassReflection {
        const reflection = new RenderPassReflection();
        const [width, height] = compileData.defaultTexDims;
        addTexInput(reflection, "posW", "Scene world position (depth test)", true);
        VisibilityService.addInputs(reflection);
        addColorOutput(reflection, "color", "Dust layer: scattered radiance (rgb, premultiplied), coverage (a)", width, height);
        addColorOutput(reflection, "depth", "Nearest mote view depth (r)", width, height, true);
        return reflection;
    }

    override compile(_context: RenderContext, compileData: CompileData): void {
        VisibilityService.validateCompile(kPassName, visibilityMode(this.mLighting.visibility), compileData);
    }

    override execute(context: RenderContext, renderData: RenderData): void {
        const color = renderData.getTexture("color");
        if (!color) return;
        const width = color.width;
        const height = color.height;
        const posW = renderData.getTexture("posW");
        const records = this.mEvaluator.evaluate(context, this.scene, this.mEmitter);
        const slots = this.mEvaluator.slotCount;
        this.mTarget.prepare(width, height);
        this.allocateRadiance(slots);
        const bindings: KernelBindings = {
            view: particleView(this.scene, width, height),
            hasPosW: !!posW,
            posW: posW ?? dummyTexture(this.device),
            color,
            depth: renderData.getTexture("depth") ?? dummyTexture(this.device, "out:depth"),
            records,
            slots,
            lightIndex: kNoLight,
        };
        this.run(context, Kernel.ClearAccumulators, bindings, width, height);
        // Without a scene there is no camera to project with and no light to scatter: the layer stays empty.
        if (slots > 0 && this.mLighting.opacity > 0 && this.scene) {
            const visibility = VisibilityService.resolve(
                visibilityMode(this.mLighting.visibility),
                renderData,
                this.scene,
                this.mLighting.lightIndex,
                "shadowMap",
                kCascadeDataField,
                kPassName,
            );
            const lit: KernelBindings = { ...bindings, lightIndex: visibility.lightIndex >= 0 ? visibility.lightIndex : kNoLight };
            this.lightMotes(context, this.scene, visibility, lit);
            this.run(context, Kernel.Splat, lit, slots, 1);
        }
        this.run(context, Kernel.Resolve, bindings, width, height);
    }

    private allocateRadiance(slots: number): void {
        const size = Math.max(slots, 1) * kRadianceBytesPerSlot;
        if (this.mMoteRadiance && this.mMoteRadiance.size === size) return;
        this.mMoteRadiance = new Buffer(this.device, {
            size,
            structSize: kRadianceBytesPerSlot,
            bindFlags: ResourceBindFlags.ShaderResource | ResourceBindFlags.UnorderedAccess,
            memoryType: MemoryType.DeviceLocal,
            name: `${kPassName}::moteRadiance`,
        });
    }

    /** The lighting kernel: compiled with the scene defines and the resolved VIS_MODE; rebuilt when they change. */
    private lightMotes(context: RenderContext, scene: Scene, visibility: ResolvedVisibility, bindings: KernelBindings): void {
        const defines = scene.getSceneDefines().addAll({ LIT_DUST_LIGHTING: 1, ...visibility.defines });
        let pass = this.mKernels.get(Kernel.LightMotes);
        if (!pass || defines.key() !== this.mLightingDefinesKey) {
            pass = ComputePass.create(this.device, { path: kShaderFile, csEntry: Kernel.LightMotes, defines });
            this.mKernels.set(Kernel.LightMotes, pass);
            this.mLightingDefinesKey = defines.key();
        }
        const root = pass.getRootVar();
        this.bindCommon(root, bindings);
        scene.bindShaderData(root);
        visibility.bind(root);
        root["gMoteRadianceOut"] = this.mMoteRadiance!;
        pass.execute(context, bindings.slots, 1);
    }

    private run(context: RenderContext, kernel: Kernel, bindings: KernelBindings, x: number, y: number): void {
        let pass = this.mKernels.get(kernel);
        if (!pass) {
            pass = ComputePass.create(this.device, { path: kShaderFile, csEntry: kernel });
            this.mKernels.set(kernel, pass);
        }
        const root = pass.getRootVar();
        this.bindCommon(root, bindings);
        if (kernel === Kernel.Splat) root["gMoteRadiance"] = this.mMoteRadiance!;
        pass.execute(context, x, y);
    }

    /** Constants and resources every kernel of the shader declares. */
    private bindCommon(root: ShaderVar, bindings: KernelBindings): void {
        const lighting = this.mLighting;
        const constants = root["CB"]!;
        bindParticleView(constants["gView"]!, bindings.view, bindings.hasPosW);
        constants["gSlotCount"] = bindings.slots;
        constants["gLightIndex"] = bindings.lightIndex;
        constants["gAnisotropy"] = lighting.anisotropy;
        constants["gLightScale"] = lighting.lightColor.map((channel) => channel * lighting.lightIntensity);
        constants["gAmbient"] = [...lighting.ambient];
        constants["gAlbedo"] = lighting.albedo.map((channel) => channel * lighting.brightness);
        constants["gGlint"] = lighting.glint;
        constants["gGlintSharpness"] = lighting.glintSharpness;
        constants["gTumbleRate"] = lighting.tumbleRate;
        constants["gSize"] = lighting.size;
        constants["gSizeVariation"] = lighting.sizeVariation;
        constants["gOpacity"] = lighting.opacity;
        constants["gSoftDepthFade"] = lighting.softDepthFade;
        constants["gMaxSpriteRadius"] = lighting.maxSpriteRadius;
        constants["gNear"] = lighting.near;
        this.mTarget.bind(root);
        root["gRecords"] = bindings.records;
        root["gPosW"] = bindings.posW;
        root["gColor"] = bindings.color;
        root["gDepth"] = bindings.depth;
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
    /** Visibility light index bound to the shader (kNoLight = none). */
    readonly lightIndex: number;
}

registerRenderPass(kPassName, (device, properties) => new LitDustMotes(device, properties), {
    desc: "Dust motes scattering the scene light (cone, falloff, shadow-map or ray visibility, HG phase, glints) as a colour + depth layer",
});
