/**
 * FallingSnow: falling snowflakes rendered as a colour + depth layer for DepthComposite, structured like RainLayer.
 *
 * Flakes fill a cube centred on the camera; each flake's position is a closed-form function of the seed, its index and
 * the explicit `time` (fall speed per flake, wind plus an integrated gust, per-flake helical flutter), wrapped into the
 * cube so the field stays put in world space while the camera moves (FallingSnowModel.ts has the formulas and the CPU
 * reference). Each flake is a soft round sprite whose size follows its projected diameter, optionally widened by a
 * defocus blur that grows with the distance from `focusDistance`, and swept along its screen-space path over the
 * `shutter` interval (motion blur). Sprites are depth-tested per pixel against the scene (`posW`), with a soft fade over
 * `surfaceFade` in front of surfaces. Contributions are summed with integer atomics, so the result does not depend on
 * thread order.
 *   color: rgb = colour x brightness x sum of weights, a = min(1, sum of weights) (premultiplied for DepthComposite);
 *   depth: r = view depth of the nearest flake (DepthComposite's posW convention), kNoFlakeDepth where there is none.
 *
 * Sky occlusion ("RayTraced") casts one upward visibility ray per flake through the scene BVH in a separate kernel, as
 * RainLayer does, so flakes under roofs are not drawn; the splat program is the same in both modes.
 *
 * Determinism: no history and no wall clock. The layer depends only on the settings (time and seed included), the
 * camera and posW, so a time can be rendered directly, after any other frames or on a fresh graph with the same bits.
 * Identity: density 0 or opacity 0 gives an empty layer, which DepthComposite passes through bit for bit.
 *
 * Falling flakes only. The reserved V07 SnowAccumulation is out of scope: no ground or surface coverage, no build-up
 * over time, no snow masks on surfaces and no state that grows with time.
 *
 * Inputs : posW? (scene world position; without it every flake is in front)
 * Outputs: color, depth (RGBA32Float)
 * Cost   : one thread per flake; a flake touches about (2R + streak length) x 2R pixels, R <= maxSpriteRadius.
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
    type Texture,
} from "@web-falcor/falcor";
import { addColorOutput, addTexInput, dummyTexture } from "../Stylize/StyleCommon.js";
import { PropertyReader, type Vector3 } from "../Utils/PropertyReader.js";
import {
    SnowSkyOcclusion,
    fallingSnowProperties,
    flakeCount,
    kDefaultFallingSnow,
    readFallingSnowSettings,
    snowBasis,
    type FallingSnowSettings,
} from "./FallingSnowModel.js";

const kPassName = "FallingSnow";
const kShaderFile = "RenderPasses/Layers/FallingSnow.cs.slang";

/** Compute entry points of FallingSnow.cs.slang, in frame order. */
enum Kernel {
    ClearAccumulators = "clearAccumulators",
    SkyVisibility = "skyVisibility",
    Splat = "splat",
    Resolve = "resolve",
}

// Bytes per pixel of the accumulators: four uint32 channels (r, g, b, coverage) and one uint32 depth.
const kAccumulatorBytesPerPixel = 16;
const kDepthBytesPerPixel = 4;
// One uint32 visibility flag per flake.
const kVisibilityBytesPerFlake = 4;
// Ray-traced visibility from Visibility.slangh (VIS_MODE 2 = scene BVH rays).
const kVisibilityModeRayTraced = 2;
const kStorageFlags = ResourceBindFlags.ShaderResource | ResourceBindFlags.UnorderedAccess;

/** Falling snowflakes as a colour + depth layer; see the file comment. */
export class FallingSnow extends RenderPass {
    private mSettings: FallingSnowSettings = kDefaultFallingSnow;
    private readonly mKernels = new Map<Kernel, ComputePass>();
    /** Scene-define key of the cached sky-visibility kernel; it is rebuilt when the scene's defines change. */
    private mSkyDefinesKey = "";
    private mAccumulators: Buffer | null = null;
    private mDepthBits: Buffer | null = null;
    /** Per-flake sky visibility (RayTraced), or a one-element placeholder. */
    private mFlakeVisible: Buffer | null = null;

    constructor(device: Device, properties: Properties) {
        super(device);
        this.setProperties(properties);
    }

    /** Validates the whole update before applying any of it; an invalid value throws and keeps the previous settings. */
    override setProperties(properties: Properties): void {
        const reader = new PropertyReader(kPassName, properties);
        const settings = readFallingSnowSettings(reader, this.mSettings);
        reader.rejectUnknown();
        this.mSettings = settings;
    }

    /** Every property, enums by name; feeding it back to setProperties is a no-op. */
    override getProperties(): Properties {
        return new Properties(fallingSnowProperties(this.mSettings));
    }

    /** The current settings (read-only). */
    get settings(): FallingSnowSettings {
        return this.mSettings;
    }

    /** Sets the evaluation time in seconds; the same as setProperties({ time }). */
    setTime(seconds: number): void {
        this.setProperties(new Properties({ time: seconds }));
    }

    override setScene(scene: Scene | null): void {
        super.setScene(scene);
        // The sky-visibility kernel is compiled with the scene's defines.
        this.mKernels.delete(Kernel.SkyVisibility);
        this.mSkyDefinesKey = "";
    }

    override reflect(compileData: CompileData): RenderPassReflection {
        const reflection = new RenderPassReflection();
        const [width, height] = compileData.defaultTexDims;
        addTexInput(reflection, "posW", "Scene world position (depth test and surface fade)", true);
        addColorOutput(reflection, "color", "Snow layer: flake radiance (rgb, premultiplied), coverage (a)", width, height);
        addColorOutput(reflection, "depth", "Nearest flake view depth (r)", width, height, true);
        return reflection;
    }

    override execute(context: RenderContext, renderData: RenderData): void {
        const color = renderData.getTexture("color");
        if (!color) return;
        const width = color.width;
        const height = color.height;
        const settings = this.mSettings;
        const camera = this.scene?.camera;
        // Without a camera there is nothing to project the flakes with: the layer stays empty.
        const count = camera ? flakeCount(settings) : 0;
        const drawFlakes = count > 0 && settings.opacity > 0;
        const traceSky = drawFlakes && settings.skyOcclusion === SnowSkyOcclusion.RayTraced && !!this.scene;
        this.allocateBuffers(width, height, traceSky ? count : 1);

        const posW = renderData.getTexture("posW");
        const bindings: KernelBindings = {
            constants: this.constants(settings, width, height, count, traceSky, !!posW),
            posW: posW ?? dummyTexture(this.device),
            color,
            depth: renderData.getTexture("depth") ?? dummyTexture(this.device, "out:depth"),
        };
        this.run(context, Kernel.ClearAccumulators, bindings, width, height);
        if (drawFlakes) {
            if (traceSky) this.run(context, Kernel.SkyVisibility, bindings, count, 1);
            this.run(context, Kernel.Splat, bindings, count, 1);
        }
        this.run(context, Kernel.Resolve, bindings, width, height);
    }

    /** (Re)allocates the accumulators for the frame size and the visibility flags for `flakes` entries. */
    private allocateBuffers(width: number, height: number, flakes: number): void {
        const pixels = width * height;
        if (!this.mAccumulators || this.mAccumulators.size !== pixels * kAccumulatorBytesPerPixel) {
            this.mAccumulators = this.createBuffer(pixels * kAccumulatorBytesPerPixel, "accumulators");
            this.mDepthBits = this.createBuffer(pixels * kDepthBytesPerPixel, "depthBits");
        }
        if (!this.mFlakeVisible || this.mFlakeVisible.size !== flakes * kVisibilityBytesPerFlake) {
            this.mFlakeVisible = this.createBuffer(flakes * kVisibilityBytesPerFlake, "flakeVisible");
        }
    }

    private createBuffer(size: number, name: string): Buffer {
        return new Buffer(this.device, {
            size,
            structSize: 4,
            bindFlags: kStorageFlags,
            memoryType: MemoryType.DeviceLocal,
            name: `${kPassName}::${name}`,
        });
    }

    /** Shader constants of one frame (the camera fields stay zero without a scene; nothing is drawn then). */
    private constants(
        settings: FallingSnowSettings,
        width: number,
        height: number,
        count: number,
        traceSky: boolean,
        hasPosW: boolean,
    ): Record<string, unknown> {
        const basis = snowBasis(settings);
        const camera = this.scene?.camera;
        const viewProjection = camera?.getData().viewProjMatNoJitter;
        const row = (index: number): number[] =>
            viewProjection
                ? [viewProjection.get(index, 0), viewProjection.get(index, 1), viewProjection.get(index, 2), viewProjection.get(index, 3)]
                : [0, 0, 0, 0];
        let cameraPosition: Vector3 = [0, 0, 0];
        let cameraForward: Vector3 = [0, 0, -1];
        let focalPixels = 0;
        if (camera) {
            const position = camera.getPosition();
            const target = camera.getTarget();
            const forward: Vector3 = [target.x - position.x, target.y - position.y, target.z - position.z];
            const forwardLength = Math.hypot(...forward);
            cameraPosition = [position.x, position.y, position.z];
            cameraForward = [forward[0] / forwardLength, forward[1] / forwardLength, forward[2] / forwardLength];
            focalPixels = (0.5 * height) / Math.tan(0.5 * camera.getFovY());
        }
        return {
            gFrameDim: [width, height],
            gFlakeCount: count,
            gSeed: settings.seed,
            gTime: settings.time,
            gShutter: settings.shutter,
            gVolumeSize: settings.volumeSize,
            gFallSpeed: settings.fallSpeed,
            gFallSpeedVariation: settings.fallSpeedVariation,
            gWind: [...settings.wind],
            gGust: [...settings.gust],
            gGustFrequency: settings.gustFrequency,
            gFlutterAmplitude: settings.flutterAmplitude,
            gFlutterFrequency: settings.flutterFrequency,
            gFlakeSize: settings.flakeSize,
            gSizeVariation: settings.sizeVariation,
            gUp: [...basis.up],
            gTangent: [...basis.tangent],
            gBitangent: [...basis.bitangent],
            gColour: settings.colour.map((channel) => channel * settings.brightness),
            gOpacity: settings.opacity,
            gDefocusBlur: settings.defocusBlur,
            gFocusDistance: settings.focusDistance,
            gMaxStreakLength: settings.maxStreakLength,
            gMaxSpriteRadius: settings.maxSpriteRadius,
            gSurfaceFade: settings.surfaceFade,
            gNear: settings.near,
            gFocalPixels: focalPixels,
            gCameraPosition: cameraPosition,
            gCameraForward: cameraForward,
            gViewProjection0: row(0),
            gViewProjection1: row(1),
            gViewProjection2: row(2),
            gViewProjection3: row(3),
            gHasPosW: hasPosW ? 1 : 0,
            gSkyOcclusion: traceSky ? 1 : 0,
        };
    }

    /** Binds the frame's resources to `kernel` and dispatches it over `x` x `y` threads. */
    private run(context: RenderContext, kernel: Kernel, bindings: KernelBindings, x: number, y: number): void {
        const pass = this.kernel(kernel);
        const root = pass.getRootVar();
        const constants = root["CB"]!;
        for (const [name, value] of Object.entries(bindings.constants)) constants[name] = value as never;
        root["gAccumulators"] = this.mAccumulators!;
        root["gDepthBits"] = this.mDepthBits!;
        root["gPosW"] = bindings.posW;
        root["gColor"] = bindings.color;
        root["gDepth"] = bindings.depth;
        if (kernel === Kernel.SkyVisibility) {
            this.scene!.bindShaderData(root);
            root["SkyCB"]!["gSkyDistance"] = this.mSettings.skyOcclusionDistance;
            root["gFlakeVisibleOut"] = this.mFlakeVisible!;
        } else {
            root["gFlakeVisible"] = this.mFlakeVisible!;
        }
        pass.execute(context, x, y);
    }

    /**
     * The compute pass of `kernel`. Only skyVisibility traces rays: it gets the scene defines and the visibility service
     * in BVH mode. The other kernels, splat included, are the plain shader, the same program with and without sky occlusion.
     */
    private kernel(kernel: Kernel): ComputePass {
        if (kernel === Kernel.SkyVisibility) {
            const defines = this.scene!.getSceneDefines().addAll({ FALLING_SNOW_SKY_OCCLUSION: 1, VIS_MODE: kVisibilityModeRayTraced });
            let pass = this.mKernels.get(kernel);
            if (!pass || defines.key() !== this.mSkyDefinesKey) {
                pass = ComputePass.create(this.device, { path: kShaderFile, csEntry: kernel, defines });
                this.mKernels.set(kernel, pass);
                this.mSkyDefinesKey = defines.key();
            }
            return pass;
        }
        let pass = this.mKernels.get(kernel);
        if (!pass) {
            pass = ComputePass.create(this.device, { path: kShaderFile, csEntry: kernel });
            this.mKernels.set(kernel, pass);
        }
        return pass;
    }
}

/** Per-frame resources shared by every kernel of a frame. */
interface KernelBindings {
    readonly constants: Record<string, unknown>;
    readonly posW: Texture;
    readonly color: Texture;
    readonly depth: Texture;
}

registerRenderPass(kPassName, (device, properties) => new FallingSnow(device, properties), {
    desc: "Falling snowflakes (camera-centred, world-anchored, closed-form in time) as a colour + depth layer for DepthComposite",
});
