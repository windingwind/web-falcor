/**
 * SensorNoise: seeded, signal-dependent camera noise (read and shot noise with a luminance/chroma blend) for
 * embodied-camera appearance tasks, plus a diagnostic residual. The noise model lives in SensorNoiseModel.slang /
 * SensorNoiseModel.ts; this file is the render-graph plumbing.
 *
 * The noise frame is chosen by the explicit clock (time, fps) and the seed, never by run order, so a frame renders
 * the same whether it is rendered first or after others.
 *
 * Input  : src (linear sensor signal)
 * Outputs: dst (noisy signal, clamped at zero; alpha = src alpha),
 *          residual (rgb = noise added before the clamp, a = luminance of the nominal noise variance)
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
} from "@web-falcor/falcor";
import { PropertyReader } from "../Utils/PropertyReader.js";
import { kFreeNumberLimit } from "../Utils/ColourProperty.js";
import { addColorOutput, addTexInput } from "../Stylize/StyleCommon.js";
import { kSensorNoiseDefaults, resolveSensorNoise, type SensorNoiseSettings } from "./SensorNoiseModel.js";

const kPassName = "SensorNoise";
const kShaderFile = "RenderPasses/SensorNoise/SensorNoise.cs.slang";

/** Add independently seeded sensor noise and retain a diagnostic residual. */
export class SensorNoise extends RenderPass {
    private mSettings: SensorNoiseSettings = kSensorNoiseDefaults;
    private mPass: ComputePass | null = null;

    constructor(device: Device, properties: Properties) {
        super(device);
        this.setProperties(properties);
    }

    /**
     * Reads the six settings (finite numbers; out-of-range levels, chroma and seeds stay valid because the model clamps
     * or wraps them), then applies them together, so an invalid update leaves the pass unchanged.
     */
    override setProperties(properties: Properties): void {
        const reader = new PropertyReader(kPassName, properties);
        const read = (name: keyof SensorNoiseSettings): number => reader.number(name, this.mSettings[name], -kFreeNumberLimit, kFreeNumberLimit);
        const settings: SensorNoiseSettings = {
            readNoise: read("readNoise"),
            shotNoise: read("shotNoise"),
            chroma: read("chroma"),
            seed: read("seed"),
            time: read("time"),
            fps: read("fps"),
        };
        reader.rejectUnknown();
        this.mSettings = settings;
    }

    override getProperties(): Properties {
        return new Properties({ ...this.mSettings });
    }

    /** Derive the sample frame from an explicit time, independently of run order. */
    setTime(time: number): void {
        this.mSettings = { ...this.mSettings, time };
    }

    override reflect(compileData: CompileData): RenderPassReflection {
        const reflection = new RenderPassReflection();
        addTexInput(reflection, "src", "Linear sensor signal");
        addColorOutput(reflection, "dst", "Noisy camera signal", ...compileData.defaultTexDims);
        addColorOutput(reflection, "residual", "Noise residual and expected variance", ...compileData.defaultTexDims);
        return reflection;
    }

    override execute(context: RenderContext, data: RenderData): void {
        const source = data.getTexture("src");
        const destination = data.getTexture("dst");
        const residual = data.getTexture("residual");
        if (!source || !destination || !residual) return;
        this.mPass ??= ComputePass.create(this.device, { path: kShaderFile });
        const model = resolveSensorNoise(this.mSettings);
        const root = this.mPass.getRootVar();
        root["CB"]!["gFrameDim"] = [destination.width, destination.height];
        root["CB"]!["gReadNoise"] = model.readNoise;
        root["CB"]!["gShotNoise"] = model.shotNoise;
        root["CB"]!["gChroma"] = model.chroma;
        root["CB"]!["gSeed"] = model.frameSeed;
        root["gSrc"] = source;
        root["gDst"] = destination;
        root["gResidual"] = residual;
        this.mPass.execute(context, destination.width, destination.height);
    }
}

registerRenderPass(kPassName, (device, properties) => new SensorNoise(device, properties), {
    desc: "Explicitly seeded signal-dependent read/shot noise with diagnostic variance",
});
