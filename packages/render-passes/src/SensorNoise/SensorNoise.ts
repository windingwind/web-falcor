/** Seeded signal-dependent camera noise for embodied-camera appearance tasks. */
import {
    ComputePass, Properties, RenderData, RenderPass, RenderPassReflection,
    registerRenderPass, type CompileData, type Device, type RenderContext,
} from "@web-falcor/falcor";
import { addColorOutput, addTexInput } from "../Stylize/StyleCommon.js";

const kShaderFile = "RenderPasses/SensorNoise/SensorNoise.cs.slang";
// Variance = shotNoise * signal + readNoise^2, in normalized sensor intensity.
const kDefaults = { readNoise: 0.015, shotNoise: 0.005, chroma: 0.3, seed: 23, time: 0, fps: 24 };

/** Add independently seeded sensor noise and retain a diagnostic residual. */
export class SensorNoise extends RenderPass {
    private mParameters = { ...kDefaults };
    private mPass: ComputePass | null = null;

    constructor(device: Device, properties: Properties) {
        super(device);
        for (const key of Object.keys(kDefaults) as (keyof typeof kDefaults)[]) {
            this.mParameters[key] = Number(properties.get(key, kDefaults[key]));
        }
    }

    override getProperties(): Properties { return new Properties({ ...this.mParameters }); }

    /** Derive the sample frame from an explicit time, independently of run order. */
    setTime(time: number): void { this.mParameters.time = time; }

    override reflect(compileData: CompileData): RenderPassReflection {
        const reflection = new RenderPassReflection();
        addTexInput(reflection, "src", "Linear sensor signal");
        addColorOutput(reflection, "dst", "Noisy camera signal", ...compileData.defaultTexDims);
        addColorOutput(reflection, "residual", "Noise residual and expected variance", ...compileData.defaultTexDims);
        return reflection;
    }

    override execute(context: RenderContext, data: RenderData): void {
        const source = data.getTexture("src"), destination = data.getTexture("dst");
        const residual = data.getTexture("residual");
        if (!source || !destination || !residual) return;
        this.mPass ??= ComputePass.create(this.device, { path: kShaderFile });
        const root = this.mPass.getRootVar();
        root["CB"]!["gFrameDim"] = [destination.width, destination.height];
        root["CB"]!["gReadNoise"] = Math.max(0, this.mParameters.readNoise);
        root["CB"]!["gShotNoise"] = Math.max(0, this.mParameters.shotNoise);
        root["CB"]!["gChroma"] = Math.min(Math.max(this.mParameters.chroma, 0), 1);
        root["CB"]!["gSeed"] = (this.mParameters.seed + Math.round(this.mParameters.time * this.mParameters.fps) * 7919) >>> 0;
        root["gSrc"] = source;
        root["gDst"] = destination;
        root["gResidual"] = residual;
        this.mPass.execute(context, destination.width, destination.height);
    }
}

registerRenderPass("SensorNoise", (device, properties) => new SensorNoise(device, properties), {
    desc: "Explicitly seeded signal-dependent read/shot noise with diagnostic variance",
});
