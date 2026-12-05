/** Procedural paper fibres and warm paper tint for composed ink-wash recipes. */
import {
    ComputePass, Properties, RenderData, RenderPass, RenderPassReflection,
    registerRenderPass, type CompileData, type Device, type RenderContext,
} from "@web-falcor/falcor";
import { addColorOutput, addTexInput } from "./StyleCommon.js";
import { kUnbounded } from "./StyleProperties.js";
import { PropertyReader } from "../Utils/PropertyReader.js";

const kShaderFile = "RenderPasses/Stylize/PaperOverlay.cs.slang";
/**
 * `relief` scales the fibre and grain relief term (about 6% RMS at 1). The default 1 runs the original kernel (no
 * defines), so it reproduces the original bytes; any other value runs the PAPER_RELIEF_SCALED variant. The range
 * [0, kMaxPaperRelief] keeps the paper factor positive, so the shader's clamp at zero never engages.
 */
const kDefaults = { strength: 0.25, scale: 1, seed: 73, tint: [0.98, 0.95, 0.86], relief: 1 };
/** Largest relief amplitude: the relief term then spans +-0.84, so the paper factor stays above 0.16 * tint. */
export const kMaxPaperRelief = 6;

/** Add deterministic paper texture after the ink colour and soft-wash stages. */
export class PaperOverlay extends RenderPass {
    private mParameters = { ...kDefaults };
    private mPass: ComputePass | null = null;
    private mScaledPass: ComputePass | null = null;

    constructor(device: Device, properties: Properties) {
        super(device);
        this.setProperties(properties);
    }

    /**
     * strength, scale, seed and relief keep any finite value because execute() clamps them (strength to [0, 1], scale to at
     * least 0.1, seed to a non-negative integer, relief to [0, kMaxPaperRelief]); the clamp is the documented behaviour that
     * the GPU test PaperOverlay.reliefScalesTheReliefTerm pins (relief above kMaxPaperRelief clamps), so it is not rejected here.
     */
    override setProperties(properties: Properties): void {
        const reader = new PropertyReader("PaperOverlay", properties);
        const strength = reader.number("strength", this.mParameters.strength, -kUnbounded, kUnbounded);
        const scale = reader.number("scale", this.mParameters.scale, -kUnbounded, kUnbounded);
        // Seed domain is the pre-A221 effective one: any finite number fed gSeed (a uint) through Math.max(0, round) in execute(),
        // so there is no 1e6 cap (a seed such as 4294967295 was valid on main).
        const seed = reader.number("seed", this.mParameters.seed, -Number.MAX_VALUE, Number.MAX_VALUE);
        const tint = reader.vector3("tint", this.mParameters.tint as [number, number, number], -kUnbounded, kUnbounded);
        const relief = reader.number("relief", this.mParameters.relief, -Number.MAX_VALUE, Number.MAX_VALUE);
        reader.rejectUnknown();
        this.mParameters = { strength, scale, seed, tint, relief };
    }

    override getProperties(): Properties { return new Properties({ ...this.mParameters, tint: [...this.mParameters.tint] }); }

    override reflect(compileData: CompileData): RenderPassReflection {
        const reflection = new RenderPassReflection();
        addTexInput(reflection, "src", "Ink/wash colour");
        addColorOutput(reflection, "dst", "Ink on procedural paper", ...compileData.defaultTexDims);
        return reflection;
    }

    override execute(context: RenderContext, data: RenderData): void {
        const source = data.getTexture("src"), destination = data.getTexture("dst");
        if (!source || !destination) return;
        if (this.mParameters.strength === 0) { context.copyTexture(destination, source); return; }
        const relief = Math.min(Math.max(this.mParameters.relief, 0), kMaxPaperRelief);
        const pass = relief === 1 ? (this.mPass ??= ComputePass.create(this.device, { path: kShaderFile }))
            : (this.mScaledPass ??= ComputePass.create(this.device, { path: kShaderFile, defines: { PAPER_RELIEF_SCALED: 1 } }));
        const root = pass.getRootVar();
        root["CB"]!["gFrameDim"] = [destination.width, destination.height];
        root["CB"]!["gStrength"] = Math.min(Math.max(this.mParameters.strength, 0), 1);
        root["CB"]!["gScale"] = Math.max(this.mParameters.scale, 0.1);
        root["CB"]!["gSeed"] = Math.max(0, Math.round(this.mParameters.seed));
        root["CB"]!["gTint"] = this.mParameters.tint;
        if (relief !== 1) root["CB"]!["gRelief"] = relief;
        root["gSrc"] = source;
        root["gDst"] = destination;
        pass.execute(context, destination.width, destination.height);
    }
}

registerRenderPass("PaperOverlay", (device, properties) => new PaperOverlay(device, properties), {
    desc: "Seeded procedural paper fibres and tint for composed ink and watercolour looks",
});
