/**
 * Film-like warm highlight scattering. Extracted energy is redistributed through
 * a two-scale Gaussian kernel instead of simply adding a tinted bloom image.
 * Scratch textures are graph-owned and completely overwritten on every execute.
 */
import {
    ComputePass,
    Properties,
    type RenderData,
    RenderPass,
    RenderPassReflection,
    ResourceBindFlags,
    ResourceFormat,
    registerRenderPass,
    type CompileData,
    type Device,
    type RenderContext,
    type Texture,
} from "@web-falcor/falcor";
import { addColorOutput, addTexInput, dummyTexture } from "../Stylize/StyleCommon.js";
import { PropertyReader } from "../Utils/PropertyReader.js";

const kShaderFile = "RenderPasses/Film/FilmHalation.cs.slang";
// Three full-resolution RGBA32Float scratch textures; explicit graph lifetime.
const kScratchNames = ["extracted", "horizontal", "scattered"] as const;
const kMaximumRadiusPixels = 16;

/** Named dispatch stages keep the host/shader contract visible. */
enum HalationStage {
    Extract = "extract",
    Horizontal = "blurHorizontal",
    Vertical = "blurVertical",
    Composite = "composite",
}

/** Warm, energy-redistributing highlight halo for linear HDR input. */
export class FilmHalation extends RenderPass {
    private mStrength = 0.35;
    private mThreshold = 1;
    private mKnee = 0.5;
    private mRadiusPixels = 6;
    private mTint: [number, number, number] = [1, 0.2, 0.04];
    private readonly mKernels = new Map<HalationStage, ComputePass>();

    constructor(device: Device, properties: Properties) {
        super(device);
        this.setProperties(properties);
    }

    /** Strength is a fraction of extracted energy, so it cannot exceed one. */
    override setProperties(properties: Properties): void {
        const reader = new PropertyReader("FilmHalation", properties);
        const strength = reader.number("strength", this.mStrength, 0, 1);
        const threshold = reader.number("threshold", this.mThreshold, 0, 65536);
        const knee = reader.number("knee", this.mKnee, 0, 65536);
        const radius = reader.number("radiusPixels", this.mRadiusPixels, 0.5, kMaximumRadiusPixels);
        const tint = reader.vector3("tint", this.mTint, 0, 1);
        reader.rejectUnknown();
        this.mStrength = strength;
        this.mThreshold = threshold;
        this.mKnee = knee;
        this.mRadiusPixels = radius;
        this.mTint = tint;
    }

    /** Values can be round-tripped and updated without replacing the pass. */
    override getProperties(): Properties {
        return new Properties({
            strength: this.mStrength,
            threshold: this.mThreshold,
            knee: this.mKnee,
            radiusPixels: this.mRadiusPixels,
            tint: [...this.mTint],
        });
    }

    /** Graph allocation bounds scratch memory to 48 bytes per output pixel. */
    override reflect(compileData: CompileData): RenderPassReflection {
        const reflection = new RenderPassReflection();
        const [width, height] = compileData.defaultTexDims;
        addTexInput(reflection, "src", "Linear HDR scene color");
        addTexInput(reflection, "mask", "Optional extraction weight in red", true);
        addColorOutput(reflection, "dst", "Color with warm highlight energy redistributed", width, height);
        for (const name of kScratchNames) {
            reflection
                .addInternal(name, `FilmHalation ${name}`)
                .texture2D(width, height)
                .format(ResourceFormat.RGBA32Float)
                .bindFlags(ResourceBindFlags.ShaderResource | ResourceBindFlags.UnorderedAccess);
        }
        return reflection;
    }

    /** Four dispatches: extract, horizontal scatter, vertical scatter, composite. */
    override execute(context: RenderContext, renderData: RenderData): void {
        const source = renderData.getTexture("src");
        const destination = renderData.getTexture("dst");
        if (!source || !destination) return;
        if (source.width !== destination.width || source.height !== destination.height) {
            throw new Error("FilmHalation source dimensions must match the graph output");
        }
        if (this.mStrength === 0) {
            context.blit(source, destination);
            return;
        }
        const extracted = renderData.getTexture("extracted")!;
        const horizontal = renderData.getTexture("horizontal")!;
        const scattered = renderData.getTexture("scattered")!;
        const mask = renderData.getTexture("mask");
        if (mask && (mask.width !== destination.width || mask.height !== destination.height)) {
            throw new Error("FilmHalation mask dimensions must match the graph output");
        }
        this.dispatch(HalationStage.Extract, context, source, source, extracted, extracted, mask);
        this.dispatch(HalationStage.Horizontal, context, source, extracted, horizontal, extracted, mask);
        this.dispatch(HalationStage.Vertical, context, source, horizontal, scattered, extracted, mask);
        this.dispatch(HalationStage.Composite, context, source, scattered, destination, extracted, mask);
    }

    /** Entry-specific reflection prunes unused resources; active reads never alias writes. */
    private dispatch(
        entry: HalationStage,
        context: RenderContext,
        source: Texture,
        input: Texture,
        output: Texture,
        extracted: Texture,
        mask: Texture | undefined,
    ): void {
        let kernel = this.mKernels.get(entry);
        if (!kernel) {
            kernel = ComputePass.create(this.device, { path: kShaderFile, csEntry: entry });
            this.mKernels.set(entry, kernel);
        }
        const root = kernel.getRootVar();
        root["CB"]["gDimensions"] = [output.width, output.height];
        root["CB"]["gStrength"] = this.mStrength;
        root["CB"]["gThreshold"] = this.mThreshold;
        root["CB"]["gKnee"] = this.mKnee;
        root["CB"]["gRadiusPixels"] = this.mRadiusPixels;
        root["CB"]["gTint"] = this.mTint;
        root["CB"]["gHasMask"] = mask ? 1 : 0;
        root["gSource"] = source;
        root["gInput"] = input;
        root["gExtracted"] = extracted;
        root["gMask"] = mask ?? dummyTexture(this.device, "in:halation-mask");
        root["gOutput"] = output;
        kernel.execute(context, output.width, output.height);
    }
}

registerRenderPass("FilmHalation", (device, properties) => new FilmHalation(device, properties), {
    desc: "Two-scale warm highlight scattering with local energy removal and preserved alpha",
});
