/** World-space ambient visibility within a finite contact radius. */

import {
    ComputePass,
    Properties,
    RenderPass,
    RenderPassReflection,
    ResourceBindFlags,
    ResourceFormat,
    registerRenderPass,
    type CompileData,
    type Device,
    type RenderContext,
    type RenderData,
} from "@web-falcor/falcor";
import { PropertyReader } from "../Utils/PropertyReader.js";

const kPassName = "ContactAO";
const kShader = "RenderPasses/ContactAO/ContactAO.cs.slang";
// The item recipes use metre-scale scenes. Keep ray length and cost explicit and bounded.
const kDefaultRadius = 0.6;
const kDefaultSamples = 32;
const kMaxSamples = 128;

/** Reports cosine-weighted visibility using rays against the scene, including geometry outside the frame. */
export class ContactAO extends RenderPass {
    private mRadius = kDefaultRadius;
    private mSamples = kDefaultSamples;
    private mKernel: ComputePass | null = null;
    private mDefinesKey = "";

    constructor(device: Device, properties: Properties) {
        super(device);
        this.setProperties(properties);
    }

    override setProperties(properties: Properties): void {
        const reader = new PropertyReader(kPassName, properties);
        const radius = reader.number("radius", this.mRadius, 0.001, 100);
        const samples = reader.integer("samples", this.mSamples, 1, kMaxSamples);
        reader.rejectUnknown();
        this.mRadius = radius;
        this.mSamples = samples;
    }

    override getProperties(): Properties {
        return new Properties({ radius: this.mRadius, samples: this.mSamples });
    }

    override reflect(compileData: CompileData): RenderPassReflection {
        const reflection = new RenderPassReflection();
        const [width, height] = compileData.defaultTexDims;
        reflection.addInput("vbuffer", "Visible scene hits from a raster or ray G-buffer")
            .bindFlags(ResourceBindFlags.ShaderResource);
        reflection.addOutput("ao", "Contact visibility in RGB (1 is unoccluded), alpha 1")
            .texture2D(width, height)
            .format(ResourceFormat.RGBA32Float)
            .bindFlags(ResourceBindFlags.ShaderResource | ResourceBindFlags.UnorderedAccess);
        return reflection;
    }

    override execute(context: RenderContext, renderData: RenderData): void {
        const output = renderData.getTexture("ao")!;
        const scene = this.scene;
        if (!scene) {
            context.clearTexture(output, [1, 1, 1, 1]);
            return;
        }

        const defines = scene.getSceneDefines();
        const key = defines.key();
        if (!this.mKernel || this.mDefinesKey !== key) {
            this.mKernel = ComputePass.create(this.device, { path: kShader, defines });
            this.mDefinesKey = key;
        }

        const root = this.mKernel.getRootVar();
        scene.bindShaderData(root);
        root["CB"]!["gFrameDim"] = [output.width, output.height];
        root["CB"]!["gRadius"] = this.mRadius;
        root["CB"]!["gSamples"] = this.mSamples;
        root["gVBuffer"] = renderData.getTexture("vbuffer")!;
        root["gOutput"] = output;
        this.mKernel.execute(context, output.width, output.height);
    }
}

registerRenderPass(kPassName, (device, props) => new ContactAO(device, props), {
    desc: "World-space contact ambient occlusion with bounded, deterministic scene rays",
});
