/**
 * Minimal path tracer mirroring Source/RenderPasses/MinimalPathTracer.
 * Shader is the WebFalcor megakernel override (docs §5): the upstream
 * path-tracing logic runs as a compute kernel over software ray queries.
 */

import {
    ComputePass,
    FieldFlags,
    Properties,
    RenderData,
    kRenderPassPRNGDimension,
    RenderPass,
    RenderPassReflection,
    ResourceBindFlags,
    ResourceFormat,
    SAMPLE_GENERATOR_UNIFORM,
    SampleGenerator,
    registerRenderPass,
    type CompileData,
    type Device,
    type RenderContext,
    type UIWidgets,
    GeometryType,
    Logger,
} from "@web-falcor/falcor";
import { PropertyReader } from "../Utils/PropertyReader.js";

const kShaderFile = "RenderPasses/MinimalPathTracer/MinimalPathTracer.rt.slang";
const kDefaultMaxBounces = 3;
const kDefaultMaxTransmissionBounces = 10;
const kMaxBounceLimit = 254;
const kDefaultMaxTransparentBounces = 8;

export class MinimalPathTracer extends RenderPass {
    private pass: ComputePass | null = null;
    private frameCount = 0;
    private maxBounces = kDefaultMaxBounces;
    private maxTransmissionBounces = kDefaultMaxTransmissionBounces;
    private useImportanceSampling = true;
    private maxTransparentBounces = kDefaultMaxTransparentBounces;
    private computeDirect = true;
    /** Pass-wide Cycles geometry cutoff in [0, 1]. Cycles authors it per object. */
    private shadowTerminatorGeometryOffset = 0.1;
    private sampleGenerator: SampleGenerator;

    constructor(device: Device, props: Properties) {
        super(device);
        this.setProperties(props);
        this.sampleGenerator = SampleGenerator.create(device, SAMPLE_GENERATOR_UNIFORM);
    }

    /** Validates and applies property updates atomically (V3: rejects unknown keys and invalid values). */
    override setProperties(props: Properties): void {
        const reader = new PropertyReader("MinimalPathTracer", props);
        const maxBounces = reader.roundedInteger("maxBounces", this.maxBounces, 0, kMaxBounceLimit);
        const maxTransmissionBounces = reader.integer("maxTransmissionBounces", this.maxTransmissionBounces, 0, kMaxBounceLimit);
        const maxTransparentBounces = reader.integer("maxTransparentBounces", this.maxTransparentBounces, 0, kMaxBounceLimit);
        const computeDirect = reader.boolean("computeDirect", this.computeDirect);
        const useImportanceSampling = reader.boolean("useImportanceSampling", this.useImportanceSampling);
        const shadowTerminatorGeometryOffset = reader.number("shadowTerminatorGeometryOffset", this.shadowTerminatorGeometryOffset, 0, 1);
        reader.rejectUnknown();
        this.maxBounces = maxBounces;
        this.maxTransmissionBounces = maxTransmissionBounces;
        this.maxTransparentBounces = maxTransparentBounces;
        this.computeDirect = computeDirect;
        this.useImportanceSampling = useImportanceSampling;
        this.shadowTerminatorGeometryOffset = shadowTerminatorGeometryOffset;
        this.pass = null;
    }

    override reflect(compileData: CompileData): RenderPassReflection {
        const r = new RenderPassReflection();
        const [w, h] = compileData.defaultTexDims;
        r.addInput("vbuffer", "Packed hit information").bindFlags(ResourceBindFlags.ShaderResource);
        r.addInput("viewW", "View direction (world)").bindFlags(ResourceBindFlags.ShaderResource).flags(FieldFlags.Optional);
        r.addOutput("color", "Output radiance")
            .texture2D(w, h)
            .format(ResourceFormat.RGBA32Float)
            .bindFlags(ResourceBindFlags.UnorderedAccess | ResourceBindFlags.ShaderResource);
        return r;
    }

    override setScene(scene: typeof this.scene): void {
        super.setScene(scene);
        // Mirrors native: custom primitives need an intersection shader this pass lacks.
        if (scene?.hasGeometryType(GeometryType.Custom)) Logger.warning("MinimalPathTracer: This render pass does not support custom primitives.");
        this.pass = null;
        this.frameCount = 0;
    }

    override getProperties(): Properties {
        return new Properties({
            maxBounces: this.maxBounces,
            ...(this.maxTransparentBounces === kDefaultMaxTransparentBounces ? {} : { maxTransparentBounces: this.maxTransparentBounces }),
            computeDirect: this.computeDirect,
            useImportanceSampling: this.useImportanceSampling,
            ...(this.shadowTerminatorGeometryOffset !== 0.1 ? { shadowTerminatorGeometryOffset: this.shadowTerminatorGeometryOffset } : {}),
            ...(this.maxTransmissionBounces === kDefaultMaxTransmissionBounces ? {} : { maxTransmissionBounces: this.maxTransmissionBounces }),
        });
    }

    /** Mirrors MinimalPathTracer::renderUI (all defines -> kernel rebuild). */
    override renderUI(ui: UIWidgets): void {
        const rebuild = <T>(set: (v: T) => void) => (v: T) => {
            set(v);
            this.pass = null;
        };
        ui.slider("Max secondary bounces", this.maxBounces, 0, kMaxBounceLimit, 1, rebuild((v) => (this.maxBounces = Math.round(v))));
        ui.slider("Max transmission bounces", this.maxTransmissionBounces, 0, kMaxBounceLimit, 1, rebuild((v) => (this.maxTransmissionBounces = Math.round(v))));
        ui.slider("Max transparent bounces", this.maxTransparentBounces, 0, kMaxBounceLimit, 1, rebuild((v) => (this.maxTransparentBounces = Math.round(v))));
        ui.checkbox("Evaluate direct illumination", this.computeDirect, rebuild((v) => (this.computeDirect = v)));
        ui.checkbox("Use importance sampling", this.useImportanceSampling, rebuild((v) => (this.useImportanceSampling = v)));
    }

    override execute(ctx: RenderContext, renderData: RenderData): void {
        if (!this.scene) return;
        const color = renderData.getTexture("color")!;
        if (!this.pass) {
            const defines = this.scene.getSceneDefines().addAll({
                MAX_BOUNCES: this.maxBounces,
                SHADOW_TERMINATOR_GEOMETRY_OFFSET: this.shadowTerminatorGeometryOffset,
                MAX_TRANSMISSION_BOUNCES: this.maxTransmissionBounces,
                MAX_TRANSPARENT_BOUNCES: this.maxTransparentBounces,
                COMPUTE_DIRECT: this.computeDirect ? 1 : 0,
                USE_IMPORTANCE_SAMPLING: this.useImportanceSampling ? 1 : 0,
                USE_ANALYTIC_LIGHTS: this.scene.useAnalyticLights ? 1 : 0,
                USE_EMISSIVE_LIGHTS: this.scene.useEmissiveLights ? 1 : 0,
                USE_ENV_LIGHT: this.scene.useEnvLight ? 1 : 0,
                USE_ENV_BACKGROUND: this.scene.useEnvBackground ? 1 : 0,
                is_valid_gViewW: 0,
            });
            defines.addAll(this.sampleGenerator.getDefines());
            this.pass = ComputePass.create(this.device, { path: kShaderFile, defines });
        }
        const root = this.pass.getRootVar();
        this.scene.bindShaderData(root);
        root["CB"]["gFrameDim"] = [color.width, color.height];
        root["CB"]["gFrameCount"] = this.frameCount;
        root["CB"]["gPRNGDimension"] = (renderData.dictionary.get(kRenderPassPRNGDimension) as number | undefined) ?? 0;
        root["gVBuffer"] = renderData.getTexture("vbuffer")!;
        root["gOutputColor"] = color;
        this.pass.execute(ctx, color.width, color.height);
        this.frameCount++;
    }
}

registerRenderPass("MinimalPathTracer", (device, props) => new MinimalPathTracer(device, props));
