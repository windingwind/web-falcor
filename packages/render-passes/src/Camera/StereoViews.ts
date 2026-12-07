/**
 * StereoViews: a stereoscopic pair rendered from the scene camera, as a side-by-side image and as per-eye images, for
 * stereo stills, VR previews or depth-from-stereo data.
 *
 * The rig (StereoRig.ts) offsets two eye cameras by half the interpupillary distance to each side of the scene camera
 * and makes them converge at the convergence distance, by default with off-axis (asymmetric) frusta. A
 * MultiViewSubgraph renders each eye through its own inner graph (by default deferred lighting and forward translucency with
 * ray-traced shadows) with the eye camera as the scene camera; the scene camera itself is never modified. A compute
 * kernel (StereoViews.cs.slang) then copies the eyes into the outputs. Eye views are rebuilt from the scene camera every
 * frame, so the rig follows camera motion, zoom and property changes without reallocating anything.
 *
 * At zero interpupillary distance both eyes are the scene camera: each eye equals a mono render of the inner graph.
 *
 * Inputs : none (the pass renders the scene itself)
 * Outputs: sideBySide (2W x H; left eye in the left half)
 *          left, right (optional; W x H each)
 * All outputs use `outputFormat` (RGBA32Float, RGBA16Float or RGBA8Unorm; unorm clamps to [0, 1], no sRGB encoding).
 * W x H is the graph's default resolution; set the scene camera's aspect ratio to W / H as for a mono render.
 */

import {
    ComputePass,
    FieldFlags,
    MultiViewSubgraph,
    Properties,
    RenderGraph,
    RenderPass,
    RenderPassReflection,
    ResourceBindFlags,
    ResourceFormat,
    createPass,
    registerRenderPass,
    type CompileData,
    type DerivedView,
    type Device,
    type RenderContext,
    type RenderData,
    type Texture,
    type ViewGraphBuilder,
} from "@web-falcor/falcor";
import "../GBuffer/GBufferRaster.js";
import "../GBuffer/VBufferRT.js";
import "../PathTracer/PathTracer.js";
import "../RasterLighting/DeferredLighting.js";
import "../RasterLighting/EnvPrefilterPass.js";
import "../RasterLighting/SkyVisibility.js";
import "../RasterLighting/ForwardAlphaBlend.js";
import "../RasterLighting/SceneColorPyramid.js";
import { PropertyReader } from "../Utils/PropertyReader.js";
import { StereoEye, StereoProjection, createStereoEyeViews, stereoLensOf, type StereoRigSettings } from "./StereoRig.js";

const kPassName = "StereoViews";
const kShader = "RenderPasses/Camera/StereoViews.cs.slang";
const kEyeChannel = "color";
// A 64 mm adult average interpupillary distance (Dodgson, "Variation and extrema of human interpupillary distance",
// 2004), in metres, the scene unit of the glTF scenes; 2 m converges on a subject at conversational distance.
const kDefaultInterpupillaryDistance = 0.064;
const kDefaultConvergenceDistance = 2;
// Scene units vary (a miniature in millimetres, a landscape rig with a wide "hyperstereo" baseline): generous bounds
// that only reject nonsense. The convergence distance divides the off-axis shift, so it stays positive.
const kMaxInterpupillaryDistance = 1000;
const kMinConvergenceDistance = 1e-3;
const kMaxConvergenceDistance = 1e6;
const kBytesPerMiB = 1024 * 1024;
// The default lit eye graph owns 52 bytes per eye pixel including the RGBA32Float eye array (measured on vp11), so two
// 1920 x 1080 eyes take about 216 MB; 1 GiB leaves headroom for richer eye graphs.
const kDefaultViewBudgetMiB = 1024;
const kMaxViewBudgetMiB = 16384;

/** Declarative eye rendering pipeline presets (A404 / G72 / A238 DESIGN_P0_1). */
export enum StereoEyePipeline {
    RasterLit = 0,
    RasterFull = 1,
    PathTraced = 2,
}

/** RNG seeding mode for stochastic passes inside StereoViews eye subgraphs. */
export enum StereoRngMode {
    WorldSpace = 0,
    ScreenSpace = 1,
}

/** Readback formats of the outputs. */
export enum StereoOutputFormat {
    RGBA32Float = 0,
    RGBA16Float = 1,
    /** Clamped to [0, 1]; linear values, no sRGB encoding (tone map first for display). */
    RGBA8Unorm = 2,
}

const kResourceFormats: Readonly<Record<StereoOutputFormat, ResourceFormat>> = {
    [StereoOutputFormat.RGBA32Float]: ResourceFormat.RGBA32Float,
    [StereoOutputFormat.RGBA16Float]: ResourceFormat.RGBA16Float,
    [StereoOutputFormat.RGBA8Unorm]: ResourceFormat.RGBA8Unorm,
};

/**
 * The default eye graph: a center-sampled G-buffer and deferred lighting with ray-traced shadows, i.e. the usual mono
 * raster graph. Shadow maps would be fitted to each eye's frustum separately and could disagree between the eyes;
 * ray-traced visibility does not depend on the view. GBuffer.viewW is deliberately not connected: GBufferRaster
 * clears it to zero where there is no geometry, and DeferredLighting would then look the env map up in the zero
 * direction (one flat colour instead of the sky). Without it DeferredLighting takes each pixel's direction from the
 * eye camera (computeRayPinhole, which includes the off-axis shift), for geometry and background alike.
 */
function buildPresetEyeGraph(
    device: Device,
    view: DerivedView,
    pipeline: StereoEyePipeline,
    rngMode: StereoRngMode,
    quantizeScale: number,
    initialOrigin: [number, number, number],
    worldRngPasses: RenderPass[],
): RenderGraph {
    const modeName = rngMode === StereoRngMode.WorldSpace ? "WorldSpace" : "ScreenSpace";
    const graph = new RenderGraph(device, `${kPassName}:${view.name}`);
    if (pipeline === StereoEyePipeline.PathTraced) {
        graph.addPass(createPass(device, "VBufferRT", { samplePattern: "Center", useAlphaTest: true }), "VBuffer");
        const pt = createPass(device, "PathTracer", {
            samplesPerPixel: 4,
            fixedSeed: 1,
            rngMode: modeName,
            worldRngQuantizeScale: quantizeScale,
            worldRngOrigin: initialOrigin,
        });
        worldRngPasses.push(pt);
        graph.addPass(pt, "PT");
        graph.addEdge("VBuffer.vbuffer", "PT.vbuffer");
        return graph;
    }

    const full = pipeline === StereoEyePipeline.RasterFull;
    graph.addPass(createPass(device, "GBufferRaster", { samplePattern: "Center", alphaBlendPolicy: "Exclude", transmissionPolicy: "Exclude" }), "GBuffer");
    graph.addPass(createPass(device, "EnvPrefilterPass", { resolution: 256, mipLevels: 6, sampleCount: 256, updatePolicy: "OnChange" }), "Env");
    const sky = createPass(device, "SkyVisibility", {
        requirePrefiltered: true,
        directionalOcclusion: "BentNormal",
        brdf: "Material",
        ...(full ? { bounces: 3 } : {}),
        rngMode: modeName,
        worldRngQuantizeScale: quantizeScale,
        worldRngOrigin: initialOrigin,
    });
    worldRngPasses.push(sky);
    graph.addPass(sky, "Sky");
    graph.addPass(createPass(device, "DeferredLighting", {
        requirePrefiltered: true,
        skySpecularSamples: 256,
        skySpecularSeed: 0,
        shadowMode: "RayTraced",
        skyLighting: "SkyVisibility",
        ...(full ? { indirectSpecular: true } : {}),
    }), "Lighting");
    graph.addPass(createPass(device, "SceneColorPyramid", {}), "Opaque");
    graph.addPass(createPass(device, "ForwardTranslucency", { requirePrefiltered: true, shadowMode: "RayTraced", skyLighting: "SkyVisibility" }), "Translucency");
    graph.addEdge("GBuffer.vbuffer", "Sky.vbuffer");
    graph.addEdge("Env.envPrefiltered", "Sky.envPrefiltered");
    graph.addEdge("Env.envIrradianceSH", "Sky.envIrradianceSH");
    graph.addEdge("Env.envPrefiltered", "Lighting.envPrefiltered");
    graph.addEdge("Env.envIrradianceSH", "Lighting.envIrradianceSH");
    graph.addEdge("Env.envPrefiltered", "Translucency.envPrefiltered");
    graph.addEdge("Env.envIrradianceSH", "Translucency.envIrradianceSH");
    graph.addEdge("Sky.skyIndirect", "Lighting.skyIndirect");
    if (full) graph.addEdge("Sky.skyBounce", "Lighting.skyBounce");
    graph.addEdge("GBuffer.vbuffer", "Lighting.vbuffer");
    graph.addEdge("Lighting.color", "Opaque.color");
    graph.addEdge("Opaque.pyramid", "Translucency.color");
    graph.addEdge("GBuffer.depth", "Translucency.depth");
    graph.addEdge("Sky.skyIndirect", "Translucency.skyIndirect");
    return graph;
}

function presetEyeOutput(pipeline: StereoEyePipeline): string {
    return pipeline === StereoEyePipeline.PathTraced ? "PT.color" : "Translucency.dst";
}

/** A stereoscopic pair from the scene camera; see the file comment. */
export class StereoViews extends RenderPass {
    private mRig: StereoRigSettings = {
        interpupillaryDistance: kDefaultInterpupillaryDistance,
        convergenceDistance: kDefaultConvergenceDistance,
        projection: StereoProjection.OffAxis,
    };
    private mOutputFormat = StereoOutputFormat.RGBA32Float;
    private mViewBudgetMiB = kDefaultViewBudgetMiB;
    private mEyePipeline = StereoEyePipeline.RasterLit;
    private mRngMode = StereoRngMode.WorldSpace;
    private mWorldRngQuantizeScale = 1.0;

    private mCustomEyeGraph: { build: ViewGraphBuilder; output: string } | null = null;
    private mWorldRngPasses: RenderPass[] = [];
    /** Bumped by setViewGraph or preset changes so that the next execute rebuilds the eyes. */
    private mEyeGraphGeneration = 0;
    private mEyes: MultiViewSubgraph | null = null;
    private mEyesKey = "";

    private mComposePass: ComputePass | null = null;
    /**
     * Bound to unconnected per-eye outputs, one per eye (index = StereoEye): WebGPU needs every binding filled (the kernel
     * skips them), and one texture bound to two writable storage bindings of a dispatch fails validation as aliasing.
     */
    private mPlaceholderOutputs: (Texture | null)[] = [null, null];

    constructor(device: Device, properties: Properties) {
        super(device);
        this.setProperties(properties);
    }

    /** Validates the whole update before applying any of it; an invalid value throws and keeps the previous state. */
    override setProperties(properties: Properties): void {
        const reader = new PropertyReader(kPassName, properties);
        const interpupillaryDistance = reader.number(
            "interpupillaryDistance",
            this.mRig.interpupillaryDistance,
            0,
            kMaxInterpupillaryDistance,
        );
        const convergenceDistance = reader.number(
            "convergenceDistance",
            this.mRig.convergenceDistance,
            kMinConvergenceDistance,
            kMaxConvergenceDistance,
        );
        const projection = reader.enumeration("projection", this.mRig.projection, StereoProjection);
        const outputFormat = reader.enumeration("outputFormat", this.mOutputFormat, StereoOutputFormat);
        const viewBudgetMiB = reader.integer("viewBudgetMiB", this.mViewBudgetMiB, 1, kMaxViewBudgetMiB);
        const eyePipeline = reader.enumeration("eyePipeline", this.mEyePipeline, StereoEyePipeline);
        const rngMode = reader.enumeration("rngMode", this.mRngMode, StereoRngMode);
        const worldRngQuantizeScale = reader.number("worldRngQuantizeScale", this.mWorldRngQuantizeScale, 0.25, 4.0);
        reader.rejectUnknown();
        const presetChanged =
            eyePipeline !== this.mEyePipeline ||
            rngMode !== this.mRngMode ||
            worldRngQuantizeScale !== this.mWorldRngQuantizeScale;
        this.mRig = { interpupillaryDistance, convergenceDistance, projection };
        this.mOutputFormat = outputFormat;
        this.mViewBudgetMiB = viewBudgetMiB;
        this.mEyePipeline = eyePipeline;
        this.mRngMode = rngMode;
        this.mWorldRngQuantizeScale = worldRngQuantizeScale;
        if (presetChanged) {
            this.mCustomEyeGraph = null;
            this.mEyeGraphGeneration++;
        }
    }

    /** Every property, enums by name; feeding it back to setProperties is a no-op. */
    override getProperties(): Properties {
        return new Properties({
            interpupillaryDistance: this.mRig.interpupillaryDistance,
            convergenceDistance: this.mRig.convergenceDistance,
            projection: StereoProjection[this.mRig.projection]!,
            outputFormat: StereoOutputFormat[this.mOutputFormat]!,
            viewBudgetMiB: this.mViewBudgetMiB,
            eyePipeline: StereoEyePipeline[this.mEyePipeline]!,
            rngMode: StereoRngMode[this.mRngMode]!,
            worldRngQuantizeScale: this.mWorldRngQuantizeScale,
        });
    }

    /** The current rig parameters. */
    get rig(): StereoRigSettings {
        return this.mRig;
    }

    /**
     * Replaces the graph that renders each eye (by default deferred lighting and forward translucency), e.g. with a path tracer
     * or a G-buffer channel. `buildGraph` is called once per eye; `colorOutput` ("Pass.field") is the output shown.
     * Takes effect on the next execute, which releases the previous eyes first.
     */
    setViewGraph(buildGraph: ViewGraphBuilder, colorOutput: string): void {
        if (typeof buildGraph !== "function") throw new Error(`${kPassName}: setViewGraph needs a graph builder function`);
        if (typeof colorOutput !== "string" || colorOutput.lastIndexOf(".") <= 0 || colorOutput.endsWith(".")) {
            throw new Error(`${kPassName}: setViewGraph output must be "Pass.field", got ${JSON.stringify(colorOutput)}`);
        }
        this.mCustomEyeGraph = { build: buildGraph, output: colorOutput };
        this.mEyeGraphGeneration++;
    }

    /** The eye renderer of the last execute (view i = StereoEye i); null before the first execute. */
    get eyes(): MultiViewSubgraph | null {
        return this.mEyes;
    }

    /** Starts a new history in both eyes (for stateful passes inside the eye graphs). */
    resetHistory(): void {
        this.mEyes?.resetHistory();
    }

    /** Bytes of owned GPU memory: the eye graphs and the eye array. */
    get allocatedBytes(): number {
        return this.mEyes?.allocatedBytes ?? 0;
    }

    /** Releases all owned GPU memory; the pass stays usable and re-renders the eyes on its next execute. */
    dispose(context: RenderContext): void {
        this.mEyes?.dispose(context);
        const placeholders = this.mPlaceholderOutputs.filter((placeholder): placeholder is Texture => placeholder !== null);
        if (placeholders.length > 0) context.submit();
        for (const placeholder of placeholders) placeholder.destroy();
        this.mPlaceholderOutputs = [null, null];
    }

    override reflect(compileData: CompileData): RenderPassReflection {
        const reflection = new RenderPassReflection();
        const [width, height] = compileData.defaultTexDims;
        const format = kResourceFormats[this.mOutputFormat];
        const bindFlags = ResourceBindFlags.UnorderedAccess | ResourceBindFlags.ShaderResource;
        reflection
            .addOutput("sideBySide", "Both eyes side by side (left eye in the left half)")
            .texture2D(2 * width, height)
            .format(format)
            .bindFlags(bindFlags);
        reflection.addOutput("left", "Left eye").texture2D(width, height).format(format).bindFlags(bindFlags).flags(FieldFlags.Optional);
        reflection.addOutput("right", "Right eye").texture2D(width, height).format(format).bindFlags(bindFlags).flags(FieldFlags.Optional);
        return reflection;
    }

    override execute(context: RenderContext, renderData: RenderData): void {
        const sideBySide = renderData.getTexture("sideBySide");
        if (!sideBySide) return;
        const left = renderData.getTexture("left") ?? null;
        const right = renderData.getTexture("right") ?? null;
        const scene = this.scene;
        if (!scene) throw new Error(`${kPassName}: needs a scene (the pass renders the eyes itself)`);

        const eyeWidth = sideBySide.width / 2;
        const eyeHeight = sideBySide.height;
        const views = createStereoEyeViews(this.mRig, stereoLensOf(scene.camera));
        const pos = scene.camera.getPosition();
        const origin: [number, number, number] = [pos.x, pos.y, pos.z];
        const eyes = this.prepareEyes(context, eyeWidth, eyeHeight, views, origin);
        if (this.mRngMode === StereoRngMode.WorldSpace && this.mWorldRngPasses.length > 0) {
            for (const pass of this.mWorldRngPasses) {
                pass.setProperties(new Properties({ worldRngOrigin: origin }));
            }
        }
        eyes.execute(context, scene);
        this.compose(context, eyes.getChannel(kEyeChannel)!, sideBySide, left, right);
    }

    /** The eye renderer for the eye resolution, budget and eye graph, with this frame's views; rebuilt when one changed. */
    private prepareEyes(
        context: RenderContext,
        width: number,
        height: number,
        views: readonly DerivedView[],
        initialOrigin: [number, number, number],
    ): MultiViewSubgraph {
        const key = `${width}x${height}:${this.mViewBudgetMiB}:${this.mEyeGraphGeneration}`;
        if (this.mEyes && key === this.mEyesKey) {
            this.mEyes.setViews(views);
            return this.mEyes;
        }
        this.mEyes?.dispose(context);
        this.mWorldRngPasses = [];
        const custom = this.mCustomEyeGraph;
        const buildGraph: ViewGraphBuilder = custom
            ? custom.build
            : (device, view) =>
                buildPresetEyeGraph(device, view, this.mEyePipeline, this.mRngMode, this.mWorldRngQuantizeScale, initialOrigin, this.mWorldRngPasses);
        const eyeOutput = custom ? custom.output : presetEyeOutput(this.mEyePipeline);
        this.mEyes = new MultiViewSubgraph(this.device, {
            views,
            width,
            height,
            channels: { [kEyeChannel]: eyeOutput },
            buildGraph,
            maxBytes: this.mViewBudgetMiB * kBytesPerMiB,
            name: `${kPassName}::eyes`,
        });
        this.mEyesKey = key;
        return this.mEyes;
    }

    /** StereoViews.cs.slang: the eye array into the side-by-side and per-eye outputs. */
    private compose(context: RenderContext, eyeArray: Texture, sideBySide: Texture, left: Texture | null, right: Texture | null): void {
        this.mComposePass ??= ComputePass.create(this.device, { path: kShader });
        const root = this.mComposePass.getRootVar();
        const constants = root["CB"];
        constants["gEyeDim"] = [eyeArray.width, eyeArray.height];
        constants["gWriteLeft"] = left ? 1 : 0;
        constants["gWriteRight"] = right ? 1 : 0;
        constants["gClampToUnit"] = this.mOutputFormat === StereoOutputFormat.RGBA8Unorm ? 1 : 0;
        root["gEyes"] = eyeArray;
        root["gSideBySide"] = sideBySide;
        root["gLeft"] = left ?? this.placeholderOutput(context, StereoEye.Left, sideBySide.format);
        root["gRight"] = right ?? this.placeholderOutput(context, StereoEye.Right, sideBySide.format);
        this.mComposePass.execute(context, sideBySide.width, sideBySide.height);
    }

    /** The 1 x 1 storage texture in the output format standing in for the unconnected output of `eye`. */
    private placeholderOutput(context: RenderContext, eye: StereoEye, format: ResourceFormat): Texture {
        const current = this.mPlaceholderOutputs[eye] ?? null;
        if (current?.format === format) return current;
        if (current) {
            // Recorded commands may still reference the old placeholder; submit before destroying it.
            context.submit();
            current.destroy();
        }
        const placeholder = this.device.createTexture2D(
            1,
            1,
            format,
            1,
            1,
            undefined,
            ResourceBindFlags.UnorderedAccess | ResourceBindFlags.ShaderResource,
        );
        placeholder.name = `${kPassName}::placeholder${StereoEye[eye]}`;
        this.mPlaceholderOutputs[eye] = placeholder;
        return placeholder;
    }
}

registerRenderPass(kPassName, (device, properties) => new StereoViews(device, properties), {
    desc: "Stereoscopic pair (side by side and per eye) from the scene camera, off-axis or toe-in",
});
