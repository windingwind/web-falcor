/**
 * TrueWideAngleProjection: real fisheye and wide rectilinear images (equidistant, stereographic, equisolid,
 * rectilinear; fields of view up to 360 degrees), as in the fisheye shots of Kendrick Lamar's "HUMBLE." (2017),
 * The Favourite (2018) or Requiem for a Dream (2000).
 *
 * The image is not a warped perspective frame: a barrel warp can only redistribute what a perspective image already
 * contains. Instead a MultiViewSubgraph renders the six cube faces around the camera position (each with its own inner
 * graph and camera history, the main camera untouched), and every output pixel looks up the face that sees its ray
 * direction. Everything around the camera is therefore available, including what lies behind it.
 *
 * The optical axis is the scene camera's forward direction, image up its up vector. The field of view spans the
 * shorter image side (Circular: pixels outside the image circle show `outsideColor`) or the diagonal (FullFrame).
 * The camera's own field of view, jitter and aperture do not apply: the lens defines the projection.
 *
 * Inputs : none (the pass renders the scene itself)
 * Outputs: dst  (RGBA32Float color; outside the image circle = outsideColor)
 *          posW (optional; RGBA32Float world position of the nearest face texel, w = 0 without geometry or outside)
 */

import {
    ComputePass,
    FieldFlags,
    MultiViewSubgraph,
    Properties,
    RenderPass,
    RenderPassReflection,
    ResourceBindFlags,
    ResourceFormat,
    TextureFilteringMode,
    TextureAddressingMode,
    buildRenderGraphFromSpec,
    cloneSubgraphSpec,
    createCubeFaceViews,
    cubeFaceTanHalfFov,
    kCubeFaceBases,
    registerRenderPass,
    validateSubgraphSpec,
    type CompileData,
    type Device,
    type PropertyValue,
    type RenderContext,
    type RenderData,
    type Sampler,
    type SubgraphSpec,
    type Texture,
    type ViewGraphBuilder,
} from "@web-falcor/falcor";
import "../GBuffer/GBufferRaster.js";
import "../RasterLighting/DeferredLighting.js";
import "../RasterLighting/EnvPrefilterPass.js";
import "../RasterLighting/SkyVisibility.js";
import "../RasterLighting/ForwardAlphaBlend.js";
import "../RasterLighting/SceneColorPyramid.js";
import {
    FisheyeFraming,
    LensProjection,
    imageCircleRadiusPixels,
    kMinFieldOfViewDegrees,
    maxFieldOfViewDegrees,
} from "./WideAngleProjection.js";

const kPassName = "TrueWideAngleProjection";
const kShader = "RenderPasses/Lens/TrueWideAngleProjection.cs.slang";
const kColorChannel = "color";
const kPositionChannel = "posW";
// One texel on every side of each face lies beyond the 90 degree face, so the 2x2 bilinear footprint of any direction
// on the face reads rendered texels, never clamped ones from the edge (no seams between faces).
const kGuardBandPixels = 1;
// Smallest useful face (an 8 x 8 inner face after the guard band would be all seams) and WebGPU's 8192 texture limit
// halved: six 4096^2 faces with a G-buffer already take several GB.
const kMinFaceResolution = 16;
const kMaxFaceResolution = 4096;
const kBytesPerMiB = 1024 * 1024;
// Six 512^2 faces with the default lit graph take about 132 MB; 1 GiB leaves room for 1024^2 faces or richer graphs.
const kDefaultViewBudgetMiB = 1024;
const kMaxViewBudgetMiB = 16384;
const kDegreesToRadians = Math.PI / 180;

type Color4 = [number, number, number, number];

/** Inner outputs of a per-face graph that the pass reads. */
export interface WideAngleViewOutputs {
    /** Linear color ("Pass.field"; any float format). */
    readonly color: string;
    /** World position as GBufferRaster's posW writes it (w = 0 without geometry). */
    readonly position: string;
}

/**
 * Builds the editable declarative `SubgraphSpec` for the default per-face lit graph:
 * a center-sampled G-buffer, sky visibility, deferred lighting with ray-traced shadows, and forward translucency.
 */
function defaultFaceGraphSpec(): SubgraphSpec {
    return {
        passes: [
            { name: "GBuffer", type: "GBufferRaster", properties: { samplePattern: "Center", alphaBlendPolicy: "Exclude", transmissionPolicy: "Exclude" } },
            { name: "Env", type: "EnvPrefilterPass", properties: { resolution: 256, mipLevels: 6, sampleCount: 256, updatePolicy: "OnChange" } },
            { name: "Sky", type: "SkyVisibility", properties: { requirePrefiltered: true, directionalOcclusion: "BentNormal", brdf: "Material" } },
            { name: "Lighting", type: "DeferredLighting", properties: { requirePrefiltered: true, skySpecularSamples: 256, skySpecularSeed: 0, shadowMode: "RayTraced", skyLighting: "SkyVisibility" } },
            { name: "Opaque", type: "SceneColorPyramid", properties: {} },
            { name: "Translucency", type: "ForwardTranslucency", properties: { requirePrefiltered: true, shadowMode: "RayTraced", skyLighting: "SkyVisibility" } },
        ],
        edges: [
            ["GBuffer.vbuffer", "Sky.vbuffer"],
            ["GBuffer.viewW", "Sky.viewW"],
            ["Env.envPrefiltered", "Sky.envPrefiltered"],
            ["Env.envIrradianceSH", "Sky.envIrradianceSH"],
            ["Env.envPrefiltered", "Lighting.envPrefiltered"],
            ["Env.envIrradianceSH", "Lighting.envIrradianceSH"],
            ["Env.envPrefiltered", "Translucency.envPrefiltered"],
            ["Env.envIrradianceSH", "Translucency.envIrradianceSH"],
            ["Sky.skyIndirect", "Lighting.skyIndirect"],
            ["GBuffer.vbuffer", "Lighting.vbuffer"],
            ["GBuffer.viewW", "Lighting.viewW"],
            ["Lighting.color", "Opaque.color"],
            ["Opaque.pyramid", "Translucency.color"],
            ["GBuffer.depth", "Translucency.depth"],
            ["Sky.skyIndirect", "Translucency.skyIndirect"],
        ],
        outputs: { color: "Translucency.dst", position: "GBuffer.posW" },
    };
}

/** Fisheye / wide-angle image assembled from cube faces rendered around the camera. */
export class TrueWideAngleProjection extends RenderPass {
    private mProjection = LensProjection.Equidistant;
    private mFieldOfViewDegrees = 180;
    private mFraming = FisheyeFraming.Circular;
    private mFaceResolution = 512;
    private mOutsideColor: Color4 = [0, 0, 0, 1];
    private mViewBudgetMiB = kDefaultViewBudgetMiB;

    private mViewGraphSpec: SubgraphSpec | null = null;
    private mCustomFaceGraph: { build: ViewGraphBuilder; outputs: WideAngleViewOutputs } | null = null;
    /** Bumped by setViewGraph or viewGraph property changes so that the next execute rebuilds the faces. */
    private mFaceGraphGeneration = 0;
    private mSubgraph: MultiViewSubgraph | null = null;
    private mSubgraphKey = "";

    private mPass: ComputePass | null = null;
    private mLinearSampler: Sampler | null = null;
    /** Bound to gOutputPosition when posW is unconnected (WebGPU needs every binding filled; the kernel skips it). */
    private mPlaceholderOutput: Texture | null = null;

    constructor(device: Device, properties: Properties) {
        super(device);
        this.setProperties(properties);
    }

    /** Validates the whole update before applying any of it; an invalid value throws and keeps the previous state. */
    override setProperties(properties: Properties): void {
        rejectUnknownProperties(properties);
        const projection = readEnum(properties, "projection", LensProjection, this.mProjection);
        const fieldOfView = readNumber(
            properties,
            "fieldOfView",
            this.mFieldOfViewDegrees,
            kMinFieldOfViewDegrees,
            maxFieldOfViewDegrees(projection),
        );
        const framing = readEnum(properties, "framing", FisheyeFraming, this.mFraming);
        const faceResolution = readInteger(properties, "faceResolution", this.mFaceResolution, kMinFaceResolution, kMaxFaceResolution);
        const outsideColor = readColor(properties, "outsideColor", this.mOutsideColor);
        const viewBudgetMiB = readInteger(properties, "viewBudgetMiB", this.mViewBudgetMiB, 1, kMaxViewBudgetMiB);
        let viewGraph = this.mViewGraphSpec;
        if (properties.has("viewGraph")) {
            const raw = properties.getOpt("viewGraph");
            viewGraph = raw === null || raw === undefined ? null : validateSubgraphSpec(this.device, kPassName, raw, [kColorChannel, kPositionChannel]);
        }
        const viewGraphChanged = JSON.stringify(viewGraph) !== JSON.stringify(this.mViewGraphSpec);
        this.mProjection = projection;
        this.mFieldOfViewDegrees = fieldOfView;
        this.mFraming = framing;
        this.mFaceResolution = faceResolution;
        this.mOutsideColor = outsideColor;
        this.mViewBudgetMiB = viewBudgetMiB;
        this.mViewGraphSpec = viewGraph;
        if (viewGraphChanged) {
            this.mCustomFaceGraph = null;
            this.mFaceGraphGeneration++;
        }
    }

    /** Every property with enums by name; feeding it back to setProperties is a no-op. */
    override getProperties(): Properties {
        return new Properties({
            projection: LensProjection[this.mProjection]!,
            fieldOfView: this.mFieldOfViewDegrees,
            framing: FisheyeFraming[this.mFraming]!,
            faceResolution: this.mFaceResolution,
            outsideColor: [...this.mOutsideColor],
            viewBudgetMiB: this.mViewBudgetMiB,
            ...(this.mViewGraphSpec ? { viewGraph: cloneSubgraphSpec(this.mViewGraphSpec) as unknown as PropertyValue } : {}),
        });
    }

    /**
     * Returns an editable deep copy of the active per-face `SubgraphSpec` (either the custom `viewGraph` property
     * or the default lit cube-face graph). Mutate passes/properties/edges and pass back via `setProperties({ viewGraph })`.
     */
    getViewGraphSpec(): SubgraphSpec {
        return cloneSubgraphSpec(this.mViewGraphSpec ?? defaultFaceGraphSpec());
    }

    /**
     * Replaces the graph that renders each cube face (by default deferred lighting and forward translucency), e.g. with a path
     * tracer or an unlit albedo graph. `buildGraph` is called once per face; `outputs` names its color and position.
     * Takes effect on the next execute, which releases the previous faces first.
     */
    setViewGraph(buildGraph: ViewGraphBuilder, outputs: WideAngleViewOutputs): void {
        if (typeof buildGraph !== "function") throw new Error(`${kPassName}: setViewGraph needs a graph builder function`);
        for (const [label, reference] of Object.entries(outputs)) {
            if (typeof reference !== "string" || reference.lastIndexOf(".") <= 0) {
                throw new Error(`${kPassName}: setViewGraph output '${label}' must be "Pass.field", got ${JSON.stringify(reference)}`);
            }
        }
        this.mCustomFaceGraph = { build: buildGraph, outputs: { color: outputs.color, position: outputs.position } };
        this.mFaceGraphGeneration++;
    }

    /** The cube face renderer of the last execute (six views, layer = CubeFace); null before the first execute. */
    get faces(): MultiViewSubgraph | null {
        return this.mSubgraph;
    }

    /** Starts a new history in every face (for stateful passes inside the face graphs). */
    resetHistory(): void {
        this.mSubgraph?.resetHistory();
    }

    /** Bytes of owned GPU memory: the face graphs and face arrays. */
    get allocatedBytes(): number {
        return this.mSubgraph?.allocatedBytes ?? 0;
    }

    /** Releases all owned GPU memory; the pass stays usable and re-renders the faces on its next execute. */
    dispose(context: RenderContext): void {
        this.mSubgraph?.dispose(context);
    }

    override reflect(compileData: CompileData): RenderPassReflection {
        const reflection = new RenderPassReflection();
        const [width, height] = compileData.defaultTexDims;
        reflection
            .addOutput("dst", "Wide-angle color; outside the image circle = outsideColor")
            .texture2D(width, height)
            .format(ResourceFormat.RGBA32Float)
            .bindFlags(ResourceBindFlags.UnorderedAccess | ResourceBindFlags.ShaderResource);
        reflection
            .addOutput("posW", "World position seen by each pixel (nearest face texel; w = 0 without geometry or outside)")
            .texture2D(width, height)
            .format(ResourceFormat.RGBA32Float)
            .bindFlags(ResourceBindFlags.UnorderedAccess | ResourceBindFlags.ShaderResource)
            .flags(FieldFlags.Optional);
        return reflection;
    }

    override execute(context: RenderContext, renderData: RenderData): void {
        const destination = renderData.getTexture("dst");
        if (!destination) return;
        const position = renderData.getTexture("posW") ?? null;
        const scene = this.scene;
        if (!scene) throw new Error(`${kPassName}: needs a scene (the pass renders the cube faces itself)`);

        const faces = this.prepareFaces(context);
        faces.execute(context, scene);
        this.assemble(context, faces, destination, position);
    }

    /** The cube face renderer for the current face resolution, budget and face graph; rebuilt when one changed. */
    private prepareFaces(context: RenderContext): MultiViewSubgraph {
        const key = `${this.mFaceResolution}:${this.mViewBudgetMiB}:${this.mFaceGraphGeneration}`;
        if (this.mSubgraph && key === this.mSubgraphKey) return this.mSubgraph;
        this.mSubgraph?.dispose(context);
        const custom = this.mCustomFaceGraph;
        const activeSpec = this.mViewGraphSpec ?? defaultFaceGraphSpec();
        const buildGraph: ViewGraphBuilder = custom
            ? custom.build
            : (device, view) => buildRenderGraphFromSpec(device, `${kPassName}:${view.name}`, activeSpec);
        const channels = custom
            ? { [kColorChannel]: custom.outputs.color, [kPositionChannel]: custom.outputs.position }
            : { [kColorChannel]: activeSpec.outputs[kColorChannel]!, [kPositionChannel]: activeSpec.outputs[kPositionChannel]! };
        this.mSubgraph = new MultiViewSubgraph(this.device, {
            views: createCubeFaceViews(cubeFaceTanHalfFov(this.mFaceResolution, kGuardBandPixels)),
            width: this.mFaceResolution,
            height: this.mFaceResolution,
            channels,
            buildGraph,
            maxBytes: this.mViewBudgetMiB * kBytesPerMiB,
            name: `${kPassName}::faces`,
        });
        this.mSubgraphKey = key;
        return this.mSubgraph;
    }

    /** Looks up every output pixel's ray in the cube faces (TrueWideAngleProjection.cs.slang). */
    private assemble(context: RenderContext, faces: MultiViewSubgraph, destination: Texture, position: Texture | null): void {
        this.mPass ??= ComputePass.create(this.device, { path: kShader });
        this.mLinearSampler ??= this.device.createSampler({
            minFilter: TextureFilteringMode.Linear,
            magFilter: TextureFilteringMode.Linear,
            mipFilter: TextureFilteringMode.Point,
            addressModeU: TextureAddressingMode.Clamp,
            addressModeV: TextureAddressingMode.Clamp,
        });
        const width = destination.width;
        const height = destination.height;
        const root = this.mPass.getRootVar();
        const constants = root["CB"];
        constants["gOutputSize"] = [width, height];
        constants["gProjection"] = this.mProjection;
        constants["gHalfFieldOfView"] = 0.5 * this.mFieldOfViewDegrees * kDegreesToRadians;
        constants["gCircleRadius"] = imageCircleRadiusPixels(width, height, this.mFraming);
        constants["gFaceTanHalfFov"] = cubeFaceTanHalfFov(this.mFaceResolution, kGuardBandPixels);
        constants["gFaceSize"] = this.mFaceResolution;
        constants["gWritePosition"] = position ? 1 : 0;
        constants["gOutsideColor"] = [...this.mOutsideColor];
        constants["gFaceRight"] = kCubeFaceBases.map((basis) => [...basis.right, 0]);
        constants["gFaceUp"] = kCubeFaceBases.map((basis) => [...basis.up, 0]);
        constants["gFaceForward"] = kCubeFaceBases.map((basis) => [...basis.forward, 0]);
        root["gFaceColor"] = faces.getChannel(kColorChannel)!;
        root["gFacePosition"] = faces.getChannel(kPositionChannel)!;
        root["gLinearSampler"] = this.mLinearSampler;
        root["gOutput"] = destination;
        root["gOutputPosition"] = position ?? this.placeholderOutput();
        this.mPass.execute(context, width, height);
    }

    private placeholderOutput(): Texture {
        this.mPlaceholderOutput ??= this.device.createTexture2D(
            1,
            1,
            ResourceFormat.RGBA32Float,
            1,
            1,
            undefined,
            ResourceBindFlags.UnorderedAccess | ResourceBindFlags.ShaderResource,
        );
        return this.mPlaceholderOutput;
    }
}

const kPropertyNames: readonly string[] = ["projection", "fieldOfView", "framing", "faceResolution", "outsideColor", "viewBudgetMiB", "viewGraph"];

/** A misspelt property would otherwise be ignored silently. */
function rejectUnknownProperties(properties: Properties): void {
    for (const [name] of properties.entries()) {
        if (!kPropertyNames.includes(name)) {
            throw new Error(`${kPassName}: unknown property '${name}' (known: ${kPropertyNames.join(", ")})`);
        }
    }
}

function readNumber(properties: Properties, name: string, current: number, minimum: number, maximum: number): number {
    const value = properties.get(name, current);
    if (typeof value !== "number" || !Number.isFinite(value) || value < minimum || value > maximum) {
        throw new Error(`${kPassName}: '${name}' must be a number in [${minimum}, ${maximum}], got ${JSON.stringify(value)}`);
    }
    return value;
}

function readInteger(properties: Properties, name: string, current: number, minimum: number, maximum: number): number {
    const value = readNumber(properties, name, current, minimum, maximum);
    if (!Number.isInteger(value)) throw new Error(`${kPassName}: '${name}' must be an integer, got ${value}`);
    return value;
}

/** Enums are set by member name, so scripts stay readable. */
function readEnum<Value extends number>(
    properties: Properties,
    name: string,
    names: Record<string, string | number>,
    current: Value,
): Value {
    const value = properties.getOpt(name);
    if (value === undefined) return current;
    const resolved = typeof value === "string" && Object.hasOwn(names, value) ? names[value] : undefined;
    if (typeof resolved !== "number") {
        const members = Object.keys(names).filter((key) => Number.isNaN(Number(key)));
        throw new Error(`${kPassName}: '${name}' must be one of ${members.join(", ")}, got ${JSON.stringify(value)}`);
    }
    return resolved as Value;
}

/** Linear RGBA, HDR allowed (the fill is written as is, before tone mapping). */
function readColor(properties: Properties, name: string, current: Color4): Color4 {
    const value = properties.get(name, current);
    const valid =
        Array.isArray(value) &&
        value.length === 4 &&
        value.every((component) => typeof component === "number" && Number.isFinite(component) && component >= 0);
    if (!valid) throw new Error(`${kPassName}: '${name}' must be four non-negative numbers (linear RGBA), got ${JSON.stringify(value)}`);
    return [value[0], value[1], value[2], value[3]];
}

registerRenderPass(kPassName, (device, properties) => new TrueWideAngleProjection(device, properties), {
    desc: "Fisheye or wide rectilinear image (up to 360 degrees) assembled from cube faces rendered around the camera",
});
