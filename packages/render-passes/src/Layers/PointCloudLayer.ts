/**
 * PointCloudLayer: renders the scene as a cloud of world-space points instead of triangles, the look of Radiohead's
 * "House of Cards" video (2008) and of point-cloud title sequences. It is a stylised rendering of the scene surface; it
 * does not simulate a lidar scan (LidarScan does).
 *
 * - Points: seeded, area-weighted samples of every triangle mesh instance (PointCloudModel.ts), taken once per scene,
 *   density, seed and point budget from the build-time geometry (Scene.getTriangleMeshSources). Each point is an anchor
 *   on a triangle, evaluated every frame on the current vertex buffer and world matrix (PointCloudPoints.cs.slang), so
 *   the cloud follows rigid animation and the CPU-skinned vertices that Scene.animate writes, without resampling.
 * - Splats: one instanced, screen-aligned quad per point (PointCloudSplat.3d.slang), `pixelSize` pixels or `worldSize`
 *   world units wide, square or round, depth-tested so the nearest point wins every pixel.
 * - Colour: the material's diffuse albedo (the base colour for unlit materials), or its unshadowed direct light from the analytic lights plus emission.
 * - Dynamic fragmentation: a share of the points drifts away from the surface by a closed-form noise of the explicit
 *   `time` and the seed (no simulation state).
 *
 * Outputs (all render targets, readback formats):
 *   color   : RGBA32Float, rgb = point colour, a = 1 where a point covers the pixel, 0 elsewhere (premultiplied for
 *             DepthComposite);
 *   depth   : R32Float, view depth of the visible point (DepthComposite's posW convention), kNoPointDepth elsewhere;
 *   pointId : R32Uint (optional), 1 + point index (stable: see PointCloudModel.ts), 0 = background.
 *
 * Determinism: no history and no wall clock. The layer depends only on the settings (time and seed included), the scene
 * geometry and the camera, so a time renders with the same bits directly, after other frames or on a fresh graph.
 * Identity: density 0 (or a scene without triangles) gives an empty layer, which DepthComposite passes through.
 *
 * Inputs : none (the scene)
 * Cost   : one compute thread per point per frame (vertex fetch, material lookup, one BSDF evaluation per analytic light
 *          when Shaded) and one six-vertex instance per point; overdraw grows with the splat area.
 */

import {
    ComputePass,
    CullMode,
    DepthStencilState,
    DepthStencilStateDesc,
    Fbo,
    FieldFlags,
    Properties,
    RasterPass,
    RasterizerState,
    RasterizerStateDesc,
    RenderPass,
    RenderPassReflection,
    ResourceBindFlags,
    ResourceFormat,
    SAMPLE_GENERATOR_UNIFORM,
    SampleGenerator,
    registerRenderPass,
    type Buffer,
    type CompileData,
    type DefineList,
    type Device,
    type RenderContext,
    type RenderData,
    type Scene,
    type Texture,
} from "@web-falcor/falcor";
import { PropertyReader } from "../Utils/PropertyReader.js";
import {
    driftNoiseTime,
    kAnchorStride,
    kDefaultPointCloud,
    kMaximumPixelSize,
    packAnchors,
    pixelSizePerDepth,
    pointCloudProperties,
    readPointCloudSettings,
    samplePointAnchors,
    type PointCloudSettings,
    type PointSampling,
    type SamplingSettings,
} from "./PointCloudModel.js";

const kPassName = "PointCloudLayer";
const kPointsShader = "RenderPasses/Layers/PointCloudPoints.cs.slang";
const kSplatShader = "RenderPasses/Layers/PointCloudSplat.3d.slang";

/** Bytes per evaluated point (PointRecord in PointCloudPoints.cs.slang). */
export const kPointRecordStride = 32;
// Mirrors kVerticesPerSplat in PointCloudSplat.3d.slang.
const kVerticesPerSplat = 6;
// Mirrors the 64-thread groups of PointCloudPoints.cs.slang; WebGPU allows at most 65535 groups per dimension.
const kPointsPerGroup = 64;
const kMaximumGroups = 65535;
/** Depth output where no point covers the pixel: the largest float32 (DepthComposite's "nothing here"). */
export const kNoPointDepth = 3.4028234663852886e38;

const kColorFormat = ResourceFormat.RGBA32Float;
const kDepthOutputFormat = ResourceFormat.R32Float;
const kPointIdFormat = ResourceFormat.R32Uint;
// The hardware depth buffer only resolves visibility between splats; it is never read back.
const kDepthBufferFormat = ResourceFormat.D32Float;
const kTargetFlags = ResourceBindFlags.RenderTarget | ResourceBindFlags.ShaderResource;

/** Sampled anchors on the GPU, with the scene and settings they were sampled for. */
interface AnchorSet {
    readonly scene: Scene;
    readonly settings: SamplingSettings;
    readonly sampling: PointSampling;
    /** Null when there are no points (WebGPU has no empty buffers). */
    readonly anchors: Buffer | null;
    readonly points: Buffer | null;
}

/** Scene points as depth-tested splats; see the file comment. */
export class PointCloudLayer extends RenderPass {
    private mSettings: PointCloudSettings = kDefaultPointCloud;
    private readonly mSampleGenerator: SampleGenerator;
    private mAnchorSet: AnchorSet | null = null;
    private mPointsPass: ComputePass | null = null;
    /** Define key the points kernel was compiled with; it is rebuilt when the scene's defines change. */
    private mPointsDefinesKey = "";
    private mSplatPass: RasterPass | null = null;
    private mDepthBuffer: Texture | null = null;
    /** Point-ID target used while the optional `pointId` output is not connected. */
    private mScratchPointId: Texture | null = null;

    constructor(device: Device, properties: Properties) {
        super(device);
        this.mSampleGenerator = SampleGenerator.create(device, SAMPLE_GENERATOR_UNIFORM);
        this.setProperties(properties);
    }

    /** Validates the whole update before applying any of it; an invalid value throws and keeps the previous settings. */
    override setProperties(properties: Properties): void {
        const reader = new PropertyReader(kPassName, properties);
        const settings = readPointCloudSettings(reader, this.mSettings);
        reader.rejectUnknown();
        this.mSettings = settings;
    }

    /** Every property, enums by name; feeding it back to setProperties is a no-op. */
    override getProperties(): Properties {
        return new Properties(pointCloudProperties(this.mSettings));
    }

    /** The current settings (read-only). */
    get settings(): PointCloudSettings {
        return this.mSettings;
    }

    /** Sets the drift evaluation time in seconds; the same as setProperties({ time }). */
    setTime(seconds: number): void {
        this.setProperties(new Properties({ time: seconds }));
    }

    /** The sampling of the last executed frame (anchors, counts per instance), or null before the first frame. */
    get sampling(): PointSampling | null {
        return this.mAnchorSet?.sampling ?? null;
    }

    /**
     * The evaluated points of the last executed frame (PointRecord, kPointRecordStride bytes each, in point-ID order),
     * or null when there are none. Downstream passes and tests may read it; it is overwritten every frame.
     */
    get points(): Buffer | null {
        return this.mAnchorSet?.points ?? null;
    }

    override setScene(scene: Scene | null): void {
        super.setScene(scene);
        // The points kernel is compiled with the scene's defines, and the anchors belong to the scene.
        this.mPointsPass = null;
        this.mPointsDefinesKey = "";
        this.releaseAnchors();
    }

    override reflect(compileData: CompileData): RenderPassReflection {
        const reflection = new RenderPassReflection();
        const [width, height] = compileData.defaultTexDims;
        reflection
            .addOutput("color", "Point colour (rgb, premultiplied) and coverage (a)")
            .texture2D(width, height)
            .format(kColorFormat)
            .bindFlags(kTargetFlags);
        reflection
            .addOutput("depth", "View depth of the visible point (r), kNoPointDepth where there is none")
            .texture2D(width, height)
            .format(kDepthOutputFormat)
            .bindFlags(kTargetFlags);
        reflection
            .addOutput("pointId", "1 + index of the visible point, 0 = background")
            .texture2D(width, height)
            .format(kPointIdFormat)
            .bindFlags(kTargetFlags)
            .flags(FieldFlags.Optional);
        return reflection;
    }

    override execute(context: RenderContext, renderData: RenderData): void {
        const color = renderData.getTexture("color");
        const depth = renderData.getTexture("depth");
        if (!color || !depth) return;
        const pointId = renderData.getTexture("pointId") ?? this.prepareScratchPointId(context, color.width, color.height);
        validateTargetSizes(color, [depth, pointId]);

        context.clearTexture(color, [0, 0, 0, 0]);
        context.clearTexture(depth, [kNoPointDepth, 0, 0, 0]);
        context.clearTexture(pointId, [0, 0, 0, 0]);
        if (!this.scene) return;

        const anchorSet = this.prepareAnchors(this.scene);
        const pointCount = anchorSet.sampling.anchors.length;
        if (!anchorSet.anchors || !anchorSet.points || pointCount === 0) return;
        this.evaluatePoints(context, this.scene, anchorSet.anchors, anchorSet.points, pointCount);
        this.drawSplats(context, this.scene, anchorSet.points, pointCount, { color, depth, pointId });
    }

    /** PointCloudPoints.cs.slang: the position, colour and visibility of every point for this frame. */
    private evaluatePoints(context: RenderContext, scene: Scene, anchors: Buffer, points: Buffer, pointCount: number): void {
        const pass = this.preparePointsPass(scene);
        const root = pass.getRootVar();
        const camera = scene.camera.getPosition();
        scene.bindShaderData(root);
        const constants = root["CB"];
        constants["gCameraPosition"] = [camera.x, camera.y, camera.z];
        constants["gPointCount"] = pointCount;
        constants["gColorSource"] = this.mSettings.colorSource;
        constants["gSeed"] = this.mSettings.seed;
        constants["gFragmentation"] = this.mSettings.fragmentation;
        constants["gFragmentShare"] = this.mSettings.fragmentShare;
        constants["gNoiseTime"] = driftNoiseTime(this.mSettings);
        root["gAnchors"] = anchors;
        root["gPoints"] = points;
        pass.execute(context, pointCount);
    }

    /** PointCloudSplat.3d.slang: one instanced quad per point into the three targets, depth-tested. */
    private drawSplats(
        context: RenderContext,
        scene: Scene,
        points: Buffer,
        pointCount: number,
        targets: { readonly color: Texture; readonly depth: Texture; readonly pointId: Texture },
    ): void {
        const pass = this.prepareSplatPass();
        const depthBuffer = this.prepareDepthBuffer(context, targets.color.width, targets.color.height);
        context.clearTexture(depthBuffer, [1, 0, 0, 0]);

        const camera = scene.camera;
        const position = camera.getPosition();
        const target = camera.getTarget();
        const forward = normalize3([target.x - position.x, target.y - position.y, target.z - position.z]);
        const root = pass.getRootVar();
        const constants = root["SplatCB"];
        constants["gViewProj"] = camera.getViewProjMatrix();
        constants["gCameraPosition"] = [position.x, position.y, position.z];
        constants["gNearPlane"] = camera.getNearPlane();
        constants["gCameraForward"] = forward;
        constants["gSizeMode"] = this.mSettings.sizeMode;
        constants["gFrameDim"] = [targets.color.width, targets.color.height];
        constants["gPixelSize"] = this.mSettings.pixelSize;
        constants["gWorldSize"] = this.mSettings.worldSize;
        constants["gPixelSizePerDepth"] = pixelSizePerDepth({ fovY: camera.getFovY(), viewportHeight: targets.color.height });
        constants["gMaxPixelSize"] = kMaximumPixelSize;
        constants["gShape"] = this.mSettings.shape;
        root["gPoints"] = points;

        const fbo = new Fbo();
        fbo.attachColorTarget(targets.color, 0);
        fbo.attachColorTarget(targets.depth, 1);
        fbo.attachColorTarget(targets.pointId, 2);
        fbo.attachDepthStencilTarget(depthBuffer);
        pass.draw(context, fbo, kVerticesPerSplat, pointCount);
    }

    /** The anchors and point buffer for the scene and the current sampling settings; resampled only when they change. */
    private prepareAnchors(scene: Scene): AnchorSet {
        const settings: SamplingSettings = {
            density: this.mSettings.density,
            maxPoints: this.mSettings.maxPoints,
            seed: this.mSettings.seed,
        };
        const current = this.mAnchorSet;
        if (current && current.scene === scene && sameSampling(current.settings, settings)) return current;
        this.releaseAnchors();

        const sampling = samplePointAnchors(scene.getTriangleMeshSources(), settings);
        const pointCount = sampling.anchors.length;
        if (Math.ceil(pointCount / kPointsPerGroup) > kMaximumGroups) {
            throw new Error(`${kPassName}: ${pointCount} points exceed the dispatch limit; lower density or maxPoints`);
        }
        const hasPoints = pointCount > 0;
        const storage = ResourceBindFlags.ShaderResource | ResourceBindFlags.UnorderedAccess;
        this.mAnchorSet = {
            scene,
            settings,
            sampling,
            anchors: hasPoints
                ? this.device.createStructuredBuffer(
                      kAnchorStride,
                      pointCount,
                      ResourceBindFlags.ShaderResource,
                      new Uint8Array(packAnchors(sampling.anchors)),
                  )
                : null,
            points: hasPoints ? this.device.createStructuredBuffer(kPointRecordStride, pointCount, storage) : null,
        };
        return this.mAnchorSet;
    }

    private releaseAnchors(): void {
        const current = this.mAnchorSet;
        if (!current) return;
        // Recorded commands may still reference the buffers; submit before destroying them.
        this.device.renderContext.submit();
        current.anchors?.destroy();
        current.points?.destroy();
        this.mAnchorSet = null;
    }

    /** The points kernel for the scene's current defines (recompiled when they change, e.g. new geometry types). */
    private preparePointsPass(scene: Scene): ComputePass {
        const defines: DefineList = scene.getSceneDefines();
        defines.addAll(this.mSampleGenerator.getDefines());
        defines.add("USE_ANALYTIC_LIGHTS", scene.useAnalyticLights ? 1 : 0);
        const key = defines.key();
        if (!this.mPointsPass || key !== this.mPointsDefinesKey) {
            this.mPointsPass = ComputePass.create(this.device, { path: kPointsShader, defines });
            this.mPointsDefinesKey = key;
        }
        return this.mPointsPass;
    }

    /** The splat program; it does not depend on the scene (points come from the point buffer). */
    private prepareSplatPass(): RasterPass {
        if (this.mSplatPass) return this.mSplatPass;
        const pass = RasterPass.create(this.device, { path: kSplatShader });
        // Splats face the camera by construction; the winding of their two triangles does not matter.
        pass.state.setRasterizerState(RasterizerState.create(new RasterizerStateDesc().setCullMode(CullMode.None)));
        // Default depth state (Less, write): the nearest splat wins, ties go to the first drawn (lower point ID).
        pass.state.setDepthStencilState(DepthStencilState.create(new DepthStencilStateDesc()));
        this.mSplatPass = pass;
        return pass;
    }

    /** The splats' hardware depth buffer; reallocated only when the frame size changes. */
    private prepareDepthBuffer(context: RenderContext, width: number, height: number): Texture {
        this.mDepthBuffer = this.resizeTexture(
            context,
            this.mDepthBuffer,
            width,
            height,
            kDepthBufferFormat,
            ResourceBindFlags.DepthStencil,
        );
        return this.mDepthBuffer;
    }

    private prepareScratchPointId(context: RenderContext, width: number, height: number): Texture {
        this.mScratchPointId = this.resizeTexture(context, this.mScratchPointId, width, height, kPointIdFormat, kTargetFlags);
        return this.mScratchPointId;
    }

    private resizeTexture(
        context: RenderContext,
        current: Texture | null,
        width: number,
        height: number,
        format: ResourceFormat,
        bindFlags: ResourceBindFlags,
    ): Texture {
        if (current && current.width === width && current.height === height) return current;
        if (current) {
            // Recorded commands may still reference the texture; submit before destroying it.
            context.submit();
            current.destroy();
        }
        return this.device.createTexture2D(width, height, format, 1, 1, undefined, bindFlags);
    }
}

function sameSampling(a: SamplingSettings, b: SamplingSettings): boolean {
    return a.density === b.density && a.maxPoints === b.maxPoints && a.seed === b.seed;
}

function normalize3(vector: readonly [number, number, number]): [number, number, number] {
    const length = Math.hypot(vector[0], vector[1], vector[2]);
    if (!(length > 0)) throw new Error(`${kPassName}: the camera position and target coincide`);
    return [vector[0] / length, vector[1] / length, vector[2] / length];
}

/** All targets are drawn in one render pass, which needs equal sizes. */
function validateTargetSizes(color: Texture, others: readonly Texture[]): void {
    for (const other of others) {
        if (other.width !== color.width || other.height !== color.height) {
            throw new Error(`${kPassName}: an output is ${other.width}x${other.height} but color is ${color.width}x${color.height}`);
        }
    }
}

registerRenderPass(kPassName, (device, properties) => new PointCloudLayer(device, properties), {
    desc: "Scene surface as seeded world-space points drawn as depth-tested splats, with optional time-driven fragmentation",
});
