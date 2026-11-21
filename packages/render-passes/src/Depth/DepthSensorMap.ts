/**
 * DepthSensorMap: the metric depth image of an embodied depth sensor, from DepthWrite's view depth. It adds no depth
 * path of its own: connect DepthWrite `depthLinear` (any source: V-buffer, NDC depth or a layer's view depth) to
 * `viewDepth`, and the pass reports it in the sensor's convention.
 *
 * Modes (`mode`, read by name; DepthSensorMath.ts is the CPU reference):
 *  - ViewDepth  : distance along the camera forward axis (clip w), bit for bit DepthWrite `depthLinear`;
 *  - RayDistance: Euclidean distance from the eye to the hit, view depth x |pixel-centre view ray at depth 1|.
 * Outputs:
 *  - depth         (R32Float): the metric depth in metres (scene units); +inf on background and, with a positive
 *                  `maxRange`, on hits reported beyond it ("no return"). `isinf` is an exact background test;
 *  - visualization (RGBA8Unorm, optional): a grey ramp of `depth` between visNear (white) and visFar (black), linear,
 *                  logarithmic or in inverse depth; background transparent black. For viewing only, never as data.
 * Without a scene (no camera) every output holds the background values. The pass has no state and no randomness.
 */

import {
    ComputePass,
    DefineList,
    FieldFlags,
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
    type Texture,
} from "@web-falcor/falcor";
import { addTexInput } from "../Stylize/StyleCommon.js";
import { PropertyReader } from "../Utils/PropertyReader.js";
import {
    DepthSensorMode,
    DepthSensorVisualization,
    kBackgroundSensorDepth,
    kUnlimitedRange,
    pixelRayProjectionFromCamera,
} from "./DepthSensorMath.js";

const kPassName = "DepthSensorMap";
const kShader = "RenderPasses/Depth/DepthSensorMap.cs.slang";

const kViewDepthInput = "viewDepth";
const kDepthOutput = "depth";
const kVisualizationOutput = "visualization";

// Full float precision for metric depth; R32Float is a WebGPU storage format and an item-readable format.
const kDepthFormat = ResourceFormat.R32Float;
// 8 bits per channel are enough to look at; RGBA8Unorm is a WebGPU storage format and an item-readable format.
const kVisualizationFormat = ResourceFormat.RGBA8Unorm;

// Upper bound of every distance property: far beyond any scene, but small enough that its float32 value is finite.
const kMaxDistance = 1e9;
// Smallest visualisation near distance; the log and inverse mappings divide by it.
const kMinVisNear = 1e-6;

/** Default property values. */
const kDefaultMode = DepthSensorMode.ViewDepth;
const kDefaultMaxRange = kUnlimitedRange;
const kDefaultVisualization = DepthSensorVisualization.Linear;
// The camera's default near plane (Camera.ts) and a room-to-street scale far distance.
const kDefaultVisNear = 0.1;
const kDefaultVisFar = 100;

/** Writes a metric depth image (view depth or ray distance) and an optional grey visualisation from view depth. */
export class DepthSensorMap extends RenderPass {
    private mMode = kDefaultMode;
    private mMaxRange = kDefaultMaxRange;
    private mVisualization = kDefaultVisualization;
    private mVisNear = kDefaultVisNear;
    private mVisFar = kDefaultVisFar;

    /** Kernel compiled with or without the visualisation output; rebuilt when that changes. */
    private mPass: ComputePass | null = null;
    private mPassHasVisualization = false;

    constructor(device: Device, properties: Properties) {
        super(device);
        this.setProperties(properties);
    }

    /** The reported depth convention. */
    get mode(): DepthSensorMode {
        return this.mMode;
    }

    /** Values beyond it are background; 0 disables the limit. */
    get maxRange(): number {
        return this.mMaxRange;
    }

    /** Validates the whole update before applying any of it; an invalid value throws and keeps the previous state. */
    override setProperties(properties: Properties): void {
        const reader = new PropertyReader(kPassName, properties);
        const mode = reader.enumeration("mode", this.mMode, DepthSensorMode);
        const maxRange = reader.number("maxRange", this.mMaxRange, kUnlimitedRange, kMaxDistance);
        const visualization = reader.enumeration("visualization", this.mVisualization, DepthSensorVisualization);
        const visNear = reader.number("visNear", this.mVisNear, kMinVisNear, kMaxDistance);
        const visFar = reader.number("visFar", this.mVisFar, kMinVisNear, kMaxDistance);
        reader.rejectUnknown();
        // Compared as float32 in the shader; equal float32 values would divide by zero.
        if (!(Math.fround(visNear) < Math.fround(visFar))) {
            throw new Error(`${kPassName}: visNear (${visNear}) must be smaller than visFar (${visFar})`);
        }
        this.mMode = mode;
        this.mMaxRange = maxRange;
        this.mVisualization = visualization;
        this.mVisNear = visNear;
        this.mVisFar = visFar;
    }

    /** Every property, enums by name; feeding it back to setProperties is a no-op. */
    override getProperties(): Properties {
        return new Properties({
            mode: DepthSensorMode[this.mMode]!,
            maxRange: this.mMaxRange,
            visualization: DepthSensorVisualization[this.mVisualization]!,
            visNear: this.mVisNear,
            visFar: this.mVisFar,
        });
    }

    override reflect(compileData: CompileData): RenderPassReflection {
        const reflection = new RenderPassReflection();
        const [width, height] = compileData.defaultTexDims;
        // Optional so that a graph without a scene compiles; with a scene, execute() requires it.
        addTexInput(reflection, kViewDepthInput, "View depth, e.g. DepthWrite depthLinear (first channel)", true);
        reflection
            .addOutput(kDepthOutput, "Metric depth (view depth or ray distance); +inf on background and beyond maxRange")
            .texture2D(width, height)
            .format(kDepthFormat)
            .bindFlags(ResourceBindFlags.UnorderedAccess | ResourceBindFlags.ShaderResource);
        reflection
            .addOutput(kVisualizationOutput, "Grey visualisation of depth (white at visNear); not data")
            .texture2D(width, height)
            .format(kVisualizationFormat)
            .bindFlags(ResourceBindFlags.UnorderedAccess | ResourceBindFlags.ShaderResource)
            .flags(FieldFlags.Optional);
        return reflection;
    }

    override execute(context: RenderContext, renderData: RenderData): void {
        const depth = renderData.getTexture(kDepthOutput)!;
        const visualization = renderData.getTexture(kVisualizationOutput);
        if (!this.scene) {
            // No camera: nothing to project with, so every pixel is "no return".
            context.clearTexture(depth, [kBackgroundSensorDepth, 0, 0, 0]);
            if (visualization) context.clearTexture(visualization, [0, 0, 0, 0]);
            return;
        }
        const viewDepth = renderData.getTexture(kViewDepthInput);
        if (!viewDepth) throw new Error(`${kPassName}: the '${kViewDepthInput}' input is not connected`);
        validateSizes(depth, [viewDepth, ...(visualization ? [visualization] : [])]);

        const kernel = this.kernel(visualization !== undefined);
        const root = kernel.getRootVar();
        const ray = pixelRayProjectionFromCamera(this.scene.camera);
        const constants = root["DepthSensorMapCB"]!;
        constants["gFrameDim"] = [depth.width, depth.height];
        constants["gMode"] = this.mMode;
        constants["gVisMapping"] = this.mVisualization;
        constants["gRayProjection"] = [ray.scaleX, ray.scaleY, ray.offsetX, ray.offsetY];
        constants["gMaxRange"] = this.mMaxRange;
        constants["gVisNear"] = this.mVisNear;
        constants["gVisFar"] = this.mVisFar;
        constants["gBackgroundDepth"] = kBackgroundSensorDepth;
        root["gViewDepth"] = viewDepth;
        root["gDepth"] = depth;
        if (visualization) root["gVisualization"] = visualization;
        kernel.execute(context, depth.width, depth.height);
    }

    /** The kernel with or without the visualisation output (an unbound storage texture is not allowed). */
    private kernel(hasVisualization: boolean): ComputePass {
        if (!this.mPass || this.mPassHasVisualization !== hasVisualization) {
            const defines = new DefineList();
            defines.add("DEPTH_SENSOR_HAS_VISUALIZATION", hasVisualization ? 1 : 0);
            this.mPass = ComputePass.create(this.device, { path: kShader, defines });
            this.mPassHasVisualization = hasVisualization;
        }
        return this.mPass;
    }
}

/** The input and every output are addressed by the same pixel, so they must have the same size. */
function validateSizes(depth: Texture, textures: readonly Texture[]): void {
    for (const texture of textures) {
        if (texture.width !== depth.width || texture.height !== depth.height) {
            throw new Error(
                `${kPassName}: a texture is ${texture.width}x${texture.height} but the depth output is ${depth.width}x${depth.height}`,
            );
        }
    }
}

registerRenderPass(kPassName, (device, properties) => new DepthSensorMap(device, properties), {
    desc: "Metric depth-sensor image (view depth or ray distance, +inf on no return) and a grey visualisation, from view depth",
});
