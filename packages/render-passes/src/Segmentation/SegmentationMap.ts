/**
 * SegmentationMap: exact per-pixel instance, material and class IDs from the V-buffer (GBufferRaster / VBufferRaster
 * `vbuffer`), the ground-truth segmentation output of an embodied camera, plus a palette visualisation for viewing.
 *
 * Outputs (encoding in SegmentationIds.ts; 0 is background everywhere):
 *  - instanceId    (R32Uint): geometry instance ID + 1;
 *  - materialId    (R32Uint): material ID + 1;
 *  - classId       (R32Uint, optional): the class of the material from `materialClasses`, or kUnlabelledClass;
 *  - visualization (RGBA8Unorm, optional): a seeded hash colour per instance, material or class ID (`visualize`),
 *                  transparent black on background. For viewing only, never as data.
 * The IDs are the scene's own indices, which the scene builder fixes from the scene file (see SegmentationIds.ts and
 * docs/segmentation-map.md), so they are stable across frames, camera motion and fresh graphs.
 * The decoding is the same as StyleAovs' `ids` output (HitInfo -> geometry instance -> material), but written as exact
 * integers with a reserved background value instead of floats where instance 0 and background are both 0.
 */

import {
    Buffer,
    ComputePass,
    FieldFlags,
    MemoryType,
    Properties,
    RenderPass,
    RenderPassReflection,
    ResourceBindFlags,
    ResourceFormat,
    registerRenderPass,
    type CompileData,
    type Device,
    type PropertyValue,
    type RenderContext,
    type RenderData,
    type Scene,
    type Texture,
} from "@web-falcor/falcor";
import { addTexInput } from "../Stylize/StyleCommon.js";
import { PropertyReader } from "../Utils/PropertyReader.js";
import { SegmentationVisualize, jenkinsHash, kBackgroundId, kMaxClassId } from "./SegmentationIds.js";

const kPassName = "SegmentationMap";
const kShader = "RenderPasses/Segmentation/SegmentationMap.cs.slang";

const kVBufferInput = "vbuffer";
const kInstanceIdOutput = "instanceId";
const kMaterialIdOutput = "materialId";
const kClassIdOutput = "classId";
const kVisualizationOutput = "visualization";

// Exact 32-bit integers; R32Uint is a WebGPU storage format and an item-readable format.
const kIdFormat = ResourceFormat.R32Uint;
// 8 bits per channel are enough to look at; RGBA8Unorm is a WebGPU storage format and an item-readable format.
const kVisualizationFormat = ResourceFormat.RGBA8Unorm;

/** The list-valued property; validated here because PropertyReader reads scalars and enums only. */
const kMaterialClassesProperty = "materialClasses";
// Largest seed: any uint32.
const kMaxPaletteSeed = 0xffffffff;
// Bytes per class entry (uint) in the class buffer.
const kClassEntryBytes = 4;

/** Writes exact instance / material / class IDs (0 = background) and a palette visualisation from a V-buffer. */
export class SegmentationMap extends RenderPass {
    private mMaterialClasses: number[] = [];
    private mVisualize = SegmentationVisualize.Instance;
    private mPaletteSeed = 0;

    /** Kernel for the scene defines and connected optional outputs; rebuilt when the key changes. */
    private mPass: ComputePass | null = null;
    private mPassKey = "";
    /** Class table on the GPU; re-uploaded when the property changes. */
    private mClassBuffer: Buffer | null = null;
    private mClassBufferDirty = true;

    constructor(device: Device, properties: Properties) {
        super(device);
        this.setProperties(properties);
    }

    /** Class ID per material index (>= 1); materials past the end are unlabelled. */
    get materialClasses(): readonly number[] {
        return this.mMaterialClasses;
    }

    /** Validates the whole update before applying any of it; an invalid value throws and keeps the previous state. */
    override setProperties(properties: Properties): void {
        const scalars = new Properties();
        let classesValue: PropertyValue | undefined;
        for (const [name, value] of properties.entries()) {
            if (name === kMaterialClassesProperty) classesValue = value;
            else scalars.set(name, value);
        }
        const reader = new PropertyReader(kPassName, scalars);
        const visualize = reader.enumeration("visualize", this.mVisualize, SegmentationVisualize);
        const paletteSeed = reader.integer("paletteSeed", this.mPaletteSeed, 0, kMaxPaletteSeed);
        // The message of an unknown name lists the scalar properties only; materialClasses was split off above.
        reader.rejectUnknown();
        const materialClasses = classesValue === undefined ? this.mMaterialClasses : readMaterialClasses(classesValue);
        if (materialClasses !== this.mMaterialClasses) this.mClassBufferDirty = true;
        this.mVisualize = visualize;
        this.mPaletteSeed = paletteSeed;
        this.mMaterialClasses = materialClasses;
    }

    /** Every property, the visualised ID by name; feeding it back to setProperties is a no-op. */
    override getProperties(): Properties {
        return new Properties({
            [kMaterialClassesProperty]: [...this.mMaterialClasses],
            visualize: SegmentationVisualize[this.mVisualize]!,
            paletteSeed: this.mPaletteSeed,
        });
    }

    override reflect(compileData: CompileData): RenderPassReflection {
        const reflection = new RenderPassReflection();
        const [width, height] = compileData.defaultTexDims;
        // Optional so that a graph without a scene compiles; with a scene, execute() requires it.
        addTexInput(reflection, kVBufferInput, "V-buffer (GBufferRaster / VBufferRaster vbuffer)", true);
        const addOutput = (name: string, description: string, format: ResourceFormat, optional: boolean): void => {
            const field = reflection
                .addOutput(name, description)
                .texture2D(width, height)
                .format(format)
                .bindFlags(ResourceBindFlags.UnorderedAccess | ResourceBindFlags.ShaderResource);
            if (optional) field.flags(FieldFlags.Optional);
        };
        addOutput(kInstanceIdOutput, "Geometry instance ID + 1 (0 = background)", kIdFormat, false);
        addOutput(kMaterialIdOutput, "Material ID + 1 (0 = background)", kIdFormat, false);
        addOutput(kClassIdOutput, "Class of the material (0 = background, 0xffffffff = unlabelled)", kIdFormat, true);
        addOutput(kVisualizationOutput, "Palette colour of the visualised ID; not data", kVisualizationFormat, true);
        return reflection;
    }

    override setScene(scene: Scene | null): void {
        super.setScene(scene);
        // The kernel is compiled with the scene's defines.
        this.mPass = null;
        this.mPassKey = "";
    }

    override execute(context: RenderContext, renderData: RenderData): void {
        const instanceId = renderData.getTexture(kInstanceIdOutput)!;
        const materialId = renderData.getTexture(kMaterialIdOutput)!;
        const classId = renderData.getTexture(kClassIdOutput);
        const visualization = renderData.getTexture(kVisualizationOutput);
        if (!this.scene) {
            // No scene, no geometry: every pixel is background.
            for (const texture of [instanceId, materialId, classId]) if (texture) context.clearTexture(texture, [kBackgroundId, 0, 0, 0]);
            if (visualization) context.clearTexture(visualization, [0, 0, 0, 0]);
            return;
        }
        const vbuffer = renderData.getTexture(kVBufferInput);
        if (!vbuffer) throw new Error(`${kPassName}: the '${kVBufferInput}' input is not connected`);
        validateSizes(vbuffer, [instanceId, materialId, ...(classId ? [classId] : []), ...(visualization ? [visualization] : [])]);

        const kernel = this.kernel(this.scene, classId !== undefined, visualization !== undefined);
        const root = kernel.getRootVar();
        this.scene.bindShaderData(root);
        const constants = root["SegmentationMapCB"]!;
        constants["gFrameDim"] = [vbuffer.width, vbuffer.height];
        constants["gMaterialClassCount"] = this.mMaterialClasses.length;
        constants["gVisualize"] = this.mVisualize;
        constants["gSeedHash"] = jenkinsHash(this.mPaletteSeed);
        root["gVBuffer"] = vbuffer;
        root["gMaterialClasses"] = this.classBuffer();
        root["gInstanceId"] = instanceId;
        root["gMaterialId"] = materialId;
        if (classId) root["gClassId"] = classId;
        if (visualization) root["gVisualization"] = visualization;
        kernel.execute(context, vbuffer.width, vbuffer.height);
    }

    /** The kernel for the scene defines and the connected optional outputs (unbound storage textures are not allowed). */
    private kernel(scene: Scene, hasClass: boolean, hasVisualization: boolean): ComputePass {
        const defines = scene.getSceneDefines();
        defines.add("SEGMENTATION_HAS_CLASS", hasClass ? 1 : 0);
        defines.add("SEGMENTATION_HAS_VISUALIZATION", hasVisualization ? 1 : 0);
        const key = defines.key();
        if (!this.mPass || this.mPassKey !== key) {
            this.mPass = ComputePass.create(this.device, { path: kShader, defines });
            this.mPassKey = key;
        }
        return this.mPass;
    }

    /** The class table; WebGPU forbids zero-size bindings, so an empty table is one unused entry (count 0). */
    private classBuffer(): Buffer {
        const entries = Math.max(1, this.mMaterialClasses.length);
        if (!this.mClassBuffer || this.mClassBuffer.size < entries * kClassEntryBytes) {
            this.mClassBuffer = new Buffer(this.device, {
                size: entries * kClassEntryBytes,
                structSize: kClassEntryBytes,
                bindFlags: ResourceBindFlags.ShaderResource,
                memoryType: MemoryType.DeviceLocal,
                name: `${kPassName}::materialClasses`,
            });
            this.mClassBufferDirty = true;
        }
        if (this.mClassBufferDirty) {
            const data = new Uint32Array(entries);
            data.set(this.mMaterialClasses);
            this.mClassBuffer.setBlob(new Uint8Array(data.buffer));
            this.mClassBufferDirty = false;
        }
        return this.mClassBuffer;
    }
}

/** `materialClasses`: a list of integer class IDs in [1, kMaxClassId], one per material index. */
function readMaterialClasses(value: PropertyValue): number[] {
    const valid =
        Array.isArray(value) &&
        value.every((entry) => typeof entry === "number" && Number.isInteger(entry) && entry >= 1 && entry <= kMaxClassId);
    if (!valid) {
        throw new Error(
            `${kPassName}: property '${kMaterialClassesProperty}' must be a list of integers in [1, ${kMaxClassId}], got ${JSON.stringify(value)}`,
        );
    }
    return [...(value as number[])];
}

/** The V-buffer and every output are addressed by the same pixel, so they must have the same size. */
function validateSizes(vbuffer: Texture, textures: readonly Texture[]): void {
    for (const texture of textures) {
        if (texture.width !== vbuffer.width || texture.height !== vbuffer.height) {
            throw new Error(
                `${kPassName}: a texture is ${texture.width}x${texture.height} but the V-buffer is ${vbuffer.width}x${vbuffer.height}`,
            );
        }
    }
}

registerRenderPass(kPassName, (device, properties) => new SegmentationMap(device, properties), {
    desc: "Exact instance, material and class IDs (r32uint, 0 = background) and a palette visualisation, from the V-buffer",
});
