/**
 * SkinnedSurfaceAnchors (framework hook H06): surface points that stay on rigid, skinned and morphed meshes. An anchor
 * is (geometry instance, triangle, barycentrics); the pass resolves every anchor into its world position, face and
 * shading normal, tangent and texture coordinate at the current and at the previous pose, its screen position and
 * visibility flags, for passes that attach lines, strokes or particles to a moving surface. The frame math lives in
 * SurfaceFrame.slang, which other passes import directly; its per-pixel entry point evalSurfaceFrameFromPackedHit()
 * reads a V-buffer texel (D04 SurfaceTonalHatching orients its hatching with it). SurfaceFrame.ts is the CPU reference.
 *
 * - Pose: Scene.animate writes skinned and morphed vertices into the scene vertex buffer and keeps the frame before in
 *   `prevVertices`; rigid instances use the current and previous world matrices. No skinning of its own.
 * - Degenerate triangles and UVs, out-of-range indices, offscreen and occluded anchors are flagged, never read out of
 *   bounds (SurfaceFrameFlags, SurfaceAnchorFlags).
 * - Occlusion: the scene depth texel under the anchor is unprojected; the anchor is occluded when its view depth
 *   exceeds that surface's by more than `occlusionTolerance` (relative). See docs/skinned-surface-anchors.md.
 *
 * Scope: anchors and frames only. The pass draws nothing: no strokes or lines (D06 PersistentSurfaceStrokes is
 * reserved) and no boiling or time-jittered lines (D02 SurfaceBoilingLines is reserved).
 *
 * Inputs : depth (optional; GBufferRaster / VBufferRaster depth) enables the occlusion test;
 *          vbuffer (optional; GBufferRaster / VBufferRaster vbuffer) feeds the per-pixel frame outputs.
 * Outputs: anchors (raw buffer, kSurfaceAnchorRecordBytes per anchor, at least one record; decodeSurfaceAnchorRecords);
 *          surfaceNormal / surfaceTangent / surfaceTexC (optional, RGBA32Float): the current-pose frame of every
 *          V-buffer pixel (normal, 1) / (tangent, bitangent sign) / (u, v, frame flags, 1); 0 on background.
 * Stateless apart from the uploaded anchor list.
 */

import {
    ComputePass,
    Properties,
    RenderPass,
    RenderPassReflection,
    ResourceBindFlags,
    registerRenderPass,
    type Buffer,
    type CompileData,
    type Device,
    type PropertyValue,
    type RenderContext,
    type RenderData,
    type Scene,
    type ShaderVar,
    type Texture,
} from "@web-falcor/falcor";
import { addColorOutput, addTexInput, dummyTexture } from "../Stylize/StyleCommon.js";
import { PropertyReader } from "../Utils/PropertyReader.js";
import { SurfaceFrameFlags, type SurfaceVec2, type SurfaceVec3, type SurfaceVec4 } from "./SurfaceFrame.js";

const kPassName = "SkinnedSurfaceAnchors";
const kShaderFile = "RenderPasses/SurfaceAnchors/SkinnedSurfaceAnchors.cs.slang";

/**
 * Upper bound of the `anchors` list. The list is a property, meant for hand-placed or script-placed anchors (a few
 * per character part); 4096 records are 640 KiB. Bulk sources such as particle emitters need a buffer input instead.
 */
export const kMaximumAnchorCount = 4096;
/** Bytes of one SurfaceAnchorInput (SkinnedSurfaceAnchors.cs.slang): instance, triangle, barycentrics. */
export const kSurfaceAnchorInputBytes = 16;
/** Bytes of one SurfaceAnchorRecord (SkinnedSurfaceAnchors.cs.slang): nine float4 rows and one (uv, flags, prevFlags). */
export const kSurfaceAnchorRecordBytes = 160;
/** Largest geometry instance or triangle index an anchor may name (uint32 in the shader). */
const kMaximumIndex = 0xffffffff;
// Larger margins would hide real occluders; 1 (100 %) already accepts anything up to twice the visible distance.
const kMaximumOcclusionTolerance = 1;

/** Anchor flags in SurfaceAnchorRecord.flags, above the SurfaceFrameFlags bits. Mirrors kAnchor* in the shader. */
export enum SurfaceAnchorFlags {
    /** Behind the eye, outside the frame or outside the depth range; no occlusion test. */
    Offscreen = 0x100,
    /** Further than the scene surface under it by more than the occlusion tolerance. */
    Occluded = 0x200,
    /** The occlusion test ran (on screen, with a depth input). */
    DepthTested = 0x400,
}

/** A point on a triangle mesh: geometry instance, triangle of that instance, barycentrics (u, v). */
export interface SurfaceAnchor {
    /** Global geometry instance index (as in the V-buffer). */
    readonly instance: number;
    /** Triangle index within the instance's mesh. */
    readonly triangle: number;
    /** Weights of the triangle's vertices 1 and 2; vertex 0 gets 1 - u - v. u, v >= 0, u + v <= 1. */
    readonly barycentrics: SurfaceVec2;
}

/** One resolved anchor (SurfaceAnchorRecord in SkinnedSurfaceAnchors.cs.slang). */
export interface SurfaceAnchorRecord {
    readonly positionW: SurfaceVec3;
    /** View depth along the camera forward axis. */
    readonly viewDepth: number;
    readonly prevPositionW: SurfaceVec3;
    readonly normalW: SurfaceVec3;
    readonly prevNormalW: SurfaceVec3;
    readonly faceNormalW: SurfaceVec3;
    readonly prevFaceNormalW: SurfaceVec3;
    /** Tangent xyz, bitangent sign w. */
    readonly tangentW: SurfaceVec4;
    readonly prevTangentW: SurfaceVec4;
    /** Pixel position (x right, y down, pixel centres at +0.5) in the current frame. */
    readonly screen: SurfaceVec2;
    /** NDC depth of the anchor. */
    readonly ndcDepth: number;
    /** View depth of the scene surface under the anchor (0 when not depth tested). */
    readonly sceneViewDepth: number;
    readonly texC: SurfaceVec2;
    /** SurfaceFrameFlags | SurfaceAnchorFlags of the current pose. */
    readonly flags: number;
    /** SurfaceFrameFlags of the previous pose. */
    readonly prevFlags: number;
}

/**
 * Parses the `anchors` property: a list of at most kMaximumAnchorCount objects
 * `{ instance, triangle, barycentrics: [u, v] }` with integer indices and u, v >= 0, u + v <= 1. Indices are not
 * checked against a scene (scenes change); the shader flags those out of range.
 */
export function parseSurfaceAnchors(value: unknown): SurfaceAnchor[] {
    if (!Array.isArray(value)) throw new Error("expected a list of anchors");
    if (value.length > kMaximumAnchorCount) throw new Error(`at most ${kMaximumAnchorCount} anchors, got ${value.length}`);
    return value.map((entry: unknown, index) => parseSurfaceAnchor(entry, index));
}

function parseSurfaceAnchor(entry: unknown, index: number): SurfaceAnchor {
    const where = `anchor ${index}`;
    if (typeof entry !== "object" || entry === null || Array.isArray(entry)) throw new Error(`${where}: expected an object`);
    const fields = entry as Record<string, unknown>;
    for (const key of Object.keys(fields)) {
        if (key !== "instance" && key !== "triangle" && key !== "barycentrics") {
            throw new Error(`${where}: unknown field '${key}' (known: instance, triangle, barycentrics)`);
        }
    }
    const isIndex = (candidate: unknown): candidate is number =>
        typeof candidate === "number" && Number.isInteger(candidate) && candidate >= 0 && candidate <= kMaximumIndex;
    if (!isIndex(fields["instance"])) throw new Error(`${where}: instance must be an integer in [0, ${kMaximumIndex}]`);
    if (!isIndex(fields["triangle"])) throw new Error(`${where}: triangle must be an integer in [0, ${kMaximumIndex}]`);
    const barycentrics = fields["barycentrics"];
    const valid =
        Array.isArray(barycentrics) &&
        barycentrics.length === 2 &&
        barycentrics.every((weight) => typeof weight === "number" && Number.isFinite(weight) && weight >= 0) &&
        (barycentrics[0] as number) + (barycentrics[1] as number) <= 1;
    if (!valid) throw new Error(`${where}: barycentrics must be [u, v] with u, v >= 0 and u + v <= 1`);
    return {
        instance: fields["instance"],
        triangle: fields["triangle"],
        barycentrics: [barycentrics[0] as number, barycentrics[1] as number],
    };
}

/** The `anchors` property value of a list (the inverse of parseSurfaceAnchors). */
export function surfaceAnchorsToValue(anchors: readonly SurfaceAnchor[]): PropertyValue {
    return anchors.map((anchor) => ({ instance: anchor.instance, triangle: anchor.triangle, barycentrics: [...anchor.barycentrics] }));
}

/** GPU layout of the anchor list (SurfaceAnchorInput); one zero entry for an empty list, so the buffer is never empty. */
export function packSurfaceAnchors(anchors: readonly SurfaceAnchor[]): ArrayBuffer {
    const bytes = new ArrayBuffer(Math.max(1, anchors.length) * kSurfaceAnchorInputBytes);
    const words = new Uint32Array(bytes);
    const floats = new Float32Array(bytes);
    anchors.forEach((anchor, index) => {
        const base = index * (kSurfaceAnchorInputBytes / 4);
        words[base] = anchor.instance;
        words[base + 1] = anchor.triangle;
        floats[base + 2] = anchor.barycentrics[0];
        floats[base + 3] = anchor.barycentrics[1];
    });
    return bytes;
}

/** Decodes `count` records from a readback of the `anchors` output. */
export function decodeSurfaceAnchorRecords(bytes: Uint8Array, count: number): SurfaceAnchorRecord[] {
    if (bytes.byteLength < count * kSurfaceAnchorRecordBytes) {
        throw new Error(`${kPassName}: ${count} records need ${count * kSurfaceAnchorRecordBytes} bytes, got ${bytes.byteLength}`);
    }
    const floats = new Float32Array(bytes.buffer, bytes.byteOffset, count * (kSurfaceAnchorRecordBytes / 4));
    const words = new Uint32Array(bytes.buffer, bytes.byteOffset, count * (kSurfaceAnchorRecordBytes / 4));
    const records: SurfaceAnchorRecord[] = [];
    for (let index = 0; index < count; index++) {
        const base = index * (kSurfaceAnchorRecordBytes / 4);
        const row = (rowIndex: number): SurfaceVec4 => {
            const offset = base + rowIndex * 4;
            return [floats[offset]!, floats[offset + 1]!, floats[offset + 2]!, floats[offset + 3]!];
        };
        const xyz = (vector: SurfaceVec4): SurfaceVec3 => [vector[0], vector[1], vector[2]];
        const position = row(0);
        const screen = row(8);
        const last = base + 36;
        records.push({
            positionW: xyz(position),
            viewDepth: position[3],
            prevPositionW: xyz(row(1)),
            normalW: xyz(row(2)),
            prevNormalW: xyz(row(3)),
            faceNormalW: xyz(row(4)),
            prevFaceNormalW: xyz(row(5)),
            tangentW: row(6),
            prevTangentW: row(7),
            screen: [screen[0], screen[1]],
            ndcDepth: screen[2],
            sceneViewDepth: screen[3],
            texC: [floats[last]!, floats[last + 1]!],
            flags: words[last + 2]!,
            prevFlags: words[last + 3]!,
        });
    }
    return records;
}

/** True when a record's flags say the anchor resolved to a non-degenerate triangle at the current pose. */
export function isUsableAnchor(record: SurfaceAnchorRecord): boolean {
    return (record.flags & SurfaceFrameFlags.Valid) !== 0 && (record.flags & SurfaceFrameFlags.DegenerateTriangle) === 0;
}

/** Anchors on moving surfaces; see the file comment. */
export class SkinnedSurfaceAnchors extends RenderPass {
    // 1 % of the view distance: the depth texel under an anchor is sampled up to 0.71 px away from it, which on a
    // surface at angle theta to the view plane moves the depth by about 0.71 * pixelSizePerDepth * tan(theta) of the
    // distance (4e-4 tan(theta) at 1080p and 45 degrees), so 1 % holds up to about 88 degrees.
    private mOcclusionTolerance = 0.01;
    private mAnchors: readonly SurfaceAnchor[] = [];

    private mAnchorInputs: Buffer | null = null;
    private mAnchorInputsList: readonly SurfaceAnchor[] | null = null;
    private mAnchorsKernel: ComputePass | null = null;
    private mFramesKernel: ComputePass | null = null;
    private mKernelKey = "";
    private mDefaultDims: [number, number] = [0, 0];

    constructor(device: Device, properties: Properties) {
        super(device);
        this.setProperties(properties);
    }

    /** Validates the whole update before applying any of it; an invalid value throws and keeps the previous state. */
    override setProperties(properties: Properties): void {
        const reader = new PropertyReader(kPassName, properties);
        const anchors = reader.structured("anchors", this.mAnchors, parseSurfaceAnchors);
        const occlusionTolerance = reader.number("occlusionTolerance", this.mOcclusionTolerance, 0, kMaximumOcclusionTolerance);
        reader.rejectUnknown();
        // The output buffer is sized by the anchor count, which is reflected: a new count needs a graph recompile.
        if (anchors.length !== this.mAnchors.length) this.requestRecompile();
        this.mAnchors = anchors;
        this.mOcclusionTolerance = occlusionTolerance;
    }

    /** Every property; feeding it back to setProperties is a no-op. */
    override getProperties(): Properties {
        return new Properties({
            anchors: surfaceAnchorsToValue(this.mAnchors),
            occlusionTolerance: this.mOcclusionTolerance,
        });
    }

    /** The anchor list (the parsed `anchors` property). */
    get anchors(): readonly SurfaceAnchor[] {
        return this.mAnchors;
    }

    /** Records in the `anchors` output that belong to anchors (the buffer holds at least one record). */
    get anchorRecordCount(): number {
        return this.mAnchors.length;
    }

    override reflect(compileData: CompileData): RenderPassReflection {
        this.mDefaultDims = [compileData.defaultTexDims[0], compileData.defaultTexDims[1]];
        const reflection = new RenderPassReflection();
        addTexInput(reflection, "depth", "Scene depth (GBufferRaster depth); enables the occlusion test", true);
        addTexInput(reflection, "vbuffer", "V-buffer (GBufferRaster / VBufferRaster vbuffer) for the per-pixel frames", true);
        reflection
            .addOutput("anchors", "Resolved anchors (SurfaceAnchorRecord, see decodeSurfaceAnchorRecords)")
            .rawBuffer(Math.max(1, this.mAnchors.length) * kSurfaceAnchorRecordBytes)
            .bindFlags(ResourceBindFlags.UnorderedAccess | ResourceBindFlags.ShaderResource);
        const [width, height] = compileData.defaultTexDims;
        addColorOutput(reflection, "surfaceNormal", "Per-pixel shading normal (xyz, 1); 0 on background", width, height, true);
        addColorOutput(reflection, "surfaceTangent", "Per-pixel tangent (xyz, bitangent sign); 0 on background", width, height, true);
        addColorOutput(reflection, "surfaceTexC", "Per-pixel (u, v, frame flags, 1); 0 on background", width, height, true);
        return reflection;
    }

    override setScene(scene: Scene | null): void {
        super.setScene(scene);
        this.mAnchorsKernel = null;
        this.mFramesKernel = null;
        this.mKernelKey = "";
    }

    override execute(context: RenderContext, renderData: RenderData): void {
        const anchors = renderData.getBuffer("anchors");
        const depth = renderData.getTexture("depth");
        const vbuffer = renderData.getTexture("vbuffer");
        const frameOutputs = [
            renderData.getTexture("surfaceNormal"),
            renderData.getTexture("surfaceTangent"),
            renderData.getTexture("surfaceTexC"),
        ];
        if (!this.scene) {
            if (anchors) context.clearBuffer(anchors);
            for (const output of frameOutputs) if (output) context.clearTexture(output, [0, 0, 0, 0]);
            return;
        }
        const frameDim = this.frameDimensions(depth, vbuffer, frameOutputs);
        this.prepareKernels(this.scene);
        if (anchors) this.resolveAnchors(context, this.scene, anchors, depth, frameDim);
        if (frameOutputs.some((output) => output)) this.resolveFrames(context, this.scene, vbuffer, frameOutputs, frameDim);
    }

    /** Pixel grid of the screen positions: the depth input's, else the V-buffer's, else the graph's default size. */
    private frameDimensions(depth: Texture | undefined, vbuffer: Texture | undefined, outputs: (Texture | undefined)[]): [number, number] {
        const reference = depth ?? vbuffer ?? outputs.find((output) => output);
        if (!reference) return this.mDefaultDims;
        for (const texture of [depth, vbuffer, ...outputs]) {
            if (texture && (texture.width !== reference.width || texture.height !== reference.height)) {
                throw new Error(
                    `${kPassName}: inputs and per-pixel outputs must share one size; got ${texture.width}x${texture.height} and ${reference.width}x${reference.height}`,
                );
            }
        }
        return [reference.width, reference.height];
    }

    /** Both kernels for the scene's defines; rebuilt when they change. */
    private prepareKernels(scene: Scene): void {
        const defines = scene.getSceneDefines();
        const key = defines.key();
        if (this.mAnchorsKernel && this.mKernelKey === key) return;
        this.mAnchorsKernel = ComputePass.create(this.device, { path: kShaderFile, csEntry: "resolveAnchors", defines });
        this.mFramesKernel = ComputePass.create(this.device, { path: kShaderFile, csEntry: "resolveFrames", defines });
        this.mKernelKey = key;
    }

    /** The uploaded anchor list, re-uploaded only when the list changes. */
    private anchorInputs(): Buffer {
        if (this.mAnchorInputs && this.mAnchorInputsList === this.mAnchors) return this.mAnchorInputs;
        const packed = new Uint32Array(packSurfaceAnchors(this.mAnchors));
        this.mAnchorInputs = this.device.createStructuredBuffer(
            kSurfaceAnchorInputBytes,
            packed.byteLength / kSurfaceAnchorInputBytes,
            ResourceBindFlags.ShaderResource,
            packed,
        );
        this.mAnchorInputsList = this.mAnchors;
        return this.mAnchorInputs;
    }

    private resolveAnchors(
        context: RenderContext,
        scene: Scene,
        output: Buffer,
        depth: Texture | undefined,
        frameDim: [number, number],
    ): void {
        if (output.size < this.mAnchors.length * kSurfaceAnchorRecordBytes) {
            throw new Error(`${kPassName}: the anchors output holds ${output.size} bytes, ${this.mAnchors.length} anchors need more`);
        }
        const kernel = this.mAnchorsKernel!;
        const root = kernel.getRootVar();
        this.bindCommon(root, scene, frameDim);
        const constants = root["AnchorCB"]!;
        constants["gAnchorCount"] = this.mAnchors.length;
        constants["gInstanceCount"] = scene.getGeometryInstanceCount();
        constants["gOcclusionTolerance"] = this.mOcclusionTolerance;
        constants["gHasDepth"] = depth ? 1 : 0;
        root["gAnchorInputs"] = this.anchorInputs();
        root["gAnchors"] = output;
        root["gDepth"] = depth ?? dummyTexture(this.device);
        // An empty list still clears the placeholder record, so the output never holds stale data.
        kernel.execute(context, Math.max(1, this.mAnchors.length));
    }

    private resolveFrames(
        context: RenderContext,
        scene: Scene,
        vbuffer: Texture | undefined,
        outputs: (Texture | undefined)[],
        frameDim: [number, number],
    ): void {
        if (!vbuffer) {
            for (const output of outputs) if (output) context.clearTexture(output, [0, 0, 0, 0]);
            return;
        }
        const kernel = this.mFramesKernel!;
        const root = kernel.getRootVar();
        this.bindCommon(root, scene, frameDim);
        root["gVBuffer"] = vbuffer;
        root["gSurfaceNormal"] = outputs[0] ?? dummyTexture(this.device, "out:surfaceNormal");
        root["gSurfaceTangent"] = outputs[1] ?? dummyTexture(this.device, "out:surfaceTangent");
        root["gSurfaceTexC"] = outputs[2] ?? dummyTexture(this.device, "out:surfaceTexC");
        kernel.execute(context, frameDim[0], frameDim[1]);
    }

    private bindCommon(root: ShaderVar, scene: Scene, frameDim: [number, number]): void {
        scene.bindShaderData(root);
        root["AnchorCB"]!["gFrameDim"] = frameDim;
    }
}

registerRenderPass(kPassName, (device, properties) => new SkinnedSurfaceAnchors(device, properties), {
    desc: "Surface anchors on rigid, skinned and morphed meshes: position, normals, tangent and UV at the current and previous pose",
});
