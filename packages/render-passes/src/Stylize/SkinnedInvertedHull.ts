/**
 * SkinnedInvertedHull: character outlines by the inverted-hull method, as in Jet Set Radio, Guilty Gear Xrd and
 * Dragon Ball FighterZ. The character meshes are drawn a second time with front faces culled, every vertex pushed out
 * along its normal and painted in the outline colour; where the back faces of this shell lie in front of the scene
 * depth they form the silhouette and the inner contours where one part overlaps another.
 *
 * - Pose: skinned and morphed meshes are deformed into the scene vertex buffer by Scene.animate, so the shell drawn
 *   from the scene's current vertices follows the pose without a skinning step of its own.
 * - Selection and width per material: the H05 character style bindings (`bindings`, CharacterStyleBindings) give each
 *   bound material an outline width multiplier (0 = no outline) and colour. Materials no binding selects get a shell
 *   only with `unboundMaterials` = Outline, then with multiplier 1 and black, so scenery can be left out.
 * - Width compensation: `width` is in pixels; hullWorldOffset() converts it to a world offset per vertex from its view
 *   depth, the camera's vertical FOV and the viewport height. ScreenSpace keeps the line `width` pixels wide at every
 *   distance and zoom (a dolly zoom keeps it constant); WorldSpace keeps the world width it has at the reference
 *   distance and reference FOV, so it thins with distance and thickens when zooming in; Blend interpolates the two
 *   geometrically. `maxWorldOffset` caps the offset (extreme distances, near-plane vertices).
 * - Depth: the scene depth (`depth`, e.g. GBufferRaster's) is copied into the shell's depth buffer, so the shell is
 *   tested against the visible surfaces and against itself in one fixed-function test. A relative depth bias pushes
 *   the shell away from the camera along the view rays, so it never wins a depth tie with the surface it
 *   surrounds; moving along the view ray leaves the line width unchanged.
 *
 * Scope: the hull, its distance/FOV compensation and the per-material width mask only. No screen-space line-width field,
 * no depth or normal edge detection, no line boiling. Mesh normals must be smooth across hard edges (split normals open
 * gaps in the shell, as in every inverted-hull renderer).
 *
 * Inputs : color (linear colour; RGBA32Float keeps the copy bit exact), depth (scene depth, D32Float as GBufferRaster's)
 * Output : dst (RGBA32Float) = color, with the shell drawn as (outline colour, 1) where it passes the depth test.
 * Without a selected material, with width 0 or with maxWorldOffset 0 nothing is drawn and dst equals color bit for bit.
 * Stateless apart from the uploaded material tables, which follow the bindings and the scene's materials.
 */

import {
    CullMode,
    DepthStencilState,
    DepthStencilStateDesc,
    Fbo,
    GraphicsState,
    InputClass,
    ParameterBlock,
    Properties,
    RasterizerState,
    RasterizerStateDesc,
    RenderPass,
    RenderPassReflection,
    ResourceBindFlags,
    ResourceFormat,
    RuntimeError,
    ShaderType,
    Topology,
    Vao,
    VertexBufferLayout,
    VertexLayout,
    makeRootVar,
    mergeWgslBindings,
    registerRenderPass,
    type Buffer,
    type CompileData,
    type Device,
    type RenderContext,
    type RenderData,
    type Scene,
    type ShaderVar,
    type Texture,
} from "@web-falcor/falcor";
import {
    CharacterStyleBindings,
    CharacterStyleBuffer,
    kDefaultMaterialStyle,
    type ResolvedCharacterStyles,
} from "./CharacterStyleBindings.js";
import { addColorOutput, addTexInput } from "./StyleCommon.js";
import { PropertyReader } from "../Utils/PropertyReader.js";

const kPassName = "SkinnedInvertedHull";
const kShaderFile = "RenderPasses/Stylize/SkinnedInvertedHull.3d.slang";

// Wider than 64 px the shell reads as a halo or a cut-out, not a line.
const kMaximumWidth = 64;
// 1 mm to 10 km covers every scene scale we load; the distance divides nothing but must stay positive.
const kMinimumReferenceDistance = 1e-3;
const kMaximumReferenceDistance = 1e4;
// Vertical FOVs of real and stylised cameras; tan(fovY / 2) diverges at 180 degrees.
const kMinimumReferenceFovY = 1;
const kMaximumReferenceFovY = 170;
const kMaximumWorldOffset = 1e4;
// 5 % of the view distance already separates the shell visibly from overlapping parts; more hides inner contours.
const kMaximumDepthBias = 0.05;
const kRadiansPerDegree = Math.PI / 180;
/** gHullMaterials value of a material with a shell. Mirrors kHullSelected in SkinnedInvertedHull.3d.slang. */
const kHullSelected = 1;
const kHullExcluded = 0;

// The scene depth is copied into the shell's depth buffer, which needs identical formats; GBufferRaster writes D32Float.
const kDepthFormat = ResourceFormat.D32Float;
/** Packed scene vertex (PackedStaticVertexData): position, packed normal/tangent/curve radius, texture coordinate. */
const kVertexStride = 48;

/** How the outline width follows view distance and zoom. */
export enum WidthCompensation {
    /** Constant width in pixels at any distance and zoom. */
    ScreenSpace = 0,
    /** Constant width in world units (the width at the reference distance and FOV): thinner far away, thicker zoomed in. */
    WorldSpace = 1,
    /** Geometric blend: `compensationBlend` 1 is ScreenSpace, 0 is WorldSpace. */
    Blend = 2,
}

/** Whether materials that no binding selects get a shell. */
export enum UnboundMaterials {
    /** Only bound materials are outlined: scenery stays clean. */
    None = 0,
    /** Every material is outlined; unbound ones with the default record (multiplier 1, black). */
    Outline = 1,
}

/** Outline width settings; see hullWorldOffset(). */
export interface HullWidthSettings {
    /** Base width in pixels (ScreenSpace: everywhere; WorldSpace: at the reference distance and FOV). */
    readonly width: number;
    readonly compensation: WidthCompensation;
    /** Blend exponent used by WidthCompensation.Blend, in [0, 1]. */
    readonly compensationBlend: number;
    /** View depth at which WorldSpace lines are `width` pixels wide. */
    readonly referenceDistance: number;
    /** Vertical FOV in degrees at which WorldSpace lines are `width` pixels wide. */
    readonly referenceFovY: number;
    /** Upper bound of the shell offset in world units. */
    readonly maxWorldOffset: number;
}

/** Defaults: 2 px screen-space lines; the reference is a medium shot of a character (3 m, 45 degrees). */
export const kDefaultHullWidth: HullWidthSettings = {
    width: 2,
    compensation: WidthCompensation.ScreenSpace,
    compensationBlend: 0.5,
    referenceDistance: 3,
    referenceFovY: 45,
    // 10 cm on a metre-scale scene: ScreenSpace lines thin out only beyond about 100 m at 1080p and 45 degrees.
    maxWorldOffset: 0.1,
};

/** Camera and viewport quantities of one frame that the width conversion needs. */
export interface HullView {
    /** Vertical FOV of the camera in radians. */
    readonly fovY: number;
    /** Viewport height in pixels. */
    readonly viewportHeight: number;
}

/** The per-frame width constants of the shader (HullCB in SkinnedInvertedHull.3d.slang). */
export interface HullWidthConstants {
    readonly baseWidth: number;
    /** 2 tan(fovY / 2) / viewport height: the world size of one pixel per unit of view depth. */
    readonly pixelSizePerDepth: number;
    /** World size of one pixel at the reference distance and reference FOV, for the current viewport height. */
    readonly referencePixelSize: number;
    /** Exponent of the pixel-size ratio: 1 = ScreenSpace, 0 = WorldSpace. */
    readonly compensation: number;
    readonly maxWorldOffset: number;
}

/** The shader's width constants for `settings` and the current view. */
export function hullWidthConstants(settings: HullWidthSettings, view: HullView): HullWidthConstants {
    const referenceFovY = settings.referenceFovY * kRadiansPerDegree;
    const compensation = {
        [WidthCompensation.ScreenSpace]: 1,
        [WidthCompensation.WorldSpace]: 0,
        [WidthCompensation.Blend]: settings.compensationBlend,
    }[settings.compensation];
    return {
        baseWidth: settings.width,
        pixelSizePerDepth: (2 * Math.tan(0.5 * view.fovY)) / view.viewportHeight,
        referencePixelSize: (2 * settings.referenceDistance * Math.tan(0.5 * referenceFovY)) / view.viewportHeight,
        compensation,
        maxWorldOffset: settings.maxWorldOffset,
    };
}

/**
 * World-space shell offset of a vertex at `viewDepth` (along the camera forward axis) with a material width multiplier;
 * mirrors hullWorldOffset() in SkinnedInvertedHull.3d.slang. A lateral offset d at depth z covers d / (z * Pz) pixels,
 * so ScreenSpace uses d = width * z * Pz.
 */
export function hullWorldOffset(constants: HullWidthConstants, viewDepth: number, widthMultiplier = 1): number {
    const pixelSize = viewDepth * constants.pixelSizePerDepth;
    let scaledPixelSize: number;
    if (constants.compensation >= 1) scaledPixelSize = pixelSize;
    else if (constants.compensation <= 0) scaledPixelSize = constants.referencePixelSize;
    else scaledPixelSize = constants.referencePixelSize * Math.pow(pixelSize / constants.referencePixelSize, constants.compensation);
    return Math.min(constants.baseWidth * widthMultiplier * scaledPixelSize, constants.maxWorldOffset);
}

/**
 * Per-material shell switch (kHullSelected / kHullExcluded): bound materials always get one (their width multiplier may
 * still be 0), unbound ones only with UnboundMaterials.Outline. CharacterStyleBindings.resolve stores the shared
 * kDefaultMaterialStyle object for exactly the materials no binding selects (bound styles are copies), so object
 * identity tells bound from unbound even when a binding repeats the default values.
 */
export function hullMaterialMask(resolved: ResolvedCharacterStyles, unbound: UnboundMaterials): Uint32Array {
    // At least one entry, so the structured buffer is never empty on scenes without materials.
    const mask = new Uint32Array(Math.max(1, resolved.materialCount)).fill(kHullExcluded);
    resolved.styles.forEach((style, index) => {
        const bound = style !== kDefaultMaterialStyle;
        mask[index] = bound || unbound === UnboundMaterials.Outline ? kHullSelected : kHullExcluded;
    });
    return mask;
}

/** True when at least one material gets a shell with a non-zero width multiplier. */
export function anyHullDrawn(resolved: ResolvedCharacterStyles, mask: Uint32Array): boolean {
    return resolved.styles.some((style, index) => mask[index] === kHullSelected && style.outlineWidth > 0);
}

/** The compiled raster program with its parameter block and fixed-function state. */
interface HullProgram {
    readonly vars: ParameterBlock;
    readonly root: ShaderVar;
    readonly state: GraphicsState;
    readonly pipelineLayout: GPUPipelineLayout;
    /** Scene define key and alpha-test switch the program was built for. */
    readonly key: string;
}

/** Uploaded per-material shell switch, with what it was built from. */
interface HullMaterialTable {
    readonly buffer: Buffer;
    readonly drawsAnything: boolean;
    readonly resolved: ResolvedCharacterStyles;
    readonly unbound: UnboundMaterials;
}

/** Inverted-hull character outlines; see the file comment. */
export class SkinnedInvertedHull extends RenderPass {
    private mBindings: CharacterStyleBindings = CharacterStyleBindings.kEmpty;
    private mUnbound = UnboundMaterials.None;
    private mWidth: HullWidthSettings = kDefaultHullWidth;
    // 0.2 % of the distance (6 mm at 3 m) clears float depth ties without hiding contours between separate parts.
    private mDepthBias = 0.002;
    private mUseAlphaTest = true;

    private readonly mStyleBuffer: CharacterStyleBuffer;
    private mMaterialTable: HullMaterialTable | null = null;
    private mProgram: HullProgram | null = null;
    private mVao: Vao | null = null;
    private mShellDepth: Texture | null = null;

    constructor(device: Device, properties: Properties) {
        super(device);
        this.mStyleBuffer = new CharacterStyleBuffer(device);
        this.setProperties(properties);
    }

    /** Validates the whole update before applying any of it; an invalid value throws and keeps the previous state. */
    override setProperties(properties: Properties): void {
        const reader = new PropertyReader(kPassName, properties);
        const current = this.mWidth;
        const bindings = reader.structured("bindings", this.mBindings, (value) => CharacterStyleBindings.fromValue(value));
        const unbound = reader.enumeration("unboundMaterials", this.mUnbound, UnboundMaterials);
        const width: HullWidthSettings = {
            width: reader.number("width", current.width, 0, kMaximumWidth),
            compensation: reader.enumeration("compensation", current.compensation, WidthCompensation),
            compensationBlend: reader.number("compensationBlend", current.compensationBlend, 0, 1),
            referenceDistance: reader.number(
                "referenceDistance",
                current.referenceDistance,
                kMinimumReferenceDistance,
                kMaximumReferenceDistance,
            ),
            referenceFovY: reader.number("referenceFovY", current.referenceFovY, kMinimumReferenceFovY, kMaximumReferenceFovY),
            maxWorldOffset: reader.number("maxWorldOffset", current.maxWorldOffset, 0, kMaximumWorldOffset),
        };
        const depthBias = reader.number("depthBias", this.mDepthBias, 0, kMaximumDepthBias);
        const useAlphaTest = reader.boolean("useAlphaTest", this.mUseAlphaTest);
        reader.rejectUnknown();
        this.mBindings = bindings;
        this.mUnbound = unbound;
        this.mWidth = width;
        this.mDepthBias = depthBias;
        this.mUseAlphaTest = useAlphaTest;
    }

    /** Every property, enums by name; feeding it back to setProperties is a no-op. */
    override getProperties(): Properties {
        return new Properties({
            bindings: this.mBindings.toValue(),
            unboundMaterials: UnboundMaterials[this.mUnbound]!,
            width: this.mWidth.width,
            compensation: WidthCompensation[this.mWidth.compensation]!,
            compensationBlend: this.mWidth.compensationBlend,
            referenceDistance: this.mWidth.referenceDistance,
            referenceFovY: this.mWidth.referenceFovY,
            maxWorldOffset: this.mWidth.maxWorldOffset,
            depthBias: this.mDepthBias,
            useAlphaTest: this.mUseAlphaTest,
        });
    }

    /** Replaces the bindings (the programmatic equivalent of the `bindings` property). */
    setBindings(bindings: CharacterStyleBindings): void {
        this.mBindings = bindings;
    }

    get bindings(): CharacterStyleBindings {
        return this.mBindings;
    }

    override reflect(compileData: CompileData): RenderPassReflection {
        const reflection = new RenderPassReflection();
        addTexInput(reflection, "color", "Linear colour the outlines are drawn over");
        addTexInput(reflection, "depth", "Scene depth (GBufferRaster depth); the shell draws only in front of it");
        addColorOutput(reflection, "dst", "Colour with the inverted-hull outlines", ...compileData.defaultTexDims);
        // The shell is rasterised straight into dst.
        reflection
            .getField("dst")
            ?.bindFlags(ResourceBindFlags.RenderTarget | ResourceBindFlags.ShaderResource | ResourceBindFlags.UnorderedAccess);
        return reflection;
    }

    override setScene(scene: Scene | null): void {
        super.setScene(scene);
        this.mProgram = null;
        this.mVao = null;
        this.mMaterialTable = null;
    }

    override execute(context: RenderContext, renderData: RenderData): void {
        const color = renderData.getTexture("color");
        const depth = renderData.getTexture("depth");
        const destination = renderData.getTexture("dst");
        if (!color || !depth || !destination) return;
        validateInputSizes(destination, [color, depth]);
        if (depth.format !== kDepthFormat) {
            throw new Error(
                `${kPassName}: depth must be ${ResourceFormat[kDepthFormat]} (GBufferRaster depth), got ${ResourceFormat[depth.format]}`,
            );
        }

        // Resolve the bindings first: a selector that matches no material throws before anything is written.
        const styles = this.scene ? this.mStyleBuffer.update(this.scene, this.mBindings) : null;
        context.blit(color, destination, "nearest");
        if (!this.scene || !styles) return;
        const table = this.updateMaterialTable();
        if (!table.drawsAnything || this.mWidth.width === 0 || this.mWidth.maxWorldOffset === 0) return;

        const program = this.prepareProgram(this.scene);
        const shellDepth = this.prepareShellDepth(context, destination.width, destination.height);
        context.copyTexture(shellDepth, depth);
        this.bindFrameData(program.root, this.scene, destination.height, styles, table.buffer);
        this.drawShell(context, program, destination, shellDepth);
    }

    /** The per-material shell switch, re-uploaded only when the resolved bindings or the unbound mode change. */
    private updateMaterialTable(): HullMaterialTable {
        const resolved = this.mStyleBuffer.resolved!;
        const current = this.mMaterialTable;
        if (current && current.resolved === resolved && current.unbound === this.mUnbound) return current;
        const mask = hullMaterialMask(resolved, this.mUnbound);
        this.mMaterialTable = {
            buffer: this.device.createStructuredBuffer(4, mask.length, ResourceBindFlags.ShaderResource, mask),
            drawsAnything: anyHullDrawn(resolved, mask),
            resolved,
            unbound: this.mUnbound,
        };
        return this.mMaterialTable;
    }

    /** HullCB and the resources of one frame. */
    private bindFrameData(
        root: ShaderVar,
        scene: Scene,
        viewportHeight: number,
        styles: { readonly buffer: Buffer; readonly styleCount: number },
        hullMaterials: Buffer,
    ): void {
        const camera = scene.camera;
        const position = camera.getPosition();
        const target = camera.getTarget();
        const forward = normalize3([target.x - position.x, target.y - position.y, target.z - position.z]);
        const width = hullWidthConstants(this.mWidth, { fovY: camera.getFovY(), viewportHeight });

        scene.bindShaderData(root);
        const constants = root["HullCB"];
        constants["gCameraPosition"] = [position.x, position.y, position.z];
        constants["gCameraForward"] = forward;
        constants["gBaseWidth"] = width.baseWidth;
        constants["gPixelSizePerDepth"] = width.pixelSizePerDepth;
        constants["gReferencePixelSize"] = width.referencePixelSize;
        constants["gCompensation"] = width.compensation;
        constants["gMaxWorldOffset"] = width.maxWorldOffset;
        constants["gDepthBias"] = this.mDepthBias;
        constants["gNearPlane"] = camera.getNearPlane();
        constants["gStyleCount"] = styles.styleCount;
        root["gStyles"] = styles.buffer;
        root["gHullMaterials"] = hullMaterials;
    }

    /** One indexed draw per scene mesh into dst, front faces culled, depth-tested against the scene depth copy. */
    private drawShell(context: RenderContext, program: HullProgram, destination: Texture, shellDepth: Texture): void {
        const fbo = new Fbo();
        fbo.attachColorTarget(destination, 0);
        fbo.attachDepthStencilTarget(shellDepth);
        program.state.setFbo(fbo);
        const pipeline = program.state.getGSO(program.pipelineLayout);
        const vao = program.state.getVao()!;
        // Bind groups first: dirty constant buffers upload on the encoder, which is locked while a render pass is open.
        const bindGroups = program.vars.getGroupIndices().map((index) => ({ index, group: program.vars.getBindGroup(index) }));

        const descriptor = fbo.getGpuRenderPassDescriptor();
        const timestampWrites = this.device.profilerHook?.passTimestampWrites();
        if (timestampWrites) descriptor.timestampWrites = timestampWrites;
        const pass = context.getEncoder().beginRenderPass(descriptor);
        pass.setPipeline(pipeline.gpuPipeline);
        pass.setViewport(0, 0, fbo.width, fbo.height, 0, 1);
        for (const { index, group } of bindGroups) pass.setBindGroup(index, group);
        vao.vertexBuffers.forEach((vertexBuffer, slot) => pass.setVertexBuffer(slot, vertexBuffer.gpuBuffer));
        pass.setIndexBuffer(vao.indexBuffer!.gpuBuffer, vao.getGpuIndexFormat());
        for (const draw of this.scene!.getMeshDrawData().draws) {
            pass.drawIndexed(draw.indexCount, 1, draw.firstIndex, draw.baseVertex, draw.firstInstance);
        }
        pass.end();
    }

    /** The raster program for the scene's defines; rebuilt when they or the alpha-test switch change. */
    private prepareProgram(scene: Scene): HullProgram {
        const defines = scene.getSceneDefines();
        defines.add("USE_ALPHA_TEST", this.mUseAlphaTest ? 1 : 0);
        const key = defines.key();
        if (this.mProgram && this.mProgram.key === key) return this.mProgram;

        const program = this.device.programManager.createProgram(
            {
                path: kShaderFile,
                entryPoints: [
                    { name: "vsMain", type: ShaderType.Vertex },
                    { name: "psMain", type: ShaderType.Pixel },
                ],
            },
            defines,
        );
        const version = program.getActiveVersion();
        const vertexKernel = version.getKernel("vsMain", ShaderType.Vertex);
        const pixelKernel = version.getKernel("psMain", ShaderType.Pixel);
        const vars = new ParameterBlock(this.device, version.reflection, mergeWgslBindings(vertexKernel.bindings, pixelKernel.bindings));

        const state = new GraphicsState(this.device).setKernels(vertexKernel, pixelKernel);
        state.setVao(this.getVao(scene));
        // Front faces culled: only the far side of the shell is drawn, so it shows only around the silhouette.
        state.setRasterizerState(RasterizerState.create(new RasterizerStateDesc().setCullMode(CullMode.Front)));
        // Default depth state (Less, write): only shell fragments in front of the scene draw, and the nearest one wins
        // where shells overlap, independent of draw order.
        state.setDepthStencilState(DepthStencilState.create(new DepthStencilStateDesc()));

        const groupIndices = vars.getGroupIndices();
        const maxGroup = groupIndices.length > 0 ? Math.max(...groupIndices) : -1;
        const layouts: GPUBindGroupLayout[] = [];
        for (let group = 0; group <= maxGroup; group++) {
            layouts.push(vars.getBindGroupLayout(group) ?? this.device.gpuDevice.createBindGroupLayout({ entries: [] }));
        }
        const pipelineLayout = this.device.gpuDevice.createPipelineLayout({ bindGroupLayouts: layouts });
        this.mProgram = { vars, root: makeRootVar(vars), state, pipelineLayout, key };
        return this.mProgram;
    }

    /** Scene vertex stream (as GBufferRaster's indexed path) plus the per-instance draw id. */
    private getVao(scene: Scene): Vao {
        if (this.mVao) return this.mVao;
        const vertexLayout = new VertexLayout();
        const vertices = new VertexBufferLayout();
        vertices.addElement("POSITION", 0, ResourceFormat.RGB32Float, 1, 0);
        vertices.addElement("PACKED_NORMAL_TANGENT_CURVE_RADIUS", 16, ResourceFormat.RGB32Float, 1, 1);
        vertices.addElement("TEXCOORD", 32, ResourceFormat.RG32Float, 1, 2);
        vertices.stride = kVertexStride;
        const drawIds = new VertexBufferLayout();
        drawIds.addElement("DRAW_ID", 0, ResourceFormat.R32Uint, 1, 3);
        drawIds.stride = 4;
        drawIds.setInputClass(InputClass.PerInstanceData, 1);
        vertexLayout.addBufferLayout(0, vertices).addBufferLayout(1, drawIds);
        const drawData = scene.getMeshDrawData();
        this.mVao = new Vao(
            Topology.TriangleList,
            vertexLayout,
            [drawData.vertexBuffer, drawData.drawIDBuffer],
            drawData.indexBuffer,
            ResourceFormat.R32Uint,
        );
        return this.mVao;
    }

    /** The shell's depth buffer (a per-frame copy of the scene depth); reallocated only when the frame size changes. */
    private prepareShellDepth(context: RenderContext, width: number, height: number): Texture {
        const current = this.mShellDepth;
        if (current && current.width === width && current.height === height) return current;
        if (current) {
            // Recorded commands may still reference the texture; submit before destroying it.
            context.submit();
            current.destroy();
        }
        this.mShellDepth = this.device.createTexture2D(width, height, kDepthFormat, 1, 1, undefined, ResourceBindFlags.DepthStencil);
        return this.mShellDepth;
    }
}

function normalize3(vector: readonly [number, number, number]): [number, number, number] {
    const length = Math.hypot(vector[0], vector[1], vector[2]);
    if (!(length > 0)) throw new RuntimeError(`${kPassName}: the camera position and target coincide`);
    return [vector[0] / length, vector[1] / length, vector[2] / length];
}

/** Every input must match the output size: the shell and the copy address all of them by the same pixel. */
function validateInputSizes(destination: Texture, inputs: readonly Texture[]): void {
    for (const input of inputs) {
        if (input.width !== destination.width || input.height !== destination.height) {
            throw new Error(
                `${kPassName}: an input is ${input.width}x${input.height} but the output is ${destination.width}x${destination.height}`,
            );
        }
    }
}

registerRenderPass(kPassName, (device, properties) => new SkinnedInvertedHull(device, properties), {
    desc: "Inverted-hull character outlines with distance/FOV width compensation and a per-material width mask",
});
