/**
 * DepthWrite: turns a depth source into a depth buffer that the engine's raster passes can depth-test against, plus the
 * same depth as view depth and NDC depth for compute readers. Typical uses: give a ray-marched or compute layer that
 * knows its view depth a real depth buffer, rebuild depth from a V-buffer, or copy a depth buffer into float textures.
 *
 * Sources (`source`, read by name):
 *  - LinearViewDepth: `viewDepth`, the distance in front of the eye along the camera forward axis (first channel);
 *  - NdcDepth       : `ndcDepth`, NDC depth as GBufferRaster / VBufferRaster write it (a D32Float depth buffer or a
 *                     float texture, first channel);
 *  - VBuffer        : `vbuffer` of GBufferRaster / VBufferRaster; each triangle hit is rebuilt from the bound scene and
 *                     projected with the current camera, as the rasteriser projected it.
 * Outputs:
 *  - depth       (D32Float): NDC depth, written by a full-screen raster pass through SV_Depth (WebGPU cannot write a
 *                depth format from compute, see DepthWrite.ps.slang);
 *  - depthLinear (R32Float): view depth;
 *  - depthNdc    (R32Float, optional): NDC depth, the values of `depth` as a float texture.
 * Engine convention (DepthConversion.ts): standard Z in [0, 1], near plane 0, far plane 1, nearer is smaller (Less);
 * not reversed Z. Background pixels hold depth 1, depthNdc 1 and depthLinear +inf; NDC depth at or beyond the far plane
 * is background, NDC depth in front of the near plane is clamped to the near plane (depth 0, depthLinear = near).
 * NdcDepth passes the depth through bit for bit; LinearViewDepth passes the view depth through bit for bit.
 *
 * Two GPU steps per frame: DepthWrite.cs.slang resolves the source into depthNdc (or a pass-owned R32Float when
 * depthNdc is not connected) and depthLinear, then DepthWrite.ps.slang copies the NDC depth into `depth`. Without a
 * scene (no camera) every output holds the background values.
 */

import {
    ComparisonFunc,
    ComputePass,
    DefineList,
    DepthStencilState,
    DepthStencilStateDesc,
    Fbo,
    FieldFlags,
    FullScreenPass,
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
    type Scene,
    type ShaderVar,
    type Texture,
} from "@web-falcor/falcor";
import { addTexInput } from "../Stylize/StyleCommon.js";
import { PropertyReader } from "../Utils/PropertyReader.js";
import { depthProjectionFromCamera, kBackgroundNdcDepth, kBackgroundViewDepth } from "./DepthConversion.js";

const kPassName = "DepthWrite";
const kResolveShader = "RenderPasses/Depth/DepthWrite.cs.slang";
const kDepthTargetShader = "RenderPasses/Depth/DepthWrite.ps.slang";

/** Input field of each source. */
const kViewDepthInput = "viewDepth";
const kNdcDepthInput = "ndcDepth";
const kVBufferInput = "vbuffer";

/** Output fields. */
const kDepthOutput = "depth";
const kDepthLinearOutput = "depthLinear";
const kDepthNdcOutput = "depthNdc";

// The raster passes' depth format (GBufferRaster `depth`); float32 holds the resolved NDC depth exactly.
const kDepthFormat = ResourceFormat.D32Float;
// Full float precision for compute readers; R32Float is a WebGPU storage format.
const kFloatDepthFormat = ResourceFormat.R32Float;

/** Where the depth comes from. Values mirror DEPTH_WRITE_SOURCE_* in DepthWrite.cs.slang. */
export enum DepthWriteSource {
    /** `viewDepth`: positive view depth (distance along the camera forward axis); not finite or <= 0 is background. */
    LinearViewDepth = 0,
    /** `ndcDepth`: NDC depth in [0, 1] as the raster G-buffer writes it; 1 (or more, or not finite) is background. */
    NdcDepth = 1,
    /** `vbuffer`: packed triangle hits, rebuilt from the scene; misses and non-triangle hits are background. */
    VBuffer = 2,
}

/** Input field read by each source. */
const kSourceInputs: Readonly<Record<DepthWriteSource, string>> = {
    [DepthWriteSource.LinearViewDepth]: kViewDepthInput,
    [DepthWriteSource.NdcDepth]: kNdcDepthInput,
    [DepthWriteSource.VBuffer]: kVBufferInput,
};

/** Writes a raster-compatible depth buffer and float depth textures from view depth, NDC depth or a V-buffer. */
export class DepthWrite extends RenderPass {
    private mSource = DepthWriteSource.LinearViewDepth;

    /** Resolve kernel of the current source (and scene defines for VBuffer); rebuilt when the key changes. */
    private mResolvePass: ComputePass | null = null;
    private mResolveKey = "";
    private mDepthTargetPass: FullScreenPass | null = null;
    private readonly mDepthTargetFbo = new Fbo();
    /** NDC depth when `depthNdc` is not connected; reallocated only when the frame size changes. */
    private mNdcScratch: Texture | null = null;

    constructor(device: Device, properties: Properties) {
        super(device);
        this.setProperties(properties);
    }

    /** The selected source. */
    get source(): DepthWriteSource {
        return this.mSource;
    }

    /** Validates the whole update before applying any of it; an invalid value throws and keeps the previous state. */
    override setProperties(properties: Properties): void {
        const reader = new PropertyReader(kPassName, properties);
        const source = reader.enumeration("source", this.mSource, DepthWriteSource);
        reader.rejectUnknown();
        this.mSource = source;
    }

    /** Every property, the source by name; feeding it back to setProperties is a no-op. */
    override getProperties(): Properties {
        return new Properties({ source: DepthWriteSource[this.mSource]! });
    }

    override reflect(compileData: CompileData): RenderPassReflection {
        const reflection = new RenderPassReflection();
        const [width, height] = compileData.defaultTexDims;
        addTexInput(reflection, kViewDepthInput, "View depth along the camera forward axis (first channel); source LinearViewDepth", true);
        addTexInput(reflection, kNdcDepthInput, "NDC depth, e.g. GBufferRaster depth (first channel); source NdcDepth", true);
        addTexInput(reflection, kVBufferInput, "V-buffer (GBufferRaster / VBufferRaster vbuffer); source VBuffer", true);
        reflection
            .addOutput(kDepthOutput, "Depth buffer (NDC depth, 1 on background) for raster depth tests")
            .texture2D(width, height)
            .format(kDepthFormat)
            .bindFlags(ResourceBindFlags.DepthStencil | ResourceBindFlags.ShaderResource);
        reflection
            .addOutput(kDepthLinearOutput, "View depth along the camera forward axis (+inf on background)")
            .texture2D(width, height)
            .format(kFloatDepthFormat)
            .bindFlags(ResourceBindFlags.UnorderedAccess | ResourceBindFlags.ShaderResource);
        reflection
            .addOutput(kDepthNdcOutput, "NDC depth as a float texture (1 on background)")
            .texture2D(width, height)
            .format(kFloatDepthFormat)
            .bindFlags(ResourceBindFlags.UnorderedAccess | ResourceBindFlags.ShaderResource)
            .flags(FieldFlags.Optional);
        return reflection;
    }

    override setScene(scene: Scene | null): void {
        super.setScene(scene);
        // The VBuffer kernel is compiled with the scene's defines.
        this.mResolvePass = null;
        this.mResolveKey = "";
    }

    override execute(context: RenderContext, renderData: RenderData): void {
        const depth = renderData.getTexture(kDepthOutput)!;
        const depthLinear = renderData.getTexture(kDepthLinearOutput)!;
        const depthNdc = renderData.getTexture(kDepthNdcOutput);
        if (!this.scene) {
            clearToBackground(context, depth, depthLinear, depthNdc);
            return;
        }
        const inputName = kSourceInputs[this.mSource];
        const input = renderData.getTexture(inputName);
        if (!input) {
            throw new Error(
                `${kPassName}: source ${DepthWriteSource[this.mSource]} reads the '${inputName}' input, which is not connected`,
            );
        }
        validateSizes(depth, [input, depthLinear, ...(depthNdc ? [depthNdc] : [])]);

        const ndcTarget = depthNdc ?? this.ndcScratch(context, depth.width, depth.height);
        this.resolve(context, this.scene, input, ndcTarget, depthLinear);
        this.writeDepthTarget(context, ndcTarget, depth);
    }

    /** DepthWrite.cs.slang: NDC depth and view depth per pixel from the selected source. */
    private resolve(context: RenderContext, scene: Scene, input: Texture, ndcTarget: Texture, depthLinear: Texture): void {
        const kernel = this.resolveKernel(scene);
        const root = kernel.getRootVar();
        const projection = depthProjectionFromCamera(scene.camera);
        const constants = root["DepthWriteCB"]!;
        constants["gFrameDim"] = [depthLinear.width, depthLinear.height];
        constants["gDepthScale"] = projection.depthScale;
        constants["gDepthOffset"] = projection.depthOffset;
        constants["gNearZ"] = projection.nearZ;
        constants["gBackgroundViewDepth"] = kBackgroundViewDepth;
        bindSourceInput(root, scene, this.mSource, input);
        root["gDepthNdc"] = ndcTarget;
        root["gDepthLinear"] = depthLinear;
        kernel.execute(context, depthLinear.width, depthLinear.height);
    }

    /** DepthWrite.ps.slang: copies the NDC depth into the depth target (compare Always, depth write on). */
    private writeDepthTarget(context: RenderContext, ndcDepth: Texture, depth: Texture): void {
        if (!this.mDepthTargetPass) {
            this.mDepthTargetPass = FullScreenPass.create(this.device, { path: kDepthTargetShader });
            this.mDepthTargetPass.state.setDepthStencilState(
                DepthStencilState.create(
                    new DepthStencilStateDesc().setDepthEnabled(true).setDepthFunc(ComparisonFunc.Always).setDepthWriteMask(true),
                ),
            );
        }
        this.mDepthTargetPass.getRootVar()["gNdcDepth"] = ndcDepth;
        this.mDepthTargetFbo.attachDepthStencilTarget(depth);
        this.mDepthTargetPass.execute(context, this.mDepthTargetFbo);
    }

    /** The resolve kernel of the current source; VBuffer kernels also depend on the scene defines. */
    private resolveKernel(scene: Scene): ComputePass {
        const defines = this.mSource === DepthWriteSource.VBuffer ? scene.getSceneDefines() : new DefineList();
        defines.add("DEPTH_WRITE_SOURCE", this.mSource);
        const key = defines.key();
        if (!this.mResolvePass || this.mResolveKey !== key) {
            this.mResolvePass = ComputePass.create(this.device, { path: kResolveShader, defines });
            this.mResolveKey = key;
        }
        return this.mResolvePass;
    }

    private ndcScratch(context: RenderContext, width: number, height: number): Texture {
        const current = this.mNdcScratch;
        if (current && current.width === width && current.height === height) return current;
        if (current) {
            // Recorded commands may still reference the texture; submit before destroying it.
            context.submit();
            current.destroy();
        }
        this.mNdcScratch = this.device.createTexture2D(
            width,
            height,
            kFloatDepthFormat,
            1,
            1,
            undefined,
            ResourceBindFlags.ShaderResource | ResourceBindFlags.UnorderedAccess,
        );
        return this.mNdcScratch;
    }
}

/** Binds the source texture (and the scene for VBuffer) to the resolve kernel. */
function bindSourceInput(root: ShaderVar, scene: Scene, source: DepthWriteSource, input: Texture): void {
    switch (source) {
        case DepthWriteSource.LinearViewDepth:
            root["gViewDepth"] = input;
            break;
        case DepthWriteSource.NdcDepth:
            root["gNdcDepth"] = input;
            break;
        case DepthWriteSource.VBuffer:
            scene.bindShaderData(root);
            root["gVBuffer"] = input;
            break;
    }
}

/** Fills every output with the background values (no scene, so no camera to project with). */
function clearToBackground(context: RenderContext, depth: Texture, depthLinear: Texture, depthNdc: Texture | undefined): void {
    context.clearTexture(depth, [kBackgroundNdcDepth, 0, 0, 0]);
    context.clearTexture(depthLinear, [kBackgroundViewDepth, 0, 0, 0]);
    if (depthNdc) context.clearTexture(depthNdc, [kBackgroundNdcDepth, 0, 0, 0]);
}

/** Every input and output must match the depth target: both steps address them by the same pixel. */
function validateSizes(depth: Texture, textures: readonly Texture[]): void {
    for (const texture of textures) {
        if (texture.width !== depth.width || texture.height !== depth.height) {
            throw new Error(
                `${kPassName}: a texture is ${texture.width}x${texture.height} but the depth output is ${depth.width}x${depth.height}`,
            );
        }
    }
}

registerRenderPass(kPassName, (device, properties) => new DepthWrite(device, properties), {
    desc: "Raster-compatible depth buffer plus view and NDC depth textures from view depth, NDC depth or a V-buffer",
});
