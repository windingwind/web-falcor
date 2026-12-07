/**
 * RTXDI (ReSTIR DI) host mirroring Rendering/RTXDI/RTXDI.{h,cpp} plus the
 * rtxdi::Context parameter math from the SDK (rtxdi-sdk/src/RTXDI.cpp;
 * ReGIR stays Disabled like Falcor). Web divergences (documented):
 * localLightPdfTexture is R32Float (WGSL has no r16float storage format)
 * and the boiling filter is compiled out (see the RTXDI.slang override).
 */

import { Buffer } from "../../Core/API/Buffer.js";
import { ComputePass } from "../../Core/Pass/ComputePass.js";
import { Texture } from "../../Core/API/Texture.js";
import { ResourceBindFlags, ResourceType, MemoryType } from "../../Core/API/Types.js";
import { ResourceFormat } from "../../Core/API/Formats.js";
import type { Device } from "../../Core/API/Device.js";
import type { RenderContext } from "../../Core/API/RenderContext.js";
import type { ShaderVar } from "../../Core/Program/ParameterBlock.js";
import type { Scene } from "../../Scene/Scene.js";
import { RuntimeError } from "../../Core/Error.js";
import type { CameraData } from "../../Scene/Camera/Camera.js";
import { LightType, effectiveLightType } from "../../Scene/SceneData.js";
import { DefineList } from "../../Core/Program/DefineList.js";
import { PixelDebug } from "../../Utils/Debug/PixelDebug.js";

const kRTXDIShadersFile = "Rendering/RTXDI/RTXDISetup.cs.slang";
const kLightUpdaterShaderFile = "Rendering/RTXDI/LightUpdater.cs.slang";
const kEnvLightUpdaterShaderFile = "Rendering/RTXDI/EnvLightUpdater.cs.slang";

const kMaxReservoirs = 3; // Number of reservoirs allocated (last one holds per-frame candidates).
const kCandidateReservoirID = 2;
const kReservoirBlockSize = 16; // RTXDI_RESERVOIR_BLOCK_SIZE
const kNeighborOffsetCount = 8192;

// Packed struct strides (PackedTypes.slang / Reservoir.hlsli; all 4-byte fields).
const kPackedLightTileEntrySize = 8;
const kPackedPolymorphicLightSize = 32;

/**
 * Bytes of RTXDI::lightInfo: one 32-byte record per scene light (at least one), then two compact-light-info
 * records for each of the 2 x tileCount x tileSize presampled RIS elements. The whole buffer is bound as one
 * storage buffer, so it must fit the device's binding limit.
 */
export function rtxdiLightInfoBytes(totalLightCount: number, presampledTileCount: number, presampledTileSize: number): number {
    const risElements = Math.max(presampledTileCount * presampledTileSize * 2, 1);
    return (Math.max(totalLightCount, 1) + risElements * 2) * kPackedPolymorphicLightSize;
}
const kPackedSurfaceDataSize = 32;
const kPackedReservoirSize = 24;

/**
 * Layout of RTXDI::pool: surface data for two frames, then kMaxReservoirs reservoir arrays, all as uints. The pool is one
 * storage binding, so it must fit the device's binding limit (about 282 MB at 1080p, 1.1 GB at 4K).
 */
export function rtxdiPoolLayout(
    frameDim: readonly [number, number],
    limits: { maxBufferSize: number; maxStorageBufferBindingSize: number },
): { reservoirBlockRowPitch: number; reservoirArrayPitch: number; surfaceUints: number; reservoirUints: number; poolBytes: number } {
    const widthBlocks = Math.ceil(frameDim[0] / kReservoirBlockSize);
    const heightBlocks = Math.ceil(frameDim[1] / kReservoirBlockSize);
    const reservoirBlockRowPitch = widthBlocks * kReservoirBlockSize * kReservoirBlockSize;
    const reservoirArrayPitch = reservoirBlockRowPitch * heightBlocks;
    const surfaceUints = 2 * frameDim[0] * frameDim[1] * (kPackedSurfaceDataSize / 4);
    const reservoirUints = reservoirArrayPitch * kMaxReservoirs * (kPackedReservoirSize / 4);
    const poolBytes = (surfaceUints + reservoirUints) * 4;
    const maxBytes = Math.min(limits.maxBufferSize, limits.maxStorageBufferBindingSize);
    if (poolBytes > maxBytes) {
        throw new RuntimeError(
            `RTXDI: a ${frameDim[0]}x${frameDim[1]} frame needs ${poolBytes} bytes for the surface data and reservoir pool; this device binds at most ${maxBytes}. Lower the frame size.`,
        );
    }
    return { reservoirBlockRowPitch, reservoirArrayPitch, surfaceUints, reservoirUints, poolBytes };
}

export type RTXDIMode = "NoResampling" | "SpatialResampling" | "TemporalResampling" | "SpatiotemporalResampling";

/** Mirrors RTXDI::Options (defaults identical). */
export interface RTXDIOptions {
    mode: RTXDIMode;
    presampledTileCount: number;
    presampledTileSize: number;
    storeCompactLightInfo: boolean;
    localLightCandidateCount: number;
    infiniteLightCandidateCount: number;
    envLightCandidateCount: number;
    brdfCandidateCount: number;
    brdfCutoff: number;
    testCandidateVisibility: boolean;
    biasCorrection: number; // 0 Off, 1 Basic, 2 Pairwise, 3 RayTraced
    depthThreshold: number;
    normalThreshold: number;
    samplingRadius: number;
    spatialSampleCount: number;
    spatialIterations: number;
    maxHistoryLength: number;
    boilingFilterStrength: number;
    rayEpsilon: number;
    useEmissiveTextures: boolean;
    enableVisibilityShortcut: boolean;
    enablePermutationSampling: boolean;
}

export const kDefaultRTXDIOptions: RTXDIOptions = {
    mode: "SpatiotemporalResampling",
    presampledTileCount: 128,
    presampledTileSize: 1024,
    storeCompactLightInfo: true,
    localLightCandidateCount: 24,
    infiniteLightCandidateCount: 8,
    envLightCandidateCount: 8,
    brdfCandidateCount: 1,
    brdfCutoff: 0,
    testCandidateVisibility: true,
    biasCorrection: 1,
    depthThreshold: 0.1,
    normalThreshold: 0.5,
    samplingRadius: 30,
    spatialSampleCount: 1,
    spatialIterations: 5,
    maxHistoryLength: 20,
    boilingFilterStrength: 0,
    rayEpsilon: 1e-3,
    useEmissiveTextures: false,
    enableVisibilityShortcut: false,
    enablePermutationSampling: false,
};

/** RTXDI::BiasCorrection names (options serialize them by name). */
export const kRTXDIBiasCorrections = ["Off", "Basic", "Pairwise", "RayTraced"] as const;

/** Options from a property dict: native's defaults for missing keys, enum names converted. */
export function parseRTXDIOptions(raw: Record<string, unknown> | undefined): RTXDIOptions {
    const o = { ...kDefaultRTXDIOptions, ...(raw ?? {}) } as RTXDIOptions & { biasCorrection: number | string };
    if (typeof o.biasCorrection === "string") o.biasCorrection = Math.max(0, kRTXDIBiasCorrections.indexOf(o.biasCorrection as (typeof kRTXDIBiasCorrections)[number]));
    return o as RTXDIOptions;
}

/** RTXDI::Options as native serializes it (every field, in declaration order, enums by name). */
export function serializeRTXDIOptions(o: RTXDIOptions): Record<string, unknown> {
    const out: Record<string, unknown> = {};
    for (const k of Object.keys(kDefaultRTXDIOptions) as (keyof RTXDIOptions)[]) out[k] = k === "biasCorrection" ? kRTXDIBiasCorrections[o.biasCorrection] : o[k];
    return out;
}

/**
 * Sizes the two RIS buffers. Property validation reserves the minimum scene-light
 * region. Allocation checks the full size again once the scene light count is known.
 */
export function getRTXDITileLayout(
    { presampledTileCount, presampledTileSize }: Pick<RTXDIOptions, "presampledTileCount" | "presampledTileSize">,
    limits: Pick<GPUSupportedLimits, "maxBufferSize" | "maxStorageBufferBindingSize">,
    sceneLightCount = 0,
    limitName = "device",
): { lightTileBytes: number; lightInfoBytes: number } {
    // RIS stores one region apiece for local and environment lights.
    const risEntries = Math.max(presampledTileCount * presampledTileSize * 2, 1);
    const compactLightOffset = Math.max(sceneLightCount, 1);
    const layout = `RTXDIOptions presampledTileCount × presampledTileSize (${presampledTileCount} × ${presampledTileSize})`;
    if (compactLightOffset + risEntries - 1 > 0xffffffff) {
        throw new Error(`${layout} exceeds the 32-bit shader index range`);
    }

    const lightTileBytes = risEntries * kPackedLightTileEntrySize;
    const lightInfoBytes = rtxdiLightInfoBytes(sceneLightCount, presampledTileCount, presampledTileSize);
    const maxBytes = Math.min(limits.maxBufferSize, limits.maxStorageBufferBindingSize);
    if (lightInfoBytes > maxBytes) {
        const limit = limitName === "device" ? "this device" : limitName;
        throw new Error(`${layout} needs ${lightInfoBytes} bytes; ${limit} binds at most ${maxBytes}. Lower RTXDIOptions.presampledTileCount or presampledTileSize.`);
    }
    return { lightTileBytes, lightInfoBytes };
}

/** 32-bit Jenkins hash (rtxdi-sdk). */
function jenkinsHash(a: number): number {
    a = (a + 0x7ed55d16 + ((a << 12) >>> 0)) >>> 0;
    a = ((a ^ 0xc761c23c) ^ (a >>> 19)) >>> 0;
    a = (a + 0x165667b1 + ((a << 5) >>> 0)) >>> 0;
    a = ((a + 0xd3a2646c) ^ ((a << 9) >>> 0)) >>> 0;
    a = (a + 0xfd7046c5 + ((a << 3) >>> 0)) >>> 0;
    a = ((a ^ 0xb55a4f09) ^ (a >>> 16)) >>> 0;
    return a >>> 0;
}

/** Mirrors rtxdi::ComputePdfTextureSize. */
function computePdfTextureSize(maxItems: number): { width: number; height: number; mipLevels: number } {
    let width = Math.max(1, Math.ceil(Math.sqrt(maxItems)));
    width = Math.pow(2, Math.ceil(Math.log2(width)));
    let height = Math.max(1, Math.ceil(maxItems / width));
    height = Math.pow(2, Math.ceil(Math.log2(height)));
    const mipLevels = Math.max(1, Math.log2(Math.max(width, height)));
    return { width, height, mipLevels: Math.floor(mipLevels) };
}

/** Mirrors rtxdi::Context::FillNeighborOffsetBuffer, decoded to float (RG8Snorm -> StructuredBuffer<float2> on web). */
function fillNeighborOffsets(count: number): Float32Array {
    const out = new Float32Array(count * 2);
    const R = 250;
    const phi2 = 1.0 / 1.3247179572447;
    let num = 0;
    let u = 0.5;
    let v = 0.5;
    while (num < count * 2) {
        u += phi2;
        v += phi2 * phi2;
        if (u >= 1.0) u -= 1.0;
        if (v >= 1.0) v -= 1.0;
        const rSq = (u - 0.5) * (u - 0.5) + (v - 0.5) * (v - 0.5);
        if (rSq > 0.25) continue;
        // int8 quantization exactly like native, then snorm decode (v/127 clamped).
        const x = Math.trunc((u - 0.5) * R) << 24 >> 24;
        const y = Math.trunc((v - 0.5) * R) << 24 >> 24;
        out[num++] = Math.max(x / 127, -1);
        out[num++] = Math.max(y / 127, -1);
    }
    return out;
}

export class RTXDI {
    readonly options: RTXDIOptions;

    /** Mirrors mpPixelDebug (candidate generation + spatial resampling kernels; UI under "Debugging"). */
    readonly pixelDebug: PixelDebug;
    private pixelDebugCompiled = false;
    private frameDim: [number, number] = [0, 0];
    private frameIndex = 0;
    private currentSurfaceBufferIndex = 0;
    private lastFrameReservoirID = 1;
    private prevCameraData: CameraData | null = null;
    private contextValid = false;

    // Context-derived parameters (rtxdi::Context).
    private reservoirBlockRowPitch = 0;
    private reservoirArrayPitch = 0;

    // Light bookkeeping (mirrors RTXDI::mLights).
    private localAnalyticLightCount = 0;
    private infiniteAnalyticLightCount = 0;
    private emissiveLightCount = 0;
    private envLightPresent = false;
    private prevEmissiveLightCount = -1;
    private prevLocalAnalyticLightCount = -1;
    private needsLightUpdate = true;

    // Resources.
    private lightInfoBuffer: Buffer | null = null;
    private lightTileBuffer: Buffer | null = null;
    private compactLightOffset = 1;
    /** Surface data (2 frames) followed by the reservoirs, as uints: one storage binding (A250). */
    private poolBuffer: Buffer | null = null;
    private reservoirPoolOffset = 0;
    private neighborOffsetsTexture: Texture | null = null;
    private analyticLightIDBuffer: Buffer | null = null;
    private localLightPdfTexture: Texture | null = null;
    private envLightLuminanceTexture: Texture | null = null;
    private envLightPdfTexture: Texture | null = null;

    // Compute passes.
    private updateLightsPass: ComputePass | null = null;
    private updateEnvLightPass: ComputePass | null = null;
    private presampleLocalLightsPass: ComputePass | null = null;
    private presampleEnvLightPass: ComputePass | null = null;
    private generateCandidatesPass: ComputePass | null = null;
    private testCandidateVisibilityPass: ComputePass | null = null;
    private spatialResamplingPass: ComputePass | null = null;
    private temporalResamplingPass: ComputePass | null = null;
    private spatiotemporalResamplingPass: ComputePass | null = null;

    constructor(
        readonly device: Device,
        readonly scene: Scene,
        options: Partial<RTXDIOptions> = {},
    ) {
        this.options = parseRTXDIOptions(options as Record<string, unknown>);
        this.pixelDebug = new PixelDebug(device);
    }

    getDefines(): DefineList {
        return new DefineList().add("RTXDI_INSTALLED", 1);
    }

    beginFrame(ctx: RenderContext, frameDim: [number, number]): void {
        if (this.frameIndex === 0) this.prevCameraData = this.scene.camera.getData();
        if (frameDim[0] !== this.frameDim[0] || frameDim[1] !== this.frameDim[1]) {
            this.frameDim = [frameDim[0], frameDim[1]];
            this.contextValid = false;
        }
        // Toggling pixel debug changes the kernel defines (native: mpProgram->addDefines).
        if (this.pixelDebugCompiled !== this.pixelDebug.enabled) this.updateLightsPass = null;
        if (!this.updateLightsPass) this.loadShaders();
        if (!this.contextValid) this.prepareResources(ctx);
        this.pixelDebug.beginFrame(ctx, this.frameDim);
    }

    endFrame(_ctx: RenderContext): void {
        this.pixelDebug.endFrame();
        this.frameIndex++;
        this.currentSurfaceBufferIndex = 1 - this.currentSurfaceBufferIndex;
        this.prevCameraData = this.scene.camera.getData();
    }

    /** Emissive geometry moved (LightCollection rebuilt): re-run the light updater next frame. */
    notifyLightsChanged(): void {
        this.needsLightUpdate = true;
    }

    /** Mirrors RTXDI::update: light prep, presampling and resampling. */
    update(ctx: RenderContext, motionVectors: Texture): void {
        this.updateLights(ctx);
        this.updateEnvLight(ctx);
        this.presampleLights(ctx, motionVectors);

        let outputReservoirID: number;
        switch (this.options.mode) {
            case "NoResampling":
                this.dispatchScreen(ctx, this.generateCandidatesPass!, motionVectors, { gOutputReservoirID: kCandidateReservoirID });
                outputReservoirID = kCandidateReservoirID;
                break;
            case "SpatialResampling":
                this.dispatchScreen(ctx, this.generateCandidatesPass!, motionVectors, { gOutputReservoirID: kCandidateReservoirID });
                this.testCandidateVisibility(ctx, motionVectors);
                outputReservoirID = this.spatialResampling(ctx, motionVectors, kCandidateReservoirID);
                break;
            case "TemporalResampling":
                this.dispatchScreen(ctx, this.generateCandidatesPass!, motionVectors, { gOutputReservoirID: kCandidateReservoirID });
                this.testCandidateVisibility(ctx, motionVectors);
                outputReservoirID = 1 - this.lastFrameReservoirID;
                this.dispatchScreen(ctx, this.temporalResamplingPass!, motionVectors, {
                    gTemporalReservoirID: this.lastFrameReservoirID,
                    gInputReservoirID: kCandidateReservoirID,
                    gOutputReservoirID: outputReservoirID,
                });
                break;
            case "SpatiotemporalResampling":
                this.dispatchScreen(ctx, this.generateCandidatesPass!, motionVectors, { gOutputReservoirID: kCandidateReservoirID });
                this.testCandidateVisibility(ctx, motionVectors);
                outputReservoirID = 1 - this.lastFrameReservoirID;
                this.dispatchScreen(ctx, this.spatiotemporalResamplingPass!, motionVectors, {
                    gTemporalReservoirID: this.lastFrameReservoirID,
                    gInputReservoirID: kCandidateReservoirID,
                    gOutputReservoirID: outputReservoirID,
                });
                break;
        }
        this.lastFrameReservoirID = outputReservoirID;
    }

    /** Binds gRTXDI for external passes (PrepareSurfaceData/FinalShading). */
    setShaderData(rootVar: ShaderVar, motionVectors: Texture | null = null): void {
        this.bindShaderDataInternal(rootVar, motionVectors);
    }

    // ------------------------------------------------------------------ internals

    private get localLightCount(): number {
        return this.emissiveLightCount + this.localAnalyticLightCount;
    }
    private get infiniteLightCount(): number {
        return this.infiniteAnalyticLightCount;
    }
    private get totalLightCount(): number {
        return this.localLightCount + this.infiniteLightCount + (this.envLightPresent ? 1 : 0);
    }
    private get envLightIndex(): number {
        return this.localLightCount + this.infiniteLightCount;
    }

    private loadShaders(): void {
        this.pixelDebugCompiled = this.pixelDebug.enabled;
        const create = (path: string, entry: string) => {
            const defines = this.scene.getSceneDefines().addAll(this.getDefines());
            if (this.pixelDebugCompiled) defines.addAll(PixelDebug.getDefines());
            return ComputePass.create(this.device, { path, defines, csEntry: entry });
        };
        this.updateLightsPass = create(kLightUpdaterShaderFile, "main");
        this.updateEnvLightPass = create(kEnvLightUpdaterShaderFile, "main");
        this.presampleLocalLightsPass = create(kRTXDIShadersFile, "presampleLocalLights");
        this.presampleEnvLightPass = create(kRTXDIShadersFile, "presampleEnvLight");
        this.generateCandidatesPass = create(kRTXDIShadersFile, "generateCandidates");
        this.testCandidateVisibilityPass = create(kRTXDIShadersFile, "testCandidateVisibility");
        this.spatialResamplingPass = create(kRTXDIShadersFile, "spatialResampling");
        this.temporalResamplingPass = create(kRTXDIShadersFile, "temporalResampling");
        this.spatiotemporalResamplingPass = create(kRTXDIShadersFile, "spatiotemporalResampling");
    }

    /** Mirrors RTXDI::prepareResources + rtxdi::Context construction. */
    private prepareResources(ctx: RenderContext): void {
        // rtxdi::Context: reservoir pitches (checkerboard off).
        const pool = rtxdiPoolLayout(this.frameDim, this.device.gpuDevice.limits);
        this.reservoirBlockRowPitch = pool.reservoirBlockRowPitch;
        this.reservoirArrayPitch = pool.reservoirArrayPitch;

        const storage = ResourceBindFlags.ShaderResource | ResourceBindFlags.UnorderedAccess;
        const makeBuffer = (name: string, size: number, structSize: number) => {
            const buf = new Buffer(this.device, { size, structSize, bindFlags: storage, memoryType: MemoryType.DeviceLocal, name });
            return buf;
        };

        const { lightTileBytes } = getRTXDITileLayout(this.options, this.device.gpuDevice.limits);
        this.lightTileBuffer = makeBuffer("RTXDI::lightTile", lightTileBytes, kPackedLightTileEntrySize);
        // One uint pool instead of separate surfaceData/reservoirs buffers: TracePass with RTXDI +
        // emissive + analytic lights bound 17 storage buffers (cap 16). Layout mirrors RTXDI.slang's views.
        this.reservoirPoolOffset = pool.surfaceUints;
        this.poolBuffer = makeBuffer("RTXDI::pool", pool.poolBytes, 4);
        ctx.clearBuffer(this.poolBuffer);

        const offsets = fillNeighborOffsets(kNeighborOffsetCount);
        // 1-row texture instead of a buffer: the 17th storage buffer would
        // exceed the 16-per-stage cap in the PathTracer+RTXDI megakernels.
        this.neighborOffsetsTexture = new Texture(this.device, {
            type: ResourceType.Texture2D,
            width: kNeighborOffsetCount,
            height: 1,
            format: ResourceFormat.RG32Float,
            bindFlags: ResourceBindFlags.ShaderResource,
            name: "RTXDI::neighborOffsets",
        });
        this.neighborOffsetsTexture.setSubresourceBlob(0, 0, new Uint8Array(offsets.buffer));

        this.prevEmissiveLightCount = -1;
        this.prevLocalAnalyticLightCount = -1;
        this.needsLightUpdate = true;
        this.contextValid = true;
    }

    /** Mirrors RTXDI::updateLights (web: static scenes update once). Throws before changing any state when the lights do not fit. */
    private updateLights(ctx: RenderContext): void {
        // Categorize analytic lights (Point = local; Directional/Distant = infinite).
        const localIDs: number[] = [];
        const infiniteIDs: number[] = [];
        this.scene.activeLights.forEach((light, lightID) => {
            // A401: a point light with a radius is packed as a Sphere (a finite emitter, which RTXDI does not sample), and a
            // Directional light with an angle as Distant; the packed type decides.
            const type = effectiveLightType(light);
            if (type === LightType.Point) localIDs.push(lightID);
            else if (type === LightType.Directional || type === LightType.Distant) infiniteIDs.push(lightID);
        });
        const emissiveLightCount = this.scene.useEmissiveLights ? this.scene.emissiveActiveTriangleCount : 0;
        const envLightPresent = this.scene.useEnvLight;

        const assignCounts = () => {
            this.localAnalyticLightCount = localIDs.length;
            this.infiniteAnalyticLightCount = infiniteIDs.length;
            this.emissiveLightCount = emissiveLightCount;
            this.envLightPresent = envLightPresent;
        };
        if (!this.needsLightUpdate && this.prevEmissiveLightCount === emissiveLightCount && this.prevLocalAnalyticLightCount === localIDs.length) {
            assignCounts();
            return;
        }

        // One buffer holds the scene lights AND the compact-light-info region
        // for the presampled tiles (same 32-byte struct; 16-storage-buffer
        // budget — see the RTXDI.slang override). Checked before any state changes.
        const totalLightCount = emissiveLightCount + localIDs.length + infiniteIDs.length + (envLightPresent ? 1 : 0);
        let lightInfoBytes: number;
        try {
            ({ lightInfoBytes } = getRTXDITileLayout(this.options, this.device.gpuDevice.limits, totalLightCount));
        } catch (error) {
            throw new RuntimeError(`RTXDI: ${error instanceof Error ? error.message : String(error)}`);
        }

        assignCounts();

        const analyticIDs = new Uint32Array([...localIDs, ...infiniteIDs]);
        if (analyticIDs.length > 0) {
            this.analyticLightIDBuffer = new Buffer(this.device, {
                size: analyticIDs.byteLength,
                structSize: 4,
                bindFlags: ResourceBindFlags.ShaderResource | ResourceBindFlags.UnorderedAccess,
                memoryType: MemoryType.DeviceLocal,
                name: "RTXDI::analyticLightIDs",
            });
            this.analyticLightIDBuffer.setBlob(new Uint8Array(analyticIDs.buffer));
        }

        this.compactLightOffset = Math.max(totalLightCount, 1);
        this.lightInfoBuffer = new Buffer(this.device, {
            size: lightInfoBytes,
            structSize: kPackedPolymorphicLightSize,
            bindFlags: ResourceBindFlags.ShaderResource | ResourceBindFlags.UnorderedAccess,
            memoryType: MemoryType.DeviceLocal,
            name: "RTXDI::lightInfo",
        });

        // Local light PDF texture (web: R32Float — WGSL has no r16float storage).
        const pdfSize = computePdfTextureSize(Math.max(this.localLightCount, 1));
        this.localLightPdfTexture = new Texture(this.device, {
            type: ResourceType.Texture2D,
            width: pdfSize.width,
            height: pdfSize.height,
            mipLevels: pdfSize.mipLevels,
            format: ResourceFormat.R32Float,
            bindFlags: ResourceBindFlags.ShaderResource | ResourceBindFlags.UnorderedAccess | ResourceBindFlags.RenderTarget,
            name: "RTXDI::localLightPdf",
        });
        ctx.clearTexture(this.localLightPdfTexture);

        // Dispatch LightUpdater over all lights.
        const threadCountX = 8192;
        const threadCountY = Math.ceil(Math.max(this.totalLightCount, 1) / threadCountX);
        const root = this.updateLightsPass!.getRootVar();
        this.scene.bindShaderData(root);
        const v = root["gLightUpdater"] as ShaderVar;
        v["lightInfo"] = this.lightInfoBuffer;
        v["localLightPdf"] = this.localLightPdfTexture;
        if (this.analyticLightIDBuffer) v["analyticLightIDs"] = this.analyticLightIDBuffer;
        v["threadCount"] = [threadCountX, threadCountY];
        v["totalLightCount"] = this.totalLightCount;
        v["firstLocalAnalyticLight"] = this.emissiveLightCount;
        v["firstInfiniteAnalyticLight"] = this.emissiveLightCount + this.localAnalyticLightCount;
        v["envLightIndex"] = this.envLightIndex;
        v["updateEmissiveLights"] = 1;
        v["updateEmissiveLightsFlux"] = 1;
        v["updateAnalyticLights"] = 1;
        v["updateAnalyticLightsFlux"] = 1;
        this.updateLightsPass!.execute(ctx, threadCountX, threadCountY);

        this.generateMips(ctx, this.localLightPdfTexture);

        this.prevEmissiveLightCount = this.emissiveLightCount;
        this.prevLocalAnalyticLightCount = this.localAnalyticLightCount;
        this.needsLightUpdate = false;
    }

    /** Mirrors RTXDI::updateEnvLight. */
    private envLightValid = false;
    private updateEnvLight(ctx: RenderContext): void {
        if (!this.scene.useEnvLight || this.envLightValid) return;
        const envMap = this.scene.getEnvMap()!;
        const width = Math.pow(2, Math.ceil(Math.log2(envMap.texture.width)));
        const height = Math.pow(2, Math.ceil(Math.log2(envMap.texture.height)));

        this.envLightLuminanceTexture = new Texture(this.device, {
            type: ResourceType.Texture2D,
            width,
            height,
            format: ResourceFormat.R32Float,
            bindFlags: ResourceBindFlags.ShaderResource | ResourceBindFlags.UnorderedAccess | ResourceBindFlags.RenderTarget,
            name: "RTXDI::envLuminance",
        });
        this.envLightPdfTexture = new Texture(this.device, {
            type: ResourceType.Texture2D,
            width,
            height,
            mipLevels: Math.floor(Math.log2(Math.max(width, height))) + 1,
            format: ResourceFormat.R32Float,
            bindFlags: ResourceBindFlags.ShaderResource | ResourceBindFlags.UnorderedAccess | ResourceBindFlags.RenderTarget,
            name: "RTXDI::envPdf",
        });

        const root = this.updateEnvLightPass!.getRootVar();
        this.scene.bindShaderData(root);
        const v = root["gEnvLightUpdater"] as ShaderVar;
        v["envLightLuminance"] = this.envLightLuminanceTexture;
        v["envLightPdf"] = this.envLightPdfTexture;
        v["texDim"] = [width, height];
        this.updateEnvLightPass!.execute(ctx, width, height);

        this.generateMips(ctx, this.envLightPdfTexture);
        this.envLightValid = true;
    }

    private dummyLightInfo: Buffer | null = null;
    private dummyTexR32: Texture | null = null;

    /** 1-element stand-ins for bindings whose real resources don't exist yet. */
    private dummyLightInfoBuffer(): Buffer {
        if (!this.dummyLightInfo) {
            this.dummyLightInfo = new Buffer(this.device, {
                size: kPackedPolymorphicLightSize,
                structSize: kPackedPolymorphicLightSize,
                bindFlags: ResourceBindFlags.ShaderResource | ResourceBindFlags.UnorderedAccess,
                memoryType: MemoryType.DeviceLocal,
                name: "RTXDI::dummyLightInfo",
            });
        }
        return this.dummyLightInfo;
    }

    private dummyR32Tex(): Texture {
        if (!this.dummyTexR32) {
            this.dummyTexR32 = new Texture(this.device, {
                type: ResourceType.Texture2D,
                width: 1,
                height: 1,
                format: ResourceFormat.R32Float,
                bindFlags: ResourceBindFlags.ShaderResource | ResourceBindFlags.UnorderedAccess,
                name: "RTXDI::dummyR32",
            });
        }
        return this.dummyTexR32;
    }

    /** Downsample chain via blits (mirrors Texture::generateMips box filtering). */
    private generateMips(ctx: RenderContext, tex: Texture): void {
        for (let mip = 1; mip < tex.mipCount; mip++) {
            ctx.blit(tex, tex, "linear", mip - 1, mip);
        }
    }

    private presampleLights(ctx: RenderContext, motionVectors: Texture): void {
        {
            const root = this.presampleLocalLightsPass!.getRootVar();
            this.bindShaderDataInternal(root, motionVectors);
            this.presampleLocalLightsPass!.execute(ctx, this.options.presampledTileSize, this.options.presampledTileCount);
        }
        if (this.envLightPresent) {
            const root = this.presampleEnvLightPass!.getRootVar();
            this.bindShaderDataInternal(root, motionVectors);
            this.presampleEnvLightPass!.execute(ctx, this.options.presampledTileSize, this.options.presampledTileCount);
        }
    }

    private testCandidateVisibility(ctx: RenderContext, motionVectors: Texture): void {
        if (!this.options.testCandidateVisibility) return;
        this.dispatchScreen(ctx, this.testCandidateVisibilityPass!, motionVectors, { gOutputReservoirID: kCandidateReservoirID });
    }

    private spatialResampling(ctx: RenderContext, motionVectors: Texture, inputReservoirID: number): number {
        let inputID = inputReservoirID;
        let outputID = inputID !== 1 ? 1 : 0;
        for (let i = 0; i < this.options.spatialIterations; i++) {
            this.dispatchScreen(ctx, this.spatialResamplingPass!, motionVectors, { gInputReservoirID: inputID, gOutputReservoirID: outputID });
            [inputID, outputID] = [outputID, inputID];
        }
        return inputID;
    }

    private dispatchScreen(ctx: RenderContext, pass: ComputePass, motionVectors: Texture, cb: Record<string, number>): void {
        const root = pass.getRootVar();
        const cbVar = root["CB"] as ShaderVar;
        for (const [k, val] of Object.entries(cb)) (cbVar as Record<string, unknown>)[k] = val;
        this.bindShaderDataInternal(root, motionVectors);
        // Native prepares the debug resources on the candidate-generation and spatial-resampling programs.
        if (pass === this.generateCandidatesPass || pass === this.spatialResamplingPass) this.pixelDebug.prepareProgram(root, pass);
        pass.execute(ctx, this.frameDim[0], this.frameDim[1]);
    }

    /** Mirrors RTXDI::bindShaderDataInternal (params set member-wise; ReGIR zeroed). */
    private bindShaderDataInternal(rootVar: ShaderVar, motionVectors: Texture | null): void {
        this.scene.bindShaderData(rootVar);
        const v = rootVar["gRTXDI"] as ShaderVar;

        // RTXDI_ResamplingRuntimeParameters (FillRuntimeParameters; ReGIR disabled -> zeros).
        const p = v["params"] as ShaderVar;
        p["firstLocalLight"] = 0;
        p["numLocalLights"] = this.localLightCount;
        p["firstInfiniteLight"] = this.localLightCount;
        p["numInfiniteLights"] = this.infiniteLightCount;
        p["environmentLightPresent"] = this.envLightPresent ? 1 : 0;
        p["environmentLightIndex"] = this.envLightIndex;
        p["neighborOffsetMask"] = kNeighborOffsetCount - 1;
        p["tileSize"] = this.options.presampledTileSize;
        p["tileCount"] = this.options.presampledTileCount;
        p["enableLocalLightImportanceSampling"] = 1;
        p["reservoirBlockRowPitch"] = this.reservoirBlockRowPitch;
        p["reservoirArrayPitch"] = this.reservoirArrayPitch;
        p["environmentRisBufferOffset"] = this.options.presampledTileCount * this.options.presampledTileSize;
        p["environmentTileCount"] = this.options.presampledTileCount;
        p["environmentTileSize"] = this.options.presampledTileSize;
        p["uniformRandomNumber"] = jenkinsHash(this.frameIndex);
        p["activeCheckerboardField"] = 0;

        v["frameIndex"] = this.frameIndex;
        v["rayEpsilon"] = this.options.rayEpsilon;
        v["frameDim"] = this.frameDim;
        v["pixelCount"] = this.frameDim[0] * this.frameDim[1];
        v["storeCompactLightInfo"] = this.options.storeCompactLightInfo ? 1 : 0;
        v["useEmissiveTextures"] = this.options.useEmissiveTextures ? 1 : 0;
        v["currentSurfaceBufferIndex"] = this.currentSurfaceBufferIndex;
        v["prevSurfaceBufferIndex"] = 1 - this.currentSurfaceBufferIndex;

        v["localLightCandidateCount"] = this.options.localLightCandidateCount;
        v["infiniteLightCandidateCount"] = this.options.infiniteLightCandidateCount;
        v["envLightCandidateCount"] = this.options.envLightCandidateCount;
        v["brdfCandidateCount"] = this.options.brdfCandidateCount;

        v["maxHistoryLength"] = this.options.maxHistoryLength;
        v["biasCorrectionMode"] = this.options.biasCorrection;
        v["finalShadingReservoir"] = this.lastFrameReservoirID;

        v["spatialSampleCount"] = this.options.spatialSampleCount;
        v["disocclusionSampleCount"] = this.options.spatialSampleCount;
        v["samplingRadius"] = this.options.samplingRadius;
        v["depthThreshold"] = this.options.depthThreshold;
        v["normalThreshold"] = this.options.normalThreshold;
        v["boilingFilterStrength"] = this.options.boilingFilterStrength;
        v["enableVisibilityShortcut"] = this.options.enableVisibilityShortcut ? 1 : 0;
        v["enablePermutationSampling"] = this.options.enablePermutationSampling ? 1 : 0;

        const prev = this.prevCameraData ?? this.scene.camera.getData();
        v["prevCameraU"] = prev.cameraU.toArray();
        v["prevCameraV"] = prev.cameraV.toArray();
        v["prevCameraW"] = prev.cameraW.toArray();
        v["prevCameraJitter"] = [prev.jitterX, prev.jitterY];

        // Light buffers/PDF textures are created inside update() (updateLights /
        // updateEnvLight) and the env resources never exist without an env
        // light, but the gRTXDI bindings survive in every kernel's layout.
        // Native binds null views (kernels that dereference them are never
        // reached); WebGPU requires a resource per surviving binding, so nulls
        // fall back to 1-element dummies.
        v["lightInfo"] = this.lightInfoBuffer ?? this.dummyLightInfoBuffer();
        v["webfalcorCompactLightOffset"] = this.compactLightOffset;
        v["pool"] = this.poolBuffer!;
        v["webfalcorReservoirOffset"] = this.reservoirPoolOffset;
        v["risBuffer"] = this.lightTileBuffer!;
        (v["neighborOffsets"] as ShaderVar)["tex"] = this.neighborOffsetsTexture!;
        if (motionVectors) v["motionVectors"] = motionVectors;

        v["localLightPdfTexture"] = this.localLightPdfTexture ?? this.dummyR32Tex();
        v["envLightLuminanceTexture"] = this.envLightLuminanceTexture ?? this.dummyR32Tex();
        v["envLightPdfTexture"] = this.envLightPdfTexture ?? this.dummyR32Tex();
    }
}
