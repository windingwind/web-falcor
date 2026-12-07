/**
 * ShadowVisibility: unified Cycles-aligned per-pixel shadow visibility render-graph node covering ALL
 * active analytic lights with no light-count cap (A410 / G09).
 *
 * Outputs:
 *   - `shadowVisibility` (RawBuffer, StructuredBuffer<float>): exact float32 visibility per
 *     (light, sampleIndex) slot for every active analytic light, in warp-coalesced layout
 *     `slot * (W * H) + y * W + x`. Wire into `DeferredLighting.shadowVisibility` so DeferredLighting
 *     reads precomputed visibility for all lights with zero redundant shadow tracing and pixel-identical
 *     output vs unconnected DeferredLighting.
 *   - `visibility` (optional Texture2D RGBA32Float): single-light AOV (vis, NdotL, distance, valid) for
 *     `lightIndex` (modelled on Falcor VisibilityQuery; allocated only when connected or marked output).
 */
import {
    ComputePass,
    FieldFlags,
    FieldType,
    LightType,
    Properties,
    RenderData,
    RenderPass,
    RenderPassReflection,
    ResourceBindFlags,
    ResourceFormat,
    RuntimeError,
    effectiveLightType,
    isSoftSun,
    registerRenderPass,
    type Buffer,
    type CompileData,
    type Device,
    type RenderContext,
    type Scene,
    type UIWidgets,
} from "@web-falcor/falcor";
import { getVBufferNormalPolicy } from "../GBuffer/GBufferNormalPolicy.js";
import { PropertyReader } from "../Utils/PropertyReader.js";
import { getCascadedShadowMapSourceInfo, kCascadeDataBytes, kCascadeDataField } from "./CascadedShadowMap.js";
import { kDefaultVisibilityParams } from "./VisibilityService.js";

const kPassName = "ShadowVisibility";
const kShaderFile = "RenderPasses/RasterLighting/ShadowVisibility.cs.slang";
const kExecutionMetaKey = "__web_falcor_shadow_visibility_meta__";

export const kShadowVisibilityModes = ["None", "ShadowMap", "RayTraced"] as const;
export type ShadowVisibilityMode = (typeof kShadowVisibilityModes)[number];

export interface ShadowVisibilityMeta {
    readonly lightCount: number;
    readonly totalSlots: number;
    readonly areaLightGrid: number;
    readonly hasFiniteEmitters: boolean;
    readonly shadowMode: ShadowVisibilityMode;
    readonly csmLightIndex: number;
    readonly softSunEnabled: boolean;
    readonly width: number;
    readonly height: number;
}

/** Reads ShadowVisibility buffer provenance/layout metadata published by an upstream ShadowVisibility node. */
export function readShadowVisibilityMeta(renderData: RenderData, buffer: Buffer): ShadowVisibilityMeta | undefined {
    const table = renderData.executionDictionary.get(kExecutionMetaKey) as WeakMap<Buffer, ShadowVisibilityMeta> | undefined;
    return table?.get(buffer);
}

function writeShadowVisibilityMeta(renderData: RenderData, buffer: Buffer, meta: ShadowVisibilityMeta): void {
    let table = renderData.executionDictionary.get(kExecutionMetaKey) as WeakMap<Buffer, ShadowVisibilityMeta> | undefined;
    if (!table) {
        table = new WeakMap<Buffer, ShadowVisibilityMeta>();
        renderData.executionDictionary.set(kExecutionMetaKey, table);
    }
    table.set(buffer, Object.freeze({ ...meta }));
}

/** Computes exact per-pixel float slot count across ALL active analytic lights (matches ShadowVisibility.cs.slang, DeferredLighting.cs.slang, and A401 light-size rules). */
export function computeShadowVisibilitySlots(
    scene: Scene | null,
    mode: ShadowVisibilityMode,
    areaLightGrid: number,
    softSunEnabled?: boolean,
): { readonly totalSlots: number; readonly hasFiniteEmitters: boolean } {
    const lights = scene?.activeLights ?? [];
    const hasFiniteEmitters = lights.some((l) => effectiveLightType(l) >= LightType.Distant);
    if (lights.length === 0) return { totalSlots: 0, hasFiniteEmitters: false };
    const allowSoftSun = softSunEnabled ?? (mode === "RayTraced" || mode === "ShadowMap");
    const samplesPerFinite = areaLightGrid * areaLightGrid;
    let totalSlots = 0;
    for (const light of lights) {
        if (!hasFiniteEmitters) {
            totalSlots += 1;
            continue;
        }
        const isArea = effectiveLightType(light) >= LightType.Rect;
        const softSun = allowSoftSun && isSoftSun(light) && light.castShadow !== false;
        totalSlots += isArea || softSun ? samplesPerFinite : 1;
    }
    return { totalSlots, hasFiniteEmitters };
}

const kLightIndexMax = 1023;
const kDepthBiasMax = 10;
const kNormalBiasMax = 64;
const kPcfRadiusMax = 16;

export class ShadowVisibility extends RenderPass {
    private pass: ComputePass | null = null;
    private passKey = "";
    private shadowMode: ShadowVisibilityMode = "ShadowMap";
    private lightIndex = -1;
    private depthBias = kDefaultVisibilityParams.depthBias;
    private normalBias = kDefaultVisibilityParams.normalBias;
    private pcfRadius = kDefaultVisibilityParams.pcfRadius;
    private maxTransparentBounces = 8;
    private shadowTerminatorGeometryOffset = 0.1;
    private areaLightGrid = 2;

    constructor(device: Device, props: Properties) {
        super(device);
        this.setProperties(props);
    }

    override setProperties(props: Properties): void {
        const reader = new PropertyReader(kPassName, props);
        const shadowMode = reader.structured<ShadowVisibilityMode>("shadowMode", this.shadowMode, (v) => {
            if (typeof v !== "string" || !(kShadowVisibilityModes as readonly string[]).includes(v)) {
                throw new Error(`expected one of ${kShadowVisibilityModes.join(", ")}, got ${JSON.stringify(v)}`);
            }
            return v as ShadowVisibilityMode;
        });
        const lightIndex = reader.integer("lightIndex", this.lightIndex, -1, kLightIndexMax);
        const depthBias = reader.number("depthBias", this.depthBias, 0, kDepthBiasMax);
        const normalBias = reader.number("normalBias", this.normalBias, 0, kNormalBiasMax);
        const pcfRadius = reader.integer("pcfRadius", this.pcfRadius, 0, kPcfRadiusMax);
        const maxTransparentBounces = reader.integer("maxTransparentBounces", this.maxTransparentBounces, 1, 32);
        const shadowTerminatorGeometryOffset = reader.number("shadowTerminatorGeometryOffset", this.shadowTerminatorGeometryOffset, 0, 1);
        const areaLightGrid = reader.integer("areaLightGrid", this.areaLightGrid, 1, 8);
        reader.rejectUnknown();

        const layoutChanged = shadowMode !== this.shadowMode || areaLightGrid !== this.areaLightGrid;
        this.shadowMode = shadowMode;
        this.lightIndex = lightIndex;
        this.depthBias = depthBias;
        this.normalBias = normalBias;
        this.pcfRadius = pcfRadius;
        this.maxTransparentBounces = maxTransparentBounces;
        this.shadowTerminatorGeometryOffset = shadowTerminatorGeometryOffset;
        this.areaLightGrid = areaLightGrid;
        if (layoutChanged) this.requestRecompile();
    }

    override getProperties(): Properties {
        return new Properties({
            shadowMode: this.shadowMode,
            lightIndex: this.lightIndex,
            depthBias: this.depthBias,
            normalBias: this.normalBias,
            pcfRadius: this.pcfRadius,
            maxTransparentBounces: this.maxTransparentBounces,
            shadowTerminatorGeometryOffset: this.shadowTerminatorGeometryOffset,
            areaLightGrid: this.areaLightGrid,
        });
    }

    override renderUI(ui: UIWidgets): void {
        ui.dropdown("Shadow mode", [...kShadowVisibilityModes], this.shadowMode, (v) => {
            this.setProperties(new Properties({ shadowMode: v }));
        });
        ui.slider("Depth bias (world)", this.depthBias, 0, 0.1, 0.0005, (v) => (this.depthBias = v));
        ui.slider("Normal bias (texels)", this.normalBias, 0, 8, 0.1, (v) => (this.normalBias = v));
        ui.slider("PCF radius", this.pcfRadius, 0, 4, 1, (v) => (this.pcfRadius = Math.round(v)));
    }

    override reflect(compileData: CompileData): RenderPassReflection {
        const r = new RenderPassReflection();
        const [w, h] = compileData.defaultTexDims;
        r.addInput("vbuffer", "Packed hit information (V-buffer)").bindFlags(ResourceBindFlags.ShaderResource);
        r.addInput("viewW", "View direction (world)").bindFlags(ResourceBindFlags.ShaderResource).flags(FieldFlags.Optional);
        r.addInput("shadowMap", "CascadedShadowMap.shadowMap (ShadowMap mode)")
            .bindFlags(ResourceBindFlags.ShaderResource)
            .flags(FieldFlags.Optional);
        r.addInput(kCascadeDataField, "CascadedShadowMap.cascadeData (320 B structured buffer)")
            .rawBuffer(kCascadeDataBytes)
            .bindFlags(ResourceBindFlags.ShaderResource)
            .flags(FieldFlags.Optional);
        r.addInput("clipBuffer", "Optional per-instance clip buffer")
            .rawBuffer(0)
            .bindFlags(ResourceBindFlags.ShaderResource)
            .flags(FieldFlags.Optional);
        r.addInput("lightingState", "LightEdit / SceneLighting ordering dependency")
            .bindFlags(ResourceBindFlags.ShaderResource)
            .flags(FieldFlags.Optional);
        r.addInput("materialState", "MaterialEdit / ClayOverride ordering dependency")
            .bindFlags(ResourceBindFlags.ShaderResource)
            .flags(FieldFlags.Optional);
        r.addInput("cameraState", "CameraEdit ordering dependency")
            .bindFlags(ResourceBindFlags.ShaderResource)
            .flags(FieldFlags.Optional);
        r.addInput("deformState", "WorldBend / Sculpt ordering dependency")
            .bindFlags(ResourceBindFlags.ShaderResource)
            .flags(FieldFlags.Optional);
        r.addInput("sceneState", "ObjectEdit / KeyframeAnimation ordering dependency")
            .bindFlags(ResourceBindFlags.ShaderResource)
            .flags(FieldFlags.Optional);

        const { totalSlots } = computeShadowVisibilitySlots(this.scene, this.shadowMode, this.areaLightGrid);
        const bytes = Math.max(4, w * h * Math.max(1, totalSlots) * 4);
        const maxBuf = this.device?.gpuDevice?.limits?.maxStorageBufferBindingSize;
        if (typeof maxBuf === "number" && maxBuf > 0 && bytes > maxBuf) {
            throw new RuntimeError(
                `${kPassName}: visibility buffer (${bytes} B for ${w}x${h} x ${totalSlots} light slots) exceeds maxStorageBufferBindingSize (${maxBuf} B).`,
            );
        }
        r.addOutput("shadowVisibility", "Per-pixel float32 visibility for all active analytic lights (no light cap)")
            .rawBuffer(bytes)
            .bindFlags(ResourceBindFlags.UnorderedAccess | ResourceBindFlags.ShaderResource);
        r.addOutput("visibility", "Optional single-light AOV: x = visibility, y = N.L, z = distance, w = valid")
            .texture2D(w, h)
            .format(ResourceFormat.RGBA32Float)
            .bindFlags(ResourceBindFlags.UnorderedAccess | ResourceBindFlags.ShaderResource)
            .flags(FieldFlags.Optional);
        return r;
    }

    override compile(_ctx: RenderContext, compileData: CompileData): void {
        if (this.shadowMode !== "ShadowMap") return;
        const connMap = compileData.connectedResources?.getField("shadowMap");
        if (!connMap || connMap.type_ !== FieldType.Texture2D) {
            throw new RuntimeError(
                `${kPassName}: shadowMode 'ShadowMap' requires a connected Texture2D 'shadowMap' edge (from CascadedShadowMap); connect CSM.shadowMap and CSM.${kCascadeDataField}, or set shadowMode to 'RayTraced' or 'None'.`,
            );
        }
        const connCascade = compileData.connectedResources?.getField(kCascadeDataField);
        if (!connCascade || connCascade.type_ !== FieldType.RawBuffer || connCascade.width < kCascadeDataBytes) {
            throw new RuntimeError(
                `${kPassName}: shadowMode 'ShadowMap' requires a connected '${kCascadeDataField}' RawBuffer (>= ${kCascadeDataBytes} B from CascadedShadowMap).`,
            );
        }
    }

    override setScene(scene: typeof this.scene): void {
        super.setScene(scene);
        this.pass = null;
        this.passKey = "";
        this.requestRecompile();
    }

    override execute(ctx: RenderContext, renderData: RenderData): void {
        const outBuf = renderData.getBuffer("shadowVisibility")!;
        const outAov = renderData.getTexture("visibility");
        const [w, h] = renderData.defaultTexDims;

        if (!this.scene) {
            if (outAov) ctx.clearTexture(outAov, [1, 0, 0, 0]);
            writeShadowVisibilityMeta(renderData, outBuf, {
                lightCount: 0,
                totalSlots: 0,
                areaLightGrid: this.areaLightGrid,
                hasFiniteEmitters: false,
                shadowMode: this.shadowMode,
                csmLightIndex: -1,
                softSunEnabled: false,
                width: w,
                height: h,
            });
            return;
        }

        const scene = this.scene;
        const vbuffer = renderData.getTexture("vbuffer")!;
        const viewW = renderData.getTexture("viewW");
        const shadowMap = renderData.getTexture("shadowMap");
        const cascadeBuf = renderData.getBuffer(kCascadeDataField);
        const clipBuf = renderData.getBuffer("clipBuffer");

        if (this.shadowMode === "ShadowMap" && (!shadowMap || !cascadeBuf || cascadeBuf.size < kCascadeDataBytes)) {
            throw new RuntimeError(
                `${kPassName}: shadowMode 'ShadowMap' requires connected 'shadowMap' and '${kCascadeDataField}' (>= ${kCascadeDataBytes} B from CascadedShadowMap).`,
            );
        }

        const useShadowMap = this.shadowMode === "ShadowMap";
        const shadowModeInt = this.shadowMode === "RayTraced" ? 2 : useShadowMap ? 1 : 0;
        const csmInfo = useShadowMap ? getCascadedShadowMapSourceInfo(renderData, cascadeBuf!) : undefined;
        const csmLightIndex = useShadowMap && csmInfo?.active ? csmInfo.lightIndex : -1;

        // RT_LIGHT_VISIBILITY matches DeferredLighting: ShadowMap mode still traces non-CSM lights, soft suns (A401), and BLEND layers.
        const rtLightVis = shadowModeInt === 2 || (shadowModeInt === 1 && (scene.activeLights.length > 1 || csmLightIndex < 0 || scene.hasAlphaBlend() || scene.hasUnlit() || scene.activeLights.some((l) => isSoftSun(l))));
        const { totalSlots, hasFiniteEmitters } = computeShadowVisibilitySlots(scene, this.shadowMode, this.areaLightGrid, rtLightVis);
        const neededBytes = Math.max(4, w * h * Math.max(1, totalSlots) * 4);
        if (outBuf.size < neededBytes) {
            throw new RuntimeError(
                `${kPassName}: shadowVisibility buffer (${outBuf.size} B) is smaller than required ${neededBytes} B for ${scene.activeLights.length} lights (${totalSlots} slots); recompile the graph after adding lights.`,
            );
        }

        const defines = scene.getSceneDefines().addAll({
            SHADOW_MODE: shadowModeInt,
            RT_LIGHT_VISIBILITY: rtLightVis ? 1 : 0,
            SHADOW_TERMINATOR_GEOMETRY_OFFSET: this.shadowTerminatorGeometryOffset,
            HAS_FINITE_EMITTERS: hasFiniteEmitters ? 1 : 0,
            AREA_LIGHT_GRID: this.areaLightGrid,
            SHADOW_VIS_MAX_TRANSPARENT_BOUNCES: this.maxTransparentBounces,
            ADJUST_VBUFFER_SHADING_NORMALS: getVBufferNormalPolicy(renderData, vbuffer) ? 1 : 0,
            is_valid_gViewW: viewW ? 1 : 0,
            is_valid_gOutput: outAov ? 1 : 0,
            ...(clipBuf && { INSTANCE_CLIP: 1 }),
        });

        const key = defines.key();
        if (!this.pass || key !== this.passKey) {
            this.pass = ComputePass.create(this.device, { path: kShaderFile, defines });
            this.passKey = key;
        }

        const lights = scene.activeLights;
        const firstDirectional = lights.findIndex((l) => l.type === LightType.Directional || l.type === LightType.Distant);
        const aovLightIndex = this.lightIndex >= 0
            ? this.lightIndex
            : (csmLightIndex >= 0 ? csmLightIndex : firstDirectional);

        const root = this.pass.getRootVar();
        scene.bindShaderData(root);
        const cb = root["CB"]!;
        cb["gFrameDim"] = [w, h];
        cb["gLightIndex"] = aovLightIndex;
        cb["gDepthBias"] = this.depthBias;
        cb["gNormalBias"] = this.normalBias;
        cb["gPcfRadius"] = this.pcfRadius;
        const cam = scene.camera;
        const camPos = cam.getPosition(), camTgt = cam.getTarget();
        const fwd = [camTgt.x - camPos.x, camTgt.y - camPos.y, camTgt.z - camPos.z];
        const fwdLen = Math.hypot(fwd[0]!, fwd[1]!, fwd[2]!) || 1;
        cb["gCamForward"] = [fwd[0]! / fwdLen, fwd[1]! / fwdLen, fwd[2]! / fwdLen];
        cb["gMaxTransparentBounces"] = this.maxTransparentBounces;
        cb["gTotalSlots"] = totalSlots;

        root["gVBuffer"] = vbuffer;
        if (viewW) root["gViewW"] = viewW;
        if (useShadowMap) {
            root["gShadowMap"] = shadowMap!;
            root["gCascadeData"] = cascadeBuf!;
        }
        if (clipBuf) root["gInstanceClip"] = clipBuf;
        root["gShadowVisibilityOut"] = outBuf;
        if (outAov) root["gOutput"] = outAov;

        this.pass.execute(ctx, w, h);

        writeShadowVisibilityMeta(renderData, outBuf, {
            lightCount: lights.length,
            totalSlots,
            areaLightGrid: this.areaLightGrid,
            hasFiniteEmitters,
            shadowMode: this.shadowMode,
            csmLightIndex,
            softSunEnabled: rtLightVis,
            width: w,
            height: h,
        });
    }
}

registerRenderPass(kPassName, (device, props) => new ShadowVisibility(device, props), {
    desc: "Unified Cycles-aligned per-pixel shadow visibility pass covering all active analytic lights (no light-count cap).",
});
