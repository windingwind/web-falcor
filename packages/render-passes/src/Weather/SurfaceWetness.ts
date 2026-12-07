/**
 * SurfaceWetness (A405 / G71): primary-surface-only pre-lighting wet surface, puddle, and rain-ripple render-graph
 * node shared by PathTracer and DeferredLighting.
 *
 * Computes per-pixel wetness, puddle mask, porosity diffuse darkening, gloss roughness scaling, and
 * ripple-perturbed puddle normals directly from the primary V-buffer (and optional RainOcclusionMap / ray-traced sky
 * occlusion). Downstream PathTracer (primary hit only; secondary/bounced hits are unaffected) and DeferredLighting
 * consume `wetnessMap` and `wetNormal` BEFORE lighting so direct highlights, shadows, sky IBL, sharp/broad
 * reflections, and primary-surface PT bounces respond physically. Consumers verify V-buffer provenance via
 * `surfaceWetnessVBufferSources(renderData)` so `wetnessMap`/`wetNormal` must come from the same V-buffer.
 *
 * Identity: wetness == 0 and puddleCoverage == 0 output dry neutral values (diffuseScale=1, glossScale=1,
 * puddleRoughness=-1), leaving downstream PathTracer and DeferredLighting bitwise unchanged.
 */
import {
    ComputePass,
    FieldFlags,
    Properties,
    RenderData,
    RenderPass,
    RenderPassReflection,
    ResourceBindFlags,
    ResourceFormat,
    RuntimeError,
    readFrameClockState,
    registerRenderPass,
    type CompileData,
    type Device,
    type RenderContext,
    type Texture,
    type UIWidgets,
} from "@web-falcor/falcor";
import { getVBufferNormalPolicy } from "../GBuffer/GBufferNormalPolicy.js";
import { PropertyReader } from "../Utils/PropertyReader.js";
import { addRainOcclusionInputs, requireRainOcclusionResources, validateRainOcclusionInputs } from "./RainOcclusionMap.js";

/** Unit up vector and an orthonormal planar basis (t1, t2) for it (shared with snow/weather passes). */
export function planarBasis(upAxis: ArrayLike<number>): { up: number[]; t1: number[]; t2: number[] } {
    let up = [Number(upAxis[0]), Number(upAxis[1]), Number(upAxis[2])];
    const l = Math.hypot(up[0]!, up[1]!, up[2]!);
    up = l > 0 ? up.map((x) => x / l) : [0, 1, 0];
    const a = Math.abs(up[0]!) < 0.9 ? [1, 0, 0] : [0, 0, 1];
    const cross = (x: number[], y: number[]) => [x[1]! * y[2]! - x[2]! * y[1]!, x[2]! * y[0]! - x[0]! * y[2]!, x[0]! * y[1]! - x[1]! * y[0]!];
    let t2 = cross(up, a);
    const l2 = Math.hypot(t2[0]!, t2[1]!, t2[2]!);
    t2 = t2.map((x) => x / l2);
    const t1 = cross(t2, up);
    return { up, t1, t2 };
}

/** Per-execution provenance record for one SurfaceWetness output pair. */
export interface SurfaceWetnessProvenance {
    readonly producer: SurfaceWetness;
    readonly vbuffer: Texture;
    readonly wetnessMap: Texture;
    readonly wetNormal: Texture;
}

/** Per-execution dictionary key mapping SurfaceWetness output textures to their producer and primary V-buffer. */
export const kSurfaceWetnessProvenance = "WebFalcor.SurfaceWetness.provenance";

/** Returns the per-execution WeakMap (scoped to `renderData.executionDictionary`, reset every `RenderGraph.execute()`)
 *  tracking which SurfaceWetness producer and V-buffer generated each output texture in the current frame. */
export function surfaceWetnessProvenanceMap(renderData: RenderData): WeakMap<Texture, SurfaceWetnessProvenance> {
    let map = renderData.executionDictionary.get(kSurfaceWetnessProvenance) as WeakMap<Texture, SurfaceWetnessProvenance> | undefined;
    if (!map) {
        map = new WeakMap<Texture, SurfaceWetnessProvenance>();
        renderData.executionDictionary.set(kSurfaceWetnessProvenance, map);
    }
    return map;
}

/** Validates that `wetnessMap` and `wetNormal` were produced in the current graph execution by the same
 *  `SurfaceWetness` instance from the same primary `vbuffer` (rejecting missing, stale, swapped, or mismatched pairs). */
export function validateSurfaceWetnessProvenance(
    consumerName: string,
    renderData: RenderData,
    wetnessMap: Texture,
    wetNormal: Texture,
    vbuffer: Texture,
): void {
    const map = renderData.executionDictionary.get(kSurfaceWetnessProvenance) as WeakMap<Texture, SurfaceWetnessProvenance> | undefined;
    const provMap = map?.get(wetnessMap);
    const provNorm = map?.get(wetNormal);
    if (!provMap || !provNorm) {
        throw new RuntimeError(
            `${consumerName}: 'wetnessMap'/'wetNormal' lack current-execution SurfaceWetness provenance (stale or untracked textures are rejected).`,
        );
    }
    if (
        provMap.producer !== provNorm.producer ||
        provMap.wetnessMap !== wetnessMap ||
        provMap.wetNormal !== wetNormal ||
        provNorm.wetnessMap !== wetnessMap ||
        provNorm.wetNormal !== wetNormal
    ) {
        throw new RuntimeError(
            `${consumerName}: 'wetnessMap' and 'wetNormal' must come as a matching pair from the same SurfaceWetness producer.`,
        );
    }
    if (provMap.vbuffer !== vbuffer || provNorm.vbuffer !== vbuffer) {
        throw new RuntimeError(
            `${consumerName}: 'wetnessMap'/'wetNormal' were produced from a different V-buffer than 'vbuffer'.`,
        );
    }
}

const kShaderFile = "RenderPasses/Weather/SurfaceWetness.cs.slang";

const kDefaults = {
    wetness: 0.8,
    sideWetness: 0.3,
    darkening: 0.45,
    gloss: 0.6,
    puddleCoverage: 0.35,
    puddleEdge: 0.08,
    puddleScale: 0.35,
    puddleUpMin: 0.9,
    puddleRoughness: 0.02,
    rippleStrength: 1.0,
    rippleScale: 0.25,
    rippleRate: 1.5,
    time: 0,
    seed: 0,
    upAxis: [0, 1, 0] as [number, number, number],
    skyOcclusion: "None" as "None" | "RayTraced" | "OcclusionMap",
};
export type SurfaceWetnessParams = typeof kDefaults;

export class SurfaceWetness extends RenderPass {
    private p: SurfaceWetnessParams = { ...kDefaults, upAxis: [...kDefaults.upAxis] };
    private cp: ComputePass | null = null;
    private passKey = "";

    constructor(device: Device, props: Properties = new Properties()) {
        super(device);
        this.setProperties(props);
    }

    override setScene(scene: typeof this.scene): void {
        super.setScene(scene);
        this.cp = null;
        this.passKey = "";
    }

    /** Validates all properties atomically; invalid or unknown keys throw without mutating state. */
    override setProperties(props: Properties): void {
        const reader = new PropertyReader("SurfaceWetness", props);
        const wetness = reader.number("wetness", this.p.wetness, 0, 1);
        const sideWetness = reader.number("sideWetness", this.p.sideWetness, 0, 1);
        const darkening = reader.number("darkening", this.p.darkening, 0, 1);
        const gloss = reader.number("gloss", this.p.gloss, 0, 1);
        const puddleCoverage = reader.number("puddleCoverage", this.p.puddleCoverage, 0, 1);
        const puddleEdge = reader.number("puddleEdge", this.p.puddleEdge, 0, 1);
        const puddleScale = reader.number("puddleScale", this.p.puddleScale, 1e-4, 1e4);
        const puddleUpMin = reader.number("puddleUpMin", this.p.puddleUpMin, -1, 1);
        const puddleRoughness = reader.number("puddleRoughness", this.p.puddleRoughness, 0, 1);
        const rippleStrength = reader.number("rippleStrength", this.p.rippleStrength, 0, 16);
        const rippleScale = reader.number("rippleScale", this.p.rippleScale, 1e-4, 1e4);
        const rippleRate = reader.number("rippleRate", this.p.rippleRate, -1e4, 1e4);
        const time = reader.number("time", this.p.time, -1e9, 1e9);
        const seed = reader.integer("seed", this.p.seed, 0, 0xffffffff);
        const upAxis = reader.vector3("upAxis", this.p.upAxis, -1e6, 1e6);
        const skyOcclusion = reader.structured<"None" | "RayTraced" | "OcclusionMap">("skyOcclusion", this.p.skyOcclusion, (v) => {
            if (v !== "None" && v !== "RayTraced" && v !== "OcclusionMap") {
                throw new Error(`must be "None", "RayTraced" or "OcclusionMap", got ${JSON.stringify(v)}`);
            }
            return v;
        });
        reader.rejectUnknown();

        const skyChanged = skyOcclusion !== this.p.skyOcclusion;
        this.p = {
            wetness, sideWetness, darkening, gloss, puddleCoverage, puddleEdge, puddleScale, puddleUpMin,
            puddleRoughness, rippleStrength, rippleScale, rippleRate, time, seed,
            upAxis: [upAxis[0]!, upAxis[1]!, upAxis[2]!],
            skyOcclusion,
        };
        if (skyChanged) {
            this.cp = null;
            this.passKey = "";
        }
    }

    override getProperties(): Properties {
        return new Properties({ ...this.p, upAxis: [...this.p.upAxis] });
    }

    /** Update animated ripple time without rebuilding the graph. */
    setTime(time: number): void {
        if (!Number.isFinite(time)) throw new Error("SurfaceWetness: time must be finite.");
        this.p.time = time;
    }

    override renderUI(ui: UIWidgets): void {
        ui.slider("Wetness", this.p.wetness, 0, 1, 0.01, (v) => (this.p.wetness = v));
        ui.slider("Darkening", this.p.darkening, 0, 1, 0.01, (v) => (this.p.darkening = v));
        ui.slider("Gloss", this.p.gloss, 0, 1, 0.01, (v) => (this.p.gloss = v));
        ui.slider("Puddle coverage", this.p.puddleCoverage, 0, 1, 0.01, (v) => (this.p.puddleCoverage = v));
        ui.slider("Ripple strength", this.p.rippleStrength, 0, 4, 0.01, (v) => (this.p.rippleStrength = v));
        ui.slider("Time", this.p.time, 0, 60, 0.01, (v) => (this.p.time = v));
    }

    override compile(_ctx: RenderContext, compileData: CompileData): void {
        validateRainOcclusionInputs("SurfaceWetness", this.p.skyOcclusion === "OcclusionMap", compileData);
    }

    override reflect(compileData: CompileData): RenderPassReflection {
        const r = new RenderPassReflection();
        const [w, h] = compileData.defaultTexDims;
        r.addInput("vbuffer", "Packed primary hit information (V-buffer)").bindFlags(ResourceBindFlags.ShaderResource);
        r.addInput("viewW", "Optional view direction (world)").bindFlags(ResourceBindFlags.ShaderResource).flags(FieldFlags.Optional);
        r.addInput("clock", "Optional FrameClock / HitStopClock / MultiClockShutter state").bindFlags(ResourceBindFlags.ShaderResource).flags(FieldFlags.Optional);
        addRainOcclusionInputs(r);
        r.addOutput("wetnessMap", "Pre-lighting wetness (r=wet, g=puddle, b=diffuseScale, a=glossScale)")
            .texture2D(w, h)
            .format(ResourceFormat.RGBA32Float)
            .bindFlags(ResourceBindFlags.UnorderedAccess | ResourceBindFlags.ShaderResource);
        r.addOutput("wetNormal", "Pre-lighting wet world normal (xyz) and puddleRoughness (w; <0 when dry)")
            .texture2D(w, h)
            .format(ResourceFormat.RGBA32Float)
            .bindFlags(ResourceBindFlags.UnorderedAccess | ResourceBindFlags.ShaderResource);
        return r;
    }

    override execute(ctx: RenderContext, renderData: RenderData): void {
        const wetnessMap = renderData.getTexture("wetnessMap");
        const wetNormal = renderData.getTexture("wetNormal");
        if (!wetnessMap || !wetNormal) return;
        const vbuffer = renderData.getTexture("vbuffer")!;
        const prov: SurfaceWetnessProvenance = { producer: this, vbuffer, wetnessMap, wetNormal };
        const provMap = surfaceWetnessProvenanceMap(renderData);
        provMap.set(wetnessMap, prov);
        provMap.set(wetNormal, prov);
        const scene = this.scene;
        if (!scene || scene.worldBounds === null) {
            ctx.clearTexture(wetnessMap, [0, 0, 1, 1]);
            ctx.clearTexture(wetNormal, [0, 0, 0, -1]);
            return;
        }

        const viewW = renderData.getTexture("viewW");
        const useOccMap = this.p.skyOcclusion === "OcclusionMap";
        const occ = useOccMap ? requireRainOcclusionResources("SurfaceWetness", renderData) : null;

        const defines = scene.getSceneDefines().addAll({
            ADJUST_VBUFFER_SHADING_NORMALS: getVBufferNormalPolicy(renderData, vbuffer) ? 1 : 0,
            WET_SKY_OCCLUSION: this.p.skyOcclusion === "RayTraced" ? 1 : 0,
            ...(this.p.skyOcclusion === "RayTraced" ? { VIS_MODE: 2 } : {}),
            RAIN_USE_OCCLUSION_MAP: useOccMap ? 1 : 0,
            is_valid_gViewW: viewW ? 1 : 0,
        });
        const key = defines.key();
        if (!this.cp || key !== this.passKey) {
            this.cp = ComputePass.create(this.device, { path: kShaderFile, defines });
            this.passKey = key;
        }

        const time = readFrameClockState(renderData, "clock", "SurfaceWetness")?.presentationTime ?? this.p.time;
        const { up, t1, t2 } = planarBasis(this.p.upAxis);
        const root = this.cp.getRootVar();
        scene.bindShaderData(root);
        const cb = root["CB"];
        cb["gFrameDim"] = [wetnessMap.width, wetnessMap.height];
        cb["gSeed"] = this.p.seed >>> 0;
        cb["gTime"] = time;
        cb["gUp"] = up;
        cb["gWetness"] = this.p.wetness;
        cb["gT1"] = t1;
        cb["gSideWetness"] = this.p.sideWetness;
        cb["gT2"] = t2;
        cb["gDarkening"] = this.p.darkening;
        cb["gGloss"] = this.p.gloss;
        cb["gPuddleCoverage"] = this.p.puddleCoverage;
        cb["gPuddleEdge"] = this.p.puddleEdge;
        cb["gPuddleScale"] = this.p.puddleScale;
        cb["gPuddleUpMin"] = this.p.puddleUpMin;
        cb["gPuddleRoughness"] = this.p.puddleRoughness;
        cb["gRippleStrength"] = this.p.rippleStrength;
        cb["gRippleScale"] = this.p.rippleScale;
        cb["gRippleRate"] = this.p.rippleRate;
        root["gVBuffer"] = vbuffer;
        if (viewW) root["gViewW"] = viewW;
        if (occ) {
            root["gRainOcclusionDepth"] = occ.depth;
            root["gRainOcclusionMatrix"] = occ.matrix;
        }
        root["gWetnessMap"] = wetnessMap;
        root["gWetNormal"] = wetNormal;
        this.cp.execute(ctx, wetnessMap.width, wetnessMap.height);
    }
}

registerRenderPass("SurfaceWetness", (device, props) => new SurfaceWetness(device, props));
