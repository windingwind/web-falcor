/**
 * RainLayer: falling rain streaks rendered as a colour + depth layer for DepthComposite.
 *
 * `count` drops live in a cube of edge `box` centred on the camera. Drop i starts at a seed-derived point of the cube
 * and falls along -upAxis at `speed` (x (1 +- speedJitter/2)) plus `wind`; its position at `time` is wrapped into the
 * cube (modulo the edge), so the rain is world-anchored (parallax under camera motion) and a pure function of `time`,
 * the camera position and `seed`: the pass keeps no state. Set `time` per frame for clips.
 *
 * Each drop is drawn as a streak from its position back along its velocity over `exposure` seconds (motion blur of a
 * camera shutter), at most `maxLengthPx` pixels long, `width` pixels wide (anti-aliased), brighter at the head, faded
 * towards the cube faces (no popping when a drop wraps) and hidden per pixel behind the scene (`posW`). Contributions are
 * accumulated with integer atomics, so the result does not depend on thread order.
 *   color: rgb = colour x intensity x sum of weights, a = min(1, sum of weights), weight = opacity x coverage x taper;
 *          composite with DepthComposite (premultiplied; additive for a glowing look);
 *   depth: r = view depth of the nearest streak (DepthComposite's posW convention), 3.4e38 where none.
 *
 * Sky occlusion (`skyOcclusion`): "None" (default) draws every drop. "RayTraced" casts one visibility ray per drop from
 * its head along +upAxis (up to `skyOcclusionDistance`) through the scene's software BVH (shared visibility service,
 * Visibility.slangh); drops with geometry above them (under a roof, an awning or a tree) are not drawn, so interiors stay
 * dry. The rays are traced by a separate per-drop kernel before the splat; the splat program itself is the same in both
 * modes, so drops with open sky above them are drawn by identical code and exactly as with "None".
 *
 * Identity: count 0, opacity 0 (or intensity 0 and opacity 0) give an empty layer, which DepthComposite passes through
 * bit for bit.
 *
 * Inputs : posW? (occlusion)
 * Outputs: color, depth (RGBA32Float)
 */

import {
    Buffer,
    ComputePass,
    FieldFlags,
    FieldType,
    LightType,
    MemoryType,
    Properties,
    RenderData,
    RenderPass,
    RenderPassReflection,
    ResourceBindFlags,
    RuntimeError,
    float3,
    float4x4,
    length3,
    readFrameClockState,
    registerRenderPass,
    transformPoint,
    transformVector,
    type AnalyticLight,
    type CompileData,
    type Device,
    type RenderContext,
    type UIWidgets,
} from "@web-falcor/falcor";
import { kEnvIrradianceSHBytes } from "../RasterLighting/EnvPrefilterPass.js";
import { addColorOutput, addTexInput, dummyTexture, parseColour } from "../Stylize/StyleCommon.js";
import { PropertyReader, type Vector3 } from "../Utils/PropertyReader.js";
import { addRainOcclusionInputs, requireRainOcclusionResources, validateRainOcclusionInputs } from "../Weather/RainOcclusionMap.js";
import { parseColourProperty, type ColourValue } from "./LayerProperties.js";

const kShaderFile = "RenderPasses/Layers/RainLayer.cs.slang";
const kEntries = ["clearAccum", "skyVisibility", "splat", "resolve"] as const;
type Entry = (typeof kEntries)[number];

const kDefaults = {
    count: 30000,
    seed: 0,
    box: 16,
    speed: 8,
    speedJitter: 0.3,
    wind: [0, 0, 0] as number[],
    exposure: 0.02,
    width: 1,
    maxLengthPx: 48,
    colour: [0.75, 0.8, 0.9] as ColourValue,
    intensity: 1,
    opacity: 0.35,
    near: 0.2,
    time: 0,
    upAxis: [0, 1, 0] as number[],
    skyOcclusion: "None" as RainSkyOcclusion,
    skyOcclusionDistance: 1e30,
    lightingMode: "Unlit" as RainLightingMode,
    scatterAnisotropy: 0.72,
    ambientScale: 0.35,
    directScale: 1.0,
};
export const kRainSkyOcclusionModes = ["None", "RayTraced", "OcclusionMap"] as const;
export type RainSkyOcclusion = (typeof kRainSkyOcclusionModes)[number];
export const kRainLightingModes = ["Unlit", "Scene"] as const;
export type RainLightingMode = (typeof kRainLightingModes)[number];
export type RainLayerParams = typeof kDefaults;

const kMaxRainLights = 16;
const kRainLightStrideBytes = 64;

const kPassName = "RainLayer";
const kMaxCount = 1 << 20;
const kMaxSeed = 4294967295;
/** Generous finite bound for world-space, rate and intensity values. */
const kLimit = 1e6;
/** The shader clamps below these (the minimum box edge, line width, streak length and near distance): lower values are rejected. */
const kMinBox = 1e-3, kMinWidth = 0.1, kMinMaxLengthPx = 1, kMinNear = 1e-3, kMinSkyDistance = 1e-3;
/** execute() clamps speedJitter to [0, 1.9]; values outside are rejected instead. */
const kMaxSpeedJitter = 1.9;
const kMaxSkyDistance = 3e38;

function parseSkyOcclusion(value: unknown): RainSkyOcclusion {
    if (typeof value !== "string" || !(kRainSkyOcclusionModes as readonly string[]).includes(value)) {
        throw new Error(`expected one of ${kRainSkyOcclusionModes.join(", ")}, got ${JSON.stringify(value)}`);
    }
    return value as RainSkyOcclusion;
}

function parseLightingMode(value: unknown): RainLightingMode {
    if (typeof value !== "string" || !(kRainLightingModes as readonly string[]).includes(value)) {
        throw new Error(`expected one of ${kRainLightingModes.join(", ")}, got ${JSON.stringify(value)}`);
    }
    return value as RainLightingMode;
}

/** Packs up to kMaxRainLights active scene analytic lights into 4xfloat4 records matching RainLight in RainLayer.cs.slang. */
function packRainLights(lights: readonly AnalyticLight[]): { data: Float32Array; count: number } {
    const data = new Float32Array(kMaxRainLights * 16);
    let count = 0;
    for (const light of lights) {
        if (count >= kMaxRainLights) break;
        if (light.active === false) continue;
        const base = count * 16;
        const I = light.intensity;
        if (light.type === LightType.Directional || light.type === LightType.Distant) {
            const d = light.dirW ?? new float3(0, -1, 0);
            const len = Math.hypot(d.x, d.y, d.z) || 1;
            data[base + 3] = 1; // type = Directional/Distant
            data[base + 4] = d.x / len;
            data[base + 5] = d.y / len;
            data[base + 6] = d.z / len;
            data[base + 7] = -2;
            data[base + 8] = I.x;
            data[base + 9] = I.y;
            data[base + 10] = I.z;
            data[base + 11] = -2;
            count++;
        } else if (light.type === LightType.Point) {
            const p = light.posW ?? new float3(0, 0, 0);
            const d = light.dirW ?? new float3(0, -1, 0);
            const len = Math.hypot(d.x, d.y, d.z) || 1;
            const opening = light.openingAngle ?? Math.PI;
            const penumbra = light.penumbraAngle ?? 0;
            const isSpot = opening < Math.PI - 1e-4;
            data[base + 0] = p.x;
            data[base + 1] = p.y;
            data[base + 2] = p.z;
            data[base + 3] = 0; // type = Point/Spot
            data[base + 4] = d.x / len;
            data[base + 5] = d.y / len;
            data[base + 6] = d.z / len;
            data[base + 7] = isSpot ? Math.cos(opening) : -2;
            data[base + 8] = I.x;
            data[base + 9] = I.y;
            data[base + 10] = I.z;
            data[base + 11] = isSpot ? Math.cos(Math.max(0, opening - penumbra)) : -2;
            data[base + 12] = light.range ?? 0;
            data[base + 13] = light.spotFalloff ?? 0;
            count++;
        } else if (light.type === LightType.Rect || light.type === LightType.Disc || light.type === LightType.Sphere) {
            const m = light.transMat ?? float4x4.identity();
            const pos = transformPoint(m, new float3(0, 0, 0));
            const rx = length3(transformVector(m, new float3(1, 0, 0)));
            const ry = length3(transformVector(m, new float3(0, 1, 0)));
            const rz = length3(transformVector(m, new float3(0, 0, 1)));
            let area = 4 * rx * ry;
            if (light.type === LightType.Disc) area = Math.PI * rx * ry;
            else if (light.type === LightType.Sphere) {
                area = 4 * Math.PI * Math.pow(Math.pow(rx * ry, 1.6) + Math.pow(ry * rz, 1.6) + Math.pow(rx * rz, 1.6) / 3, 1 / 1.6);
            }
            const scale = area / Math.PI;
            data[base + 0] = pos.x;
            data[base + 1] = pos.y;
            data[base + 2] = pos.z;
            data[base + 3] = 2; // type = Area
            data[base + 7] = -2;
            data[base + 8] = I.x * scale;
            data[base + 9] = I.y * scale;
            data[base + 10] = I.z * scale;
            data[base + 11] = -2;
            data[base + 12] = light.range ?? 0;
            count++;
        }
    }
    return { data, count };
}

export class RainLayer extends RenderPass {
    private p: RainLayerParams = JSON.parse(JSON.stringify(kDefaults));
    private passes = new Map<Entry, ComputePass>();
    private skyKey = "";
    private splatKey = "";
    private accum: Buffer | null = null;
    private depthBits: Buffer | null = null;
    /** Per-drop sky visibility (RayTraced), or a one-element placeholder. */
    private dropVisible: Buffer | null = null;
    /** Packed active scene analytic lights for lightingMode === "Scene". */
    private lightBuf: Buffer | null = null;

    constructor(device: Device, props: Properties) {
        super(device);
        this.setProperties(props);
    }

    /** Reads and validates every property first; a throwing update leaves the previous state unchanged. */
    override setProperties(props: Properties): void {
        const reader = new PropertyReader(kPassName, props);
        const cur = this.p;
        const next: RainLayerParams = {
            // Intentional v1-compatible normalisation: a fractional count (e.g. bind_parameters supplying a float for an int param)
            // is rounded (10.4 -> 10), not rejected. Pinned by tests/property-fix-w2.test.ts.
            count: Math.round(reader.number("count", cur.count, 0, kMaxCount)),
            seed: reader.number("seed", cur.seed, 0, kMaxSeed),
            box: reader.number("box", cur.box, kMinBox, kLimit),
            speed: reader.number("speed", cur.speed, -kLimit, kLimit),
            speedJitter: reader.number("speedJitter", cur.speedJitter, 0, kMaxSpeedJitter),
            wind: reader.vector3("wind", cur.wind as Vector3, -kLimit, kLimit),
            exposure: reader.number("exposure", cur.exposure, 0, kLimit),
            width: reader.number("width", cur.width, kMinWidth, kLimit),
            maxLengthPx: reader.number("maxLengthPx", cur.maxLengthPx, kMinMaxLengthPx, kLimit),
            colour: reader.structured("colour", cur.colour, parseColourProperty),
            intensity: reader.number("intensity", cur.intensity, 0, kLimit),
            opacity: reader.number("opacity", cur.opacity, 0, kLimit),
            near: reader.number("near", cur.near, kMinNear, kLimit),
            time: reader.number("time", cur.time, -kLimit, kLimit),
            upAxis: reader.vector3("upAxis", cur.upAxis as Vector3, -kLimit, kLimit),
            skyOcclusion: reader.structured("skyOcclusion", cur.skyOcclusion, parseSkyOcclusion),
            skyOcclusionDistance: reader.number("skyOcclusionDistance", cur.skyOcclusionDistance, kMinSkyDistance, kMaxSkyDistance),
            lightingMode: reader.structured("lightingMode", cur.lightingMode, parseLightingMode),
            scatterAnisotropy: reader.number("scatterAnisotropy", cur.scatterAnisotropy, -0.95, 0.95),
            ambientScale: reader.number("ambientScale", cur.ambientScale, 0, 100),
            directScale: reader.number("directScale", cur.directScale, 0, 100),
        };
        reader.rejectUnknown();
        this.p = next;
    }

    override setScene(scene: typeof this.scene): void {
        super.setScene(scene);
        this.passes.delete("skyVisibility");
        this.skyKey = "";
    }

    override getProperties(): Properties {
        return new Properties(JSON.parse(JSON.stringify(this.p)));
    }

    /** Sample an explicit animation time without rebuilding the pass. */
    setTime(time: number): void {
        if (!Number.isFinite(time)) throw new Error("RainLayer time must be finite.");
        this.p.time = time;
    }

    override renderUI(ui: UIWidgets): void {
        ui.slider("Opacity", this.p.opacity, 0, 1, 0.01, (v) => (this.p.opacity = v));
        ui.slider("Intensity", this.p.intensity, 0, 10, 0.01, (v) => (this.p.intensity = v));
        ui.slider("Speed", this.p.speed, 0, 20, 0.1, (v) => (this.p.speed = v));
        ui.slider("Time", this.p.time, 0, 60, 0.01, (v) => (this.p.time = v));
        ui.dropdown("Sky occlusion", [...kRainSkyOcclusionModes], this.p.skyOcclusion, (v) => (this.p.skyOcclusion = v as RainSkyOcclusion));
    }

    override reflect(compileData: CompileData): RenderPassReflection {
        const r = new RenderPassReflection();
        const [w, h] = compileData.defaultTexDims;
        addTexInput(r, "posW", "Scene world position (occlusion)", true);
        addRainOcclusionInputs(r);
        r.addInput("envIrradianceSH", "EnvPrefilterPass.envIrradianceSH (144 B = 9 x float4 L2 SH coefficients)")
            .rawBuffer(kEnvIrradianceSHBytes)
            .bindFlags(ResourceBindFlags.ShaderResource)
            .flags(FieldFlags.Optional);
        r.addInput("lightingState", "LightEdit / SceneLighting ordering dependency")
            .bindFlags(ResourceBindFlags.ShaderResource)
            .flags(FieldFlags.Optional);
        r.addInput("clock", "Optional FrameClock / HitStopClock / MultiClockShutter state")
            .bindFlags(ResourceBindFlags.ShaderResource)
            .flags(FieldFlags.Optional);
        r.addInput("cameraState", "Optional CameraEdit / CameraShake / DollyZoom ordering dependency")
            .bindFlags(ResourceBindFlags.ShaderResource)
            .flags(FieldFlags.Optional);
        addColorOutput(r, "color", "Rain layer: streak radiance (rgb), coverage (a)", w, h);
        addColorOutput(r, "depth", "Nearest streak view depth (r)", w, h, true);
        return r;
    }

    override compile(_ctx: RenderContext, compileData: CompileData): void {
        validateRainOcclusionInputs(kPassName, this.p.skyOcclusion === "OcclusionMap", compileData);
        const connSH = compileData.connectedResources?.getField("envIrradianceSH");
        if (connSH) {
            if (connSH.type_ !== FieldType.RawBuffer || connSH.width < kEnvIrradianceSHBytes) {
                throw new RuntimeError(
                    `${kPassName}: input 'envIrradianceSH' must be a RawBuffer of at least ${kEnvIrradianceSHBytes} bytes, got ${FieldType[connSH.type_]} (${connSH.width} B).`,
                );
            }
        }
    }

    /** Sky occlusion mode active on this execute: "RayTraced" (BVH), "OcclusionMap" (top-down depth), or "None". */
    private activeSkyMode(rd: RenderData): RainSkyOcclusion {
        if (this.p.skyOcclusion === "RayTraced" && this.scene) return "RayTraced";
        if (this.p.skyOcclusion === "OcclusionMap") {
            requireRainOcclusionResources(kPassName, rd);
            return "OcclusionMap";
        }
        return "None";
    }

    private kernel(e: Entry, skyMode: RainSkyOcclusion, sceneLit: boolean, hasEnvSH: boolean): ComputePass {
        // Only skyVisibility performs occlusion: RayTraced uses BVH defines, OcclusionMap uses RAIN_USE_OCCLUSION_MAP.
        // Splat specializes on lightingMode / envIrradianceSH; default Unlit compiles with empty defines (unchanged).
        if (e === "skyVisibility") {
            const key = skyMode === "OcclusionMap"
                ? "OcclusionMap"
                : this.scene!.getSceneDefines().addAll({ RAIN_SKY_OCCLUSION: 1, VIS_MODE: 2 }).key();
            let k = this.passes.get(e);
            if (!k || key !== this.skyKey) {
                const defines = skyMode === "OcclusionMap"
                    ? { RAIN_USE_OCCLUSION_MAP: 1 }
                    : this.scene!.getSceneDefines().addAll({ RAIN_SKY_OCCLUSION: 1, VIS_MODE: 2 });
                this.passes.set(e, (k = ComputePass.create(this.device, { path: kShaderFile, csEntry: e, defines })));
                this.skyKey = key;
            }
            return k;
        }
        if (e === "splat") {
            const key = sceneLit ? `Scene:${hasEnvSH ? 1 : 0}` : "Unlit";
            let k = this.passes.get(e);
            if (!k || key !== this.splatKey) {
                const defines = sceneLit
                    ? { RAIN_SCENE_LIGHTING: 1, RAIN_HAS_SH: hasEnvSH ? 1 : 0 }
                    : undefined;
                this.passes.set(e, (k = ComputePass.create(this.device, { path: kShaderFile, csEntry: e, ...(defines ? { defines } : {}) })));
                this.splatKey = key;
            }
            return k;
        }
        let k = this.passes.get(e);
        if (!k) this.passes.set(e, (k = ComputePass.create(this.device, { path: kShaderFile, csEntry: e })));
        return k;
    }

    override execute(ctx: RenderContext, rd: RenderData): void {
        const color = rd.getTexture("color");
        if (!color) return;
        const W = color.width, H = color.height;
        const flags = ResourceBindFlags.ShaderResource | ResourceBindFlags.UnorderedAccess;
        if (!this.accum || this.accum.size !== W * H * 16) {
            this.accum = new Buffer(this.device, { size: W * H * 16, structSize: 4, bindFlags: flags, memoryType: MemoryType.DeviceLocal, name: "RainLayer::accum" });
            this.depthBits = new Buffer(this.device, { size: W * H * 4, structSize: 4, bindFlags: flags, memoryType: MemoryType.DeviceLocal, name: "RainLayer::depth" });
        }
        const posW = rd.getTexture("posW"), depthOut = rd.getTexture("depth");
        const envIrradianceSH = rd.getBuffer("envIrradianceSH");
        if (envIrradianceSH && envIrradianceSH.size < kEnvIrradianceSHBytes) {
            throw new RuntimeError(
                `${kPassName}: input 'envIrradianceSH' must be at least ${kEnvIrradianceSHBytes} bytes, got ${envIrradianceSH.size}.`,
            );
        }
        const time = readFrameClockState(rd, "clock", kPassName)?.presentationTime ?? Number(this.p.time);
        const sceneLit = this.p.lightingMode === "Scene";
        const hasEnvSH = sceneLit && envIrradianceSH !== undefined;
        let lightCount = 0;
        if (sceneLit) {
            if (!this.lightBuf) {
                this.lightBuf = new Buffer(this.device, {
                    size: kMaxRainLights * kRainLightStrideBytes,
                    structSize: kRainLightStrideBytes,
                    bindFlags: ResourceBindFlags.ShaderResource,
                    memoryType: MemoryType.DeviceLocal,
                    name: "RainLayer::lights",
                });
            }
            const packed = packRainLights(this.scene?.lights ?? []);
            lightCount = packed.count;
            this.lightBuf.setBlob(packed.data);
        }
        const cam = this.scene?.camera;
        const vp = cam?.getData().viewProjMatNoJitter;
        const rows = [0, 1, 2, 3].map((r) => (vp ? [vp.get(r, 0), vp.get(r, 1), vp.get(r, 2), vp.get(r, 3)] : [0, 0, 0, 0]));
        const pos = cam ? cam.getPosition() : { x: 0, y: 0, z: 0 };
        const tgt = cam ? cam.getTarget() : { x: 0, y: 0, z: -1 };
        const f = [tgt.x - pos.x, tgt.y - pos.y, tgt.z - pos.z];
        const fl = Math.hypot(f[0]!, f[1]!, f[2]!) || 1;
        const u = this.p.upAxis.map(Number);
        const ul = Math.hypot(u[0]!, u[1]!, u[2]!) || 1;
        const count = cam ? this.p.count : 0;
        const skyMode = this.activeSkyMode(rd);
        const sky = skyMode !== "None" && count > 0;
        const visSize = sky ? count * 4 : 4;
        if (!this.dropVisible || this.dropVisible.size !== visSize) {
            this.dropVisible = new Buffer(this.device, { size: visSize, structSize: 4, bindFlags: flags, memoryType: MemoryType.DeviceLocal, name: "RainLayer::dropVisible" });
        }
        const consts: Record<string, unknown> = {
            gFrameDim: [W, H], gCount: count, gSeed: Math.max(0, Math.round(this.p.seed)) >>> 0,
            gUp: u.map((x) => x / ul), gBox: Math.max(Number(this.p.box), 1e-3), gWind: this.p.wind.map(Number), gSpeed: Number(this.p.speed),
            gColour: parseColour(this.p.colour), gIntensity: Number(this.p.intensity), gCamPos: [pos.x, pos.y, pos.z], gTime: time,
            gCamFwd: [f[0]! / fl, f[1]! / fl, f[2]! / fl], gExposure: Math.max(Number(this.p.exposure), 0), gHalfWidth: Math.max(Number(this.p.width), 0.1) * 0.5,
            gOpacity: Math.max(Number(this.p.opacity), 0), gMaxLenPx: Math.max(Number(this.p.maxLengthPx), 1), gNear: Math.max(Number(this.p.near), 1e-3),
            gHasPosW: posW ? 1 : 0, gSpeedJitter: Math.min(Math.max(Number(this.p.speedJitter), 0), 1.9),
            gViewProj0: rows[0], gViewProj1: rows[1], gViewProj2: rows[2], gViewProj3: rows[3], gSkyOcc: sky ? 1 : 0,
        };
        const run = (e: Entry, x: number, y: number) => {
            const k = this.kernel(e, skyMode, sceneLit, hasEnvSH);
            const root = k.getRootVar();
            const cb = root["CB"]!;
            for (const [name, v] of Object.entries(consts)) cb[name] = v as never;
            root["gAccum"] = this.accum!;
            root["gDepthBits"] = this.depthBits!;
            root["gPosW"] = posW ?? dummyTexture(this.device);
            root["gColor"] = color;
            root["gDepth"] = depthOut ?? dummyTexture(this.device, "out:depth");
            if (e === "skyVisibility") {
                if (skyMode === "OcclusionMap") {
                    root["gRainOcclusionDepth"] = rd.getTexture("rainOcclusionDepth")!;
                    root["gRainOcclusionMatrix"] = rd.getBuffer("rainOcclusionMatrix")!;
                } else {
                    this.scene!.bindShaderData(root);
                    root["SkyCB"]!["gSkyDist"] = Math.max(Number(this.p.skyOcclusionDistance), 1e-3);
                }
                root["gDropVisibleOut"] = this.dropVisible!;
            } else {
                root["gDropVisible"] = this.dropVisible!;
                if (e === "splat" && sceneLit) {
                    const lcb = root["LightCB"]!;
                    lcb["gLightCount"] = lightCount;
                    lcb["gScatterG"] = Number(this.p.scatterAnisotropy);
                    lcb["gAmbientScale"] = Number(this.p.ambientScale);
                    lcb["gDirectScale"] = Number(this.p.directScale);
                    root["gLights"] = this.lightBuf!;
                    if (hasEnvSH) root["gEnvIrradianceSH"] = envIrradianceSH!;
                }
            }
            k.execute(ctx, x, y);
        };
        run("clearAccum", W, H);
        if (count > 0 && Number(this.p.opacity) > 0) {
            if (sky) run("skyVisibility", count, 1);
            run("splat", count, 1);
        }
        run("resolve", W, H);
    }
}

registerRenderPass("RainLayer", (device, props) => new RainLayer(device, props), {
    desc: "Falling rain streaks (camera-centred, world-anchored, time-driven) as a colour + depth layer for DepthComposite",
});
