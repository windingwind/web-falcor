/**
 * Graph-controlled KeyframeAnimation node (`KeyframeAnimation`, A429 / N6).
 *
 * Mirrors Blender/Cycles F-Curve transform tracks and Falcor's `Animation` (`KeyframeAnimation`):
 * authors explicit per-object TRS keyframe tracks (`Step`, `Linear`, `Hermite` interpolation;
 * `Constant`, `Linear`, `Cycle`, `Oscillate` pre/post-infinity; `Additive` or `Replace` mode)
 * evaluated from an explicit `clock` graph input (or fallback `time`/`previousTime` properties).
 *
 * Updates both `previousSourceTime` and `sourceTime` via `Scene.applyOwnedMeshTransforms` +
 * `Scene.animate()` so raster G-buffer, shadow maps, motion vectors, PathTracer BVH, and emissive
 * lights stay 100% consistent. Restored automatically at outermost `RenderGraph.execute()`.
 */
import {
    AnimationBehavior, FieldFlags, InterpolationMode, KeyframeAnimation as FalcorKeyframeAnimation,
    Properties, RenderData, RenderPass, RenderPassReflection, ResourceBindFlags, ResourceFormat,
    float3, float4x4, matrixFromQuat, matrixFromScaling, matrixFromTranslation, mulMat,
    normalizeQuat, quatFromEulerAngles, quatf, readFrameClockState, registerRenderPass,
    type CompileData, type Device, type PropertyValue, type RenderContext,
} from "@web-falcor/falcor";
import { PropertyReader } from "../Utils/PropertyReader.js";

const kPassName = "KeyframeAnimation";
const kMaxTime = 1e7;
const kDegToRad = Math.PI / 180;
const kModes = ["Additive", "Replace"] as const;
const kInterps = ["Step", "Linear", "Hermite"] as const;
const kBehaviors = ["Constant", "Linear", "Cycle", "Oscillate"] as const;

export type KeyframeTrackMode = (typeof kModes)[number];
export type KeyframeInterpMode = (typeof kInterps)[number];
export type KeyframeInfinityBehavior = (typeof kBehaviors)[number];

export interface KeyframeEntryDesc {
    readonly time: number;
    readonly translation?: readonly [number, number, number];
    readonly rotationEulerDeg?: readonly [number, number, number];
    readonly rotationQuat?: readonly [number, number, number, number];
    readonly scale?: readonly [number, number, number];
}

export interface KeyframeTrackDesc {
    readonly target: string;
    readonly mode: KeyframeTrackMode;
    readonly interpolation: KeyframeInterpMode;
    readonly preInfinity: KeyframeInfinityBehavior;
    readonly postInfinity: KeyframeInfinityBehavior;
    readonly keyframes: readonly KeyframeEntryDesc[];
}

interface KeyframeAnimationParams {
    enabled: boolean;
    time: number;
    previousTime?: number;
    tracks: KeyframeTrackDesc[];
}

function assertFiniteVec(v: unknown, len: number, label: string): number[] {
    if (!Array.isArray(v) || v.length !== len) throw new Error(`${label} must be a ${len}-element array`);
    const out: number[] = [];
    for (let i = 0; i < len; i++) {
        const n = v[i];
        if (typeof n !== "number" || !Number.isFinite(n)) throw new Error(`${label}[${i}] must be a finite number`);
        out.push(n);
    }
    return out;
}

function parseEnum<T extends string>(v: unknown, allowed: readonly T[], label: string): T {
    if (typeof v !== "string" || !(allowed as readonly string[]).includes(v)) {
        throw new Error(`${label} must be one of ${allowed.join(", ")}, got ${JSON.stringify(v)}`);
    }
    return v as T;
}

function parseKeyframe(raw: unknown, label: string): KeyframeEntryDesc {
    if (raw === null || typeof raw !== "object" || Array.isArray(raw)) {
        throw new Error(`${label} must be an object`);
    }
    const obj = raw as Record<string, unknown>;
    const allowedKeys = new Set(["time", "translation", "rotationEulerDeg", "rotationQuat", "scale"]);
    for (const k of Object.keys(obj)) {
        if (!allowedKeys.has(k)) throw new Error(`${label} has unknown key '${k}'`);
    }
    const time = obj["time"];
    if (typeof time !== "number" || !Number.isFinite(time) || Math.abs(time) > kMaxTime) {
        throw new Error(`${label}.time must be a finite number in [-${kMaxTime}, ${kMaxTime}]`);
    }
    if ("rotationEulerDeg" in obj && "rotationQuat" in obj) {
        throw new Error(`${label} cannot specify both 'rotationEulerDeg' and 'rotationQuat'`);
    }
    const translation = "translation" in obj
        ? (assertFiniteVec(obj["translation"], 3, `${label}.translation`) as [number, number, number])
        : undefined;
    const rotationEulerDeg = "rotationEulerDeg" in obj
        ? (assertFiniteVec(obj["rotationEulerDeg"], 3, `${label}.rotationEulerDeg`) as [number, number, number])
        : undefined;
    const rotationQuat = "rotationQuat" in obj
        ? (assertFiniteVec(obj["rotationQuat"], 4, `${label}.rotationQuat`) as [number, number, number, number])
        : undefined;
    const scale = "scale" in obj
        ? (assertFiniteVec(obj["scale"], 3, `${label}.scale`) as [number, number, number])
        : undefined;
    return {
        time,
        ...(translation !== undefined && { translation }),
        ...(rotationEulerDeg !== undefined && { rotationEulerDeg }),
        ...(rotationQuat !== undefined && { rotationQuat }),
        ...(scale !== undefined && { scale }),
    };
}

function parseTracks(raw: unknown): KeyframeTrackDesc[] {
    if (!Array.isArray(raw)) throw new Error("tracks must be an array");
    const allowedTrackKeys = new Set(["target", "mode", "interpolation", "preInfinity", "postInfinity", "keyframes"]);
    return raw.map((item, idx) => {
        const label = `tracks[${idx}]`;
        if (item === null || typeof item !== "object" || Array.isArray(item)) {
            throw new Error(`${label} must be an object`);
        }
        const obj = item as Record<string, unknown>;
        for (const k of Object.keys(obj)) {
            if (!allowedTrackKeys.has(k)) throw new Error(`${label} has unknown key '${k}'`);
        }
        const target = obj["target"];
        if (typeof target !== "string" || target.length === 0) {
            throw new Error(`${label}.target must be a non-empty string`);
        }
        const mode = "mode" in obj ? parseEnum(obj["mode"], kModes, `${label}.mode`) : "Additive";
        const interpolation = "interpolation" in obj ? parseEnum(obj["interpolation"], kInterps, `${label}.interpolation`) : "Linear";
        const preInfinity = "preInfinity" in obj ? parseEnum(obj["preInfinity"], kBehaviors, `${label}.preInfinity`) : "Constant";
        const postInfinity = "postInfinity" in obj ? parseEnum(obj["postInfinity"], kBehaviors, `${label}.postInfinity`) : "Constant";
        const keysRaw = obj["keyframes"];
        if (!Array.isArray(keysRaw) || keysRaw.length === 0) {
            throw new Error(`${label}.keyframes must be a non-empty array`);
        }
        const keyframes = keysRaw.map((k, ki) => parseKeyframe(k, `${label}.keyframes[${ki}]`));
        keyframes.sort((a, b) => a.time - b.time);
        return { target, mode, interpolation, preInfinity, postInfinity, keyframes };
    });
}

function toBehavior(b: KeyframeInfinityBehavior): AnimationBehavior {
    switch (b) {
        case "Constant": return AnimationBehavior.Constant;
        case "Linear": return AnimationBehavior.Linear;
        case "Cycle": return AnimationBehavior.Cycle;
        case "Oscillate": return AnimationBehavior.Oscillate;
    }
}

function keyframeQuat(k: KeyframeEntryDesc): quatf {
    if (k.rotationQuat) {
        return normalizeQuat(new quatf(k.rotationQuat[0], k.rotationQuat[1], k.rotationQuat[2], k.rotationQuat[3]));
    }
    if (k.rotationEulerDeg) {
        return quatFromEulerAngles(new float3(
            k.rotationEulerDeg[0] * kDegToRad,
            k.rotationEulerDeg[1] * kDegToRad,
            k.rotationEulerDeg[2] * kDegToRad,
        ));
    }
    return new quatf(0, 0, 0, 1);
}

/** Evaluates a validated track at `timeSec` and returns its local TRS matrix. */
export function evaluateKeyframeTrackMatrix(track: KeyframeTrackDesc, timeSec: number): float4x4 {
    const keys = track.keyframes;
    if (keys.length === 1) {
        const k = keys[0]!;
        const t = k.translation ? new float3(k.translation[0], k.translation[1], k.translation[2]) : new float3(0, 0, 0);
        const s = k.scale ? new float3(k.scale[0], k.scale[1], k.scale[2]) : new float3(1, 1, 1);
        const q = keyframeQuat(k);
        return mulMat(matrixFromTranslation(t), mulMat(matrixFromQuat(q), matrixFromScaling(s)));
    }
    if (track.interpolation === "Step") {
        const first = keys[0]!;
        const last = keys[keys.length - 1]!;
        let sampleT = timeSec;
        const span = last.time - first.time;
        if (span > 0) {
            if (sampleT < first.time && track.preInfinity === "Cycle") {
                sampleT = first.time + ((((sampleT - first.time) % span) + span) % span);
            } else if (sampleT > last.time && track.postInfinity === "Cycle") {
                sampleT = first.time + (((sampleT - first.time) % span) + span) % span;
            }
        }
        let chosen = first;
        for (const k of keys) {
            if (k.time <= sampleT) chosen = k;
            else break;
        }
        const t = chosen.translation ? new float3(chosen.translation[0], chosen.translation[1], chosen.translation[2]) : new float3(0, 0, 0);
        const s = chosen.scale ? new float3(chosen.scale[0], chosen.scale[1], chosen.scale[2]) : new float3(1, 1, 1);
        const q = keyframeQuat(chosen);
        return mulMat(matrixFromTranslation(t), mulMat(matrixFromQuat(q), matrixFromScaling(s)));
    }

    const duration = Math.max(0, keys[keys.length - 1]!.time - keys[0]!.time);
    const anim = new FalcorKeyframeAnimation(track.target, 0, duration);
    anim.interpolationMode = track.interpolation === "Hermite" ? InterpolationMode.Hermite : InterpolationMode.Linear;
    anim.preInfinityBehavior = toBehavior(track.preInfinity);
    anim.postInfinityBehavior = toBehavior(track.postInfinity);
    for (const k of keys) {
        anim.addKeyframe({
            time: k.time,
            translation: k.translation ? new float3(k.translation[0], k.translation[1], k.translation[2]) : new float3(0, 0, 0),
            scaling: k.scale ? new float3(k.scale[0], k.scale[1], k.scale[2]) : new float3(1, 1, 1),
            rotation: keyframeQuat(k),
        });
    }
    const sampled = anim.animate(timeSec);
    return mulMat(
        matrixFromTranslation(sampled.translation),
        mulMat(matrixFromQuat(normalizeQuat(sampled.rotation)), matrixFromScaling(sampled.scaling)),
    );
}

export class KeyframeAnimationNode extends RenderPass {
    private mParams: KeyframeAnimationParams = {
        enabled: true,
        time: 0,
        tracks: [],
    };

    constructor(device: Device, properties: Properties) {
        super(device);
        this.setProperties(properties);
    }

    override setProperties(properties: Properties): void {
        const reader = new PropertyReader(kPassName, properties);
        const cur = this.mParams;
        const enabled = reader.boolean("enabled", cur.enabled);
        const time = reader.number("time", cur.time, -kMaxTime, kMaxTime);
        const previousTime = properties.has("previousTime")
            ? reader.number("previousTime", cur.previousTime ?? time, -kMaxTime, kMaxTime)
            : cur.previousTime;
        const tracks = reader.structured("tracks", cur.tracks, parseTracks);
        reader.rejectUnknown();
        this.mParams = {
            enabled,
            time,
            ...(previousTime !== undefined && { previousTime }),
            tracks,
        };
    }

    override getProperties(): Properties {
        const out: Record<string, PropertyValue> = {
            enabled: this.mParams.enabled,
            time: this.mParams.time,
            tracks: this.mParams.tracks.map((tr) => ({
                target: tr.target,
                mode: tr.mode,
                interpolation: tr.interpolation,
                preInfinity: tr.preInfinity,
                postInfinity: tr.postInfinity,
                keyframes: tr.keyframes.map((k) => ({
                    time: k.time,
                    ...(k.translation !== undefined && { translation: [...k.translation] }),
                    ...(k.rotationEulerDeg !== undefined && { rotationEulerDeg: [...k.rotationEulerDeg] }),
                    ...(k.rotationQuat !== undefined && { rotationQuat: [...k.rotationQuat] }),
                    ...(k.scale !== undefined && { scale: [...k.scale] }),
                })),
            })) as unknown as PropertyValue,
        };
        if (this.mParams.previousTime !== undefined) out["previousTime"] = this.mParams.previousTime;
        return new Properties(out);
    }

    override reflect(_compileData: CompileData): RenderPassReflection {
        const r = new RenderPassReflection();
        r.addInput("clock", "Optional FrameClock / HitStopClock clock input (uses sourceTime & previousSourceTime)")
            .bindFlags(ResourceBindFlags.ShaderResource)
            .flags(FieldFlags.Optional);
        r.addInput("inState", "Optional upstream ObjectEdit / KeyframeAnimation state for deterministic chaining")
            .format(ResourceFormat.RGBA32Float)
            .flags(FieldFlags.Optional);
        r.addOutput("state", "KeyframeAnimation ordering token (animatedTrackCount, enabled, 0, 1)")
            .texture2D(1, 1)
            .format(ResourceFormat.RGBA32Float);
        return r;
    }

    override execute(context: RenderContext, data: RenderData): void {
        if (!this.scene) throw new Error(`${kPassName} requires a scene.`);
        const scene = this.scene;
        const chained = data.getTexture("inState") !== undefined;
        const p = this.mParams;

        let applied = 0;
        if (p.enabled && p.tracks.length > 0) {
            const clock = readFrameClockState(data, "clock", kPassName);
            const t = clock ? clock.sourceTime : p.time;
            const prevT = clock
                ? (clock.resetMotion ? clock.sourceTime : clock.previousSourceTime)
                : (p.previousTime ?? p.time);

            const prevMap = new Map<number, { readonly matrix: float4x4; readonly mode: KeyframeTrackMode }>();
            const currMap = new Map<number, { readonly matrix: float4x4; readonly mode: KeyframeTrackMode }>();
            for (const track of p.tracks) {
                const indices = scene.resolveMeshTargetIndices(track.target, kPassName);
                const prevMat = evaluateKeyframeTrackMatrix(track, prevT);
                const currMat = evaluateKeyframeTrackMatrix(track, t);
                for (const idx of indices) {
                    prevMap.set(idx, { matrix: prevMat, mode: track.mode });
                    currMap.set(idx, { matrix: currMat, mode: track.mode });
                }
                applied++;
            }

            // Pose previous frame then current frame so prevWorldMatrices & motion vectors are exact.
            scene.applyOwnedMeshTransforms(prevMap, chained);
            scene.animate(prevT);
            scene.applyOwnedMeshTransforms(currMap, chained);
            scene.animate(t);
        }

        const out = data.getTexture("state");
        if (out) context.clearTexture(out, [applied, p.enabled ? 1 : 0, 0, 1]);
    }
}

registerRenderPass(kPassName, (device, properties) => new KeyframeAnimationNode(device, properties), {
    desc: "Authored per-object TRS keyframe animation tracks (Step/Linear/Hermite) driven by an explicit clock edge.",
});
