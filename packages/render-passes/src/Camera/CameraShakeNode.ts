/**
 * Graph-controlled event camera shake node (`CameraShake`, A418 / D146).
 *
 * Wraps `@web-falcor/falcor`'s `CameraShake`: consumes an optional `clock` input (reading
 * `presentationTime` so camera shake keeps moving during hit-stop holds) and optional `inCameraState`
 * (layering shake on top of an upstream `CameraEdit` or `DollyZoom` pose), and emits `cameraState`
 * for downstream geometry/shading passes.
 */
import {
    CameraShake, FieldFlags, Properties, RenderData, RenderPass, RenderPassReflection,
    ResourceBindFlags, ResourceFormat, readFrameClockState, registerRenderPass,
    type CameraShakeAxes, type CameraShakeEvent, type CameraShakePose, type Device,
    type PropertyValue, type RenderContext, type Scene,
} from "@web-falcor/falcor";
import { PropertyReader } from "../Utils/PropertyReader.js";

const kPassName = "CameraShake";
const kMaxTime = 1e7;
const kUint32Max = 0xffffffff;
const kAxisKeys = new Set(["right", "up", "forward", "yaw", "pitch", "roll"]);
const kEventKeys = new Set(["time", "strength", "decaySeconds", "frequency", "axisWeights"]);

interface CameraShakeNodeParams {
    enabled: boolean;
    time: number;
    seed: number;
    focalLengthKick: number;
    maxima?: Partial<CameraShakeAxes>;
    events: CameraShakeEvent[];
}

const kDefaults: CameraShakeNodeParams = {
    enabled: true,
    time: 0,
    seed: 0,
    focalLengthKick: 0,
    events: [],
};

function parsePartialAxes(value: unknown, label: string): Partial<CameraShakeAxes> {
    if (value === null || typeof value !== "object" || Array.isArray(value)) {
        throw new Error(`${label} must be an object`);
    }
    const obj = value as Record<string, unknown>;
    const out: Record<string, number> = {};
    for (const [k, v] of Object.entries(obj)) {
        if (!kAxisKeys.has(k)) throw new Error(`${label} has unknown axis '${k}'`);
        if (typeof v !== "number" || !Number.isFinite(v)) throw new Error(`${label}.${k} must be a finite number`);
        out[k] = v;
    }
    return out as Partial<CameraShakeAxes>;
}

function parseShakeEvents(value: unknown): CameraShakeEvent[] {
    if (!Array.isArray(value)) throw new Error("expected an array of CameraShakeEvent objects");
    return value.map((item, idx) => {
        if (item === null || typeof item !== "object" || Array.isArray(item)) {
            throw new Error(`events[${idx}] must be an object`);
        }
        const obj = item as Record<string, unknown>;
        for (const k of Object.keys(obj)) {
            if (!kEventKeys.has(k)) throw new Error(`events[${idx}] has unknown key '${k}'`);
        }
        const time = obj["time"];
        const strength = obj["strength"];
        if (typeof time !== "number" || !Number.isFinite(time)) throw new Error(`events[${idx}].time must be finite`);
        if (typeof strength !== "number" || !Number.isFinite(strength)) throw new Error(`events[${idx}].strength must be finite`);
        const decaySeconds = obj["decaySeconds"];
        if (decaySeconds !== undefined && (typeof decaySeconds !== "number" || !Number.isFinite(decaySeconds))) {
            throw new Error(`events[${idx}].decaySeconds must be finite`);
        }
        const frequency = obj["frequency"];
        if (frequency !== undefined && (typeof frequency !== "number" || !Number.isFinite(frequency))) {
            throw new Error(`events[${idx}].frequency must be finite`);
        }
        const axisWeights = obj["axisWeights"] !== undefined ? parsePartialAxes(obj["axisWeights"], `events[${idx}].axisWeights`) : undefined;
        return {
            time,
            strength,
            ...(decaySeconds !== undefined && { decaySeconds }),
            ...(frequency !== undefined && { frequency }),
            ...(axisWeights !== undefined && { axisWeights }),
        };
    });
}

export class CameraShakeNode extends RenderPass {
    private mScene: Scene | null = null;
    private mParams: CameraShakeNodeParams = { ...kDefaults, events: [] };
    private mShake!: CameraShake;

    constructor(device: Device, properties: Properties) {
        super(device);
        this.setProperties(properties);
    }

    override setScene(scene: Scene | null): void {
        this.mScene = scene;
    }

    override setProperties(properties: Properties): void {
        const reader = new PropertyReader(kPassName, properties);
        const cur = this.mParams;
        const enabled = reader.boolean("enabled", cur.enabled);
        const time = reader.number("time", cur.time, -kMaxTime, kMaxTime);
        const seed = reader.integer("seed", cur.seed, 0, kUint32Max);
        const focalLengthKick = reader.number("focalLengthKick", cur.focalLengthKick, 0, 0.25);
        const maxima = properties.has("maxima")
            ? reader.structured("maxima", cur.maxima ?? {}, (v) => parsePartialAxes(v, "maxima"))
            : cur.maxima;
        const events = reader.structured("events", cur.events, parseShakeEvents);
        reader.rejectUnknown();

        const shake = new CameraShake({ events, seed, focalLengthKick, ...(maxima ? { maxima } : {}) });
        this.mParams = { enabled, time, seed, focalLengthKick, ...(maxima ? { maxima } : {}), events };
        this.mShake = shake;
    }

    override getProperties(): Properties {
        const out: Record<string, PropertyValue> = {
            enabled: this.mParams.enabled,
            time: this.mParams.time,
            seed: this.mParams.seed,
            focalLengthKick: this.mParams.focalLengthKick,
            events: this.mParams.events.map((e) => ({ ...e })) as unknown as PropertyValue,
        };
        if (this.mParams.maxima) out["maxima"] = { ...this.mParams.maxima } as unknown as PropertyValue;
        return new Properties(out);
    }

    override reflect(): RenderPassReflection {
        const r = new RenderPassReflection();
        r.addInput("clock", "Optional FrameClock / HitStopClock / MultiClockShutter clock (uses presentationTime)")
            .bindFlags(ResourceBindFlags.ShaderResource)
            .flags(FieldFlags.Optional);
        r.addInput("inCameraState", "Optional upstream CameraEdit / DollyZoom ordering dependency")
            .bindFlags(ResourceBindFlags.ShaderResource)
            .flags(FieldFlags.Optional);
        r.addOutput("cameraState", "Shaken camera state ordering token")
            .format(ResourceFormat.RGBA8Unorm)
            .bindFlags(ResourceBindFlags.ShaderResource)
            .texture2D(1, 1);
        return r;
    }

    override execute(_ctx: RenderContext, renderData: RenderData): void {
        if (!this.mParams.enabled || !this.mScene) return;
        const clock = readFrameClockState(renderData, "clock", kPassName);
        const presentationTime = clock ? clock.presentationTime : this.mParams.time;
        this.mScene.markCameraEditApplied();
        const cam = this.mScene.camera;
        const basePose: CameraShakePose = {
            position: cam.getPosition().clone(),
            target: cam.getTarget().clone(),
            up: cam.getUpVector().clone(),
            focalLength: cam.getFocalLength(),
        };
        this.mShake.apply(cam, presentationTime, basePose);
        cam.commitEditedPose();
    }
}

registerRenderPass(kPassName, (d, p) => new CameraShakeNode(d, p), {
    desc: "Event-driven 6-DoF camera shake node layered on the presentation clock and chained via inCameraState -> cameraState.",
});
