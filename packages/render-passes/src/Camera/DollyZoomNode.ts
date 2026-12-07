/**
 * Graph-controlled dolly zoom node (`DollyZoom`, A418 / D146).
 *
 * Wraps `@web-falcor/falcor`'s `DollyZoom`: scales focal length in proportion to target distance
 * along authored position/target/up trajectories sampled on the presentation clock (`clock.presentationTime`
 * or `time` property when unwired). Chains via `inCameraState -> cameraState`.
 */
import {
    CurveInterpolation, DollyZoom, FieldFlags, Properties, RenderData, RenderPass, RenderPassReflection,
    ResourceBindFlags, ResourceFormat, Vector3Curve, float3, readFrameClockState, registerRenderPass,
    type Device, type PropertyValue, type RenderContext, type Scene,
} from "@web-falcor/falcor";
import { PropertyReader } from "../Utils/PropertyReader.js";

const kPassName = "DollyZoom";
const kMaxTime = 1e7;
const kMaxFocalLength = 1e4;

export interface DollyZoomVec3Key {
    readonly time: number;
    readonly value: readonly [number, number, number];
}

interface DollyZoomNodeParams {
    enabled: boolean;
    time: number;
    positionKeys: DollyZoomVec3Key[];
    targetKeys: DollyZoomVec3Key[];
    upKeys?: DollyZoomVec3Key[];
    interpolation: CurveInterpolation;
    referenceFocalLength: number;
    referenceTime: number;
    minimumFocalLength?: number;
    maximumFocalLength?: number;
}

const kDefaults: DollyZoomNodeParams = {
    enabled: true,
    time: 0,
    positionKeys: [{ time: 0, value: [0, 1.5, 4] }],
    targetKeys: [{ time: 0, value: [0, 1.0, 0] }],
    interpolation: CurveInterpolation.Linear,
    referenceFocalLength: 35,
    referenceTime: 0,
};

function parseVec3Keys(value: unknown, label: string): DollyZoomVec3Key[] {
    if (!Array.isArray(value) || value.length === 0) throw new Error(`${label} must be a non-empty array of { time, value } keys`);
    return value.map((item, idx) => {
        if (item === null || typeof item !== "object" || Array.isArray(item)) {
            throw new Error(`${label}[${idx}] must be an object`);
        }
        const obj = item as Record<string, unknown>;
        for (const k of Object.keys(obj)) {
            if (k !== "time" && k !== "value") throw new Error(`${label}[${idx}] has unknown key '${k}'`);
        }
        const time = obj["time"];
        const vec = obj["value"];
        if (typeof time !== "number" || !Number.isFinite(time)) throw new Error(`${label}[${idx}].time must be finite`);
        if (!Array.isArray(vec) || vec.length !== 3 || !vec.every((c) => typeof c === "number" && Number.isFinite(c))) {
            throw new Error(`${label}[${idx}].value must be [x, y, z] finite numbers`);
        }
        return Object.freeze({ time, value: Object.freeze([vec[0], vec[1], vec[2]] as const) });
    });
}

function buildCurve(keys: readonly DollyZoomVec3Key[], mode: CurveInterpolation): Vector3Curve {
    return new Vector3Curve(
        keys.map((k) => ({ time: k.time, value: new float3(k.value[0], k.value[1], k.value[2]) })),
        mode,
    );
}

function readOptionalNumber(
    reader: PropertyReader,
    props: Properties,
    key: string,
    current: number | undefined,
    min: number,
    max: number,
): number | undefined {
    if (!props.has(key)) return current;
    return reader.number(key, current ?? min, min, max);
}

export class DollyZoomNode extends RenderPass {
    private mScene: Scene | null = null;
    private mParams: DollyZoomNodeParams = { ...kDefaults };
    private mDollyZoom!: DollyZoom;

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
        const interpolation = reader.enumeration("interpolation", cur.interpolation, CurveInterpolation);
        const positionKeys = reader.structured("positionKeys", cur.positionKeys, (v) => parseVec3Keys(v, "positionKeys"));
        const targetKeys = reader.structured("targetKeys", cur.targetKeys, (v) => parseVec3Keys(v, "targetKeys"));
        const upKeys = properties.has("upKeys")
            ? reader.structured("upKeys", cur.upKeys ?? [], (v) => parseVec3Keys(v, "upKeys"))
            : cur.upKeys;
        const referenceFocalLength = reader.number("referenceFocalLength", cur.referenceFocalLength, 1e-4, kMaxFocalLength);
        const referenceTime = reader.number("referenceTime", cur.referenceTime, -kMaxTime, kMaxTime);
        const minimumFocalLength = readOptionalNumber(reader, properties, "minimumFocalLength", cur.minimumFocalLength, 1e-4, kMaxFocalLength);
        const maximumFocalLength = readOptionalNumber(reader, properties, "maximumFocalLength", cur.maximumFocalLength, 1e-4, kMaxFocalLength);
        reader.rejectUnknown();

        const dolly = new DollyZoom({
            position: buildCurve(positionKeys, interpolation),
            target: buildCurve(targetKeys, interpolation),
            ...(upKeys ? { up: buildCurve(upKeys, interpolation) } : {}),
            referenceFocalLength,
            referenceTime,
            ...(minimumFocalLength !== undefined && { minimumFocalLength }),
            ...(maximumFocalLength !== undefined && { maximumFocalLength }),
        });

        this.mParams = {
            enabled,
            time,
            positionKeys,
            targetKeys,
            ...(upKeys && { upKeys }),
            interpolation,
            referenceFocalLength,
            referenceTime,
            ...(minimumFocalLength !== undefined && { minimumFocalLength }),
            ...(maximumFocalLength !== undefined && { maximumFocalLength }),
        };
        this.mDollyZoom = dolly;
    }

    override getProperties(): Properties {
        const out: Record<string, PropertyValue> = {
            enabled: this.mParams.enabled,
            time: this.mParams.time,
            positionKeys: this.mParams.positionKeys.map((k) => ({ time: k.time, value: [...k.value] })) as unknown as PropertyValue,
            targetKeys: this.mParams.targetKeys.map((k) => ({ time: k.time, value: [...k.value] })) as unknown as PropertyValue,
            interpolation: CurveInterpolation[this.mParams.interpolation]!,
            referenceFocalLength: this.mParams.referenceFocalLength,
            referenceTime: this.mParams.referenceTime,
        };
        if (this.mParams.upKeys) {
            out["upKeys"] = this.mParams.upKeys.map((k) => ({ time: k.time, value: [...k.value] })) as unknown as PropertyValue;
        }
        if (this.mParams.minimumFocalLength !== undefined) out["minimumFocalLength"] = this.mParams.minimumFocalLength;
        if (this.mParams.maximumFocalLength !== undefined) out["maximumFocalLength"] = this.mParams.maximumFocalLength;
        return new Properties(out);
    }

    override reflect(): RenderPassReflection {
        const r = new RenderPassReflection();
        r.addInput("clock", "Optional FrameClock / HitStopClock / MultiClockShutter clock (uses presentationTime)")
            .bindFlags(ResourceBindFlags.ShaderResource)
            .flags(FieldFlags.Optional);
        r.addInput("inCameraState", "Optional upstream CameraEdit ordering dependency")
            .bindFlags(ResourceBindFlags.ShaderResource)
            .flags(FieldFlags.Optional);
        r.addOutput("cameraState", "Dolly-zoomed camera state ordering token")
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
        const sample = this.mDollyZoom.sample(cam, presentationTime);
        cam.setPerspective();
        cam.setPosition(sample.position);
        cam.setTarget(sample.target);
        cam.setUpVector(sample.up);
        cam.setFocalLength(sample.focalLength);
        cam.setFocalDistance(sample.focalDistance);
        cam.commitEditedPose();
    }
}

registerRenderPass(kPassName, (d, p) => new DollyZoomNode(d, p), {
    desc: "Dolly zoom camera node keeping subject framing constant while scaling focal length with target distance.",
});
