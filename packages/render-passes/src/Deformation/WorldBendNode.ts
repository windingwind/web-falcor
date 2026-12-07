/**
 * Graph-controlled WorldBend deformation node (`WorldBend`, A418 / D146).
 *
 * Wraps the `WorldBend` preset (`Deformation/WorldBend.ts`) and `ConsistentDeformationStage` as a
 * first-class render-graph node. Consumes an optional `clock` input (reading `sourceTime` and
 * `previousSourceTime`, or `sourceTime` twice when `resetMotion` is true) and emits `deformState`
 * to order geometry passes (`GBufferRaster`, `PathTracer`, `CascadedShadowMap`, `ForwardAlphaBlend`)
 * explicitly via graph edges rather than a hard-coded pass order.
 *
 * Pre-chain deformation state is captured by `Scene` and restored at outermost `RenderGraph.execute()`
 * so removing/disabling the node or running an unedited graph cleanly restores the undeformed scene.
 */
import {
    CurveInterpolation, FieldFlags, Properties, RenderData, RenderPass, RenderPassReflection,
    ResourceBindFlags, ResourceFormat, ScalarCurve, readFrameClockState, registerRenderPass,
    type Device, type PropertyValue, type RenderContext, type Scene,
} from "@web-falcor/falcor";
import { PropertyReader } from "../Utils/PropertyReader.js";
import { WorldBend } from "./WorldBend.js";

const kPassName = "WorldBend";
const kMaxTime = 1e7;
const kWorldBendPresetKeys = new Set([
    "angleDeg",
    "bendLength",
    "pivot",
    "direction",
    "up",
    "side",
    "region",
    "bandHalfWidth",
    "bandFalloff",
]);

export interface WorldBendAngleCurveDesc {
    readonly keys: readonly { readonly time: number; readonly value: number }[];
    readonly interpolation?: "Step" | "Linear" | "CubicHermite";
}

function parseAngleCurve(value: unknown): WorldBendAngleCurveDesc {
    if (value === null || typeof value !== "object" || Array.isArray(value)) {
        throw new Error("angleCurve must be an object { keys, interpolation? }");
    }
    const obj = value as Record<string, unknown>;
    for (const k of Object.keys(obj)) {
        if (k !== "keys" && k !== "interpolation") throw new Error(`angleCurve has unknown key '${k}'`);
    }
    const keysRaw = obj["keys"];
    if (!Array.isArray(keysRaw) || keysRaw.length === 0) {
        throw new Error("angleCurve.keys must be a non-empty array of { time, value } objects");
    }
    const keys = keysRaw.map((item, idx) => {
        if (item === null || typeof item !== "object" || Array.isArray(item)) {
            throw new Error(`angleCurve.keys[${idx}] must be an object`);
        }
        const entry = item as Record<string, unknown>;
        for (const k of Object.keys(entry)) {
            if (k !== "time" && k !== "value") throw new Error(`angleCurve.keys[${idx}] has unknown key '${k}'`);
        }
        const time = entry["time"];
        const val = entry["value"];
        if (typeof time !== "number" || !Number.isFinite(time)) throw new Error(`angleCurve.keys[${idx}].time must be finite`);
        if (typeof val !== "number" || !Number.isFinite(val)) throw new Error(`angleCurve.keys[${idx}].value must be finite`);
        return Object.freeze({ time, value: val });
    });
    const interpRaw = obj["interpolation"] ?? "Linear";
    if (interpRaw !== "Step" && interpRaw !== "Linear" && interpRaw !== "CubicHermite") {
        throw new Error(`angleCurve.interpolation must be Step, Linear, or CubicHermite; got ${JSON.stringify(interpRaw)}`);
    }
    return Object.freeze({ keys: Object.freeze(keys), interpolation: interpRaw });
}

export class WorldBendNode extends RenderPass {
    private mScene: Scene | null = null;
    private mPreset = new WorldBend();
    private mEnabled = true;
    private mTime = 0;
    private mPreviousTime: number | undefined = undefined;
    private mAngleCurve: WorldBendAngleCurveDesc | undefined = undefined;

    constructor(device: Device, properties: Properties) {
        super(device);
        this.setProperties(properties);
    }

    override setScene(scene: Scene | null): void {
        this.mScene = scene;
    }

    override setProperties(properties: Properties): void {
        // Split preset properties vs node-specific properties so both are validated atomically with rejectUnknown.
        const presetEntries: Record<string, PropertyValue> = {};
        const nodeEntries: Record<string, PropertyValue> = {};
        for (const [k, v] of properties.entries()) {
            if (kWorldBendPresetKeys.has(k)) presetEntries[k] = v;
            else nodeEntries[k] = v;
        }

        const reader = new PropertyReader(kPassName, new Properties(nodeEntries));
        const enabled = reader.boolean("enabled", this.mEnabled);
        const time = reader.number("time", this.mTime, -kMaxTime, kMaxTime);
        const previousTime =
            "previousTime" in nodeEntries
                ? reader.number("previousTime", this.mPreviousTime ?? time, -kMaxTime, kMaxTime)
                : this.mPreviousTime;
        const angleCurve =
            "angleCurve" in nodeEntries
                ? reader.structured("angleCurve", this.mAngleCurve ?? { keys: [{ time: 0, value: 0 }] }, parseAngleCurve)
                : this.mAngleCurve;
        reader.rejectUnknown();

        // Validate preset atomically on a clone so a failing update leaves this node untouched.
        const nextPreset = new WorldBend(this.mPreset.getProperties());
        if (Object.keys(presetEntries).length > 0) {
            nextPreset.setProperties(new Properties(presetEntries));
        }
        if (angleCurve) {
            const mode = CurveInterpolation[angleCurve.interpolation ?? "Linear"];
            nextPreset.setAngleCurve(
                new ScalarCurve(
                    angleCurve.keys.map((k) => ({ time: k.time, value: k.value })),
                    mode,
                ),
            );
        }

        this.mPreset = nextPreset;
        this.mEnabled = enabled;
        this.mTime = time;
        this.mPreviousTime = previousTime;
        this.mAngleCurve = angleCurve;
    }

    override getProperties(): Properties {
        const out: Record<string, PropertyValue> = {
            enabled: this.mEnabled,
            time: this.mTime,
        };
        if (this.mPreviousTime !== undefined) out["previousTime"] = this.mPreviousTime;
        if (this.mAngleCurve) {
            out["angleCurve"] = {
                keys: this.mAngleCurve.keys.map((k) => ({ time: k.time, value: k.value })),
                interpolation: this.mAngleCurve.interpolation ?? "Linear",
            } as unknown as PropertyValue;
        }
        for (const [k, v] of this.mPreset.getProperties().entries()) out[k] = v;
        return new Properties(out);
    }

    override reflect(): RenderPassReflection {
        const r = new RenderPassReflection();
        r.addInput("clock", "Optional FrameClock / HitStopClock / MultiClockShutter clock (uses sourceTime & previousSourceTime)")
            .bindFlags(ResourceBindFlags.ShaderResource)
            .flags(FieldFlags.Optional);
        r.addInput("inDeformState", "Optional upstream deformation ordering dependency")
            .bindFlags(ResourceBindFlags.ShaderResource)
            .flags(FieldFlags.Optional);
        r.addOutput("deformState", "Deformation state ordering token (wire to GBufferRaster/PathTracer/CascadedShadowMap)")
            .format(ResourceFormat.RGBA8Unorm)
            .bindFlags(ResourceBindFlags.ShaderResource)
            .texture2D(1, 1);
        return r;
    }

    override execute(_ctx: RenderContext, renderData: RenderData): void {
        if (!this.mEnabled || !this.mScene) return;
        const clock = readFrameClockState(renderData, "clock", kPassName);
        const t = clock ? clock.sourceTime : this.mTime;
        const prevT = clock
            ? (clock.resetMotion ? clock.sourceTime : clock.previousSourceTime)
            : (this.mPreviousTime ?? this.mTime);
        this.mScene.markDeformationEditApplied(t);
        this.mPreset.applyTo(this.mScene, t, prevT);
        // Pose immediately so downstream geometry passes wired via deformState see the deformed vertices & BVH.
        this.mScene.animate(t);
    }
}

registerRenderPass(kPassName, {
    create: (d, p) => new WorldBendNode(d, p),
    desc: "WorldBend Inception-style scene deformation node installing ConsistentDeformationStage and ordering via deformState.",
});
