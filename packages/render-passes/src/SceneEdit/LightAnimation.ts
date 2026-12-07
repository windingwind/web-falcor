/**
 * Graph-controlled glTF light animation node (`LightAnimation`, A437).
 *
 * Replaces the driver's `loadScene({ lightAnimation })` side channel with an explicit render-graph
 * node driven by a `clock` edge (`FrameClock` / `HitStopClock` / `MultiClockShutter`) or fallback
 * `time` property. Evaluates imported `KHR_animation_pointer` light property tracks (color,
 * intensity, spotlight cones) and node-bound light transforms via `Scene.evaluateLightAnimationAt()`
 * without modifying camera animation.
 *
 * Composes via explicit `inState -> state` ordering edges with `LightEdit`, `SceneLighting`,
 * `DeferredLighting`, `PathTracer`, `CascadedShadowMap`, and `RainLayer`. Owned light edits are
 * automatically restored at outermost `RenderGraph.execute()`.
 */
import {
    FieldFlags,
    Properties,
    RenderData,
    RenderPass,
    RenderPassReflection,
    ResourceBindFlags,
    ResourceFormat,
    readFrameClockState,
    registerRenderPass,
    type CompileData,
    type Device,
    type PropertyValue,
    type RenderContext,
    type Scene,
} from "@web-falcor/falcor";
import { PropertyReader } from "../Utils/PropertyReader.js";

const kPassName = "LightAnimation";
const kMaxTime = 1e7;
const kMaxTimeScale = 1e4;
export const kLightAnimationModes = ["ExplicitTime", "LoadPose"] as const;
export type LightAnimationNodeMode = (typeof kLightAnimationModes)[number];

export interface LightAnimationParams {
    enabled: boolean;
    mode: LightAnimationNodeMode;
    time: number;
    timeScale: number;
    timeOffset: number;
    loop: boolean;
}

const kDefaults: LightAnimationParams = {
    enabled: true,
    mode: "ExplicitTime",
    time: 0,
    timeScale: 1,
    timeOffset: 0,
    loop: true,
};

function parseMode(v: unknown): LightAnimationNodeMode {
    if (typeof v !== "string" || !(kLightAnimationModes as readonly string[]).includes(v)) {
        throw new Error(`expected one of ${kLightAnimationModes.join(", ")}, got ${JSON.stringify(v)}`);
    }
    return v as LightAnimationNodeMode;
}

export class LightAnimation extends RenderPass {
    private mScene: Scene | null = null;
    private p: LightAnimationParams = { ...kDefaults };

    constructor(device: Device, properties: Properties = new Properties()) {
        super(device);
        this.setProperties(properties);
    }

    override setScene(scene: Scene | null): void {
        super.setScene(scene);
        this.mScene = scene;
    }

    override setProperties(properties: Properties): void {
        const reader = new PropertyReader(kPassName, properties);
        const next: LightAnimationParams = {
            enabled: reader.boolean("enabled", this.p.enabled),
            mode: reader.structured("mode", this.p.mode, parseMode),
            time: reader.number("time", this.p.time, -kMaxTime, kMaxTime),
            timeScale: reader.number("timeScale", this.p.timeScale, -kMaxTimeScale, kMaxTimeScale),
            timeOffset: reader.number("timeOffset", this.p.timeOffset, -kMaxTime, kMaxTime),
            loop: reader.boolean("loop", this.p.loop),
        };
        reader.rejectUnknown();
        this.p = next;
    }

    override getProperties(): Properties {
        return new Properties({ ...this.p } as unknown as Record<string, PropertyValue>);
    }

    setTime(time: number): void {
        if (!Number.isFinite(time) || Math.abs(time) > kMaxTime) {
            throw new Error(`${kPassName}: time must be finite in [-${kMaxTime}, ${kMaxTime}].`);
        }
        this.p.time = time;
    }

    override reflect(_compileData: CompileData): RenderPassReflection {
        const r = new RenderPassReflection();
        r.addInput("clock", "Optional FrameClock / HitStopClock / MultiClockShutter state")
            .bindFlags(ResourceBindFlags.ShaderResource)
            .flags(FieldFlags.Optional);
        r.addInput("inState", "Optional upstream LightEdit / SceneLighting / LightAnimation state")
            .bindFlags(ResourceBindFlags.ShaderResource)
            .flags(FieldFlags.Optional);
        r.addOutput("state", "Lighting ordering token (connect to DeferredLighting/PathTracer/RainLayer.lightingState or LightEdit.inState)")
            .texture2D(1, 1)
            .format(ResourceFormat.RGBA8Unorm)
            .bindFlags(ResourceBindFlags.UnorderedAccess | ResourceBindFlags.ShaderResource);
        return r;
    }

    override execute(ctx: RenderContext, rd: RenderData): void {
        const stateTex = rd.getTexture("state");
        if (stateTex) ctx.clearTexture(stateTex, [1, 1, 1, 1]);
        if (!this.p.enabled || !this.mScene) return;
        const clock = readFrameClockState(rd, "clock", kPassName);
        const baseTime = clock ? clock.presentationTime : this.p.time;
        const evalTime = this.p.mode === "LoadPose" ? 0 : baseTime * this.p.timeScale + this.p.timeOffset;
        this.mScene.evaluateLightAnimationAt(evalTime, this.p.loop);
    }
}

registerRenderPass(kPassName, (device, properties) => new LightAnimation(device, properties), {
    desc: "Evaluates imported glTF KHR_animation_pointer light tracks and node-bound light transforms from a clock edge",
});
