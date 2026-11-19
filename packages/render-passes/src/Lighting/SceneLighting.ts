/**
 * Graph-controlled scene light intensity and environment strength. The optional
 * shared lightning pulse also drives native volumetric passes through the scene
 * light buffer. Connect state to DeferredLighting.lightingState to order edits.
 */
import {
    Properties, RenderData, RenderPass, RenderPassReflection, float3,
    registerRenderPass, type CompileData, type Device, type RenderContext,
} from "@web-falcor/falcor";
import { addColorOutput } from "../Stylize/StyleCommon.js";
import { lightningFlash } from "../Lightning/LightningLayer.js";

const kDefaults = {
    sunScale: 1, environmentScale: 1, tint: [1, 1, 1],
    pulseStrength: 0, period: 0.5, duration: 0.09, offset: 0, time: 0,
};

/** Set reproducible scene illumination as an explicit graph operation. */
export class SceneLighting extends RenderPass {
    private mParameters = { ...kDefaults };
    private mLightIntensities: number[][] = [];
    private mEnvironmentIntensity = 1;
    private mHasSnapshot = false;

    constructor(device: Device, properties: Properties) {
        super(device);
        for (const key of Object.keys(kDefaults) as (keyof typeof kDefaults)[]) {
            (this.mParameters as Record<string, unknown>)[key] = properties.get(key, kDefaults[key]);
        }
    }

    override getProperties(): Properties { return new Properties({ ...this.mParameters }); }

    /** Sample the shared lightning envelope at a prescribed frame time. */
    setTime(time: number): void { this.mParameters.time = time; }

    override setScene(scene: typeof this.scene): void {
        const sameScene = this.scene === scene;
        super.setScene(scene);
        if (sameScene && this.mHasSnapshot) return;
        this.mLightIntensities = scene?.lights.map((light) => [light.intensity.x, light.intensity.y, light.intensity.z]) ?? [];
        this.mEnvironmentIntensity = scene?.getEnvMap()?.intensity ?? 1;
        this.mHasSnapshot = scene !== null;
    }

    override reflect(compileData: CompileData): RenderPassReflection {
        const reflection = new RenderPassReflection();
        addColorOutput(reflection, "state", "Sun scale, environment scale and flash envelope", ...compileData.defaultTexDims);
        return reflection;
    }

    override execute(context: RenderContext, data: RenderData): void {
        if (!this.scene) throw new Error("SceneLighting requires a scene.");
        const parameters = this.mParameters;
        const flash = lightningFlash(parameters.time, parameters.period, parameters.duration, parameters.offset);
        const pulse = Math.max(0, parameters.pulseStrength) * flash;
        const scale = Math.max(0, parameters.sunScale) * (1 + pulse);
        for (let index = 0; index < this.scene.lights.length; index++) {
            const original = this.mLightIntensities[index]!;
            this.scene.lights[index]!.intensity = new float3(
                original[0]! * scale * parameters.tint[0]!,
                original[1]! * scale * parameters.tint[1]!,
                original[2]! * scale * parameters.tint[2]!,
            );
        }
        if (this.scene.lights.length) this.scene.updateLights();
        const environment = this.scene.getEnvMap();
        if (environment) environment.intensity = this.mEnvironmentIntensity * Math.max(0, parameters.environmentScale) * (1 + pulse * 0.25);
        const output = data.getTexture("state");
        if (output) context.clearTexture(output, [scale, parameters.environmentScale, flash, 1]);
    }
}

registerRenderPass("SceneLighting", (device, properties) => new SceneLighting(device, properties), {
    desc: "Explicit graph operation for scene and environment intensity, tint and shared lightning pulse",
});
