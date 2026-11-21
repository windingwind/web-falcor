/**
 * WorldShockwave: an expanding spherical shell in world space that bends, dims and lights what is seen through it, as
 * the blast front of an explosion, a landing impact or a sonic boom. The shell's centre, start time, speed, thickness,
 * strength and fade are properties; its radius at the explicit `time` is speed x (time - startTime), so a ShotTimeline
 * frame's presentationTime drives it and particles or lights can sync to the same event (ShockwaveShell.ts
 * shockwaveState). Per pixel, the camera ray's crossings of the shell are clipped to the visible surface, the
 * gradient of the shell's refractive index is integrated along them, and the colour is read through WorldHeatHaze's
 * distortion composite (WorldDistortion.slang). Optionally the shell's density dims the light behind it and adds a
 * glowing ring. Anything in front of the shell hides it.
 *
 * The pass keeps no state: every output is a pure function of the inputs, the camera and the properties (time
 * included), so cold and consecutive renders are bit-identical and a camera cut needs no reset. One compute dispatch
 * per frame; cost is up to 2 x stepCount samples per pixel whose ray crosses the shell, a copy elsewhere.
 *
 * Inputs : color (linear HDR), posW (GBufferRaster posW; w = 0 without geometry)
 * Outputs: dst (RGBA32Float), offset? (RG32Float screen shift), deflection? (RGBA32Float world deflection + length)
 */

import {
    ComputePass,
    Properties,
    RenderPass,
    RenderPassReflection,
    registerRenderPass,
    type CompileData,
    type Device,
    type RenderContext,
    type RenderData,
    type ShaderVar,
    type UIWidgets,
} from "@web-falcor/falcor";
import { shockwaveIsVisible, shockwaveState } from "./ShockwaveShell.js";
import { bindDistortionTextures, bindDistortionView, distortionTextures, reflectDistortionPass } from "./WorldDistortion.js";
import {
    kDefaultWorldShockwaveSettings,
    readWorldShockwaveSettings,
    worldShockwaveProperties,
    type WorldShockwaveSettings,
} from "./WorldShockwaveSettings.js";

const kPassName = "WorldShockwave";
const kShaderFile = "RenderPasses/WorldDistortion/WorldShockwave.cs.slang";

/** World-space expanding shockwave shell; see the file comment and docs/world-shockwave.md. */
export class WorldShockwave extends RenderPass {
    private mSettings: WorldShockwaveSettings = kDefaultWorldShockwaveSettings;
    private mProgram: ComputePass | null = null;

    constructor(device: Device, properties: Properties) {
        super(device);
        this.setProperties(properties);
    }

    /** Validates the whole update before applying any of it; an invalid value throws and keeps the previous state. */
    override setProperties(properties: Properties): void {
        this.mSettings = readWorldShockwaveSettings(properties, this.mSettings);
    }

    /** Every property; feeding it back to setProperties is a no-op. */
    override getProperties(): Properties {
        return worldShockwaveProperties(this.mSettings);
    }

    /** The validated settings in effect (e.g. for ShockwaveShell.ts shockwaveState). */
    get settings(): WorldShockwaveSettings {
        return this.mSettings;
    }

    /** Sets the explicit frame time in seconds (the `time` property), e.g. a ShotFrame's presentationTime. */
    setTime(seconds: number): void {
        this.setProperties(new Properties({ time: seconds }));
    }

    override renderUI(ui: UIWidgets): void {
        ui.slider("Time", this.mSettings.time, 0, 60, 0.01, (value) => this.applyUi({ time: value }));
        ui.slider("Strength", this.mSettings.strength, -0.02, 0.02, 1e-4, (value) => this.applyUi({ strength: value }));
        ui.slider("Speed", this.mSettings.speed, 0.1, 50, 0.1, (value) => this.applyUi({ speed: value }));
        ui.slider("Thickness", this.mSettings.thickness, 0.01, 4, 0.01, (value) => this.applyUi({ thickness: value }));
    }

    override reflect(compileData: CompileData): RenderPassReflection {
        const reflection = new RenderPassReflection();
        const [width, height] = compileData.defaultTexDims;
        reflectDistortionPass(reflection, width, height, "Colour seen through the shockwave shell");
        return reflection;
    }

    override execute(context: RenderContext, renderData: RenderData): void {
        const textures = distortionTextures(kPassName, renderData);
        if (!textures) return;
        const { width, height } = textures.destination;
        this.mProgram ??= ComputePass.create(this.device, { path: kShaderFile });
        const root = this.mProgram.getRootVar();
        const settings = this.mSettings;
        bindDistortionView(root["CB"]["gView"], this.scene, width, height, settings.composite);
        bindShockwaveShell(root["CB"]["gShell"], settings);
        root["CB"]["gStepCount"] = settings.composite.stepCount;
        bindDistortionTextures(this.device, root, kPassName, textures);
        this.mProgram.execute(context, width, height);
    }

    private applyUi(update: Record<string, number>): void {
        try {
            this.setProperties(new Properties(update));
        } catch {
            // A UI value outside the accepted set is ignored.
        }
    }
}

/** Fills a ShockwaveShell shader struct with the shell at the settings' time. */
function bindShockwaveShell(variable: ShaderVar, settings: WorldShockwaveSettings): void {
    const state = shockwaveState(settings);
    variable["center"] = [...settings.center];
    variable["radius"] = state.radius;
    variable["ringColour"] = [...settings.ringColour];
    variable["halfThickness"] = 0.5 * settings.thickness;
    variable["amplitude"] = settings.strength * state.fade;
    variable["fade"] = state.fade;
    variable["attenuation"] = settings.attenuation;
    variable["active"] = shockwaveIsVisible(settings) ? 1 : 0;
}

registerRenderPass(kPassName, (device, properties) => new WorldShockwave(device, properties), {
    desc: "Expanding world-space shockwave shell: refraction along the depth-clipped view ray, optional glow ring and dimming",
});
