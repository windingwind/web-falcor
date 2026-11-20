/**
 * WorldHeatHaze: heat shimmer anchored in the world. Hot air fills an axis-aligned box or ellipsoid (above a road, a
 * hot plate, an exhaust); per pixel, the camera ray is clipped to that region and to the visible surface, the gradient
 * of the region's refractive index is integrated along the clipped ray, and the colour is read where the deflected ray
 * lands (WorldDistortion.slang). Unlike a full-screen UV jitter, the haze stays put when the camera moves, shows
 * parallax, thins where the ray crosses less hot air, and is hidden behind anything in front of the region.
 *
 * The index field (HeatHazeField.slang, host mirror HeatHazeField.ts) is seeded fractal value noise on the H09 lattice,
 * advected with `flowVelocity` at the explicit `time`, shaped by a soft-edged envelope that fades with height. The pass
 * keeps no state: every output is a pure function of the inputs, the camera and the properties (time included), so
 * cold and consecutive renders are bit-identical and a camera cut needs no reset. One compute dispatch per frame;
 * cost is stepCount x octaves x 8 lattice hashes per pixel whose ray crosses the region, a copy elsewhere.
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
import { bindDistortionTextures, bindDistortionView, distortionTextures, reflectDistortionPass } from "./WorldDistortion.js";
import {
    kDefaultWorldHeatHazeSettings,
    readWorldHeatHazeSettings,
    worldHeatHazeProperties,
    type WorldHeatHazeSettings,
} from "./WorldHeatHazeSettings.js";

const kPassName = "WorldHeatHaze";
const kShaderFile = "RenderPasses/WorldDistortion/WorldHeatHaze.cs.slang";

/** World-anchored heat haze; see the file comment and docs/world-heat-haze.md. */
export class WorldHeatHaze extends RenderPass {
    private mSettings: WorldHeatHazeSettings = kDefaultWorldHeatHazeSettings;
    private mProgram: ComputePass | null = null;

    constructor(device: Device, properties: Properties) {
        super(device);
        this.setProperties(properties);
    }

    /** Validates the whole update before applying any of it; an invalid value throws and keeps the previous state. */
    override setProperties(properties: Properties): void {
        this.mSettings = readWorldHeatHazeSettings(properties, this.mSettings);
    }

    /** Every property, enums by name; feeding it back to setProperties is a no-op. */
    override getProperties(): Properties {
        return worldHeatHazeProperties(this.mSettings);
    }

    /** The validated settings in effect (e.g. for HeatHazeField.ts integrateHeatHaze). */
    get settings(): WorldHeatHazeSettings {
        return this.mSettings;
    }

    /** Sets the explicit frame time in seconds (the `time` property), e.g. a ShotFrame's presentationTime. */
    setTime(seconds: number): void {
        this.setProperties(new Properties({ time: seconds }));
    }

    override renderUI(ui: UIWidgets): void {
        ui.slider("Strength", this.mSettings.strength, 0, 0.01, 1e-4, (value) => this.applyUi({ strength: value }));
        ui.slider("Frequency", this.mSettings.frequency, 0, 16, 0.1, (value) => this.applyUi({ frequency: value }));
        ui.slider("Time", this.mSettings.time, 0, 600, 0.01, (value) => this.applyUi({ time: value }));
        ui.slider("Shimmer blur", this.mSettings.composite.shimmerBlur, 0, 4, 0.1, (value) => this.applyUi({ shimmerBlur: value }));
    }

    override reflect(compileData: CompileData): RenderPassReflection {
        const reflection = new RenderPassReflection();
        const [width, height] = compileData.defaultTexDims;
        reflectDistortionPass(reflection, width, height, "Colour seen through the heat haze");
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
        bindHeatHazeField(root["CB"]["gField"], settings);
        root["CB"]["gStepCount"] = settings.composite.stepCount;
        root["CB"]["gRegionDiameter"] = 2 * Math.max(...settings.halfExtent);
        bindDistortionTextures(this.device, root, kPassName, textures);
        this.mProgram.execute(context, width, height);
    }

    private applyUi(update: Record<string, number>): void {
        try {
            this.setProperties(new Properties(update));
        } catch {
            // A UI value outside the accepted set (e.g. a drift beyond the noise domain) is ignored.
        }
    }
}

/** Fills a HeatHazeField shader struct. */
function bindHeatHazeField(variable: ShaderVar, settings: WorldHeatHazeSettings): void {
    variable["center"] = [...settings.center];
    variable["shape"] = settings.shape;
    variable["halfExtent"] = [...settings.halfExtent];
    variable["edgeSoftness"] = settings.edgeSoftness;
    variable["flowVelocity"] = [...settings.flowVelocity];
    variable["verticalFade"] = settings.verticalFade;
    variable["strength"] = settings.strength;
    variable["frequency"] = settings.frequency;
    variable["time"] = settings.time;
    variable["octaves"] = settings.octaves;
    variable["seed"] = settings.seed;
}

registerRenderPass(kPassName, (device, properties) => new WorldHeatHaze(device, properties), {
    desc: "Heat haze in a world-space box or ellipsoid: refraction integrated along the depth-clipped view ray, advected seeded noise",
});
