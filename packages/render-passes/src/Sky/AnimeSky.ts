/**
 * AnimeSky: the art direction an anime background painter gives a daytime sky, as in Makoto Shinkai's Your Name (2016)
 * and Weathering with You (2019): towering cumulus with crisp, billowed silhouettes, painted in a few flat tones chosen
 * by the sun (a lit side, a lavender shadow side, a bright rim on the edges that face the sun, a silver lining in front
 * of the sun), over a painted zenith-to-horizon gradient with a glow around the sun.
 *
 * It complements the physically flavoured skies: PhysicalSky (Preetham sky and sun disk), Clouds2D (illustrative plane
 * clouds with a soft self-shadow) and VolumetricClouds. Like Clouds2D the clouds sit on a sky plane above the viewer
 * (view-direction only, at infinity, up axis +y); the density, tone and gradient model is documented in
 * AnimeSkyModel.ts, whose evaluateAnimeSky() is the CPU reference of AnimeSky.cs.slang. The sun is either explicit or
 * the scene's key directional light, so rims and shadow sides follow the scene lighting.
 *
 * Inputs : color (optional; the sky or scene colour, e.g. PhysicalSky's output; black without it),
 *          posW (optional; w = 0 marks background, without it every pixel is background)
 * Output : dst (RGBA32Float): background pixels get the gradient, glow and clouds; geometry pixels pass `color` through
 *          bit for bit; alpha is `color` alpha.
 * Identity: coverage 0, gradientAmount 0 and sunGlow 0 return `color` bit for bit.
 * Stateless and deterministic: the clouds drift by wind * time with `time` a property, and the noise is seeded.
 * One dispatch; at most five evaluations of the density field per cloudy pixel (value, gradient, two tone samples).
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
    type Texture,
} from "@web-falcor/falcor";
import { addColorOutput, addTexInput, dummyTexture } from "../Stylize/StyleCommon.js";
import { PropertyReader } from "../Utils/PropertyReader.js";
import {
    animeSkyProperties,
    animeSkySalt,
    animeSkySoftHalfWidth,
    kDefaultAnimeSky,
    readAnimeSkySettings,
    resolveSunDirection,
    skyCamera,
    skyPlaneSunDirection,
    type AnimeSkySettings,
} from "./AnimeSkyModel.js";

const kPassName = "AnimeSky";
const kShaderFile = "RenderPasses/Sky/AnimeSky.cs.slang";

/** Art-directed anime sky: painted gradient, sun glow and toned cumulus over the background; see the file comment. */
export class AnimeSky extends RenderPass {
    private mSettings: AnimeSkySettings = kDefaultAnimeSky;
    private mPass: ComputePass | null = null;

    constructor(device: Device, properties: Properties) {
        super(device);
        this.setProperties(properties);
    }

    /** Validates the whole update before applying any of it; an invalid value throws and keeps the previous state. */
    override setProperties(properties: Properties): void {
        const reader = new PropertyReader(kPassName, properties);
        const settings = readAnimeSkySettings(reader, kPassName, this.mSettings);
        reader.rejectUnknown();
        this.mSettings = settings;
    }

    /** Every property, enums by name; feeding it back to setProperties is a no-op. */
    override getProperties(): Properties {
        return new Properties(animeSkyProperties(this.mSettings));
    }

    /** The current settings (read-only). */
    get settings(): AnimeSkySettings {
        return this.mSettings;
    }

    /** Unit vector towards the sun used for shading: the key light or sunDirection, per sunSource. */
    get sunDirection(): [number, number, number] {
        return resolveSunDirection(this.mSettings, this.scene);
    }

    override reflect(compileData: CompileData): RenderPassReflection {
        const reflection = new RenderPassReflection();
        addTexInput(reflection, "color", "Sky / scene colour", true);
        addTexInput(reflection, "posW", "World position, w = 0 marks background", true);
        addColorOutput(reflection, "dst", "Anime sky over the background", ...compileData.defaultTexDims);
        return reflection;
    }

    override execute(context: RenderContext, renderData: RenderData): void {
        const destination = renderData.getTexture("dst");
        if (!destination) return;
        const color = renderData.getTexture("color");
        const position = renderData.getTexture("posW");
        validateInputSizes(destination, [color, position]);

        this.mPass ??= ComputePass.create(this.device, { path: kShaderFile });
        const settings = this.mSettings;
        const width = destination.width;
        const height = destination.height;
        const camera = skyCamera(this.scene, width, height);
        const sun = this.sunDirection;

        const root = this.mPass.getRootVar();
        const constants = root["CB"];
        constants["gFrameDim"] = [width, height];
        constants["gHasColor"] = color ? 1 : 0;
        constants["gHasPosition"] = position ? 1 : 0;
        constants["gCameraRight"] = [...camera.right];
        constants["gCameraUp"] = [...camera.up];
        constants["gCameraForward"] = [...camera.forward];
        constants["gSun"] = [...sun];
        constants["gSunPlane"] = skyPlaneSunDirection(sun);

        constants["gSalt"] = animeSkySalt(settings.seed);
        constants["gOctaves"] = settings.octaves;
        constants["gCoverage"] = settings.coverage;
        constants["gScale"] = settings.scale;
        constants["gCurvature"] = settings.curvature;
        constants["gBillowScale"] = settings.billowScale;
        constants["gBillowStrength"] = settings.billowStrength;
        constants["gSoftHalfWidth"] = animeSkySoftHalfWidth(settings.edgeSharpness);
        constants["gHorizonFade"] = settings.horizonFade;
        constants["gWindOffset"] = [settings.wind[0] * settings.time, settings.wind[1] * settings.time];

        constants["gLitColour"] = [...settings.litColour];
        constants["gToneOffset"] = settings.toneOffset;
        constants["gShadowColour"] = [...settings.shadowColour];
        constants["gLitBias"] = settings.litBias;
        constants["gRimColour"] = [...settings.rimColour];
        constants["gToneSoftness"] = settings.toneSoftness;
        constants["gRimWidth"] = settings.rimWidth;
        constants["gSilverLining"] = settings.silverLining;

        constants["gZenithColour"] = [...settings.zenithColour];
        constants["gGradientAmount"] = settings.gradientAmount;
        constants["gHorizonColour"] = [...settings.horizonColour];
        constants["gGradientExponent"] = settings.gradientExponent;
        constants["gSunGlowColour"] = [...settings.sunGlowColour];
        constants["gSunGlow"] = settings.sunGlow;
        constants["gSunGlowExponent"] = settings.sunGlowExponent;

        root["gColor"] = color ?? dummyTexture(this.device);
        root["gPosW"] = position ?? dummyTexture(this.device);
        root["gDst"] = destination;
        this.mPass.execute(context, width, height);
    }
}

/** Connected inputs must match the output size: the kernel addresses all of them by the same pixel. */
function validateInputSizes(destination: Texture, inputs: readonly (Texture | undefined)[]): void {
    for (const input of inputs) {
        if (input && (input.width !== destination.width || input.height !== destination.height)) {
            throw new Error(
                `${kPassName}: an input is ${input.width}x${input.height} but the output is ${destination.width}x${destination.height}`,
            );
        }
    }
}

registerRenderPass(kPassName, (device, properties) => new AnimeSky(device, properties), {
    desc: "Art-directed anime sky: painted gradient, sun glow and cumulus with crisp billowed silhouettes, lit rims and shadow tones",
});
