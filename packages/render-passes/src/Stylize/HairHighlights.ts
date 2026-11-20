/**
 * HairHighlights: the anisotropic strand highlight of stylised hair, the bright band that runs across the strands and
 * slides along them as the head or the camera turns (the "angel ring" of anime hair; Guilty Gear Xrd, Dragon Ball
 * FighterZ). A screen-space pass that adds a two-lobe Kajiya-Kay highlight (Kajiya and Kay 1989; two shifted lobes as
 * in Scheuermann, "Hair Rendering and Shading", GDC 2004) to the hair pixels of a lit image:
 *  - the strand direction is the G-buffer tangent, or the bitangent for materials whose CharacterStyleBindings
 *    hairStrandAxis is Bitangent; each lobe shifts it along the normal by its own shift plus the material's hairShift;
 *  - the primary lobe is sharp and light-coloured, the secondary broader, tinted, and optionally broken up by a seeded
 *    strand noise (Scheuermann's sparkle);
 *  - bandMode Painted turns each lobe into a flat band with a soft edge instead of the continuous sheen.
 * The highlight is a smooth function of the G-buffer, the light and the camera, so it moves without popping under
 * camera and character motion. This pass only adds the specular highlight; it does no diffuse or cel shading.
 *
 * Inputs : color (linear HDR), normW, tangentW, posW (GBufferRaster), hair (CharacterStyleMask hair: alpha 1 on hair,
 *          r = strand axis, g = hair shift), texC (optional, GBufferRaster texC: drives the sparkle; off without it)
 * Output : dst (RGBA32Float) = color + highlight on hair pixels with a valid tangent; every other pixel, and every pixel
 *          at strength 0, is color bit for bit.
 * Light  : the scene's key directional light or an explicit direction; colour * intensity from the properties.
 * Stateless: the output depends only on the inputs, the camera, the light and the properties of the frame.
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
    type Texture,
} from "@web-falcor/falcor";
import { addColorOutput, addTexInput, cameraData, dummyTexture } from "./StyleCommon.js";
import {
    hairHighlightProperties,
    kDefaultHairHighlightSettings,
    readHairHighlightSettings,
    resolveHairLight,
    type HairHighlightSettings,
    type ResolvedHairLight,
} from "./HairHighlightSettings.js";
import { PropertyReader } from "../Utils/PropertyReader.js";

const kPassName = "HairHighlights";
const kShaderFile = "RenderPasses/Stylize/HairHighlights.cs.slang";

/** A required input port and the shader texture it binds. */
interface InputPort {
    readonly name: string;
    readonly shaderVariable: string;
    readonly description: string;
}

const kRequiredInputs: readonly InputPort[] = [
    { name: "color", shaderVariable: "gColor", description: "Linear HDR color" },
    { name: "normW", shaderVariable: "gNormW", description: "World-space shading normal (GBufferRaster normW)" },
    { name: "tangentW", shaderVariable: "gTangentW", description: "World-space tangent, w = handedness (GBufferRaster tangentW)" },
    { name: "posW", shaderVariable: "gPosW", description: "World position (GBufferRaster posW; w = 0 without geometry)" },
    { name: "hair", shaderVariable: "gHair", description: "CharacterStyleMask hair: alpha 1 on hair, strand axis (r), hair shift (g)" },
];
const kTexCoordInput = "texC";

/** Two-lobe anisotropic strand highlight on hair pixels; see the file comment. */
export class HairHighlights extends RenderPass {
    private mSettings: HairHighlightSettings = kDefaultHairHighlightSettings;
    private mPass: ComputePass | null = null;

    constructor(device: Device, properties: Properties) {
        super(device);
        this.setProperties(properties);
    }

    /** Validates the whole update before applying any of it; an invalid value throws and keeps the previous settings. */
    override setProperties(properties: Properties): void {
        const reader = new PropertyReader(kPassName, properties);
        const settings = readHairHighlightSettings(reader, this.mSettings);
        reader.rejectUnknown();
        this.mSettings = settings;
    }

    /** Every property, enums by name; feeding it back to setProperties is a no-op. */
    override getProperties(): Properties {
        return new Properties(hairHighlightProperties(this.mSettings));
    }

    get settings(): HairHighlightSettings {
        return this.mSettings;
    }

    override reflect(compileData: CompileData): RenderPassReflection {
        const reflection = new RenderPassReflection();
        for (const input of kRequiredInputs) addTexInput(reflection, input.name, input.description);
        addTexInput(reflection, kTexCoordInput, "Texture coordinates (GBufferRaster texC); drives the secondary-lobe sparkle", true);
        addColorOutput(reflection, "dst", "Color with the strand highlight on hair pixels", ...compileData.defaultTexDims);
        return reflection;
    }

    override execute(context: RenderContext, renderData: RenderData): void {
        const destination = renderData.getTexture("dst");
        const inputs = kRequiredInputs.map((input) => renderData.getTexture(input.name));
        if (!destination || inputs.some((input) => input === undefined)) return;
        const texCoords = renderData.getTexture(kTexCoordInput);
        validateInputSizes(destination, [...(inputs as Texture[]), ...(texCoords ? [texCoords] : [])]);

        this.mPass ??= ComputePass.create(this.device, { path: kShaderFile });
        const root = this.mPass.getRootVar();
        const light = resolveHairLight(this.scene, this.mSettings);
        // Without a scene there is no camera; the origin keeps the kernel defined (graphs without scenes are unusual).
        const cameraPosition = this.scene ? cameraData(this.scene).pos : [0, 0, 0];
        bindConstants(root["CB"]!, this.mSettings, light, cameraPosition, destination, texCoords !== undefined);
        kRequiredInputs.forEach((input, index) => (root[input.shaderVariable] = inputs[index]!));
        root["gTexC"] = texCoords ?? dummyTexture(this.device, `${kPassName}:${kTexCoordInput}`);
        root["gDst"] = destination;
        this.mPass.execute(context, destination.width, destination.height);
    }
}

/** Fills the kernel's CB; the lobe colours fold the light radiance, the intensities and the tint together. */
function bindConstants(
    constants: ShaderVar,
    settings: HairHighlightSettings,
    light: ResolvedHairLight,
    cameraPosition: readonly number[],
    destination: Texture,
    hasTexCoords: boolean,
): void {
    const radiance = light.radiance;
    constants["gFrameDim"] = [destination.width, destination.height];
    constants["gStrength"] = settings.strength;
    constants["gBandMode"] = settings.bandMode;
    constants["gCameraPosition"] = [...cameraPosition];
    constants["gLightDirection"] = [...light.direction];
    constants["gPrimaryShift"] = settings.primaryShift;
    constants["gSecondaryShift"] = settings.secondaryShift;
    constants["gPrimaryColor"] = radiance.map((component) => component * settings.primaryIntensity);
    constants["gSecondaryColor"] = radiance.map(
        (component, channel) => component * settings.secondaryIntensity * settings.secondaryTint[channel]!,
    );
    constants["gPrimaryExponent"] = settings.primaryExponent;
    constants["gSecondaryExponent"] = settings.secondaryExponent;
    constants["gBandThreshold"] = settings.bandThreshold;
    constants["gBandSoftness"] = settings.bandSoftness;
    constants["gSparkle"] = settings.sparkle;
    constants["gSparkleFrequency"] = settings.sparkleFrequency;
    constants["gSeed"] = settings.seed;
    constants["gHasTexC"] = hasTexCoords ? 1 : 0;
}

/** Every input must match the output size: the kernel addresses all of them by the same pixel. */
function validateInputSizes(destination: Texture, inputs: readonly Texture[]): void {
    for (const input of inputs) {
        if (input.width !== destination.width || input.height !== destination.height) {
            throw new Error(
                `${kPassName}: an input is ${input.width}x${input.height} but the output is ${destination.width}x${destination.height}`,
            );
        }
    }
}

registerRenderPass(kPassName, (device, properties) => new HairHighlights(device, properties), {
    desc: "Two-lobe anisotropic (Kajiya-Kay) strand highlight on CharacterStyleMask hair pixels, continuous or painted",
});
