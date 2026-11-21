/**
 * GlassRefraction: screen-space refraction for transmissive surfaces in the raster pipeline. DeferredLighting shades
 * glass like an opaque surface (it scales the diffuse term by 1 - specularTransmission and evaluates no transmission
 * of the background), so glass reads as dark or mirror-like. This pass composites what lies behind the glass back in:
 * the view ray is refracted with Snell's law at the material's IoR, displaced through a slab of `thickness`, used to
 * look up the glass-free background image, blurred by material roughness, tinted by the transmission colour and
 * Beer-Lambert absorption, and mixed with reflected light by the exact dielectric Fresnel reflectance.
 *
 * Glass pixels are found from material data: the V-buffer hit is rebuilt into the scene's ShadingData (the same
 * reconstruction as DeferredLighting) and a StandardMaterial with specularTransmission > 0 is glass, with that value
 * as its blend weight. The IoR and thin-surface flag come from the material header, the transmission colour (and
 * texture) and volume absorption from the material data, roughness and the normal-mapped normal from the material
 * instance. Every other pixel copies `color` bit for bit. There is no prior work in the engine to mirror: the path
 * tracers handle glass by tracing rays (see docs/glass-refraction.md), this is the screen-space approximation.
 *
 * Inputs : vbuffer (GBufferRaster / VBufferRaster vbuffer of the full scene, glass included),
 *          color (the lit frame; non-glass pixels pass through),
 *          background (optional; the lit frame without the glass, e.g. DeferredLighting on a G-buffer whose clip
 *          buffer hides the glass instances; defaults to `color`, which then shows the glass's own shading through
 *          itself),
 *          backgroundPosW (optional; world positions of that background, w = 0 for sky, e.g. its GBufferRaster posW),
 *          reflection (optional; radiance arriving from the mirror direction, e.g. a screen-space reflection trace;
 *          defaults to the scene env map, or black).
 * Outputs: dst (RGBA32Float), transmission (optional R32Float blend weight, 0 = untouched pixel), refractedPixel
 *          (optional RG32Float background sample position in pixels, pixel centres at x + 0.5).
 * The pass keeps no state between frames.
 */

import {
    ComputePass,
    FieldFlags,
    Properties,
    RenderPass,
    RenderPassReflection,
    ResourceBindFlags,
    ResourceFormat,
    registerRenderPass,
    type CompileData,
    type Device,
    type RenderContext,
    type RenderData,
    type Scene,
    type Texture,
} from "@web-falcor/falcor";
import { PropertyReader } from "../Utils/PropertyReader.js";

const kPassName = "GlassRefraction";
const kShaderFile = "RenderPasses/Glass/GlassRefraction.cs.slang";

// Window panes are 3 to 10 mm thick, glass blocks and tabletops a few centimetres; 5 cm shows a visible shift. The
// limit of 100 scene units only rules out typing errors: the slab model stops being plausible long before.
const kDefaultThickness = 0.05;
const kMaximumThickness = 100;
// Without background positions the background is assumed this far behind the surface (scene units): a room's depth.
const kDefaultBackgroundDistance = 2;
const kMinimumBackgroundDistance = 1e-3;
const kMaximumBackgroundDistance = 1e4;
// Standard deviation in pixels of the blur at roughness 1; 8 px turns fully rough glass into frosted glass at 1080p.
// The 5 x 5 kernel spans +-1.5 sigma, so 64 px (a 192 px footprint) is the widest blur that still looks continuous.
const kDefaultRoughnessBlur = 8;
const kMaximumRoughnessBlur = 64;

/** Optional outputs: [output name, shader texture name, format]. */
const kOptionalOutputs: readonly { name: string; texname: string; format: ResourceFormat; desc: string }[] = [
    { name: "transmission", texname: "gTransmission", format: ResourceFormat.R32Float, desc: "Transmission blend weight (0 = untouched)" },
    {
        name: "refractedPixel",
        texname: "gRefractedPixel",
        format: ResourceFormat.RG32Float,
        desc: "Background sample position in pixels (pixel centres at x + 0.5)",
    },
];

/** How the depth of the glass is modelled. Values mirror kThickness* in GlassRefraction.cs.slang. */
export enum GlassThicknessModel {
    /** Thin for materials with the thin-surface flag, Slab otherwise. */
    Material = 0,
    /** An infinitely thin sheet: refraction does not displace the background (absorption still uses `thickness`). */
    Thin = 1,
    /** A parallel-sided slab of `thickness`: the background is displaced sideways by the refraction. */
    Slab = 2,
}

/** What a refracted ray shows when its background sample leaves the frame. Values mirror kOffscreen* in the shader. */
export enum OffscreenFallback {
    /** The nearest pixel on the frame edge. */
    Clamp = 0,
    /** The scene env map along the ray (Clamp when the scene has no env map). */
    EnvMap = 1,
}

/** Screen-space refraction composite for StandardMaterial glass; see the file comment. */
export class GlassRefraction extends RenderPass {
    private mThicknessModel = GlassThicknessModel.Material;
    private mThickness = kDefaultThickness;
    private mBackgroundDistance = kDefaultBackgroundDistance;
    private mRoughnessBlur = kDefaultRoughnessBlur;
    private mOffscreen = OffscreenFallback.Clamp;
    private mEnvReflection = true;
    /** Scales every material's transmission weight; 0 bypasses the pass (dst = color bit for bit). */
    private mStrength = 1;

    private mPass: ComputePass | null = null;
    private mPassKey = "";

    constructor(device: Device, properties: Properties) {
        super(device);
        this.setProperties(properties);
    }

    /** Validates the whole update before applying any of it; an invalid value throws and keeps the previous state. */
    override setProperties(properties: Properties): void {
        const reader = new PropertyReader(kPassName, properties);
        const thicknessModel = reader.enumeration("thicknessModel", this.mThicknessModel, GlassThicknessModel);
        const thickness = reader.number("thickness", this.mThickness, 0, kMaximumThickness);
        const backgroundDistance = reader.number(
            "backgroundDistance",
            this.mBackgroundDistance,
            kMinimumBackgroundDistance,
            kMaximumBackgroundDistance,
        );
        const roughnessBlur = reader.number("roughnessBlur", this.mRoughnessBlur, 0, kMaximumRoughnessBlur);
        const offscreen = reader.enumeration("offscreen", this.mOffscreen, OffscreenFallback);
        const envReflection = reader.boolean("envReflection", this.mEnvReflection);
        const strength = reader.number("strength", this.mStrength, 0, 1);
        reader.rejectUnknown();
        this.mThicknessModel = thicknessModel;
        this.mThickness = thickness;
        this.mBackgroundDistance = backgroundDistance;
        this.mRoughnessBlur = roughnessBlur;
        this.mOffscreen = offscreen;
        this.mEnvReflection = envReflection;
        this.mStrength = strength;
    }

    /** Every property, enums by name; feeding it back to setProperties is a no-op. */
    override getProperties(): Properties {
        return new Properties({
            thicknessModel: GlassThicknessModel[this.mThicknessModel]!,
            thickness: this.mThickness,
            backgroundDistance: this.mBackgroundDistance,
            roughnessBlur: this.mRoughnessBlur,
            offscreen: OffscreenFallback[this.mOffscreen]!,
            envReflection: this.mEnvReflection,
            strength: this.mStrength,
        });
    }

    override reflect(compileData: CompileData): RenderPassReflection {
        const reflection = new RenderPassReflection();
        const [width, height] = compileData.defaultTexDims;
        const addInput = (name: string, desc: string, optional: boolean): void => {
            const field = reflection.addInput(name, desc).bindFlags(ResourceBindFlags.ShaderResource);
            if (optional) field.flags(FieldFlags.Optional);
        };
        addInput("vbuffer", "V-buffer of the full scene, glass included (GBufferRaster or VBufferRaster)", false);
        addInput("color", "Lit frame (linear HDR); pixels without glass pass through", false);
        addInput("background", "Lit frame without the glass (default: color)", true);
        addInput("backgroundPosW", "World position of the background (GBufferRaster posW; w = 0 for sky)", true);
        addInput("reflection", "Radiance arriving from the mirror direction (default: env map or black)", true);
        reflection
            .addOutput("dst", "Frame with refracted glass")
            .texture2D(width, height)
            .format(ResourceFormat.RGBA32Float)
            .bindFlags(ResourceBindFlags.UnorderedAccess | ResourceBindFlags.ShaderResource);
        for (const output of kOptionalOutputs) {
            reflection
                .addOutput(output.name, output.desc)
                .texture2D(width, height)
                .format(output.format)
                .bindFlags(ResourceBindFlags.UnorderedAccess | ResourceBindFlags.ShaderResource)
                .flags(FieldFlags.Optional);
        }
        return reflection;
    }

    override setScene(scene: Scene | null): void {
        super.setScene(scene);
        this.mPass = null;
        this.mPassKey = "";
    }

    override execute(context: RenderContext, renderData: RenderData): void {
        const destination = renderData.getTexture("dst");
        const color = renderData.getTexture("color");
        const vbuffer = renderData.getTexture("vbuffer");
        if (!destination || !color || !vbuffer) return;
        const background = renderData.getTexture("background") ?? color;
        const backgroundPosition = renderData.getTexture("backgroundPosW");
        const reflectionInput = renderData.getTexture("reflection");
        const optionalInputs = [backgroundPosition, reflectionInput].filter((input): input is Texture => input !== undefined);
        validateInputSizes(destination, [color, vbuffer, background, ...optionalInputs]);
        if (!this.scene) {
            // Without a scene there is no material to identify glass by: every pixel is opaque.
            if (color.format === destination.format) context.copyTexture(destination, color);
            else context.blit(color, destination);
            return;
        }
        const scene = this.scene;
        const environmentMap = scene.getEnvMap();
        const outputs = kOptionalOutputs.map((output) => ({ ...output, texture: renderData.getTexture(output.name) }));

        const defines = scene.getSceneDefines().addAll({
            USE_ENV_MAP: environmentMap ? 1 : 0,
            is_valid_gBackgroundPosW: backgroundPosition ? 1 : 0,
            is_valid_gReflection: reflectionInput ? 1 : 0,
        });
        for (const output of outputs) defines.add(`is_valid_${output.texname}`, output.texture ? 1 : 0);
        const key = defines.key();
        if (!this.mPass || key !== this.mPassKey) {
            this.mPass = ComputePass.create(this.device, { path: kShaderFile, defines });
            this.mPassKey = key;
        }

        const root = this.mPass.getRootVar();
        scene.bindShaderData(root);
        const constants = root["CB"];
        constants["gFrameDim"] = [destination.width, destination.height];
        constants["gThicknessModel"] = this.mThicknessModel;
        constants["gThickness"] = this.mThickness;
        constants["gBackgroundDistance"] = this.mBackgroundDistance;
        constants["gRoughnessBlur"] = this.mRoughnessBlur;
        constants["gOffscreen"] = this.mOffscreen;
        constants["gStrength"] = this.mStrength;
        constants["gEnvReflection"] = this.mEnvReflection ? 1 : 0;
        // As DeferredLighting: roughness 1 reads the env map's coarsest mip.
        constants["gEnvLodScale"] = environmentMap ? Math.max(0, environmentMap.texture.mipCount - 1) : 0;
        root["gVBuffer"] = vbuffer;
        root["gColor"] = color;
        root["gBackground"] = background;
        if (backgroundPosition) root["gBackgroundPosW"] = backgroundPosition;
        if (reflectionInput) root["gReflection"] = reflectionInput;
        root["gOutput"] = destination;
        for (const output of outputs) if (output.texture) root[output.texname] = output.texture;
        this.mPass.execute(context, destination.width, destination.height);
    }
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

registerRenderPass(kPassName, (device, properties) => new GlassRefraction(device, properties), {
    desc: "Screen-space refraction of StandardMaterial glass: Snell + slab shift, roughness blur, Fresnel, Beer-Lambert",
});
