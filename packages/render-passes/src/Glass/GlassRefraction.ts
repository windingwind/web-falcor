/**
 * GlassRefraction: see-through glass for transmissive surfaces in the raster pipeline. DeferredLighting shades glass
 * like an opaque surface (it scales the diffuse term by 1 - specularTransmission and evaluates no transmission of the
 * background), so glass reads as dark or mirror-like. This pass composites what lies behind the glass back in: the
 * view ray is refracted with Snell's law at the material's IoR and displaced through a slab of `thickness`; what it
 * shows is tinted by the transmission colour and Beer-Lambert absorption and mixed with reflected light by the exact
 * dielectric Fresnel reflectance.
 *
 * Where the background comes from (`backgroundSource`):
 *  - RayTraced (default): the pass traces the refracted ray itself through the scene's software BVH (SceneRayQuery
 *    traversal, as LidarScan and DeferredLighting's ray-traced shadows). Solid glass (no thin-surface flag, Material
 *    model) is followed through its own back faces and refracted out; past the glass the ray skips every transmissive
 *    triangle and the first opaque hit is shaded with the scene's analytic lights (ray-traced shadows, stopped by glass
 *    unless `shadowsThroughGlass`), env light and emission (GlassSceneRadiance.slangh). Rough glass traces a per-pixel
 *    turned cone of `roughRays` rays and a second dispatch (GlassRoughBlur.cs.slang) blurs the traced background by
 *    roughness * `roughnessBlur` pixels. This needs no glass-free G-buffer, so it works in any graph.
 *  - ScreenSpace: the batch-6 behaviour. The ray's offset is looked up in the `background` image (a glass-free frame
 *    the graph provides, default `color`) and blurred in pixels by roughness.
 * Where the reflection comes from (`reflectionSource`): RayTraced (default) traces the mirror ray the same way; EnvMap
 * is the batch-6 behaviour (the env map, or black). A connected `reflection` input overrides both.
 *
 * Glass pixels are found from material data: the V-buffer hit is rebuilt into the scene's ShadingData (the same
 * reconstruction as DeferredLighting) and a StandardMaterial with specularTransmission > 0 is glass, with that value
 * as its blend weight. The IoR and thin-surface flag come from the material header, the transmission colour (and
 * texture) and volume absorption from the material data, roughness and the normal-mapped normal from the material
 * instance. Every other pixel copies
 * `color` bit for bit. The path tracers handle glass by sampling the full BSDF (see docs/glass-refraction.md); this
 * pass is the one-bounce approximation for raster frames.
 *
 * Inputs : vbuffer (GBufferRaster / VBufferRaster vbuffer of the full scene, glass included),
 *          color (the lit frame; non-glass pixels pass through),
 *          background (optional, ScreenSpace only; the lit frame without the glass, e.g. DeferredLighting on a
 *          G-buffer whose clip buffer hides the glass instances; defaults to `color`, which then shows the glass's own
 *          shading through itself),
 *          backgroundPosW (optional, ScreenSpace only; world positions of that background, w = 0 for sky),
 *          reflection (optional; radiance arriving from the mirror direction, e.g. a screen-space reflection trace;
 *          overrides `reflectionSource`).
 * Outputs: dst (RGBA32Float), transmission (optional R32Float blend weight, 0 = untouched pixel), refractedPixel
 *          (optional RG32Float position in pixels, pixel centres at x + 0.5, of what the glass shows: the background
 *          sample in ScreenSpace, the projected first opaque hit in RayTraced).
 * The pass keeps no state between frames; it caches the env map's SH projection, a pure function of the env map.
 */

import {
    Buffer,
    ComputePass,
    FieldFlags,
    LightType,
    Properties,
    RenderPass,
    RenderPassReflection,
    ResourceBindFlags,
    ResourceFormat,
    MemoryType,
    SAMPLE_GENERATOR_UNIFORM,
    SampleGenerator,
    registerRenderPass,
    type EnvMap,
    type CompileData,
    type Device,
    type RenderContext,
    type RenderData,
    type Scene,
    type Texture,
} from "@web-falcor/falcor";
import { PropertyReader } from "../Utils/PropertyReader.js";
import { createPrincipledTablesBuffer } from "../RasterLighting/PrincipledTables.js";

/** Shading model of traced hits, as DeferredLighting's brdf property (render-fix step 8). */
const kGlassBrdf = { Material: 0, LambertGGX: 1 } as const;
import { kDefaultEnvOcclusionFade, kDefaultEnvOcclusionMaxRoughness } from "../RasterLighting/DeferredLighting.js";

const kPassName = "GlassRefraction";
const kShaderFile = "RenderPasses/Glass/GlassRefraction.cs.slang";
// DeferredLighting's SH9 projection of the env map, reused so a hit behind glass gets the same diffuse sky light as a
// surface DeferredLighting shades directly. One workgroup of kEnvShThreads threads; 9 float4 coefficients.
const kEnvShShaderFile = "RenderPasses/RasterLighting/EnvSH.cs.slang";
const kBlurShaderFile = "RenderPasses/Glass/GlassRoughBlur.cs.slang";
// Intermediate images of the rough-glass blur (GlassRefraction.cs.slang ROUGH_BLUR -> GlassRoughBlur.cs.slang).
const kBlurTextures = ["gBlurPartial", "gBlurFactor", "gBlurBackground"] as const;
const kEnvShThreads = 64;
const kEnvShCoefficients = 9;
const kEnvShStride = 16;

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
// Rays per rough glass pixel and direction in the ray-traced modes. The cone is turned per pixel and the blur averages
// 25 neighbours, so four rays already give a smooth frosted image; 16 only lowers the residual grain.
const kDefaultRoughRays = 4;
const kMaximumRoughRays = 16;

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

/** Where the light seen through the glass comes from. Values mirror kBackground* in GlassRefraction.cs.slang. */
export enum GlassBackgroundSource {
    /** Trace the refracted ray through the scene, skipping glass, and shade the first opaque hit (no extra input). */
    RayTraced = 0,
    /** Look the refracted ray up in the `background` image (batch-6 behaviour; default image `color`). */
    ScreenSpace = 1,
}

/** Where the light reflected by the glass comes from without a `reflection` input. Values mirror kReflection*. */
export enum GlassReflectionSource {
    /** Trace the mirror ray through the scene, skipping glass, and shade the first opaque hit; the env map on a miss. */
    RayTraced = 0,
    /** The env map along the mirror ray, or black (batch-6 behaviour). */
    EnvMap = 1,
}

/** How the depth of the glass is modelled. Values mirror kThickness* in GlassRefraction.cs.slang. */
export enum GlassThicknessModel {
    /** Thin for materials with the thin-surface flag, Slab otherwise. */
    Material = 0,
    /** An infinitely thin sheet: refraction does not displace the background (absorption still uses `thickness`). */
    Thin = 1,
    /** A parallel-sided slab of `thickness`: the background is displaced sideways by the refraction. */
    Slab = 2,
}

/** ScreenSpace only: what a refracted ray shows when its background sample leaves the frame. Values mirror kOffscreen* in the shader. */
export enum OffscreenFallback {
    /** The nearest pixel on the frame edge. */
    Clamp = 0,
    /** The scene env map along the ray (Clamp when the scene has no env map). */
    EnvMap = 1,
}

/** See-through glass composite for StandardMaterial glass; see the file comment. */
export class GlassRefraction extends RenderPass {
    /** Cycles Principled albedo tables (PrincipledTables.ts), owned by this pass, uploaded on first use. */
    private mPrincipledTables: Buffer | null = null;
    private mBackgroundSource = GlassBackgroundSource.RayTraced;
    private mReflectionSource = GlassReflectionSource.RayTraced;
    private mRoughRays = kDefaultRoughRays;
    private mThicknessModel = GlassThicknessModel.Material;
    private mThickness = kDefaultThickness;
    private mBackgroundDistance = kDefaultBackgroundDistance;
    private mRoughnessBlur = kDefaultRoughnessBlur;
    private mOffscreen = OffscreenFallback.Clamp;
    private mEnvReflection = true;
    /** Shadow rays of traced hits pass glass (true) or stop there (false, as DeferredLighting and PathTracer). */
    private mShadowsThroughGlass = false;
    /** Traced hits scale their SH sky light by the share of four rays that escape (false = unshadowed, as DeferredLighting). */
    private mSkyVisibility = true;
    /** Shading model of traced hits (render-fix step 8): DeferredLighting's brdf; "Material" = the scene BSDF. */
    private mBrdf: "Material" | "LambertGGX" = "Material";
    /** Scales every material's transmission weight; 0 bypasses the pass (dst = color bit for bit). */
    private mStrength = 1;
    /** Env-specular mirror-occlusion rule of traced hits; the same defaults and meaning as DeferredLighting's. */
    private mEnvSpecularOcclusionMaxRoughness = kDefaultEnvOcclusionMaxRoughness;
    private mEnvSpecularOcclusionFade = kDefaultEnvOcclusionFade;

    private mPass: ComputePass | null = null;
    private mPassKey = "";
    private readonly mSampleGenerator: SampleGenerator;
    private mEnvShPass: ComputePass | null = null;
    private mEnvShBuffer: Buffer | null = null;
    /** The env map mEnvShBuffer was projected from; a new env map is projected again. */
    private mEnvShSource: EnvMap | null = null;
    private mBlurPass: ComputePass | null = null;
    /** Intermediate images of the rough-glass blur, in kBlurTextures order; reallocated when the output size changes. */
    private mBlurTextures: Texture[] = [];

    constructor(device: Device, properties: Properties) {
        super(device);
        // The material BSDF evaluation takes a sample generator but draws no sample from it; the type only has to exist.
        this.mSampleGenerator = SampleGenerator.create(device, SAMPLE_GENERATOR_UNIFORM);
        this.setProperties(properties);
    }

    /** Validates the whole update before applying any of it; an invalid value throws and keeps the previous state. */
    override setProperties(properties: Properties): void {
        const reader = new PropertyReader(kPassName, properties);
        const backgroundSource = reader.enumeration("backgroundSource", this.mBackgroundSource, GlassBackgroundSource);
        const reflectionSource = reader.enumeration("reflectionSource", this.mReflectionSource, GlassReflectionSource);
        const roughRays = reader.integer("roughRays", this.mRoughRays, 1, kMaximumRoughRays);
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
        const shadowsThroughGlass = reader.boolean("shadowsThroughGlass", this.mShadowsThroughGlass);
        const skyVisibility = reader.boolean("skyVisibility", this.mSkyVisibility);
        const strength = reader.number("strength", this.mStrength, 0, 1);
        const envSpecularOcclusionMaxRoughness = reader.number("envSpecularOcclusionMaxRoughness", this.mEnvSpecularOcclusionMaxRoughness, 0, 1);
        const envSpecularOcclusionFade = reader.boolean("envSpecularOcclusionFade", this.mEnvSpecularOcclusionFade);
        const brdf = reader.enumeration("brdf", kGlassBrdf[this.mBrdf], kGlassBrdf) === kGlassBrdf.LambertGGX ? "LambertGGX" : "Material";
        reader.rejectUnknown();
        this.mBackgroundSource = backgroundSource;
        this.mReflectionSource = reflectionSource;
        this.mRoughRays = roughRays;
        this.mThicknessModel = thicknessModel;
        this.mThickness = thickness;
        this.mBackgroundDistance = backgroundDistance;
        this.mRoughnessBlur = roughnessBlur;
        this.mOffscreen = offscreen;
        this.mEnvReflection = envReflection;
        this.mShadowsThroughGlass = shadowsThroughGlass;
        this.mSkyVisibility = skyVisibility;
        this.mStrength = strength;
        this.mEnvSpecularOcclusionMaxRoughness = envSpecularOcclusionMaxRoughness;
        this.mEnvSpecularOcclusionFade = envSpecularOcclusionFade;
        this.mBrdf = brdf;
    }

    /** Every property, enums by name; feeding it back to setProperties is a no-op. */
    override getProperties(): Properties {
        return new Properties({
            backgroundSource: GlassBackgroundSource[this.mBackgroundSource]!,
            reflectionSource: GlassReflectionSource[this.mReflectionSource]!,
            roughRays: this.mRoughRays,
            thicknessModel: GlassThicknessModel[this.mThicknessModel]!,
            thickness: this.mThickness,
            backgroundDistance: this.mBackgroundDistance,
            roughnessBlur: this.mRoughnessBlur,
            offscreen: OffscreenFallback[this.mOffscreen]!,
            envReflection: this.mEnvReflection,
            shadowsThroughGlass: this.mShadowsThroughGlass,
            skyVisibility: this.mSkyVisibility,
            strength: this.mStrength,
            envSpecularOcclusionMaxRoughness: this.mEnvSpecularOcclusionMaxRoughness,
            envSpecularOcclusionFade: this.mEnvSpecularOcclusionFade,
            brdf: this.mBrdf,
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
        addInput("background", "ScreenSpace: lit frame without the glass (default: color)", true);
        addInput("backgroundPosW", "ScreenSpace: world position of the background (GBufferRaster posW; w = 0 for sky)", true);
        addInput("reflection", "Radiance arriving from the mirror direction (overrides reflectionSource)", true);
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
        this.mEnvShPass = null;
        this.mEnvShSource = null;
    }

    override execute(context: RenderContext, renderData: RenderData): void {
        const destination = renderData.getTexture("dst");
        const color = renderData.getTexture("color");
        const vbuffer = renderData.getTexture("vbuffer");
        if (!destination || !color || !vbuffer) return;
        const screenSpace = this.mBackgroundSource === GlassBackgroundSource.ScreenSpace;
        // The background inputs only feed the ScreenSpace lookup; RayTraced leaves them unbound.
        const background = (screenSpace ? renderData.getTexture("background") : undefined) ?? color;
        const backgroundPosition = screenSpace ? renderData.getTexture("backgroundPosW") : undefined;
        const reflectionInput = renderData.getTexture("reflection");
        const outputs = kOptionalOutputs.map((output) => ({ ...output, texture: renderData.getTexture(output.name) }));
        this.run(context, destination, color, vbuffer, background, backgroundPosition, reflectionInput, outputs);
    }

    private run(
        context: RenderContext,
        destination: Texture,
        color: Texture,
        vbuffer: Texture,
        background: Texture,
        backgroundPosition: Texture | undefined,
        reflectionInput: Texture | undefined,
        outputs: readonly ((typeof kOptionalOutputs)[number] & { texture: Texture | undefined })[],
    ): void {
        const screenSpace = this.mBackgroundSource === GlassBackgroundSource.ScreenSpace;
        const optionalInputs = [backgroundPosition, reflectionInput].filter((input): input is Texture => input !== undefined);
        validateInputSizes(destination, [color, vbuffer, background, ...optionalInputs]);
        if (!this.scene) {
            // Without a scene there is no material to identify glass by: every pixel is opaque.
            if (color.format === destination.format) context.copyTexture(destination, color);
            else context.blit(color, destination);
            return;
        }
        const scene = this.scene;
        // No transmissive material: every pixel passes through, so copy without running the kernel (byte-identical to the
        // input, as DeferredLighting was before the glass node; render-fix step 8 node contract).
        if (!scene.hasSpecularTransmission() && outputs.every((output) => !output.texture)) {
            if (color.format === destination.format) context.copyTexture(destination, color);
            else context.blit(color, destination);
            return;
        }
        const environmentMap = scene.getEnvMap();

        const tracesScene = !screenSpace || (this.mReflectionSource === GlassReflectionSource.RayTraced && !reflectionInput);
        // Lights and env light only shade the hits of traced rays; without tracing they stay out of the program.
        const useEnvLight = tracesScene && environmentMap !== null && scene.useEnvLight;
        const defines = scene.getSceneDefines().addAll({
            // Keep secondary-hit SkyVisibility loops inside GlassRefraction free of the 8-hit BLEND texture-sampling
            // loop so scenes with both BLEND and transmission (e.g. Scene 20) stay within Vulkan shader-compile budgets;
            // primary SkyVisibility / DeferredLighting / ForwardAlphaBlend still run with full SCENE_HAS_ALPHA_BLEND.
            SCENE_HAS_ALPHA_BLEND: 0,
            USE_ENV_MAP: environmentMap ? 1 : 0,
            TRACE_SCENE: tracesScene ? 1 : 0,
            USE_ENV_LIGHT: useEnvLight ? 1 : 0,
            SKY_VISIBILITY: this.mSkyVisibility ? 1 : 0,
            USE_ANALYTIC_LIGHTS: tracesScene && scene.useAnalyticLights ? 1 : 0,
            // render-fix step 8: traced hits shade as DeferredLighting (shared SkyVisibility.slangh).
            BRDF_MODEL: this.mBrdf === "LambertGGX" ? 1 : 0,
            USE_EMISSIVE: 1,
            HAS_FINITE_EMITTERS: scene.activeLights.some((light) => light.type >= LightType.Distant) ? 1 : 0,
            ROUGH_BLUR: screenSpace ? 0 : 1,
            is_valid_gBackgroundPosW: backgroundPosition ? 1 : 0,
            is_valid_gReflection: reflectionInput ? 1 : 0,
        });
        for (const output of outputs) defines.add(`is_valid_${output.texname}`, output.texture ? 1 : 0);
        defines.addAll(this.mSampleGenerator.getDefines());
        const key = defines.key();
        if (!this.mPass || key !== this.mPassKey) {
            this.mPass = ComputePass.create(this.device, { path: kShaderFile, defines });
            this.mPassKey = key;
        }
        if (useEnvLight && environmentMap) this.updateEnvSh(context, scene, environmentMap);

        const root = this.mPass.getRootVar();
        scene.bindShaderData(root);
        const constants = root["CB"];
        constants["gFrameDim"] = [destination.width, destination.height];
        constants["gBackgroundSource"] = this.mBackgroundSource;
        constants["gReflectionSource"] = this.mReflectionSource;
        constants["gRoughRays"] = this.mRoughRays;
        constants["gThicknessModel"] = this.mThicknessModel;
        constants["gThickness"] = this.mThickness;
        constants["gBackgroundDistance"] = this.mBackgroundDistance;
        constants["gRoughnessBlur"] = this.mRoughnessBlur;
        constants["gOffscreen"] = this.mOffscreen;
        constants["gStrength"] = this.mStrength;
        constants["gEnvReflection"] = this.mEnvReflection ? 1 : 0;
        constants["gShadowsThroughGlass"] = this.mShadowsThroughGlass ? 1 : 0;
        constants["gSkyVisibility"] = this.mSkyVisibility ? 1 : 0;
        constants["gEnvSpecOcclusionMaxRoughness"] = this.mEnvSpecularOcclusionMaxRoughness;
        constants["gEnvSpecOcclusionFade"] = this.mEnvSpecularOcclusionFade ? 1 : 0;
        // As DeferredLighting: roughness 1 reads the env map's coarsest mip.
        constants["gEnvLodScale"] = environmentMap ? Math.max(0, environmentMap.texture.mipCount - 1) : 0;
        root["gVBuffer"] = vbuffer;
        root["gColor"] = color;
        root["gBackground"] = background;
        if (backgroundPosition) root["gBackgroundPosW"] = backgroundPosition;
        if (reflectionInput) root["gReflection"] = reflectionInput;
        if (useEnvLight) root["gEnvSH"] = this.mEnvShBuffer!;
        if (useEnvLight && this.mSkyVisibility && this.mBrdf === "LambertGGX") root["gPrincipledTables"] = (this.mPrincipledTables ??= createPrincipledTablesBuffer(this.device));
        root["gOutput"] = destination;
        for (const output of outputs) if (output.texture) root[output.texname] = output.texture;
        const blurTextures = screenSpace ? [] : this.blurTextures(destination.width, destination.height);
        blurTextures.forEach((texture, i) => (root[kBlurTextures[i]!] = texture));
        this.mPass.execute(context, destination.width, destination.height);
        if (!screenSpace) this.executeRoughBlur(context, destination, blurTextures);
    }

    /** The blur's intermediate images at the output size (RGBA32Float, written by the main dispatch). */
    private blurTextures(width: number, height: number): Texture[] {
        const current = this.mBlurTextures[0];
        if (!current || current.width !== width || current.height !== height) {
            for (const texture of this.mBlurTextures) texture.destroy();
            const flags = ResourceBindFlags.ShaderResource | ResourceBindFlags.UnorderedAccess;
            this.mBlurTextures = kBlurTextures.map(() =>
                this.device.createTexture2D(width, height, ResourceFormat.RGBA32Float, 1, 1, undefined, flags),
            );
        }
        return this.mBlurTextures;
    }

    /** Second dispatch: rough glass pixels get their blurred traced background (GlassRoughBlur.cs.slang). */
    private executeRoughBlur(context: RenderContext, destination: Texture, blurTextures: readonly Texture[]): void {
        if (!this.mBlurPass) this.mBlurPass = ComputePass.create(this.device, { path: kBlurShaderFile });
        const root = this.mBlurPass.getRootVar();
        root["CB"]["gFrameDim"] = [destination.width, destination.height];
        blurTextures.forEach((texture, i) => (root[kBlurTextures[i]!] = texture));
        root["gOutput"] = destination;
        this.mBlurPass.execute(context, destination.width, destination.height);
    }

    /** Projects the env map onto SH9 (DeferredLighting's EnvSH shader) once per env map. */
    private updateEnvSh(context: RenderContext, scene: Scene, environmentMap: EnvMap): void {
        if (this.mEnvShBuffer && this.mEnvShSource === environmentMap) return;
        if (!this.mEnvShBuffer) {
            this.mEnvShBuffer = new Buffer(this.device, {
                size: kEnvShCoefficients * kEnvShStride,
                structSize: kEnvShStride,
                bindFlags: ResourceBindFlags.ShaderResource | ResourceBindFlags.UnorderedAccess,
                memoryType: MemoryType.DeviceLocal,
                name: "GlassRefraction::envSH",
            });
        }
        if (!this.mEnvShPass)
            this.mEnvShPass = ComputePass.create(this.device, { path: kEnvShShaderFile, defines: scene.getSceneDefines() });
        const root = this.mEnvShPass.getRootVar();
        scene.bindShaderData(root);
        root["gSH"] = this.mEnvShBuffer;
        this.mEnvShPass.execute(context, kEnvShThreads, 1);
        this.mEnvShSource = environmentMap;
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
    desc: "See-through StandardMaterial glass: Snell + slab shift, ray-traced or screen-space background and reflection, Fresnel, Beer-Lambert",
});
