/**
 * SubsurfaceScattering: screen-space subsurface scattering of the diffuse light on skin, wax and other translucent
 * materials. Light entering such a surface leaves it some distance away, which softens lighting detail, reddens shadow
 * terminators on skin and lets thin features glow. The pass spreads the diffuse light of the selected materials with the
 * Burley normalized diffusion profile (Christensen and Burley 2015), applied as a separable screen-space blur (Jimenez
 * et al., "Separable Subsurface Scattering", 2015); BurleyProfile.ts derives the kernel.
 *
 * Which materials scatter, and how far, comes from `profiles` (SubsurfaceProfiles.ts): material selectors with the
 * rules of CharacterStyleBindings (index, exact name, name fragment), so a character's skin materials are chosen by name.
 * The kernel is defined in world units and scaled to pixels by the view depth and the camera's vertical field of view.
 *
 * Three dispatches per frame:
 *  1. SubsurfaceSetup   : per pixel the profile (V-buffer material -> profile table), the view depth and the light to
 *                         spread (the diffuse light, divided by the albedo where `albedo` is connected and above its floor);
 *  2. SubsurfaceBlur    : the horizontal kernel;
 *  3. SubsurfaceResolve : the vertical kernel and the composite dst = color + strength x (scattered - diffuse).
 * Samples off scattering pixels, outside the frame or across a depth gap of the kernel's reach are rejected (they add
 * nothing), so silhouettes do not bleed and pixels that do not scatter keep `color` bit for bit.
 *
 * Inputs : color   (linear HDR lit colour; composited onto),
 *          diffuse (optional: the diffuse part of color, e.g. DeferredLighting.diffuse; default: all of color scatters),
 *          albedo  (optional: diffuse albedo, e.g. GBufferRaster.diffuseOpacity; demodulates the light before the blur),
 *          posW    (GBufferRaster posW; w = 0 without geometry),
 *          vbuffer (GBufferRaster / VBufferRaster; selects the material of each pixel).
 * Output : dst (RGBA32Float; alpha = color alpha).
 * Params : profiles (default none: the pass is the identity), strength (0 = identity), sampleCount (taps per axis).
 * Stateless: the output depends only on the inputs, the camera and the properties of the frame.
 */

import {
    ComputePass,
    Properties,
    RenderPass,
    RenderPassReflection,
    ResourceBindFlags,
    ResourceFormat,
    RuntimeError,
    registerRenderPass,
    type CompileData,
    type Device,
    type RenderContext,
    type RenderData,
    type Scene,
    type ShaderVar,
    type Texture,
} from "@web-falcor/falcor";
import { cameraFrame } from "../DepthOfField/DepthOfField.js";
import { addColorOutput, addTexInput, dummyTexture } from "../Stylize/StyleCommon.js";
import { PropertyReader } from "../Utils/PropertyReader.js";
import { SubsurfaceProfileBuffers, SubsurfaceProfiles, type SubsurfaceProfileTables } from "./SubsurfaceProfiles.js";

const kPassName = "SubsurfaceScattering";
const kSetupShader = "RenderPasses/SubsurfaceScattering/SubsurfaceSetup.cs.slang";
const kBlurShader = "RenderPasses/SubsurfaceScattering/SubsurfaceBlur.cs.slang";
const kResolveShader = "RenderPasses/SubsurfaceScattering/SubsurfaceResolve.cs.slang";

// Three taps (centre and both ends) is the smallest kernel; 63 per axis (126 per pixel) is far past the point where
// more taps change the result visibly, and bounds the cost. Jimenez et al. use 11 to 25 taps per axis.
const kMinimumSampleCount = 3;
const kMaximumSampleCount = 63;
// Reported as the view depth of background pixels; they never scatter, so the value only has to be finite.
const kFarDepth = 1e30;

// Working textures keep full float precision so pixels outside the scattering regions and constant regions stay exact.
const kSurfaceFormat = ResourceFormat.RG32Float;
const kLightFormat = ResourceFormat.RGBA32Float;

/** Textures the pass owns, sized to the frame. */
interface SubsurfaceTargets {
    /** r = view depth, g = profile index or -1 (SubsurfaceScattering.slang). */
    readonly surface: Texture;
    /** The light to spread, demodulated by the albedo when connected. */
    readonly irradiance: Texture;
    /** irradiance after the horizontal kernel. */
    readonly horizontal: Texture;
}

/** Optional inputs of one frame. */
interface OptionalInputs {
    readonly diffuse: Texture | undefined;
    readonly albedo: Texture | undefined;
}

/** Separable screen-space Burley subsurface scattering of selected materials; see the file comment. */
export class SubsurfaceScattering extends RenderPass {
    private mProfiles: SubsurfaceProfiles = SubsurfaceProfiles.kEmpty;
    /** Multiplies every profile's strength; 0 makes the pass the identity. */
    private mStrength = 1;
    // 25 taps per axis matches the largest kernels of Jimenez et al. and resolves the profile peak at character close-ups.
    private mSampleCount = 25;

    private readonly mProfileBuffers: SubsurfaceProfileBuffers;
    private mSetupPass: ComputePass | null = null;
    private mSetupDefines = "";
    private mBlurPass: ComputePass | null = null;
    private mResolvePass: ComputePass | null = null;
    private mTargets: SubsurfaceTargets | null = null;

    constructor(device: Device, properties: Properties) {
        super(device);
        this.mProfileBuffers = new SubsurfaceProfileBuffers(device);
        this.setProperties(properties);
    }

    /** Validates the whole update before applying any of it; an invalid value throws and keeps the previous state. */
    override setProperties(properties: Properties): void {
        const reader = new PropertyReader(kPassName, properties);
        const profiles = reader.structured("profiles", this.mProfiles, (value) => SubsurfaceProfiles.fromValue(value));
        const strength = reader.number("strength", this.mStrength, 0, 1);
        const sampleCount = reader.integer("sampleCount", this.mSampleCount, kMinimumSampleCount, kMaximumSampleCount);
        reader.rejectUnknown();
        // The kernel needs a centre tap and symmetric ends.
        if (sampleCount % 2 === 0) throw new Error(`${kPassName}: property 'sampleCount' must be odd, got ${sampleCount}`);
        this.mProfiles = profiles;
        this.mStrength = strength;
        this.mSampleCount = sampleCount;
    }

    /** Every property; feeding it back to setProperties is a no-op. */
    override getProperties(): Properties {
        return new Properties({ profiles: this.mProfiles.toValue(), strength: this.mStrength, sampleCount: this.mSampleCount });
    }

    /** Replaces the profiles (the programmatic equivalent of the `profiles` property). */
    setProfiles(profiles: SubsurfaceProfiles): void {
        this.mProfiles = profiles;
    }

    get profiles(): SubsurfaceProfiles {
        return this.mProfiles;
    }

    /** The CPU copy of the kernels uploaded by the last execute, one per profile binding. */
    get kernels(): SubsurfaceProfileBuffers["kernels"] {
        return this.mProfileBuffers.kernels;
    }

    /** Releases the working textures; the pass stays usable and recreates them on its next execute. */
    dispose(context: RenderContext): void {
        this.releaseTargets(context);
    }

    override reflect(compileData: CompileData): RenderPassReflection {
        const reflection = new RenderPassReflection();
        addTexInput(reflection, "color", "Linear HDR lit colour");
        addTexInput(reflection, "diffuse", "Diffuse part of color (e.g. DeferredLighting.diffuse); default: all of color", true);
        addTexInput(reflection, "albedo", "Diffuse albedo (e.g. GBufferRaster.diffuseOpacity) to demodulate the light", true);
        addTexInput(reflection, "posW", "World position (GBufferRaster posW; w = 0 without geometry)");
        reflection.addInput("vbuffer", "Visibility buffer (selects each pixel's material)").bindFlags(ResourceBindFlags.ShaderResource);
        addColorOutput(reflection, "dst", "Color with subsurface-scattered diffuse light", ...compileData.defaultTexDims);
        return reflection;
    }

    override execute(context: RenderContext, renderData: RenderData): void {
        const color = renderData.getTexture("color");
        const position = renderData.getTexture("posW");
        const vbuffer = renderData.getTexture("vbuffer");
        const destination = renderData.getTexture("dst");
        if (!color || !position || !vbuffer || !destination) return;
        if (!this.scene) throw new RuntimeError(`${kPassName}: requires a scene`);
        const optional: OptionalInputs = { diffuse: renderData.getTexture("diffuse"), albedo: renderData.getTexture("albedo") };
        validateInputSizes(destination, [color, position, vbuffer, optional.diffuse, optional.albedo]);

        // Resolving first reports a misspelt selector before anything is written.
        const tables = this.mProfileBuffers.update(this.scene, this.mProfiles, this.mSampleCount);
        const targets = this.prepareTargets(context, destination.width, destination.height);
        this.setup(context, this.scene, tables, color, position, vbuffer, optional, targets);
        this.blurHorizontally(context, this.scene, tables, targets);
        this.resolve(context, this.scene, tables, color, optional, targets, destination);
    }

    /** SubsurfaceSetup.cs.slang: profile, depth and light to spread per pixel. */
    private setup(
        context: RenderContext,
        scene: Scene,
        tables: SubsurfaceProfileTables,
        color: Texture,
        position: Texture,
        vbuffer: Texture,
        optional: OptionalInputs,
        targets: SubsurfaceTargets,
    ): void {
        // The V-buffer decode reads the scene, so the kernel follows the scene's defines.
        const defines = scene.getSceneDefines();
        if (!this.mSetupPass || defines.key() !== this.mSetupDefines) {
            this.mSetupPass = ComputePass.create(this.device, { path: kSetupShader, defines });
            this.mSetupDefines = defines.key();
        }
        const root = this.mSetupPass.getRootVar();
        scene.bindShaderData(root);
        const constants = root["CB"];
        constants["gFrameDim"] = [color.width, color.height];
        constants["gMaterialCount"] = tables.materialCount;
        constants["gStrength"] = this.mStrength;
        constants["gHasDiffuse"] = optional.diffuse ? 1 : 0;
        constants["gHasAlbedo"] = optional.albedo ? 1 : 0;
        bindCamera(constants["gCamera"], scene, color.height);
        root["gVBuffer"] = vbuffer;
        root["gPosW"] = position;
        root["gColor"] = color;
        root["gDiffuse"] = optional.diffuse ?? dummyTexture(this.device, `${kPassName}:diffuse`);
        root["gAlbedo"] = optional.albedo ?? dummyTexture(this.device, `${kPassName}:albedo`);
        root["gMaterialProfiles"] = tables.materialProfiles;
        root["gProfiles"] = tables.profiles;
        root["gSurface"] = targets.surface;
        root["gIrradiance"] = targets.irradiance;
        this.mSetupPass.execute(context, color.width, color.height);
    }

    /** SubsurfaceBlur.cs.slang: the horizontal kernel. */
    private blurHorizontally(context: RenderContext, scene: Scene, tables: SubsurfaceProfileTables, targets: SubsurfaceTargets): void {
        this.mBlurPass ??= ComputePass.create(this.device, { path: kBlurShader });
        const root = this.mBlurPass.getRootVar();
        const { width, height } = targets.horizontal;
        root["CB"]["gFrameDim"] = [width, height];
        bindCamera(root["CB"]["gCamera"], scene, height);
        root["gIrradiance"] = targets.irradiance;
        root["gSurface"] = targets.surface;
        root["gProfiles"] = tables.profiles;
        root["gTaps"] = tables.taps;
        root["gHorizontal"] = targets.horizontal;
        this.mBlurPass.execute(context, width, height);
    }

    /** SubsurfaceResolve.cs.slang: the vertical kernel and the composite. */
    private resolve(
        context: RenderContext,
        scene: Scene,
        tables: SubsurfaceProfileTables,
        color: Texture,
        optional: OptionalInputs,
        targets: SubsurfaceTargets,
        destination: Texture,
    ): void {
        this.mResolvePass ??= ComputePass.create(this.device, { path: kResolveShader });
        const root = this.mResolvePass.getRootVar();
        const constants = root["CB"];
        constants["gFrameDim"] = [destination.width, destination.height];
        constants["gStrength"] = this.mStrength;
        constants["gHasDiffuse"] = optional.diffuse ? 1 : 0;
        constants["gHasAlbedo"] = optional.albedo ? 1 : 0;
        bindCamera(constants["gCamera"], scene, destination.height);
        root["gHorizontal"] = targets.horizontal;
        root["gSurface"] = targets.surface;
        root["gColor"] = color;
        root["gDiffuse"] = optional.diffuse ?? dummyTexture(this.device, `${kPassName}:diffuse`);
        root["gAlbedo"] = optional.albedo ?? dummyTexture(this.device, `${kPassName}:albedo`);
        root["gProfiles"] = tables.profiles;
        root["gTaps"] = tables.taps;
        root["gDestination"] = destination;
        this.mResolvePass.execute(context, destination.width, destination.height);
    }

    /** The working textures for a frame size; reallocated only when the size changes. */
    private prepareTargets(context: RenderContext, width: number, height: number): SubsurfaceTargets {
        const current = this.mTargets;
        if (current && current.surface.width === width && current.surface.height === height) return current;
        this.releaseTargets(context);
        const create = (format: ResourceFormat): Texture =>
            this.device.createTexture2D(
                width,
                height,
                format,
                1,
                1,
                undefined,
                ResourceBindFlags.ShaderResource | ResourceBindFlags.UnorderedAccess,
            );
        this.mTargets = { surface: create(kSurfaceFormat), irradiance: create(kLightFormat), horizontal: create(kLightFormat) };
        return this.mTargets;
    }

    private releaseTargets(context: RenderContext): void {
        if (!this.mTargets) return;
        // Recorded commands may still reference the textures; submit before destroying them.
        context.submit();
        for (const texture of Object.values(this.mTargets)) texture.destroy();
        this.mTargets = null;
    }
}

/** Fills a SubsurfaceCamera shader struct from the scene camera for a frame `frameHeight` pixels high. */
function bindCamera(variable: ShaderVar, scene: Scene, frameHeight: number): void {
    const [position, forward] = cameraFrame(scene);
    variable["position"] = position;
    variable["pixelsPerUnitAtUnitDepth"] = frameHeight / (2 * Math.tan(0.5 * scene.camera.getFovY()));
    variable["forward"] = forward;
    variable["farDepth"] = kFarDepth;
}

/** Every connected input must match the output size: the kernels address all of them by the same pixel. */
function validateInputSizes(destination: Texture, inputs: readonly (Texture | undefined)[]): void {
    for (const input of inputs) {
        if (input && (input.width !== destination.width || input.height !== destination.height)) {
            throw new Error(
                `${kPassName}: an input is ${input.width}x${input.height} but the output is ${destination.width}x${destination.height}`,
            );
        }
    }
}

registerRenderPass(kPassName, (device, properties) => new SubsurfaceScattering(device, properties), {
    desc: "Screen-space Burley subsurface scattering of the diffuse light of materials selected by name",
});
