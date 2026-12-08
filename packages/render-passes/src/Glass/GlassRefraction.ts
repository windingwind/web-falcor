/**
 * GlassRefraction: explicit optional ray-traced glass node for transmissive surfaces in the raster pipeline
 * (`ForwardTranslucency` fed by `SceneColorPyramid` is the default raster glass path; `GlassRefraction` is never
 * auto-selected, D141 A). DeferredLighting shades glass like an opaque surface (it scales the diffuse term by
 * 1 - specularTransmission and evaluates no transmission of the background), so glass reads as dark or mirror-like.
 * This pass composites what lies behind the glass back in: the view ray is refracted with Snell's law at the
 * material's IoR and displaced through a slab of `thickness`; what it shows is tinted by the transmission colour and
 * Beer-Lambert absorption and mixed with reflected light by the exact dielectric Fresnel reflectance.
 *
 * GlassSurfaceSetup decodes each front interface; GlassTransport records primary intersections. GlassReceiverShading shades the opaque receivers
 * and records sharp base and coat hits. GlassSharpHitLighting shades those hits
 * from the same scene snapshot. GlassRefractionResolve combines the base and coat terms in ray order.
 *
 * Where the background comes from (`backgroundSource`):
 *  - RayTraced (default): the pass traces the refracted ray itself through the scene's software BVH (SceneRayQuery
 *    traversal, as LidarScan and DeferredLighting's ray-traced shadows). Solid glass (no thin-surface flag, Material
 *    model) is followed through its own back faces and refracted out; past the glass the ray skips every transmissive
 *    triangle and the first opaque hit is shaded with the scene's analytic lights (ray-traced shadows, stopped by glass
 *    unless `shadowsThroughGlass`), env light and emission (GlassSceneRadiance.slangh). Rough glass traces a per-pixel
 *    turned cone of `roughRays` rays and the GlassRoughBlur graph node blurs the traced background by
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
 * EnvPrefilterPass supplies the SH projection and glossy cubemap through the graph's environment inputs.
 */

import {
    validateHistoricalControl,
    validateSkyReceiver,
    reflectSkyClip,
    bindSkyClip,
    readSkySampling,
    readSkyControl,
    validateSkyControl,
    type SkyControl,
    type SkySamplingProperties,
    DirectionalOcclusion,
    bindEnvironment,
    environmentSampler,
    readEnvironment,
    readEnvironmentImportance,
    reflectEnvironment,
    reflectEnvironmentImportance,
    skySamplingModeOf,
    validateEnvironment,
    validateEnvironmentImportance,
    type EnvironmentInputs,
} from "../RasterLighting/EnvironmentInputs.js";
import {
    ComputePass,
    FieldFlags,
    Properties,
    RenderPass,
    RenderPassReflection,
    ResourceBindFlags,
    ResourceFormat,
    RuntimeError,
    SAMPLE_GENERATOR_UNIFORM,
    SampleGenerator,
    registerRenderPass, createPass, DefineList, FieldType, type PassExpansion, type SubgraphSpec,
    type CompileData,
    type Device,
    type RenderContext,
    type RenderData,
    type Scene,
    type Texture,
} from "@web-falcor/falcor";
import { PropertyReader } from "../Utils/PropertyReader.js";

const kRemovedProperties: Record<string, string> = {
    brdf: "A211 phase 4: the unified material BSDF is the only model (the 'Material' / 'LambertGGX' choice and the BRDF_MODEL permutation are removed); remove this property.",
};

const kPassName = "GlassRefraction";
const kShaderFile = "RenderPasses/Glass/GlassTransport.cs.slang";
const kBlurShaderFile = "RenderPasses/Glass/GlassRoughBlur.cs.slang";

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

/** Where the light seen through the glass comes from. Values mirror kBackground* in GlassTransport.cs.slang. */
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

/** How the depth of the glass is modelled. Values mirror kThickness* in GlassTransport.cs.slang. */
export enum GlassThicknessModel {
    /** Thin for materials with the thin-surface flag, Slab otherwise. */
    Material = 0,
    /** An infinitely thin sheet: refraction does not displace the background (absorption still uses `thickness`). */
    Thin = 1,
    /** A parallel-sided slab of `thickness`: the background is displaced sideways by the refraction. */
    Slab = 2,
}

/** How a glTF BLEND (alpha < 1) surface met by a traced glass ray is treated. Values mirror GLASS_BLEND_STOCHASTIC in the shader. */
export enum GlassAlphaBlendRays {
    /** The ray passes the surface with probability 1 - alpha (a null event, as Cycles' transparent closure, Mitsuba's mask and pbrt's alpha test) and otherwise hits it; unbiased, needs accumulated frames. */
    Stochastic = 0,
    /** The surface is an opaque hit whatever its alpha (alpha-test cut-outs still apply): the behaviour before A485. */
    Cutout = 1,
}

/** ScreenSpace only: what a refracted ray shows when its background sample leaves the frame. Values mirror kOffscreen* in the shader. */
export enum OffscreenFallback {
    /** The nearest pixel on the frame edge. */
    Clamp = 0,
    /** The scene env map along the ray (Clamp when the scene has no env map). */
    EnvMap = 1,
}

/** See-through glass composite for StandardMaterial glass; see the file comment. */
abstract class GlassSettings extends RenderPass {
    protected legacyDiffuseDirections = false;
    protected skyGridSize = 4;
    protected envSpecularOcclusion: SkyControl = "On";
    protected skySampling: SkySamplingProperties = { skySpecularSamples: 256, skySpecularSeed: 0 };
    protected requirePrefiltered = false;
    protected cubeSampler?: ReturnType<typeof environmentSampler>;
    protected mBackgroundSource = GlassBackgroundSource.RayTraced;
    protected mReflectionSource = GlassReflectionSource.RayTraced;
    protected mRoughRays = kDefaultRoughRays;
    protected mThicknessModel = GlassThicknessModel.Material;
    protected mThickness = kDefaultThickness;
    protected mBackgroundDistance = kDefaultBackgroundDistance;
    protected mRoughnessBlur = kDefaultRoughnessBlur;
    protected mOffscreen = OffscreenFallback.Clamp;
    protected mAlphaBlendRays = GlassAlphaBlendRays.Stochastic;
    /** Frame clock of the stochastic BLEND pass-through draws; advances per traced execution so accumulated frames decorrelate. */
    protected mBlendFrame = 0;
    protected mEnvReflection = true;
    /** Shadow rays of traced hits pass glass (true) or stop there (false, as DeferredLighting and PathTracer). */
    protected mShadowsThroughGlass = false;
    /** Traced hits scale their SH sky light by the share of four rays that escape (false = unshadowed, as DeferredLighting). */
    protected mSkyVisibility = true;
    /** Scales every material's transmission weight; 0 bypasses the pass (dst = color bit for bit). */
    protected mStrength = 1;

    protected useReflectionInput = false;
    protected mPass: ComputePass | null = null;
    protected mPassKey = "";
    protected readonly mSampleGenerator: SampleGenerator;

    constructor(device: Device, properties: Properties) {
        super(device);
        // The material BSDF evaluation takes a sample generator but draws no sample from it; the type only has to exist.
        this.mSampleGenerator = SampleGenerator.create(device, SAMPLE_GENERATOR_UNIFORM);
        this.setProperties(properties);
    }

    /** Validates the whole update before applying any of it; an invalid value throws and keeps the previous state. */
    override setProperties(properties: Properties): void {
        for (const [key, hint] of Object.entries(kRemovedProperties)) {
            if (properties.has(key)) throw new Error(`${kPassName}: removed property '${key}' (${hint})`);
        }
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
        const alphaBlendRays = reader.enumeration("alphaBlendRays", this.mAlphaBlendRays, GlassAlphaBlendRays);
        const envReflection = reader.boolean("envReflection", this.mEnvReflection);
        const shadowsThroughGlass = reader.boolean("shadowsThroughGlass", this.mShadowsThroughGlass);
        const skyVisibility = reader.boolean("skyVisibility", this.mSkyVisibility);
        const strength = reader.number("strength", this.mStrength, 0, 1);
        reader.number("envSpecularOcclusionMaxRoughness", 1, 0, 1);
        reader.boolean("envSpecularOcclusionFade", false);
        const importedDirection = reader.enumeration("directionalOcclusion", DirectionalOcclusion.BentNormal, DirectionalOcclusion);
        const legacyDiffuseDirections = reader.boolean("legacyDiffuseDirections",
            properties.has("directionalOcclusion") ? importedDirection === DirectionalOcclusion.Legacy : this.legacyDiffuseDirections);
        const skyGridSize = reader.integer("skyGridSize", this.skyGridSize, 1, 32);
        const requirePrefiltered = reader.boolean("requirePrefiltered", this.requirePrefiltered);
        const skySampling = readSkySampling(reader, this.skySampling);
        const envSpecularOcclusion = readSkyControl("GlassRefraction", reader, properties, this.envSpecularOcclusion);
        const currentReflectionInput = this.useReflectionInput;
        const reflectionInput = (this instanceof GlassTransport || this instanceof LegacyGlassTrace) ? reader.boolean("useReflectionInput", currentReflectionInput) : false;
        reader.rejectUnknown();
        if (this.useReflectionInput !== reflectionInput) this.requestRecompile();
        this.useReflectionInput = reflectionInput;
        if (skySamplingModeOf(skySampling) !== skySamplingModeOf(this.skySampling)) this.requestRecompile();
        this.skySampling = skySampling;
        if (envSpecularOcclusion !== this.envSpecularOcclusion) this.requestRecompile();
        this.envSpecularOcclusion = envSpecularOcclusion;
        if (requirePrefiltered !== this.requirePrefiltered) this.requestRecompile();
        if (legacyDiffuseDirections !== this.legacyDiffuseDirections) this.requestRecompile();
        this.legacyDiffuseDirections = legacyDiffuseDirections;
        this.skyGridSize = skyGridSize;
        this.requirePrefiltered = requirePrefiltered;
        if (roughRays !== this.mRoughRays || backgroundSource !== this.mBackgroundSource || alphaBlendRays !== this.mAlphaBlendRays) this.requestRecompile();
        this.mAlphaBlendRays = alphaBlendRays;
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

    }

    /** Every property, enums by name; feeding it back to setProperties is a no-op. */
    override getProperties(): Properties {
        return new Properties({
            ...this.skySampling,
            ...(this.legacyDiffuseDirections && { legacyDiffuseDirections: true }),
            ...(this.envSpecularOcclusion === "Off" && { envSpecularOcclusion: "Off" }),
            skyGridSize: this.skyGridSize,
            requirePrefiltered: this.requirePrefiltered,
            backgroundSource: GlassBackgroundSource[this.mBackgroundSource]!,
            reflectionSource: GlassReflectionSource[this.mReflectionSource]!,
            roughRays: this.mRoughRays,
            thicknessModel: GlassThicknessModel[this.mThicknessModel]!,
            thickness: this.mThickness,
            backgroundDistance: this.mBackgroundDistance,
            roughnessBlur: this.mRoughnessBlur,
            offscreen: OffscreenFallback[this.mOffscreen]!,
            alphaBlendRays: GlassAlphaBlendRays[this.mAlphaBlendRays]!,
            envReflection: this.mEnvReflection,
            shadowsThroughGlass: this.mShadowsThroughGlass,
            skyVisibility: this.mSkyVisibility,
            strength: this.mStrength,

        });
    }

    override validateGraph(name: string): void {
        validateSkyControl("GlassRefraction", name, this.envSpecularOcclusion);
        if (this.legacyDiffuseDirections) validateHistoricalControl("GlassRefraction", name, "legacyDiffuseDirections");
    }

    override compile(_ctx: RenderContext, data: CompileData): void {
        validateSkyReceiver("GlassRefraction", data, this.scene);
        validateEnvironment("GlassRefraction", data, this.device, this.requirePrefiltered);
        validateEnvironmentImportance("GlassRefraction", data, skySamplingModeOf(this.skySampling));
    }

    override reflect(compileData: CompileData): RenderPassReflection {
        const reflection = new RenderPassReflection();
        reflectSkyClip(reflection);
        reflectEnvironment(reflection, compileData, this.device, this.requirePrefiltered);
        reflectEnvironmentImportance(reflection, skySamplingModeOf(this.skySampling));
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
    }

}

const receiverKeys = new Set(["skyVisibility","shadowsThroughGlass","legacyDiffuseDirections",
    "directionalOcclusion","skyGridSize","skySpecularSamples","skySpecularSeed","envSpecularOcclusion",
    "envSpecularOcclusionMaxRoughness","envSpecularOcclusionFade"]);
function memberSettings(p: Properties, receiver: boolean): Properties {
    return new Properties(Object.fromEntries(Object.entries(p.toJSON()).filter(([k]) =>
        k === "requirePrefiltered" || k === "skySpecularSampling" || receiverKeys.has(k) === receiver)));
}

const surfaceKeys = ["thickness","thicknessModel","strength"];
function selectGlassProperties(p:Properties, keys:readonly string[]): Properties {
    return new Properties(Object.fromEntries(Object.entries(p.toJSON()).filter(([k])=>keys.includes(k))));
}

export class GlassRefraction extends GlassSettings {
    private trace?: GlassTransport;
    private surface?: GlassSurfaceSetup;
    private receiver?: GlassReceiverShading;

    override setProperties(properties: Properties): void {
        super.setProperties(properties);
        this.trace?.setProperties(memberSettings(properties,false));
        this.receiver?.setProperties(memberSettings(properties,true));
    }

    override getProperties(): Properties {
        if (!this.trace) return super.getProperties();
        const {useReflectionInput, ...settings} = this.trace.getProperties().toJSON();
        return new Properties({...this.receiver?.getProperties().toJSON(), ...settings,...this.surface?.getProperties().toJSON()});
    }

    override validateGraph(name: string): void {
        if (this.receiver) this.receiver.validateGraph(name);
        else super.validateGraph(name);
    }

    /**
     * Returns a declarative, editable `SubgraphSpec` snapshot of this `GlassRefraction`'s expanded member passes,
     * edges, and public outputs (`dst`, `transmission`, `refractedPixel`). Pair with `graph.detachPassGroup(id)` to
     * edit/rewire the expanded member passes directly inside the parent `RenderGraph` (A424 / N4).
     */
    getSubgraphSpec(id = "Glass"): SubgraphSpec {
        const spec = this.expandGraph(id, () => {});
        spec.configure(new Set());
        return {
            passes: spec.passes.map(([name, pass]) => ({
                name,
                type: pass.type || pass.constructor.name,
                properties: pass.getProperties().toJSON(),
            })),
            edges: spec.edges.map(([s, d]) => [s, d] as const),
            outputs: { ...spec.outputs },
        };
    }

    override expandGraph(id: string, changed: () => void, imported?: ReadonlyMap<string, RenderPass>): PassExpansion {
        const surfaceId = id+"__SurfaceSetup";
        const receiverId = id + "__ReceiverShading";
        const lightingId = id + "__SharpHitLighting", resolveId = id + "__Resolve", blurId = id + "__RoughBlur";
        const member = (name: string, type: string, props: Record<string, unknown>) => {
            const node = name === id && imported?.get(id)?.type === "GlassRefractionTrace" ? undefined : imported?.get(name);
            if (node && node.type !== type) throw new RuntimeError(`GlassMigrationError: '${name}' must be ${type}.`);
            return node ?? createPass(this.device, type, props);
        };
        const props = this.getProperties();
        const surface = this.surface = member(surfaceId,"GlassSurfaceSetup",selectGlassProperties(props,surfaceKeys).toJSON()) as GlassSurfaceSetup;
        const receiver = member(receiverId,"GlassReceiverShading",memberSettings(props,true).toJSON()) as GlassReceiverShading;
        this.receiver = receiver;
        const trace = member(id, "GlassTransport", memberSettings(props,false).toJSON()) as GlassTransport;
        this.trace = trace;
        trace.surface = surface;
        trace.receiver = receiver;
        const settings = () => trace.getProperties();
        let traced = settings().getOpt("backgroundSource") === "RayTraced";
        let required = settings().get("requirePrefiltered", false);
        let sampling = settings().get("skySpecularSampling", "Auto");
        const lighting = member(lightingId, "GlassSharpHitLighting", {requirePrefiltered:required});
        const resolve = member(resolveId, "GlassRefractionResolve", {tracedBackground:traced});
        let blur = imported?.get(blurId);
        let reflectionConnected: boolean = imported ? trace.getProperties().get("useReflectionInput", false) : false;
        const spec: PassExpansion = {
            passes: [], edges: [], inputs: {}, outputs: {},
            group: {members:[surfaceId,id,receiverId,lightingId,resolveId], extent:[64,64], order:"row-major"},
            configure: connected => {
                const state = settings();
                const background = state.getOpt("backgroundSource") === "RayTraced";
                const prefiltered = state.get("requirePrefiltered",false);
                const nextSampling = state.get("skySpecularSampling","Auto");
                if (traced !== background) resolve.setProperties(new Properties({tracedBackground:background}));
                if (required !== prefiltered) {
                    const profile = new Properties({requirePrefiltered:prefiltered});
                    receiver.setProperties(profile);
                    lighting.setProperties(profile);
                }
                if (sampling !== nextSampling) {
                    receiver.setProperties(new Properties({skySpecularSampling:nextSampling}));
                }
                traced = background;
                required = prefiltered;
                sampling = nextSampling;
                const reflection = connected.has("reflection");
                if (reflectionConnected !== reflection) {
                    trace.setProperties(new Properties({useReflectionInput:reflection}));
                    reflectionConnected = reflection;
                }
                spec.passes = [[surfaceId,surface],[id,trace],[receiverId,receiver],[lightingId,lighting],[resolveId,resolve]];
                spec.edges = [[surfaceId+".surfaces",id+".surfaces"],[id+".receiverHits",receiverId+".receiverHits"],
                    [receiverId+".records",lightingId+".records"],[receiverId+".records",resolveId+".records"],
                    [lightingId+".litHits",resolveId+".litHits"]];
                if (traced) {
                    blur ??= member(blurId,"GlassRoughBlur",{});
                    spec.passes.push([blurId,blur]);
                    spec.edges.push([resolveId+".dst",blurId+".sharp"]);
                    for (const field of blurFields) spec.edges.push([resolveId+"."+field,blurId+"."+field]);
                }
                for (const port of ["vbuffer","color","background","backgroundPosW","reflection","clipBuffer","envPrefiltered","envIrradianceSH","envImportance"])
                    spec.inputs[port] = [id+"."+port];
                spec.inputs.vbuffer = [surfaceId+".vbuffer"];
                spec.inputs.color!.push(resolveId+".color");
                if (!traced && !connected.has("background")) spec.inputs.color!.push(id+".background");
                for (const port of ["envPrefiltered","envIrradianceSH","clipBuffer"]) spec.inputs[port]!.push(receiverId+"."+port,lightingId+"."+port);
                spec.inputs.envImportance!.push(receiverId+".envImportance");
                spec.outputs = {dst:(traced ? blurId : resolveId)+".dst", transmission:resolveId+".transmission",
                    refractedPixel:resolveId+".refractedPixel"};
            },
        };
        if (imported?.get(id)?.type === "GlassRefractionTrace") spec.previousLayout = () => {
            const hasReceiver = imported.has(receiverId);
            const members = [id,...(hasReceiver?[receiverId]:[]),lightingId,resolveId];
            const passes: [string,RenderPass][] = [...members,...(traced?[blurId]:[])].map(n=>[n,imported.get(n)!]);
            const prev: PassExpansion = {...spec,passes, group:{...spec.group,members},
                inputs:{...spec.inputs,vbuffer:[id+".vbuffer"]},edges:spec.edges.filter(([src])=>src!==surfaceId+".surfaces")};
            if (!hasReceiver) {
                prev.inputs = Object.fromEntries(Object.entries(prev.inputs).map(([k,v])=>[k,v.filter(x=>!x.startsWith(receiverId+"."))]));
                prev.edges = prev.edges.filter(([,dst])=>dst!==receiverId+".receiverHits").map(([src,dst])=>[src===receiverId+".records" ? id+".records" : src,dst]);
            }
            return prev;
        };
        trace.onTopologyChanged = changed;
        return spec;
    }

    override execute(): never { throw new RuntimeError("GlassMigrationError: expand GlassRefraction at graph insertion."); }
}

const tilePixels = 64 * 64;
const blurFields = ["blurPartial","blurFactor","blurBackground"] as const;
const bufferFlags = ResourceBindFlags.ShaderResource | ResourceBindFlags.UnorderedAccess;

function recordBytes(rays: number): number { return tilePixels * (96 + 480 * rays); }
function litBytes(rays: number): number { return tilePixels * 64 * rays; }

// A node reuses its parameter block across tiles. Scene data is fixed for one
// RenderGraph.execute, while the origin and tile-local bindings remain per dispatch.
function bindGlassScene(scene: Scene, pass: ComputePass, data: RenderData, nodeName: string): void {
    const key = "GlassSceneBinding:" + nodeName;
    if (data.executionDictionary.get(key) === pass) return;
    scene.bindShaderData(pass.getRootVar());
    data.executionDictionary.set(key, pass);
}

function checkBufferCapacity(device: Device, field: string, bytes: number): void {
    const limit = Math.min(device.limits.maxBufferSize,device.limits.maxStorageBufferBindingSize);
    if (bytes > limit) throw new RuntimeError(`GlassCapacityExceeded: ${field} requires ${bytes} bytes, limit ${limit}.`);
}

function groupCheck(data: CompileData, id: string, index: number): void {
    const group = data.tileGroup;
    if (group?.members.length !== 5 || group.members[index] !== id || group.extent[0] !== 64 || group.extent[1] !== 64)
        throw new RuntimeError(`GlassTileScopeMismatch: '${id}' requires its 64x64 SurfaceSetup, Transport, ReceiverShading, Lighting, Resolve group.`);
}

function inputRays(data: CompileData, fieldName: "receiverHits" | "records" = "records"): number {
    const compact = fieldName === "receiverHits";
    const field = data.connectedResources?.getField(fieldName);
    const type = compact ? "GlassTransport" : "GlassReceiverShading";
    if (!field) throw new RuntimeError(`GlassMissingEdge: required '${fieldName}' from ${type}.`);
    const rays = (field.width / tilePixels - 96) / (compact ? 64 : 480);
    if (field.type_ !== FieldType.RawBuffer || !Number.isInteger(rays) || rays < 1 || rays > 16)
        throw new RuntimeError(`GlassRecordLayoutMismatch: invalid ${fieldName} width ${field.width}.`);
    const src = data.inputSource?.(fieldName);
    if (src?.type !== type || src.field !== fieldName || src.owner !== data.tileGroup?.members[compact ? 1 : 2])
        throw new RuntimeError(`GlassProducerMismatch: ${fieldName} must come from this group's ${type}.`);
    return rays;
}

/** Decode the visible glass interface into seven 16-byte lanes per tile pixel. */
class GlassSurfaceSetup extends RenderPass {
    private thicknessModel = GlassThicknessModel.Material;
    private strength = 1;
    private thickness = kDefaultThickness;
    private pass?: ComputePass;
    private key?: string;

    constructor(device: Device, properties: Properties) {
        super(device);
        this.setProperties(properties);
    }

    override setProperties(properties: Properties): void {
        const reader = new PropertyReader("GlassSurfaceSetup", properties);
        const model = reader.enumeration("thicknessModel", this.thicknessModel, GlassThicknessModel);
        const thickness = reader.number("thickness", this.thickness, 0, kMaximumThickness);
        const strength = reader.number("strength", this.strength, 0, 1);
        reader.rejectUnknown();
        this.thicknessModel = model;
        this.thickness = thickness;
        this.strength = strength;
    }

    override getProperties(): Properties {
        return new Properties({ thicknessModel: GlassThicknessModel[this.thicknessModel], thickness: this.thickness, strength: this.strength });
    }

    override reflect(): RenderPassReflection {
        const r = new RenderPassReflection();
        r.addInput("vbuffer", "Front surface hit and barycentrics").bindFlags(ResourceBindFlags.ShaderResource);
        r.addOutput("surfaces", "Glass front interface, seven uint4 lanes per tile pixel")
            .rawBuffer(tilePixels * 112).bindFlags(bufferFlags).flags(FieldFlags.TileLocal);
        return r;
    }

    override compile(_ctx: RenderContext, data: CompileData): void {
        if (data.tileGroup?.extent[0] !== 64 || data.tileGroup.extent[1] !== 64 || data.tileGroup.members[0] !== this.name)
            throw new RuntimeError("GlassTileScopeMismatch: GlassSurfaceSetup must start its 64x64 tile group.");
        const front = data.connectedResources?.getField("vbuffer");
        if (front && (front.type_ !== FieldType.Texture2D || front.format_ !== ResourceFormat.RGBA32Uint ||
            (front.width !== 0 && front.width !== data.defaultTexDims[0]) ||
            (front.height !== 0 && front.height !== data.defaultTexDims[1])))
            throw new RuntimeError("GlassSurfaceSetup: vbuffer must be a frame-sized RGBA32Uint texture.");
        checkBufferCapacity(this.device, this.name + ".surfaces", tilePixels * 112);
    }

    override execute(ctx: RenderContext, data: RenderData): void {
        const tile = data.tile!;
        const scene = this.scene;
        const active = scene?.hasSpecularTransmission();
        const defines = active ? scene!.getSceneDefines() : new DefineList().add("GLASS_EMPTY", 1);
        const key = defines.key();
        if (!this.pass || key !== this.key) {
            this.pass = ComputePass.create(this.device, {path: "RenderPasses/Glass/GlassSurfaceSetup.cs.slang", defines});
            this.key = key;
        }
        const root = this.pass.getRootVar();
        root["gSurfaces"] = data.getBuffer("surfaces")!;
        if (active) {
            bindGlassScene(scene!,this.pass,data,this.name);
            root["CB"]["gTileOrigin"] = tile.origin;
            root["CB"]["gFrameDim"] = data.defaultTexDims;
            root["CB"]["gThicknessModel"] = this.thicknessModel;
            root["CB"]["gThickness"] = this.thickness;
            root["CB"]["gStrength"] = this.strength;
            root["gVBuffer"] = data.getTexture("vbuffer")!;
        }
        this.pass.execute(ctx, tile.width, tile.height);
    }
}

/** Old exports instantiate this tag before restorePassGroup rewires the graph. */
class LegacyGlassTrace extends GlassSettings {
    override compile(): never { throw new RuntimeError("GlassMigrationError: restore the GlassRefraction group before compiling its legacy Trace."); }
    override execute(): never { throw new RuntimeError("GlassMigrationError: a legacy Trace cannot dispatch."); }
}

class GlassTransport extends GlassSettings {
    surface?: GlassSurfaceSetup;
    receiver?: GlassReceiverShading;
    override validateGraph(name: string): void {
        if (this.receiver) this.receiver.validateGraph(name);
        else super.validateGraph(name);
    }
    onTopologyChanged?: () => void;
    override setProperties(properties: Properties): void {
        const oldBackground = this.mBackgroundSource, oldProfile = this.requirePrefiltered, oldSampling = skySamplingModeOf(this.skySampling);
        super.setProperties(properties);
        this.surface?.setProperties(selectGlassProperties(properties,surfaceKeys));
        // Old scripts address the first member by the public glass name.
        if (this.receiver && Object.keys(properties.toJSON()).some(k=>receiverKeys.has(k) || k === "skySpecularSampling"))
            this.receiver.setProperties(memberSettings(properties,true));
        if (oldBackground !== this.mBackgroundSource || oldProfile !== this.requirePrefiltered || oldSampling !== skySamplingModeOf(this.skySampling))
            this.onTopologyChanged?.();
    }

    override getProperties(): Properties {
        const authored = memberSettings(super.getProperties(),false).toJSON();
        for (const key of surfaceKeys) delete authored[key];
        const p = new Properties(authored);
        p.set("useReflectionInput",this.useReflectionInput);
        return p;
    }

    override reflect(data: CompileData): RenderPassReflection {
        if (data.inputSource) {
            const limits = this.device.limits;
            checkBufferCapacity(this.device,this.name+".receiverHits",tilePixels * (96 + 64 * this.mRoughRays));
            const groups = 64 * 4 * this.mRoughRays;
            if (groups > limits.maxComputeWorkgroupsPerDimension)
                throw new RuntimeError(`GlassCapacityExceeded: ${this.name} needs ${groups} Lighting workgroups.`);
            if (data.defaultTexDims.some(size => size > limits.maxTextureDimension2D))
                throw new RuntimeError(`GlassCapacityExceeded: ${this.name} frame exceeds maxTextureDimension2D.`);
        }
        const original = super.reflect(data);
        const r = new RenderPassReflection();
        for (const field of original.fields) if (field.isInput() && field.name_ !== "vbuffer") r.fields.push(field);
        r.addInput("surfaces","Decoded front glass interface").rawBuffer(tilePixels*112).bindFlags(ResourceBindFlags.ShaderResource);
        r.addOutput("receiverHits","Tile-local receiver intersections and primary glass headers")
            .rawBuffer(tilePixels * (96 + 64 * this.mRoughRays)).bindFlags(bufferFlags).flags(FieldFlags.TileLocal);
        return r;
    }

    override compile(ctx: RenderContext, data: CompileData): void {
        super.compile(ctx,data);
        groupCheck(data,this.name,1);
        const src = data.inputSource?.("surfaces");
        if (src?.owner !== data.tileGroup?.members[0] || src?.type !== "GlassSurfaceSetup" || src.field !== "surfaces")
            throw new RuntimeError("GlassProducerMismatch: GlassTransport requires its GlassSurfaceSetup.surfaces.");
        const field = data.connectedResources?.getField("surfaces");
        if (field?.type_ !== FieldType.RawBuffer || field.width !== tilePixels*112)
            throw new RuntimeError("GlassRecordLayoutMismatch: GlassTransport requires seven uint4 lanes per tile pixel.");
        const hasReflection = !!data.connectedResources?.getField("reflection");
        if (hasReflection !== this.useReflectionInput)
            throw new RuntimeError(`GlassMissingEdge: ${this.name}.reflection must match useReflectionInput.`);
        if (this.mBackgroundSource === GlassBackgroundSource.ScreenSpace && !data.connectedResources?.getField("background"))
            throw new RuntimeError(`GlassMissingEdge: ${this.name}.background requires a source for ScreenSpace.`);
    }

    override execute(context: RenderContext, renderData: RenderData): void {
        const tile = renderData.tile!;
        const color = renderData.getTexture("color")!;
        const shader = kShaderFile;
        const screenSpace = this.mBackgroundSource === GlassBackgroundSource.ScreenSpace;
        const background = screenSpace ? renderData.getTexture("background")! : color;
        const backgroundPosition = screenSpace ? renderData.getTexture("backgroundPosW") : undefined;
        const reflectionInput = renderData.getTexture("reflection");
        const clip = renderData.getBuffer("clipBuffer");
        const envPair = readEnvironment("GlassTransport", renderData, this.device, this.requirePrefiltered);
        readEnvironmentImportance("GlassTransport", renderData, skySamplingModeOf(this.skySampling), envPair);
        if (color.width !== renderData.defaultTexDims[0] || color.height !== renderData.defaultTexDims[1])
            throw new RuntimeError(`GlassTransport: color dimensions must match the graph frame.`);
        validateInputSizes(color,[background,backgroundPosition,reflectionInput].filter((v): v is Texture => !!v));
        const scene = this.scene;
        if (!scene || !scene.hasSpecularTransmission()) {
            this.mPassKey = "empty";
            this.empty ??= ComputePass.create(this.device,{path:shader,defines:new DefineList().add("GLASS_EMPTY",1)});
            const root = this.empty.getRootVar();
            root["CB"]["gRoughRays"] = this.mRoughRays;
            root["gReceiverHits"] = renderData.getBuffer("receiverHits")!;
            this.empty.execute(context,tile.width,tile.height);
            return;
        }
        const environmentMap = scene.getEnvMap();

        const tracesScene = !screenSpace || (this.mReflectionSource === GlassReflectionSource.RayTraced && !reflectionInput);
        // Primary misses sample the environment here. ReceiverShading binds lights at opaque intersections.
        const defines = scene.getSceneDefines().addAll({
            LEGACY_SKY_DIRECTIONS:0,
            ...(envPair && { ENV_PREFILTERED_INPUT: 1 }),
            USE_ENV_MAP:(envPair?.active ?? !!environmentMap) ? 1 : 0,
            TRACE_SCENE:tracesScene ? 1 : 0,
            ...(this.mAlphaBlendRays === GlassAlphaBlendRays.Stochastic && { GLASS_BLEND_STOCHASTIC: 1 }),
            ...(clip && tracesScene && { INSTANCE_CLIP:1 }),
            ROUGH_BLUR: screenSpace ? 0 : 1,
            is_valid_gBackgroundPosW: backgroundPosition ? 1 : 0,
            is_valid_gReflection: reflectionInput ? 1 : 0,
        });

        defines.addAll(this.mSampleGenerator.getDefines());
        const key = defines.key();
        if (!this.mPass || key !== this.mPassKey) {
            this.mPass = ComputePass.create(this.device, { path: shader, defines });
            this.mPassKey = key;
        }

        const root = this.mPass.getRootVar();
        if (tracesScene) bindSkyClip(root,clip);
        bindGlassScene(scene,this.mPass,renderData,this.name);
        const constants = root["CB"];
        constants["gTileOrigin"] = tile.origin;
        constants["gFrameDim"] = [color.width, color.height];
        constants["gBackgroundSource"] = this.mBackgroundSource;
        constants["gReflectionSource"] = this.mReflectionSource;
        constants["gRoughRays"] = this.mRoughRays;
        constants["gBackgroundDistance"] = this.mBackgroundDistance;
        constants["gRoughnessBlur"] = this.mRoughnessBlur;
        constants["gOffscreen"] = this.mOffscreen;
        constants["gBlendFrame"] = this.mBlendFrame++ >>> 0;
        constants["gEnvReflection"] = this.mEnvReflection ? 1 : 0;
        // As DeferredLighting: roughness 1 reads the env map's coarsest mip.
        constants["gEnvLodScale"] = envPair ? envPair.cube.mipCount - 1 : (environmentMap?.texture.mipCount ?? 1) - 1;
        root["gSurfaces"] = renderData.getBuffer("surfaces")!;
        root["gColor"] = color;
        root["gBackground"] = background;
        if (backgroundPosition) root["gBackgroundPosW"] = backgroundPosition;
        if (reflectionInput) root["gReflection"] = reflectionInput;
        if (envPair) bindEnvironment(root, envPair, this.cubeSampler ??= environmentSampler(this.device));
        root["gReceiverHits"] = renderData.getBuffer("receiverHits")!;
        this.mPass.execute(context,tile.width,tile.height);
    }
    private empty?: ComputePass;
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

function checkGlassEnvironment(device: Device, data: CompileData, name: string, required: boolean): void {
    const trace = data.tileGroup!.members[1]!;
    if (data.passProperties && data.passProperties(trace)?.getOpt("requirePrefiltered") !== required)
        throw new RuntimeError(`GlassProducerMismatch: ${name}.requirePrefiltered must match ${trace}.requirePrefiltered.`);
    validateEnvironment(name, data,device,required);
    for (const port of ["envPrefiltered","envIrradianceSH","clipBuffer"]) {
        const a = data.inputSource?.(port), b = data.inputSource?.(port,trace);
        if (a?.owner !== b?.owner || a?.field !== b?.field)
            throw new RuntimeError(`GlassProducerMismatch: ${name}.${port} must match Trace.${port}.`);
    }
}

class GlassReceiverShading extends GlassSettings {
    override setProperties(p: Properties): void {
        for (const key of Object.keys(p.toJSON()))
            if (!receiverKeys.has(key) && key !== "requirePrefiltered" && key !== "skySpecularSampling")
                throw new RuntimeError(`GlassReceiverShading: unknown property '${key}'.`);
        super.setProperties(p);
    }
    private rays = 0;
    override getProperties(): Properties { return memberSettings(super.getProperties(),true); }
    override reflect(data: CompileData): RenderPassReflection {
        const r = new RenderPassReflection();
        reflectEnvironment(r,data,this.device,this.requirePrefiltered);
        reflectEnvironmentImportance(r,skySamplingModeOf(this.skySampling));
        reflectSkyClip(r);
        r.addInput("receiverHits","Trace receiver intersections").rawBuffer(0).bindFlags(ResourceBindFlags.ShaderResource);
        const rays = data.inputSource ? inputRays(data,"receiverHits") : 1;
        if (data.inputSource) checkBufferCapacity(this.device,this.name+".records",recordBytes(rays));
        r.addOutput("records","Receiver radiance and sharp continuations").rawBuffer(recordBytes(rays))
            .bindFlags(bufferFlags).flags(FieldFlags.TileLocal);
        return r;
    }
    override compile(_ctx: RenderContext, data: CompileData): void {
        groupCheck(data,this.name,2);
        this.rays = inputRays(data,"receiverHits");
        checkGlassEnvironment(this.device,data,this.name,this.requirePrefiltered);
        validateEnvironmentImportance(this.name,data,skySamplingModeOf(this.skySampling));
        const trace = data.tileGroup!.members[1]!;
        const a = data.inputSource?.("envImportance"), b = data.inputSource?.("envImportance",trace);
        if (a?.owner !== b?.owner || a?.field !== b?.field)
            throw new RuntimeError(`GlassProducerMismatch: ${this.name}.envImportance must match Trace.envImportance.`);
    }
    override execute(ctx: RenderContext, data: RenderData): void {
        const scene = this.scene;
        const active = scene?.hasSpecularTransmission();
        const env = readEnvironment("GlassReceiverShading",data,this.device,this.requirePrefiltered);
        const importance = readEnvironmentImportance("GlassReceiverShading",data,skySamplingModeOf(this.skySampling),env);
        const clip = data.getBuffer("clipBuffer");
        const useEnv = env?.active ?? (!!scene?.getEnvMap() && scene.useEnvLight);
        const useMis = Boolean(useEnv && env && importance);
        const defines = scene && active ? scene.getSceneDefines().addAll(this.mSampleGenerator.getDefines()).addAll({
            LEGACY_SKY_DIRECTIONS:this.legacyDiffuseDirections ? 1 : 0,
            ...(useEnv && !env && {LEGACY_TEXTURED_SH:1}), ...(env && {ENV_PREFILTERED_INPUT:1}),
            ...(useMis && {SKY_IMPORTANCE_MIS:1}),
            USE_ENV_LIGHT:useEnv ? 1 : 0, DIRECTIONAL_SKY:this.legacyDiffuseDirections ? 0 : 1,
            ...(clip && {INSTANCE_CLIP:1}), SAMPLED_SKY_GGX:useEnv ? 1 : 0,
            SKY_HIT_GRID:this.skyGridSize,
            SKY_VISIBILITY:this.mSkyVisibility ? 1 : 0, USE_ANALYTIC_LIGHTS:scene.useAnalyticLights ? 1 : 0,
            USE_EMISSIVE:1,
            HAS_FINITE_EMITTERS:scene.hasFiniteEmitters ? 1 : 0,
        }) : new DefineList().add("GLASS_EMPTY",1);
        if (!this.mPass || this.mPassKey !== defines.key()) {
            this.mPass = ComputePass.create(this.device,{path:"RenderPasses/Glass/GlassReceiverShading.cs.slang",defines});
            this.mPassKey = defines.key();
        }
        const root = this.mPass.getRootVar(), cb = root["CB"];
        cb["gFrameDim"] = data.defaultTexDims;
        cb["gTileOrigin"] = data.tile!.origin;
        cb["gRoughRays"] = this.rays;
        if (scene && active) {
            bindGlassScene(scene,this.mPass,data,this.name);
            bindSkyClip(root,clip);
            if (env) bindEnvironment(root,env,this.cubeSampler ??= environmentSampler(this.device));
            if (useEnv && env) root["gEnvSH"] = env.sh;
            if (useMis) root["gEnvImportance"] = importance!;
            cb["gSkySpecularSamples"] = this.skySampling.skySpecularSamples;
            cb["gSkySpecularSeed"] = this.skySampling.skySpecularSeed;
            cb["gSkyUnitVisibility"] = this.envSpecularOcclusion === "Off" ? 1 : 0;
            cb["gEnvLodScale"] = (env?.cube.mipCount ?? scene.getEnvMap()?.texture.mipCount ?? 1) - 1;
            cb["gShadowsThroughGlass"] = this.mShadowsThroughGlass ? 1 : 0;
            cb["gSkyVisibility"] = this.mSkyVisibility ? 1 : 0;
        }
        root["gReceiverHits"] = data.getBuffer("receiverHits")!;
        root["gRecords"] = data.getBuffer("records")!;
        this.mPass.execute(ctx,64 * data.tile!.height * 2 * this.rays);
    }
}

class GlassSharpHitLighting extends RenderPass {
    private sampler?: ReturnType<typeof environmentSampler>;
    private readonly generator: SampleGenerator;
    private pass?: ComputePass;
    private key = "";
    private requirePrefiltered = false;
    private rays = 0;

    constructor(device: Device, properties: Properties) {
        super(device);
        this.generator = SampleGenerator.create(device,SAMPLE_GENERATOR_UNIFORM);
        this.setProperties(properties);
    }
    override setProperties(p: Properties): void {
        const reader = new PropertyReader("GlassSharpHitLighting",p);
        const required = reader.boolean("requirePrefiltered",this.requirePrefiltered);
        reader.rejectUnknown();
        this.requirePrefiltered = required;
        this.requestRecompile();
    }
    override getProperties(): Properties { return new Properties({requirePrefiltered:this.requirePrefiltered}); }
    override reflect(data: CompileData): RenderPassReflection {
        const r = new RenderPassReflection();
        reflectEnvironment(r,data,this.device,this.requirePrefiltered);
        reflectSkyClip(r);
        r.addInput("records","GlassTraceV1").rawBuffer(0).bindFlags(ResourceBindFlags.ShaderResource);
        const rays = data.inputSource ? inputRays(data) : 1;
        r.addOutput("litHits","GlassTraceV1 unweighted sharp hit RGB").rawBuffer(litBytes(rays)).bindFlags(bufferFlags).flags(FieldFlags.TileLocal);
        return r;
    }
    override compile(_ctx: RenderContext, data: CompileData): void {
        groupCheck(data,this.name,3);
        this.rays = inputRays(data);
        checkGlassEnvironment(this.device,data,this.name,this.requirePrefiltered);
    }
    override execute(ctx: RenderContext, data: RenderData): void {
        const scene = this.scene;
        if (!scene || !scene.hasSpecularTransmission()) return;
        const env = readEnvironment("GlassSharpHitLighting",data,this.device,this.requirePrefiltered);
        const clip = data.getBuffer("clipBuffer");
        const active = env?.active ?? (!!scene.getEnvMap() && scene.useEnvLight);
        if (!active) return; // Trace has no active sharp lobe records in this profile.
        const defines = scene.getSceneDefines().addAll(this.generator.getDefines()).addAll({
            USE_ENV_LIGHT:1, USE_ANALYTIC_LIGHTS:scene.useAnalyticLights ? 1 : 0, USE_EMISSIVE:1,
            HAS_FINITE_EMITTERS:scene.hasFiniteEmitters ? 1 : 0,
            SKY_UNIT_VISIBILITY:0,
            ...(clip && {INSTANCE_CLIP:1}), ...(env && {ENV_PREFILTERED_INPUT:1}),
        });
        if (!this.pass || this.key !== defines.key()) {
            this.pass = ComputePass.create(this.device,{path:"RenderPasses/Glass/GlassSharpHitLighting.cs.slang",defines});
            this.key = defines.key();
        }
        const root = this.pass.getRootVar();
        bindGlassScene(scene,this.pass,data,this.name);
        bindSkyClip(root,clip);
        if (env) bindEnvironment(root,env,this.sampler ??= environmentSampler(this.device));
        root["CB"]["gFrameDim"] = data.defaultTexDims;
        root["CB"]["gTileOrigin"] = data.tile!.origin;
        root["CB"]["gRoughRays"] = this.rays;
        root["gRecords"] = data.getBuffer("records")!;
        root["gLitHits"] = data.getBuffer("litHits")!;
        this.pass.execute(ctx, 64 * data.tile!.height * 4 * this.rays);
    }
}

class GlassRefractionResolve extends RenderPass {
    private traced = true;
    private rays = 0;
    private pass?: ComputePass;
    private key = "";
    constructor(device: Device, properties: Properties) {
        super(device);
        this.setProperties(properties);
    }
    override setProperties(p: Properties): void {
        const reader = new PropertyReader("GlassRefractionResolve",p);
        const traced = reader.boolean("tracedBackground",this.traced);
        reader.rejectUnknown();
        this.traced = traced;
        this.requestRecompile();
    }
    override getProperties(): Properties { return new Properties({tracedBackground:this.traced}); }
    override reflect(data: CompileData): RenderPassReflection {
        const r = new RenderPassReflection();
        for (const port of ["records","litHits"])
            r.addInput(port,"GlassTraceV1 tile data").rawBuffer(0).bindFlags(ResourceBindFlags.ShaderResource);
        r.addInput("color","Input frame").texture2D(...data.defaultTexDims).format(ResourceFormat.RGBA32Float).bindFlags(ResourceBindFlags.ShaderResource);
        for (const port of ["dst",...(this.traced ? blurFields : [])])
            r.addOutput(port,"Composited glass").texture2D(...data.defaultTexDims).format(ResourceFormat.RGBA32Float).bindFlags(bufferFlags);
        for (const o of kOptionalOutputs)
            r.addOutput(o.name,o.desc).texture2D(...data.defaultTexDims).format(o.format).bindFlags(bufferFlags).flags(FieldFlags.Optional);
        return r;
    }
    override compile(_ctx: RenderContext, data: CompileData): void {
        groupCheck(data,this.name,4);
        this.rays = inputRays(data);
        const trace = data.tileGroup!.members[1]!;
        const color = data.inputSource?.("color"), traceColor = data.inputSource?.("color",trace);
        if (!color || !traceColor)
            throw new RuntimeError(`GlassMissingEdge: ${this.name}.color and ${trace}.color require a frame.`);
        if (color.owner !== traceColor.owner || color.field !== traceColor.field)
            throw new RuntimeError(`GlassProducerMismatch: ${this.name}.color must match ${trace}.color.`);
        if (data.passProperties && (data.passProperties(trace)?.getOpt("backgroundSource") === "RayTraced") !== this.traced)
            throw new RuntimeError(`GlassProducerMismatch: ${this.name}.tracedBackground must match ${trace}.backgroundSource.`);
        const source = data.inputSource?.("litHits");
        if (!source) throw new RuntimeError("GlassMissingEdge: required Lighting.litHits.");
        if (source.owner !== data.tileGroup!.members[3] || source.type !== "GlassSharpHitLighting" || source.field !== "litHits")
            throw new RuntimeError("GlassProducerMismatch: Resolve.litHits must match its SharpHitLighting.");
        const field = data.connectedResources?.getField("litHits");
        if (field?.type_ !== FieldType.RawBuffer || field.width !== litBytes(this.rays))
            throw new RuntimeError("GlassRecordLayoutMismatch: incompatible litHits size.");
    }
    override execute(ctx: RenderContext, data: RenderData): void {
        const defines = new DefineList().add("ROUGH_BLUR",this.traced ? 1 : 0);
        for (const o of kOptionalOutputs) defines.add("is_valid_"+o.texname,data.getTexture(o.name) ? 1 : 0);
        if (!this.pass || this.key !== defines.key()) {
            this.pass = ComputePass.create(this.device,{path:"RenderPasses/Glass/GlassRefractionResolve.cs.slang",defines});
            this.key = defines.key();
        }
        const root = this.pass.getRootVar();
        root["CB"]["gFrameDim"] = data.defaultTexDims;
        root["CB"]["gTileOrigin"] = data.tile!.origin;
        root["CB"]["gRoughRays"] = this.rays;
        root["gRecords"] = data.getBuffer("records")!;
        root["gLitHits"] = data.getBuffer("litHits")!;
        root["gColor"] = data.getTexture("color")!;
        root["gOutput"] = data.getTexture("dst")!;
        for (const o of kOptionalOutputs) {
            const texture = data.getTexture(o.name);
            if (texture) root[o.texname] = texture;
        }
        if (this.traced) for (const port of blurFields) root["gB"+port.slice(1)] = data.getTexture(port)!;
        this.pass.execute(ctx,data.tile!.width,data.tile!.height);
    }
}

class GlassRoughBlur extends RenderPass {
    private pass?: ComputePass;
    constructor(device: Device, properties: Properties) {
        super(device);
        this.setProperties(properties);
    }
    override setProperties(properties: Properties): void {
        new PropertyReader("GlassRoughBlur", properties).rejectUnknown();
    }
    override reflect(data: CompileData): RenderPassReflection {
        const r = new RenderPassReflection();
        for (const port of ["sharp",...blurFields])
            r.addInput(port,"Resolved glass frame").texture2D(...data.defaultTexDims).format(ResourceFormat.RGBA32Float).bindFlags(ResourceBindFlags.ShaderResource);
        r.addOutput("dst","Final glass color").texture2D(...data.defaultTexDims).format(ResourceFormat.RGBA32Float).bindFlags(bufferFlags);
        return r;
    }
    override execute(ctx: RenderContext,data: RenderData): void {
        this.pass ??= ComputePass.create(this.device,{path:kBlurShaderFile});
        const root = this.pass.getRootVar();
        root["CB"]["gFrameDim"] = data.defaultTexDims;
        root["gSharp"] = data.getTexture("sharp")!;
        for (const port of blurFields) root["gB"+port.slice(1)] = data.getTexture(port)!;
        root["gOutput"] = data.getTexture("dst")!;
        this.pass.execute(ctx,...data.defaultTexDims);
    }
}

registerRenderPass("GlassTransport", (d,p)=>new GlassTransport(d,p), {desc:"Traverse and resolve glass paths from decoded front surfaces."});
registerRenderPass("GlassSurfaceSetup", (d,p)=>new GlassSurfaceSetup(d,p), {desc:"Decode the front glass interface into tile-local surface records."});
registerRenderPass("GlassRefractionTrace", (d,p)=>new LegacyGlassTrace(d,p), {desc:"Migration tag for previously exported Glass groups."});
registerRenderPass("GlassReceiverShading", (d,p)=>new GlassReceiverShading(d,p), {desc:"Shade glass receivers and record per-lobe sharp continuations."});
registerRenderPass("GlassSharpHitLighting", (d,p)=>new GlassSharpHitLighting(d,p), {desc:"Shade secondary sharp hits emitted by GlassReceiverShading."});
registerRenderPass("GlassRefractionResolve", (d,p)=>new GlassRefractionResolve(d,p), {desc:"Compose glass radiance in ray and lobe order."});
registerRenderPass("GlassRoughBlur", (d,p)=>new GlassRoughBlur(d,p), {desc:"Recombine rough traced glass after all tiles complete."});
