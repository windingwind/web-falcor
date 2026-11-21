/**
 * WaterSurface: a horizontal water plane for the raster / stylised pipeline, shaded per pixel without new geometry.
 * Each pixel's camera ray is intersected with the plane {p : p . up = height + wave height} and depth-tested against the
 * scene's posW, so objects above the water occlude it and the water covers what lies below it. The water reflects the
 * sky colour or the scene env map (optionally under a screen-space reflection input), refracts the scene colour below
 * it (shifted by the normal, attenuated by Beer-Lambert absorption over the water path) and mixes the two with
 * Schlick's Fresnel term at the water IOR. Near the shore (vertical water depth -> 0) it fades out and shows foam.
 *
 * Waves are a sum of directional Gerstner waves (WaterWaves.ts) evaluated at the explicit `time`: authored (`waves`)
 * or generated from a wind with the H09 seeded utilities. Ripples (Water/Ripples.ts) plugs in as an optional slope
 * input: its `height` output (h, weight, slopes along the plane basis) bends the normals with Ripples' own formula.
 *
 * The pass keeps no state: every output is a pure function of the inputs, the camera and the properties (time
 * included), so cold and consecutive renders of a shot are bit-identical. One compute dispatch per frame.
 *
 * Inputs : color (linear scene colour), posW (GBufferRaster posW; w = 0 without geometry),
 *          ripples? (Ripples.height), reflection? (screen-space reflection: radiance x confidence, confidence in a)
 * Outputs: dst (RGBA32Float composite), mask? (R8Unorm water coverage), viewDepth? (R32Float view depth of the water),
 *          waterNormW? (RGBA32Float normal, wave height in w), waterPosW? (RGBA32Float hit position, w = 1 on water)
 */

import {
    ComputePass,
    DefineList,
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
    type ShaderVar,
    type Texture,
    type UIWidgets,
} from "@web-falcor/falcor";
import { addColorOutput, addTexInput, dummyTexture } from "../Stylize/StyleCommon.js";
import {
    activeWaves,
    activeWaveSpecs,
    kDefaultWaterSurfaceSettings,
    readWaterSurfaceSettings,
    waterSurfaceProperties,
    WaterReflectionSource,
    type WaterSurfaceSettings,
} from "./WaterSurfaceSettings.js";
import {
    kMaxWaterWaves,
    normalIncidenceReflectance,
    toPlanar,
    waterPlaneBasis,
    type WaterPlaneBasis,
    type WaterWave,
    type WaterWaveSpec,
} from "./WaterWaves.js";

const kPassName = "WaterSurface";
const kShaderFile = "RenderPasses/Water/WaterSurface.cs.slang";

// Formats of the optional outputs: the item renderer reads masks as r8unorm and depths as r32float.
const kMaskFormat = ResourceFormat.R8Unorm;
const kViewDepthFormat = ResourceFormat.R32Float;

/** Input and output names of the render-graph node. */
enum WaterSurfaceChannel {
    Color = "color",
    Position = "posW",
    Ripples = "ripples",
    Reflection = "reflection",
    Destination = "dst",
    Mask = "mask",
    ViewDepth = "viewDepth",
    WaterNormal = "waterNormW",
    WaterPosition = "waterPosW",
}

/** A water plane shaded by per-pixel ray-plane intersection; see the file comment. */
export class WaterSurface extends RenderPass {
    private mSettings: WaterSurfaceSettings = kDefaultWaterSurfaceSettings;
    private mBasis: WaterPlaneBasis = waterPlaneBasis(kDefaultWaterSurfaceSettings.upAxis);
    private mWaves: WaterWave[] = [];
    private mProgram: ComputePass | null = null;
    /** DefineList key of mProgram (it depends on the scene when the env map is read). */
    private mProgramKey = "";

    constructor(device: Device, properties: Properties) {
        super(device);
        this.setProperties(properties);
    }

    /** Validates the whole update before applying any of it; an invalid value throws and keeps the previous state. */
    override setProperties(properties: Properties): void {
        const settings = readWaterSurfaceSettings(properties, this.mSettings);
        const basis = waterPlaneBasis(settings.upAxis);
        const waves = activeWaves(basis, settings);
        this.mSettings = settings;
        this.mBasis = basis;
        this.mWaves = waves;
    }

    /** Every property, enums by name; feeding it back to setProperties is a no-op. */
    override getProperties(): Properties {
        return waterSurfaceProperties(this.mSettings);
    }

    /** Sets the explicit frame time in seconds (the `time` property). */
    setTime(seconds: number): void {
        this.setProperties(new Properties({ time: seconds }));
    }

    /** The authored form of the waves in effect (generated from the wind or as given), e.g. to freeze a wind set. */
    get waveSpecs(): WaterWaveSpec[] {
        return activeWaveSpecs(this.mBasis, this.mSettings);
    }

    /** The waves the shader evaluates (planar directions, amplitudes x amplitudeScale). */
    get resolvedWaves(): readonly WaterWave[] {
        return this.mWaves;
    }

    override setScene(scene: Scene | null): void {
        super.setScene(scene);
        this.mProgram = null;
        this.mProgramKey = "";
    }

    override renderUI(ui: UIWidgets): void {
        ui.slider("Height", this.mSettings.height, -10, 10, 0.01, (value) => this.applyUi({ height: value }));
        ui.slider("Time", this.mSettings.time, 0, 600, 0.01, (value) => this.applyUi({ time: value }));
        ui.slider("Amplitude scale", this.mSettings.amplitudeScale, 0, 4, 0.01, (value) => this.applyUi({ amplitudeScale: value }));
        ui.slider("Opacity", this.mSettings.opacity, 0, 1, 0.01, (value) => this.applyUi({ opacity: value }));
    }

    override reflect(compileData: CompileData): RenderPassReflection {
        const reflection = new RenderPassReflection();
        const [width, height] = compileData.defaultTexDims;
        addTexInput(reflection, WaterSurfaceChannel.Color, "Linear scene colour");
        addTexInput(reflection, WaterSurfaceChannel.Position, "Scene world position (GBufferRaster posW; w = 0 without geometry)");
        addTexInput(reflection, WaterSurfaceChannel.Ripples, "Ripples.height (h, weight, slope along t1, slope along t2)", true);
        addTexInput(
            reflection,
            WaterSurfaceChannel.Reflection,
            "Screen-space reflection: radiance x confidence (rgb), confidence (a)",
            true,
        );
        addColorOutput(reflection, WaterSurfaceChannel.Destination, "Scene colour with the water composited", width, height);
        addScalarOutput(reflection, WaterSurfaceChannel.Mask, "Water coverage (shore fade, before opacity)", kMaskFormat, width, height);
        addScalarOutput(
            reflection,
            WaterSurfaceChannel.ViewDepth,
            "View depth of the water surface (3.4e38 without water)",
            kViewDepthFormat,
            width,
            height,
        );
        addColorOutput(reflection, WaterSurfaceChannel.WaterNormal, "Water normal (xyz) and wave height (w)", width, height, true);
        addColorOutput(reflection, WaterSurfaceChannel.WaterPosition, "Water hit position (xyz), 1 on water (w)", width, height, true);
        return reflection;
    }

    override execute(context: RenderContext, renderData: RenderData): void {
        const color = renderData.getTexture(WaterSurfaceChannel.Color);
        const position = renderData.getTexture(WaterSurfaceChannel.Position);
        const destination = renderData.getTexture(WaterSurfaceChannel.Destination);
        if (!color || !position || !destination) return;
        const ripples = renderData.getTexture(WaterSurfaceChannel.Ripples);
        const screenReflection = renderData.getTexture(WaterSurfaceChannel.Reflection);
        validateInputSizes(destination, [color, position, ripples, screenReflection]);
        const program = this.program();
        const root = program.getRootVar();
        this.bindConstants(root["CB"], destination, ripples !== undefined, screenReflection !== undefined);
        if (this.readsEnvMap()) this.scene!.bindShaderData(root);
        root["gColor"] = color;
        root["gPosW"] = position;
        root["gRipples"] = ripples ?? dummyTexture(this.device, "WaterSurface:ripples");
        root["gReflection"] = screenReflection ?? dummyTexture(this.device, "WaterSurface:reflection");
        root["gOutput"] = destination;
        root["gMask"] = renderData.getTexture(WaterSurfaceChannel.Mask) ?? dummyTexture(this.device, "WaterSurface:out:mask");
        root["gViewDepth"] =
            renderData.getTexture(WaterSurfaceChannel.ViewDepth) ?? dummyTexture(this.device, "WaterSurface:out:viewDepth");
        root["gWaterNormal"] =
            renderData.getTexture(WaterSurfaceChannel.WaterNormal) ?? dummyTexture(this.device, "WaterSurface:out:normal");
        root["gWaterPosition"] =
            renderData.getTexture(WaterSurfaceChannel.WaterPosition) ?? dummyTexture(this.device, "WaterSurface:out:position");
        program.execute(context, destination.width, destination.height);
    }

    /** True when reflections read the scene env map (selected and present). */
    private readsEnvMap(): boolean {
        return this.mSettings.reflectionSource === WaterReflectionSource.EnvMap && !!this.scene?.getEnvMap();
    }

    /** The kernel for the current reflection source; the env-map variant is compiled with the scene's defines. */
    private program(): ComputePass {
        const defines = this.readsEnvMap()
            ? this.scene!.getSceneDefines().addAll({ WATER_ENV_MAP: 1 })
            : new DefineList().add("WATER_ENV_MAP", 0);
        const key = defines.key();
        if (!this.mProgram || key !== this.mProgramKey) {
            this.mProgram = ComputePass.create(this.device, { path: kShaderFile, defines });
            this.mProgramKey = key;
        }
        return this.mProgram;
    }

    private bindConstants(constants: ShaderVar, destination: Texture, hasRipples: boolean, hasReflection: boolean): void {
        const settings = this.mSettings;
        const camera = this.scene?.camera ?? null;
        const cameraData = camera?.getData();
        constants["gFrameDim"] = [destination.width, destination.height];
        constants["gHasCamera"] = cameraData ? 1 : 0;
        constants["gHasRipples"] = hasRipples ? 1 : 0;
        constants["gHasReflection"] = hasReflection ? 1 : 0;
        constants["gCameraPosition"] = cameraData ? [cameraData.posW.x, cameraData.posW.y, cameraData.posW.z] : [0, 0, 0];
        constants["gCameraU"] = cameraData ? [cameraData.cameraU.x, cameraData.cameraU.y, cameraData.cameraU.z] : [1, 0, 0];
        constants["gCameraV"] = cameraData ? [cameraData.cameraV.x, cameraData.cameraV.y, cameraData.cameraV.z] : [0, 1, 0];
        constants["gCameraW"] = cameraData ? [cameraData.cameraW.x, cameraData.cameraW.y, cameraData.cameraW.z] : [0, 0, -1];
        constants["gReflectanceAtNormal"] = normalIncidenceReflectance(settings.ior);
        constants["gRefractionOffset"] = settings.refractionOffset;
        constants["gRippleStrength"] = settings.rippleStrength;
        constants["gSkyColour"] = [...settings.skyColour];
        constants["gShoreFadeDepth"] = settings.shoreFadeDepth;
        constants["gAbsorption"] = [...settings.absorption];
        constants["gFoamDepth"] = settings.foamDepth;
        constants["gShallowTint"] = [...settings.shallowTint];
        constants["gFoamIntensity"] = settings.foamIntensity;
        constants["gDeepColour"] = [...settings.deepColour];
        constants["gOpacity"] = settings.opacity;
        constants["gFoamColour"] = [...settings.foamColour];
        constants["gCenter"] = toPlanar(this.mBasis, settings.center);
        constants["gHalfExtent"] = [0.5 * settings.extent[0], 0.5 * settings.extent[1]];
        bindPlaneFrame(constants["gFrame"], this.mBasis, settings.height);
        bindWaveSet(constants["gWaves"], this.mWaves, settings.time);
    }

    private applyUi(update: Record<string, number>): void {
        try {
            this.setProperties(new Properties(update));
        } catch {
            // A UI value outside the accepted set (e.g. an amplitude that folds the waves over) is ignored.
        }
    }
}

/** Fills a WaterPlaneFrame shader struct. */
function bindPlaneFrame(variable: ShaderVar, basis: WaterPlaneBasis, level: number): void {
    variable["up"] = [...basis.up];
    variable["level"] = level;
    variable["tangent"] = [...basis.tangent];
    variable["bitangent"] = [...basis.bitangent];
}

/** Fills a WaterWaveSet shader struct; unused slots are zero (count bounds the loops). */
function bindWaveSet(variable: ShaderVar, waves: readonly WaterWave[], time: number): void {
    const shape: number[][] = [];
    const motion: number[][] = [];
    for (let index = 0; index < kMaxWaterWaves; index++) {
        const wave = waves[index];
        shape.push(wave ? [wave.direction[0], wave.direction[1], wave.wavenumber, wave.amplitude] : [0, 0, 0, 0]);
        motion.push(wave ? [wave.speed, wave.phase, wave.steepness, 0] : [0, 0, 0, 0]);
    }
    variable["shape"] = shape;
    variable["motion"] = motion;
    variable["count"] = waves.length;
    variable["time"] = time;
}

/** An optional single-channel output in a fixed format. */
function addScalarOutput(
    reflection: RenderPassReflection,
    name: string,
    description: string,
    format: ResourceFormat,
    width: number,
    height: number,
): void {
    reflection
        .addOutput(name, description)
        .texture2D(width, height)
        .format(format)
        .bindFlags(ResourceBindFlags.UnorderedAccess | ResourceBindFlags.ShaderResource)
        .flags(FieldFlags.Optional);
}

/** Every input must match the output size: the kernel addresses all of them by the same pixel. */
function validateInputSizes(destination: Texture, inputs: readonly (Texture | undefined)[]): void {
    for (const input of inputs) {
        if (input && (input.width !== destination.width || input.height !== destination.height)) {
            throw new Error(
                `${kPassName}: an input is ${input.width}x${input.height} but the output is ${destination.width}x${destination.height}`,
            );
        }
    }
}

registerRenderPass(kPassName, (device, properties) => new WaterSurface(device, properties), {
    desc: "Water plane by per-pixel ray-plane intersection: Gerstner waves, Ripples slopes, Fresnel reflection, Beer-Lambert refraction, shore foam",
});
