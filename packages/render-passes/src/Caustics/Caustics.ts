/**
 * Caustics: light focused by refraction onto diffuse receivers, as a photon pass from compute. A lighting effect, not
 * a stylisation: it adds the light that glass and water bend onto the floor below them, which direct lighting (with
 * the refractors treated as occluders or ignored) does not carry.
 *
 * Per frame, three dispatches:
 *  1. photons  : one photon per tile of an emission grid laid over the receiver rectangle (grown by emissionMargin),
 *                jittered within its tile by the H09 seeded utilities, travels along the scene's directional light.
 *                It is traced with inline ray queries through the scene BVH (SceneRayQuery, as LidarScan) and through
 *                the analytic WaterSurface (WaterWaves.slang at the explicit `time`). It refracts at StandardMaterial
 *                surfaces with specularTransmission > 0 (GlassOptics' Snell and Fresnel formulas) and at the water's
 *                Gerstner normals, and is absorbed by Beer-Lambert inside glass and water. At the first other surface
 *                it adds its throughput to the world-space caustic map cell under the hit (32-bit fixed point,
 *                kFluxFixedPointScale counts per unit of throughput), if it refracted at least once and the hit lies
 *                in the receiver slab.
 *  2. resolve  : counts -> caustic irradiance per cell (CausticsOptics.irradiancePerCount): the light's irradiance
 *                times the photon tile area over the cell area, i.e. irradiance on receivers parallel to the plane.
 *  3. composite: each pixel whose posW lies in the receiver slab adds strength x albedo x E / pi (Lambertian
 *                radiance, the DeferredLighting normalisation) with E looked up bilinearly in the map.
 * Direct light is not in the map: the pass adds only the refracted light on top of a lit frame.
 *
 * The pass keeps no state: the map is rebuilt from the scene, the light and the properties (time included) every
 * frame, and integer atomics make the sum independent of thread order, so cold and consecutive renders are
 * bit-identical. Pixels outside the receiver slab, without caustic light, or at strength 0 copy `color` bit for bit.
 *
 * Inputs : color (linear lit colour), posW (GBufferRaster posW; w = 0 without geometry), albedo (diffuse albedo in rgb,
 *          e.g. GBufferRaster diffuseOpacity)
 * Outputs: dst (RGBA32Float composite), causticMap? (RGBA32Float, resolution x resolution caustic irradiance; texel
 *          (i, j) covers the i-th cell along the plane tangent and the j-th along the bitangent), irradiance?
 *          (RGBA32Float caustic irradiance per pixel)
 */

import {
    ComputePass,
    FieldFlags,
    Properties,
    RenderPass,
    RenderPassReflection,
    ResourceBindFlags,
    ResourceFormat,
    LightType,
    registerRenderPass,
    type Buffer,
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
    causticsProperties,
    kDefaultCausticsSettings,
    readCausticsSettings,
    type CausticsSettings,
    type CausticsVector3,
} from "./CausticsSettings.js";
import { causticsLayout, irradiancePerCount, type CausticsLayout } from "./CausticsOptics.js";
import { activeWaves } from "../Water/WaterSurfaceSettings.js";
import { kMaxWaterWaves, toPlanar, waterPlaneBasis, type WaterWave } from "../Water/WaterWaves.js";

const kPassName = "Caustics";
const kPhotonShaderFile = "RenderPasses/Caustics/CausticPhotons.cs.slang";
const kCompositeShaderFile = "RenderPasses/Caustics/CausticComposite.cs.slang";
// Three 32-bit counters (r, g, b) per map cell.
const kCountersPerCell = 3;
const kBytesPerCounter = 4;
// Extra distance (world units) between the photon origins and the farthest point they must clear.
const kEmissionClearance = 1;
// Smallest light-to-water cosine used to place the photon origins above the waves: keeps the distance finite for a
// grazing light (whose photons then start very far away rather than below the water).
const kMinimumWaterCosine = 1e-3;
const kStorageFlags = ResourceBindFlags.ShaderResource | ResourceBindFlags.UnorderedAccess;

/** Input and output names of the render-graph node. */
export enum CausticsChannel {
    Color = "color",
    Position = "posW",
    Albedo = "albedo",
    Destination = "dst",
    Map = "causticMap",
    Irradiance = "irradiance",
}

/** Entry points of CausticComposite.cs.slang. */
enum CompositeEntry {
    Resolve = "resolve",
    Composite = "composite",
}

/** The light the photons come from. */
export interface CausticsLight {
    /** Unit travel direction of the light. */
    readonly direction: CausticsVector3;
    /** Irradiance perpendicular to the direction (Falcor's directional-light intensity), per channel. */
    readonly irradiance: CausticsVector3;
}

/** Refracted-light caustics by a photon pass from compute; see the file comment. */
export class Caustics extends RenderPass {
    private mSettings: CausticsSettings = kDefaultCausticsSettings;
    private mLayout: CausticsLayout = causticsLayout(kDefaultCausticsSettings);
    private mWaves: WaterWave[] = [];
    private mPhotonPass: ComputePass | null = null;
    /** DefineList key of mPhotonPass (it is compiled with the scene's defines). */
    private mPhotonPassKey = "";
    private readonly mCompositePasses = new Map<CompositeEntry, ComputePass>();
    private mFlux: Buffer | null = null;
    /** Map texture used when the causticMap output is not connected. */
    private mOwnedMap: Texture | null = null;

    constructor(device: Device, properties: Properties) {
        super(device);
        this.setProperties(properties);
    }

    /** Validates the whole update before applying any of it; an invalid value throws and keeps the previous state. */
    override setProperties(properties: Properties): void {
        const settings = readCausticsSettings(properties, this.mSettings);
        const layout = causticsLayout(settings);
        const waves = activeWaves(waterPlaneBasis(settings.water.upAxis), settings.water);
        const resized = settings.resolution !== this.mSettings.resolution;
        this.mSettings = settings;
        this.mLayout = layout;
        this.mWaves = waves;
        if (resized) this.requestRecompile();
    }

    /** Every property; feeding it back to setProperties is a no-op. */
    override getProperties(): Properties {
        return causticsProperties(this.mSettings);
    }

    /** Sets the explicit frame time in seconds (the `time` property; it drives the water waves). */
    setTime(seconds: number): void {
        this.setProperties(new Properties({ time: seconds }));
    }

    /** The current settings (read-only). */
    get settings(): CausticsSettings {
        return this.mSettings;
    }

    /** The emission and map layout of the current settings. */
    get layout(): CausticsLayout {
        return this.mLayout;
    }

    override setScene(scene: Scene | null): void {
        super.setScene(scene);
        // The photon program depends on the scene defines; rebuild it for the new scene.
        this.mPhotonPass = null;
        this.mPhotonPassKey = "";
    }

    override renderUI(ui: UIWidgets): void {
        ui.slider("Strength", this.mSettings.strength, 0, 10, 0.01, (value) => this.applyUi({ strength: value }));
        ui.slider("Time", this.mSettings.time, 0, 600, 0.01, (value) => this.applyUi({ time: value }));
        ui.slider("Jitter", this.mSettings.jitter, 0, 1, 0.01, (value) => this.applyUi({ jitter: value }));
    }

    override reflect(compileData: CompileData): RenderPassReflection {
        const reflection = new RenderPassReflection();
        const [width, height] = compileData.defaultTexDims;
        const resolution = this.mSettings.resolution;
        addTexInput(reflection, CausticsChannel.Color, "Linear lit scene colour");
        addTexInput(reflection, CausticsChannel.Position, "Scene world position (GBufferRaster posW; w = 0 without geometry)");
        addTexInput(reflection, CausticsChannel.Albedo, "Diffuse albedo in rgb (GBufferRaster diffuseOpacity)");
        addColorOutput(reflection, CausticsChannel.Destination, "Scene colour with the caustic light added", width, height);
        reflection
            .addOutput(
                CausticsChannel.Map,
                "Caustic irradiance per map cell (rgb), 1 (a); texel (i, j) = cell i along the tangent, j along the bitangent",
            )
            .texture2D(resolution, resolution)
            .format(ResourceFormat.RGBA32Float)
            .bindFlags(kStorageFlags)
            .flags(FieldFlags.Optional);
        addColorOutput(
            reflection,
            CausticsChannel.Irradiance,
            "Caustic irradiance per pixel (rgb), 0 outside receivers",
            width,
            height,
            true,
        );
        return reflection;
    }

    override execute(context: RenderContext, renderData: RenderData): void {
        const color = renderData.getTexture(CausticsChannel.Color);
        const position = renderData.getTexture(CausticsChannel.Position);
        const albedo = renderData.getTexture(CausticsChannel.Albedo);
        const destination = renderData.getTexture(CausticsChannel.Destination);
        if (!color || !position || !albedo || !destination) return;
        validateInputSizes(destination, [color, position, albedo]);
        const map = renderData.getTexture(CausticsChannel.Map) ?? this.ownedMap();
        validateMapSize(map, this.mSettings.resolution);
        const flux = this.fluxBuffer();
        context.clearBuffer(flux);

        const light = this.scene ? this.resolveLight(this.scene) : null;
        if (this.scene && light) this.tracePhotons(context, this.scene, light, flux);

        const perCount: CausticsVector3 = light ? irradiancePerCount(this.mLayout, light.irradiance, light.direction) : [0, 0, 0];
        const resolve = this.compositePass(CompositeEntry.Resolve);
        const resolveRoot = resolve.getRootVar();
        this.bindCompositeConstants(resolveRoot["CB"], destination, perCount, false);
        resolveRoot["gFlux"] = flux;
        resolveRoot["gMapOut"] = map;
        resolve.execute(context, this.mSettings.resolution, this.mSettings.resolution);

        const irradiance = renderData.getTexture(CausticsChannel.Irradiance);
        const composite = this.compositePass(CompositeEntry.Composite);
        const compositeRoot = composite.getRootVar();
        this.bindCompositeConstants(compositeRoot["CB"], destination, perCount, irradiance !== undefined);
        compositeRoot["gMap"] = map;
        compositeRoot["gColor"] = color;
        compositeRoot["gPosW"] = position;
        compositeRoot["gAlbedo"] = albedo;
        compositeRoot["gOutput"] = destination;
        compositeRoot["gIrradiance"] = irradiance ?? dummyTexture(this.device, "Caustics:out:irradiance");
        composite.execute(context, destination.width, destination.height);
    }

    /**
     * The light of this frame: activeLights[lightIndex], or the first directional or distant light for -1. Null when
     * there is none, it is another light type, or its intensity is zero (the map then stays empty).
     */
    resolveLight(scene: Scene): CausticsLight | null {
        const lights = scene.activeLights;
        const isDirectional = (type: LightType): boolean => type === LightType.Directional || type === LightType.Distant;
        const light =
            this.mSettings.lightIndex < 0 ? lights.find((candidate) => isDirectional(candidate.type)) : lights[this.mSettings.lightIndex];
        if (!light || !isDirectional(light.type) || !light.dirW) return null;
        const length = Math.hypot(light.dirW.x, light.dirW.y, light.dirW.z);
        const irradiance: CausticsVector3 = [light.intensity.x, light.intensity.y, light.intensity.z];
        if (!(length > 0) || irradiance.every((value) => value === 0)) return null;
        return { direction: [light.dirW.x / length, light.dirW.y / length, light.dirW.z / length], irradiance };
    }

    /**
     * How far before its aim point a photon starts: beyond the scene bounds as seen from any aim point and, with water,
     * above the highest wave crest. 0 when the scene has no geometry.
     */
    emissionDistance(scene: Scene, light: CausticsLight): number {
        const bounds = scene.bounds;
        const minimum = [bounds.minPoint.x, bounds.minPoint.y, bounds.minPoint.z];
        const maximum = [bounds.maxPoint.x, bounds.maxPoint.y, bounds.maxPoint.z];
        if (!minimum.every(Number.isFinite) || !maximum.every(Number.isFinite)) return 0;
        const settings = this.mSettings;
        const emissionHalfDiagonal = 0.5 * Math.hypot(...this.mLayout.emissionSize);
        const boundsCenter = minimum.map((value, axis) => 0.5 * (value + maximum[axis]!));
        const boundsHalfDiagonal = 0.5 * Math.hypot(...maximum.map((value, axis) => value - minimum[axis]!));
        const centerToBounds = Math.hypot(...settings.center.map((value, axis) => value - boundsCenter[axis]!));
        let distance = emissionHalfDiagonal + centerToBounds + boundsHalfDiagonal;
        if (settings.waterEnabled) {
            const water = settings.water;
            const basis = waterPlaneBasis(water.upAxis);
            const crest = water.height + this.mWaves.reduce((total, wave) => total + wave.amplitude, 0);
            const aimHeight = settings.center.reduce((total, value, axis) => total + value * basis.up[axis]!, 0);
            const cosine = Math.max(
                -light.direction.reduce((total, value, axis) => total + value * basis.up[axis]!, 0),
                kMinimumWaterCosine,
            );
            distance = Math.max(distance, (crest - aimHeight + emissionHalfDiagonal) / cosine);
        }
        return distance + kEmissionClearance;
    }

    /** Releases the GPU buffers; the pass stays usable and recreates them on its next execute. */
    dispose(context: RenderContext): void {
        if (!this.mFlux && !this.mOwnedMap) return;
        // Recorded commands may still reference the resources; submit before destroying them.
        context.submit();
        this.mFlux?.destroy();
        this.mOwnedMap?.destroy();
        this.mFlux = null;
        this.mOwnedMap = null;
    }

    private tracePhotons(context: RenderContext, scene: Scene, light: CausticsLight, flux: Buffer): void {
        const distance = this.emissionDistance(scene, light);
        if (!(distance > 0)) return;
        const pass = this.photonPass(scene);
        const root = pass.getRootVar();
        scene.bindShaderData(root);
        this.bindPhotonConstants(root["CB"], light, distance);
        root["gFlux"] = flux;
        pass.execute(context, this.mSettings.photonGrid, this.mSettings.photonGrid);
    }

    /** The photon kernel for the scene's current defines (recompiled when they change). */
    private photonPass(scene: Scene): ComputePass {
        const defines = scene.getSceneDefines();
        const key = defines.key();
        if (!this.mPhotonPass || key !== this.mPhotonPassKey) {
            this.mPhotonPass = ComputePass.create(this.device, { path: kPhotonShaderFile, csEntry: "tracePhotons", defines });
            this.mPhotonPassKey = key;
        }
        return this.mPhotonPass;
    }

    private compositePass(entry: CompositeEntry): ComputePass {
        let pass = this.mCompositePasses.get(entry);
        if (!pass) {
            pass = ComputePass.create(this.device, { path: kCompositeShaderFile, csEntry: entry });
            this.mCompositePasses.set(entry, pass);
        }
        return pass;
    }

    /** The flux counters of the current resolution. */
    private fluxBuffer(): Buffer {
        const size = this.mSettings.resolution * this.mSettings.resolution * kCountersPerCell * kBytesPerCounter;
        if (!this.mFlux || this.mFlux.size !== size) {
            this.mFlux?.destroy();
            this.mFlux = this.device.createStructuredBuffer(kBytesPerCounter, size / kBytesPerCounter, kStorageFlags);
        }
        return this.mFlux;
    }

    /** The map texture used when the causticMap output is not connected. */
    private ownedMap(): Texture {
        const resolution = this.mSettings.resolution;
        if (!this.mOwnedMap || this.mOwnedMap.width !== resolution) {
            this.mOwnedMap?.destroy();
            this.mOwnedMap = this.device.createTexture2D(
                resolution,
                resolution,
                ResourceFormat.RGBA32Float,
                1,
                1,
                undefined,
                kStorageFlags,
            );
        }
        return this.mOwnedMap;
    }

    private bindPhotonConstants(constants: ShaderVar, light: CausticsLight, emissionDistance: number): void {
        const settings = this.mSettings;
        const layout = this.mLayout;
        const water = settings.water;
        const waterBasis = waterPlaneBasis(water.upAxis);
        constants["gTangent"] = [...layout.basis.tangent];
        constants["gPhotonGrid"] = settings.photonGrid;
        constants["gBitangent"] = [...layout.basis.bitangent];
        constants["gResolution"] = settings.resolution;
        constants["gUp"] = [...layout.basis.up];
        constants["gPlaneHeight"] = layout.planeHeight;
        constants["gEmissionMin"] = [...layout.emissionMin];
        constants["gEmissionSize"] = [...layout.emissionSize];
        constants["gRegionMin"] = [...layout.regionMin];
        constants["gRegionSize"] = [...layout.regionSize];
        constants["gReceiverBelow"] = settings.receiverRange[0];
        constants["gReceiverAbove"] = settings.receiverRange[1];
        constants["gJitter"] = settings.jitter;
        constants["gSeed"] = settings.seed;
        constants["gLightDirection"] = [...light.direction];
        constants["gMaxSpecularEvents"] = settings.maxSpecularEvents;
        constants["gEmissionDistance"] = emissionDistance;
        constants["gWaterEnabled"] = settings.waterEnabled ? 1 : 0;
        constants["gWaterIor"] = water.ior;
        constants["gWaterAbsorption"] = [...water.absorption];
        constants["gWaterCenter"] = toPlanar(waterBasis, water.center);
        constants["gWaterHalfExtent"] = [0.5 * water.extent[0], 0.5 * water.extent[1]];
        const frame = constants["gWaterFrame"];
        frame["up"] = [...waterBasis.up];
        frame["level"] = water.height;
        frame["tangent"] = [...waterBasis.tangent];
        frame["bitangent"] = [...waterBasis.bitangent];
        bindWaveSet(constants["gWaterWaves"], this.mWaves, settings.time);
    }

    private bindCompositeConstants(constants: ShaderVar, destination: Texture, perCount: CausticsVector3, hasIrradiance: boolean): void {
        const settings = this.mSettings;
        const layout = this.mLayout;
        constants["gFrameDim"] = [destination.width, destination.height];
        constants["gResolution"] = settings.resolution;
        constants["gStrength"] = settings.strength;
        constants["gTangent"] = [...layout.basis.tangent];
        constants["gPlaneHeight"] = layout.planeHeight;
        constants["gBitangent"] = [...layout.basis.bitangent];
        constants["gReceiverBelow"] = settings.receiverRange[0];
        constants["gUp"] = [...layout.basis.up];
        constants["gReceiverAbove"] = settings.receiverRange[1];
        constants["gRegionMin"] = [...layout.regionMin];
        constants["gRegionSize"] = [...layout.regionSize];
        constants["gIrradiancePerCount"] = [...perCount];
        constants["gHasIrradiance"] = hasIrradiance ? 1 : 0;
    }

    private applyUi(update: Record<string, number>): void {
        try {
            this.setProperties(new Properties(update));
        } catch {
            // A UI value outside the accepted range is ignored.
        }
    }
}

/** Fills a WaterWaveSet shader struct (as WaterSurface does); unused slots are zero (count bounds the loops). */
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

/** Every input must match the output size: the composite addresses all of them by the same pixel. */
function validateInputSizes(destination: Texture, inputs: readonly Texture[]): void {
    for (const input of inputs) {
        if (input.width !== destination.width || input.height !== destination.height) {
            throw new Error(
                `${kPassName}: an input is ${input.width}x${input.height} but the output is ${destination.width}x${destination.height}`,
            );
        }
    }
}

/** The graph allocates the map from reflect(); a mismatch means the graph has not recompiled yet. */
function validateMapSize(map: Texture, resolution: number): void {
    if (map.width !== resolution || map.height !== resolution) {
        throw new Error(`${kPassName}: causticMap is ${map.width}x${map.height} but resolution is ${resolution}; recompile the graph`);
    }
}

registerRenderPass(kPassName, (device, properties) => new Caustics(device, properties), {
    desc: "Refracted-light caustics: photons from the directional light through glass and water into a world-space map, added on diffuse receivers",
});
