/**
 * PlaceableVolume: a smoke puff or a fire placed in the scene as a box of density (and temperature), ray-marched per
 * pixel against the scene depth with single scattering of one light and composited over the lit colour. It gives the
 * raster and stylised pipelines local volumetric smoke and fire (catalogue V03 VolumetricFire, V04 LocalSmokeSimulation);
 * unlike FroxelFog's analytic box / sphere media it marches an explicit voxel field, which may come from
 *  - Procedural: built on the GPU every frame from `medium`, `seed`, `time`, `noiseFrequency` and `riseSpeed`
 *    (PlaceableVolumeField.cs.slang documents the smoke puff and the fire cone);
 *  - Field: voxels supplied by script or test through setField() (VolumeField.ts documents the layout);
 *  - Physics: density, temperature and burning from a SmokeFireGrid buffer.
 *  - GridVolume: the density (and emission) grid of a scene GridVolume, placed where the scene put it (including a
 *    node transform, SceneBuilder.addGridVolume(volume, nodeID)).
 * Procedural and Field volumes fill a box of `size` metres centred on `center`, turned by `rotation` (Euler XYZ
 * degrees, as a pyscene Transform's rotationEulerDeg); the field's local +y is the box's up axis.
 *
 * Shading (PlaceableVolume.cs.slang): Beer-Lambert transmittance, Henyey-Greenstein single scattering of one
 * directional or point light with optional self-shadowing, an isotropic ambient term, and for fire the emission ramp
 * of VolumeField.ts. dst = color * T + L. The march uses `steps` fixed midpoint samples between the camera (or the box
 * face) and the scene surface from posW, so geometry in front of the volume hides it and geometry inside cuts it.
 *
 * Determinism: no jitter, no history, no wall clock; animation follows only the `time` property, so a frame depends on
 * its properties, inputs and camera alone (bit-identical across fresh graphs and after any frame sequence). With
 * densityScale 0 and no emission the output equals the input colour bit for bit.
 *
 * Inputs : color (linear HDR), posW (GBufferRaster posW; w = 0 where there is no geometry)
 * Output : dst (RGBA32Float; alpha = color alpha)
 */

import {
    BlackbodySpectrum,
    ComputePass,
    FieldFlags,
    FieldType,
    Properties,
    RenderPass,
    RenderPassReflection,
    ResourceBindFlags,
    ResourceFormat,
    ResourceType,
    RuntimeError,
    spectrumToRGB,
    spectrumToXYZ,
    float3,
    type float4x4,
    getFormatBytesPerBlock,
    inverse,
    kLightDataSize,
    matrixFromQuat,
    matrixFromScaling,
    matrixFromTranslation,
    mulMat,
    packLights,
    quatFromEulerAngles,
    registerRenderPass,
    type Buffer,
    type CompileData,
    type Device,
    type Grid,
    type GridVolume,
    type RenderContext,
    type RenderData,
    type Scene,
    type Texture,
} from "@web-falcor/falcor";
import { kSmokeCellBytes, kSmokeDomainBytes } from "../Physics/SmokeFireGrid.js";
import { getCascadedShadowMapSourceInfo, kCascadeDataBytes, kCascadeDataField } from "../RasterLighting/CascadedShadowMap.js";
import { VisibilityService, kDefaultVisibilityParams, type VisibilityMode } from "../RasterLighting/VisibilityService.js";
import { addColorOutput, addTexInput } from "../Stylize/StyleCommon.js";
import { PropertyReader, type Vector3 } from "../Utils/PropertyReader.js";
import { gridVolumeToField, gridVolumeWorldToField, packVolumeField, validateVolumeField, type VolumeField } from "./VolumeField.js";

const kPassName = "PlaceableVolume";
const kMarchShader = "RenderPasses/PlaceableVolume/PlaceableVolume.cs.slang";
const kFieldShader = "RenderPasses/PlaceableVolume/PlaceableVolumeField.cs.slang";

const kFieldFormat = ResourceFormat.RGBA32Float;
const kMaximumVolumeLights = 4;
const kBlackbodyStartKelvin = 700;
const kBlackbodyStepKelvin = 100;
const kBlackbodyEntries = 17;
let blackbodyTable: number[][] | undefined;

function temperatureRadianceTable(): number[][] {
    if (!blackbodyTable) {
        // Preserve Planck's temperature-dependent output, normalized once to a 1500 K radiator.
        const reference = spectrumToXYZ(new BlackbodySpectrum(1500, false)).y;
        blackbodyTable = Array.from({ length: kBlackbodyEntries }, (_, i) => {
            const kelvin = kBlackbodyStartKelvin + i * kBlackbodyStepKelvin;
            const rgb = spectrumToRGB(new BlackbodySpectrum(kelvin, false));
            return [Math.max(0, rgb.x / reference), Math.max(0, rgb.y / reference), Math.max(0, rgb.z / reference), 0];
        });
    }
    return blackbodyTable;
}

// Procedural fields: 8^3 voxels still show a puff; 128^3 (32 MiB of RGBA32Float) is plenty for a screen-sized volume.
const kMinimumResolution = 8;
const kMaximumResolution = 128;
// Primary march samples: 4 already gives a soft blob; 512 bounds the per-pixel cost.
const kMinimumSteps = 4;
const kMaximumSteps = 512;
const kMaximumShadowSteps = 128;
// Positions and box sizes in metres; 10 km covers any scene we render.
const kMaximumCoordinate = 1e4;
const kMinimumSize = 1e-3;
// Extinction per metre at density 1: 1000 /m makes a 1 cm layer opaque.
const kMaximumDensityScale = 1000;
// |g| near 1 turns the HG lobe into a spike that a midpoint march cannot resolve.
const kMaximumAnisotropy = 0.95;
const kMaximumRadiance = 1e6;
const kMaximumEmissionStrength = 1e4;
const kMaximumNoiseFrequency = 64;
const kMinimumNoiseFrequency = 0.5;
const kMaximumRiseSpeed = 100;
const kMaximumSeed = 0xffffffff;
// Time in seconds; float32 noise coordinates keep sub-cell precision for time * riseSpeed below about 1e5.
const kMaximumTime = 1e6;
const kMaximumRotationDegrees = 360;
const kRadiansPerDegree = Math.PI / 180;
// Mirrors kHuge in PlaceableVolume.cs.slang (an infinitely distant point light never occurs: it is a parameter).
const kZeroDirectionEpsilon = 1e-12;

/** Where the voxels come from; see the file comment. */
export enum VolumeSource {
    Procedural = 0,
    Field = 1,
    GridVolume = 2,
    Physics = 3,
}

/** The kind of medium. Values mirror kMediumFire in PlaceableVolumeField.cs.slang. */
export enum VolumeMedium {
    /** Scattering only; the field's temperature is ignored. */
    Smoke = 0,
    /** Scattering plus emission from the temperature through the fire ramp. */
    Fire = 1,
}

/** The light the volume scatters. Values mirror kLightPoint in PlaceableVolume.cs.slang. */
export enum VolumeLightType {
    /** lightDirection is the direction of travel; lightIntensity is the irradiance. */
    Directional = 0,
    /** lightPosition is the light; lightIntensity / distance^2 is the irradiance. */
    Point = 1,
    /** The active scene lights, available for the physics volume source. */
    Scene = 2,
}

/** Every property of the pass, as stored after validation. */
interface PlaceableVolumeSettings {
    readonly source: VolumeSource;
    readonly medium: VolumeMedium;
    readonly gridVolume: number;
    readonly center: Vector3;
    readonly size: Vector3;
    readonly rotation: Vector3;
    readonly resolution: number;
    readonly densityScale: number;
    readonly albedo: Vector3;
    readonly anisotropy: number;
    readonly multiScatterOctaves: number;
    readonly jitter: boolean;
    readonly visMode: VisibilityMode;
    readonly lightType: VolumeLightType;
    readonly lightDirection: Vector3;
    readonly lightPosition: Vector3;
    readonly lightIntensity: Vector3;
    readonly ambient: Vector3;
    readonly emissionStrength: number;
    readonly thermalEmission: boolean;
    readonly steps: number;
    readonly shadowSteps: number;
    readonly noiseFrequency: number;
    readonly riseSpeed: number;
    readonly seed: number;
    readonly time: number;
}

/** The defaults: a 1 m smoke puff standing on the origin, lit from above at an angle. */
export const kDefaultPlaceableVolumeSettings: Readonly<PlaceableVolumeSettings> = {
    source: VolumeSource.Procedural,
    medium: VolumeMedium.Smoke,
    gridVolume: 0,
    center: [0, 0.5, 0],
    size: [1, 1, 1],
    rotation: [0, 0, 0],
    resolution: 48,
    // About 2 optical depths across the dense core: visibly thick, still see-through at the edges.
    densityScale: 4,
    albedo: [0.9, 0.9, 0.9],
    // Mild forward scattering, typical of smoke particles.
    anisotropy: 0.2,
    multiScatterOctaves: 2,
    jitter: false,
    visMode: "None",
    lightType: VolumeLightType.Directional,
    lightDirection: [0.4, -1, 0.3],
    lightPosition: [0, 3, 0],
    lightIntensity: [3, 3, 3],
    ambient: [0.05, 0.05, 0.05],
    emissionStrength: 8,
    thermalEmission: false,
    steps: 64,
    shadowSteps: 16,
    noiseFrequency: 4,
    // Noise cells per second: at frequency 4 the pattern climbs a quarter of the box in about 3 s.
    riseSpeed: 0.3,
    seed: 1,
    time: 0,
};

/** The field the march reads this frame, the matrix into its unit cube and the field's own density multiplier. */
interface PreparedField {
    readonly texture: Texture;
    readonly worldToField: float4x4;
    /** Multiplies the pass's densityScale (a GridVolume's densityScale; 1 otherwise). */
    readonly densityScale: number;
}

interface PhysicsField {
    readonly cells: Buffer;
    readonly domain: Buffer;
    readonly fine?: Buffer;
    readonly lights: Buffer;
}

/** What a GridVolume field upload was converted from. */
interface GridVolumeOrigin {
    readonly densityGrid: Grid | undefined;
    readonly emissionGrid: Grid | undefined;
    readonly emissionScale: number;
}

/** Placed smoke / fire volume, ray-marched and composited over the colour; see the file comment. */
export class PlaceableVolume extends RenderPass {
    private mSettings: PlaceableVolumeSettings = kDefaultPlaceableVolumeSettings;
    /** Voxels set by setField() (VolumeSource.Field), validated. */
    private mUserField: VolumeField | null = null;

    private mMarchPasses = new Map<string, ComputePass>();
    private mFieldPass: ComputePass | null = null;
    /** The procedural field texture, reused while the resolution stays. */
    private mProceduralTexture: Texture | null = null;
    /** The uploaded texture of mUploadedFrom (a user field or a converted GridVolume grid). */
    private mUploadedTexture: Texture | null = null;
    /** The object the uploaded texture was made from; a new object means a new upload. */
    private mUploadedFrom: object | null = null;
    /** The upload key of the GridVolume source; see gridVolumeOrigin(). */
    private mGridVolumeOrigin: GridVolumeOrigin | null = null;

    constructor(device: Device, properties: Properties) {
        super(device);
        this.setProperties(properties);
    }

    /** Validates the whole update before applying any of it; an invalid value throws and keeps the previous state. */
    override setProperties(properties: Properties): void {
        const reader = new PropertyReader(kPassName, properties);
        const current = this.mSettings;
        const settings: PlaceableVolumeSettings = {
            source: reader.enumeration("source", current.source, VolumeSource),
            medium: reader.enumeration("medium", current.medium, VolumeMedium),
            gridVolume: reader.integer("gridVolume", current.gridVolume, 0, Number.MAX_SAFE_INTEGER),
            center: reader.vector3("center", current.center, -kMaximumCoordinate, kMaximumCoordinate),
            size: reader.vector3("size", current.size, kMinimumSize, kMaximumCoordinate),
            rotation: reader.vector3("rotation", current.rotation, -kMaximumRotationDegrees, kMaximumRotationDegrees),
            resolution: reader.integer("resolution", current.resolution, kMinimumResolution, kMaximumResolution),
            densityScale: reader.number("densityScale", current.densityScale, 0, kMaximumDensityScale),
            albedo: reader.vector3("albedo", current.albedo, 0, 1),
            anisotropy: reader.number("anisotropy", current.anisotropy, -kMaximumAnisotropy, kMaximumAnisotropy),
            multiScatterOctaves: reader.integer("multiScatterOctaves", current.multiScatterOctaves, 1, 4),
            jitter: reader.boolean("jitter", current.jitter),
            visMode: reader.structured<VisibilityMode>("visMode", current.visMode, (v) => {
                if (typeof v !== "string") throw new Error(`must be a string, got ${JSON.stringify(v)}`);
                return VisibilityService.parseMode(kPassName, v);
            }),
            lightType: reader.enumeration("lightType", current.lightType, VolumeLightType),
            lightDirection: reader.vector3("lightDirection", current.lightDirection, -kMaximumCoordinate, kMaximumCoordinate),
            lightPosition: reader.vector3("lightPosition", current.lightPosition, -kMaximumCoordinate, kMaximumCoordinate),
            lightIntensity: reader.vector3("lightIntensity", current.lightIntensity, 0, kMaximumRadiance),
            ambient: reader.vector3("ambient", current.ambient, 0, kMaximumRadiance),
            emissionStrength: reader.number("emissionStrength", current.emissionStrength, 0, kMaximumEmissionStrength),
            thermalEmission: reader.boolean("thermalEmission", current.thermalEmission),
            steps: reader.integer("steps", current.steps, kMinimumSteps, kMaximumSteps),
            shadowSteps: reader.integer("shadowSteps", current.shadowSteps, 0, kMaximumShadowSteps),
            noiseFrequency: reader.number("noiseFrequency", current.noiseFrequency, kMinimumNoiseFrequency, kMaximumNoiseFrequency),
            riseSpeed: reader.number("riseSpeed", current.riseSpeed, 0, kMaximumRiseSpeed),
            seed: reader.integer("seed", current.seed, 0, kMaximumSeed),
            time: reader.number("time", current.time, 0, kMaximumTime),
        };
        reader.rejectUnknown();
        if (Math.hypot(...settings.lightDirection) <= kZeroDirectionEpsilon) {
            throw new Error(`${kPassName}: property 'lightDirection' must not be the zero vector`);
        }
        if (settings.thermalEmission && settings.source !== VolumeSource.Physics)
            throw new Error("PlaceableVolume: temperature-driven emission requires a Physics source.");
        if (settings.lightType === VolumeLightType.Scene && settings.source !== VolumeSource.Physics)
            throw new Error("PlaceableVolume: scene lighting requires a Physics source.");
        if (settings.visMode === "ShadowMap" && settings.lightType === VolumeLightType.Point)
            throw new Error("PlaceableVolume: visMode 'ShadowMap' is not supported for a Point light (use 'RayTraced' or 'None').");
        if (
            (settings.source === VolumeSource.Physics) !== (current.source === VolumeSource.Physics) ||
            settings.visMode !== current.visMode
        ) {
            this.requestRecompile();
        }
        this.mSettings = settings;
    }

    /** Every property, enums by name; feeding it back to setProperties is a no-op. */
    override getProperties(): Properties {
        const s = this.mSettings;
        return new Properties({
            source: VolumeSource[s.source]!,
            medium: VolumeMedium[s.medium]!,
            gridVolume: s.gridVolume,
            center: [...s.center],
            size: [...s.size],
            rotation: [...s.rotation],
            resolution: s.resolution,
            densityScale: s.densityScale,
            albedo: [...s.albedo],
            anisotropy: s.anisotropy,
            multiScatterOctaves: s.multiScatterOctaves,
            jitter: s.jitter,
            visMode: s.visMode,
            lightType: VolumeLightType[s.lightType]!,
            lightDirection: [...s.lightDirection],
            lightPosition: [...s.lightPosition],
            lightIntensity: [...s.lightIntensity],
            ambient: [...s.ambient],
            emissionStrength: s.emissionStrength,
            ...(s.thermalEmission && { thermalEmission: true }),
            steps: s.steps,
            shadowSteps: s.shadowSteps,
            noiseFrequency: s.noiseFrequency,
            riseSpeed: s.riseSpeed,
            seed: s.seed,
            time: s.time,
        });
    }

    /**
     * Sets the voxels VolumeSource.Field marches (null clears them). The field is validated first; an invalid field
     * throws and keeps the previous one. The voxels are uploaded on the next execute; call setField again after
     * changing the arrays of a field already set.
     */
    setField(field: VolumeField | null): void {
        if (field) validateVolumeField(field);
        this.mUserField = field;
        // Force a new upload even for the same object: its arrays may have changed.
        this.mUploadedFrom = null;
    }

    /** Bytes of GPU memory owned by the pass (the field textures). */
    get allocatedBytes(): number {
        return [this.mProceduralTexture, this.mUploadedTexture].reduce(
            (total: number, texture: Texture | null) => total + (texture ? textureBytes(texture) : 0),
            0,
        );
    }

    /** Releases the field textures; the pass stays usable and recreates them on its next execute. */
    dispose(context: RenderContext): void {
        context.submit();
        this.mProceduralTexture?.destroy();
        this.mUploadedTexture?.destroy();
        this.mProceduralTexture = null;
        this.mUploadedTexture = null;
        this.mUploadedFrom = null;
    }

    override setScene(scene: typeof this.scene): void {
        super.setScene(scene);
        this.mMarchPasses.clear();
    }

    override reflect(compileData: CompileData): RenderPassReflection {
        const reflection = new RenderPassReflection();
        addTexInput(reflection, "color", "Linear HDR color");
        addTexInput(reflection, "posW", "World position (GBufferRaster posW; w = 0 without geometry)");
        reflection.addInput("field", "Optional 3D voxel field (Texture3D RGBA32Float/RGBA16Float: r=density, g=temperature) for source=Field")
            .texture3D(0, 0, 0)
            .bindFlags(ResourceBindFlags.ShaderResource)
            .flags(FieldFlags.Optional);
        VisibilityService.addInputs(reflection);
        if (this.mSettings.source === VolumeSource.Physics) {
            const bytes = compileData.connectedResources?.getField("cells")?.width ?? kSmokeCellBytes;
            reflection.addInput("cells", "SmokeFireGrid cell state").rawBuffer(bytes).bindFlags(ResourceBindFlags.ShaderResource);
            reflection.addInput("domain", "SmokeFireGrid world domain").rawBuffer(kSmokeDomainBytes)
                .bindFlags(ResourceBindFlags.ShaderResource);
            reflection.addInput("fine", "Optional double-density medium from SmokeFireGrid.fine")
                .rawBuffer(compileData.connectedResources?.getField("fine")?.width ?? 16)
                .flags(FieldFlags.Optional).bindFlags(ResourceBindFlags.ShaderResource);
            reflection.addInternal("volumeLights", "Analytic lighting for the solved volume")
                .rawBuffer(kMaximumVolumeLights * kLightDataSize).bindFlags(ResourceBindFlags.ShaderResource);
        }
        addColorOutput(reflection, "dst", "Color with the placed volume composited", ...compileData.defaultTexDims);
        return reflection;
    }

    override compile(_context: RenderContext, compileData: CompileData): void {
        const connField = compileData.connectedResources?.getField("field");
        if (connField) {
            if (connField.type_ !== FieldType.Texture3D) {
                throw new RuntimeError(`${kPassName}: input 'field' must be a Texture3D, got ${FieldType[connField.type_]}.`);
            }
            if (connField.format_ !== ResourceFormat.RGBA32Float && connField.format_ !== ResourceFormat.RGBA16Float) {
                const fmt = ResourceFormat[connField.format_] ?? String(connField.format_);
                throw new RuntimeError(`${kPassName}: input 'field' must have format RGBA32Float or RGBA16Float, got ${fmt}.`);
            }
        }
        if (this.mSettings.visMode === "ShadowMap") {
            const connMap = compileData.connectedResources?.getField("shadowMap");
            const connCascade = compileData.connectedResources?.getField(kCascadeDataField);
            if (!connMap || connMap.type_ !== FieldType.Texture2D) {
                throw new RuntimeError(
                    `${kPassName}: visMode 'ShadowMap' requires a connected Texture2D 'shadowMap' edge (from CascadedShadowMap).`,
                );
            }
            if (!connCascade || connCascade.type_ !== FieldType.RawBuffer || connCascade.width < kCascadeDataBytes) {
                throw new RuntimeError(
                    `${kPassName}: visMode 'ShadowMap' requires a connected '${kCascadeDataField}' RawBuffer (>= ${kCascadeDataBytes} B from CascadedShadowMap).`,
                );
            }
        }
    }

    override execute(context: RenderContext, renderData: RenderData): void {
        const color = renderData.getTexture("color");
        const position = renderData.getTexture("posW");
        const destination = renderData.getTexture("dst");
        if (!color || !position || !destination) return;
        validateInputSizes(destination, [color, position]);

        const scene = this.scene;
        const physics = scene && this.mSettings.source === VolumeSource.Physics ? this.physicsField(renderData) : null;
        const field = scene && !physics ? this.prepareField(context, scene, renderData) : null;
        this.march(context, color, position, destination, scene, field, physics, renderData);
    }

    /** The field of the source in effect, or null when there is nothing to march (no field, no grid volume). */
    private prepareField(context: RenderContext, scene: Scene, renderData: RenderData): PreparedField | null {
        const s = this.mSettings;
        switch (s.source) {
            case VolumeSource.Physics: return null;
            case VolumeSource.Procedural:
                return { texture: this.buildProceduralField(context), worldToField: boxWorldToField(s), densityScale: 1 };
            case VolumeSource.Field: {
                const edgeField = renderData.getTexture("field");
                if (edgeField) {
                    if (edgeField.type !== ResourceType.Texture3D ||
                        (edgeField.format !== ResourceFormat.RGBA32Float && edgeField.format !== ResourceFormat.RGBA16Float)) {
                        throw new RuntimeError(
                            `${kPassName}: input 'field' must be a Texture3D (RGBA32Float or RGBA16Float), got ${ResourceType[edgeField.type]} ${ResourceFormat[edgeField.format]}.`,
                        );
                    }
                    return { texture: edgeField, worldToField: boxWorldToField(s), densityScale: 1 };
                }
                if (!this.mUserField) return null;
                const texture = this.uploadField(context, this.mUserField, this.mUserField);
                return { texture, worldToField: boxWorldToField(s), densityScale: 1 };
            }
            case VolumeSource.GridVolume: {
                const volume = scene.gridVolumes[s.gridVolume];
                if (!volume?.densityGrid) return null;
                // The voxels are converted once per grid and emission scale (a sequence frame is a new grid); the
                // placement is read every frame, so moving the volume needs no conversion.
                const origin = this.gridVolumeOrigin(volume);
                const texture =
                    this.mUploadedFrom === origin ? this.mUploadedTexture! : this.uploadField(context, gridVolumeToField(volume), origin);
                return { texture, worldToField: gridVolumeWorldToField(volume), densityScale: volume.densityScale };
            }
        }
    }

    /** One object per (density grid, emission grid, emission scale) of a volume, the upload cache key. */
    private gridVolumeOrigin(volume: GridVolume): object {
        const previous = this.mGridVolumeOrigin;
        if (
            previous &&
            previous.densityGrid === volume.densityGrid &&
            previous.emissionGrid === volume.emissionGrid &&
            previous.emissionScale === volume.emissionScale
        ) {
            return previous;
        }
        this.mGridVolumeOrigin = {
            densityGrid: volume.densityGrid,
            emissionGrid: volume.emissionGrid,
            emissionScale: volume.emissionScale,
        };
        return this.mGridVolumeOrigin;
    }

    /** PlaceableVolumeField.cs.slang into the procedural texture (rebuilt every frame: it depends on time). */
    private buildProceduralField(context: RenderContext): Texture {
        const s = this.mSettings;
        const resolution = s.resolution;
        if (!this.mProceduralTexture || this.mProceduralTexture.width !== resolution) {
            context.submit();
            this.mProceduralTexture?.destroy();
            this.mProceduralTexture = this.device.createTexture3D(
                resolution,
                resolution,
                resolution,
                kFieldFormat,
                1,
                ResourceBindFlags.ShaderResource | ResourceBindFlags.UnorderedAccess,
            );
        }
        this.mFieldPass ??= ComputePass.create(this.device, { path: kFieldShader });
        const root = this.mFieldPass.getRootVar();
        const constants = root["CB"];
        constants["gResolution"] = [resolution, resolution, resolution];
        constants["gMedium"] = s.medium;
        constants["gSeed"] = s.seed;
        constants["gTime"] = s.time;
        constants["gNoiseFrequency"] = s.noiseFrequency;
        constants["gRiseSpeed"] = s.riseSpeed;
        root["gField"] = this.mProceduralTexture;
        this.mFieldPass.execute(context, resolution, resolution, resolution);
        return this.mProceduralTexture;
    }

    /** Uploads `field` unless the texture already holds the voxels of `origin`. */
    private uploadField(context: RenderContext, field: VolumeField, origin: object): Texture {
        if (this.mUploadedFrom === origin && this.mUploadedTexture) return this.mUploadedTexture;
        context.submit();
        this.mUploadedTexture?.destroy();
        this.mUploadedTexture = this.device.createTexture3D(
            field.width,
            field.height,
            field.depth,
            kFieldFormat,
            1,
            ResourceBindFlags.ShaderResource,
        );
        this.mUploadedTexture.setSubresourceBlob(0, 0, packVolumeField(field));
        this.mUploadedFrom = origin;
        return this.mUploadedTexture;
    }

    private physicsField(data: RenderData): PhysicsField {
        const cells = data.getBuffer("cells");
        const domain = data.getBuffer("domain");
        const fine = data.getBuffer("fine");
        if (!cells || cells.size < kSmokeCellBytes || cells.size % kSmokeCellBytes !== 0 ||
            !domain || domain.size !== kSmokeDomainBytes) {
            throw new Error("PlaceableVolume requires the SmokeFireGrid cells and domain buffers.");
        }
        if (fine && fine.size !== 4 * cells.size)
            throw new Error("SmokeFireGrid.fine must hold eight float4s per base SmokeCell.");
        return { cells, domain, fine, lights: data.getBuffer("volumeLights")! };
    }

    /** PlaceableVolume.cs.slang: march and composite (a straight copy without a scene or a field). */
    private march(
        context: RenderContext,
        color: Texture,
        position: Texture,
        destination: Texture,
        scene: Scene | null,
        field: PreparedField | null,
        physics: PhysicsField | null,
        renderData: RenderData,
    ): void {
        const s = this.mSettings;
        const useVis = Boolean(scene && (field || physics) && s.visMode !== "None");
        const shadowMapTex = useVis && s.visMode === "ShadowMap" ? renderData.getTexture("shadowMap") : undefined;
        const cascadeBuf = useVis && s.visMode === "ShadowMap" ? renderData.getBuffer(kCascadeDataField) : undefined;
        const csmInfo = cascadeBuf ? getCascadedShadowMapSourceInfo(renderData, cascadeBuf) : undefined;
        const requestedLightIndex = csmInfo ? csmInfo.lightIndex : -1;
        const vis = useVis ? VisibilityService.resolve(s.visMode, renderData, scene!, requestedLightIndex) : null;
        let shadowMapLightIndex = 0xffffffff;
        if (useVis && s.visMode === "ShadowMap") {
            if (!vis || vis.mode !== "ShadowMap" || !shadowMapTex || !cascadeBuf || cascadeBuf.size < kCascadeDataBytes) {
                throw new RuntimeError(
                    `${kPassName}: visMode 'ShadowMap' requires connected 'shadowMap' and '${kCascadeDataField}' (>= ${kCascadeDataBytes} B) from CascadedShadowMap.`,
                );
            }
            if (!csmInfo || !csmInfo.active || csmInfo.cascadeCount <= 0 || csmInfo.lightIndex < 0) {
                throw new RuntimeError(
                    `${kPassName}: visMode 'ShadowMap' requires an active CascadedShadowMap producer paired with the bound '${kCascadeDataField}' buffer.`,
                );
            }
            if (csmInfo.shadowMap !== shadowMapTex) {
                throw new RuntimeError(
                    `${kPassName}: visMode 'ShadowMap' requires 'shadowMap' and '${kCascadeDataField}' to come from the same CascadedShadowMap producer.`,
                );
            }
            const ownerIndex = csmInfo.lightIndex;
            const csmLight = scene!.activeLights[ownerIndex];
            if (!csmLight || !csmLight.dirW) {
                throw new RuntimeError(`${kPassName}: visMode 'ShadowMap' CSM owner lightIndex ${ownerIndex} is not an active directional light.`);
            }
            if (s.lightType === VolumeLightType.Directional) {
                const ld = s.lightDirection;
                const ll = Math.hypot(ld[0], ld[1], ld[2]) || 1;
                const cd = csmLight.dirW;
                const cl = Math.hypot(cd.x, cd.y, cd.z) || 1;
                const align = (ld[0] * cd.x + ld[1] * cd.y + ld[2] * cd.z) / (ll * cl);
                if (align < 0.999) {
                    throw new RuntimeError(
                        `${kPassName}: visMode 'ShadowMap' requires 'lightDirection' to match the scene CSM owner light ${ownerIndex} direction (dot=${align.toFixed(4)} < 0.999); use 'RayTraced' or 'None' for other lights.`,
                    );
                }
            }
            shadowMapLightIndex = ownerIndex;
        }
        const defines = useVis ? scene!.getSceneDefines().addAll(vis!.defines) : undefined;
        let passKey = physics && scene ? "phys" : "vol";
        if (defines) {
            if (physics && scene) defines.add("PHYSICS_GRID", 1);
            passKey = `${passKey}:${defines.key()}`;
        }
        let pass = this.mMarchPasses.get(passKey);
        if (!pass) {
            const passDefines = defines ?? (physics && scene ? { PHYSICS_GRID: 1 } : undefined);
            pass = ComputePass.create(this.device, { path: kMarchShader, defines: passDefines });
            this.mMarchPasses.set(passKey, pass);
        }
        const root = pass.getRootVar();
        if (useVis) {
            scene!.bindShaderData(root);
            vis!.bind(root, kDefaultVisibilityParams);
        }
        const constants = root["CB"];
        const bypass = !scene || (!field && !physics);
        constants["gFrameDim"] = [destination.width, destination.height];
        constants["gBypass"] = bypass ? 1 : 0;
        if (scene && (field || physics)) {
            const camera = scene.camera;
            const eye = camera.getPosition();
            constants["gCameraPos"] = [eye.x, eye.y, eye.z];
            constants["gInvViewProj"] = matrixRows(inverse(camera.getViewProjMatrix()), 4);
            if (physics) {
                const lights = s.lightType === VolumeLightType.Scene ? scene.activeLights.slice(0, kMaximumVolumeLights) : [];
                if (lights.length > 0) physics.lights.setBlob(packLights(lights));
                constants["gVolumeLightCount"] = lights.length;
                root["gVolumeLights"] = physics.lights;
                root["gPhysicsCells"] = physics.cells;
                root["gPhysicsDomain"] = physics.domain;
                root["gFineMedium"] = physics.fine ?? physics.cells;
                constants["gUseFine"] = Number(!!physics.fine);
                constants["gUseThermal"] = Number(s.thermalEmission);
                if (s.thermalEmission) constants["gBlackbody"] = temperatureRadianceTable();
                constants["gPhysicsCellCount"] = physics.cells.size / kSmokeCellBytes;
            } else if (field) {
                constants["gWorldToField"] = matrixRows(field.worldToField, 3);
                constants["gFieldDim"] = [field.texture.width, field.texture.height, field.texture.depth];
                root["gField"] = field.texture;
            }
        } else {
            // The bypass copies colour; the field binding only has to be valid.
            root["gField"] = this.placeholderField(context);
        }
        constants["gSteps"] = s.steps;
        constants["gShadowSteps"] = s.shadowSteps;
        constants["gEmissive"] = s.medium === VolumeMedium.Fire ? 1 : 0;
        constants["gAlbedo"] = [...s.albedo];
        constants["gSigmaScale"] = s.densityScale * (field?.densityScale ?? 1);
        constants["gLightRadiance"] = [...s.lightIntensity];
        constants["gAnisotropy"] = s.anisotropy;
        constants["gLightVector"] = s.lightType === VolumeLightType.Point ? [...s.lightPosition] : [...s.lightDirection];
        constants["gLightType"] = s.lightType;
        constants["gAmbient"] = [...s.ambient];
        constants["gEmissionStrength"] = s.emissionStrength;
        constants["gMultiScatterOctaves"] = s.multiScatterOctaves;
        constants["gJitter"] = s.jitter ? 1 : 0;
        constants["gSeed"] = s.seed >>> 0;
        constants["gShadowMapLightIndex"] = shadowMapLightIndex;
        root["gColor"] = color;
        root["gPosition"] = position;
        root["gOutput"] = destination;
        pass.execute(context, destination.width, destination.height);
    }

    /** A one-voxel empty field for the bypass binding. */
    private placeholderField(context: RenderContext): Texture {
        const empty: VolumeField = { width: 1, height: 1, depth: 1, density: new Float32Array(1) };
        return this.uploadField(context, empty, kPlaceholderOrigin);
    }
}

/** Identity of the placeholder field's upload. */
const kPlaceholderOrigin = {};

/**
 * World -> unit-cube matrix of the placed box: the box is translate(center) * rotate(rotation) * scale(size) applied
 * to the cube [-0.5, 0.5]^3, and the field's unit cube is that cube shifted by +0.5.
 */
export function boxWorldToField(settings: Pick<PlaceableVolumeSettings, "center" | "size" | "rotation">): float4x4 {
    const radians = settings.rotation.map((degrees) => degrees * kRadiansPerDegree);
    const rotation = matrixFromQuat(quatFromEulerAngles(new float3(radians[0]!, radians[1]!, radians[2]!)));
    const fieldToWorld = mulMat(
        mulMat(mulMat(matrixFromTranslation(new float3(...settings.center)), rotation), matrixFromScaling(new float3(...settings.size))),
        matrixFromTranslation(new float3(-0.5, -0.5, -0.5)),
    );
    return inverse(fieldToWorld);
}

/** The first `count` rows of a row-major matrix, as float4s. */
function matrixRows(matrix: float4x4, count: number): number[][] {
    return Array.from({ length: count }, (_row, row) => [matrix.get(row, 0), matrix.get(row, 1), matrix.get(row, 2), matrix.get(row, 3)]);
}

function textureBytes(texture: Texture): number {
    return texture.width * texture.height * Math.max(texture.depth, 1) * getFormatBytesPerBlock(texture.format);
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

registerRenderPass(kPassName, (device, properties) => new PlaceableVolume(device, properties), {
    desc: "Placed volumetric smoke or fire (procedural, scripted voxels or a scene GridVolume) ray-marched over the colour",
});
