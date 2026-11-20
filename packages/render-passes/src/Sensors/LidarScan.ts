/**
 * LidarScan: a spinning-LiDAR sensor model that casts one scene ray per beam and writes a range image, an intensity
 * image and a point buffer — the sensor output a perception stack consumes, rendered from the same scene as the camera.
 *
 * The sensor sits at the scene camera (position, view direction, up vector) or at an explicit pose. It has `channels`
 * rings at elevations spread evenly between elevationMin and elevationMax or given by a table, and `columns` azimuth
 * steps over [azimuthMin, azimuthMax]; LidarScanModel.ts fixes the angle conventions (ROS sensor frame: x forward,
 * y left, z up). Each beam is a closest-hit ray through the scene's software BVH (SceneRayQuery, the traversal that
 * DeferredLighting's ray-traced shadows and RainLayer's sky occlusion use); a hit at a distance in [minRange, maxRange]
 * is a return unless dropout removes it (probability dropoutProbability, per beam). Returned ranges get zero-mean
 * Gaussian noise of standard deviation rangeNoiseSigma. Dropout and noise are stateless hashes (WebFalcor SeededNoise)
 * of the sweep seed, seededHash(seed, sweepIndex), and the beam index, so a sweep is a pure function of the scene, the
 * pose and the properties: there is no history, and the same inputs give the same bits on a fresh graph.
 *
 * Intensity is a Lambertian proxy, |cos incidence| against the geometric face normal, multiplied in CosineAlbedo by the
 * luminance of the material's diffuse reflection albedo at the hit; there is no range falloff (sensors report
 * range-compensated reflectivity) and no specular or retro-reflective term.
 *
 * Inputs : none (the scene)
 * Outputs: range     (R32Float, columns x channels; world units, 0 = no return)
 *          intensity (R32Float, columns x channels; 0 = no return)
 *          points    (raw buffer, channels * columns LidarPoint records of 32 bytes; see docs/lidar-scan.md)
 * The output sizes follow channels and columns, not the graph's frame size.
 */

import {
    ComputePass,
    Properties,
    RenderPass,
    RenderPassReflection,
    ResourceBindFlags,
    ResourceFormat,
    registerRenderPass,
    type Buffer,
    type CompileData,
    type Device,
    type float3,
    type RenderContext,
    type RenderData,
    type Scene,
    type ShaderVar,
    type Texture,
} from "@web-falcor/falcor";
import { PropertyReader, type Vector3 } from "../Utils/PropertyReader.js";
import {
    LidarPoseSource,
    columnDirectionTable,
    kDefaultLidarScanSettings,
    lidarScanProperties,
    lidarSweepSeed,
    readLidarScanSettings,
    ringDirectionTable,
    sensorFrame,
    type LidarScanSettings,
    type SensorFrame,
} from "./LidarScanModel.js";

const kPassName = "LidarScan";
const kShaderFile = "RenderPasses/Sensors/LidarScan.cs.slang";

/** Bytes per LidarPoint record (float3 position, float intensity, uint ring, column, returned, reserved). */
export const kLidarPointStride = 32;
// Bytes per (cos, sin) float32 pair of the beam direction tables.
const kDirectionPairStride = 8;
const kStorageFlags = ResourceBindFlags.ShaderResource | ResourceBindFlags.UnorderedAccess;

/** Output field names of LidarScan. */
export const kLidarScanOutputs = { range: "range", intensity: "intensity", points: "points" } as const;

/** The beam direction tables on the GPU, built for one scan pattern. */
interface DirectionTables {
    readonly rings: Buffer;
    readonly columns: Buffer;
}

/** Spinning-LiDAR range image, intensity image and point buffer by scene ray casting; see the file comment. */
export class LidarScan extends RenderPass {
    private mSettings: LidarScanSettings = kDefaultLidarScanSettings;
    private mPass: ComputePass | null = null;
    private mPassDefinesKey = "";
    private mTables: DirectionTables | null = null;

    constructor(device: Device, properties: Properties) {
        super(device);
        this.setProperties(properties);
    }

    /** Validates the whole update before applying any of it; an invalid value throws and keeps the previous state. */
    override setProperties(properties: Properties): void {
        const settings = readLidarScanSettings(new PropertyReader(kPassName, properties), this.mSettings);
        const previous = this.mSettings;
        this.mSettings = settings;
        if (settings.channels !== previous.channels || settings.columns !== previous.columns) this.requestRecompile();
        if (!sameScanPattern(settings, previous)) this.mTables = null;
    }

    /** Every property, enums by name; feeding it back to setProperties is a no-op. */
    override getProperties(): Properties {
        return new Properties(lidarScanProperties(this.mSettings));
    }

    /** The current settings (read-only). */
    get settings(): LidarScanSettings {
        return this.mSettings;
    }

    override setScene(scene: Scene | null): void {
        super.setScene(scene);
        // The program depends on the scene defines; rebuild it for the new scene.
        this.mPass = null;
        this.mPassDefinesKey = "";
    }

    override reflect(_compileData: CompileData): RenderPassReflection {
        const reflection = new RenderPassReflection();
        const { channels, columns } = this.mSettings;
        reflection
            .addOutput(kLidarScanOutputs.range, "Range image: rows = rings, columns = azimuth steps; world units, 0 = no return")
            .texture2D(columns, channels)
            .format(ResourceFormat.R32Float)
            .bindFlags(kStorageFlags);
        reflection
            .addOutput(kLidarScanOutputs.intensity, "Intensity image (same layout as range); 0 = no return")
            .texture2D(columns, channels)
            .format(ResourceFormat.R32Float)
            .bindFlags(kStorageFlags);
        reflection
            .addOutput(kLidarScanOutputs.points, "Point buffer: one 32-byte LidarPoint per beam, index ring * columns + column")
            .rawBuffer(channels * columns * kLidarPointStride)
            .bindFlags(kStorageFlags);
        return reflection;
    }

    override execute(context: RenderContext, renderData: RenderData): void {
        const range = renderData.getTexture(kLidarScanOutputs.range);
        const intensity = renderData.getTexture(kLidarScanOutputs.intensity);
        const points = renderData.getBuffer(kLidarScanOutputs.points);
        if (!range || !intensity || !points) return;
        validateOutputSizes(this.mSettings, range, intensity, points);
        if (!this.scene) {
            // Nothing to hit: every beam is a miss.
            context.clearTexture(range, [0, 0, 0, 0]);
            context.clearTexture(intensity, [0, 0, 0, 0]);
            context.clearBuffer(points);
            return;
        }
        const pass = this.preparePass(this.scene);
        const tables = this.prepareTables(context);
        const root = pass.getRootVar();
        this.scene.bindShaderData(root);
        bindConstants(root["CB"], this.mSettings, this.resolveSensorFrame(this.scene));
        root["gRingDirections"] = tables.rings;
        root["gColumnDirections"] = tables.columns;
        root["gRange"] = range;
        root["gIntensity"] = intensity;
        root["gPoints"] = points;
        pass.execute(context, this.mSettings.columns, this.mSettings.channels);
    }

    /** Releases the direction tables; the pass stays usable and rebuilds them on its next execute. */
    dispose(context: RenderContext): void {
        this.releaseTables(context);
    }

    /** The sensor frame of this frame: the camera's, or the explicit pose. */
    resolveSensorFrame(scene: Scene): SensorFrame {
        if (this.mSettings.poseSource === LidarPoseSource.Explicit) {
            return sensorFrame(this.mSettings.position, this.mSettings.forward, this.mSettings.up);
        }
        const camera = scene.camera;
        const position = toVector3(camera.getPosition());
        const target = toVector3(camera.getTarget());
        const forward: Vector3 = [target[0] - position[0], target[1] - position[1], target[2] - position[2]];
        return sensorFrame(position, forward, toVector3(camera.getUpVector()));
    }

    /** The ray-casting program for the scene's current defines (recompiled when they change, e.g. new geometry types). */
    private preparePass(scene: Scene): ComputePass {
        const defines = scene.getSceneDefines();
        const key = defines.key();
        if (!this.mPass || key !== this.mPassDefinesKey) {
            this.mPass = ComputePass.create(this.device, { path: kShaderFile, defines });
            this.mPassDefinesKey = key;
        }
        return this.mPass;
    }

    /** Uploads the (cos, sin) beam tables when the scan pattern changed. */
    private prepareTables(context: RenderContext): DirectionTables {
        if (this.mTables) return this.mTables;
        this.releaseTables(context);
        const rings = ringDirectionTable(this.mSettings);
        const columns = columnDirectionTable(this.mSettings);
        this.mTables = {
            rings: this.device.createStructuredBuffer(kDirectionPairStride, rings.length / 2, ResourceBindFlags.ShaderResource, rings),
            columns: this.device.createStructuredBuffer(
                kDirectionPairStride,
                columns.length / 2,
                ResourceBindFlags.ShaderResource,
                columns,
            ),
        };
        return this.mTables;
    }

    private releaseTables(context: RenderContext): void {
        if (!this.mTables) return;
        // Recorded commands may still reference the tables; submit before destroying them.
        context.submit();
        this.mTables.rings.destroy();
        this.mTables.columns.destroy();
        this.mTables = null;
    }
}

/** True when two settings cast the same beams (same direction tables). */
function sameScanPattern(a: LidarScanSettings, b: LidarScanSettings): boolean {
    const sameTable =
        a.elevationTable.length === b.elevationTable.length && a.elevationTable.every((value, index) => value === b.elevationTable[index]);
    return (
        a.channels === b.channels &&
        a.columns === b.columns &&
        a.elevationMode === b.elevationMode &&
        a.elevationMin === b.elevationMin &&
        a.elevationMax === b.elevationMax &&
        sameTable &&
        a.azimuthMin === b.azimuthMin &&
        a.azimuthMax === b.azimuthMax
    );
}

/** Fills the CB constant buffer of LidarScan.cs.slang. */
function bindConstants(constants: ShaderVar, settings: LidarScanSettings, frame: SensorFrame): void {
    constants["gSensorPosition"] = [...frame.position];
    constants["gSensorForward"] = [...frame.forward];
    constants["gSensorLeft"] = [...frame.left];
    constants["gSensorUp"] = [...frame.up];
    constants["gChannels"] = settings.channels;
    constants["gColumns"] = settings.columns;
    constants["gMinRange"] = settings.minRange;
    constants["gMaxRange"] = settings.maxRange;
    constants["gDropoutProbability"] = settings.dropoutProbability;
    constants["gRangeNoiseSigma"] = settings.rangeNoiseSigma;
    constants["gSweepSeed"] = lidarSweepSeed(settings.seed, settings.sweepIndex);
    constants["gIntensityModel"] = settings.intensityModel;
    constants["gPointFrame"] = settings.pointFrame;
}

/** The graph allocates the outputs from reflect(); a mismatch means the graph has not recompiled yet. */
function validateOutputSizes(settings: LidarScanSettings, range: Texture, intensity: Texture, points: Buffer): void {
    const expectedBytes = settings.channels * settings.columns * kLidarPointStride;
    for (const texture of [range, intensity]) {
        if (texture.width !== settings.columns || texture.height !== settings.channels || points.size < expectedBytes) {
            throw new Error(
                `${kPassName}: outputs are ${texture.width}x${texture.height} (${points.size} point bytes) but the scan is ` +
                    `${settings.columns}x${settings.channels}; recompile the graph`,
            );
        }
    }
}

function toVector3(value: float3): Vector3 {
    return [value.x, value.y, value.z];
}

registerRenderPass(kPassName, (device, properties) => new LidarScan(device, properties), {
    desc: "Spinning-LiDAR sensor: range image, intensity image and point buffer by scene ray casting",
});
