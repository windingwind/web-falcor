/** LidarScan settings, scan pattern and sensor frame: the CPU half of the sensor model (no GPU needed). */
import { describe, expect, it } from "vitest";
import { Properties, type Device } from "@web-falcor/falcor";
import {
    LidarElevationMode,
    LidarIntensityModel,
    LidarPointFrame,
    LidarPoseSource,
    LidarScan,
    columnAzimuths,
    columnDirectionTable,
    kDefaultLidarScanSettings,
    lidarSweepSeed,
    ringDirectionTable,
    ringElevations,
    sensorBeamDirection,
    sensorFrame,
    sensorToWorldDirection,
    type LidarScanSettings,
} from "../src/index.js";

// setProperties and getProperties never touch the device.
const kNoDevice = {} as Device;

function settingsWith(overrides: Partial<LidarScanSettings>): LidarScanSettings {
    return { ...kDefaultLidarScanSettings, ...overrides };
}

describe("LidarScan scan pattern", () => {
    it("spreads uniform rings from elevationMax (row 0) down to elevationMin, both included", () => {
        expect(ringElevations(settingsWith({ channels: 5, elevationMin: -20, elevationMax: 20 }))).toEqual([20, 10, 0, -10, -20]);
        expect(ringElevations(settingsWith({ channels: 1, elevationMin: -20, elevationMax: 10 }))).toEqual([-5]);
    });

    it("takes the elevation table as is, in row order", () => {
        const table = [2, -8, 0, -24.9];
        const settings = settingsWith({ channels: 4, elevationMode: LidarElevationMode.Table, elevationTable: table });
        expect(ringElevations(settings)).toEqual(table);
    });

    it("puts columns at the centre of equal azimuth steps, leftmost (largest azimuth) first", () => {
        expect(columnAzimuths(settingsWith({ columns: 4, azimuthMin: -180, azimuthMax: 180 }))).toEqual([135, 45, -45, -135]);
        expect(columnAzimuths(settingsWith({ columns: 2, azimuthMin: -30, azimuthMax: 30 }))).toEqual([15, -15]);
    });

    it("builds float32 (cos, sin) tables whose beams are unit vectors in the sensor frame", () => {
        const settings = settingsWith({ channels: 3, elevationMin: -30, elevationMax: 30, columns: 4 });
        const rings = ringDirectionTable(settings);
        const columns = columnDirectionTable(settings);
        expect(rings).toHaveLength(6);
        expect(columns).toHaveLength(8);
        // Ring 1 is horizontal and column 1 sits at azimuth 45 degrees: forward-left.
        const beam = sensorBeamDirection(rings, columns, 1, 1);
        expect(beam[0]).toBeCloseTo(Math.SQRT1_2, 6);
        expect(beam[1]).toBeCloseTo(Math.SQRT1_2, 6);
        expect(beam[2]).toBeCloseTo(0, 6);
        expect(Math.hypot(...sensorBeamDirection(rings, columns, 0, 3))).toBeCloseTo(1, 6);
    });
});

describe("LidarScan sensor frame", () => {
    it("is x forward, y left, z up (ROS), with up made orthogonal to forward", () => {
        // A camera looking down -z with +y up: the sensor's left is world -x.
        const frame = sensorFrame([0, 1.5, 0], [0, 0, -1], [0, 1, 0]);
        expect(frame.left).toEqual([-1, 0, 0]);
        const tilted = sensorFrame([0, 0, 0], [0, -1, -1], [0, 1, 0]);
        expect(tilted.up[1]).toBeCloseTo(Math.SQRT1_2, 12);
        expect(tilted.up[2]).toBeCloseTo(-Math.SQRT1_2, 12);
        expect(sensorToWorldDirection(frame, [0, 1, 0])).toEqual([-1, 0, 0]);
    });

    it("rejects zero and parallel directions", () => {
        expect(() => sensorFrame([0, 0, 0], [0, 0, 0], [0, 1, 0])).toThrow(/'forward' must be a non-zero direction/);
        expect(() => sensorFrame([0, 0, 0], [0, 1, 0], [0, -1, 0])).toThrow(/must not be parallel/);
    });
});

describe("LidarScan properties", () => {
    it("round-trips every property, enums by name", () => {
        const pass = new LidarScan(
            kNoDevice,
            new Properties({
                poseSource: "Explicit",
                position: [1, 2, 3],
                forward: [1, 0, 0],
                up: [0, 0, 1],
                channels: 4,
                elevationMode: "Table",
                elevationTable: [3, 1, -1, -3],
                columns: 360,
                azimuthMin: -90,
                azimuthMax: 90,
                minRange: 1,
                maxRange: 50,
                dropoutProbability: 0.1,
                rangeNoiseSigma: 0.02,
                seed: 7,
                sweepIndex: 3,
                intensityModel: "Cosine",
                pointFrame: "World",
            }),
        );
        expect(pass.settings.poseSource).toBe(LidarPoseSource.Explicit);
        expect(pass.settings.intensityModel).toBe(LidarIntensityModel.Cosine);
        expect(pass.settings.pointFrame).toBe(LidarPointFrame.World);
        const copy = new LidarScan(kNoDevice, pass.getProperties());
        expect(copy.getProperties().toJSON()).toEqual(pass.getProperties().toJSON());
    });

    it("rejects an invalid update atomically, keeping every previous value", () => {
        const pass = new LidarScan(kNoDevice, new Properties({ channels: 16, rangeNoiseSigma: 0.01 }));
        const before = pass.getProperties().toJSON();
        const invalidUpdates: [Record<string, unknown>, RegExp][] = [
            [{ channels: 8, dropoutProbability: 1.5 }, /'dropoutProbability' must be a finite number in \[0, 1\]/],
            [{ channels: 0 }, /'channels' must be an integer in \[1, 256\]/],
            [{ columns: 4.5 }, /'columns' must be an integer/],
            [{ seed: -1 }, /'seed' must be an integer in \[0, 4294967295\]/],
            [{ intensityModel: "Phong" }, /one of Cosine, CosineAlbedo/],
            [{ elevationMin: 20, elevationMax: 10 }, /elevationMin \(20\) must not exceed elevationMax \(10\)/],
            [{ azimuthMin: 0, azimuthMax: 0 }, /azimuthMax - azimuthMin must be in \(0, 360\]/],
            [{ azimuthMin: -300, azimuthMax: 300 }, /azimuthMax - azimuthMin must be in \(0, 360\]/],
            [{ minRange: 10, maxRange: 5 }, /minRange \(10\) must be below maxRange \(5\)/],
            [{ elevationMode: "Table", elevationTable: [1, 2] }, /elevationTable has 2 entries but channels is 16/],
            [{ forward: [0, 1, 0], up: [0, 1, 0] }, /must not be parallel/],
            [{ rangeNoise: 0.1 }, /unknown property 'rangeNoise'/],
        ];
        for (const [update, message] of invalidUpdates) {
            expect(() => pass.setProperties(new Properties(update as never))).toThrow(message);
            expect(pass.getProperties().toJSON()).toEqual(before);
        }
    });

    it("asks the graph to recompile only when the output size changes", () => {
        const pass = new LidarScan(kNoDevice, new Properties({}));
        pass.recompileRequested = false;
        pass.setProperties(new Properties({ dropoutProbability: 0.2, seed: 4 }));
        expect(pass.recompileRequested).toBe(false);
        pass.setProperties(new Properties({ columns: 512 }));
        expect(pass.recompileRequested).toBe(true);
    });

    it("draws an independent pattern per sweep index", () => {
        expect(lidarSweepSeed(7, 0)).not.toBe(lidarSweepSeed(7, 1));
        expect(lidarSweepSeed(7, 0)).not.toBe(lidarSweepSeed(8, 0));
        expect(lidarSweepSeed(7, 1)).toBe(lidarSweepSeed(7, 1));
    });
});
