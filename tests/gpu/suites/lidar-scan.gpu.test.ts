/**
 * LidarScan tests on a synthetic yard built in the test: a floor (y = 0), a wall (z = -8, facing +z) and an open box,
 * all axis-aligned rectangles with known materials. Every expectation is computed on the CPU from the sensor model
 * (LidarScanModel.ts beam tables and sensor frame) and an exact ray-rectangle intersection, not from the shader:
 *  - analytic ranges, |cos incidence| and the point buffer layout (sensor and world frame), noise and dropout off;
 *  - CosineAlbedo = Cosine x luminance(material albedo); min/max range gating;
 *  - dropout: the exact seeded beams, the dropped share within a binomial bound, survivors untouched;
 *  - range noise: per-beam parity with a CPU Box-Muller of the same seeded uniforms, residual mean and standard
 *    deviation within statistical bounds, a new seed or sweep index changes the pattern;
 *  - explicit pose, elevation table with non-default output size, fresh-graph bitwise repeat, cold vs consecutive,
 *    invalid property updates rejected atomically on a live graph.
 * Beams that graze a rectangle edge (within kEdgeMargin) are ambiguous between hit and miss in float32 and are skipped.
 */
import {
    LightType,
    Properties,
    RenderGraph,
    Scene,
    float2,
    float3,
    float4,
    seededUniform,
    type Buffer,
    type Device,
} from "@web-falcor/falcor";
import {
    LidarScan,
    columnDirectionTable,
    kLidarPointStride,
    lidarSweepSeed,
    ringDirectionTable,
    sensorBeamDirection,
    sensorFrame,
    sensorToWorldDirection,
    type LidarScanSettings,
    type SensorFrame,
} from "@web-falcor/render-passes";
import { gpuTest, expectEq, saveArtifact } from "../harness/registry.js";
import { bitwiseEqual, log, read, type V3 } from "./stylize-helpers.js";
import { coldVsConsecutive } from "./fx-helpers.js";

/** A world axis: 0 = x, 1 = y, 2 = z. */
type Axis = 0 | 1 | 2;

/** An axis-aligned rectangle: the plane coordinate[axis] = offset, bounded by lo/hi on the two other axes. */
interface Rectangle {
    readonly axis: Axis;
    readonly offset: number;
    readonly lo: V3;
    readonly hi: V3;
    readonly material: number;
}

// Linear diffuse albedos of the floor, the wall and the box (metallic 0, so diffuse reflection albedo = base colour).
// Dyadic values: exact in the half-float material data.
const kAlbedo: V3[] = [
    [0.75, 0.75, 0.75],
    [0.25, 0.5, 0.125],
    [0.75, 0.125, 0.0625],
];
const kFloorHalfSize = 30;
const kWallZ = -8;
const kWallHeight = 12;
const kBoxMin: V3 = [1, 0, -4];
const kBoxMax: V3 = [2.5, 1.2, -2.5];

const kRectangles: Rectangle[] = [
    { axis: 1, offset: 0, lo: [-kFloorHalfSize, 0, -kFloorHalfSize], hi: [kFloorHalfSize, 0, kFloorHalfSize], material: 0 },
    { axis: 2, offset: kWallZ, lo: [-kFloorHalfSize, 0, kWallZ], hi: [kFloorHalfSize, kWallHeight, kWallZ], material: 1 },
    { axis: 1, offset: kBoxMax[1], lo: [kBoxMin[0], kBoxMax[1], kBoxMin[2]], hi: [kBoxMax[0], kBoxMax[1], kBoxMax[2]], material: 2 },
    { axis: 0, offset: kBoxMin[0], lo: [kBoxMin[0], kBoxMin[1], kBoxMin[2]], hi: [kBoxMin[0], kBoxMax[1], kBoxMax[2]], material: 2 },
    { axis: 0, offset: kBoxMax[0], lo: [kBoxMax[0], kBoxMin[1], kBoxMin[2]], hi: [kBoxMax[0], kBoxMax[1], kBoxMax[2]], material: 2 },
    { axis: 2, offset: kBoxMin[2], lo: [kBoxMin[0], kBoxMin[1], kBoxMin[2]], hi: [kBoxMax[0], kBoxMax[1], kBoxMin[2]], material: 2 },
    { axis: 2, offset: kBoxMax[2], lo: [kBoxMin[0], kBoxMin[1], kBoxMax[2]], hi: [kBoxMax[0], kBoxMax[1], kBoxMax[2]], material: 2 },
];

// The camera (and so the default sensor) stands 1.5 units above the floor looking down -z at the wall.
const kSensorPosition: V3 = [0, 1.5, 0];
const kSensorTarget: V3 = [0, 1.5, -1];

/** 16 rings from +20 to -40 degrees (4 degree spacing, 0 included) and 256 columns over a full sweep. */
const kBaseProperties = {
    channels: 16,
    elevationMin: -40,
    elevationMax: 20,
    columns: 256,
    minRange: 0.1,
    maxRange: 60,
    intensityModel: "Cosine",
};

// A beam closer than this (world units) to a rectangle edge, or to the min/max range, may go either way in float32.
const kEdgeMargin = 1e-3;
// Float32 ray setup and Moller-Trumbore on rectangles 60 units wide: ~1e-6 relative; grazing floor beams amplify it.
const kRelativeRangeTolerance = 1e-4;
// |cos| from a float32 face normal and beam direction.
const kCosineTolerance = 1e-5;
// Float32 log/cos in the shader's Box-Muller against the float64 CPU transform, in units of sigma.
const kNoiseParityTolerance = 1e-3;
// Statistical bounds: 5 standard errors (two-sided p ~ 6e-7 per check).
const kSigmaBound = 5;
// Rec. 709 luminance weights, as luminance() in Utils/Color/ColorHelpers.slang.
const kLuminance: V3 = [0.2126, 0.7152, 0.0722];

// 32-bit words per LidarPoint record.
const kWordsPerPoint = kLidarPointStride / 4;

let sharedScene: Scene | null = null;
let graphCount = 0;

/** The yard scene, built once per file (one scene per device in the GPU suite). */
function yardScene(device: Device): Scene {
    if (sharedScene) return sharedScene;
    const meshes = kRectangles.map((rectangle) => rectangleMesh(rectangle));
    const materials = kAlbedo.map((albedo) => ({
        // A211 p2: the reported diffuse albedo is the layered BSDF's (diffuse x (1 - dielectric specular albedo)); ior 1 removes the dielectric layer, so it equals the base colour.
        header: { ior: 1 },
        basic: { baseColor: new float4(albedo[0], albedo[1], albedo[2], 1), specular: new float4(0, 0.6, 0, 0) },
    }));
    sharedScene = new Scene(device, meshes, materials, [
        { type: LightType.Directional, dirW: new float3(0.4, -1, 0.3), intensity: new float3(3, 3, 3) },
    ]);
    return sharedScene;
}

function rectangleMesh(rectangle: Rectangle) {
    const [u, v] = inPlaneAxes(rectangle.axis);
    const corner = (cu: number, cv: number): V3 => {
        const point: V3 = [0, 0, 0];
        point[rectangle.axis] = rectangle.offset;
        point[u] = cu;
        point[v] = cv;
        return point;
    };
    const corners = [
        corner(rectangle.lo[u], rectangle.lo[v]),
        corner(rectangle.hi[u], rectangle.lo[v]),
        corner(rectangle.hi[u], rectangle.hi[v]),
        corner(rectangle.lo[u], rectangle.hi[v]),
    ];
    const normal: V3 = [0, 0, 0];
    normal[rectangle.axis] = 1;
    const uv = [new float2(0, 0), new float2(1, 0), new float2(1, 1), new float2(0, 1)];
    return {
        vertices: corners.map((p, i) => ({
            position: new float3(...p),
            normal: new float3(...normal),
            tangent: new float4(1, 0, 0, 1),
            texCrd: uv[i]!,
        })),
        indices: new Uint32Array([0, 1, 2, 0, 2, 3]),
        materialID: rectangle.material,
    };
}

function inPlaneAxes(axis: Axis): [Axis, Axis] {
    return axis === 0 ? [1, 2] : axis === 1 ? [0, 2] : [0, 1];
}

function placeCamera(scene: Scene, position: V3 = kSensorPosition, target: V3 = kSensorTarget): void {
    scene.camera.setPosition(new float3(...position));
    scene.camera.setTarget(new float3(...target));
    scene.camera.setUpVector(new float3(0, 1, 0));
    scene.camera.setAspectRatio(1);
}

// ------------------------------------------------------------------------------------------------- CPU reference

/** Closest analytic hit of one beam. */
interface BeamHit {
    readonly distance: number;
    readonly rectangle: Rectangle | null;
    /** Grazes an edge or a range limit: either outcome is acceptable. */
    readonly ambiguous: boolean;
}

function castBeam(origin: V3, direction: V3, minRange: number, maxRange: number): BeamHit {
    const candidates: { distance: number; margin: number; rectangle: Rectangle }[] = [];
    for (const rectangle of kRectangles) {
        const along = direction[rectangle.axis];
        if (along === 0) continue;
        const distance = (rectangle.offset - origin[rectangle.axis]) / along;
        if (!(distance > 0)) continue;
        let margin = Infinity;
        for (const axis of inPlaneAxes(rectangle.axis)) {
            const coordinate = origin[axis]! + distance * direction[axis]!;
            margin = Math.min(margin, coordinate - rectangle.lo[axis]!, rectangle.hi[axis]! - coordinate);
        }
        candidates.push({ distance, margin, rectangle });
    }
    const inside = candidates.filter((candidate) => candidate.margin >= 0);
    const closest = inside.reduce<(typeof inside)[number] | null>((best, c) => (!best || c.distance < best.distance ? c : best), null);
    const closestDistance = closest?.distance ?? Infinity;
    const grazes = candidates.some((c) => Math.abs(c.margin) < kEdgeMargin && c.distance < closestDistance + kEdgeMargin);
    const nearLimit =
        closest !== null && (Math.abs(closestDistance - minRange) < kEdgeMargin || Math.abs(closestDistance - maxRange) < kEdgeMargin);
    if (!closest || closestDistance > maxRange) return { distance: 0, rectangle: null, ambiguous: grazes || nearLimit };
    return { distance: closestDistance, rectangle: closest.rectangle, ambiguous: grazes || nearLimit };
}

/** Expected noiseless sweep, beam by beam (index ring * columns + column). */
interface AnalyticSweep {
    readonly settings: LidarScanSettings;
    readonly frame: SensorFrame;
    readonly sensorDirections: V3[];
    readonly worldDirections: V3[];
    readonly hits: BeamHit[];
    /** Range of a return in [minRange, maxRange], 0 otherwise. */
    readonly range: Float64Array;
    readonly cosine: Float64Array;
}

function analyticSweep(settings: LidarScanSettings, frame: SensorFrame): AnalyticSweep {
    const rings = ringDirectionTable(settings);
    const columns = columnDirectionTable(settings);
    const count = settings.channels * settings.columns;
    const sweep: AnalyticSweep = {
        settings,
        frame,
        sensorDirections: [],
        worldDirections: [],
        hits: [],
        range: new Float64Array(count),
        cosine: new Float64Array(count),
    };
    for (let ring = 0; ring < settings.channels; ring++) {
        for (let column = 0; column < settings.columns; column++) {
            const sensorDirection = sensorBeamDirection(rings, columns, ring, column);
            const worldDirection = sensorToWorldDirection(frame, sensorDirection);
            const hit = castBeam(frame.position, worldDirection, settings.minRange, settings.maxRange);
            const beam = sweep.hits.length;
            sweep.sensorDirections.push(sensorDirection);
            sweep.worldDirections.push(worldDirection);
            sweep.hits.push(hit);
            if (hit.rectangle && hit.distance >= settings.minRange) {
                sweep.range[beam] = hit.distance;
                sweep.cosine[beam] = Math.abs(worldDirection[hit.rectangle.axis]!) / Math.hypot(...worldDirection);
            }
        }
    }
    return sweep;
}

function settingsOf(properties: Record<string, unknown>): LidarScanSettings {
    return new LidarScan({} as Device, new Properties(properties as never)).settings;
}

function cameraFrame(): SensorFrame {
    return sensorFrame(kSensorPosition, [0, 0, -1], [0, 1, 0]);
}

/** CPU Box-Muller of the shader's two seeded uniforms. */
function standardNormal(sweepSeed: number, beam: number): number {
    const radius = Math.sqrt(-2 * Math.log(1 - seededUniform(sweepSeed, beam, 2)));
    return radius * Math.cos(2 * Math.PI * seededUniform(sweepSeed, beam, 3));
}

function dropped(settings: LidarScanSettings, beam: number): boolean {
    return seededUniform(lidarSweepSeed(settings.seed, settings.sweepIndex), beam, 1) < Math.fround(settings.dropoutProbability);
}

// ------------------------------------------------------------------------------------------------- GPU side

/** One sweep read back from the GPU. */
interface Sweep {
    readonly range: Float32Array;
    readonly intensity: Float32Array;
    /** Raw point records: 8 words per beam. */
    readonly pointFloats: Float32Array;
    readonly pointWords: Uint32Array;
}

/** A one-pass graph around a LidarScan instance. */
class LidarFixture {
    readonly graph: RenderGraph;
    readonly pass: LidarScan;

    constructor(
        private readonly mDevice: Device,
        scene: Scene,
        properties: Record<string, unknown>,
    ) {
        this.pass = new LidarScan(mDevice, new Properties(properties as never));
        this.graph = new RenderGraph(mDevice, `LidarScanTest${++graphCount}`);
        // The frame size is irrelevant to LidarScan: its outputs follow channels x columns.
        this.graph.onResize(64, 64);
        this.graph.addPass(this.pass, "L");
        for (const output of ["L.range", "L.intensity", "L.points"]) this.graph.markOutput(output);
        this.graph.setScene(scene);
    }

    async render(): Promise<Sweep> {
        this.graph.execute(this.mDevice.renderContext);
        const range = await read(this.mDevice, this.graph.getOutput("L.range")!);
        const intensity = await read(this.mDevice, this.graph.getOutput("L.intensity")!);
        const raw = await this.mDevice.renderContext.readBuffer(this.graph.getOutputResource("L.points") as Buffer);
        const copy = raw.slice();
        return {
            range,
            intensity,
            pointFloats: new Float32Array(copy.buffer, copy.byteOffset, copy.byteLength / 4),
            pointWords: new Uint32Array(copy.buffer, copy.byteOffset, copy.byteLength / 4),
        };
    }

    dispose(): void {
        this.pass.dispose(this.mDevice.renderContext);
    }
}

async function renderSweep(device: Device, scene: Scene, properties: Record<string, unknown>): Promise<Sweep> {
    const fixture = new LidarFixture(device, scene, properties);
    try {
        return await fixture.render();
    } finally {
        fixture.dispose();
    }
}

function sameSweep(a: Sweep, b: Sweep): boolean {
    return bitwiseEqual(a.range, b.range) && bitwiseEqual(a.intensity, b.intensity) && bitwiseEqual(a.pointFloats, b.pointFloats);
}

/** Range image as an 8-bit grey PNG (near = bright, no return = black). */
async function saveRangeImage(name: string, sweep: Sweep, settings: LidarScanSettings): Promise<void> {
    const pixels = new Uint8Array(settings.columns * settings.channels * 4);
    sweep.range.forEach((range, index) => {
        const grey = range > 0 ? Math.round(255 * (1 - Math.min(range / settings.maxRange, 1)) ** 2) : 0;
        pixels.set([grey, grey, grey, 255], index * 4);
    });
    await saveArtifact(name, pixels, settings.columns, settings.channels, false);
}

/** Compares the range image with the analytic sweep: returns mismatches and the worst relative range error. */
function compareRanges(
    sweep: Sweep,
    expected: AnalyticSweep,
): { mismatches: number; maxRelative: number; returns: number; ambiguous: number } {
    let mismatches = 0;
    let maxRelative = 0;
    let returns = 0;
    let ambiguous = 0;
    expected.hits.forEach((hit, beam) => {
        if (hit.ambiguous) {
            ambiguous++;
            return;
        }
        const reference = expected.range[beam]!;
        const measured = sweep.range[beam]!;
        if (reference === 0) {
            if (measured !== 0) mismatches++;
            return;
        }
        returns++;
        const relative = Math.abs(measured - reference) / reference;
        maxRelative = Math.max(maxRelative, relative);
        if (!(relative <= kRelativeRangeTolerance)) mismatches++;
    });
    return { mismatches, maxRelative, returns, ambiguous };
}

// ------------------------------------------------------------------------------------------------- tests

gpuTest("LidarScan.analyticRanges", async ({ device }) => {
    const scene = yardScene(device);
    placeCamera(scene);
    const settings = settingsOf(kBaseProperties);
    const expected = analyticSweep(settings, cameraFrame());
    const sweep = await renderSweep(device, scene, kBaseProperties);
    await saveRangeImage("lidar-scan-range", sweep, settings);

    const ranges = compareRanges(sweep, expected);
    let cosineErrors = 0;
    let layoutErrors = 0;
    let maxPositionError = 0;
    expected.hits.forEach((hit, beam) => {
        if (hit.ambiguous) return;
        const ring = Math.floor(beam / settings.columns);
        const column = beam % settings.columns;
        const words = sweep.pointWords.subarray(beam * kWordsPerPoint, (beam + 1) * kWordsPerPoint);
        const floats = sweep.pointFloats.subarray(beam * kWordsPerPoint, (beam + 1) * kWordsPerPoint);
        const returned = expected.range[beam]! > 0;
        if (Math.abs(sweep.intensity[beam]! - expected.cosine[beam]!) > kCosineTolerance) cosineErrors++;
        if (words[4] !== ring || words[5] !== column || words[6] !== (returned ? 1 : 0) || words[7] !== 0) layoutErrors++;
        if (floats[3] !== sweep.intensity[beam]) layoutErrors++;
        // Sensor frame: the point is the beam direction times the measured range.
        const direction = expected.sensorDirections[beam]!;
        for (let axis = 0; axis < 3; axis++) {
            const error = Math.abs(floats[axis]! - direction[axis]! * sweep.range[beam]!);
            maxPositionError = Math.max(maxPositionError, error / Math.max(sweep.range[beam]!, 1));
        }
    });
    log(
        `LidarScan analytic: ${ranges.returns} returns, ${ranges.ambiguous} edge beams skipped, range mismatches ${ranges.mismatches}, ` +
            `max relative error ${ranges.maxRelative.toExponential(2)}, cosine errors ${cosineErrors}, layout errors ${layoutErrors}, ` +
            `max point error ${maxPositionError.toExponential(2)}`,
    );
    expectEq(ranges.returns > 2000 && ranges.ambiguous < 40, true, "most beams return and few graze an edge");
    expectEq(ranges.mismatches, 0, "range image = analytic ray-rectangle distances");
    expectEq(cosineErrors, 0, "intensity (Cosine) = |cos incidence|");
    expectEq(layoutErrors, 0, "point records: intensity, ring, column, returned flag, reserved 0");
    expectEq(maxPositionError <= 1e-6, true, "sensor-frame points = beam direction x range");

    // World frame: the same ranges, points = sensor position + world direction x range.
    const world = await renderSweep(device, scene, { ...kBaseProperties, pointFrame: "World" });
    let worldErrors = 0;
    expected.hits.forEach((hit, beam) => {
        if (hit.ambiguous || expected.range[beam] === 0) return;
        const direction = expected.worldDirections[beam]!;
        for (let axis = 0; axis < 3; axis++) {
            const reference = kSensorPosition[axis]! + direction[axis]! * world.range[beam]!;
            if (Math.abs(world.pointFloats[beam * kWordsPerPoint + axis]! - reference) > 1e-5 * Math.max(world.range[beam]!, 1))
                worldErrors++;
        }
    });
    expectEq(bitwiseEqual(world.range, sweep.range), true, "point frame does not change the range image");
    expectEq(worldErrors, 0, "world-frame points = sensor position + world direction x range");
});

gpuTest("LidarScan.albedoIntensity", async ({ device }) => {
    const scene = yardScene(device);
    placeCamera(scene);
    const settings = settingsOf(kBaseProperties);
    const expected = analyticSweep(settings, cameraFrame());
    const cosine = await renderSweep(device, scene, kBaseProperties);
    const albedo = await renderSweep(device, scene, { ...kBaseProperties, intensityModel: "CosineAlbedo" });
    const errorsPerMaterial = [0, 0, 0];
    const returnsPerMaterial = [0, 0, 0];
    expected.hits.forEach((hit, beam) => {
        if (hit.ambiguous || !hit.rectangle || expected.range[beam] === 0) return;
        const material = hit.rectangle.material;
        const reflectance = kAlbedo[material]!.reduce((sum, channel, index) => sum + channel * kLuminance[index]!, 0);
        returnsPerMaterial[material]!++;
        if (Math.abs(albedo.intensity[beam]! - cosine.intensity[beam]! * reflectance) > 1e-5) errorsPerMaterial[material]!++;
    });
    log(`LidarScan CosineAlbedo: returns per material ${returnsPerMaterial.join("/")}, errors ${errorsPerMaterial.join("/")}`);
    expectEq(
        returnsPerMaterial.every((count) => count > 20),
        true,
        "every material is hit",
    );
    expectEq(errorsPerMaterial, [0, 0, 0], "CosineAlbedo = |cos| x luminance(diffuse albedo)");
    expectEq(bitwiseEqual(albedo.range, cosine.range), true, "the intensity model does not change ranges");
});

gpuTest("LidarScan.rangeLimits", async ({ device }) => {
    const scene = yardScene(device);
    placeCamera(scene);
    for (const limits of [
        { minRange: 0.1, maxRange: 10 },
        { minRange: 5, maxRange: 60 },
    ]) {
        const properties = { ...kBaseProperties, ...limits };
        const expected = analyticSweep(settingsOf(properties), cameraFrame());
        const sweep = await renderSweep(device, scene, properties);
        const result = compareRanges(sweep, expected);
        let outside = 0;
        sweep.range.forEach((range) => {
            if (range !== 0 && (range < limits.minRange || range > limits.maxRange)) outside++;
        });
        log(`LidarScan range limits [${limits.minRange}, ${limits.maxRange}]: ${result.returns} returns, mismatches ${result.mismatches}`);
        expectEq(result.mismatches, 0, `returns exactly where the analytic hit is in [${limits.minRange}, ${limits.maxRange}]`);
        expectEq(outside, 0, "no return outside the range limits");
    }
});

gpuTest("LidarScan.dropout", async ({ device }) => {
    const scene = yardScene(device);
    placeCamera(scene);
    const dropoutProbability = 0.25;
    const properties = { ...kBaseProperties, dropoutProbability, seed: 11 };
    const settings = settingsOf(properties);
    const expected = analyticSweep(settings, cameraFrame());
    const full = await renderSweep(device, scene, kBaseProperties);
    const sweep = await renderSweep(device, scene, properties);
    let hits = 0;
    let droppedHits = 0;
    let wrongBeams = 0;
    let changedSurvivors = 0;
    expected.hits.forEach((hit, beam) => {
        if (hit.ambiguous || expected.range[beam] === 0) return;
        hits++;
        const isDropped = dropped(settings, beam);
        if (isDropped) droppedHits++;
        if ((sweep.range[beam] === 0) !== isDropped) wrongBeams++;
        if (!isDropped && sweep.range[beam] !== full.range[beam]) changedSurvivors++;
    });
    // Binomial: dropped hits ~ B(hits, p); 5 standard deviations.
    const bound = kSigmaBound * Math.sqrt(hits * dropoutProbability * (1 - dropoutProbability));
    log(
        `LidarScan dropout p=${dropoutProbability}: ${droppedHits}/${hits} hits dropped (expected ${(hits * dropoutProbability).toFixed(1)} +- ${bound.toFixed(1)}), wrong beams ${wrongBeams}`,
    );
    expectEq(wrongBeams, 0, "exactly the seeded beams are dropped");
    expectEq(Math.abs(droppedHits - hits * dropoutProbability) <= bound, true, "dropped share within the binomial bound");
    expectEq(changedSurvivors, 0, "surviving beams keep their exact range");
    const all = await renderSweep(device, scene, { ...kBaseProperties, dropoutProbability: 1 });
    expectEq(
        all.range.every((range) => range === 0),
        true,
        "dropout 1 removes every return",
    );
});

gpuTest("LidarScan.rangeNoise", async ({ device }) => {
    const scene = yardScene(device);
    placeCamera(scene);
    const sigma = 0.05;
    const properties = { ...kBaseProperties, rangeNoiseSigma: sigma, seed: 5 };
    const settings = settingsOf(properties);
    const sweepSeed = lidarSweepSeed(settings.seed, settings.sweepIndex);
    const expected = analyticSweep(settings, cameraFrame());
    const sweep = await renderSweep(device, scene, properties);
    let count = 0;
    let sum = 0;
    let sumSquares = 0;
    let parityErrors = 0;
    expected.hits.forEach((hit, beam) => {
        if (hit.ambiguous || expected.range[beam] === 0) return;
        const reference = expected.range[beam]!;
        const residual = sweep.range[beam]! - reference;
        const expectedResidual = sigma * standardNormal(sweepSeed, beam);
        if (Math.abs(residual - expectedResidual) > kRelativeRangeTolerance * reference + kNoiseParityTolerance * sigma) parityErrors++;
        count++;
        sum += residual;
        sumSquares += residual * residual;
    });
    const mean = sum / count;
    const deviation = Math.sqrt(sumSquares / count - mean * mean);
    // Standard errors of a normal sample's mean (sigma / sqrt(n)) and standard deviation (sigma / sqrt(2n)).
    const meanBound = (kSigmaBound * sigma) / Math.sqrt(count);
    const deviationBound = (kSigmaBound * sigma) / Math.sqrt(2 * count);
    log(
        `LidarScan noise sigma=${sigma}: n=${count}, mean ${mean.toExponential(2)} (bound ${meanBound.toExponential(2)}), ` +
            `std ${deviation.toFixed(5)} (bound +-${deviationBound.toExponential(2)}), parity errors ${parityErrors}`,
    );
    expectEq(parityErrors, 0, "each beam's noise = sigma x Box-Muller(seeded uniforms)");
    expectEq(Math.abs(mean) <= meanBound, true, "residual mean within the statistical bound");
    expectEq(Math.abs(deviation - sigma) <= deviationBound, true, "residual standard deviation within the statistical bound");

    const changedShare = async (overrides: Record<string, unknown>): Promise<number> => {
        const other = await renderSweep(device, scene, { ...properties, ...overrides });
        let returns = 0;
        let changed = 0;
        sweep.range.forEach((range, beam) => {
            if (range === 0) return;
            returns++;
            if (other.range[beam] !== range) changed++;
        });
        return changed / returns;
    };
    const seedShare = await changedShare({ seed: 6 });
    const sweepShare = await changedShare({ sweepIndex: 1 });
    log(`LidarScan noise: share of returns changed by seed 5 -> 6 ${seedShare.toFixed(4)}, by sweepIndex 0 -> 1 ${sweepShare.toFixed(4)}`);
    expectEq(seedShare > 0.99 && sweepShare > 0.99, true, "a new seed or sweep index draws a new noise pattern");
});

gpuTest("LidarScan.explicitPose", async ({ device }) => {
    const scene = yardScene(device);
    // Somewhere else entirely: the explicit pose must not follow the camera.
    placeCamera(scene, [6, 4, 6], [0, 0, 0]);
    const pose = { poseSource: "Explicit", position: [-1, 2.5, 1.5], forward: [0.3, -0.4, -1], up: [0, 1, 0] };
    const properties = { ...kBaseProperties, ...pose };
    const settings = settingsOf(properties);
    const frame = sensorFrame(settings.position, settings.forward, settings.up);
    const expected = analyticSweep(settings, frame);
    const fixture = new LidarFixture(device, scene, properties);
    try {
        const sweep = await fixture.render();
        const result = compareRanges(sweep, expected);
        placeCamera(scene);
        const afterCameraMove = await fixture.render();
        log(
            `LidarScan explicit pose: ${result.returns} returns, mismatches ${result.mismatches}, max relative error ${result.maxRelative.toExponential(2)}`,
        );
        expectEq(result.returns > 1000 && result.mismatches === 0, true, "range image = analytic sweep from the explicit pose");
        expectEq(sameSweep(sweep, afterCameraMove), true, "moving the camera does not move an explicit sensor");
    } finally {
        fixture.dispose();
    }
});

gpuTest("LidarScan.elevationTable", async ({ device }) => {
    const scene = yardScene(device);
    placeCamera(scene);
    // Interleaved rings, as real sensors list them; 5 x 64 output, not the 64 x 64 frame.
    const properties = { ...kBaseProperties, channels: 5, columns: 64, elevationMode: "Table", elevationTable: [-2, -15, 3, -30, -7.5] };
    const settings = settingsOf(properties);
    const expected = analyticSweep(settings, cameraFrame());
    const fixture = new LidarFixture(device, scene, properties);
    try {
        const sweep = await fixture.render();
        const range = fixture.graph.getOutput("L.range")!;
        expectEq([range.width, range.height], [64, 5], "range image is columns x channels");
        const result = compareRanges(sweep, expected);
        log(`LidarScan elevation table: ${result.returns} returns, mismatches ${result.mismatches}`);
        expectEq(result.mismatches === 0 && result.returns > 150, true, "rows follow the elevation table");

        // A new pattern resizes the outputs on the next execute.
        fixture.pass.setProperties(new Properties({ elevationMode: "Uniform", channels: 8, columns: 128 }));
        const resized = await fixture.render();
        const resizedRange = fixture.graph.getOutput("L.range")!;
        expectEq(
            [resizedRange.width, resizedRange.height, resized.pointWords.length],
            [128, 8, 128 * 8 * kWordsPerPoint],
            "outputs follow the new pattern",
        );
        const resizedResult = compareRanges(resized, analyticSweep(fixture.pass.settings, cameraFrame()));
        expectEq(resizedResult.mismatches, 0, "resized sweep = analytic sweep");
    } finally {
        fixture.dispose();
    }
});

gpuTest("LidarScan.freshGraphRepeat", async ({ device }) => {
    const scene = yardScene(device);
    placeCamera(scene);
    const properties = { ...kBaseProperties, dropoutProbability: 0.1, rangeNoiseSigma: 0.02, seed: 3, intensityModel: "CosineAlbedo" };
    const first = await renderSweep(device, scene, properties);
    const second = await renderSweep(device, scene, properties);
    const fixture = new LidarFixture(device, scene, properties);
    try {
        const repeated = [await fixture.render(), await fixture.render()];
        expectEq(sameSweep(first, second), true, "fresh graphs produce bit-identical sweeps");
        expectEq(sameSweep(repeated[0]!, repeated[1]!) && sameSweep(first, repeated[1]!), true, "repeated executions are bit-identical");
    } finally {
        fixture.dispose();
    }
});

gpuTest("LidarScan.coldVsConsecutive", async ({ device }) => {
    const scene = yardScene(device);
    const properties = { ...kBaseProperties, dropoutProbability: 0.1, rangeNoiseSigma: 0.02, seed: 9 };
    const graph = (): RenderGraph => {
        const g = new RenderGraph(device, `LidarScanCold${++graphCount}`);
        g.onResize(32, 32);
        g.addPass(new LidarScan(device, new Properties(properties as never)), "L");
        for (const output of ["L.range", "L.intensity"]) g.markOutput(output);
        g.setScene(scene);
        return g;
    };
    const results = await coldVsConsecutive(
        device,
        scene,
        graph,
        ["L.range", "L.intensity"],
        ["camera-reset", "prime", "explicit", "none"],
    );
    for (const result of results)
        log(`LidarScan cold vs consecutive [${result.method}]: X frames bitwise equal ${result.equalFrames}/${result.frames}`);
    // Stateless: even without a cut the consecutive shot equals the cold one.
    for (const result of results) expectEq(result.equalFrames, result.frames, `cold = consecutive (${result.method})`);
    placeCamera(scene);
});

gpuTest("LidarScan.invalidPropertiesAtomic", async ({ device }) => {
    const scene = yardScene(device);
    placeCamera(scene);
    const fixture = new LidarFixture(device, scene, { ...kBaseProperties, rangeNoiseSigma: 0.02, seed: 4 });
    try {
        const before = await fixture.render();
        const properties = JSON.stringify(fixture.pass.getProperties().toJSON());
        let rejected = 0;
        for (const update of [
            { channels: 32, dropoutProbability: 2 },
            { columns: 128, minRange: 70 },
            { seed: 1, elevationMode: "Table", elevationTable: [0] },
            { rangeNoiseSigma: 0.5, pointFrame: "Camera" },
        ]) {
            try {
                fixture.pass.setProperties(new Properties(update as never));
            } catch {
                rejected++;
            }
        }
        const after = await fixture.render();
        expectEq(rejected, 4, "every invalid update throws");
        expectEq(JSON.stringify(fixture.pass.getProperties().toJSON()), properties, "properties unchanged");
        expectEq(sameSweep(before, after), true, "output unchanged, bit for bit");
    } finally {
        fixture.dispose();
    }
});
