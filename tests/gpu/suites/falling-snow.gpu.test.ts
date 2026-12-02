/**
 * FallingSnow GPU tests on the stylize test scene (floor + two boxes, constant sky). Expected layers come from the CPU
 * reference in FallingSnowModel.ts (flakeSprite, spriteProfile) evaluated in float64 for the same settings and camera;
 * the GPU evaluates the same closed form in float32 and sums 16.16 fixed-point weights. Stated bounds:
 *  - per-pixel coverage within 2e-4 of the CPU sum (float32 positions move a sprite by ~1e-5 px; rounding 1.5e-5 per flake);
 *  - sprite centroid within 0.1 px of the projected flake position (still or defocused) or of the streak midpoint (motion blur);
 *  - field shift between two times within 0.1 px of the analytic wind + gust displacement, measured on the GPU layer alone;
 *  - full-frame depth-tested layers: at most 0.5% of the lit pixels off (pixels whose flake depth ties the scene depth).
 * Determinism: the layer has no history, so a time rendered directly, after other times, on fresh graphs or after
 * other shots gives the same bits.
 */
import { Properties, type Device, type RenderGraph, type Scene } from "@web-falcor/falcor";
import {
    FallingSnow,
    PropertyReader,
    flakeCount,
    flakeSprite,
    flakeState,
    kDefaultFallingSnow,
    kFixedPointScale,
    kNoFlakeDepth,
    readFallingSnowSettings,
    snowBasis,
    spriteProfile,
    type FallingSnowSettings,
    type FlakeSprite,
    type SnowView,
    type Vector3,
} from "@web-falcor/render-passes";
import { gpuTest, expectEq } from "../harness/registry.js";
import { buildGraph, coldVsConsecutive, kPoseA, setPose, warmUp, type Pose } from "./fx-helpers.js";
import { bitwiseEqual, camInfo, kBoxA, kBoxB, kSize, log, makeScene, read, type PassDecl } from "./stylize-helpers.js";

const kSky: Vector3 = [0.3, 0.35, 0.45];
const kPixelCount = kSize * kSize;
const kCoverageTolerance = 2e-4;
const kCentroidTolerance = 0.1;
// Smallest sprite radius whose pixel-sampled centroid is a reliable estimate of its centre.
const kCentroidMinimumRadius = 2;
// Share of lit pixels allowed off the full-frame CPU reference (depth ties between a flake and the scene surface).
const kOffShare = 0.005;
const kLayerOutputs = ["S.color", "S.depth"];

/**
 * Large flakes in a 6 m volume (432 flakes, about 50 on screen), so a good share of the sprites is isolated and a few
 * pixels wide (flakeSize 0.12 m gives a 2-5 px radius at 1.5-3 m); shutter 0 draws still discs.
 */
const kSparse: Readonly<Record<string, unknown>> = {
    seed: 5,
    density: 2,
    volumeSize: 6,
    fallSpeed: 0.7,
    wind: [0.7, 0, -0.3],
    gust: [0.5, 0, 0.2],
    gustFrequency: 0.3,
    flutterAmplitude: 0.1,
    flutterFrequency: 0.6,
    flakeSize: 0.12,
    sizeVariation: 0.5,
    opacity: 0.7,
    colour: [0.9, 0.95, 1],
    brightness: 1.5,
    shutter: 0,
    maxSpriteRadius: 8,
    surfaceFade: 0,
    time: 3.3,
};

/** Reads `properties` on top of the defaults, as the pass does. */
function settingsOf(properties: Readonly<Record<string, unknown>>): FallingSnowSettings {
    const reader = new PropertyReader("FallingSnow", new Properties(properties as never));
    const settings = readFallingSnowSettings(reader, kDefaultFallingSnow);
    reader.rejectUnknown();
    return settings;
}

/** The scene camera as the pass binds it. */
function viewOf(scene: Scene): SnowView {
    const camera = camInfo(scene);
    return {
        cameraPosition: camera.pos,
        cameraForward: camera.fwd,
        viewProjectionRows: camera.viewProjRows,
        width: kSize,
        height: kSize,
        focalPixels: (0.5 * kSize) / Math.tan(0.5 * camera.fovY),
    };
}

/** Every drawn sprite of `settings` with its flake index. */
function spritesOf(settings: FallingSnowSettings, view: SnowView): Map<number, FlakeSprite> {
    const basis = snowBasis(settings);
    const sprites = new Map<number, FlakeSprite>();
    for (let index = 0; index < flakeCount(settings); index++) {
        const sprite = flakeSprite(settings, basis, view, index);
        if (sprite) sprites.set(index, sprite);
    }
    return sprites;
}

/** Pixel bounds [x0, x1] x [y0, y1] that the kernel visits for a sprite (before clipping to the frame). */
interface PixelBounds {
    readonly x0: number;
    readonly y0: number;
    readonly x1: number;
    readonly y1: number;
}

function boundsOf(sprite: FlakeSprite): PixelBounds {
    return {
        x0: Math.floor(Math.min(sprite.head[0], sprite.tail[0]) - sprite.radius),
        y0: Math.floor(Math.min(sprite.head[1], sprite.tail[1]) - sprite.radius),
        x1: Math.floor(Math.max(sprite.head[0], sprite.tail[0]) + sprite.radius),
        y1: Math.floor(Math.max(sprite.head[1], sprite.tail[1]) + sprite.radius),
    };
}

/** Flakes whose sprite lies inside the frame and shares no pixel (plus a one-pixel gap) with any other sprite. */
function isolatedFlakes(sprites: Map<number, FlakeSprite>): number[] {
    const bounds = new Map([...sprites].map(([index, sprite]) => [index, boundsOf(sprite)] as const));
    const isolated: number[] = [];
    for (const [index, own] of bounds) {
        if (own.x0 < 0 || own.y0 < 0 || own.x1 >= kSize || own.y1 >= kSize) continue;
        let alone = true;
        for (const [other, box] of bounds) {
            if (other === index) continue;
            if (box.x0 <= own.x1 + 1 && box.x1 >= own.x0 - 1 && box.y0 <= own.y1 + 1 && box.y1 >= own.y0 - 1) alone = false;
        }
        if (alone) isolated.push(index);
    }
    return isolated;
}

/** Weight and depth of a sprite at pixel (x, y) before the depth test, as the kernel computes them. */
function spriteSample(sprite: FlakeSprite, x: number, y: number): { weight: number; depth: number } {
    const segment = [sprite.tail[0] - sprite.head[0], sprite.tail[1] - sprite.head[1]];
    const lengthSquared = segment[0]! * segment[0]! + segment[1]! * segment[1]!;
    const offset = [x + 0.5 - sprite.head[0], y + 0.5 - sprite.head[1]];
    const along = lengthSquared > 0 ? Math.min(Math.max((offset[0]! * segment[0]! + offset[1]! * segment[1]!) / lengthSquared, 0), 1) : 0;
    const distance = Math.hypot(offset[0]! - segment[0]! * along, offset[1]! - segment[1]! * along);
    return {
        weight: sprite.peakWeight * spriteProfile(distance / sprite.radius),
        depth: sprite.headDepth + (sprite.tailDepth - sprite.headDepth) * along,
    };
}

/** View depth of the scene at every pixel (kNoFlakeDepth on the sky), from G.posW. */
function sceneDepths(view: SnowView, posW: Float32Array): Float64Array {
    const depths = new Float64Array(kPixelCount);
    for (let pixel = 0; pixel < kPixelCount; pixel++) {
        if (posW[pixel * 4 + 3] === 0) {
            depths[pixel] = kNoFlakeDepth;
            continue;
        }
        let depth = 0;
        for (let axis = 0; axis < 3; axis++) depth += (posW[pixel * 4 + axis]! - view.cameraPosition[axis]!) * view.cameraForward[axis]!;
        depths[pixel] = depth;
    }
    return depths;
}

/** CPU layer of the given sprites: coverage (alpha) and nearest depth per pixel, depth-tested like the kernel. */
function cpuLayer(
    sprites: Iterable<FlakeSprite>,
    settings: FallingSnowSettings,
    scene: Float64Array | null,
): { alpha: Float64Array; depth: Float64Array } {
    const coverage = new Float64Array(kPixelCount);
    const depth = new Float64Array(kPixelCount).fill(kNoFlakeDepth);
    for (const sprite of sprites) {
        const bounds = boundsOf(sprite);
        for (let y = Math.max(bounds.y0, 0); y <= Math.min(bounds.y1, kSize - 1); y++) {
            for (let x = Math.max(bounds.x0, 0); x <= Math.min(bounds.x1, kSize - 1); x++) {
                const pixel = y * kSize + x;
                const sample = spriteSample(sprite, x, y);
                const surface = scene ? scene[pixel]! : kNoFlakeDepth;
                const visibility =
                    settings.surfaceFade > 0
                        ? Math.min(Math.max((surface - sample.depth) / settings.surfaceFade, 0), 1)
                        : sample.depth < surface
                          ? 1
                          : 0;
                const fixed = Math.floor(sample.weight * visibility * kFixedPointScale + 0.5);
                if (fixed === 0) continue;
                coverage[pixel] = coverage[pixel]! + fixed / kFixedPointScale;
                depth[pixel] = Math.min(depth[pixel]!, Math.fround(sample.depth));
            }
        }
    }
    return { alpha: coverage.map((value) => Math.min(value, 1)), depth };
}

/** Coverage-weighted centroid of the layer inside a sprite's bounds. */
function centroid(color: Float32Array, sprite: FlakeSprite): [number, number] {
    const bounds = boundsOf(sprite);
    let total = 0;
    let sumX = 0;
    let sumY = 0;
    for (let y = bounds.y0; y <= bounds.y1; y++) {
        for (let x = bounds.x0; x <= bounds.x1; x++) {
            const alpha = color[(y * kSize + x) * 4 + 3]!;
            total += alpha;
            sumX += alpha * (x + 0.5);
            sumY += alpha * (y + 0.5);
        }
    }
    return [sumX / total, sumY / total];
}

/** G-buffer + FallingSnow "S" (+ DeferredLighting "L" and DepthComposite "D" when composited). */
function snowGraph(
    device: Device,
    scene: Scene,
    properties: Readonly<Record<string, unknown>>,
    connectPosW: boolean,
    composite = false,
): RenderGraph {
    const passes: PassDecl[] = [["FallingSnow", "S", { ...properties }]];
    const edges: [string, string][] = connectPosW ? [["G.posW", "S.posW"]] : [];
    const outputs = [...kLayerOutputs];
    if (composite) {
        passes.unshift(["SkyVisibility", "Sky", { brdf: "LambertGGX" }], ["DeferredLighting", "L", { brdf: "LambertGGX", shadowMode: "None" }]);
        passes.push(["DepthComposite", "D", { alphaMode: "premultiplied" }]);
        edges.push(["G.vbuffer", "Sky.vbuffer"], ["G.viewW", "Sky.viewW"], ["Sky.skyIndirect", "L.skyIndirect"], ["G.vbuffer", "L.vbuffer"], ["G.viewW", "L.viewW"], ["L.color", "D.src"], ["G.posW", "D.posW"]);
        edges.push(["S.color", "D.layer"], ["S.depth", "D.layerDepth"]);
        outputs.push("D.dst", "L.color");
    }
    return buildGraph(device, scene, passes, edges, outputs, kSize, kSize);
}

/** The layer outputs of one execution. */
interface Layer {
    readonly color: Float32Array;
    readonly depth: Float32Array;
}

async function readLayer(device: Device, graph: RenderGraph): Promise<Layer> {
    return { color: await read(device, graph.getOutput("S.color")!), depth: await read(device, graph.getOutput("S.depth")!) };
}

async function renderLayer(
    device: Device,
    scene: Scene,
    properties: Readonly<Record<string, unknown>>,
    connectPosW: boolean,
): Promise<Layer> {
    const graph = snowGraph(device, scene, properties, connectPosW);
    graph.execute(device.renderContext);
    return readLayer(device, graph);
}

function sameLayer(a: Layer, b: Layer): boolean {
    return bitwiseEqual(a.color, b.color) && bitwiseEqual(a.depth, b.depth);
}

/** Largest per-pixel alpha error against a CPU layer and the number of pixels above `tolerance`. */
function compareAlpha(color: Float32Array, expected: Float64Array, tolerance: number): { maxError: number; off: number; lit: number } {
    let maxError = 0;
    let off = 0;
    let lit = 0;
    for (let pixel = 0; pixel < kPixelCount; pixel++) {
        const gpu = color[pixel * 4 + 3]!;
        if (gpu > 0 || expected[pixel]! > 0) lit++;
        const error = Math.abs(gpu - expected[pixel]!);
        if (error > tolerance) off++;
        else maxError = Math.max(maxError, error);
    }
    return { maxError, off, lit };
}

/** Prepares the scene once per test: G-buffer warm-up and the camera at `pose`. */
async function preparedScene(device: Device, pose: Pose = kPoseA): Promise<Scene> {
    const scene = makeScene(device, kSky);
    await warmUp(device, scene);
    setPose(scene, pose);
    return scene;
}

gpuTest("FallingSnow.cpuReferencePositions", async ({ device }) => {
    const scene = await preparedScene(device);
    const view = viewOf(scene);
    for (const [name, properties] of [
        ["still", kSparse],
        ["streak", { ...kSparse, shutter: 0.04, wind: [1.5, 0, 0] }],
        ["defocus", { ...kSparse, defocusBlur: 2.5, focusDistance: 2.5 }],
    ] as const) {
        const settings = settingsOf(properties);
        const sprites = spritesOf(settings, view);
        const layer = await renderLayer(device, scene, properties, false);
        const reference = cpuLayer(sprites.values(), settings, null);
        const coverage = compareAlpha(layer.color, reference.alpha, kCoverageTolerance);
        let centroidError = 0;
        let measured = 0;
        let depthError = 0;
        for (const index of isolatedFlakes(sprites)) {
            const sprite = sprites.get(index)!;
            if (sprite.radius < kCentroidMinimumRadius) continue;
            measured++;
            const [x, y] = centroid(layer.color, sprite);
            const expected = [(sprite.head[0] + sprite.tail[0]) / 2, (sprite.head[1] + sprite.tail[1]) / 2];
            centroidError = Math.max(centroidError, Math.hypot(x - expected[0]!, y - expected[1]!));
            const headPixel = Math.floor(sprite.head[1]) * kSize + Math.floor(sprite.head[0]);
            const gpuDepth = layer.depth[headPixel * 4]!;
            depthError = Math.max(depthError, Math.abs(gpuDepth - reference.depth[headPixel]!) / reference.depth[headPixel]!);
        }
        log(
            `FallingSnow CPU reference ${name}: ${sprites.size} sprites, ${measured} isolated measured, max centroid error ${centroidError.toFixed(4)} px, ` +
                `coverage max error ${coverage.maxError.toExponential(2)} (off ${coverage.off} of ${coverage.lit} lit px), max rel depth error ${depthError.toExponential(2)}`,
        );
        // Defocused sprites are larger, so fewer of them are isolated.
        expectEq(measured >= (name === "defocus" ? 3 : 6), true, `${name}: enough isolated sprites to measure`);
        expectEq(coverage.off, 0, `${name}: every pixel's coverage within ${kCoverageTolerance} of the CPU reference`);
        expectEq(centroidError <= kCentroidTolerance, true, `${name}: sprite centroids within ${kCentroidTolerance} px`);
        expectEq(depthError <= 1e-4, true, `${name}: layer depth = flake view depth`);
    }
});

gpuTest("FallingSnow.windShiftsFieldByAnalyticAmount", async ({ device }) => {
    const scene = await preparedScene(device);
    const view = viewOf(scene);
    const camera = camInfo(scene);
    const wind: Vector3 = [1.2, 0, -0.4];
    const gust: Vector3 = [0.6, 0, 0.3];
    const gustFrequency = 0.4;
    const fallSpeed = 0.6;
    const properties = { ...kSparse, wind, gust, gustFrequency, fallSpeed, fallSpeedVariation: 0, flutterAmplitude: 0 };
    const times = [4, 4.25] as const;
    // Analytic world displacement between the two times: steady fall and wind plus the integrated gust.
    const angular = 2 * Math.PI * gustFrequency;
    const gustTravel = (Math.cos(angular * times[0]) - Math.cos(angular * times[1])) / angular;
    const shift: Vector3 = [0, 1, 2].map(
        (axis) => (wind[axis]! - (axis === 1 ? fallSpeed : 0)) * (times[1] - times[0]) + gust[axis]! * gustTravel,
    ) as Vector3;
    const layers: Layer[] = [];
    const spriteSets: Map<number, FlakeSprite>[] = [];
    for (const time of times) {
        layers.push(await renderLayer(device, scene, { ...properties, time }, false));
        spriteSets.push(spritesOf(settingsOf({ ...properties, time }), view));
    }
    const settingsBefore = settingsOf({ ...properties, time: times[0] });
    const settingsAfter = settingsOf({ ...properties, time: times[1] });
    const basis = snowBasis(settingsBefore);
    // Flakes isolated at both times; the CPU model only selects them, the shift is measured on the GPU layers alone.
    const isolatedLater = new Set(isolatedFlakes(spriteSets[1]!));
    let measured = 0;
    let maxError = 0;
    let meanShift = 0;
    for (const index of isolatedFlakes(spriteSets[0]!)) {
        const before = spriteSets[0]!.get(index)!;
        const after = spriteSets[1]!.get(index);
        if (!after || !isolatedLater.has(index) || before.radius < kCentroidMinimumRadius) continue;
        // A flake that wrapped around the volume between the two times jumps by a cube edge; skip it.
        const worldBefore = flakeState(settingsBefore, basis, view.cameraPosition, index).head;
        const worldAfter = flakeState(settingsAfter, basis, view.cameraPosition, index).head;
        if (Math.hypot(...add(worldAfter, add(worldBefore, shift).map((value) => -value) as Vector3)) > 1e-6) continue;
        const start = centroid(layers[0]!.color, before);
        const end = centroid(layers[1]!.color, after);
        const depth = layers[0]!.depth[(Math.floor(start[1]) * kSize + Math.floor(start[0])) * 4]!;
        const predicted = project(view, add(unproject(camera, start, depth), shift));
        maxError = Math.max(maxError, Math.hypot(end[0] - predicted[0], end[1] - predicted[1]));
        meanShift += Math.hypot(end[0] - start[0], end[1] - start[1]);
        measured++;
    }
    meanShift /= Math.max(measured, 1);
    log(
        `FallingSnow wind shift: ${measured} isolated flakes, mean screen shift ${meanShift.toFixed(2)} px, max error vs analytic ${maxError.toFixed(4)} px`,
    );
    expectEq(measured >= 5, true, "enough flakes to measure");
    expectEq(meanShift > 3, true, "control: the field visibly moves between the two times");
    expectEq(maxError <= kCentroidTolerance, true, `shift within ${kCentroidTolerance} px of the analytic wind + gust displacement`);
});

gpuTest("FallingSnow.depthOcclusionAndSurfaceFade", async ({ device }) => {
    const scene = await preparedScene(device);
    const view = viewOf(scene);
    const dense = { ...kSparse, density: 4, volumeSize: 7 };
    let behind = 0;
    let behindVisibleWithoutPosW = 0;
    const totalCoverage: number[] = [];
    for (const surfaceFade of [0, 0.4]) {
        const properties = { ...dense, surfaceFade };
        const settings = settingsOf(properties);
        const graph = snowGraph(device, scene, properties, true);
        graph.execute(device.renderContext);
        const layer = await readLayer(device, graph);
        const surface = sceneDepths(view, await read(device, graph.getOutput("G.posW")!));
        const sprites = spritesOf(settings, view);
        const reference = cpuLayer(sprites.values(), settings, surface);
        const coverage = compareAlpha(layer.color, reference.alpha, kCoverageTolerance);
        let throughSurface = 0;
        let coverageSum = 0;
        for (let pixel = 0; pixel < kPixelCount; pixel++) {
            coverageSum += layer.color[pixel * 4 + 3]!;
            if (layer.color[pixel * 4 + 3]! > 0 && layer.depth[pixel * 4]! >= surface[pixel]!) throughSurface++;
        }
        log(
            `FallingSnow occlusion, surfaceFade ${surfaceFade}: ${sprites.size} sprites, off ${coverage.off} of ${coverage.lit} lit px, ` +
                `max error of the rest ${coverage.maxError.toExponential(2)}, flake px at or behind the surface ${throughSurface}`,
        );
        expectEq(coverage.lit > 800, true, `surfaceFade ${surfaceFade}: enough snow on screen`);
        expectEq(
            coverage.off <= Math.ceil(kOffShare * coverage.lit),
            true,
            `surfaceFade ${surfaceFade}: layer matches the depth-tested CPU layer`,
        );
        expectEq(throughSurface, 0, `surfaceFade ${surfaceFade}: no flake pixel at or behind the scene surface`);
        if (surfaceFade === 0) {
            // Control: flakes whose centre lies behind the floor or a box are drawn when no scene depth is connected.
            const unoccluded = await renderLayer(device, scene, properties, false);
            for (const sprite of sprites.values()) {
                const x = Math.floor(sprite.head[0]);
                const y = Math.floor(sprite.head[1]);
                if (x < 0 || y < 0 || x >= kSize || y >= kSize || sprite.headDepth <= surface[y * kSize + x]! + 0.05) continue;
                behind++;
                if (unoccluded.color[(y * kSize + x) * 4 + 3]! > 0) behindVisibleWithoutPosW++;
            }
        }
        totalCoverage.push(coverageSum);
    }
    log(
        `FallingSnow occlusion control: flakes behind the scene ${behind} (drawn without posW ${behindVisibleWithoutPosW}); ` +
            `total coverage hard ${totalCoverage[0]!.toFixed(2)}, soft fade ${totalCoverage[1]!.toFixed(2)}`,
    );
    expectEq(totalCoverage[1]! < totalCoverage[0]!, true, "control: the soft fade removes coverage near surfaces");
    expectEq(behind > 20 && behindVisibleWithoutPosW === behind, true, "control: hidden flakes exist and are drawn without scene depth");
});

gpuTest("FallingSnow.zeroDensityOrOpacityIsIdentity", async ({ device }) => {
    const scene = await preparedScene(device);
    const results: string[] = [];
    let identical = true;
    const cases: [string, Record<string, unknown>][] = [
        ["density 0", { ...kSparse, density: 0 }],
        ["opacity 0", { ...kSparse, opacity: 0 }],
        ["density 0, other settings default", { density: 0 }],
    ];
    for (const [name, properties] of cases) {
        const graph = snowGraph(device, scene, properties, true, true);
        graph.execute(device.renderContext);
        const composite = await read(device, graph.getOutput("D.dst")!);
        const lit = await read(device, graph.getOutput("L.color")!);
        const layer = await readLayer(device, graph);
        const empty = layer.color.every((value) => value === 0);
        const noDepth = layer.depth.every((value, index) => index % 4 !== 0 || value === Math.fround(kNoFlakeDepth));
        const same = bitwiseEqual(composite, lit);
        identical &&= empty && noDepth && same;
        results.push(`${name}: empty ${empty}, no depth ${noDepth}, composite = src ${same}`);
    }
    log(`FallingSnow identity: ${results.join("; ")}`);
    expectEq(identical, true, "density 0 or opacity 0: empty layer, DepthComposite output = scene colour bit for bit");
});

gpuTest("FallingSnow.timeEvaluationIsHistoryFree", async ({ device }) => {
    const scene = await preparedScene(device);
    const time = 7.5;
    let allEqual = true;
    const lines: string[] = [];
    for (const skyOcclusion of ["None", "RayTraced"]) {
        const properties = { ...kSparse, density: 1, skyOcclusion, surfaceFade: 0.2, shutter: 0.04, time };
        const direct = async (): Promise<Layer> => renderLayer(device, scene, properties, true);
        const directBefore = await direct();
        // One graph renders t - 2, t - 1 and then t through setTime, like a clip played forwards.
        const graph = snowGraph(device, scene, { ...properties, time: time - 2 }, true);
        const pass = graph.getPass("S") as FallingSnow;
        for (const earlier of [time - 2, time - 1]) {
            pass.setTime(earlier);
            graph.execute(device.renderContext);
        }
        pass.setTime(time);
        graph.execute(device.renderContext);
        const sequenced = await readLayer(device, graph);
        const directAfter = await direct();
        // Equal to either direct render (see coldVsConsecutive on drivers that re-optimise a pipeline after creation).
        const equal = sameLayer(sequenced, directBefore) || sameLayer(sequenced, directAfter);
        const moved = !bitwiseEqual(sequenced.color, (await renderLayer(device, scene, { ...properties, time: time - 1 }, true)).color);
        allEqual &&= equal && moved;
        lines.push(`${skyOcclusion}: t after t-2, t-1 = t direct ${equal}; t-1 differs ${moved}`);
    }
    log(`FallingSnow history-free time: ${lines.join("; ")}`);
    expectEq(allEqual, true, "time t evaluates to the same bits with or without earlier frames, and other times differ");
});

gpuTest("FallingSnow.freshGraphsRepeatBitwise", async ({ device }) => {
    const scene = await preparedScene(device);
    const properties = { ...kSparse, density: 1.5, shutter: 0.03, defocusBlur: 3, focusDistance: 3, surfaceFade: 0.2 };
    const first = await renderLayer(device, scene, properties, true);
    const second = await renderLayer(device, scene, properties, true);
    const otherSeed = await renderLayer(device, scene, { ...properties, seed: 6 }, true);
    const lit = first.color.filter((_, index) => index % 4 === 3 && first.color[index]! > 0).length;
    log(
        `FallingSnow fresh graphs: bitwise equal ${sameLayer(first, second)}; lit px ${lit}; other seed differs ${!sameLayer(first, otherSeed)}`,
    );
    expectEq(lit > 500, true, "control: the layer shows snow");
    expectEq(sameLayer(first, second), true, "two fresh graphs give the same layer bit for bit");
    expectEq(sameLayer(first, otherSeed), false, "another seed gives another field");
});

gpuTest("FallingSnow.coldVsConsecutive", async ({ device }) => {
    const scene = makeScene(device, kSky);
    const properties = { ...kSparse, density: 1, shutter: 0.03, surfaceFade: 0.2 };
    const outputs = ["D.dst", ...kLayerOutputs];
    const results = await coldVsConsecutive(device, scene, () => snowGraph(device, scene, properties, true, true), outputs, [
        "camera-reset",
        "prime",
        "explicit",
        "none",
    ]);
    for (const result of results) {
        log(
            `FallingSnow cold vs consecutive [${result.method}]: X frames bitwise equal ${result.equalFrames}/${result.frames} (cold drift ${result.coldDrift})`,
        );
    }
    // The layer keeps no history, so even without a cut the consecutive shot equals the cold one.
    for (const result of results) expectEq(result.equalFrames, result.frames, `cold = consecutive (${result.method})`);
});

gpuTest("FallingSnow.invalidPropertiesRejectedAtomically", async ({ device }) => {
    const pass = new FallingSnow(device, new Properties({ density: 0.5, seed: 17, skyOcclusion: "RayTraced", time: 1.5, wind: [1, 0, 0] }));
    const before = JSON.stringify(pass.getProperties().toJSON());
    const invalidUpdates: Record<string, unknown>[] = [
        { time: -0.1 },
        { time: Number.NaN },
        { seed: -1 },
        { seed: 0.5 },
        { density: -1 },
        { density: 500, volumeSize: 20 },
        { volumeSize: 0 },
        { opacity: 1.2 },
        { colour: [1, 1] },
        { colour: [2, 1, 1] },
        { wind: "east" },
        { upAxis: [0, 0, 0] },
        { flakeSize: 0 },
        { maxSpriteRadius: 100 },
        { skyOcclusion: "Raytraced" },
        { skyOcclusion: 1 },
        { accumulation: true },
        // A valid change in the same update must not be applied either.
        { opacity: 0.3, shutter: -1 },
    ];
    for (const update of invalidUpdates) {
        expectEq(
            throws(() => pass.setProperties(new Properties(update as never))),
            true,
            `rejects ${JSON.stringify(update)}`,
        );
        expectEq(JSON.stringify(pass.getProperties().toJSON()), before, `state unchanged after ${JSON.stringify(update)}`);
    }
    expectEq(
        throws(() => pass.setTime(-1)),
        true,
        "setTime rejects negative times",
    );
    expectEq(JSON.stringify(pass.getProperties().toJSON()), before, "state unchanged after setTime(-1)");
    pass.setProperties(pass.getProperties());
    expectEq(JSON.stringify(pass.getProperties().toJSON()), before, "getProperties round-trips through setProperties");
    const defaults = new FallingSnow(device, new Properties({}));
    expectEq(JSON.stringify(defaults.settings), JSON.stringify(kDefaultFallingSnow), "an empty update keeps the defaults");
});

/** Camera below the floor plane looking along +z towards its edge (z = 6): the floor is a roof over the flakes below it. */
const kPoseUnder: Pose = { pos: [1.0, -1.0, 1.0], target: [1.0, -0.6, 9.0] };

/** An upward ray (+y) from `position` hits the test scene: the floor quad (y = 0, |x|, |z| <= 6) or a box from below its top. */
function roofed(position: Vector3): boolean {
    const under = (lower: readonly number[], upper: readonly number[]): boolean =>
        position[0] >= lower[0]! &&
        position[0] <= upper[0]! &&
        position[2] >= lower[2]! &&
        position[2] <= upper[2]! &&
        position[1] < upper[1]!;
    return under([-6, 0, -6], [6, 0, 6]) || under(kBoxA[0], kBoxA[1]) || under(kBoxB[0], kBoxB[1]);
}

gpuTest("FallingSnow.skyOcclusion", async ({ device }) => {
    const scene = await preparedScene(device, kPoseUnder);
    const view = viewOf(scene);
    const properties = { ...kSparse, volumeSize: 10, density: 1, flakeSize: 0.06 };
    const settings = settingsOf(properties);
    const sprites = spritesOf(settings, view);
    const basis = snowBasis(settings);
    const openBefore = await renderLayer(device, scene, properties, false);
    const traced = await renderLayer(device, scene, { ...properties, skyOcclusion: "RayTraced" }, false);
    const openAfter = await renderLayer(device, scene, properties, false);
    let roofedCount = 0;
    let roofedLeft = 0;
    let openCount = 0;
    let openChanged = 0;
    for (const index of isolatedFlakes(sprites)) {
        const sprite = sprites.get(index)!;
        // The roof test needs the world position; the sprite only holds screen data.
        const head = flakeState(settings, basis, view.cameraPosition, index).head;
        const bounds = boundsOf(sprite);
        let tracedSum = 0;
        let unchanged = true;
        for (let y = bounds.y0; y <= bounds.y1; y++) {
            for (let x = bounds.x0; x <= bounds.x1; x++) {
                const at = (y * kSize + x) * 4;
                tracedSum += traced.color[at + 3]!;
                for (let channel = 0; channel < 4; channel++) {
                    const value = traced.color[at + channel];
                    unchanged &&= value === openBefore.color[at + channel] || value === openAfter.color[at + channel];
                }
            }
        }
        if (roofed(head)) {
            roofedCount++;
            if (tracedSum > 0) roofedLeft++;
        } else {
            openCount++;
            if (!unchanged) openChanged++;
        }
    }
    log(
        `FallingSnow sky occlusion: isolated roofed flakes ${roofedCount} (still drawn ${roofedLeft}), open-sky flakes ${openCount} (changed vs None ${openChanged})`,
    );
    expectEq(roofedCount >= 5 && openCount >= 5, true, "both roofed and open-sky flakes on screen");
    expectEq(roofedLeft, 0, "flakes under the roof are not drawn");
    expectEq(openChanged, 0, "open-sky flakes are drawn exactly as without sky occlusion");
});

function add(a: Vector3, b: Vector3): Vector3 {
    return [a[0] + b[0], a[1] + b[1], a[2] + b[2]];
}

/** Pixel position of a world point (y down). */
function project(view: SnowView, position: Vector3): [number, number] {
    const clip = view.viewProjectionRows.map((row) => row[0]! * position[0] + row[1]! * position[1] + row[2]! * position[2] + row[3]!);
    return [((clip[0]! / clip[3]!) * 0.5 + 0.5) * kSize, ((-clip[1]! / clip[3]!) * 0.5 + 0.5) * kSize];
}

/** World point at view depth `depth` on the ray through pixel position `pixel` (square frame, aspect 1). */
function unproject(camera: ReturnType<typeof camInfo>, pixel: [number, number], depth: number): Vector3 {
    const tanHalf = Math.tan(0.5 * camera.fovY);
    const ndcX = (pixel[0] / kSize) * 2 - 1;
    const ndcY = 1 - (pixel[1] / kSize) * 2;
    const right = camera.viewRows[0]!;
    const up = camera.viewRows[1]!;
    return [0, 1, 2].map(
        (axis) => camera.pos[axis]! + depth * (camera.fwd[axis]! + ndcX * tanHalf * right[axis]! + ndcY * tanHalf * up[axis]!),
    ) as Vector3;
}

function throws(action: () => void): boolean {
    try {
        action();
        return false;
    } catch {
        return true;
    }
}
