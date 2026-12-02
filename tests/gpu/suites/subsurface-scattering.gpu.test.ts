/**
 * SubsurfaceScattering on synthetic scenes. Most tests use camera-facing planes (the camera sits at the origin looking
 * down -z), so every pixel of a plane has the same view depth and the kernel's pixel footprint follows from the CPU
 * kernel (buildSeparableKernel) and the camera alone; the lit colour is uploaded per pixel. Expectations:
 *  - an impulse spreads into the product of the binned 1D kernel weights, and the 1D and 2D responses sum to 1;
 *  - a constant region stays bit-identical, a sinusoid keeps its mean and is convolved with the binned kernel;
 *  - pixels of materials no profile selects, strength 0 and empty profiles are bit-identical to the input;
 *  - bleed across a depth gap is scaled by the depth acceptance, and vanishes past the kernel's reach;
 *  - the albedo demodulates (texture detail survives) and only the `diffuse` input scatters; a zero, tiny or NaN albedo
 *    channel is not divided by (it scatters as without the albedo input), and black texels do not darken their neighbours;
 *  - character skin is selected by material name on a lit scene; cold, consecutive and fresh graphs agree bit for bit;
 *  - invalid property updates are rejected as a whole.
 */
import { LightType, Properties, Scene, float2, float3, float4, type Device, type RenderGraph, type Texture } from "@web-falcor/falcor";
import { buildSeparableKernel, type RgbVector, type SeparableKernel, type SubsurfaceScattering } from "@web-falcor/render-passes";
import { gpuTest, expectEq } from "../harness/registry.js";
import { buildGraph, coldVsConsecutive, rgbaTexture } from "./fx-helpers.js";
import { bitwiseEqual, kSize, log, makeScene, objectClass, px, read, readAll, runGraph } from "./stylize-helpers.js";

type Point3 = [number, number, number];

/** View depth of the main plane. */
const kPlaneDepth = 3;
const kCenter = kSize / 2;
// Reach of the impulse kernel in pixels: wide enough for a dozen distinct tap positions, inside the 128 px frame.
const kImpulseReachPixels = 20;
const kImpulseSampleCount = 15;
// Taps snap to pixels with floor(offset + 0.5); the CPU expectation is only unambiguous when no tap lies this close
// to a rounding boundary (the GPU evaluates the offset in float32).
const kSnapMargin = 0.01;
// Float32 sums over a few dozen taps of values below ~4.
const kTolerance = 2e-6;
// Depth gaps are measured from rasterised float32 positions: the acceptance carries ~1e-6 relative error.
const kGapTolerance = 1e-5;

/** Horizontal extent of a camera-facing plane: the whole frame, or the half left or right of the centre column line. */
enum PlaneSide {
    Full,
    Left,
    Right,
}

interface Plane {
    readonly depth: number;
    readonly side: PlaneSide;
    readonly material: string;
}

/** A scene of camera-facing planes (one material each) seen from the origin along -z. */
function planeScene(device: Device, planes: readonly Plane[]): Scene {
    // Half extents larger than the frustum at every depth used here, so planes cover the frame edges.
    const extent = 50;
    const meshes = planes.map((plane, materialID) => {
        const x0 = plane.side === PlaneSide.Right ? 0 : -extent;
        const x1 = plane.side === PlaneSide.Left ? 0 : extent;
        const z = -plane.depth;
        const corners: Point3[] = [
            [x0, -extent, z],
            [x1, -extent, z],
            [x1, extent, z],
            [x0, extent, z],
        ];
        const texCoords = [new float2(0, 0), new float2(1, 0), new float2(1, 1), new float2(0, 1)];
        return {
            vertices: corners.map((corner, index) => ({
                position: new float3(...corner),
                normal: new float3(0, 0, 1),
                tangent: new float4(1, 0, 0, 1),
                texCrd: texCoords[index]!,
            })),
            indices: new Uint32Array([0, 1, 2, 0, 2, 3]),
            materialID,
        };
    });
    const materials = planes.map(() => ({ basic: { baseColor: new float4(0.8, 0.8, 0.8, 1), specular: new float4(0, 0.5, 0, 0) } }));
    const light = { type: LightType.Directional, dirW: new float3(0, 0, -1), intensity: new float3(1, 1, 1) };
    const scene = new Scene(device, meshes, materials, [light]);
    planes.forEach((plane, index) => (scene.materials[index]!.name = plane.material));
    scene.camera.setPosition(new float3(0, 0, 0));
    scene.camera.setTarget(new float3(0, 0, -1));
    scene.camera.setUpVector(new float3(0, 1, 0));
    scene.camera.setAspectRatio(1);
    return scene;
}

/** Pixels per world unit at a view depth, as the pass computes them (H / (2 tan(fovY / 2) depth)). */
function pixelsPerUnit(scene: Scene, depth: number): number {
    return kSize / (2 * Math.tan(0.5 * scene.camera.getFovY()) * depth);
}

/** A colour frame from a per-pixel function; alpha is `alpha` everywhere. */
function paint(color: (x: number, y: number) => RgbVector, alpha = 1): Float32Array {
    const data = new Float32Array(kSize * kSize * 4);
    for (let y = 0; y < kSize; y++) {
        for (let x = 0; x < kSize; x++) data.set([...color(x, y), alpha], (y * kSize + x) * 4);
    }
    return data;
}

/** Binned kernel: weight per channel of every pixel step, i.e. the sum of the taps that snap to it. */
function binnedWeights(kernel: SeparableKernel, pixelsPerWorldUnit: number): Map<number, RgbVector> {
    const bins = new Map<number, RgbVector>();
    kernel.offsets.forEach((offset, tap) => {
        const step = Math.floor(offset * pixelsPerWorldUnit + 0.5);
        const [red, green, blue] = kernel.weights[tap]!;
        const bin = bins.get(step) ?? [0, 0, 0];
        bins.set(step, [bin[0] + red, bin[1] + green, bin[2] + blue]);
    });
    return bins;
}

/** Smallest distance of a tap's snapped position (offset in pixels + 0.5) to an integer, where floor() would flip. */
function snapMargin(kernel: SeparableKernel, pixelsPerWorldUnit: number): number {
    const distances = kernel.offsets.map((offset) => {
        const position = offset * pixelsPerWorldUnit + 0.5;
        const fraction = position - Math.floor(position);
        return Math.min(fraction, 1 - fraction);
    });
    return Math.min(...distances);
}

/**
 * Scatter distances (red, half for green, a quarter for blue) whose kernel reaches about `reachPixels` at the plane
 * depth, nudged until no tap sits near a rounding boundary.
 */
function impulseKernel(scene: Scene, reachPixels: number, sampleCount: number): { distances: RgbVector; kernel: SeparableKernel } {
    const pixels = pixelsPerUnit(scene, kPlaneDepth);
    for (let nudge = 0; nudge < 100; nudge++) {
        const red = (reachPixels + 0.037 * nudge) / (16 * pixels);
        const distances: RgbVector = [red, 0.5 * red, 0.25 * red];
        const kernel = buildSeparableKernel(distances, sampleCount);
        if (snapMargin(kernel, pixels) >= kSnapMargin) return { distances, kernel };
    }
    throw new Error("no kernel scale keeps the taps away from rounding boundaries");
}

/** SubsurfaceScattering "S" after GBufferRaster "G" on a scene, with uploaded colour inputs. */
class ScatterFixture {
    readonly graph: RenderGraph;
    private readonly mInputs: Texture[] = [];

    constructor(
        private readonly mDevice: Device,
        scene: Scene,
        properties: Record<string, unknown>,
        inputs: { color: Float32Array; diffuse?: Float32Array; albedo?: Float32Array },
    ) {
        const textures: Record<string, Texture> = {};
        for (const [name, data] of Object.entries(inputs)) {
            if (!data) continue;
            const texture = rgbaTexture(mDevice, kSize, kSize, data);
            this.mInputs.push(texture);
            textures[`S.${name}`] = texture;
        }
        this.graph = buildGraph(
            mDevice,
            scene,
            [["SubsurfaceScattering", "S", properties]],
            [
                ["G.vbuffer", "S.vbuffer"],
                ["G.posW", "S.posW"],
            ],
            ["S.dst"],
            kSize,
            kSize,
            textures,
        );
    }

    get pass(): SubsurfaceScattering {
        return this.graph.getPass("S") as SubsurfaceScattering;
    }

    async render(): Promise<Float32Array> {
        this.graph.execute(this.mDevice.renderContext);
        return read(this.mDevice, this.graph.getOutput("S.dst")!);
    }
}

function skinProfile(distances: RgbVector, material = "skin"): Record<string, unknown> {
    return { profiles: [{ material, match: "NameContains", scatterDistance: distances }] };
}

/** Pixels whose rgba differ bitwise between two frames, restricted to `where` (x, y). */
function changedPixels(a: Float32Array, b: Float32Array, where: (x: number, y: number) => boolean = () => true): number {
    const wordsA = new Uint32Array(a.buffer, a.byteOffset, a.length);
    const wordsB = new Uint32Array(b.buffer, b.byteOffset, b.length);
    let changed = 0;
    for (let y = 0; y < kSize; y++) {
        for (let x = 0; x < kSize; x++) {
            if (!where(x, y)) continue;
            const base = (y * kSize + x) * 4;
            if ([0, 1, 2, 3].some((channel) => wordsA[base + channel] !== wordsB[base + channel])) changed++;
        }
    }
    return changed;
}

function channel(buffer: Float32Array, x: number, y: number, component: number): number {
    return buffer[(y * kSize + x) * 4 + component]!;
}

gpuTest("SubsurfaceScattering.impulseSpreadsIntoTheBinnedKernel", async ({ device }) => {
    const scene = planeScene(device, [{ depth: kPlaneDepth, side: PlaneSide.Full, material: "Body_SKIN" }]);
    const { distances, kernel } = impulseKernel(scene, kImpulseReachPixels, kImpulseSampleCount);
    const bins = binnedWeights(kernel, pixelsPerUnit(scene, kPlaneDepth));
    const weight = (step: number, component: number): number => bins.get(step)?.[component] ?? 0;
    const properties = { ...skinProfile(distances), sampleCount: kImpulseSampleCount };

    const impulse = new ScatterFixture(device, scene, properties, {
        color: paint((x, y) => (x === kCenter && y === kCenter ? [1, 1, 1] : [0, 0, 0])),
    });
    const output = await impulse.render();
    let worstError = 0;
    const totals = [0, 0, 0];
    for (let y = 0; y < kSize; y++) {
        for (let x = 0; x < kSize; x++) {
            for (let component = 0; component < 3; component++) {
                const value = channel(output, x, y, component);
                const expected = weight(kCenter - x, component) * weight(kCenter - y, component);
                worstError = Math.max(worstError, Math.abs(value - expected));
                totals[component] = totals[component]! + value;
            }
        }
    }
    log(
        `impulse: ${bins.size} distinct pixel steps, worst error ${worstError.toExponential(2)}, totals ${totals.map((t) => t.toFixed(7))}`,
    );
    expectEq(bins.size >= 11, true, `the kernel spans ${bins.size} distinct pixel steps`);
    expectEq(worstError < kTolerance, true, `the impulse response is the product of the binned weights (error ${worstError})`);
    expectEq(
        totals.every((total) => Math.abs(total - 1) < 1e-5),
        true,
        `the 2D response sums to 1 per channel (${totals})`,
    );
    expectEq(weight(0, 0) < weight(0, 1) && weight(0, 1) < weight(0, 2), true, "red spreads farthest, blue least");

    // A vertical line: the vertical step leaves it alone, so every row is the 1D kernel and sums to 1.
    const line = new ScatterFixture(device, scene, properties, { color: paint((x) => (x === kCenter ? [1, 1, 1] : [0, 0, 0])) });
    const lineOutput = await line.render();
    let worstRow = 0;
    for (let y = 0; y < kSize; y++) {
        for (let component = 0; component < 3; component++) {
            let rowSum = 0;
            for (let x = 0; x < kSize; x++) rowSum += channel(lineOutput, x, y, component);
            worstRow = Math.max(worstRow, Math.abs(rowSum - 1));
        }
    }
    log(`line: worst row-sum error ${worstRow.toExponential(2)}`);
    expectEq(worstRow < 1e-5, true, `the 1D response sums to 1 in every row and channel (error ${worstRow})`);
});

gpuTest("SubsurfaceScattering.constantRegionExactAndMeanPreserved", async ({ device }) => {
    const scene = planeScene(device, [{ depth: kPlaneDepth, side: PlaneSide.Full, material: "Candle_Wax" }]);
    const { distances, kernel } = impulseKernel(scene, kImpulseReachPixels, kImpulseSampleCount);
    const properties = { ...skinProfile(distances, "wax"), sampleCount: kImpulseSampleCount };

    const constantInput = paint(() => [0.3, 0.5, 0.7], 0.25);
    const constant = await new ScatterFixture(device, scene, properties, { color: constantInput }).render();
    expectEq(bitwiseEqual(constant, constantInput), true, "a constant scattering region is unchanged bit for bit, frame edges included");

    // A horizontal sinusoid under a constant albedo: the vertical step is the identity on it, so each row is the CPU
    // convolution with the binned kernel (taps past the frame edge add nothing), and the mean over whole periods holds.
    const kPeriod = 16;
    const kAlbedo: RgbVector = [0.6, 0.45, 0.3];
    const wave = (x: number): number => 1 + 0.5 * Math.sin((2 * Math.PI * x) / kPeriod);
    const input = paint((x) => [kAlbedo[0] * wave(x), kAlbedo[1] * wave(x), kAlbedo[2] * wave(x)]);
    const output = await new ScatterFixture(device, scene, properties, { color: input, albedo: paint(() => kAlbedo) }).render();
    const bins = binnedWeights(kernel, pixelsPerUnit(scene, kPlaneDepth));
    const row = kCenter;
    let worstError = 0;
    for (let x = 0; x < kSize; x++) {
        for (let component = 0; component < 3; component++) {
            const center = channel(input, x, row, component);
            let expected = center;
            for (const [step, weights] of bins) {
                const sampleX = x + step;
                if (sampleX >= 0 && sampleX < kSize) expected += weights[component]! * (channel(input, sampleX, row, component) - center);
            }
            worstError = Math.max(worstError, Math.abs(channel(output, x, row, component) - expected));
        }
    }
    // Columns at least the kernel reach from both edges, a whole number of periods.
    const first = kImpulseReachPixels + 4;
    const count = Math.floor((kSize - 2 * first) / kPeriod) * kPeriod;
    const mean = (buffer: Float32Array): number => {
        let sum = 0;
        for (let x = first; x < first + count; x++) sum += channel(buffer, x, row, 0);
        return sum / count;
    };
    const range = (buffer: Float32Array): number => {
        const values = Array.from({ length: count }, (_, index) => channel(buffer, first + index, row, 0));
        return Math.max(...values) - Math.min(...values);
    };
    const meanError = Math.abs(mean(output) - mean(input)) / mean(input);
    const contrast = range(output) / range(input);
    log(
        `sinusoid: worst error ${worstError.toExponential(2)}, mean error ${meanError.toExponential(2)}, red contrast x${contrast.toFixed(3)}`,
    );
    expectEq(worstError < 1e-5, true, `rows match the CPU convolution (error ${worstError})`);
    expectEq(meanError < 1e-5, true, `the mean over whole periods is preserved (relative error ${meanError})`);
    expectEq(contrast < 0.9, true, `the lighting detail is softened (red contrast x${contrast})`);
});

gpuTest("SubsurfaceScattering.unselectedPixelsAndZeroStrengthAreExact", async ({ device }) => {
    const scene = planeScene(device, [
        { depth: kPlaneDepth, side: PlaneSide.Left, material: "Face_Skin" },
        { depth: kPlaneDepth, side: PlaneSide.Right, material: "Shirt_Cloth" },
    ]);
    const { distances } = impulseKernel(scene, kImpulseReachPixels, kImpulseSampleCount);
    const isSkin = (x: number): boolean => x < kCenter;
    // Constant skin next to bright, textured cloth on the same plane: the cloth is not sampled by the skin and keeps its
    // values, so both halves stay bit-identical.
    const texture = (x: number, y: number): RgbVector => [((x * 7 + y * 3) % 11) * 3.1, ((x ^ y) & 7) * 1.9, (y % 5) * 0.7 + 0.01];
    const input = paint((x, y) => (isSkin(x) ? [0.4, 0.3, 0.25] : texture(x, y)), 0.5);
    const fixture = new ScatterFixture(device, scene, skinProfile(distances), { color: input });
    const output = await fixture.render();
    expectEq(bitwiseEqual(output, input), true, "unselected cloth is exact and constant skin receives none of its light");

    // Textured skin does change, the cloth still does not.
    const texturedInput = paint((x, y) => texture(x, y), 0.5);
    const textured = new ScatterFixture(device, scene, skinProfile(distances), { color: texturedInput });
    const texturedOutput = await textured.render();
    const skinChanged = changedPixels(texturedOutput, texturedInput, (x) => isSkin(x));
    log(`textured skin: ${skinChanged} of ${(kSize * kSize) / 2} skin pixels changed`);
    expectEq(skinChanged > (kSize * kSize) / 4, true, "textured skin is scattered");
    expectEq(
        changedPixels(texturedOutput, texturedInput, (x) => !isSkin(x)),
        0,
        "cloth pixels are bit-identical",
    );

    // Global strength 0, profile strength 0 and no profiles are the identity.
    for (const update of [
        { strength: 0 },
        { strength: 1, profiles: [{ material: "skin", match: "NameContains", scatterDistance: distances, strength: 0 }] },
        { profiles: [] },
    ]) {
        textured.pass.setProperties(new Properties(update as never));
        expectEq(bitwiseEqual(await textured.render(), texturedInput), true, `identity for ${JSON.stringify(update)}`);
    }
});

gpuTest("SubsurfaceScattering.depthGapBleedIsBounded", async ({ device }) => {
    const reference = planeScene(device, [
        { depth: kPlaneDepth, side: PlaneSide.Left, material: "Skin_Front" },
        { depth: kPlaneDepth, side: PlaneSide.Right, material: "Skin_Back" },
    ]);
    const { distances, kernel } = impulseKernel(reference, kImpulseReachPixels, kImpulseSampleCount);
    const properties = { ...skinProfile(distances), sampleCount: kImpulseSampleCount };
    // A dark near surface on the left over a bright one on the right; only the near (left) side is measured, where the
    // kernel scale is the same in every layout.
    const input = paint((x) => (x < kCenter ? [0.1, 0.1, 0.1] : [4, 2, 1]));
    const leftBleed = (output: Float32Array): RgbVector[] =>
        Array.from({ length: kCenter }, (_, x) => [0, 1, 2].map((component) => channel(output, x, kCenter, component) - 0.1) as RgbVector);
    const coplanar = leftBleed(await new ScatterFixture(device, reference, properties, { color: input }).render());
    const peak = Math.max(...coplanar.map((bleed) => bleed[0]));
    expectEq(peak > 0.05, true, `a coplanar edge bleeds (red peak ${peak})`);

    for (const gapShare of [0.25, 0.75, 2]) {
        const gap = gapShare * kernel.radius;
        const scene = planeScene(device, [
            { depth: kPlaneDepth, side: PlaneSide.Left, material: "Skin_Front" },
            { depth: kPlaneDepth + gap, side: PlaneSide.Full, material: "Skin_Back" },
        ]);
        const output = await new ScatterFixture(device, scene, properties, { color: input }).render();
        const bleed = leftBleed(output);
        const acceptance = Math.max(1 - gapShare, 0);
        let worstError = 0;
        bleed.forEach((value, x) =>
            value.forEach((b, component) => (worstError = Math.max(worstError, Math.abs(b - acceptance * coplanar[x]![component]!)))),
        );
        log(`gap ${gapShare} x reach: near-side bleed = ${acceptance} x coplanar, worst error ${worstError.toExponential(2)}`);
        expectEq(worstError < kGapTolerance, true, `bleed across a gap of ${gapShare} x the reach is ${acceptance} x the coplanar bleed`);
        if (acceptance === 0) {
            const nearSide = changedPixels(output, input, (x) => x < kCenter);
            expectEq(nearSide, 0, "past the reach the near surface is bit-identical");
        }
    }
});

gpuTest("SubsurfaceScattering.albedoAndDiffuseInputs", async ({ device }) => {
    const scene = planeScene(device, [{ depth: kPlaneDepth, side: PlaneSide.Full, material: "Body_SKIN" }]);
    const { distances } = impulseKernel(scene, kImpulseReachPixels, kImpulseSampleCount);
    const properties = skinProfile(distances);
    const checker = (x: number, y: number): RgbVector => (((x >> 2) + (y >> 2)) & 1 ? [0.8, 0.6, 0.5] : [0.3, 0.15, 0.1]);
    const kIrradiance = 2;
    // Constant irradiance on a checker albedo: demodulated, the light is constant and the texture survives.
    const lit = paint((x, y) => checker(x, y).map((albedo) => albedo * kIrradiance) as RgbVector);
    const demodulated = await new ScatterFixture(device, scene, properties, { color: lit, albedo: paint(checker) }).render();
    let worstRelative = 0;
    for (let index = 0; index < lit.length; index++) {
        worstRelative = Math.max(worstRelative, Math.abs(demodulated[index]! - lit[index]!) / Math.abs(lit[index]!));
    }
    const blurred = await new ScatterFixture(device, scene, properties, { color: lit }).render();
    const blurredChanged = changedPixels(blurred, lit);
    log(`checker: demodulated worst relative change ${worstRelative.toExponential(2)}; without albedo ${blurredChanged} pixels change`);
    expectEq(worstRelative < 1e-6, true, `with the albedo connected the texture stays sharp (relative change ${worstRelative})`);
    expectEq(blurredChanged > (kSize * kSize) / 2, true, "without the albedo the checker itself is blurred");

    // Only the diffuse input scatters: specular added on top comes through unchanged.
    const specular = (x: number, y: number): RgbVector => [(x * y) % 3 === 0 ? 5 : 0, 0, (x + y) % 7 === 0 ? 2 : 0];
    const color = paint((x, y) => {
        const s = specular(x, y);
        const d = checker(x, y);
        return [d[0] + s[0], d[1] + s[1], d[2] + s[2]];
    });
    const split = await new ScatterFixture(device, scene, properties, { color, diffuse: paint(checker) }).render();
    const diffuseOnly = await new ScatterFixture(device, scene, properties, { color: paint(checker) }).render();
    let worstError = 0;
    for (let y = 0; y < kSize; y++) {
        for (let x = 0; x < kSize; x++) {
            const s = specular(x, y);
            for (let component = 0; component < 3; component++) {
                const error = Math.abs(channel(split, x, y, component) - s[component]! - channel(diffuseOnly, x, y, component));
                worstError = Math.max(worstError, error);
            }
        }
    }
    log(`diffuse input: worst deviation from scattered diffuse + specular ${worstError.toExponential(2)}`);
    expectEq(worstError < 1e-5, true, `dst = scattered diffuse + untouched specular (error ${worstError})`);
});

gpuTest("SubsurfaceScattering.albedoBelowFloorScattersUndemodulated", async ({ device }) => {
    const scene = planeScene(device, [{ depth: kPlaneDepth, side: PlaneSide.Full, material: "m014_head" }]);
    const { distances } = impulseKernel(scene, kImpulseReachPixels, kImpulseSampleCount);
    const properties = skinProfile(distances, "head");
    // Diffuse light with detail to scatter (a hard terminator and a texture), as a lit face under a single light.
    const lit = paint((x, y) => {
        const shade = x < kCenter ? 2 : 0.2;
        const detail = 1 + 0.25 * (((x >> 1) + (y >> 1)) & 1);
        return [shade * detail, 0.6 * shade * detail, 0.4 * shade * detail];
    });
    const plain = await new ScatterFixture(device, scene, properties, { color: lit }).render();
    expectEq(changedPixels(plain, lit) > (kSize * kSize) / 4, true, "the diffuse light is scattered without the albedo input");

    // A zero, tiny (below the 0.01 floor) or not-a-number albedo is not divided by: the light scatters as without the
    // albedo input, bit for bit, instead of being amplified and remodulated to black.
    for (const [label, value] of [
        ["zero", 0],
        ["tiny", 0.001],
        ["NaN", Number.NaN],
    ] as const) {
        const output = await new ScatterFixture(device, scene, properties, {
            color: lit,
            albedo: paint(() => [value, value, value]),
        }).render();
        expectEq(bitwiseEqual(output, plain), true, `a ${label} albedo scatters the light undemodulated`);
    }

    // The floor applies per channel: green below it scatters undemodulated (bit for bit), red and blue are demodulated
    // by a constant albedo, which matches the plain blur up to rounding.
    const mixed = await new ScatterFixture(device, scene, properties, { color: lit, albedo: paint(() => [0.5, 0, 0.5]) }).render();
    let greenSame = true;
    let worstRelative = 0;
    for (let index = 0; index < kSize * kSize; index++) {
        greenSame &&= Object.is(mixed[index * 4 + 1], plain[index * 4 + 1]);
        for (const component of [0, 2]) {
            const reference = plain[index * 4 + component]!;
            worstRelative = Math.max(worstRelative, Math.abs(mixed[index * 4 + component]! - reference) / reference);
        }
    }
    log(`per-channel floor: green bit-identical ${greenSame}, red/blue worst relative deviation ${worstRelative.toExponential(2)}`);
    expectEq(greenSame, true, "the channel below the floor is scattered undemodulated");
    expectEq(worstRelative < 1e-5, true, `demodulated channels match the plain blur under a constant albedo (${worstRelative})`);

    // A texture with black texels under constant irradiance: the black texels keep exactly 0 and do not darken the
    // irradiance of their neighbours, so the textured texels keep their light.
    const kIrradiance = 2;
    const albedoTexture = (x: number, y: number): RgbVector => ((((x >> 2) + (y >> 2)) & 1) === 1 ? [0.6, 0.45, 0.3] : [0, 0, 0]);
    const textured = paint((x, y) => albedoTexture(x, y).map((albedo) => albedo * kIrradiance) as RgbVector);
    const output = await new ScatterFixture(device, scene, properties, { color: textured, albedo: paint(albedoTexture) }).render();
    let blackExact = true;
    let worstTextured = 0;
    for (let index = 0; index < kSize * kSize; index++) {
        for (let component = 0; component < 3; component++) {
            const input = textured[index * 4 + component]!;
            const value = output[index * 4 + component]!;
            if (input === 0) blackExact &&= value === 0;
            else worstTextured = Math.max(worstTextured, Math.abs(value - input) / input);
        }
    }
    log(`black-texel checker: black texels exact ${blackExact}, textured worst relative change ${worstTextured.toExponential(2)}`);
    expectEq(blackExact, true, "black texels stay black");
    expectEq(worstTextured < 1e-6, true, `textured texels keep their light (relative change ${worstTextured})`);
});

// Lit-scene tests: the stylize test scene (floor, box A, box B) under DeferredLighting, box A named like a character's
// skin material. Its faces have different N.L, so the box edges have lighting detail to scatter.
const kSceneMaterials = ["Stage_Floor", "Body_SKIN", "Shirt_Cloth"];
const kSceneProfiles = { profiles: [{ material: "skin", match: "NameContains", scatterDistance: [0.03, 0.012, 0.006] }] };
const kLitPasses: [string, string, Record<string, unknown>][] = [
    ["DeferredLighting", "L", { brdf: "LambertGGX", skyLighting: "Off", shadowMode: "None" }],
    ["SubsurfaceScattering", "S", kSceneProfiles],
];
const kLitEdges: [string, string][] = [
    ["L.color", "S.color"],
    ["L.diffuse", "S.diffuse"],
    ["G.vbuffer", "L.vbuffer"],
    ["G.vbuffer", "S.vbuffer"],
    ["G.posW", "S.posW"],
];

function litScene(device: Device): Scene {
    const scene = makeScene(device);
    scene.materials.forEach((material, index) => (material.name = kSceneMaterials[index]));
    return scene;
}

gpuTest("SubsurfaceScattering.selectsCharacterSkinByName", async ({ device }) => {
    const scene = litScene(device);
    const graph = await runGraph(device, scene, kLitPasses, kLitEdges, ["S.dst", "L.color"]);
    const [scattered, lit, posW] = await readAll(device, graph, ["S.dst", "L.color", "G.posW"]);
    let skinChanged = 0;
    let otherChanged = 0;
    let otherPixels = 0;
    for (let index = 0; index < kSize * kSize; index++) {
        const [x, y, z, w] = px(posW!, index);
        const objectId = w === 0 ? -1 : objectClass(x, y, z);
        const same = px(scattered!, index).every((value, component) => Object.is(value, lit![index * 4 + component]));
        if (objectId === 1 && !same) skinChanged++;
        if (objectId !== 1 && objectId !== -1) {
            otherPixels++;
            if (!same) otherChanged++;
        }
    }
    // Background pixels and unknown (edge) pixels next to box A are counted neither way; the background must be exact.
    const background = changedPixels(scattered!, lit!, (x, y) => posW![(y * kSize + x) * 4 + 3] === 0);
    log(`lit scene: ${skinChanged} skin pixels changed; ${otherChanged} of ${otherPixels} floor/box B pixels changed`);
    expectEq(skinChanged > 20, true, "the material named *SKIN* scatters at its lighting edges");
    expectEq(otherChanged, 0, "floor and cloth pixels are bit-identical to the lit colour");
    expectEq(background, 0, "background pixels are bit-identical");

    // A misspelt material name fails at execution with the selector in the message.
    const pass = graph.getPass("S") as SubsurfaceScattering;
    pass.setProperties(new Properties({ profiles: [{ material: "Body_Skin" }] }));
    let message = "";
    try {
        graph.execute(device.renderContext);
    } catch (error) {
        message = (error as Error).message;
    }
    expectEq(/Name selector "Body_Skin" matches no material/.test(message), true, `unmatched selector reported (${message})`);
});

gpuTest("SubsurfaceScattering.freshGraphsRepeat", async ({ device }) => {
    const scene = litScene(device);
    const first = await runGraph(device, scene, kLitPasses, kLitEdges, ["S.dst"]);
    const [a] = await readAll(device, first, ["S.dst"]);
    const second = await runGraph(device, scene, kLitPasses, kLitEdges, ["S.dst"]);
    const [b] = await readAll(device, second, ["S.dst"]);
    expectEq(bitwiseEqual(a!, b!), true, "fresh graphs repeat bit for bit");
    second.execute(device.renderContext);
    const [c] = await readAll(device, second, ["S.dst"]);
    expectEq(bitwiseEqual(b!, c!), true, "consecutive frames of one graph repeat bit for bit");
});

gpuTest("SubsurfaceScattering.coldVsConsecutive", async ({ device }) => {
    const scene = litScene(device);
    const makeGraph = (): RenderGraph => buildGraph(device, scene, kLitPasses, kLitEdges, ["S.dst"], kSize, kSize);
    const results = await coldVsConsecutive(device, scene, makeGraph, ["S.dst"], ["camera-reset", "none"]);
    for (const result of results) {
        log(`cold vs consecutive [${result.method}]: ${result.equalFrames}/${result.frames} frames equal, cold drift ${result.coldDrift}`);
        expectEq(result.equalFrames, result.frames, `stateless: cold = consecutive (${result.method})`);
    }
});

gpuTest("SubsurfaceScattering.invalidUpdateRejectedAtomically", async ({ device }) => {
    const scene = litScene(device);
    const graph = await runGraph(device, scene, kLitPasses, kLitEdges, ["S.dst"]);
    const [before] = await readAll(device, graph, ["S.dst"]);
    const pass = graph.getPass("S") as SubsurfaceScattering;
    const properties = JSON.stringify(pass.getProperties().toJSON());
    for (const update of [
        { strength: 0.5, sampleCount: 24 },
        { strength: 0.5, profiles: [{ material: "skin", match: "NameContains", scatterDistance: [0.03, 0.012] }] },
        { strength: 2 },
        { strength: 0.5, radius: 1 },
    ]) {
        let message = "";
        try {
            pass.setProperties(new Properties(update as never));
        } catch (error) {
            message = (error as Error).message;
        }
        expectEq(message.startsWith("SubsurfaceScattering: "), true, `${JSON.stringify(update)} rejected (${message})`);
        expectEq(JSON.stringify(pass.getProperties().toJSON()), properties, "properties unchanged");
    }
    graph.execute(device.renderContext);
    const [after] = await readAll(device, graph, ["S.dst"]);
    expectEq(bitwiseEqual(before!, after!), true, "output unchanged after rejected updates");
});
