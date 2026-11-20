/**
 * ApertureBokeh tests on synthetic layered frames: every pixel gets a colour and a view depth, uploaded as the pass's
 * color and posW inputs (the camera sits at the origin looking down -z, so posW = depth * (tangent x, tangent y, -1)).
 * Expectations come from the thin-lens model rather than from the implementation: the CoC radius of a depth, the
 * footprint of a single highlight (size, blade count, oval axes), and the coverage of a defocused half-plane.
 */
import { Properties, RenderGraph, ResourceBindFlags, ResourceFormat, type Device, type Scene, type Texture } from "@web-falcor/falcor";
import { ApertureBokeh } from "@web-falcor/render-passes";
import { gpuTest, expectEq } from "../harness/registry.js";
import {
    cameraScene,
    changedPixels,
    depthForCoc,
    kFocalDistance,
    lensProperties,
    paintFrame,
    pixelIndex,
    saveToneMapped,
    throws,
    type Frame,
} from "./camera-helpers.js";
import { bitwiseEqual, read, type V3 } from "./stylize-helpers.js";

const kWidth = 160;
const kHeight = 128;
// Pixels of CoC radius per dioptre of defocus: coc(z) = scale * (1 / focalDistance - 1 / z). The lens aperture is
// derived from it, so the expected footprints follow from the thin-lens formula alone.
const kCocScale = 60;
// A larger scale for the shape tests: polygons of 28 px circumradius show a 9-blade iris's 1.5 px corner relief.
const kShapeCocScale = 120;
const kShapeRadius = 28;
const kBlack: V3 = [0, 0, 0];
// A single highlight bright enough that its footprint plateau (value / footprint area) stays well above zero.
const kHighlightValue = 2000;
// Float32 sums over a few hundred taps.
const kColorTolerance = 1e-5;

/** The pass under test in a one-pass graph, highlight emphasis off unless a test sets it; inputs are uploaded per frame. */
class BokehFixture {
    readonly graph: RenderGraph;
    readonly pass: ApertureBokeh;
    private mInputs: Texture[] = [];

    constructor(
        private readonly mDevice: Device,
        readonly scene: Scene,
        properties: Record<string, unknown>,
        width = kWidth,
        height = kHeight,
    ) {
        this.pass = new ApertureBokeh(mDevice, new Properties({ highlightGain: 0, ...properties } as never));
        this.graph = new RenderGraph(mDevice, "ApertureBokehTest");
        this.graph.onResize(width, height);
        this.graph.addPass(this.pass, "Bokeh");
        this.graph.markOutput("Bokeh.dst");
        this.graph.setScene(scene);
    }

    async render(frame: Frame): Promise<Float32Array> {
        this.releaseInputs();
        this.mInputs = [frame.color, frame.position].map((data) => this.upload(frame, data));
        this.graph.setInput("Bokeh.color", this.mInputs[0]!);
        this.graph.setInput("Bokeh.posW", this.mInputs[1]!);
        this.graph.execute(this.mDevice.renderContext);
        return read(this.mDevice, this.graph.getOutput("Bokeh.dst")!);
    }

    dispose(): void {
        this.pass.dispose(this.mDevice.renderContext);
        this.releaseInputs();
    }

    private upload(frame: Frame, data: Float32Array): Texture {
        return this.mDevice.createTexture2D(
            frame.width,
            frame.height,
            ResourceFormat.RGBA32Float,
            1,
            1,
            data,
            ResourceBindFlags.ShaderResource,
        );
    }

    private releaseInputs(): void {
        this.mDevice.renderContext.submit();
        for (const texture of this.mInputs) texture.destroy();
        this.mInputs = [];
    }
}

/** Red channel at integer pixel (x, y). */
function red(buffer: Float32Array, x: number, y: number, width = kWidth): number {
    return buffer[pixelIndex(x, y, width) * 4]!;
}

/** Red channel bilinearly interpolated between pixel centres (pixel x has its centre at x). */
function bilinearRed(buffer: Float32Array, x: number, y: number): number {
    const x0 = Math.floor(x);
    const y0 = Math.floor(y);
    const fx = x - x0;
    const fy = y - y0;
    const at = (px: number, py: number): number =>
        red(buffer, Math.min(Math.max(px, 0), kWidth - 1), Math.min(Math.max(py, 0), kHeight - 1));
    const top = at(x0, y0) * (1 - fx) + at(x0 + 1, y0) * fx;
    const bottom = at(x0, y0 + 1) * (1 - fx) + at(x0 + 1, y0 + 1) * fx;
    return top * (1 - fy) + bottom * fy;
}

/** A single highlight footprint in an output: its centre pixel and plateau level. */
interface Footprint {
    readonly buffer: Float32Array;
    readonly centerX: number;
    readonly centerY: number;
    /** Mean value over the inner part of the footprint, where every pixel is fully covered. */
    readonly plateau: number;
}

function measureFootprint(buffer: Float32Array, centerX: number, centerY: number, innerRadius: number): Footprint {
    let sum = 0;
    let count = 0;
    for (let y = centerY - innerRadius; y <= centerY + innerRadius; y++) {
        for (let x = centerX - innerRadius; x <= centerX + innerRadius; x++) {
            if ((x - centerX) ** 2 + (y - centerY) ** 2 > innerRadius ** 2) continue;
            sum += red(buffer, x, y);
            count++;
        }
    }
    return { buffer, centerX, centerY, plateau: sum / count };
}

/**
 * Distance from the footprint centre to its boundary (the half-plateau level) along `angle` (radians, counter-clockwise
 * from screen right, y up), found by marching outwards and interpolating the crossing.
 */
function boundaryRadius(footprint: Footprint, angle: number): number {
    const kStep = 0.05;
    const level = 0.5 * footprint.plateau;
    let previous = bilinearRed(footprint.buffer, footprint.centerX, footprint.centerY);
    for (let radius = kStep; radius < kWidth; radius += kStep) {
        const value = bilinearRed(
            footprint.buffer,
            footprint.centerX + radius * Math.cos(angle),
            footprint.centerY - radius * Math.sin(angle),
        );
        if (value < level) return radius - kStep + (kStep * (previous - level)) / (previous - value);
        previous = value;
    }
    return Infinity;
}

/** Boundary radius at `count` evenly spaced angles, starting at 0. */
function radialProfile(footprint: Footprint, count = 720): number[] {
    return Array.from({ length: count }, (_, index) => boundaryRadius(footprint, (2 * Math.PI * index) / count));
}

/**
 * The angular harmonic (order 3-12) with the largest amplitude in a radial profile; a regular n-gon's boundary repeats
 * every 2 pi / n, so its order is the blade count. `vertexAngle` is a direction of maximal radius (a vertex), radians.
 */
function dominantHarmonic(profile: readonly number[]): { order: number; amplitude: number; vertexAngle: number } {
    let best = { order: 0, amplitude: 0, vertexAngle: 0 };
    for (let order = 3; order <= 12; order++) {
        let real = 0;
        let imaginary = 0;
        profile.forEach((radius, index) => {
            const angle = (2 * Math.PI * index) / profile.length;
            real += radius * Math.cos(order * angle);
            imaginary -= radius * Math.sin(order * angle);
        });
        const amplitude = (2 * Math.hypot(real, imaginary)) / profile.length;
        // radius ~ mean + amplitude * cos(order * (angle - vertex)) has the coefficient amplitude/2 * exp(-i order vertex).
        if (amplitude > best.amplitude) best = { order, amplitude, vertexAngle: -Math.atan2(imaginary, real) / order };
    }
    return best;
}

/** Smallest angular distance between `angle` and any of the directions `reference + k * period`. */
function angleOffset(angle: number, reference: number, period: number): number {
    const wrapped = (((angle - reference) % period) + period) % period;
    return Math.min(wrapped, period - wrapped);
}

/** Coverage-weighted second moments of a footprint: semi-axes of the equivalent uniform ellipse and its long axis. */
function footprintEllipse(footprint: Footprint): { majorSemiAxis: number; minorSemiAxis: number; majorAxis: [number, number] } {
    let total = 0;
    let xx = 0;
    let yy = 0;
    let xy = 0;
    for (let y = 0; y < kHeight; y++) {
        for (let x = 0; x < kWidth; x++) {
            const coverage = Math.min(Math.max(red(footprint.buffer, x, y) / footprint.plateau, 0), 1);
            const dx = x - footprint.centerX;
            const dy = footprint.centerY - y;
            total += coverage;
            xx += coverage * dx * dx;
            yy += coverage * dy * dy;
            xy += coverage * dx * dy;
        }
    }
    [xx, yy, xy] = [xx / total, yy / total, xy / total];
    // Eigen-decomposition of the 2x2 covariance; a uniform ellipse with semi-axis a has variance a^2 / 4 along it.
    const mean = 0.5 * (xx + yy);
    const spread = Math.hypot(0.5 * (xx - yy), xy);
    const majorAngle = 0.5 * Math.atan2(2 * xy, xx - yy);
    return {
        majorSemiAxis: 2 * Math.sqrt(mean + spread),
        minorSemiAxis: 2 * Math.sqrt(mean - spread),
        majorAxis: [Math.cos(majorAngle), Math.sin(majorAngle)],
    };
}

/** Sum of the rgb channels over the frame. */
function totalEnergy(buffer: Float32Array): number {
    let sum = 0;
    for (let index = 0; index < buffer.length; index++) if (index % 4 !== 3) sum += buffer[index]!;
    return sum;
}

/** A single highlight at the frame centre on a black plane at the depth whose CoC is `coc`. */
function highlightFrame(scene: Scene, coc: number, cocScale: number): Frame {
    const depth = depthForCoc(coc, cocScale);
    return paintFrame(
        scene,
        (x, y) => ({
            color: x === kWidth / 2 && y === kHeight / 2 ? [kHighlightValue, kHighlightValue, kHighlightValue] : kBlack,
            depth,
        }),
        kWidth,
        kHeight,
    );
}

gpuTest("ApertureBokeh.inFocusPixelsAreExactSource", async ({ device }) => {
    const scene = cameraScene(device, kWidth, kHeight);
    // An HDR texture with alpha varying per pixel, entirely on the focal plane.
    const texture = (x: number, y: number): V3 => [((x * 7 + y * 3) % 11) * 0.37, ((x ^ y) & 7) * 1.9, (x % 5) * 0.11 + 0.01];
    const alpha = (x: number, y: number): number => ((x + 2 * y) % 4) / 4;
    const focused = paintFrame(scene, (x, y) => ({ color: texture(x, y), depth: kFocalDistance, alpha: alpha(x, y) }), kWidth, kHeight);
    const fixture = new BokehFixture(device, scene, {
        ...lensProperties(scene, kCocScale, kHeight),
        highlightGain: 1,
        shape: "Polygon",
        bladeCount: 5,
    });
    // Depths on both sides of the focal plane, with a zero aperture.
    const layered = paintFrame(scene, (x, y) => ({ color: texture(x, y), depth: 1 + ((x * y) % 17), alpha: alpha(x, y) }), kWidth, kHeight);
    const pinhole = new BokehFixture(device, scene, { ...lensProperties(scene, kCocScale, kHeight), apertureRadius: 0 });
    try {
        const output = await fixture.render(focused);
        expectEq(bitwiseEqual(output, focused.color), true, "an in-focus plane passes through bit for bit, alpha included");
        const pinholeOutput = await pinhole.render(layered);
        expectEq(bitwiseEqual(pinholeOutput, layered.color), true, "a zero aperture is the identity at every depth");
    } finally {
        fixture.dispose();
        pinhole.dispose();
    }
});

gpuTest("ApertureBokeh.discFootprintMatchesThinLensCoc", async ({ device }) => {
    const scene = cameraScene(device, kWidth, kHeight);
    const fixture = new BokehFixture(device, scene, { ...lensProperties(scene, kCocScale, kHeight), shape: "Disc" });
    try {
        for (const coc of [10, -10]) {
            const frame = highlightFrame(scene, coc, kCocScale);
            const output = await fixture.render(frame);
            await saveToneMapped(`aperture-bokeh-disc-${coc > 0 ? "far" : "near"}`, output, kWidth, kHeight);
            const footprint = measureFootprint(output, kWidth / 2, kHeight / 2, Math.abs(coc) / 2);
            let coveredPixels = 0;
            for (let pixel = 0; pixel < kWidth * kHeight; pixel++) if (output[pixel * 4]! > 0.5 * footprint.plateau) coveredPixels++;
            const equivalentRadius = Math.sqrt(coveredPixels / Math.PI);
            const energyError = Math.abs(totalEnergy(output) - totalEnergy(frame.color)) / totalEnergy(frame.color);
            const field = coc > 0 ? "far" : "near";
            console.log(
                `# ${field} disc: radius ${equivalentRadius.toFixed(3)} px (thin lens ${Math.abs(coc)}), energy error ${energyError.toExponential(2)}`,
            );
            expectEq(
                Math.abs(equivalentRadius - Math.abs(coc)) < 0.5,
                true,
                `${field} footprint radius ${equivalentRadius} matches the CoC ${coc}`,
            );
            expectEq(energyError < 1e-4, true, `${field} footprint keeps the highlight's energy (error ${energyError})`);
            const profile = radialProfile(footprint);
            const roundness = Math.max(...profile) - Math.min(...profile);
            expectEq(roundness < 0.6, true, `${field} disc footprint is round (radius spread ${roundness} px)`);
        }
    } finally {
        fixture.dispose();
    }
});

gpuTest("ApertureBokeh.polygonFootprintShowsTheIris", async ({ device }) => {
    const scene = cameraScene(device, kWidth, kHeight);
    const lens = { ...lensProperties(scene, kShapeCocScale, kHeight), maxCoC: 32, shape: "Polygon" };
    const fixture = new BokehFixture(device, scene, lens);
    try {
        for (const bladeCount of [5, 6, 9]) {
            fixture.pass.setProperties(new Properties({ bladeCount, rotation: 0 }));
            const output = await fixture.render(highlightFrame(scene, kShapeRadius, kShapeCocScale));
            await saveToneMapped(`aperture-bokeh-polygon-${bladeCount}`, output, kWidth, kHeight);
            const footprint = measureFootprint(output, kWidth / 2, kHeight / 2, kShapeRadius / 2);
            const profile = radialProfile(footprint);
            const harmonic = dominantHarmonic(profile);
            const circumradius = Math.max(...profile);
            const inradius = Math.min(...profile);
            const expectedInradius = kShapeRadius * Math.cos(Math.PI / bladeCount);
            console.log(`# ${bladeCount} blades: harmonic ${harmonic.order}, radii ${inradius.toFixed(2)}-${circumradius.toFixed(2)} px`);
            expectEq(harmonic.order, bladeCount, `the footprint boundary repeats ${bladeCount} times`);
            expectEq(
                Math.abs(circumradius - kShapeRadius) < 0.75,
                true,
                `vertices lie on the CoC circle (${circumradius} vs ${kShapeRadius})`,
            );
            expectEq(
                Math.abs(inradius - expectedInradius) < 0.75,
                true,
                `edges lie at CoC * cos(pi / n) (${inradius} vs ${expectedInradius})`,
            );
            expectEq(
                angleOffset(harmonic.vertexAngle, Math.PI / 2, (2 * Math.PI) / bladeCount) < 0.05,
                true,
                "a vertex points up at rotation 0",
            );
        }

        // Odd blade counts reveal orientation: front bokeh is the iris point-reflected, and rotation turns it.
        const kRotationDegrees = 20;
        fixture.pass.setProperties(new Properties({ bladeCount: 5, rotation: kRotationDegrees }));
        const pentagonPeriod = (2 * Math.PI) / 5;
        const far = dominantHarmonic(
            radialProfile(
                measureFootprint(await fixture.render(highlightFrame(scene, kShapeRadius, kShapeCocScale)), kWidth / 2, kHeight / 2, 10),
            ),
        );
        const nearOutput = await fixture.render(highlightFrame(scene, -kShapeRadius, kShapeCocScale));
        await saveToneMapped("aperture-bokeh-polygon-5-near-rotated", nearOutput, kWidth, kHeight);
        const near = dominantHarmonic(radialProfile(measureFootprint(nearOutput, kWidth / 2, kHeight / 2, 10)));
        const rotation = (kRotationDegrees * Math.PI) / 180;
        expectEq(
            angleOffset(far.vertexAngle, Math.PI / 2 + rotation, pentagonPeriod) < 0.05,
            true,
            `far pentagon is turned by the rotation (${far.vertexAngle})`,
        );
        expectEq(
            angleOffset(near.vertexAngle, -Math.PI / 2 + rotation, pentagonPeriod) < 0.05,
            true,
            `near pentagon is point-reflected (${near.vertexAngle})`,
        );
    } finally {
        fixture.dispose();
    }
});

gpuTest("ApertureBokeh.anamorphicFootprintIsAnUprightOval", async ({ device }) => {
    const scene = cameraScene(device, kWidth, kHeight);
    const kSqueeze = 2;
    const lens = { ...lensProperties(scene, kShapeCocScale, kHeight), maxCoC: 32, shape: "Anamorphic", anamorphicSqueeze: kSqueeze };
    const fixture = new BokehFixture(device, scene, lens);
    try {
        for (const [rotation, coc] of [
            [0, kShapeRadius],
            [0, -kShapeRadius],
            [90, kShapeRadius],
        ] as const) {
            fixture.pass.setProperties(new Properties({ rotation }));
            const output = await fixture.render(highlightFrame(scene, coc, kShapeCocScale));
            await saveToneMapped(`aperture-bokeh-anamorphic-${rotation}-${coc > 0 ? "far" : "near"}`, output, kWidth, kHeight);
            const ellipse = footprintEllipse(measureFootprint(output, kWidth / 2, kHeight / 2, 6));
            const ratio = ellipse.majorSemiAxis / ellipse.minorSemiAxis;
            const vertical = Math.abs(ellipse.majorAxis[1]);
            console.log(
                `# anamorphic rotation ${rotation} coc ${coc}: semi-axes ${ellipse.majorSemiAxis.toFixed(2)} x ${ellipse.minorSemiAxis.toFixed(2)}, ratio ${ratio.toFixed(3)}`,
            );
            expectEq(Math.abs(ratio - kSqueeze) < 0.08, true, `oval axis ratio ${ratio} matches the squeeze ${kSqueeze}`);
            expectEq(
                Math.abs(ellipse.majorSemiAxis - kShapeRadius) < 0.6,
                true,
                `long semi-axis ${ellipse.majorSemiAxis} is the CoC radius`,
            );
            expectEq(
                rotation === 0 ? vertical > 0.999 : vertical < 0.045,
                true,
                `long axis ${rotation === 0 ? "vertical" : "horizontal"} (y component ${vertical})`,
            );
        }
    } finally {
        fixture.dispose();
    }
});

gpuTest("ApertureBokeh.nearFieldBlursOverSharpBackground", async ({ device }) => {
    const scene = cameraScene(device, kWidth, kHeight);
    // A sharp background on the focal plane with a vertical edge, under a defocused foreground card covering the top.
    const kNearCoc = -12;
    const kCardBottomRow = 40;
    const kEdgeColumn = kWidth / 2;
    const kLeftColor: V3 = [0.2, 0.3, 0.4];
    const kRightColor: V3 = [0.9, 0.8, 0.7];
    const kCardColor: V3 = [2, 0.1, 0.05];
    const background = (x: number): V3 => (x < kEdgeColumn ? kLeftColor : kRightColor);
    const frame = paintFrame(
        scene,
        (x, y) =>
            y < kCardBottomRow
                ? { color: kCardColor, depth: depthForCoc(kNearCoc, kCocScale) }
                : { color: background(x), depth: kFocalDistance },
        kWidth,
        kHeight,
    );
    const fixture = new BokehFixture(device, scene, lensProperties(scene, kCocScale, kHeight));
    try {
        const output = await fixture.render(frame);
        await saveToneMapped("aperture-bokeh-near-over-sharp", output, kWidth, kHeight);
        const radius = Math.abs(kNearCoc);
        // Fraction of a disc of radius r beyond a chord at distance h from its centre.
        const segmentFraction = (h: number): number =>
            h >= radius
                ? 0
                : (radius * radius * Math.acos(h / radius) - h * Math.sqrt(radius * radius - h * h)) / (Math.PI * radius * radius);
        let worstVeilError = 0;
        let worstEdgeAsymmetry = 0;
        for (let y = kCardBottomRow; y < kCardBottomRow + radius + 1; y++) {
            // Opacity of the veil measured on the red channel, on both sides of the background edge.
            const veil = (x: number): number => (red(output, x, y) - background(x)[0]) / (kCardColor[0] - background(x)[0]);
            const left = veil(kEdgeColumn - 1);
            const right = veil(kEdgeColumn);
            worstVeilError = Math.max(worstVeilError, Math.abs(left - segmentFraction(y + 0.5 - kCardBottomRow)));
            worstEdgeAsymmetry = Math.max(
                worstEdgeAsymmetry,
                Math.abs(left - right),
                Math.abs(veil(10) - left),
                Math.abs(veil(kWidth - 10) - right),
            );
        }
        const firstRowVeil = (red(output, 20, kCardBottomRow) - kLeftColor[0]) / (kCardColor[0] - kLeftColor[0]);
        console.log(
            `# near veil: first background row ${firstRowVeil.toFixed(3)}, worst error vs disc segment ${worstVeilError.toFixed(4)}, edge asymmetry ${worstEdgeAsymmetry.toExponential(2)}`,
        );
        expectEq(firstRowVeil > 0.4, true, `the foreground blur spreads over the sharp background (${firstRowVeil})`);
        expectEq(worstVeilError < 0.03, true, `veil opacity follows the defocused half-plane's coverage (error ${worstVeilError})`);
        expectEq(
            worstEdgeAsymmetry < 1e-4,
            true,
            "the veil is the same on both sides of the background edge, which stays a one-pixel step",
        );

        const untouched = frame.color.subarray(pixelIndex(0, kCardBottomRow + radius + 1, kWidth) * 4);
        expectEq(
            bitwiseEqual(output.subarray(pixelIndex(0, kCardBottomRow + radius + 1, kWidth) * 4), untouched),
            true,
            "background beyond the veil is exact",
        );
        const cardInterior = Math.abs(red(output, kWidth / 2, kCardBottomRow - radius - 2) - kCardColor[0]);
        expectEq(cardInterior < kColorTolerance, true, `the card interior keeps its colour (${cardInterior})`);
    } finally {
        fixture.dispose();
    }
});

gpuTest("ApertureBokeh.farFieldStaysOffSharpForeground", async ({ device }) => {
    const scene = cameraScene(device, kWidth, kHeight);
    // A green in-focus card in front of defocused magenta stripes: no green may reach the background and no stripe
    // colour may reach the card.
    const kFarCoc = 12;
    const kStripeWidth = 4;
    const kStripeColors: readonly V3[] = [
        [1, 0, 0.8],
        [0.1, 0, 0.05],
    ];
    const kCardColor: V3 = [0, 0.7, 0];
    const insideCard = (x: number, y: number): boolean => x >= 60 && x < 100 && y >= 44 && y < 84;
    const frame = paintFrame(
        scene,
        (x, y) =>
            insideCard(x, y)
                ? { color: kCardColor, depth: kFocalDistance }
                : { color: kStripeColors[Math.floor(x / kStripeWidth) % 2]!, depth: depthForCoc(kFarCoc, kCocScale) },
        kWidth,
        kHeight,
    );
    const fixture = new BokehFixture(device, scene, lensProperties(scene, kCocScale, kHeight));
    try {
        const output = await fixture.render(frame);
        await saveToneMapped("aperture-bokeh-far-behind-sharp", output, kWidth, kHeight);
        let cardExact = true;
        let backgroundGreen = 0;
        let stripeRipple = 0;
        const stripeMean = 0.5 * (kStripeColors[0]![0] + kStripeColors[1]![0]);
        for (let y = 0; y < kHeight; y++) {
            for (let x = 0; x < kWidth; x++) {
                const index = pixelIndex(x, y, kWidth) * 4;
                if (insideCard(x, y)) {
                    for (let channel = 0; channel < 4; channel++) cardExact &&= output[index + channel] === frame.color[index + channel];
                } else {
                    backgroundGreen = Math.max(backgroundGreen, Math.abs(output[index + 1]!));
                    // Away from the card and the frame border the stripes are averaged by the 12 px disc.
                    if (y < 24 && x >= 20 && x < kWidth - 20) stripeRipple = Math.max(stripeRipple, Math.abs(output[index]! - stripeMean));
                }
            }
        }
        console.log(`# far occlusion: background green ${backgroundGreen}, stripe ripple ${stripeRipple.toFixed(4)}`);
        expectEq(cardExact, true, "every pixel of the sharp card is exact, up to its silhouette");
        expectEq(backgroundGreen, 0, "the sharp card does not spread into the background");
        expectEq(
            stripeRipple < 0.1,
            true,
            `the background is blurred (stripe ripple ${stripeRipple} of ${0.5 * (kStripeColors[0]![0] - kStripeColors[1]![0])})`,
        );
    } finally {
        fixture.dispose();
    }
});

gpuTest("ApertureBokeh.energyIsConservedAndHighlightsEmphasised", async ({ device }) => {
    const scene = cameraScene(device, kWidth, kHeight);
    // A grid of grey dots on a black far plane, away from the border: dim dots below the highlight threshold and
    // bright ones at twice it or more, defocused by 8 px.
    const kFarCoc = 8;
    const kThreshold = 1;
    const isDot = (x: number, y: number): boolean =>
        x >= 32 && x < kWidth - 32 && y >= 32 && y < kHeight - 32 && x % 12 === 0 && y % 12 === 0;
    const dotValue = (x: number, y: number): number => ((x + y) % 24 === 0 ? 3 * kThreshold : 0.5 * kThreshold);
    const frame = paintFrame(
        scene,
        (x, y) => {
            const value = isDot(x, y) ? dotValue(x, y) : 0;
            return { color: [value, value, value], depth: depthForCoc(kFarCoc, kCocScale) };
        },
        kWidth,
        kHeight,
    );
    let dimEnergy = 0;
    let brightEnergy = 0;
    for (let y = 0; y < kHeight; y++) {
        for (let x = 0; x < kWidth; x++) {
            if (!isDot(x, y)) continue;
            if (dotValue(x, y) > kThreshold) brightEnergy += 3 * dotValue(x, y);
            else dimEnergy += 3 * dotValue(x, y);
        }
    }
    const fixture = new BokehFixture(device, scene, { ...lensProperties(scene, kCocScale, kHeight), highlightThreshold: kThreshold });
    try {
        const plain = await fixture.render(frame);
        const plainError = Math.abs(totalEnergy(plain) - (dimEnergy + brightEnergy)) / (dimEnergy + brightEnergy);
        const kGain = 1.5;
        fixture.pass.setProperties(new Properties({ highlightGain: kGain }));
        const emphasised = await fixture.render(frame);
        await saveToneMapped("aperture-bokeh-emphasis", emphasised, kWidth, kHeight);
        const expected = dimEnergy + (1 + kGain) * brightEnergy;
        const emphasisError = Math.abs(totalEnergy(emphasised) - expected) / expected;
        console.log(`# energy: plain error ${plainError.toExponential(2)}, emphasis error ${emphasisError.toExponential(2)}`);
        expectEq(plainError < 1e-4, true, `scattering conserves energy (relative error ${plainError})`);
        expectEq(
            emphasisError < 1e-4,
            true,
            `emphasis scales defocused highlights by 1 + gain and leaves dim dots alone (${emphasisError})`,
        );
    } finally {
        fixture.dispose();
    }
});

gpuTest("ApertureBokeh.cameraLensMatchesOverrides", async ({ device }) => {
    const scene = cameraScene(device, kWidth, kHeight);
    const overrides = lensProperties(scene, kCocScale, kHeight);
    scene.camera.setApertureRadius(overrides.apertureRadius as number);
    scene.camera.setFocalDistance(kFocalDistance);
    const frame = paintFrame(
        scene,
        (x, y) => ({ color: [(x % 9) * 0.3, (y % 7) * 0.2, 0.5], depth: 1.5 + ((x + y) % 23) }),
        kWidth,
        kHeight,
    );
    const fromCamera = new BokehFixture(device, scene, { useCamera: true });
    const explicit = new BokehFixture(device, scene, overrides);
    try {
        const cameraOutput = await fromCamera.render(frame);
        const explicitOutput = await explicit.render(frame);
        expectEq(bitwiseEqual(cameraOutput, explicitOutput), true, "the scene camera's lens and equal overrides give the same image");
        expectEq(changedPixels(cameraOutput, frame.color) > kWidth * kHeight * 0.5, true, "the frame is defocused");
    } finally {
        fromCamera.dispose();
        explicit.dispose();
    }
});

gpuTest("ApertureBokeh.liveChangesAreStatelessAndDeterministic", async ({ device }) => {
    const scene = cameraScene(device, kWidth, kHeight);
    const frame = paintFrame(
        scene,
        (x, y) => ({
            color: (x * 31 + y * 17) % 97 === 0 ? [40, 30, 20] : [0.2, 0.25, 0.3],
            depth: x < kWidth / 2 ? depthForCoc(-9, kCocScale) : depthForCoc(11, kCocScale),
        }),
        kWidth,
        kHeight,
    );
    const properties = { ...lensProperties(scene, kCocScale, kHeight), shape: "Disc" };
    const fixture = new BokehFixture(device, scene, properties);
    const fresh = new BokehFixture(device, scene, properties);
    try {
        const disc = await fixture.render(frame);
        fixture.pass.setProperties(new Properties({ shape: "Polygon", bladeCount: 7, rotation: 15 }));
        const polygon = await fixture.render(frame);
        expectEq(changedPixels(polygon, disc) > 500, true, "a new aperture shape applies on the next frame");
        fixture.pass.setProperties(new Properties({ shape: "Disc" }));
        expectEq(bitwiseEqual(await fixture.render(frame), disc), true, "returning to the disc reproduces the first frame (no state)");
        expectEq(bitwiseEqual(await fresh.render(frame), disc), true, "a new pass with the same properties renders the same bits");
    } finally {
        fixture.dispose();
        fresh.dispose();
    }
});

gpuTest("ApertureBokeh.resizeAndDisposeReallocate", async ({ device }) => {
    const scene = cameraScene(device, kWidth, kHeight);
    const fixture = new BokehFixture(device, scene, lensProperties(scene, kCocScale, kHeight));
    try {
        await fixture.render(highlightFrame(scene, 10, kCocScale));
        // Working set per pixel: RG32Float CoC field + RGBA32Float scatter source; plus two R32Float tile maps.
        const kBytesPerPixel = 8 + 16;
        const tileBytes = (width: number, height: number): number => 2 * 4 * Math.ceil(width / 16) * Math.ceil(height / 16);
        expectEq(
            fixture.pass.allocatedBytes,
            kWidth * kHeight * kBytesPerPixel + tileBytes(kWidth, kHeight),
            "working textures at the first size",
        );

        const smallWidth = 96;
        const smallHeight = 80;
        const smallScene = cameraScene(device, smallWidth, smallHeight);
        fixture.graph.onResize(smallWidth, smallHeight);
        fixture.graph.setScene(smallScene);
        fixture.pass.setProperties(new Properties(lensProperties(smallScene, kCocScale, smallHeight)));
        const small = paintFrame(
            smallScene,
            (x, y) => ({ color: [x / smallWidth, y / smallHeight, 0.5], depth: kFocalDistance }),
            smallWidth,
            smallHeight,
        );
        const output = await fixture.render(small);
        expectEq(output.length, smallWidth * smallHeight * 4, "the output follows the graph size");
        expectEq(bitwiseEqual(output, small.color), true, "an in-focus frame is still exact after the resize");
        expectEq(
            fixture.pass.allocatedBytes,
            smallWidth * smallHeight * kBytesPerPixel + tileBytes(smallWidth, smallHeight),
            "working textures follow the size",
        );
        fixture.pass.dispose(device.renderContext);
        expectEq(fixture.pass.allocatedBytes, 0, "dispose releases the working textures");
        expectEq(bitwiseEqual(await fixture.render(small), small.color), true, "the pass recreates them on the next frame");
    } finally {
        fixture.dispose();
    }
});

gpuTest("ApertureBokeh.invalidPropertiesKeepPreviousState", async ({ device }) => {
    const pass = new ApertureBokeh(device, new Properties({ shape: "Polygon", bladeCount: 7, anamorphicSqueeze: 1.5, maxCoC: 24 }));
    const before = JSON.stringify(pass.getProperties().toJSON());
    const invalidUpdates: Record<string, unknown>[] = [
        { bladeCount: 4 },
        { bladeCount: 10 },
        { bladeCount: 6.5 },
        { shape: "Hexagon" },
        { shape: 1 },
        { anamorphicSqueeze: 0.5 },
        { maxCoC: 0 },
        { maxCoC: 65 },
        { focalDistance: 0 },
        { apertureRadius: -0.1 },
        { highlightThreshold: 0 },
        { highlightGain: Number.NaN },
        { useCamera: "yes" },
        { rotation: 400 },
        { bokehShape: "Disc" },
        // A valid change in the same update must not be applied either.
        { maxCoC: 8, bladeCount: 12 },
    ];
    for (const update of invalidUpdates) {
        expectEq(
            throws(() => pass.setProperties(new Properties(update as never))),
            true,
            `rejects ${JSON.stringify(update)}`,
        );
        expectEq(JSON.stringify(pass.getProperties().toJSON()), before, `state unchanged after ${JSON.stringify(update)}`);
    }
    pass.setProperties(pass.getProperties());
    expectEq(JSON.stringify(pass.getProperties().toJSON()), before, "getProperties round-trips through setProperties");
});

gpuTest("ApertureBokeh.cocFieldInputReplacesThinLens", async ({ device }) => {
    // A hand-made CoC field (the contract SpatialFocusField writes: r = signed CoC in pixels, g = view depth) drives the
    // gather on its own; posW stays unconnected and the lens properties are unused.
    const kFieldCoc = 10;
    const kFieldDepth = 5;
    const scene = cameraScene(device, kWidth, kHeight);
    const frame = highlightFrame(scene, kFieldCoc, kCocScale);
    const fieldData = new Float32Array(kWidth * kHeight * 2);
    for (let pixel = 0; pixel < kWidth * kHeight; pixel++) fieldData.set([kFieldCoc, kFieldDepth], pixel * 2);
    const color = device.createTexture2D(kWidth, kHeight, ResourceFormat.RGBA32Float, 1, 1, frame.color, ResourceBindFlags.ShaderResource);
    const field = device.createTexture2D(kWidth, kHeight, ResourceFormat.RG32Float, 1, 1, fieldData, ResourceBindFlags.ShaderResource);
    const pass = new ApertureBokeh(device, new Properties({ highlightGain: 0, apertureRadius: 0, useCamera: false }));
    const graph = new RenderGraph(device, "ApertureBokehCocField");
    graph.onResize(kWidth, kHeight);
    graph.addPass(pass, "Bokeh");
    graph.markOutput("Bokeh.dst");
    graph.setScene(scene);
    graph.setInput("Bokeh.color", color);
    try {
        expectEq(
            throws(() => graph.execute(device.renderContext)),
            true,
            "without posW or cocField the pass refuses to run",
        );
        graph.setInput("Bokeh.cocField", field);
        graph.execute(device.renderContext);
        const output = await read(device, graph.getOutput("Bokeh.dst")!);
        const footprint = measureFootprint(output, kWidth / 2, kHeight / 2, kFieldCoc / 2);
        let coveredPixels = 0;
        for (let pixel = 0; pixel < kWidth * kHeight; pixel++) if (output[pixel * 4]! > 0.5 * footprint.plateau) coveredPixels++;
        const equivalentRadius = Math.sqrt(coveredPixels / Math.PI);
        expectEq(
            Math.abs(equivalentRadius - kFieldCoc) < 0.5,
            true,
            `the footprint has the field's CoC (${equivalentRadius} px), not the zero aperture's`,
        );
        // Only the scatter source (RGBA32Float) and the tile maps: the pass does not allocate its own CoC field.
        const tileBytes = 2 * 4 * Math.ceil(kWidth / 16) * Math.ceil(kHeight / 16);
        expectEq(pass.allocatedBytes, kWidth * kHeight * 16 + tileBytes, "no internal CoC field is allocated");
    } finally {
        pass.dispose(device.renderContext);
        device.renderContext.submit();
        color.destroy();
        field.destroy();
    }
});
