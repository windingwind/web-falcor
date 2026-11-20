/**
 * SpatialFocusField tests on synthetic layered frames (camera-helpers.ts), rendered through the graph a user builds:
 * SpatialFocusField.cocField -> ApertureBokeh.cocField. Expectations follow from the documented optics: the in-focus
 * line where a tilted focal plane meets a ground plane, a receding floor that a Scheimpflug tilt keeps sharp, the two
 * focal distances of a split diopter and its smoothstep boundary, and exact agreement with ApertureBokeh's own CoC
 * when there is neither tilt nor diopter.
 */
import { Properties, RenderGraph, ResourceBindFlags, ResourceFormat, type Device, type Scene, type Texture } from "@web-falcor/falcor";
import { ApertureBokeh, SpatialFocusField } from "@web-falcor/render-passes";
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
// Pixels of CoC radius per dioptre of defocus (see camera-helpers lensProperties).
const kCocScale = 40;
// Depth given to pixels above a ground plane's horizon: far enough to be "the sky" for the CoC.
const kSkyDepth = 1000;
const kRadiansPerDegree = Math.PI / 180;

/** SpatialFocusField feeding ApertureBokeh, the graph the field is made for. */
class FocusFixture {
    readonly graph: RenderGraph;
    readonly focus: SpatialFocusField;
    readonly bokeh: ApertureBokeh;
    private mInputs: Texture[] = [];

    constructor(
        private readonly mDevice: Device,
        scene: Scene,
        focusProperties: Record<string, unknown>,
        bokehProperties: Record<string, unknown> = {},
    ) {
        this.focus = new SpatialFocusField(mDevice, new Properties(focusProperties as never));
        this.bokeh = new ApertureBokeh(mDevice, new Properties({ highlightGain: 0, ...bokehProperties } as never));
        this.graph = new RenderGraph(mDevice, "SpatialFocusFieldTest");
        this.graph.onResize(kWidth, kHeight);
        this.graph.addPass(this.focus, "Focus");
        this.graph.addPass(this.bokeh, "Bokeh");
        this.graph.addEdge("Focus.cocField", "Bokeh.cocField");
        this.graph.markOutput("Bokeh.dst");
        this.graph.markOutput("Focus.cocField");
        this.graph.setScene(scene);
    }

    /** The defocused image and the CoC field (two floats per pixel: signed CoC, view depth). */
    async render(frame: Frame): Promise<{ output: Float32Array; field: Float32Array }> {
        this.releaseInputs();
        this.mInputs = [frame.color, frame.position].map((data) => uploadRgba(this.mDevice, data));
        this.graph.setInput("Bokeh.color", this.mInputs[0]!);
        this.graph.setInput("Focus.posW", this.mInputs[1]!);
        this.graph.execute(this.mDevice.renderContext);
        const output = await read(this.mDevice, this.graph.getOutput("Bokeh.dst")!);
        const field = await read(this.mDevice, this.graph.getOutput("Focus.cocField")!);
        return { output, field };
    }

    dispose(): void {
        this.bokeh.dispose(this.mDevice.renderContext);
        this.releaseInputs();
    }

    private releaseInputs(): void {
        this.mDevice.renderContext.submit();
        for (const texture of this.mInputs) texture.destroy();
        this.mInputs = [];
    }
}

/** ApertureBokeh on its own (thin-lens CoC from posW): the reference SpatialFocusField must reduce to. */
async function renderApertureBokehAlone(
    device: Device,
    scene: Scene,
    frame: Frame,
    properties: Record<string, unknown>,
): Promise<Float32Array> {
    const bokeh = new ApertureBokeh(device, new Properties({ highlightGain: 0, ...properties } as never));
    const graph = new RenderGraph(device, "ApertureBokehReference");
    graph.onResize(kWidth, kHeight);
    graph.addPass(bokeh, "Bokeh");
    graph.markOutput("Bokeh.dst");
    graph.setScene(scene);
    const inputs = [frame.color, frame.position].map((data) => uploadRgba(device, data));
    graph.setInput("Bokeh.color", inputs[0]!);
    graph.setInput("Bokeh.posW", inputs[1]!);
    graph.execute(device.renderContext);
    const output = await read(device, graph.getOutput("Bokeh.dst")!);
    bokeh.dispose(device.renderContext);
    for (const texture of inputs) texture.destroy();
    return output;
}

function uploadRgba(device: Device, data: Float32Array): Texture {
    return device.createTexture2D(kWidth, kHeight, ResourceFormat.RGBA32Float, 1, 1, data, ResourceBindFlags.ShaderResource);
}

/** Signed CoC of the field at pixel (x, y). */
function fieldCoc(field: Float32Array, x: number, y: number): number {
    return field[pixelIndex(x, y, kWidth) * 2]!;
}

/** View-space slope (x / z, y / z) of the ray through the centre of pixel (x, y). */
function pixelSlope(scene: Scene, x: number, y: number): [number, number] {
    const tanHalfY = Math.tan(0.5 * scene.camera.getFovY());
    return [((2 * (x + 0.5)) / kWidth - 1) * tanHalfY * (kWidth / kHeight), (1 - (2 * (y + 0.5)) / kHeight) * tanHalfY];
}

/** Fractional row (pixel-centre index) whose ray has vertical slope `slopeY`; the inverse of pixelSlope. */
function rowForSlope(scene: Scene, slopeY: number): number {
    const tanHalfY = Math.tan(0.5 * scene.camera.getFovY());
    return ((1 - slopeY / tanHalfY) * kHeight) / 2 - 0.5;
}

/** Where the field's CoC changes sign in column x, as a fractional row (linear interpolation), or null. */
function zeroCrossingRow(field: Float32Array, x: number, firstRow: number): number | null {
    for (let y = firstRow; y < kHeight - 1; y++) {
        const above = fieldCoc(field, x, y);
        const below = fieldCoc(field, x, y + 1);
        if (above === 0) return y;
        if (Math.sign(above) !== Math.sign(below)) return y + above / (above - below);
    }
    return null;
}

/** Mean absolute difference between horizontally adjacent pixels (red channel) over the pixels `include` selects. */
function localContrast(buffer: Float32Array, include: (x: number, y: number) => boolean): number {
    let sum = 0;
    let count = 0;
    for (let y = 0; y < kHeight; y++) {
        for (let x = 0; x < kWidth - 1; x++) {
            if (!include(x, y)) continue;
            sum += Math.abs(buffer[pixelIndex(x, y, kWidth) * 4]! - buffer[pixelIndex(x + 1, y, kWidth) * 4]!);
            count++;
        }
    }
    return sum / count;
}

/** A 2 x 2 pixel grey checker: half of the horizontal neighbour pairs differ by 0.6 in the source. */
function checker(x: number, y: number): V3 {
    const value = (Math.floor(x / 2) + Math.floor(y / 2)) % 2 === 0 ? 0.2 : 0.8;
    return [value, value, value];
}

gpuTest("SpatialFocusField.tiltedPlaneKeepsBandOnGroundInFocus", async ({ device }) => {
    const scene = cameraScene(device, kWidth, kHeight);
    // A checkered ground 1 m below the camera (which looks horizontally); the sky above the horizon.
    const kCameraHeight = 1;
    const groundDepth = (slopeY: number): number => (slopeY < 0 ? kCameraHeight / -slopeY : kSkyDepth);
    const frame = paintFrame(scene, (x, y) => ({ color: checker(x, y), depth: groundDepth(pixelSlope(scene, x, y)[1]) }), kWidth, kHeight);
    // The focal plane turns 30 degrees about a vertical hinge through the on-axis focus point at 4 m.
    const kTiltDegrees = 30;
    const lens = lensProperties(scene, kCocScale, kHeight);
    const fixture = new FocusFixture(device, scene, { ...lens, tiltAngle: kTiltDegrees, tiltAxisAngle: 90 });
    try {
        const { output, field } = await fixture.render(frame);
        await saveToneMapped("spatial-focus-field-tilted-ground", output, kWidth, kHeight);
        // Focus power basePower * (1 + tan(tilt) * slopeX) meets the ground's 1 / depth = -slopeY / height on the line
        // slopeY = -height * basePower * (1 + tan(tilt) * slopeX).
        const basePower = 1 / kFocalDistance;
        const tilt = Math.tan(kTiltDegrees * kRadiansPerDegree);
        const predictedRow = (x: number): number =>
            rowForSlope(scene, -kCameraHeight * basePower * (1 + tilt * pixelSlope(scene, x, 0)[0]));
        const firstGroundRow = kHeight / 2 + 2;
        let worstLineError = 0;
        let worstFieldError = 0;
        for (let x = 0; x < kWidth; x++) {
            const crossing = zeroCrossingRow(field, x, firstGroundRow);
            worstLineError = Math.max(worstLineError, crossing === null ? Infinity : Math.abs(crossing - predictedRow(x)));
            for (let y = firstGroundRow; y < kHeight; y++) {
                const [slopeX, slopeY] = pixelSlope(scene, x, y);
                const expected = kCocScale * (basePower * (1 + tilt * slopeX) + slopeY / kCameraHeight);
                worstFieldError = Math.max(worstFieldError, Math.abs(fieldCoc(field, x, y) - expected));
            }
        }
        // b = (-1, 0) for a vertical hinge: a positive tilt brings the focus nearer (lower on the ground) to the right.
        const rowSpan = predictedRow(kWidth - 1) - predictedRow(0);
        console.log(
            `# tilted ground: band from row ${predictedRow(0).toFixed(2)} to ${predictedRow(kWidth - 1).toFixed(2)}, line error ${worstLineError.toExponential(2)} px, field error ${worstFieldError.toExponential(2)} px`,
        );
        expectEq(rowSpan > 15, true, `the tilt slants the band down towards the right (${rowSpan} rows)`);
        expectEq(
            worstLineError < 0.01,
            true,
            `the in-focus line lies where the tilted plane meets the ground (error ${worstLineError} px)`,
        );
        expectEq(
            worstFieldError < 1e-3,
            true,
            `the field is the tilted thin-lens CoC everywhere on the ground (error ${worstFieldError} px)`,
        );

        // The rendered checker keeps its contrast along the band and loses it where the CoC exceeds 6 px.
        const sourceContrast = localContrast(frame.color, () => true);
        const onBand = localContrast(output, (x, y) => y >= firstGroundRow && Math.abs(y - predictedRow(x)) < 0.5);
        const defocused = localContrast(output, (x, y) => y >= firstGroundRow && Math.abs(fieldCoc(field, x, y)) > 6);
        console.log(
            `# tilted ground contrast: source ${sourceContrast.toFixed(3)}, band ${onBand.toFixed(3)}, defocused ${defocused.toFixed(3)}`,
        );
        expectEq(onBand > 0.7 * sourceContrast, true, `the band stays sharp (contrast ${onBand} of ${sourceContrast})`);
        expectEq(defocused < 0.15 * sourceContrast, true, `the ground away from the band is blurred (contrast ${defocused})`);
    } finally {
        fixture.dispose();
    }
});

gpuTest("SpatialFocusField.scheimpflugTiltKeepsRecedingFloorSharp", async ({ device }) => {
    const scene = cameraScene(device, kWidth, kHeight);
    // A floor through the on-axis focus point rising 0.2 m per metre of depth (a floor seen by a camera pitched down):
    // y = (z - focalDistance) * kFloorSlope, visible below its horizon at slope kFloorSlope.
    const kFloorSlope = 0.2;
    const floorDepth = (slopeY: number): number =>
        slopeY < kFloorSlope ? (kFocalDistance * kFloorSlope) / (kFloorSlope - slopeY) : kSkyDepth;
    const frame = paintFrame(scene, (x, y) => ({ color: checker(x, y), depth: floorDepth(pixelSlope(scene, x, y)[1]) }), kWidth, kHeight);
    const lens = lensProperties(scene, kCocScale, kHeight);
    // The plane of focus lies on the floor when tan(tilt) = 1 / slope (about the horizontal hinge).
    const kTiltDegrees = Math.atan(1 / kFloorSlope) / kRadiansPerDegree;
    const tilted = new FocusFixture(device, scene, { ...lens, tiltAngle: kTiltDegrees, tiltAxisAngle: 0 });
    const untilted = new FocusFixture(device, scene, lens);
    try {
        const sharp = await tilted.render(frame);
        const blurred = await untilted.render(frame);
        await saveToneMapped("spatial-focus-field-scheimpflug-floor", sharp.output, kWidth, kHeight);
        await saveToneMapped("spatial-focus-field-untilted-floor", blurred.output, kWidth, kHeight);
        // Above the floor's horizon the plane of focus lies behind the camera: focus is clamped at infinity there.
        let largestFloorCoc = 0;
        for (let y = 0; y < kHeight; y++) {
            for (let x = 0; x < kWidth; x++) {
                if (pixelSlope(scene, x, y)[1] < kFloorSlope)
                    largestFloorCoc = Math.max(largestFloorCoc, Math.abs(fieldCoc(sharp.field, x, y)));
            }
        }
        console.log(
            `# Scheimpflug floor: largest |CoC| ${largestFloorCoc.toExponential(2)} px; untilted lens changes ${changedPixels(blurred.output, frame.color)} px`,
        );
        expectEq(largestFloorCoc < 0.01, true, `the tilted plane of focus lies on the floor (largest CoC ${largestFloorCoc} px)`);
        expectEq(bitwiseEqual(sharp.output, frame.color), true, "the whole floor stays sharp, bit for bit");
        expectEq(changedPixels(blurred.output, frame.color) > kWidth * kHeight * 0.5, true, "an untilted lens blurs most of the floor");
    } finally {
        tilted.dispose();
        untilted.dispose();
    }
});

gpuTest("SpatialFocusField.splitDiopterKeepsNearAndFarSharp", async ({ device }) => {
    const scene = cameraScene(device, kWidth, kHeight);
    // A near card crossing a vertical diopter boundary at the frame centre, in front of a striped far wall. The diopter
    // (left half) focuses on the card, the main lens on the wall. The wall has no green and the card no red, so any
    // bleeding between them shows up in a channel that is zero in the source.
    const kNearDepth = 1.6;
    const kFarDepth = 8;
    const kBoundaryColumn = kWidth / 2;
    const kCocScaleSplit = 24;
    const insideCard = (x: number, y: number): boolean => x >= 32 && x < 128 && y >= 36 && y < 92;
    const wallColor = (x: number): V3 => (Math.floor(x / 4) % 2 === 0 ? [1, 0, 0.2] : [0.2, 0, 1]);
    const cardColor = (y: number): V3 => (Math.floor(y / 4) % 2 === 0 ? [0, 1, 0.3] : [0, 0.4, 0.3]);
    const frame = paintFrame(
        scene,
        (x, y) => (insideCard(x, y) ? { color: cardColor(y), depth: kNearDepth } : { color: wallColor(x), depth: kFarDepth }),
        kWidth,
        kHeight,
    );
    // Both fields defocus by 24 * (1 / 1.6 - 1 / 8) = 12 px; footprints reach 12.5 px.
    const kReach = 13;
    const lens = { ...lensProperties(scene, kCocScaleSplit, kHeight), focalDistance: kFarDepth };
    const fixture = new FocusFixture(device, scene, {
        ...lens,
        splitDiopter: true,
        splitFocalDistance: kNearDepth,
        splitPosition: [0.5, 0.5],
        splitAngle: 180,
        splitSoftness: 0,
    });
    try {
        const { output } = await fixture.render(frame);
        await saveToneMapped("spatial-focus-field-split-diopter", output, kWidth, kHeight);
        const channel = (x: number, y: number, index: number): number => output[pixelIndex(x, y, kWidth) * 4 + index]!;
        const exact = (x: number, y: number): boolean =>
            [0, 1, 2, 3].every((index) => channel(x, y, index) === frame.color[pixelIndex(x, y, kWidth) * 4 + index]);
        const nearRightCard = (x: number, y: number): boolean =>
            x >= kBoundaryColumn - kReach && x < 128 + kReach && y >= 36 - kReach && y < 92 + kReach;
        let leftCardExact = true;
        let rightWallExact = true;
        let leftWallGreen = 0;
        let leftWallRipple = 0;
        let rightCardRipple = 0;
        for (let y = 0; y < kHeight; y++) {
            for (let x = 0; x < kWidth; x++) {
                if (insideCard(x, y) && x < kBoundaryColumn - kReach) leftCardExact &&= exact(x, y);
                if (!insideCard(x, y) && x >= kBoundaryColumn + kReach && !nearRightCard(x, y)) rightWallExact &&= exact(x, y);
                if (!insideCard(x, y) && x < kBoundaryColumn - kReach) leftWallGreen = Math.max(leftWallGreen, channel(x, y, 1));
                if (y < 20 && x >= 16 && x < 60) leftWallRipple = Math.max(leftWallRipple, Math.abs(channel(x, y, 0) - 0.6));
                if (x >= 96 && x < 112 && y >= 52 && y < 76) rightCardRipple = Math.max(rightCardRipple, Math.abs(channel(x, y, 1) - 0.7));
            }
        }
        // Foreground spread: just right of the card (main-lens side) the wall shows the card's green; just left of it
        // (diopter side, card in focus) it shows none.
        const spreadRight = Math.min(...[50, 64, 78].map((y) => channel(128, y, 1)));
        const spreadLeft = Math.max(...[50, 64, 78].map((y) => channel(31, y, 1)));
        console.log(
            `# split diopter: left wall ripple ${leftWallRipple.toFixed(3)}, right card ripple ${rightCardRipple.toFixed(3)}, spread right ${spreadRight.toFixed(3)} / left ${spreadLeft}`,
        );
        expectEq(leftCardExact, true, "the near card is sharp on the diopter side, up to its silhouette over the blurred wall");
        expectEq(rightWallExact, true, "the far wall is sharp on the main-lens side");
        expectEq(leftWallRipple < 0.1, true, `the wall blurs on the diopter side (ripple ${leftWallRipple} of 0.4)`);
        expectEq(rightCardRipple < 0.08, true, `the card blurs on the main-lens side (ripple ${rightCardRipple} of 0.3)`);
        expectEq(spreadRight > 0.2, true, `the defocused card spreads over the sharp wall on the main-lens side (green ${spreadRight})`);
        expectEq(spreadLeft, 0, "the in-focus card does not spread on the diopter side");
        expectEq(leftWallGreen, 0, "no card colour reaches the diopter-side wall beyond the boundary band");
    } finally {
        fixture.dispose();
    }
});

gpuTest("SpatialFocusField.splitBoundaryFollowsDocumentedProfile", async ({ device }) => {
    const scene = cameraScene(device, kWidth, kHeight);
    const kWallDepth = 8;
    const kDiopterDistance = 1.6;
    // The checker only makes the saved images show the blur transition; the assertions read the field.
    const frame = paintFrame(scene, (x, y) => ({ color: checker(x, y), depth: kWallDepth }), kWidth, kHeight);
    const lens = { ...lensProperties(scene, kCocScale, kHeight), focalDistance: kWallDepth };
    // CoC of the wall without and with the diopter's full added power.
    const mainLensCoc = 0;
    const diopterCoc = kCocScale * (1 / kDiopterDistance - 1 / kWallDepth);
    /** Documented boundary: signed distance (image heights, y up, centred) into the diopter side, then a smoothstep. */
    const expectedShare = (x: number, y: number, position: [number, number], angleDegrees: number, softness: number): number => {
        const imageX = ((2 * (x + 0.5)) / kWidth - 1) * ((0.5 * kWidth) / kHeight);
        const imageY = (1 - (2 * (y + 0.5)) / kHeight) * 0.5;
        const pointX = (2 * position[0] - 1) * ((0.5 * kWidth) / kHeight);
        const pointY = (1 - 2 * position[1]) * 0.5;
        const angle = angleDegrees * kRadiansPerDegree;
        const distance = Math.cos(angle) * (imageX - pointX) + Math.sin(angle) * (imageY - pointY);
        if (softness === 0) return distance >= 0 ? 1 : 0;
        const t = Math.min(Math.max((distance + softness / 2) / softness, 0), 1);
        return t * t * (3 - 2 * t);
    };
    const boundaries: { position: [number, number]; angle: number; softness: number }[] = [
        { position: [0.4, 0.5], angle: 180, softness: 0.25 },
        { position: [0.3, 0.7], angle: 45, softness: 0.1 },
        { position: [0.5, 0.35], angle: 90, softness: 0 },
    ];
    const fixture = new FocusFixture(device, scene, { ...lens, splitDiopter: true, splitFocalDistance: kDiopterDistance });
    try {
        for (const { position, angle, softness } of boundaries) {
            fixture.focus.setProperties(new Properties({ splitPosition: position, splitAngle: angle, splitSoftness: softness }));
            const { output, field } = await fixture.render(frame);
            await saveToneMapped(`spatial-focus-field-boundary-${angle}`, output, kWidth, kHeight);
            let worstShareError = 0;
            let blendedPixels = 0;
            for (let y = 0; y < kHeight; y++) {
                for (let x = 0; x < kWidth; x++) {
                    const share = (fieldCoc(field, x, y) - mainLensCoc) / (diopterCoc - mainLensCoc);
                    const expected = expectedShare(x, y, position, angle, softness);
                    worstShareError = Math.max(worstShareError, Math.abs(share - expected));
                    if (expected > 0.01 && expected < 0.99) blendedPixels++;
                }
            }
            console.log(
                `# boundary angle ${angle} softness ${softness}: worst share error ${worstShareError.toExponential(2)}, blended pixels ${blendedPixels}`,
            );
            expectEq(worstShareError < 1e-4, true, `the diopter's share follows the documented profile (error ${worstShareError})`);
            expectEq(
                softness === 0 ? blendedPixels === 0 : blendedPixels > kHeight,
                true,
                `softness ${softness} gives ${blendedPixels} blended pixels`,
            );
        }
    } finally {
        fixture.dispose();
    }
});

gpuTest("SpatialFocusField.withoutTiltOrDiopterIsApertureBokeh", async ({ device }) => {
    const scene = cameraScene(device, kWidth, kHeight);
    // Depths on both sides of the focal plane with scattered highlights, through a 7-blade iris.
    const frame = paintFrame(
        scene,
        (x, y) => ({
            color: (x * 13 + y * 7) % 53 === 0 ? [30, 25, 20] : [(x % 7) * 0.1, (y % 5) * 0.15, 0.3],
            depth: x < kWidth / 3 ? depthForCoc(-8, kCocScale) : x < (2 * kWidth) / 3 ? kFocalDistance : depthForCoc(10, kCocScale),
        }),
        kWidth,
        kHeight,
    );
    const lens = lensProperties(scene, kCocScale, kHeight);
    const aperture = { shape: "Polygon", bladeCount: 7, rotation: 10 };
    const reference = await renderApertureBokehAlone(device, scene, frame, { ...lens, ...aperture });
    expectEq(changedPixels(reference, frame.color) > kWidth * kHeight * 0.4, true, "the reference frame is defocused");
    const neutralFields: Record<string, unknown>[] = [
        {},
        { tiltAngle: 0, tiltAxisAngle: 37 },
        { splitDiopter: true, splitFocalDistance: kFocalDistance, splitSoftness: 0.2, splitAngle: 30 },
    ];
    for (const neutral of neutralFields) {
        const fixture = new FocusFixture(device, scene, { ...lens, ...neutral }, aperture);
        try {
            const { output } = await fixture.render(frame);
            expectEq(
                bitwiseEqual(output, reference),
                true,
                `a field without tilt or added power is ApertureBokeh bit for bit (${JSON.stringify(neutral)})`,
            );
        } finally {
            fixture.dispose();
        }
    }
});

gpuTest("SpatialFocusField.parametersAreRandomAccess", async ({ device }) => {
    const scene = cameraScene(device, kWidth, kHeight);
    const frame = paintFrame(
        scene,
        (x, y) => ({ color: checker(x, y), depth: 1.5 + 12 * (y / kHeight) + 2 * (x / kWidth) }),
        kWidth,
        kHeight,
    );
    const lens = lensProperties(scene, kCocScale, kHeight);
    // A shot animating the tilt and a diopter pull; each frame's properties depend only on its time.
    const propertiesAt = (time: number): Record<string, unknown> => ({
        tiltAngle: 10 * time,
        tiltAxisAngle: 20 + 15 * time,
        splitDiopter: true,
        splitFocalDistance: 1.5 + time,
        splitPosition: [0.3 + 0.1 * time, 0.5],
        splitSoftness: 0.05 * time,
    });
    const fixture = new FocusFixture(device, scene, lens);
    const fresh = new FocusFixture(device, scene, { ...lens, ...propertiesAt(2) });
    try {
        const byTime = new Map<number, Float32Array>();
        for (const time of [0, 1, 2, 3]) {
            fixture.focus.setProperties(new Properties(propertiesAt(time) as never));
            byTime.set(time, (await fixture.render(frame)).output);
        }
        expectEq(changedPixels(byTime.get(1)!, byTime.get(2)!) > 1000, true, "the animated field changes the image");
        for (const time of [2, 0, 3]) {
            fixture.focus.setProperties(new Properties(propertiesAt(time) as never));
            expectEq(
                bitwiseEqual((await fixture.render(frame)).output, byTime.get(time)!),
                true,
                `time ${time} replays bit for bit out of order`,
            );
        }
        expectEq(bitwiseEqual((await fresh.render(frame)).output, byTime.get(2)!), true, "a new pass set to time 2 renders the same bits");
    } finally {
        fixture.dispose();
        fresh.dispose();
    }
});

gpuTest("SpatialFocusField.invalidPropertiesKeepPreviousState", async ({ device }) => {
    const pass = new SpatialFocusField(device, new Properties({ tiltAngle: 12, splitDiopter: true, splitPosition: [0.4, 0.6] }));
    const before = JSON.stringify(pass.getProperties().toJSON());
    const invalidUpdates: Record<string, unknown>[] = [
        { tiltAngle: 90 },
        { tiltAxisAngle: Number.POSITIVE_INFINITY },
        { splitDiopter: 1 },
        { splitFocalDistance: 0 },
        { splitPosition: [0.5] },
        { splitPosition: [3, 0.5] },
        { splitPosition: "centre" },
        { splitSoftness: -0.1 },
        { splitSoftness: 2 },
        { focalDistance: -1 },
        { tilt: 10 },
        // A valid change in the same update must not be applied either.
        { tiltAngle: 5, splitSoftness: 5 },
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
