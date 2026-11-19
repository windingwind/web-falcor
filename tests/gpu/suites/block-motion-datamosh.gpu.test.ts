/**
 * BlockMotionDatamosh tests on synthetic colour and motion-vector textures whose expected output is computed on the CPU:
 * I-frames, block motion quantisation and direction, sub-pixel prediction, seeded intra refresh, residual, motion hold,
 * the presentation clock (seek), replay determinism, resize, property validation and the shot-cut mode. One end-to-end
 * test feeds real GBufferRaster motion vectors to confirm the mvec direction convention against its producer.
 *
 * Most fixtures use a "coordinate image" (red = x, green = y of every pixel), so a readback states where every output
 * pixel was copied from. Fixture sizes are powers of two wherever a test needs exact UV <-> pixel conversion.
 */

import {
    Properties,
    RenderGraph,
    ResourceBindFlags,
    ResourceFormat,
    float3,
    type Device,
    type PropertyValue,
    type Texture,
} from "@web-falcor/falcor";
import { BlockMotionDatamosh, isIntraRefreshedBlock, resetGraphHistory } from "@web-falcor/render-passes";
import { gpuTest, expectArrayClose, expectArrayEq, expectEq, saveArtifact } from "../harness/registry.js";
import { buildGraph, warmUp } from "./fx-helpers.js";
import { bitwiseEqual, makeScene, read } from "./stylize-helpers.js";

const kWidth = 64;
const kHeight = 32;
const kBlockSize = 8;
const kPassName = "Datamosh";
const kChannelsPerPixel = 4;
const kMotionChannelsPerPixel = 2;
// History is RGBA32Float (16 bytes per texel) with one previous frame plus the ring's writer slot.
const kHistoryTexelBytes = 16;
const kHistorySlots = 2;
// A blend of exactly representable fixture values; leaves room for a lerp evaluated as a*(1-t)+b*t or a+(b-a)*t.
const kBlendTolerance = 1e-6;
// Block means must stay this far (in motion steps) from a rounding tie for the CPU float64 estimate to be unambiguous.
const kMinimumTieDistance = 1e-3;

type Rgba = [number, number, number, number];
type Motion = [number, number];

let graphCount = 0;

/** A graph holding one BlockMotionDatamosh whose src and mvec are external textures re-uploaded every frame. */
class DatamoshFixture {
    readonly pass: BlockMotionDatamosh;
    readonly graph: RenderGraph;
    private mSource!: Texture;
    private mMotionVectors!: Texture;
    private mWidth = 0;
    private mHeight = 0;

    constructor(
        private readonly mDevice: Device,
        width: number,
        height: number,
        properties: Record<string, PropertyValue> = {},
    ) {
        this.pass = new BlockMotionDatamosh(mDevice, new Properties({ blockSize: kBlockSize, ...properties }));
        this.graph = new RenderGraph(mDevice, `DatamoshTest${++graphCount}`);
        this.graph.addPass(this.pass, kPassName);
        this.graph.markOutput(`${kPassName}.dst`);
        this.resize(width, height);
    }

    /** Uploads the frame's inputs, renders presentation frame `frameIndex` and returns the dst readback. */
    async render(frameIndex: number, source: Float32Array, motionVectors: Float32Array): Promise<Float32Array> {
        this.mSource.setSubresourceBlob(0, 0, source);
        this.mMotionVectors.setSubresourceBlob(0, 0, motionVectors);
        this.pass.setProperties(new Properties({ frameIndex }));
        this.graph.execute(this.mDevice.renderContext);
        return read(this.mDevice, this.graph.getOutput(`${kPassName}.dst`)!);
    }

    /** Changes the graph size and binds new src (RGBA32Float) and mvec (RG32Float, as GBufferRaster) textures. */
    resize(width: number, height: number): void {
        this.destroyInputs();
        this.mWidth = width;
        this.mHeight = height;
        this.mSource = this.mDevice.createTexture2D(
            width,
            height,
            ResourceFormat.RGBA32Float,
            1,
            1,
            undefined,
            ResourceBindFlags.ShaderResource,
        );
        this.mMotionVectors = this.mDevice.createTexture2D(
            width,
            height,
            ResourceFormat.RG32Float,
            1,
            1,
            undefined,
            ResourceBindFlags.ShaderResource,
        );
        this.graph.onResize(width, height);
        this.graph.setInput(`${kPassName}.src`, this.mSource);
        this.graph.setInput(`${kPassName}.mvec`, this.mMotionVectors);
    }

    /** Releases the pass history and the input textures. */
    dispose(): void {
        this.pass.dispose(this.mDevice.renderContext);
        this.destroyInputs();
    }

    private destroyInputs(): void {
        if (this.mWidth === 0) return;
        this.mSource.destroy();
        this.mMotionVectors.destroy();
    }
}

/** Runs `body` with a fixture and always releases it. */
async function withFixture(
    device: Device,
    width: number,
    height: number,
    properties: Record<string, PropertyValue>,
    body: (fixture: DatamoshFixture) => Promise<void>,
): Promise<void> {
    const fixture = new DatamoshFixture(device, width, height, properties);
    try {
        await body(fixture);
    } finally {
        fixture.dispose();
    }
}

/** RGBA pixels with red = x and green = y; `blue` tags the frame and `alpha` is uniform. */
function coordinateImage(width: number, height: number, blue = 0, alpha = 1): Float32Array {
    const pixels = new Float32Array(width * height * kChannelsPerPixel);
    for (let y = 0; y < height; y++) {
        for (let x = 0; x < width; x++) pixels.set([x, y, blue, alpha], (y * width + x) * kChannelsPerPixel);
    }
    return pixels;
}

/** A uniform RGBA image. */
function solidImage(width: number, height: number, color: Rgba): Float32Array {
    const pixels = new Float32Array(width * height * kChannelsPerPixel);
    for (let pixel = 0; pixel < width * height; pixel++) pixels.set(color, pixel * kChannelsPerPixel);
    return pixels;
}

/**
 * Falcor motion vectors (RG, UV units, previous minus current position) for on-screen content that moves by
 * `velocity(x, y)` pixels per frame. Content now at p was at p - velocity, hence the negation.
 */
function motionVectorsForVelocity(width: number, height: number, velocity: (x: number, y: number) => Motion): Float32Array {
    const motionVectors = new Float32Array(width * height * kMotionChannelsPerPixel);
    for (let y = 0; y < height; y++) {
        for (let x = 0; x < width; x++) {
            const [velocityX, velocityY] = velocity(x, y);
            motionVectors.set([-velocityX / width, -velocityY / height], (y * width + x) * kMotionChannelsPerPixel);
        }
    }
    return motionVectors;
}

/** Motion vectors of content moving uniformly by `velocity` pixels per frame. */
function uniformMotionVectors(width: number, height: number, velocity: Motion): Float32Array {
    return motionVectorsForVelocity(width, height, () => velocity);
}

/** The RGBA of one pixel of a readback. */
function pixelAt(pixels: Float32Array, width: number, x: number, y: number): Rgba {
    const offset = (y * width + x) * kChannelsPerPixel;
    return [pixels[offset]!, pixels[offset + 1]!, pixels[offset + 2]!, pixels[offset + 3]!];
}

/** CPU block motion estimate, with how close each block mean came to a rounding tie (in motion steps). */
interface BlockMotionEstimate {
    motionOfBlock: (blockX: number, blockY: number) => Motion;
    /** A block closer to a tie than kMinimumTieDistance may legitimately round the other way in float32 on the GPU. */
    tieDistanceOfBlock: (blockX: number, blockY: number) => number;
    /** Smallest tie distance of any block. */
    tieDistance: number;
}

/**
 * Host mirror of BlockMotionEstimate.cs.slang: the mean mvec of every block in pixels, rounded to 1/stepsPerPixel with
 * halves away from zero. `channelsPerPixel` is the readback stride of the motion vectors (2 for RG32Float).
 */
function estimateBlockMotion(
    motionVectors: Float32Array,
    width: number,
    height: number,
    blockSize: number,
    stepsPerPixel: number,
    channelsPerPixel = kMotionChannelsPerPixel,
): BlockMotionEstimate {
    const blocksX = Math.ceil(width / blockSize);
    const blocksY = Math.ceil(height / blockSize);
    const motions: Motion[] = [];
    const tieDistances: number[] = [];
    const distanceToTie = (motion: number): number => {
        const steps = Math.abs(motion) * stepsPerPixel;
        return Math.abs(steps - Math.floor(steps) - 0.5);
    };
    const quantise = (motion: number): number => (Math.sign(motion) * Math.floor(Math.abs(motion) * stepsPerPixel + 0.5)) / stepsPerPixel;
    for (let blockY = 0; blockY < blocksY; blockY++) {
        for (let blockX = 0; blockX < blocksX; blockX++) {
            let sumX = 0;
            let sumY = 0;
            let count = 0;
            for (let y = blockY * blockSize; y < Math.min((blockY + 1) * blockSize, height); y++) {
                for (let x = blockX * blockSize; x < Math.min((blockX + 1) * blockSize, width); x++) {
                    sumX += motionVectors[(y * width + x) * channelsPerPixel]!;
                    sumY += motionVectors[(y * width + x) * channelsPerPixel + 1]!;
                    count++;
                }
            }
            const meanMotion: Motion = [(sumX / count) * width, (sumY / count) * height];
            motions.push([quantise(meanMotion[0]), quantise(meanMotion[1])]);
            tieDistances.push(Math.min(distanceToTie(meanMotion[0]), distanceToTie(meanMotion[1])));
        }
    }
    return {
        motionOfBlock: (blockX, blockY) => motions[blockY * blocksX + blockX]!,
        tieDistanceOfBlock: (blockX, blockY) => tieDistances[blockY * blocksX + blockX]!,
        tieDistance: Math.min(...tieDistances),
    };
}

/**
 * Expected P-frame with full-pixel block motion: reference(clamp(p + motion(block(p)))) with edge replication and the
 * current source's alpha, exactly as BlockMotionDatamosh.cs.slang predicts with residual 0 and no refresh.
 */
function predictFullPixel(
    reference: Float32Array,
    source: Float32Array,
    width: number,
    height: number,
    blockSize: number,
    motionOfBlock: (blockX: number, blockY: number) => Motion,
): Float32Array {
    const predicted = new Float32Array(reference.length);
    for (let y = 0; y < height; y++) {
        for (let x = 0; x < width; x++) {
            const [motionX, motionY] = motionOfBlock(Math.floor(x / blockSize), Math.floor(y / blockSize));
            const referenceX = Math.min(Math.max(x + motionX, 0), width - 1);
            const referenceY = Math.min(Math.max(y + motionY, 0), height - 1);
            const [red, green, blue] = pixelAt(reference, width, referenceX, referenceY);
            const alpha = source[(y * width + x) * kChannelsPerPixel + 3]!;
            predicted.set([red, green, blue, alpha], (y * width + x) * kChannelsPerPixel);
        }
    }
    return predicted;
}

/** Expected P-frame for one block motion shared by the whole image. */
function predictUniform(reference: Float32Array, source: Float32Array, width: number, height: number, motion: Motion): Float32Array {
    return predictFullPixel(reference, source, width, height, kBlockSize, () => motion);
}

/** True when `action` throws. */
function throws(action: () => void): boolean {
    try {
        action();
        return false;
    } catch {
        return true;
    }
}

gpuTest("BlockMotionDatamosh.intraFramesCopySourceExactly", async ({ device }) => {
    const moving = uniformMotionVectors(kWidth, kHeight, [3, 0]);
    await withFixture(device, kWidth, kHeight, { keyframes: [3], keyframeInterval: 5 }, async (fixture) => {
        for (let frameIndex = 0; frameIndex <= 6; frameIndex++) {
            const source = coordinateImage(kWidth, kHeight, frameIndex, 0.25 + frameIndex / 16);
            const output = await fixture.render(frameIndex, source, moving);
            // Frame 0 follows a reset, frame 3 is listed and frame 5 is on the interval.
            const isIntraFrame = frameIndex === 0 || frameIndex === 3 || frameIndex === 5;
            expectEq(bitwiseEqual(output, source), isIntraFrame, `frame ${frameIndex} is ${isIntraFrame ? "an I-frame" : "a P-frame"}`);
        }
    });
});

gpuTest("BlockMotionDatamosh.zeroMotionFreezesKeyframe", async ({ device }) => {
    const still = uniformMotionVectors(kWidth, kHeight, [0, 0]);
    const keyframe = coordinateImage(kWidth, kHeight, 0, 1);
    await withFixture(device, kWidth, kHeight, { residual: 0 }, async (fixture) => {
        await fixture.render(0, keyframe, still);
        for (let frameIndex = 1; frameIndex <= 4; frameIndex++) {
            const newShot = solidImage(kWidth, kHeight, [0.9, 0.1, 0.05, frameIndex / 8]);
            const output = await fixture.render(frameIndex, newShot, still);
            expectArrayEq(
                output,
                predictUniform(keyframe, newShot, kWidth, kHeight, [0, 0]),
                `frame ${frameIndex} keeps the keyframe colour`,
            );
        }
    });
});

gpuTest("BlockMotionDatamosh.uniformMotionMovesContentByWholePixels", async ({ device }) => {
    // Content moving by (2.25, -1.25) px per frame quantises to (2, -1): a P-frame motion vector of (-2, +1).
    const velocity: Motion = [2.25, -1.25];
    const motionVectors = uniformMotionVectors(kWidth, kHeight, velocity);
    const quantisedBlockMotion: Motion = [-2, 1];
    await withFixture(device, kWidth, kHeight, {}, async (fixture) => {
        let expected: Float32Array = coordinateImage(kWidth, kHeight);
        await fixture.render(0, expected, motionVectors);
        let output: Float32Array = expected;
        for (let frameIndex = 1; frameIndex <= 3; frameIndex++) {
            const source = coordinateImage(kWidth, kHeight, frameIndex, frameIndex / 4);
            output = await fixture.render(frameIndex, source, motionVectors);
            expected = predictUniform(expected, source, kWidth, kHeight, quantisedBlockMotion);
            expectArrayEq(output, expected, `frame ${frameIndex} with edge replication and src alpha`);
        }
        // Direction check in words: the keyframe pixel (10, 12) moved right by 2 and up by 1 per frame.
        const [red, green, , alpha] = pixelAt(output, kWidth, 16, 9);
        expectEq([red, green], [10, 12], "keyframe pixel (10, 12) is found at (16, 9) after three frames");
        expectEq(alpha, 3 / 4, "alpha follows the current source");
    });
});

gpuTest("BlockMotionDatamosh.subPixelPrecisionInterpolatesReference", async ({ device }) => {
    const cases: { precision: string; velocityX: number; expectedShift: number }[] = [
        { precision: "FullPixel", velocityX: 0.75, expectedShift: 1 },
        { precision: "HalfPixel", velocityX: 0.5, expectedShift: 0.5 },
        { precision: "QuarterPixel", velocityX: 0.25, expectedShift: 0.25 },
    ];
    for (const { precision, velocityX, expectedShift } of cases) {
        await withFixture(device, kWidth, kHeight, { motionPrecision: precision }, async (fixture) => {
            const keyframe = coordinateImage(kWidth, kHeight);
            const motionVectors = uniformMotionVectors(kWidth, kHeight, [velocityX, 0]);
            await fixture.render(0, keyframe, motionVectors);
            const output = await fixture.render(1, keyframe, motionVectors);
            for (let y = 0; y < kHeight; y++) {
                for (let x = 0; x < kWidth; x++) {
                    // Red is the source x, so a bilinear prediction of a moved ramp reads x - shift (clamped at the edge).
                    const [red, green] = pixelAt(output, kWidth, x, y);
                    expectEq([red, green], [Math.max(x - expectedShift, 0), y], `${precision} pixel (${x}, ${y})`);
                }
            }
        });
    }
});

gpuTest("BlockMotionDatamosh.gradientMotionIsConstantPerBlock", async ({ device }) => {
    // 50x30 with 8-pixel blocks leaves partial blocks on the right (2 px) and bottom (6 px) edges.
    const width = 50;
    const height = 30;
    const motionVectors = motionVectorsForVelocity(width, height, (x, y) => [0.11 * x + 0.3, -0.07 * y]);
    const { motionOfBlock, tieDistance } = estimateBlockMotion(motionVectors, width, height, kBlockSize, 1);
    expectEq(tieDistance > kMinimumTieDistance, true, `fixture block means avoid rounding ties (distance ${tieDistance})`);
    const distinctMotions = new Set<string>();
    for (let blockX = 0; blockX < Math.ceil(width / kBlockSize); blockX++) distinctMotions.add(motionOfBlock(blockX, 0).join());
    expectEq(distinctMotions.size >= 3, true, "the gradient yields visibly different block motions");

    await withFixture(device, width, height, {}, async (fixture) => {
        const keyframe = coordinateImage(width, height);
        await fixture.render(0, keyframe, motionVectors);
        const output = await fixture.render(1, keyframe, motionVectors);
        expectArrayEq(output, predictFullPixel(keyframe, keyframe, width, height, kBlockSize, motionOfBlock), "per-block motion");
        // Inside one block every pixel moved by the same amount, even though mvec differs from pixel to pixel.
        const [firstRed] = pixelAt(output, width, 17, 9);
        const [lastRed] = pixelAt(output, width, 22, 14);
        expectEq(firstRed - 17, lastRed - 22, "two pixels of block (2, 1) share one motion");
    });
});

gpuTest("BlockMotionDatamosh.seededIntraRefreshIsRepeatable", async ({ device }) => {
    const refreshProbability = 0.35;
    const still = uniformMotionVectors(kWidth, kHeight, [0, 0]);
    const oldShot = solidImage(kWidth, kHeight, [0.2, 0.3, 0.4, 1]);
    const newShot = solidImage(kWidth, kHeight, [0.9, 0.1, 0.05, 0.5]);
    const blocksX = kWidth / kBlockSize;
    const blockCount = blocksX * (kHeight / kBlockSize);

    /** Frame 1 of a refresh run: refreshed blocks show the new shot, the others keep the old shot's colour. */
    const renderRefreshFrame = async (seed: number): Promise<Float32Array> => {
        let output: Float32Array = new Float32Array();
        await withFixture(device, kWidth, kHeight, { refreshProbability, seed }, async (fixture) => {
            await fixture.render(0, oldShot, still);
            output = await fixture.render(1, newShot, still);
        });
        return output;
    };
    const refreshedBlocks = (seed: number): boolean[] =>
        Array.from({ length: blockCount }, (_, blockIndex) => isIntraRefreshedBlock(seed, 1, blockIndex, refreshProbability));

    const firstSeed = 11;
    const otherSeed = 12;
    const refreshed = refreshedBlocks(firstSeed);
    const refreshedCount = refreshed.filter(Boolean).length;
    expectEq(refreshedCount > 0 && refreshedCount < blockCount, true, `fixture refreshes some but not all blocks (${refreshedCount})`);

    const output = await renderRefreshFrame(firstSeed);
    for (let y = 0; y < kHeight; y++) {
        for (let x = 0; x < kWidth; x++) {
            const blockIndex = Math.floor(y / kBlockSize) * blocksX + Math.floor(x / kBlockSize);
            const [red, green, blue] = refreshed[blockIndex] ? [0.9, 0.1, 0.05] : [0.2, 0.3, 0.4];
            expectArrayEq(
                pixelAt(output, kWidth, x, y),
                [Math.fround(red), Math.fround(green), Math.fround(blue), 0.5],
                `pixel (${x}, ${y})`,
            );
        }
    }
    expectEq(bitwiseEqual(await renderRefreshFrame(firstSeed), output), true, "the same seed refreshes the same blocks");
    expectEq(refreshedBlocks(otherSeed).join() !== refreshed.join(), true, "another seed draws another block set");
    expectEq(bitwiseEqual(await renderRefreshFrame(otherSeed), output), false, "another seed renders differently");
});

gpuTest("BlockMotionDatamosh.residualAndBlockSizeApplyLive", async ({ device }) => {
    const motionVectors = uniformMotionVectors(kWidth, kHeight, [2, 0]);
    const shiftLeftByTwo: Motion = [-2, 0];
    await withFixture(device, kWidth, kHeight, { residual: 1 }, async (fixture) => {
        let output: Float32Array = new Float32Array();
        for (let frameIndex = 0; frameIndex <= 2; frameIndex++) {
            const source = coordinateImage(kWidth, kHeight, frameIndex, 1);
            output = await fixture.render(frameIndex, source, motionVectors);
            expectEq(bitwiseEqual(output, source), true, `residual 1: frame ${frameIndex} is the clean source`);
        }

        fixture.pass.setProperties(new Properties({ residual: 0.5 }));
        const source = coordinateImage(kWidth, kHeight, 3, 1);
        const prediction = predictUniform(output, source, kWidth, kHeight, shiftLeftByTwo);
        const halfway = prediction.map((value, index) => (value + source[index]!) / 2);
        output = await fixture.render(3, source, motionVectors);
        expectArrayClose(output, halfway, kBlendTolerance, "residual 0.5 averages prediction and source");

        // A block size change re-estimates on the new grid without resetting the moshed picture.
        fixture.pass.setProperties(new Properties({ residual: 0, blockSize: 16 }));
        const expected = predictUniform(output, source, kWidth, kHeight, shiftLeftByTwo);
        output = await fixture.render(4, source, motionVectors);
        expectArrayEq(output, expected, "residual 0 and 16-pixel blocks continue the mosh");
        const historyTexels = kWidth * kHeight + (kWidth / 16) * (kHeight / 16);
        expectEq(fixture.pass.allocatedHistoryBytes, historyTexels * kHistoryTexelBytes * kHistorySlots, "rings follow the new block grid");
    });
});

gpuTest("BlockMotionDatamosh.motionHoldReappliesHeldField", async ({ device }) => {
    // Block motion vectors point back into the reference picture, opposite to the content's movement.
    const rightByThree: Motion = [-3, 0];
    const downByTwo: Motion = [0, -2];
    const movingRight = uniformMotionVectors(kWidth, kHeight, [3, 0]);
    const movingDown = uniformMotionVectors(kWidth, kHeight, [0, 2]);
    // Hold 2: each estimated field is applied on the next two frames as well; keyframe 6 restarts the phase.
    const frames: { motionVectors: Float32Array; appliedMotion: Motion | null }[] = [
        { motionVectors: movingRight, appliedMotion: null },
        { motionVectors: movingRight, appliedMotion: rightByThree },
        { motionVectors: movingDown, appliedMotion: rightByThree },
        { motionVectors: movingDown, appliedMotion: rightByThree },
        { motionVectors: movingDown, appliedMotion: downByTwo },
        { motionVectors: movingRight, appliedMotion: downByTwo },
        { motionVectors: movingDown, appliedMotion: null },
        { motionVectors: movingRight, appliedMotion: rightByThree },
    ];
    await withFixture(device, kWidth, kHeight, { motionHoldFrames: 2, keyframes: [6] }, async (fixture) => {
        let expected: Float32Array = new Float32Array();
        for (const [frameIndex, { motionVectors, appliedMotion }] of frames.entries()) {
            const source = coordinateImage(kWidth, kHeight, frameIndex, 1);
            const output = await fixture.render(frameIndex, source, motionVectors);
            expected = appliedMotion ? predictUniform(expected, source, kWidth, kHeight, appliedMotion) : source;
            expectArrayEq(output, expected, `frame ${frameIndex}`);
        }
    });
});

gpuTest("BlockMotionDatamosh.seekRendersIntraFrame", async ({ device }) => {
    const motionVectors = uniformMotionVectors(kWidth, kHeight, [4, 0]);
    const sourceOf = (frameIndex: number): Float32Array => coordinateImage(kWidth, kHeight, frameIndex, 1);
    await withFixture(device, kWidth, kHeight, {}, async (fixture) => {
        for (let frameIndex = 0; frameIndex <= 2; frameIndex++) await fixture.render(frameIndex, sourceOf(frameIndex), motionVectors);
        expectEq(bitwiseEqual(await fixture.render(9, sourceOf(9), motionVectors), sourceOf(9)), true, "a jump forward is an I-frame");
        const pFrame = await fixture.render(10, sourceOf(10), motionVectors);
        expectArrayEq(
            pFrame,
            predictUniform(sourceOf(9), sourceOf(10), kWidth, kHeight, [-4, 0]),
            "the next frame moshes from the seek target",
        );
        expectEq(bitwiseEqual(await fixture.render(10, sourceOf(10), motionVectors), sourceOf(10)), true, "re-rendering a frame is a seek");
        expectEq(bitwiseEqual(await fixture.render(4, sourceOf(4), motionVectors), sourceOf(4)), true, "a jump back is an I-frame");
    });
});

gpuTest("BlockMotionDatamosh.coldAndReplayedFramesAreBitwiseEqual", async ({ device }) => {
    // Every feature on: sub-pixel blends, residual, seeded refresh, motion hold and a listed keyframe.
    const recipe: Record<string, PropertyValue> = {
        motionPrecision: "QuarterPixel",
        residual: 0.125,
        refreshProbability: 0.2,
        seed: 5,
        motionHoldFrames: 1,
        keyframes: [4],
    };
    const frameCount = 7;
    const keyframe = 4;
    /** A time-varying textured source and swirling motion; `shot` changes the content entirely. */
    const inputsOf = (frameIndex: number, shot = 0): [Float32Array, Float32Array] => {
        const source = new Float32Array(kWidth * kHeight * kChannelsPerPixel);
        for (let pixel = 0; pixel < kWidth * kHeight; pixel++) {
            const x = pixel % kWidth;
            const y = Math.floor(pixel / kWidth);
            const phase = 0.3 * x + 0.2 * y + frameIndex + 7 * shot;
            source.set(
                [Math.sin(phase) * 2 + 2, Math.cos(phase * 1.3) + 1, ((x ^ y) & 7) / 7, 0.5 + (x % 2) / 4],
                pixel * kChannelsPerPixel,
            );
        }
        const angularSpeed = 0.05 + 0.01 * frameIndex + 0.03 * shot;
        const motionVectors = motionVectorsForVelocity(kWidth, kHeight, (x, y) => [
            -(y - kHeight / 2) * angularSpeed,
            (x - kWidth / 2) * angularSpeed,
        ]);
        return [source, motionVectors];
    };
    const renderSequence = async (fixture: DatamoshFixture, first: number, shot = 0): Promise<Float32Array[]> => {
        const outputs: Float32Array[] = [];
        for (let frameIndex = first; frameIndex < frameCount; frameIndex++)
            outputs.push(await fixture.render(frameIndex, ...inputsOf(frameIndex, shot)));
        return outputs;
    };
    const renderCold = async (): Promise<Float32Array[]> => {
        let outputs: Float32Array[] = [];
        await withFixture(device, kWidth, kHeight, recipe, async (fixture) => {
            outputs = await renderSequence(fixture, 0);
        });
        return outputs;
    };

    // As in fx-helpers.coldVsConsecutive, a frame counts as equal when it matches either the cold render before or
    // after the replays: drivers may swap in a re-optimised pipeline whose float results differ in the last bit.
    const coldBefore = await renderCold();
    const replays: { label: string; firstFrame: number; outputs: Float32Array[] }[] = [];
    await withFixture(device, kWidth, kHeight, recipe, async (fixture) => {
        await renderSequence(fixture, 0, 1);
        resetGraphHistory(fixture.graph);
        replays.push({ label: "after resetHistory()", firstFrame: 0, outputs: await renderSequence(fixture, 0) });
        replays.push({ label: "after a seek back to frame 0", firstFrame: 0, outputs: await renderSequence(fixture, 0) });
    });
    await withFixture(device, kWidth, kHeight, recipe, async (fixture) => {
        replays.push({ label: `cold from keyframe ${keyframe}`, firstFrame: keyframe, outputs: await renderSequence(fixture, keyframe) });
    });
    const coldAfter = await renderCold();

    expectEq(bitwiseEqual(coldBefore[frameCount - 1]!, inputsOf(frameCount - 1)[0]), false, "the sequence is actually moshed");
    for (const { label, firstFrame, outputs } of replays) {
        for (const [offset, output] of outputs.entries()) {
            const frameIndex = firstFrame + offset;
            const matchesCold = bitwiseEqual(output, coldBefore[frameIndex]!) || bitwiseEqual(output, coldAfter[frameIndex]!);
            expectEq(matchesCold, true, `${label}: frame ${frameIndex} equals the cold render bit for bit`);
        }
    }
});

gpuTest("BlockMotionDatamosh.resizeResetsHistory", async ({ device }) => {
    await withFixture(device, kWidth, kHeight, {}, async (fixture) => {
        const motion = uniformMotionVectors(kWidth, kHeight, [1, 1]);
        await fixture.render(0, coordinateImage(kWidth, kHeight, 0), motion);
        await fixture.render(1, coordinateImage(kWidth, kHeight, 1), motion);
        const blockGridTexels = (kWidth / kBlockSize) * (kHeight / kBlockSize);
        const historyBytes = (kWidth * kHeight + blockGridTexels) * kHistoryTexelBytes * kHistorySlots;
        expectEq(fixture.pass.allocatedHistoryBytes, historyBytes, "output and block-motion rings");

        const width = 48;
        const height = 40;
        fixture.resize(width, height);
        const resizedMotion = uniformMotionVectors(width, height, [1, 1]);
        const source = coordinateImage(width, height, 2, 0.75);
        expectEq(
            bitwiseEqual(await fixture.render(2, source, resizedMotion), source),
            true,
            "the first frame at the new size is an I-frame",
        );
        const nextSource = coordinateImage(width, height, 3, 0.75);
        const expected = predictUniform(source, nextSource, width, height, [-1, -1]);
        expectArrayEq(await fixture.render(3, nextSource, resizedMotion), expected, "the mosh resumes at the new size");

        fixture.pass.dispose(device.renderContext);
        expectEq(fixture.pass.allocatedHistoryBytes, 0, "dispose releases both rings");
        expectEq(bitwiseEqual(await fixture.render(4, source, resizedMotion), source), true, "a disposed pass restarts with an I-frame");
    });
});

gpuTest("BlockMotionDatamosh.invalidPropertiesKeepPreviousState", ({ device }) => {
    const recipe: Record<string, PropertyValue> = {
        frameIndex: 12,
        keyframes: [40, 3, 40],
        keyframeInterval: 24,
        blockSize: 32,
        motionPrecision: "HalfPixel",
        residual: 0.25,
        refreshProbability: 0.1,
        seed: 99,
        motionHoldFrames: 3,
        cutMode: "Mosh",
    };
    const pass = new BlockMotionDatamosh(device, new Properties(recipe));
    const accepted = pass.getProperties().toJSON();
    expectEq(accepted, { ...recipe, keyframes: [3, 40] }, "keyframes are stored sorted and unique");
    expectEq(new BlockMotionDatamosh(device, pass.getProperties()).getProperties().toJSON(), accepted, "getProperties round-trips");

    const invalidUpdates: Record<string, PropertyValue>[] = [
        { blockSize: 3 },
        { blockSize: 65 },
        { blockSize: 8.5 },
        { residual: -0.1 },
        { residual: 1.5 },
        { refreshProbability: 2 },
        { seed: -1 },
        { seed: 2 ** 32 },
        { frameIndex: 1.5 },
        { motionHoldFrames: "2" },
        { keyframes: [3, -1] },
        { keyframes: 5 },
        { motionPrecision: "EighthPixel" },
        { motionPrecision: "1" },
        { cutMode: "Dissolve" },
        { blocksize: 8 },
        // Atomicity: the valid residual must not be applied when blockSize is rejected.
        { residual: 0.75, blockSize: 3 },
    ];
    for (const update of invalidUpdates) {
        expectEq(
            throws(() => pass.setProperties(new Properties(update))),
            true,
            `rejects ${JSON.stringify(update)}`,
        );
        expectEq(pass.getProperties().toJSON(), accepted, `state unchanged after ${JSON.stringify(update)}`);
    }
});

gpuTest("BlockMotionDatamosh.moshCutModeCarriesPictureAcrossCameraReset", async ({ device }) => {
    // A scene only provides the camera whose history reset marks the cut; the pass reads the synthetic inputs.
    const scene = makeScene(device);
    const size = 128;
    const oldShot = new Float32Array(size * size * kChannelsPerPixel);
    for (let pixel = 0; pixel < size * size; pixel++) {
        const stripe = Math.floor((pixel % size) / 8) % 3;
        const checker = (Math.floor(pixel / size / 8) + Math.floor((pixel % size) / 8)) % 2;
        oldShot.set(
            [stripe === 0 ? 1 : 0.1, stripe === 1 ? 0.9 : 0.1 + 0.4 * checker, stripe === 2 ? 1 : 0.15, 1],
            pixel * kChannelsPerPixel,
        );
    }
    const newShot = solidImage(size, size, [0.05, 0.05, 0.08, 1]);
    const still = uniformMotionVectors(size, size, [0, 0]);
    // The new shot swirls around the image centre: its motion pushes the old shot's stripes around.
    const angularSpeed = 0.12;
    const swirl = motionVectorsForVelocity(size, size, (x, y) => [-(y - size / 2) * angularSpeed, (x - size / 2) * angularSpeed]);

    for (const cutMode of ["Keyframe", "Mosh"]) {
        await withFixture(device, size, size, { cutMode, blockSize: 8 }, async (fixture) => {
            fixture.graph.setScene(scene);
            await fixture.render(1, oldShot, still);
            const lastOldShotFrame = await fixture.render(2, oldShot, still);
            scene.camera.resetHistory();
            // The first frame of a new shot has no motion: a deleted I-frame shows the old picture unchanged.
            const cutFrame = await fixture.render(3, newShot, still);
            if (cutMode === "Keyframe") {
                expectEq(bitwiseEqual(cutFrame, newShot), true, "Keyframe mode: the cut is a clean I-frame");
                return;
            }
            expectArrayEq(
                cutFrame,
                predictUniform(lastOldShotFrame, newShot, size, size, [0, 0]),
                "Mosh mode: the old picture survives the cut",
            );
            let output = cutFrame;
            for (let frameIndex = 4; frameIndex <= 11; frameIndex++) output = await fixture.render(frameIndex, newShot, swirl);
            expectEq(bitwiseEqual(output, cutFrame), false, "the new shot's motion moves the old pixels");
            const visible = Array.from(output, (value) => Math.round(Math.min(Math.max(value, 0), 1) * 255));
            await saveArtifact("block-motion-datamosh-across-cut", visible, size, size, false);
        });
    }
});

gpuTest("BlockMotionDatamosh.gbufferMotionVectorsPredictSceneMotion", async ({ device }) => {
    // End to end with the real producer: GBufferRaster's RG32Float mvec drives the pass. The source is G.posW, because a
    // static surface keeps its world position from frame to frame: correct motion compensation nearly reproduces the
    // next frame, while motion in the opposite direction roughly doubles the change.
    const size = 64;
    const blockSize = 4;
    // World units the camera slides along x per frame: about 3.5 px of screen motion at this size and distance.
    const panPerFrame = 0.3;
    // Measured on vp12: the prediction leaves ~14% of the change and the flipped direction ~190%.
    const maximumResidualShare = 0.5;
    const scene = makeScene(device);
    await warmUp(device, scene);
    /** A camera looking down on both boxes, translated (position and target together) by `offsetX`. */
    const placeCamera = (offsetX: number): void => {
        scene.camera.setPosition(new float3(0.2 + offsetX, 3.6, 2.6));
        scene.camera.setTarget(new float3(0.2 + offsetX, 0, -0.6));
        scene.camera.setUpVector(new float3(0, 1, 0));
        scene.camera.setAspectRatio(1);
    };
    placeCamera(0);
    scene.camera.resetHistory();
    const graph = buildGraph(
        device,
        scene,
        [["BlockMotionDatamosh", "D", { blockSize }]],
        [
            ["G.posW", "D.src"],
            ["G.mvec", "D.mvec"],
        ],
        ["D.dst", "G.mvec"],
        size,
        size,
    );
    const pass = graph.getPass("D") as BlockMotionDatamosh;
    const renderFrame = async (
        frameIndex: number,
    ): Promise<{ output: Float32Array; source: Float32Array; motionVectors: Float32Array }> => {
        placeCamera(panPerFrame * frameIndex);
        pass.setProperties(new Properties({ frameIndex }));
        graph.execute(device.renderContext);
        return {
            output: await read(device, graph.getOutput("D.dst")!),
            source: await read(device, graph.getOutput("G.posW")!),
            motionVectors: await read(device, graph.getOutput("G.mvec")!),
        };
    };
    try {
        const keyframe = await renderFrame(0);
        expectEq(bitwiseEqual(keyframe.output, keyframe.source), true, "frame 0 is an I-frame");
        const next = await renderFrame(1);
        const motionChannels = next.motionVectors.length / (size * size);
        const estimate = estimateBlockMotion(next.motionVectors, size, size, blockSize, 1, motionChannels);
        const expected = predictFullPixel(keyframe.output, next.source, size, size, blockSize, estimate.motionOfBlock);
        let comparedPixels = 0;
        for (let y = 0; y < size; y++) {
            for (let x = 0; x < size; x++) {
                if (estimate.tieDistanceOfBlock(Math.floor(x / blockSize), Math.floor(y / blockSize)) <= kMinimumTieDistance) continue;
                comparedPixels++;
                expectArrayEq(
                    pixelAt(next.output, size, x, y),
                    pixelAt(expected, size, x, y),
                    `pixel (${x}, ${y}) matches the CPU prediction`,
                );
            }
        }
        expectEq(comparedPixels > 0.9 * size * size, true, `most blocks are away from rounding ties (${comparedPixels} px)`);

        const flippedMotion = (blockX: number, blockY: number): Motion => {
            const [motionX, motionY] = estimate.motionOfBlock(blockX, blockY);
            return [-motionX, -motionY];
        };
        const flipped = predictFullPixel(keyframe.output, next.source, size, size, blockSize, flippedMotion);
        const colorDifference = (first: Float32Array, second: Float32Array): number => {
            let sum = 0;
            for (let index = 0; index < first.length; index++)
                if (index % kChannelsPerPixel !== 3) sum += Math.abs(first[index]! - second[index]!);
            return sum;
        };
        const sceneChange = colorDifference(keyframe.source, next.source);
        const predictionError = colorDifference(next.output, next.source);
        const flippedError = colorDifference(flipped, next.source);
        console.error(
            `# datamosh e2e: scene change ${sceneChange.toFixed(1)}, prediction ${predictionError.toFixed(1)}, flipped ${flippedError.toFixed(1)}`,
        );
        expectEq(predictionError < maximumResidualShare * sceneChange, true, "block motion follows the scene's real motion");
        expectEq(flippedError > sceneChange, true, "negative control: the opposite direction makes the prediction worse");
    } finally {
        pass.dispose(device.renderContext);
    }
});
