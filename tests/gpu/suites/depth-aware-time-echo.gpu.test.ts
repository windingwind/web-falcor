/**
 * DepthAwareTimeEcho tests on a synthetic world: a background wall, a moving subject card and an optional occluder
 * card, ray-traced on the CPU with the scene camera's own view rows. The traced color, world position and subject
 * mask are the pass inputs; a CPU reference of the composite (depth test, far-to-near blending) is the expectation.
 */
import {
    Properties,
    RenderGraph,
    ResourceBindFlags,
    ResourceFormat,
    float3,
    type Device,
    type Scene,
    type Texture,
} from "@web-falcor/falcor";
import { DepthAwareTimeEcho } from "@web-falcor/render-passes";
import { gpuTest, expectEq } from "../harness/registry.js";
import { bitwiseEqual, camInfo, makeScene, read, type V3 } from "./stylize-helpers.js";

// Large enough that a 0.8 m card at 4 m covers about 14 x 14 pixels.
const kWidth = 128;
const kHeight = 80;
const kWallDistance = 10;
// Colors exactly representable in half floats, so echoes stored in RGBA16Float keep them bit for bit.
const kWallColor: V3 = [0.25, 0.25, 0.25];
const kSubjectColor: V3 = [1, 0.5, 0.25];
const kOccluderColor: V3 = [0, 0.5, 1];
// Per-frame subject colors, so a copy over the live subject is distinguishable from it.
const kSubjectColorCycle: readonly V3[] = [kSubjectColor, [0.25, 1, 0.5], [0.5, 0.25, 1]];
// float32 lerp on the GPU versus float64 on the CPU.
const kColorTolerance = 1e-5;
const kSubjectMaskCode = 1;

/** An axis-aligned card facing the camera: centre (x, y), half extents, at world z = -distance. */
interface Card {
    readonly center: readonly [number, number];
    readonly halfSize: readonly [number, number];
    readonly distance: number;
}

/** Everything that changes from frame to frame. */
interface WorldState {
    readonly cameraX: number;
    readonly subject: Card;
    readonly occluder: Card | null;
    /** Defaults to kSubjectColor. */
    readonly subjectColor?: V3;
}

/** One traced pixel; `depth` is the view depth in the camera that traced it. */
interface TracedPixel {
    readonly color: V3;
    readonly position: V3;
    readonly depth: number;
    readonly isSubject: boolean;
}

type Camera = ReturnType<typeof camInfo>;

/** A subject card of 0.8 m at 4 m (by default), sliding sideways by `step` metres per frame. */
function slidingSubject(frame: number, step: number, distance = 4): Card {
    return { center: [-1 + step * frame, 0], halfSize: [0.4, 0.4], distance };
}

function poseCamera(scene: Scene, cameraX: number): void {
    scene.camera.setPosition(new float3(cameraX, 0, 0));
    scene.camera.setTarget(new float3(cameraX, 0, -1));
    scene.camera.setUpVector(new float3(0, 1, 0));
    scene.camera.setAspectRatio(kWidth / kHeight);
}

/** View depth as EchoProjection.slang computes it: distance along the camera's view axis. */
function viewDepth(camera: Camera, position: V3): number {
    const back = camera.viewRows[2]!;
    return -(back[0]! * position[0] + back[1]! * position[1] + back[2]! * position[2] + back[3]!);
}

/** World-space direction through the centre of pixel (x, y); the inverse of EchoProjection.projectPosition. */
function pixelRay(camera: Camera, x: number, y: number): V3 {
    const tanHalfY = Math.tan(0.5 * camera.fovY);
    const tanHalfX = tanHalfY * (kWidth / kHeight);
    const deviceX = (2 * (x + 0.5)) / kWidth - 1;
    const deviceY = 1 - (2 * (y + 0.5)) / kHeight;
    const [right, up, back] = camera.viewRows as [number[], number[], number[]];
    return [0, 1, 2].map((axis) => deviceX * tanHalfX * right[axis]! + deviceY * tanHalfY * up[axis]! - back[axis]!) as V3;
}

/** Distance along `direction` to the card, or Infinity when the ray misses it. */
function hitCard(origin: V3, direction: V3, card: Card): number {
    const distance = (-card.distance - origin[2]) / direction[2];
    if (!(distance > 0)) return Infinity;
    const x = origin[0] + distance * direction[0] - card.center[0];
    const y = origin[1] + distance * direction[1] - card.center[1];
    return Math.abs(x) <= card.halfSize[0] && Math.abs(y) <= card.halfSize[1] ? distance : Infinity;
}

/** Traces every pixel against the occluder, the subject and the wall; nearest hit wins. */
function traceFrame(camera: Camera, state: WorldState): TracedPixel[] {
    const origin = camera.pos;
    const wall: Card = { center: [0, 0], halfSize: [Infinity, Infinity], distance: kWallDistance };
    const pixels: TracedPixel[] = [];
    for (let y = 0; y < kHeight; y++) {
        for (let x = 0; x < kWidth; x++) {
            const direction = pixelRay(camera, x, y);
            const candidates: [number, V3, boolean][] = [
                [hitCard(origin, direction, wall), kWallColor, false],
                [hitCard(origin, direction, state.subject), state.subjectColor ?? kSubjectColor, true],
            ];
            if (state.occluder) candidates.push([hitCard(origin, direction, state.occluder), kOccluderColor, false]);
            const [distance, color, isSubject] = candidates.reduce((nearest, candidate) =>
                candidate[0] < nearest[0] ? candidate : nearest,
            );
            const position = [0, 1, 2].map((axis) => origin[axis]! + distance * direction[axis]!) as V3;
            pixels.push({ color, position, depth: viewDepth(camera, position), isSubject });
        }
    }
    return pixels;
}

/** The subject as a camera at `cameraX` sees it after it moved to `subject` (an ideal world-anchored echo). */
function traceSubjectOnly(camera: Camera, subject: Card): (TracedPixel | null)[] {
    return traceFrame(camera, { cameraX: camera.pos[0], subject, occluder: null }).map((pixel) => (pixel.isSubject ? pixel : null));
}

/** Echo samples per pixel for one slot, already in the current view, with the slot's opacity. */
interface EchoLayer {
    readonly samples: readonly (TracedPixel | null)[];
    readonly opacity: number;
}

/** CPU reference of TimeEchoComposite with tint strength 0: depth test, then far-to-near blending. */
function referenceComposite(live: readonly TracedPixel[], layers: readonly EchoLayer[], depthBias: number): Float32Array {
    const output = new Float32Array(kWidth * kHeight * 4);
    live.forEach((pixel, index) => {
        const visible = layers
            .map((layer) => ({ sample: layer.samples[index], opacity: layer.opacity }))
            .filter(({ sample, opacity }) => sample && opacity > 0 && sample.depth + depthBias < pixel.depth)
            .sort((a, b) => b.sample!.depth - a.sample!.depth);
        const color = [...pixel.color];
        for (const { sample, opacity } of visible) {
            for (let channel = 0; channel < 3; channel++) color[channel]! += (sample!.color[channel]! - color[channel]!) * opacity;
        }
        output.set([color[0]!, color[1]!, color[2]!, 1], index * 4);
    });
    return output;
}

/** Screen-anchored echo of a captured frame: the captured subject pixels at their captured depth. */
function screenLayer(captured: readonly TracedPixel[], opacity: number): EchoLayer {
    return { samples: captured.map((pixel) => (pixel.isSubject ? pixel : null)), opacity };
}

/** Pass under test in a one-pass graph; inputs are uploaded per frame. */
class EchoFixture {
    readonly graph: RenderGraph;
    readonly pass: DepthAwareTimeEcho;
    private mInputs: Texture[] = [];

    constructor(
        private readonly mDevice: Device,
        readonly scene: Scene,
        properties: Record<string, unknown>,
    ) {
        this.pass = new DepthAwareTimeEcho(mDevice, new Properties(properties as never));
        this.graph = new RenderGraph(mDevice, "TimeEchoTest");
        this.graph.onResize(kWidth, kHeight);
        this.graph.addPass(this.pass, "Echo");
        this.graph.markOutput("Echo.dst");
        this.graph.setScene(scene);
    }

    /** Poses the camera, traces and uploads the inputs, executes, and returns the traced live frame and output. */
    async render(state: WorldState): Promise<{ live: TracedPixel[]; output: Float32Array; source: Float32Array }> {
        poseCamera(this.scene, state.cameraX);
        const live = traceFrame(camInfo(this.scene), state);
        const source = new Float32Array(live.flatMap((pixel) => [...pixel.color, 1]));
        const position = new Float32Array(live.flatMap((pixel) => [...pixel.position, 1]));
        const mask = new Float32Array(live.flatMap((pixel) => [pixel.isSubject ? kSubjectMaskCode : 0, 0, 0, 1]));
        this.releaseInputs();
        this.mInputs = [source, position, mask].map((data) => this.upload(data));
        this.graph.setInput("Echo.src", this.mInputs[0]!);
        this.graph.setInput("Echo.posW", this.mInputs[1]!);
        this.graph.setInput("Echo.subjectMask", this.mInputs[2]!);
        this.graph.execute(this.mDevice.renderContext);
        return { live, output: await read(this.mDevice, this.graph.getOutput("Echo.dst")!), source };
    }

    dispose(): void {
        this.pass.dispose(this.mDevice.renderContext);
        this.releaseInputs();
    }

    private upload(data: Float32Array): Texture {
        return this.mDevice.createTexture2D(kWidth, kHeight, ResourceFormat.RGBA32Float, 1, 1, data, ResourceBindFlags.ShaderResource);
    }

    private releaseInputs(): void {
        this.mDevice.renderContext.submit();
        for (const texture of this.mInputs) texture.destroy();
        this.mInputs = [];
    }
}

/** Largest per-channel difference at one pixel of two RGBA readbacks. */
function pixelError(actual: Float32Array, expected: Float32Array, pixel: number): number {
    let worst = 0;
    for (let channel = 0; channel < 3; channel++) {
        worst = Math.max(worst, Math.abs(actual[pixel * 4 + channel]! - expected[pixel * 4 + channel]!));
    }
    return worst;
}

/** Largest per-channel difference over the pixels where `include` holds. */
function maxColorError(actual: Float32Array, expected: Float32Array, include: (pixel: number) => boolean = () => true): number {
    let worst = 0;
    for (let pixel = 0; pixel < kWidth * kHeight; pixel++) {
        if (include(pixel)) worst = Math.max(worst, pixelError(actual, expected, pixel));
    }
    return worst;
}

/** Number of pixels whose color differs from `reference` by more than the tolerance. */
function changedPixels(actual: Float32Array, reference: Float32Array): number {
    let count = 0;
    for (let pixel = 0; pixel < kWidth * kHeight; pixel++) {
        if (pixelError(actual, reference, pixel) > kColorTolerance) count++;
    }
    return count;
}

function throws(action: () => void): boolean {
    try {
        action();
        return false;
    } catch {
        return true;
    }
}

const kScreenEchoes = { reprojection: "Screen", tintStrength: 0, depthBias: 0.02 };

gpuTest("DepthAwareTimeEcho.firstFrameAndZeroOpacityAreExactSource", async ({ device }) => {
    const fixture = new EchoFixture(device, makeScene(device), { ...kScreenEchoes, echoSpacing: 1 });
    const silent = new EchoFixture(device, makeScene(device), { ...kScreenEchoes, echoSpacing: 1, opacity: 0 });
    try {
        const first = await fixture.render({ cameraX: 0, subject: slidingSubject(0, 0.2), occluder: null });
        expectEq(bitwiseEqual(first.output, first.source), true, "no history: the first frame is the source");
        for (let frame = 0; frame < 4; frame++) {
            const result = await silent.render({ cameraX: 0, subject: slidingSubject(frame, 0.2), occluder: null });
            expectEq(bitwiseEqual(result.output, result.source), true, `opacity 0 is the identity (frame ${frame})`);
        }
    } finally {
        fixture.dispose();
        silent.dispose();
    }
});

gpuTest("DepthAwareTimeEcho.delayedEchoesMatchReference", async ({ device }) => {
    const opacity = 0.8;
    const decay = 0.5;
    const spacing = 2;
    const fixture = new EchoFixture(device, makeScene(device), {
        ...kScreenEchoes,
        timing: "Delayed",
        echoCount: 3,
        echoSpacing: spacing,
        opacity,
        decay,
    });
    try {
        const frames: TracedPixel[][] = [];
        let last: { live: TracedPixel[]; output: Float32Array; source: Float32Array } | null = null;
        for (let frame = 0; frame <= 8; frame++) {
            last = await fixture.render({ cameraX: 0, subject: slidingSubject(frame, 0.15), occluder: null });
            frames.push(last.live);
            if (frame === 1) expectEq(bitwiseEqual(last.output, last.source), true, "no frame is old enough for echo 1 yet");
        }
        // Echo k (0-based) shows frame 8 - (k + 1) * spacing.
        const layers = [0, 1, 2].map((slot) => screenLayer(frames[8 - (slot + 1) * spacing]!, opacity * decay ** slot));
        const expected = referenceComposite(last!.live, layers, 0.02);
        const error = maxColorError(last!.output, expected);
        expectEq(error < kColorTolerance, true, `delayed echoes match the reference (max error ${error})`);
        expectEq(changedPixels(last!.output, last!.source) > 50, true, "echoes are visible");
    } finally {
        fixture.dispose();
    }
});

gpuTest("DepthAwareTimeEcho.strobeEchoesHoldSampledPoses", async ({ device }) => {
    const opacity = 0.7;
    const decay = 0.6;
    const fixture = new EchoFixture(device, makeScene(device), {
        ...kScreenEchoes,
        timing: "Strobe",
        echoCount: 2,
        echoSpacing: 3,
        opacity,
        decay,
    });
    try {
        const frames: TracedPixel[][] = [];
        for (let frame = 0; frame <= 7; frame++) {
            const result = await fixture.render({ cameraX: 0, subject: slidingSubject(frame, 0.12), occluder: null });
            frames.push(result.live);
            // Samples are taken at frames 0, 3, 6; echoes are the most recent samples before the current one.
            const samples = frame % 3 === 0 ? [frame - 3, frame - 6] : [frame - (frame % 3), frame - (frame % 3) - 3];
            const layers = samples
                .filter((sample) => sample >= 0)
                .map((sample, slot) => screenLayer(frames[sample]!, opacity * decay ** slot));
            const error = maxColorError(result.output, referenceComposite(result.live, layers, 0.02));
            expectEq(error < kColorTolerance, true, `frame ${frame} shows samples ${samples.join(",")} (max error ${error})`);
        }
    } finally {
        fixture.dispose();
    }
});

gpuTest("DepthAwareTimeEcho.depthDecidesOcclusion", async ({ device }) => {
    // The subject recedes from 3 m to 5 m while sliding, so older (nearer) copies cover the live subject. A card at
    // 2 m appears in the last frames over the oldest copy's position: live geometry must hide echoes captured before
    // it existed, while the live subject beside it stays covered by the nearer copy.
    const occluder: Card = { center: [-0.63, 0], halfSize: [0.09, 1], distance: 2 };
    const kOccluderFirstFrame = 5;
    const opacity = 0.75;
    const fixture = new EchoFixture(device, makeScene(device), { ...kScreenEchoes, echoCount: 2, echoSpacing: 2, opacity, decay: 1 });
    try {
        const frames: TracedPixel[][] = [];
        let last: { live: TracedPixel[]; output: Float32Array; source: Float32Array } | null = null;
        for (let frame = 0; frame <= 6; frame++) {
            const present = frame >= kOccluderFirstFrame ? occluder : null;
            last = await fixture.render({
                cameraX: 0,
                subject: slidingSubject(frame, 0.08, 3 + frame / 3),
                occluder: present,
                subjectColor: kSubjectColorCycle[frame % kSubjectColorCycle.length]!,
            });
            frames.push(last.live);
        }
        // Slot 0 is frame 4, slot 1 frame 2 (the oldest copy, partly behind the occluder).
        const layers = [4, 2].map((frame) => screenLayer(frames[frame]!, opacity));
        const expected = referenceComposite(last!.live, layers, 0.02);
        const error = maxColorError(last!.output, expected);
        expectEq(error < kColorTolerance, true, `depth-tested composite matches the reference (max error ${error})`);
        const occluded = last!.live.map((pixel, index) => (pixel.color === kOccluderColor ? index : -1)).filter((index) => index >= 0);
        const occluderUntouched = occluded.every((index) => pixelError(last!.output, last!.source, index) === 0);
        const echoBehindOccluder = occluded.some((index) => layers[1]!.samples[index] !== null);
        expectEq(echoBehindOccluder, true, "the fixture places a captured copy behind the new occluder");
        expectEq(occluded.length > 0 && occluderUntouched, true, "nearer live geometry hides every echo behind it");
        const liveSubjectCovered = last!.live.some(
            (pixel, index) => pixel.isSubject && pixelError(last!.output, last!.source, index) > kColorTolerance,
        );
        expectEq(liveSubjectCovered, true, "an older copy nearer to the camera covers the live subject");
    } finally {
        fixture.dispose();
    }
});

gpuTest("DepthAwareTimeEcho.worldReprojectionAnchorsEchoes", async ({ device }) => {
    // 0.3 m per frame at 4 m moves a still card by about 7.5 px, so a two-frame lag clears its 14 px width.
    const cameraStep = 0.3;
    const spacing = 2;
    const opacity = 0.8;
    const common = { tintStrength: 0, echoCount: 1, echoSpacing: spacing, opacity, depthBias: 0.02 };
    const world = new EchoFixture(device, makeScene(device), { ...common, reprojection: "World" });
    const screen = new EchoFixture(device, makeScene(device), { ...common, reprojection: "Screen" });
    try {
        // A still subject filmed by a panning camera: anchored echoes coincide with it, screen echoes lag behind.
        const still = slidingSubject(0, 0);
        let worldChanged = 0;
        let screenChanged = 0;
        for (let frame = 0; frame <= 4; frame++) {
            const state = { cameraX: cameraStep * frame, subject: still, occluder: null };
            const anchored = await world.render(state);
            const locked = await screen.render(state);
            worldChanged = changedPixels(anchored.output, anchored.source);
            screenChanged = changedPixels(locked.output, locked.source);
        }
        // Anchored echoes may touch outline pixels (each splatted texel rounds to one pixel); lagging ones show whole.
        expectEq(screenChanged > 100, true, `screen echoes lag behind the panning camera (${screenChanged} px changed)`);
        expectEq(
            worldChanged * 3 < screenChanged,
            true,
            `anchored echoes of a still subject stay hidden (${worldChanged} px changed, screen ${screenChanged})`,
        );

        // A moving subject and a moving camera: the echo is the old card seen from the new camera position.
        world.pass.resetHistory();
        let last: { live: TracedPixel[]; output: Float32Array; source: Float32Array } | null = null;
        for (let frame = 0; frame <= spacing; frame++) {
            last = await world.render({ cameraX: cameraStep * frame, subject: slidingSubject(frame, 0.25), occluder: null });
        }
        poseCamera(world.scene, cameraStep * spacing);
        const ideal = traceSubjectOnly(camInfo(world.scene), slidingSubject(0, 0.25));
        const expected = referenceComposite(last!.live, [{ samples: ideal, opacity }], 0.02);
        // Forward splats round each texel to one pixel, so compare away from the echo's outline.
        const interior = (pixel: number): boolean => {
            const x = pixel % kWidth;
            const y = Math.floor(pixel / kWidth);
            const neighbours = [pixel - 1, pixel + 1, pixel - kWidth, pixel + kWidth];
            const inside = x > 0 && y > 0 && x < kWidth - 1 && y < kHeight - 1;
            return inside && neighbours.every((neighbour) => (ideal[neighbour] !== null) === (ideal[pixel] !== null));
        };
        const error = maxColorError(last!.output, expected, interior);
        expectEq(error < kColorTolerance, true, `world echo matches the re-traced old card away from its outline (max error ${error})`);
        expectEq(ideal.filter(Boolean).length > 20, true, "the re-traced echo covers a measurable area");
    } finally {
        world.dispose();
        screen.dispose();
    }
});

gpuTest("DepthAwareTimeEcho.coldVersusReplayIsBitwise", async ({ device }) => {
    const properties = { reprojection: "World", echoCount: 3, echoSpacing: 2 };
    const shot = (frame: number): WorldState => ({ cameraX: 0.05 * frame, subject: slidingSubject(frame, 0.2), occluder: null });
    const cold = new EchoFixture(device, makeScene(device), properties);
    const reused = new EchoFixture(device, makeScene(device), properties);
    try {
        const coldFrames: Float32Array[] = [];
        for (let frame = 0; frame < 7; frame++) coldFrames.push((await cold.render(shot(frame))).output);
        // Unrelated frames first, then an explicit reset and the same shot.
        for (let frame = 0; frame < 5; frame++) await reused.render({ cameraX: 0.3, subject: slidingSubject(frame, -0.3), occluder: null });
        reused.pass.resetHistory();
        for (let frame = 0; frame < 7; frame++) {
            const replay = (await reused.render(shot(frame))).output;
            expectEq(bitwiseEqual(replay, coldFrames[frame]!), true, `replayed frame ${frame} equals the cold render`);
        }
    } finally {
        cold.dispose();
        reused.dispose();
    }
});

gpuTest("DepthAwareTimeEcho.propertiesAreAtomicAndRoundTrip", async ({ device }) => {
    const pass = new DepthAwareTimeEcho(device, new Properties({ echoCount: 5, timing: "Strobe", tint: [1, 0.5, 0.25] }));
    const before = JSON.stringify([...pass.getProperties().entries()]);
    expectEq(
        throws(() => pass.setProperties(new Properties({ echoCount: 9 }))),
        true,
        "more than eight echoes are rejected",
    );
    expectEq(
        throws(() => pass.setProperties(new Properties({ opacity: 0.5, timing: "Sideways" }))),
        true,
        "unknown enum name rejected",
    );
    expectEq(
        throws(() => pass.setProperties(new Properties({ echoes: 3 }))),
        true,
        "misspelt property rejected",
    );
    expectEq(
        throws(() => pass.setProperties(new Properties({ echoSpacing: 1.5 }))),
        true,
        "fractional spacing rejected",
    );
    expectEq(JSON.stringify([...pass.getProperties().entries()]), before, "a rejected update changes nothing");
    const copy = new DepthAwareTimeEcho(device, pass.getProperties());
    expectEq(JSON.stringify([...copy.getProperties().entries()]), before, "getProperties round-trips");
});

gpuTest("DepthAwareTimeEcho.budgetResizeAndDispose", async ({ device }) => {
    // 8 echoes x 120 frames at 128 x 80 in RGBA16Float need about 79 MB, far above a 1 MiB budget.
    const fixture = new EchoFixture(device, makeScene(device), { echoCount: 8, echoSpacing: 120, historyBudgetMiB: 1 });
    try {
        let rejected = false;
        try {
            await fixture.render({ cameraX: 0, subject: slidingSubject(0, 0.2), occluder: null });
        } catch (error) {
            rejected = String(error).includes("maxBytes");
        }
        expectEq(rejected, true, "an over-budget history is refused with the budget in the message");
        fixture.pass.setProperties(new Properties({ echoSpacing: 2, echoCount: 2, historyBudgetMiB: 64 }));
        for (let frame = 0; frame < 6; frame++) await fixture.render({ cameraX: 0, subject: slidingSubject(frame, 0.2), occluder: null });
        expectEq(fixture.pass.allocatedBytes > 0, true, "history is allocated while in use");

        fixture.graph.onResize(kWidth / 2, kHeight / 2);
        poseCamera(fixture.scene, 0);
        const half = new Float32Array((kWidth / 2) * (kHeight / 2) * 4).fill(0.5);
        const inputs = [0, 1, 2].map(() =>
            device.createTexture2D(kWidth / 2, kHeight / 2, ResourceFormat.RGBA32Float, 1, 1, half, ResourceBindFlags.ShaderResource),
        );
        fixture.graph.setInput("Echo.src", inputs[0]!);
        fixture.graph.setInput("Echo.posW", inputs[1]!);
        fixture.graph.setInput("Echo.subjectMask", inputs[2]!);
        fixture.graph.execute(device.renderContext);
        const resized = await read(device, fixture.graph.getOutput("Echo.dst")!);
        expectEq(bitwiseEqual(resized, half), true, "a resize starts a new history");
        fixture.pass.dispose(device.renderContext);
        expectEq(fixture.pass.allocatedBytes, 0, "dispose releases every owned allocation");
        for (const texture of inputs) texture.destroy();
    } finally {
        fixture.dispose();
    }
});
