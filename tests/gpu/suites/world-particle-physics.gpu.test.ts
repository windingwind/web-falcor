/** Synthetic fixed-step physics tests. State equality is checked on raw GPU bytes. */

import { Buffer, Properties, RenderGraph, createPass, type Device, type Scene } from "@web-falcor/falcor";
import { WorldParticlePhysics, decodeParticleRecords } from "@web-falcor/render-passes";
import { sampleFrame } from "../../../v2r/frame-controls.js";
import { checkPhysicsGraph } from "../../../v2r/physics-geometry.js";
import { expectEq, gpuTest } from "../harness/registry.js";
import { kPoseA, kPoseB, setPose } from "./fx-helpers.js";
import { bitwiseEqual, makeScene, read } from "./stylize-helpers.js";

const kMoveStep = 20;
const kEndStep = 36;
const kFrameSize = 96;
const kClearCenter = [0, 0.25, 3];
const kRecords = "Physics.records";
const kColor = "Draw.color";

function makeGraph(device: Device, properties: Properties, scene?: Scene) {
    const graph = new RenderGraph(device, "WorldParticlePhysics sample");
    const simulation = new WorldParticlePhysics(device, properties);
    graph.addPass(simulation, "Physics");
    graph.onResize(kFrameSize, kFrameSize);
    graph.markOutput(kRecords);
    if (scene) {
        graph.setScene(scene);
        graph.addPass(
            createPass(device, "ParticleEmitterBindings", { size: 0.11, sizeEnd: 0.11, fadeIn: 0, fadeOut: 0 }),
            "Draw",
        );
        graph.addEdge(kRecords, "Draw.records");
        graph.markOutput(kColor);
    }
    return { graph, simulation };
}

async function sample(device: Device, graph: RenderGraph, step: number, readPixels = false) {
    // Scene time and presentation index deliberately differ from the solver step.
    sampleFrame(graph, 180, undefined, step);
    graph.execute(device.renderContext);
    const resource = graph.getOutputResource(kRecords);
    if (!(resource instanceof Buffer)) throw new Error("The solver did not publish a raw record buffer.");
    const records = await device.renderContext.readBuffer(resource);
    const pixels = readPixels ? await read(device, graph.getOutput(kColor)!) : undefined;
    return { records, pixels };
}

function equalBytes(left: Uint8Array, right: Uint8Array): boolean {
    return left.length === right.length && left.every((byte, index) => byte === right[index]);
}

function firstParticle(bytes: Uint8Array) {
    return decodeParticleRecords(new Uint32Array(bytes.buffer, bytes.byteOffset, bytes.byteLength / 4), 1)[0]!;
}

function oneParticle(input: Record<string, number | number[] | boolean> = {}): Properties {
    return new Properties({
        count: 1,
        origin: [-1, 0, 0],
        originJitter: [0, 0, 0],
        velocity: [20, 0, 0],
        velocityJitter: [0, 0, 0],
        gravity: [0, 0, 0],
        baffleCenter: [0, 0, 0],
        baffleHalfExtent: [0.1, 1, 1],
        radius: 0.02,
        restitution: 0.5,
        stepSeconds: 0.1,
        ...input,
    });
}

gpuTest("WorldParticlePhysics.sweptCollisionDoesNotTunnel", async ({ device }) => {
    const { graph } = makeGraph(device, oneParticle());
    const result = firstParticle((await sample(device, graph, 1)).records);
    // Contact at x = -0.12, then -10 m/s for the remaining 0.056 seconds, plus a small separation.
    expectEq(Math.abs(result.position[0] - -0.68001) < 2e-6, true, "swept contact position");
    expectEq(result.velocity[0], -10, "reflection and restitution");
    expectEq(result.position[1], 0, "tangential position");
});

gpuTest("WorldParticlePhysics.xpbdContactLimitsTangentialSlip", async ({ device }) => {
    const { graph } = makeGraph(device, oneParticle({
        velocity: [20, 5, 0], xpbdContact: true, friction: 0.2,
    }));
    const result = firstParticle((await sample(device, graph, 1)).records);
    expectEq(Math.abs(result.velocity[0]! + 10) < 1e-5, true, "normal restitution follows the impact");
    expectEq(Math.abs(result.velocity[1]! - 1) < 1e-5, true, "friction removes four metres per second");
    expectEq(Math.abs(result.position[1]! - 0.276) < 1e-5, true, "projection acts after the swept contact");
});

gpuTest("WorldParticlePhysics.sweepsAlongAllThreeWorldAxes", async ({ device }) => {
    for (const axis of [1, 2]) {
        const origin = [0, 0, 0];
        const velocity = [0, 0, 0];
        const baffleHalfExtent = [1, 1, 1];
        origin[axis] = -1;
        velocity[axis] = 20;
        baffleHalfExtent[axis] = 0.1;
        const { graph } = makeGraph(device, oneParticle({ origin, velocity, baffleHalfExtent }));
        const result = firstParticle((await sample(device, graph, 1)).records);
        expectEq(result.velocity[axis], -10, `axis ${axis} reflection`);
        expectEq(Math.abs(result.position[axis]! - -0.68001) < 2e-6, true, `axis ${axis} contact`);
    }
});

gpuTest("WorldParticlePhysics.baffleEditChangesOutcomeBeforeTheNamedStep", async ({ device }) => {
    const { graph, simulation } = makeGraph(device, oneParticle());
    const blocked = await sample(device, graph, 1);
    simulation.scheduleBaffleMove(1, [0, 0, 3]);
    const clear = await sample(device, graph, 1);
    expectEq(firstParticle(blocked.records).velocity[0], -10, "blocked path");
    expectEq(firstParticle(clear.records).position[0], 1, "edited path");
    expectEq(firstParticle(clear.records).velocity[0], 20, "unobstructed velocity");
    expectEq(simulation.temporalState().step, 1, "replay returns the same requested step");
});

gpuTest("WorldParticlePhysics.initialOverlapUsesAStableFace", async ({ device }) => {
    const { graph } = makeGraph(
        device,
        oneParticle({
            origin: [0, 0, 0],
            velocity: [0, 0, 0],
            radius: 0,
            baffleHalfExtent: [0.5, 0.5, 0.5],
        }),
    );
    const result = firstParticle((await sample(device, graph, 1)).records);
    expectEq(Math.abs(result.position[0] - -0.50001) < 1e-6, true, "tie resolves to negative X");
    expectEq(result.position[1], 0);
    expectEq(result.position[2], 0);
});

async function checkParticleReplay(device: Device, xpbdContact: boolean) {
    const scene = makeScene(device);
    const properties = new Properties({ count: 256, seed: 719, velocity: [4.5, 1.2, 0], xpbdContact, friction: xpbdContact ? 0.2 : 0 });
    const consecutive = makeGraph(device, properties, scene);
    setPose(scene, kPoseA);
    for (let step = 0; step < kMoveStep; step++) await sample(device, consecutive.graph, step);
    consecutive.simulation.scheduleBaffleMove(kMoveStep, kClearCenter);
    for (let step = kMoveStep; step < kEndStep; step++) await sample(device, consecutive.graph, step);
    const reference = await sample(device, consecutive.graph, kEndStep, true);
    expectEq(
        reference.pixels!.some((value) => value > 0),
        true,
        "the shared sprite stage drew the simulated particles",
    );

    const skipped = makeGraph(device, properties, scene);
    skipped.simulation.scheduleBaffleMove(kMoveStep, kClearCenter);
    setPose(scene, kPoseB);
    const otherView = await sample(device, skipped.graph, kEndStep, true);
    expectEq(equalBytes(reference.records, otherView.records), true, "camera does not change physics");
    expectEq(bitwiseEqual(reference.pixels!, otherView.pixels!), false, "the camera switch changed the projection");

    setPose(scene, kPoseA);
    scene.camera.resetHistory();
    const duplicate = await sample(device, skipped.graph, kEndStep, true);
    await sample(device, skipped.graph, 7);
    const rewound = await sample(device, skipped.graph, kEndStep, true);
    const fresh = makeGraph(device, properties, scene);
    fresh.simulation.scheduleBaffleMove(kMoveStep, kClearCenter);
    const cold = await sample(device, fresh.graph, kEndStep, true);

    for (const [name, result] of [
        ["duplicate", duplicate],
        ["rewound", rewound],
        ["fresh", cold],
    ] as const) {
        expectEq(equalBytes(reference.records, result.records), true, `${name} state`);
        expectEq(bitwiseEqual(reference.pixels!, result.pixels!), true, `${name} image at the same camera`);
    }

    const unmoved = makeGraph(device, properties, scene);
    const control = await sample(device, unmoved.graph, kEndStep);
    expectEq(equalBytes(reference.records, control.records), false, "moving the baffle changed the trajectories");
}

gpuTest("WorldParticlePhysics.skipCutRewindAndFreshReplayMatchBits", ({ device }) =>
    checkParticleReplay(device, false));
gpuTest("WorldParticlePhysics.xpbdSkipCutRewindAndFreshReplayMatchBits", ({ device }) =>
    checkParticleReplay(device, true));

gpuTest("WorldParticlePhysics.sharedClockChecksPhysicalSeconds", async ({ device }) => {
    const graph = {
        passes: [{ id: "Physics", type: "WorldParticlePhysics", params: { count: 2, stepSeconds: 0.02 } }],
        edges: [],
        outputs: [kRecords],
    };
    const legacy = await checkPhysicsGraph(device, graph, { finalStep: 8, fps: 50 });
    const shared = await checkPhysicsGraph(device, graph, {
        finalStep: 8, fps: 24, clock: { units: "SI", stepSeconds: 0.02 }, sampleSteps: [0, 3, 6],
    });
    expectEq(shared.replayExact, true);
    expectEq(shared.sha256[kRecords], legacy.sha256[kRecords], "presentation fps leaves physical state unchanged");
    const snapshots = shared.snapshots!;
    expectEq(snapshots.map(({ step }) => step).join(","), "0,3,6,8", "hashes identify each requested snapshot");
    expectEq(snapshots[0]!.sha256[kRecords] !== snapshots[2]!.sha256[kRecords], true, "physics evolves between snapshots");
    expectEq(snapshots[3]!.sha256[kRecords], shared.sha256[kRecords], "final hash is unchanged");

    let mismatch = "";
    try {
        await checkPhysicsGraph(device, graph, {
            finalStep: 8, fps: 24, clock: { units: "SI", stepSeconds: 1 / 60 },
        });
    } catch (error) {
        mismatch = String(error);
    }
    expectEq(mismatch.includes("differs from the shared physics clock"), true, "reject conflicting solver duration");
});
