import { Buffer, Properties, RenderGraph, type Device } from "@web-falcor/falcor";
import { RigidBodies } from "@web-falcor/render-passes";
import { expectEq, gpuTest } from "../harness/registry.js";
import { bitwiseEqual, log } from "./stylize-helpers.js";

const kBodies = "Bodies.bodies";
const kJoints = "Bodies.joints";
const kStep = 1 / 60;

function fixture(device: Device, settings: ConstructorParameters<typeof Properties>[0]) {
    const input = new Properties({
        rotation: true, contactManifold: true, iterations: 10, substeps: 6, stepSeconds: kStep,
        floor: -15, restitution: 0, ...settings,
    });
    const solver = new RigidBodies(device, input);
    const graph = new RenderGraph(device, "Rigid joint acceptance");
    graph.addPass(solver, "Bodies");
    graph.markOutput(kBodies);
    graph.markOutput(kJoints);
    return { graph, solver };
}

async function sample(device: Device, rig: ReturnType<typeof fixture>, step: number) {
    rig.solver.setPhysicsStep(step);
    rig.graph.execute(device.renderContext);
    const resources = [kBodies, kJoints].map((name) => rig.graph.getOutputResource(name));
    const bytes = await Promise.all(resources.map((resource) => {
        if (!(resource instanceof Buffer)) throw new Error("Rigid joint check requires a raw solver output.");
        return device.renderContext.readBuffer(resource);
    }));
    const [bodies, joints] = bytes.map((buffer) =>
        new Float32Array(buffer.buffer, buffer.byteOffset, buffer.byteLength / 4),
    );
    return { bodies: bodies!, joints: joints! };
}

function checkNear(actual: number, expected: number, tolerance: number, name: string) {
    expectEq(Math.abs(actual - expected) <= tolerance, true, `${name}: ${actual} vs ${expected}`);
}

async function period(
    device: Device, rig: ReturnType<typeof fixture>, measure: (s: Awaited<ReturnType<typeof sample>>) => number,
    frames: number, maxAnchorError?: number,
) {
    const crossings: number[] = [];
    let before = measure(await sample(device, rig, 0));
    for (let step = 1; step <= frames && crossings.length < 2; ++step) {
        const current = await sample(device, rig, step);
        const after = measure(current);
        if (maxAnchorError !== undefined)
            expectEq(current.joints[2]! <= maxAnchorError, true, "joint keeps its pivot within tolerance");
        if (before * after < 0) crossings.push((step - 1 + Math.abs(before) / (Math.abs(before) + Math.abs(after))) * kStep);
        before = after;
    }
    expectEq(crossings.length, 2, "there are two crossings of the neutral position");
    return 2 * (crossings[1]! - crossings[0]!);
}

function jointTest(
    name: string,
    test: (device: Device, makeFixture: typeof fixture) => Promise<void>,
) {
    gpuTest(name, ({ device }) => test(device, fixture));
    gpuTest(name + ".xpbd", ({ device }) =>
        test(device, (device, settings) => fixture(device, { ...settings, solver: "xpbd" })));
}

jointTest("RigidJoints.hingeFollowsSmallAnglePendulumPeriod", async (device, makeFixture) => {
    const length = 0.65;
    const radius = 0.065;
    const angle = 0.15;
    const rig = makeFixture(device, {
        bodies: [{ shape: "sphere", extent: [radius, radius, radius], center: [
            length * Math.sin(angle), 2 - length * Math.cos(angle), 0,
        ], mass: 1 }],
        joints: [{ kind: "Hinge", anchorA: [0, 2, 0], axis: [0, 0, 1] }],
    });
    const measured = await period(device, rig, ({ bodies }) => bodies[0]!, 105, 0.004);
    const predicted = 2 * Math.PI * Math.sqrt((length ** 2 + 0.4 * radius ** 2) / (9.81 * length));
    checkNear(measured, predicted, predicted * 0.045, "pendulum period in seconds");
    log(`Rigid joint pendulum period: ${measured.toFixed(6)} s, analytic ${predicted.toFixed(6)} s`);
});

jointTest("RigidJoints.sliderMotorStopsAtLimitAndSeeksExactly", async (device, makeFixture) => {
    const settings = {
        bodies: [{ shape: "box", extent: [0.1, 0.1, 0.1], center: [0, 1, 0], mass: 1 }],
        joints: [{ kind: "Slider", anchorA: [0, 1, 0], axis: [1, 0, 0], limits: [-0.12, 0.25],
            motor: { mode: "Off", target: 0, maximumEffort: 35 } }],
    };
    const sequential = makeFixture(device, settings);
    const fresh = makeFixture(device, settings);
    function drive(rig: ReturnType<typeof fixture>) {
        rig.solver.schedulePhysicsAction(7, { kind: "motor", joint: 0, mode: "Velocity", target: -1 });
        rig.solver.schedulePhysicsAction(7, { kind: "motor", joint: 0, mode: "Velocity", target: 1.2 });
        rig.solver.schedulePhysicsAction(13, { kind: "impulse", body: 0, momentum: [0, 0.25, 0.5], arm: [0.08, 0, 0] });
    }
    drive(sequential);
    for (let step = 0; step < 44; ++step) await sample(device, sequential, step);
    const result = await sample(device, sequential, 44);
    checkNear(result.joints[0]!, 0.25, 0.003, "slider travel in metres");
    expectEq(result.joints[2]! < 0.003, true, "slider stays on its axis");
    expectEq(Math.abs(result.joints[3]!) <= 35 * kStep / 6 + 1e-7, true, "motor impulse respects force limit");

    drive(fresh);
    const skipped = await sample(device, fresh, 44);
    await sample(device, fresh, 6);
    const rewound = await sample(device, fresh, 44);
    for (const output of [skipped, rewound]) {
        expectEq(bitwiseEqual(result.bodies, output.bodies), true, "rigid state replays bit for bit");
        expectEq(bitwiseEqual(result.joints, output.joints), true, "joint observations replay bit for bit");
    }
});


jointTest("RigidJoints.positionMotorBrakesAsItApproachesTheTarget", async (device, makeFixture) => {
    const rig = makeFixture(device, {
        gravity: [0, 0, 0],
        bodies: [{ shape: "box", extent: [0.2, 0.08, 0.18], center: [0, 1, 0], mass: 0.9 }],
        joints: [{ kind: "Slider", anchorA: [0, 1, 0], axis: [1, 0, 0], limits: [0, 0.26],
            motor: { mode: "Off", maximumEffort: 9 } }],
    });
    rig.solver.schedulePhysicsAction(10, { kind: "motor", joint: 0, mode: "Position", target: 0.15 });
    const result = await sample(device, rig, 48);
    checkNear(result.joints[0]!, 0.15, 0.004, "limited-effort position target in metres");
    expectEq(Math.abs(result.joints[1]!) < 0.04, true, "motor slows near the target");
});

jointTest("RigidJoints.ballPinsTheAnchorWithFreeRotation", async (device, makeFixture) => {
    const rig = makeFixture(device, {
        gravity: [0, 0, 0],
        bodies: [{ shape: "box", extent: [0.11, 0.11, 0.11], center: [0, 1, 0], mass: 1 }],
        joints: [{ kind: "Ball", anchorA: [0, 1, 0] }],
    });
    rig.solver.schedulePhysicsAction(1, { kind: "impulse", body: 0, momentum: [0, 0, 0.4], arm: [0.1, 0.08, 0] });
    const result = await sample(device, rig, 24);
    expectEq(result.joints[2]! < 1e-5, true, "anchored body stays at the pivot");
    expectEq(Math.hypot(...result.bodies.subarray(20, 23)) > 0.2, true, "ball joint leaves rotation free");
});

jointTest("RigidJoints.springPeriodMatchesMassAndStiffness", async (device, makeFixture) => {
    const rig = makeFixture(device, {
        gravity: [0, 0, 0],
        bodies: [{ shape: "sphere", extent: [0.08, 0.08, 0.08], center: [0.6, 1, 0], mass: 1 }],
        joints: [{ kind: "Spring", anchorA: [0, 1, 0], anchorB: [0.6, 1, 0], restLength: 0.45,
            stiffness: 100, damping: 0 }],
    });
    const measured = await period(device, rig, ({ joints }) => joints[0]! - 0.45, 50);
    const predicted = 2 * Math.PI * Math.sqrt(1 / 100);
    checkNear(measured, predicted, predicted * 0.05, "spring period in seconds");
    log(`Rigid joint spring period: ${measured.toFixed(6)} s, analytic ${predicted.toFixed(6)} s`);
});
