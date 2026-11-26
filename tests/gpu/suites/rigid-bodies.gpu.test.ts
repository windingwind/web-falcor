import { Buffer, RenderGraph, createPass, type Device, type PropertyValue } from "@web-falcor/falcor";
import { RigidBodies } from "@web-falcor/render-passes";
import { expectEq, gpuTest } from "../harness/registry.js";

type Body = {
    hull?: { vertices: number[][]; faces: number[][] };
    shape: string;
    center: number[];
    extent: number[];
    velocity?: number[];
    mass?: number;
    orientation?: number[];
};

function fixture(device: Device, bodies: Body[], props: Record<string, PropertyValue> = {}) {
    const graph = new RenderGraph(device, "RigidBodies fixture");
    const pass = createPass(device, "RigidBodies", { bodies, ...props }) as RigidBodies;
    graph.addPass(pass, "Rigid");
    graph.markOutput("Rigid.bodies");
    const sample = async (step: number) => {
        pass.setPhysicsStep(step);
        graph.execute(device.renderContext);
        const buffer = graph.getOutputResource("Rigid.bodies");
        if (!(buffer instanceof Buffer)) throw new Error("Missing rigid-body buffer.");
        const bytes = await device.renderContext.readBuffer(buffer);
        return new Float32Array(bytes.buffer, bytes.byteOffset, bytes.byteLength / 4);
    };
    return { pass, sample };
}

gpuTest("RigidBodies.elasticSpheresExchangeVelocity", async ({ device }) => {
    const sphere = { shape: "sphere", extent: [0.25, 0.25, 0.25] };
    const { sample } = fixture(
        device,
        [
            { ...sphere, center: [-0.255, 1, 0], velocity: [1, 0, 0] },
            { ...sphere, center: [0.255, 1, 0], velocity: [-1, 0, 0] },
        ],
        { gravity: [0, 0, 0], restitution: 1, friction: 0 },
    );
    const state = await sample(2);
    expectEq(Math.abs(state[8]! + 1) < 1e-6, true);
    expectEq(Math.abs(state[20]! - 1) < 1e-6, true);
});

gpuTest("RigidBodies.floorAndStackSupport", async ({ device }) => {
    const box = { shape: "box", extent: [0.25, 0.25, 0.25] };
    const { sample } = fixture(device, [
        { ...box, center: [0, 0.3, 0] },
        { ...box, center: [0, 0.9, 0] },
        { ...box, center: [0, 1.5, 0] },
    ]);
    const state = await sample(120);
    for (let i = 0; i < 3; i++) expectEq(Math.abs(state[12 * i + 1]! - (0.25 + i * 0.5)) < 0.01, true);
});

gpuTest("RigidBodies.mixedContactAndPastImpulseReplay", async ({ device }) => {
    const { pass, sample } = fixture(
        device,
        [
            { shape: "sphere", extent: [0.25, 0.25, 0.25], center: [-1, 1, 0], mass: 1 },
            { shape: "box", extent: [0.25, 0.25, 0.25], center: [0, 1, 0], mass: 2 },
        ],
        { gravity: [0, 0, 0], restitution: 0, friction: 0 },
    );
    const before = await sample(35);
    pass.schedulePhysicsAction(8, { kind: "impulse", body: 0, momentum: [3, 0, 0] });
    const after = await sample(35);
    expectEq(before[12], 0);
    expectEq(after[12]! > 0.1, true);
    expectEq(Math.abs(after[8]! + 2 * after[20]! - 3) < 1e-6, true, "linear momentum is conserved");
    await sample(6);
    const rewind = new Uint32Array((await sample(35)).buffer);
    expectEq(
        new Uint32Array(after.buffer).every((word, i) => word === rewind[i]),
        true,
    );
});

gpuTest("RigidBodies.offCenterImpulseAndAngularReplay", async ({ device }) => {
    const body = { shape: "box", center: [0, 2, 0], extent: [0.5, 0.5, 0.5], mass: 2 };
    const { pass, sample } = fixture(device, [body], { rotation: true, gravity: [0, 0, 0] });
    pass.schedulePhysicsAction(1, { kind: "impulse", body: 0, momentum: [2, 0, 0], arm: [0, 0.5, 0] });
    const first = await sample(1);
    expectEq(Math.abs(first[8]! - 1) < 1e-6, true);
    expectEq(Math.abs(first[22]! + 3) < 1e-5, true, "torque divided by cube inertia");
    expectEq(first[15]! < 1 && first[14]! < 0, true);
    const end = await sample(18);
    await sample(0);
    const replay = new Uint32Array((await sample(18)).buffer);
    expectEq(
        new Uint32Array(end.buffer).every((word, index) => word === replay[index]),
        true,
    );
});

gpuTest("RigidBodies.floorFrictionSpinsSphere", async ({ device }) => {
    const { sample } = fixture(
        device,
        [{ shape: "sphere", center: [0, 0.25, 0], extent: [0.25, 0.25, 0.25], velocity: [2, 0, 0], mass: 1 }],
        { rotation: true, friction: 0.8 },
    );
    const end = await sample(60);
    expectEq(Math.abs(end[8]! + 0.25 * end[22]!) < 0.02, true, "rolling contact is nearly stationary");
    expectEq(end[22]! < -1, true);
});

gpuTest("RigidBodies.rotatedBoxesTransferOffAxisImpulse", async ({ device }) => {
    const angle = Math.PI / 8;
    const box = { shape: "box", extent: [0.33, 0.28, 0.3], mass: 1 };
    const { sample } = fixture(
        device,
        [
            { ...box, center: [-0.9, 1.5, 0.17], velocity: [2.5, 0, 0] },
            { ...box, center: [0, 1.5, 0], orientation: [0, Math.sin(angle), 0, Math.cos(angle)] },
        ],
        { rotation: true, gravity: [0, 0, 0], friction: 0.4 },
    );
    const state = await sample(20);
    expectEq(state[32]! > 0.2, true, "oriented contact transfers linear momentum");
    expectEq(Math.abs(state[45]!) > 0.05, true, "an off-axis impact turns the target");
});

gpuTest("RigidBodies.joltManifoldSupportsOffsetStackAndReplaysImpact", async ({ device }) => {
    const angle = 0.08;
    const box = { shape: "box", extent: [0.27, 0.25, 0.27], mass: 1 };
    const bodies = [
        ...Array.from({ length: 4 }, (_, i) => ({
            ...box,
            center: [0.035 * i, 0.252 + 0.504 * i, -0.014 * i],
            orientation: [0, Math.sin(i * angle), 0, Math.cos(i * angle)],
        })),
        { shape: "sphere", extent: [0.22, 0.22, 0.22], center: [-1.2, 0.221, 0.13], mass: 4 },
    ];
    const { pass, sample } = fixture(device, bodies, {
        rotation: true, contactManifold: true, friction: 0.58, restitution: 0.08, substeps: 4, iterations: 12,
    });
    pass.schedulePhysicsAction(31, { kind: "impulse", body: 4, momentum: [24, 0, 0] });
    const standing = await sample(30);
    const top = 3 * 24;
    expectEq(Math.abs(standing[top + 1]! - bodies[3]!.center[1]!) < 0.03, true, "standing stack height");
    expectEq(Math.abs(standing[top]! - bodies[3]!.center[0]!) < 0.03, true, "standing stack drift");
    for (let frame = 31; frame < 78; ++frame) await sample(frame);
    const struck = await sample(78);
    expectEq(struck[top + 1]! < standing[top + 1]! - 0.15, true, `stack top falls to ${struck[top + 1]}`);
    await sample(4);
    const replay = new Uint32Array((await sample(78)).buffer);
    expectEq(new Uint32Array(struck.buffer).every((word, index) => word === replay[index]), true);
});

const xpbd = { rotation: true, contactManifold: true, solver: "xpbd", iterations: 12 } as const;

gpuTest("RigidBodies.xpbdProjectsStackAndReplaysTimedImpact", async ({ device }) => {
    const box = { shape: "box", extent: [0.25, 0.25, 0.25] };
    const { pass, sample } = fixture(device, [
        ...Array.from({ length: 3 }, (_, i) => ({ ...box, center: [0, 0.251 + i * 0.501, 0] })),
        { shape: "sphere", extent: [0.2, 0.2, 0.2], center: [-1, 0.201, 0.12], mass: 2 },
    ], { ...xpbd, friction: 0.5, restitution: 0 });
    pass.schedulePhysicsAction(32, { kind: "impulse", body: 3, momentum: [20, 0, 0] });
    const standing = await sample(30);
    for (let i = 0; i < 3; ++i)
        expectEq(Math.abs(standing[24 * i + 1]! - (0.25 + 0.5 * i)) < 0.01, true, `height of box ${i}`);
    const struck = await sample(120);
    expectEq(struck[49]! < standing[49]! - 0.15, true, `top from ${standing[49]} to ${struck[49]}, body x: ${[struck[0], struck[24], struck[48], struck[72]]}`);
    await sample(0);
    const replay = new Uint32Array((await sample(120)).buffer);
    expectEq(new Uint32Array(struck.buffer).every((word, index) => word === replay[index]), true);
});

gpuTest("RigidBodies.xpbdSeparatesRestitutionFromPoseProjection", async ({ device }) => {
    const sphere = { shape: "sphere", extent: [0.25, 0.25, 0.25] };
    const { sample } = fixture(device, [
        { ...sphere, center: [-0.26, 1, 0], velocity: [1, 0, 0] },
        { ...sphere, center: [0.26, 1, 0], velocity: [-1, 0, 0] },
    ], { ...xpbd, gravity: [0, 0, 0], friction: 0, restitution: 0.6 });
    const before = await sample(0);
    const state = await sample(2);
    expectEq(before[8], 1);
    expectEq(Math.abs(state[8]! + 0.6) < 1e-4, true, `bounce speed: ${state[8]}`);
    expectEq(Math.abs(state[32]! - 0.6) < 1e-4, true);
});

gpuTest("RigidBodies.xpbdContactFrictionProducesRolling", async ({ device }) => {
    const { sample } = fixture(device, [
        { shape: "sphere", center: [0, 0.25, 0], extent: [0.25, 0.25, 0.25], velocity: [2, 0, 0] },
    ], { ...xpbd, friction: 0.8, restitution: 0 });
    const end = await sample(48);
    expectEq(Math.abs(end[8]! + 0.25 * end[22]!) < 0.04, true, "the sphere rolls without sliding");
    expectEq(Math.abs(end[8]! - 10 / 7) < 0.04, true, `analytic rolling speed: ${end[8]}`);
});

gpuTest("RigidBodies.xpbdSweepsSphereAcrossAThinStaticTriangle", async ({ device }) => {
    const sphere = { shape: "sphere", center: [-2, 1, 0], extent: [0.1, 0.1, 0.1], velocity: [100, 0, 0] };
    const { sample } = fixture(device, [sphere], {
        ...xpbd, stepSeconds: 0.05, substeps: 1, gravity: [0, 0, 0], friction: 0, restitution: 0.4,
        staticTriangles: [[[0, 0, -1], [0, 0, 1], [0, 3, 0]]],
    });
    const first = await sample(1);
    expectEq(Math.abs(first[8]! + 40) < 0.001, true, `impact velocity: ${first[8]}`);
    expectEq(Math.abs(first[0]! + 1.34) < 0.001, true, `continuous contact time: ${first[0]}`);
    await sample(0);
    const replay = new Uint32Array((await sample(1)).buffer);
    expectEq(new Uint32Array(first.buffer).every((word, i) => word === replay[i]), true);
});

gpuTest("RigidBodies.xpbdTriangleSweepRejectsAnEmptyBoundingBoxCorner", async ({ device }) => {
    const sphere = { shape: "sphere", center: [-2, 2.8, 0.85], extent: [0.08, 0.08, 0.08], velocity: [100, 0, 0] };
    const { sample } = fixture(device, [sphere], {
        ...xpbd, stepSeconds: 0.05, substeps: 1, gravity: [0, 0, 0], friction: 0, restitution: 0.4,
        staticTriangles: [[[0, 0, -1], [0, 0, 1], [0, 3, 0]]],
    });
    const result = await sample(1);
    expectEq(Math.abs(result[0]! - 3) < 1e-6, true, "the sphere passes outside the triangle");
    expectEq(result[8], 100);
});

const kTetraHull = {
    vertices: [[0, 0, 0], [0.4, 0, 0], [0, 0.4, 0], [0, 0, 0.4]],
    faces: [[0, 1, 2], [0, 3, 1], [0, 2, 3], [1, 3, 2]],
};

gpuTest("RigidBodies.xpbdConvexHullFindsTheActualSupportFace", async ({ device }) => {
    const hull = { shape: "hull", hull: kTetraHull, center: [0, 0.13, 0] };
    const { sample } = fixture(device, [hull], { ...xpbd, restitution: 0 });
    const settled = await sample(60);
    expectEq(Math.abs(settled[1]! - 0.10) < 0.004, true, `tetrahedron centroid height: ${settled[1]}`);
    expectEq(Math.abs(settled[15]!) > 0.995, true, "face support keeps the resting tetrahedron upright");
    await sample(0);
    const replay = new Uint32Array((await sample(60)).buffer);
    expectEq(new Uint32Array(settled.buffer).every((word, i) => word === replay[i]), true);
});

gpuTest("RigidBodies.xpbdSphereMissesTheEmptyCornerOfAConvexHull", async ({ device }) => {
    const fixed = { shape: "hull", hull: kTetraHull, center: [0, 1.5, 0], mass: 0 };
    const sphere = { shape: "sphere", extent: [0.03, 0.03, 0.03], center: [-0.5, 1.7, 0.2], velocity: [5, 0, 0] };
    const { sample } = fixture(device, [fixed, sphere], { ...xpbd, gravity: [0, 0, 0], friction: 0 });
    const through = await sample(12);
    expectEq(Math.abs(through[24]! - 0.5) < 1e-4, true, "does not collide with the hull's empty bounding box");
    expectEq(Math.abs(through[32]! - 5) < 1e-4, true, "velocity stays unchanged");
});

gpuTest("RigidBodies.xpbdConvexFaceClipsAgainstARotatedBox", async ({ device }) => {
    const angle = Math.PI / 10;
    const fixed = { shape: "box", extent: [0.4, 0.1, 0.4], center: [0, 0.4, 0], mass: 0,
        orientation: [0, Math.sin(angle), 0, Math.cos(angle)] };
    const tetra = { shape: "hull", hull: kTetraHull, center: [0, 0.63, 0] };
    const { sample } = fixture(device, [fixed, tetra], { ...xpbd, friction: 0.5, restitution: 0 });
    const resting = await sample(70);
    expectEq(Math.abs(resting[25]! - 0.6) < 0.004, true, `box supports the hull at ${resting[25]}`);
    expectEq(Math.abs(resting[39]!) > 0.995, true, "multiple contact points balance the hull");
});
