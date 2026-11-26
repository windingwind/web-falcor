import { Buffer, RenderGraph, createPass, type Device } from "@web-falcor/falcor";
import type { XPBDCloth } from "@web-falcor/render-passes";
import { expectEq, gpuTest } from "../harness/registry.js";

function fixture(device: Device, options: Record<string, boolean | number | number[]> = {}) {
    const graph = new RenderGraph(device, "XPBDCloth fixture");
    const cloth = createPass(device, "XPBDCloth", {
        columns: 2,
        rows: 2,
        spacing: 1,
        origin: [0, 2, 0],
        stepSeconds: 0.05,
        damping: 1,
        wind: [0, 0, 0],
        ...options,
    }) as XPBDCloth;
    graph.addPass(cloth, "Cloth");
    graph.markOutput("Cloth.vertices");
    async function sample(step: number) {
        cloth.setPhysicsStep(step);
        graph.execute(device.renderContext);
        const state = graph.getOutputResource("Cloth.vertices");
        if (!(state instanceof Buffer)) throw new Error("Missing cloth buffer.");
        const bytes = await device.renderContext.readBuffer(state);
        return new Float32Array(bytes.buffer, bytes.byteOffset, bytes.byteLength / 4);
    }
    return { cloth, sample };
}

gpuTest("XPBDCloth.freeFallAndPreviousPositions", async ({ device }) => {
    const { sample } = fixture(device, { pinMask: 0, gravity: [0, -10, 0] });
    const start = await sample(0);
    const first = await sample(1);
    expectEq(Math.abs(first[1]! - 1.975) < 1e-6, true);
    expectEq(first[5], start[1]);
    expectEq(Math.abs(first[9]! + 0.5) < 1e-5, true);
});

gpuTest("XPBDCloth.pinReleaseAndRewind", async ({ device }) => {
    const { cloth, sample } = fixture(device, { wind: [0, 0, 2] });
    const control = await sample(10);
    expectEq(control[13], 2);
    cloth.schedulePhysicsAction(4, { kind: "pins", mask: 1 });
    const intervened = await sample(10);
    expectEq(intervened[13]! < 1.95, true);
    expectEq(intervened[1], 2);
    await sample(3);
    const replay = await sample(10);
    const a = new Uint32Array(intervened.buffer);
    const b = new Uint32Array(replay.buffer);
    expectEq(
        a.every((word, i) => word === b[i]),
        true,
        "rewind equals invalidation replay",
    );
});

gpuTest("XPBDCloth.projectsUnilateralContacts", async ({ device }) => {
    const { sample } = fixture(device, { pinMask: 0, floor: 0.9, sphereCenter: [0, 1.05, 0], sphereRadius: 0.3 });
    const result = await sample(5);
    for (let i = 0; i < 4; i++) {
        const [x, y, z] = result.subarray(i * 12, i * 12 + 3);
        expectEq(y! >= 0.89999, true);
        expectEq(Math.hypot(x!, y! - 1.05, z!) >= 0.29999, true);
    }
});

gpuTest("XPBDCloth.newtonHingesUnfoldTheRestAngle", async ({ device }) => {
    const { sample } = fixture(device, {
        columns: 7, rows: 5, spacing: 0.1, floor: -2, pinMask: 0, gravity: [0, 0, 0],
        foldAngle: 1.7, bending: true, bendCompliance: 0.014, iterations: 16, substeps: 3,
    });
    const started = await sample(0);
    const end = await sample(12);
    function tipSpan(points: Float32Array) {
        return Math.hypot(...[0, 1, 2].map((axis) => points[72 + axis]! - points[axis]!));
    }
    expectEq(tipSpan(end) > tipSpan(started) + 0.14, true, "hinges pull the sheet open");
    await sample(2);
    const rewound = new Uint32Array((await sample(12)).buffer);
    expectEq(new Uint32Array(end.buffer).every((word, i) => word === rewound[i]), true);
});

gpuTest("XPBDCloth.newtonSelfContactSeparatesTwoNearlyOverlappingFolds", async ({ device }) => {
    const params = {
        columns: 9, rows: 7, spacing: 0.1, floor: -2, pinMask: 0, gravity: [0, 0, 0],
        foldAngle: 3.1, iterations: 10, substeps: 3,
    };
    const flat = fixture(device, params);
    const resolved = fixture(device, { ...params, selfThickness: 0.044, edgeContacts: true });
    const overlap = await flat.sample(2);
    const separated = await resolved.sample(2);
    function distance(points: Float32Array) {
        const a = 3 * 9 * 12, b = a + 8 * 12;
        return Math.hypot(...[0, 1, 2].map((axis) => points[b + axis]! - points[a + axis]!));
    }
    expectEq(distance(overlap) < 0.02, true);
    expectEq(distance(separated) >= 0.036, true, "the two folds separate");
    await resolved.sample(1);
    const replay = new Uint32Array((await resolved.sample(2)).buffer);
    expectEq(new Uint32Array(separated.buffer).every((word, i) => word === replay[i]), true);
});

gpuTest("XPBDCloth.newtonMaterialUsesMassAndDampsExtension", async ({ device }) => {
    const options = {
        newton: true, columns: 2, rows: 2, spacing: 0.2, origin: [-0.1, 2, 0],
        gravity: [0, -10, 0], compliance: 0.08, substeps: 4, iterations: 10,
    };
    const light = fixture(device, { ...options, arealDensity: 0.1 });
    const heavy = fixture(device, { ...options, arealDensity: 4 });
    const damped = fixture(device, { ...options, arealDensity: 4, stretchDamping: 70 });
    const [lightStep, heavyStep, dampedStep] = await Promise.all(
        [light, heavy, damped].map(({ sample }) => sample(3)),
    );
    const lowerY = (state: Float32Array) => (state[25]! + state[37]!) * 0.5;
    expectEq(lowerY(lightStep) > lowerY(heavyStep) + 0.02, true, "higher mass stretches the same material farther");
    expectEq(lowerY(dampedStep) > lowerY(heavyStep) + 0.02, true, "damping resists rapid extension");
});

gpuTest("XPBDCloth.newtonMovingSphereSweepsTheSheetAndReplays", async ({ device }) => {
    const options = {
        newton: true, columns: 5, rows: 5, spacing: 0.15, origin: [-0.3, 1.6, 0],
        gravity: [0, 0, 0], bending: true, bendCompliance: 0.015,
        stretchDamping: 25, bendDamping: 0.4, contactFriction: 0.25,
        sphereCenter: [0, 1.3, -0.55], sphereRadius: 0.24, substeps: 4, iterations: 6,
    };
    const rig = fixture(device, options);
    const prior = await rig.sample(6);
    rig.cloth.schedulePhysicsAction(7, { kind: "sphere", center: [0, 1.3, 0.5] });
    const next = await rig.sample(7);
    const center = 12 * (2 * options.columns + 2);
    expectEq(prior[center + 2], 0);
    const [x, y, z] = next.subarray(center, center + 3);
    expectEq(z! > 0.5, true, "the sheet remains in front of the sweeping sphere");
    const clearance = Math.hypot(x!, y! - 1.3, z! - 0.5);
    expectEq(clearance >= options.sphereRadius - 1e-5, true, `sphere clearance: ${clearance}`);
    expectEq(next[2], 0, "the pinned corner stays fixed");
    const result = await rig.sample(8);
    await rig.sample(0);
    const replay = new Uint32Array((await rig.sample(8)).buffer);
    expectEq(new Uint32Array(result.buffer).every((word, index) => word === replay[index]), true, "bitwise rewind");
});
