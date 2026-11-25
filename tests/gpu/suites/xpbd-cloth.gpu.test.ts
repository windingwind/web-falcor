import { Buffer, RenderGraph, createPass, type Device } from "@web-falcor/falcor";
import type { XPBDCloth } from "@web-falcor/render-passes";
import { expectEq, gpuTest } from "../harness/registry.js";

function fixture(device: Device, options: Record<string, number | number[]> = {}) {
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
