import { Buffer, Properties, RenderGraph, type Device } from "@web-falcor/falcor";
import { XPBDSoftBody } from "@web-falcor/render-passes";
import { expectEq, gpuTest } from "../harness/registry.js";

const kVertices = Array.from({ length: 8 }, (_, i) =>
    [0.2 * (i & 1), 0.2 * ((i >> 1) & 1), 0.2 * ((i >> 2) & 1)]);
const kTetrahedra = [[0, 1, 3, 7], [0, 3, 2, 7], [0, 2, 6, 7], [0, 6, 4, 7], [0, 4, 5, 7], [0, 5, 1, 7]];

function fixture(device: Device, overrides: ConstructorParameters<typeof Properties>[0] = {}) {
    const graph = new RenderGraph(device, "Newton soft body");
    const pass = new XPBDSoftBody(device, new Properties({
        vertices: kVertices, tetrahedra: kTetrahedra, gravity: [0, 0, 0], floor: 0,
        platen: 0.3, shearStiffness: 1800, volumeStiffness: 24000, iterations: 14, ...overrides,
    }));
    graph.addPass(pass, "Soft");
    graph.markOutput("Soft.vertices");
    graph.markOutput("Soft.platen");
    const sample = async (step: number, output = "Soft.vertices") => {
        pass.setPhysicsStep(step);
        graph.execute(device.renderContext);
        const resource = graph.getOutputResource(output);
        if (!(resource instanceof Buffer)) throw new Error("No soft vertices.");
        const data = await device.renderContext.readBuffer(resource);
        return new Float32Array(data.buffer, data.byteOffset, data.byteLength / 4);
    };
    return { pass, sample };
}

function extents(state: Float32Array) {
    const axis = (index: number) => kVertices.map((_, i) => state[12 * i + index]!);
    return [0, 1, 2].map((i) => Math.max(...axis(i)) - Math.min(...axis(i)));
}

gpuTest("XPBDSoftBody.rigidTranslationDoesNotCreateStrain", async ({ device }) => {
    const { sample } = fixture(device, {
        floor: -10, platen: 10, velocity: [0.3, 0.1, 0.2], gravity: [0, -9.81, 0],
    });
    const state = await sample(6);
    for (const extent of extents(state)) expectEq(Math.abs(extent - 0.2) < 5e-5, true, "rest dimensions");
    expectEq(Math.abs(state[0]! - 0.03) < 2e-5, true, "world displacement in metres");
    expectEq(Math.abs(state[8]! - 0.3) < 1e-5, true, "world velocity in m/s");
});

gpuTest("XPBDSoftBody.compressionDeformsAndReplaysExactly", async ({ device }) => {
    const rig = fixture(device);
    rig.pass.schedulePhysicsAction(8, { kind: "platen", height: 0.13 });
    rig.pass.schedulePhysicsAction(22, { kind: "platen", height: 0.3 });
    for (let step = 0; step <= 18; ++step) await rig.sample(step);
    const squeezed = await rig.sample(19);
    const [x, y, z] = extents(squeezed);
    expectEq(y! <= 0.13001, true, "plane limits compression height");
    expectEq(Math.max(x!, z!) > 0.22, true, "bulk stiffness pushes the sides outward");
    const recovered = await rig.sample(55);
    expectEq(extents(recovered)[1]! > 0.17, true, "elasticity restores thickness after release");
    const plate = await rig.sample(8, "Soft.platen");
    expectEq(Math.abs(plate[1]! - 0.13) < 1e-6 && Math.abs(plate[5]! - 0.3) < 1e-6,
        true, "a seek publishes current and previous platen poses");
    await rig.sample(10);
    const replay = new Uint32Array((await rig.sample(55)).buffer);
    expectEq(new Uint32Array(recovered.buffer).every((word, i) => word === replay[i]), true, "bitwise rewind");
});

gpuTest("XPBDSoftBody.softBallFallsBeforeContactAndRebounds", async ({ device }) => {
    const vertices = [
        [0, 0.31, 0], [0.10, 0.31, 0], [-0.10, 0.31, 0],
        [0, 0.41, 0], [0, 0.21, 0], [0, 0.31, 0.10], [0, 0.31, -0.10],
    ];
    const tetrahedra = [1, 2].flatMap((x) => [3, 4].flatMap((y) => [5, 6].map((z) => [0, x, y, z])));
    const { sample } = fixture(device, {
        vertices, tetrahedra, platen: 10, gravity: [0, -9.81, 0],
        shearStiffness: 3500, volumeStiffness: 22000, damping: 4,
    });
    const before = await sample(12);
    const dt = 1 / 240, substeps = 48;
    const freeFallY = 0.31 - 0.5 * 9.81 * dt * dt * substeps * (substeps + 1);
    expectEq(Math.abs(before[1]! - freeFallY) < 5e-4, true, "free-fall position before floor contact");
    let minimumY = before[1]!, maximumRise = 0;
    for (let step = 13; step <= 38; ++step) {
        const current = await sample(step);
        minimumY = Math.min(minimumY, current[1]!);
        maximumRise = Math.max(maximumRise, current[1]! - minimumY);
    }
    expectEq(minimumY < 0.095 && maximumRise > 0.02, true, `compression and rebound: ${minimumY}, ${maximumRise}`);
});
