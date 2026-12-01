import { Buffer, Properties, RenderGraph, ResourceBindFlags, ResourceFormat, LightType, createPass, float3, matrixFromTranslation, type Device, type Scene } from "@web-falcor/falcor";
import { SmokeFireGrid, kSmokeCellBytes } from "@web-falcor/render-passes";
import { sampleFrame } from "../../../v2r/frame-controls.js";
import { expectEq, gpuTest } from "../harness/registry.js";
import { setPose, type Pose } from "./fx-helpers.js";
import { bitwiseEqual, makeScene, read } from "./stylize-helpers.js";

const kCells = "Smoke.cells";
const kDomain = "Smoke.domain";
const kSource = "Smoke.source";
const kFine = "Smoke.fine";
const kImage = "Volume.dst";
const kDims = [12, 14, 9] as const;
const kGrid = { width: kDims[0], height: kDims[1], depth: kDims[2], cellSize: 0.1, low: [-0.6, 0, 2.2], source: [0, 0.25, 2.65], radius: 0.19 };
const kStride = kSmokeCellBytes / 4;
const kPoseA: Pose = { pos: [0.9, 0.9, 4.5], target: [0, 0.55, 2.65] };
const kPoseB: Pose = { pos: [-0.9, 0.9, 4.5], target: [0, 0.55, 2.65] };

function addVolume(device: Device, graph: RenderGraph, settings: Record<string, unknown> = {}) {
    graph.addPass(createPass(device, "PlaceableVolume", {
        source: "Physics", lightType: "Scene", steps: 24, shadowSteps: 3, ...settings,
    }), "Volume");
    // Exercise the march with uploaded inputs independently of the raster pipeline.
    const texture = (value: number) => device.createTexture2D(
        64, 64, ResourceFormat.RGBA32Float, 1, 1,
        new Float32Array(64 * 64 * 4).fill(value), ResourceBindFlags.ShaderResource,
    );
    graph.setInput("Volume.color", texture(0.12));
    graph.setInput("Volume.posW", texture(0));
}

function createTestGraph(device: Device, properties: Properties, scene?: Scene, volume?: Record<string, unknown>) {
    const graph = new RenderGraph(device, "Smoke and fire check");
    const solver = new SmokeFireGrid(device, properties);
    graph.addPass(solver, "Smoke");
    graph.onResize(64, 64);
    graph.markOutput(kCells);
    graph.markOutput(kDomain);
    graph.markOutput(kSource);
    const fine = properties.get("detailStrength", 0) > 0;
    if (fine) graph.markOutput(kFine);
    if (scene) {
        addVolume(device, graph, volume);
        graph.addEdge(kCells, "Volume.cells");
        graph.addEdge(kDomain, "Volume.domain");
        if (fine) graph.addEdge(kFine, "Volume.fine");
        graph.markOutput(kImage);
        graph.setScene(scene);
    }
    return { graph, solver };
}

async function sample(device: Device, graph: RenderGraph, step: number, image = false) {
    sampleFrame(graph, 23, undefined, step);
    graph.execute(device.renderContext);
    const buffer = graph.getOutputResource(kCells);
    if (!(buffer instanceof Buffer)) throw new Error("Invalid smoke state output.");
    const state = await device.renderContext.readBuffer(buffer);
    return { state, image: image ? await read(device, graph.getOutput(kImage)!) : undefined };
}

function near(actual: number, expected: number, tolerance: number, message: string) {
    expectEq(Math.abs(actual - expected) <= tolerance, true, `${message}: ${actual} vs ${expected}`);
}

function stateFloats(bytes: Uint8Array) {
    return new Float32Array(bytes.buffer, bytes.byteOffset, bytes.byteLength / 4);
}

function divergenceNorm(data: Float32Array) {
    const [width, height, depth] = kDims;
    const axisStride = [1, width, width * height];
    let squares = 0;
    for (let z = 0; z < depth; z++) {
        for (let y = 0; y < height; y++) {
            for (let x = 0; x < width; x++) {
                const cell = x + width * (y + height * z);
                const point = [x, y, z];
                let divergence = 0;
                for (let axis = 0; axis < 3; axis++) {
                    const out = data[cell * kStride + axis]!;
                    if (point[axis] === kDims[axis]! - 1) expectEq(out, 0, "wall normal velocity");
                    divergence += out;
                    if (point[axis]! > 0) divergence -= data[(cell - axisStride[axis]!) * kStride + axis]!;
                }
                squares += (divergence / kGrid.cellSize) ** 2;
            }
        }
    }
    return Math.sqrt(squares / (width * height * depth));
}

function statistics(data: Float32Array) {
    const [width] = kDims;
    let mass = 0;
    let xMoment = 0;
    let release = 0;
    let fuel = 0;
    for (let i = 0; i < data.length / kStride; i++) {
        const density = data[kStride * i + 4]!;
        mass += density;
        xMoment += density * (kGrid.low[0]! + ((i % width) + 0.5) * kGrid.cellSize);
        fuel += data[kStride * i + 6]!;
        release += data[kStride * i + 7]!;
    }
    return { mass, x: xMoment / mass, fuel, release };
}

gpuTest("SmokeFireGrid.stationarySourceFollowsAnalyticDecay", async ({ device }) => {
    const { graph, solver } = createTestGraph(device, new Properties({
        ...kGrid, source: [0.05, 0.25, 2.65], smokeRate: 3, heatRate: 0, buoyancy: 0,
        sourceVelocity: [0, 0, 0], dissipation: 1.2, pressureIterations: 4,
    }));
    const rest = await sample(device, graph, 0);
    expectEq(rest.state.every((byte) => byte === 0), true, "empty initial state");
    const count = 12;
    solver.schedulePhysicsAction(count + 1, { kind: "emitter", enabled: false });
    const driven = stateFloats((await sample(device, graph, count)).state);
    const dissipated = stateFloats((await sample(device, graph, 2 * count)).state);
    const i = 6 + kDims[0] * (2 + kDims[1] * 4);
    const decay = Math.exp(-1.2 / 60);
    const expected = (3 / 60) * (1 - decay ** count) / (1 - decay);
    near(driven[i * kStride + 4]!, expected, 5e-6, "forced decay in source cell");
    near(dissipated[i * kStride + 4]!, expected * decay ** count, 5e-6, "decay after cut-off");
    expectEq(divergenceNorm(driven), 0, "stationary velocity");
});

gpuTest("SmokeFireGrid.timedFanChangesOnlyAfterItsStep", async ({ device }) => {
    const props = new Properties({
        ...kGrid, pressureIterations: 24, heatRate: 0, buoyancy: 0, sourceVelocity: [0, 0.65, 0],
        prescribedSource: true, windInletCenter: [-0.31, 0.32, 2.65], windInletHalfSize: [0.09, 0.21, 0.29],
    });
    const changing = createTestGraph(device, props);
    const control = createTestGraph(device, props);
    changing.solver.schedulePhysicsAction(9, { kind: "wind", velocity: [2.5, 0, 0] });
    const before = await sample(device, changing.graph, 8);
    const untouched = await sample(device, control.graph, 8);
    expectEq(bitwiseEqual(stateFloats(before.state), stateFloats(untouched.state)), true, "no change before the action");
    const active = await sample(device, changing.graph, 24);
    const original = await sample(device, control.graph, 24);
    const fanFace = 2 + kDims[0] * (3 + kDims[1] * 4);
    const velocity = stateFloats(active.state)[fanFace * kStride]!;
    expectEq(velocity > stateFloats(original.state)[fanFace * kStride]! + 0.2, true,
        `positive air speed at the fan: ${velocity} m/s`);
    expectEq(bitwiseEqual(stateFloats(active.state), stateFloats(original.state)), false, "fan changes the state");
    const rewound = await sample(device, changing.graph, 8);
    const replay = await sample(device, changing.graph, 24);
    expectEq(bitwiseEqual(stateFloats(rewound.state), stateFloats(untouched.state)), true, "rewind restores the initial inlet");
    expectEq(bitwiseEqual(stateFloats(replay.state), stateFloats(active.state)), true, "skip through the inlet action replays exactly");
});

gpuTest("SmokeFireGrid.secondOrderWindAlsoWorksWithoutAnInlet", async ({ device }) => {
    const props = new Properties({
        ...kGrid, pressureIterations: 18, buoyancy: 0, sourceVelocity: [0, 0.4, 0],
        heatRate: 0, prescribedSource: true, mantaflowStep: true, secondOrderAdvection: true,
    });
    const driven = createTestGraph(device, props);
    const control = createTestGraph(device, props);
    driven.solver.schedulePhysicsAction(9, { kind: "wind", velocity: [2.5, 0, 0] });
    const before = await sample(device, driven.graph, 8);
    const independent = await sample(device, control.graph, 8);
    expectEq(bitwiseEqual(stateFloats(before.state), stateFloats(independent.state)), true, "no wind before the action");
    const after = await sample(device, driven.graph, 32);
    const quiet = await sample(device, control.graph, 32);
    const drift = statistics(stateFloats(after.state)).x - statistics(stateFloats(quiet.state)).x;
    expectEq(drift > 0.004, true, `wind without a fan displaces the plume: ${drift} m`);
    await sample(device, driven.graph, 8);
    const replay = await sample(device, driven.graph, 32);
    expectEq(bitwiseEqual(stateFloats(after.state), stateFloats(replay.state)), true, "moving air replays exactly");
});

gpuTest("SmokeFireGrid.thermalForceChangesRiseAndReplays", async ({ device }) => {
    const properties = {
        ...kGrid, pressureIterations: 36, prescribedSource: true, sourceTemperatureOffset: 25,
        sourceVelocity: [0, 0.35, 0], heatRate: 0, mantaflowStep: true, secondOrderAdvection: true, cooling: 0,
    };
    const grid = (buoyancy: number) => createTestGraph(device, new Properties({ ...properties, buoyancy })).graph;
    const heated = grid(0.06), neutral = grid(0);
    const centerHeight = (cells: Float32Array) => {
        let sum = 0, mass = 0;
        for (let i = 0; i < cells.length / kStride; i++) {
            const density = cells[i * kStride + 4]!;
            const row = Math.floor(i / kDims[0]) % kDims[1];
            sum += density * (row + 0.5) * kGrid.cellSize;
            mass += density;
        }
        return sum / mass;
    };
    const end = 40;
    const warm = await sample(device, heated, end);
    const cold = await sample(device, neutral, end);
    expectEq(centerHeight(stateFloats(warm.state)) > centerHeight(stateFloats(cold.state)) + 0.02, true,
        "temperature-dependent acceleration lifts smoke");
    await sample(device, heated, 0);
    const rewind = await sample(device, heated, end);
    expectEq(bitwiseEqual(stateFloats(rewind.state), stateFloats(warm.state)), true, "heating replays exactly");
});

gpuTest("SmokeFireGrid.morePressureIterationsReduceDivergence", async ({ device }) => {
    const withIterations = (pressureIterations: number) => createTestGraph(device, new Properties({
        ...kGrid, enabled: true, sourceVelocity: [0.4, 2, -0.15], pressureIterations,
    })).graph;
    const rough = divergenceNorm(stateFloats((await sample(device, withIterations(4), 1)).state));
    const refined = divergenceNorm(stateFloats((await sample(device, withIterations(64), 1)).state));
    expectEq(refined < rough * 0.5, true, `pressure reduces flux imbalance: ${refined} vs ${rough} per second`);
});

gpuTest("SmokeFireGrid.conjugatePressureReducesFluxErrorAndReplays", async ({ device }) => {
    const withSolver = (pressureCg: boolean) => createTestGraph(device, new Properties({
        ...kGrid, pressureIterations: 36, pressureCg, mantaflowStep: true, prescribedSource: true,
        sourceVelocity: [0.35, 0.8, -0.12], buoyancy: 0, heatRate: 0,
    })).graph;
    const jacobi = withSolver(false), cg = withSolver(true);
    const expected = await sample(device, cg, 1);
    const oldResidual = divergenceNorm(stateFloats((await sample(device, jacobi, 1)).state));
    const newResidual = divergenceNorm(stateFloats(expected.state));
    expectEq(newResidual < 0.12 * oldResidual, true, `pressure residual: ${oldResidual} to ${newResidual}`);
    const later = await sample(device, cg, 6);
    await sample(device, cg, 0);
    const replay = await sample(device, cg, 6);
    expectEq(bitwiseEqual(stateFloats(later.state), stateFloats(replay.state)), true, "fixed reduction order replays");
});

gpuTest("SmokeFireGrid.fireNeedsFuelAndLeavesResidualSmoke", async ({ device }) => {
    const props = new Properties({
        ...kGrid, fuelRate: 1.8, heatRate: 500, burnRate: 9, ignition: 20, pressureIterations: 12,
    });
    const continuous = createTestGraph(device, props);
    const cut = createTestGraph(device, props);
    cut.solver.schedulePhysicsAction(31, { kind: "emitter", enabled: false });
    const on = statistics(stateFloats((await sample(device, continuous.graph, 80)).state));
    const off = statistics(stateFloats((await sample(device, cut.graph, 80)).state));
    expectEq(on.release > 0.05 && off.release < on.release * 0.3, true, "cutting fuel quenches heat release");
    expectEq(off.fuel < on.fuel && off.mass > 0.02, true, "fuel decreases while residual smoke remains");
});

gpuTest("SmokeFireGrid.windAndVolumeReplayExactlyAcrossCutsAndSeeks", async ({ device }) => {
    const scene = makeScene(device);
    const props = new Properties({
        ...kGrid, pressureIterations: 10, heatRate: 240, smokeRate: 3, sourceVelocity: [0, 0.4, 0],
    });
    const sequential = createTestGraph(device, props, scene);
    const fresh = createTestGraph(device, props, scene);
    const untouched = createTestGraph(device, props, scene);
    const act = (solver: SmokeFireGrid) => {
        solver.schedulePhysicsAction(6, { kind: "wind", velocity: [-1.5, 0, 0] });
        solver.schedulePhysicsAction(6, { kind: "wind", velocity: [2.2, 0, 0] });
    };
    const end = 32;
    setPose(scene, kPoseA);
    for (let step = 0; step < 6; step++) await sample(device, sequential.graph, step);
    act(sequential.solver);
    for (let step = 6; step < end; step++) await sample(device, sequential.graph, step);
    const reference = await sample(device, sequential.graph, end, true);
    const control = await sample(device, untouched.graph, end, true);
    expectEq(bitwiseEqual(reference.image!, control.image!), false, "wind changes the visible plume");
    const deflected = statistics(stateFloats(reference.state)).x;
    const original = statistics(stateFloats(control.state)).x;
    expectEq(deflected > original + 0.04, true, `downwind displacement: ${deflected - original} m`);

    act(fresh.solver);
    setPose(scene, kPoseB);
    const skipped = await sample(device, fresh.graph, end, true);
    expectEq(bitwiseEqual(stateFloats(reference.state), stateFloats(skipped.state)), true, "cut does not change state");
    expectEq(bitwiseEqual(reference.image!, skipped.image!), false, "alternate camera changes projection");
    setPose(scene, kPoseA);
    scene.camera.resetHistory();
    const cut = await sample(device, fresh.graph, end, true);
    await sample(device, fresh.graph, 5);
    const rewind = await sample(device, fresh.graph, end, true);
    for (const result of [cut, rewind]) {
        expectEq(bitwiseEqual(stateFloats(reference.state), stateFloats(result.state)), true, "exact state on return or rewind");
        expectEq(bitwiseEqual(reference.image!, result.image!), true, "exact render at the same camera");
    }

    const light = scene.getLight(0);
    light.intensity = new float3(0, 0, 0);
    scene.updateLights();
    const unlit = await sample(device, fresh.graph, end, true);
    expectEq(bitwiseEqual(stateFloats(reference.state), stateFloats(unlit.state)), true, "lighting leaves simulation untouched");
    expectEq(bitwiseEqual(reference.image!, unlit.image!), false, "volume responds to the scene light");
    light.type = LightType.Rect;
    light.transMat = matrixFromTranslation(new float3(0, 0.7, 2.05));
    light.intensity = new float3(1, 2, 3);
    scene.updateLights();
    const areaLit = await sample(device, fresh.graph, end, true);
    expectEq(bitwiseEqual(unlit.image!, areaLit.image!), false, "an area light illuminates the solved plume");
});

gpuTest("SmokeFireGrid.rawDisplayBindingMatchesSameGraphVolume", async ({ device }) => {
    const scene = makeScene(device);
    setPose(scene, kPoseA);
    const props = new Properties({ ...kGrid, pressureIterations: 4 });
    const combined = createTestGraph(device, props, scene);
    const solver = createTestGraph(device, props);
    const step = 24;
    const expected = (await sample(device, combined.graph, step, true)).image;
    await sample(device, solver.graph, step);

    const display = new RenderGraph(device, "External smoke display");
    display.onResize(64, 64);
    display.setScene(scene);
    addVolume(device, display);
    display.markOutput(kImage);
    const cells = solver.graph.getOutputResource(kCells)!;
    const domain = solver.graph.getOutputResource(kDomain)!;
    display.setInput("Volume.cells", cells);
    display.setInput("Volume.domain", domain);
    display.execute(device.renderContext);
    const image = await read(device, display.getOutput(kImage)!);
    expectEq(bitwiseEqual(expected!, image), true, "external volume uses the same GPU buffers");

    display.setInput("Volume.domain", cells);
    let rejected = false;
    try {
        display.execute(device.renderContext);
    } catch (error) {
        rejected = String(error).includes("Invalid external raw buffer binding");
    }
    expectEq(rejected, true, "reject incompatible raw layouts before execution");
});

gpuTest("SmokeFireGrid.sizedExternalRawBufferMustMatchItsWidth", async ({ device }) => {
    // Guard for the unsized-raw-buffer fix (cause 2c368a31): width 0 inputs accept any size, but a sized raw input bound
    // to a buffer of another size must still be refused at compile time.
    const scene = makeScene(device);
    const solver = createTestGraph(device, new Properties({ ...kGrid, pressureIterations: 4 }));
    await sample(device, solver.graph, 1);
    const domain = solver.graph.getOutputResource(kDomain);
    if (!(domain instanceof Buffer)) throw new Error("Missing domain buffer.");
    const display = new RenderGraph(device, "Wrong-size raw binding");
    display.onResize(16, 16);
    display.setScene(scene);
    addVolume(device, display);
    display.markOutput(kImage);
    display.setInput("Volume.cells", solver.graph.getOutputResource(kCells)!);
    const wrong = new Buffer(device, { size: domain.size + 16, bindFlags: ResourceBindFlags.ShaderResource | ResourceBindFlags.UnorderedAccess, name: "WrongSizeDomain" });
    display.setInput("Volume.domain", wrong);
    let rejected = false;
    try {
        display.execute(device.renderContext);
    } catch (error) {
        rejected = String(error).includes("Invalid external raw buffer binding");
    }
    expectEq(rejected, true, "a sized raw input refuses a buffer of another size");
});

gpuTest("SmokeFireGrid.publishesTheActualSourceForPlacementChecks", async ({ device }) => {
    const original = [0, 0.25, 2.65];
    const moved = [0.09, 0.25, 2.65];
    for (const source of [original, moved]) {
        const { graph } = createTestGraph(device, new Properties({ ...kGrid, source }));
        await sample(device, graph, 0);
        const buffer = graph.getOutputResource(kSource);
        if (!(buffer instanceof Buffer)) throw new Error("Missing source buffer.");
        const floats = stateFloats(await device.renderContext.readBuffer(buffer));
        expectEq(floats.length, 4, "XYZ and radius");
        near(floats[0]!, source[0]!, 1e-6, "source X follows the actual position used by the solver");
        near(floats[3]!, kGrid.radius, 1e-6, "actual source radius");
    }
});

gpuTest("SmokeFireGrid.confinementAndAdvectedDetailStayReproducible", async ({ device }) => {
    const scene = makeScene(device);
    setPose(scene, kPoseA);
    const settings = { ...kGrid, pressureIterations: 8, vorticity: 3.5, detailStrength: 1.0, heatRate: 310 };
    const detailed = createTestGraph(device, new Properties(settings), scene);
    const alternateSeed = createTestGraph(device, new Properties({ ...settings, detailSeed: 4407 }));
    const coarseVorticity = createTestGraph(device, new Properties({ ...settings, detailStrength: 0 }));
    const coarseNeutral = createTestGraph(device, new Properties({ ...settings, detailStrength: 0, vorticity: 0 }));
    async function detail(graph: RenderGraph) {
        const buffer = graph.getOutputResource(kFine);
        if (!(buffer instanceof Buffer)) throw new Error("Missing high-resolution smoke.");
        return stateFloats(await device.renderContext.readBuffer(buffer));
    }
    const action = { kind: "wind", velocity: [1.8, 0, 0] };
    for (const rig of [detailed, alternateSeed, coarseVorticity, coarseNeutral]) rig.solver.schedulePhysicsAction(5, action);
    const expected = await sample(device, detailed.graph, 24, true);
    const expectedFine = await detail(detailed.graph);
    expectEq(expectedFine.length, 4 * 8 * kDims[0] * kDims[1] * kDims[2], "2× resolution on every axis");
    expectEq(expectedFine.every(Number.isFinite) && expectedFine.some((value) => value > 0), true, "active fine voxels");
    const seeded = await sample(device, alternateSeed.graph, 24);
    expectEq(bitwiseEqual(stateFloats(expected.state), stateFloats(seeded.state)), true, "upres seed leaves dynamics intact");
    expectEq(bitwiseEqual(expectedFine, await detail(alternateSeed.graph)), false, "different detail seed changes fine field");
    const vorticalState = await sample(device, coarseVorticity.graph, 24);
    expectEq(bitwiseEqual(stateFloats(expected.state), stateFloats(vorticalState.state)), true, "upres leaves coarse dynamics intact");
    const neutralState = await sample(device, coarseNeutral.graph, 24);
    expectEq(bitwiseEqual(stateFloats(vorticalState.state), stateFloats(neutralState.state)), false, "confinement changes the motion");
    setPose(scene, kPoseB);
    await sample(device, detailed.graph, 4);
    setPose(scene, kPoseA);
    scene.camera.resetHistory();
    const replay = await sample(device, detailed.graph, 24, true);
    expectEq(bitwiseEqual(stateFloats(expected.state), stateFloats(replay.state)), true, "rewound coarse state");
    expectEq(bitwiseEqual(expectedFine, await detail(detailed.graph)), true, "rewound advected detail");
    expectEq(bitwiseEqual(expected.image!, replay.image!), true, "rewound lit appearance");
    detailed.graph.getPass("Volume")!.setProperties(new Properties({ shadowSteps: 0 }));
    const unshadowed = await sample(device, detailed.graph, 24, true);
    const radiance = (pixels: Float32Array) => pixels.reduce((sum, value, index) => index % 4 === 3 ? sum : sum + value, 0);
    expectEq(radiance(unshadowed.image!) > radiance(replay.image!), true, "thick smoke attenuates incident light");
});

gpuTest("SmokeFireGrid.thermalEmissionFollowsTemperatureWithWarmColor", async ({ device }) => {
    const scene = makeScene(device);
    setPose(scene, kPoseA);
    const medium = { medium: "Fire", thermalEmission: true, densityScale: 0, emissionStrength: 4 };
    const make = (heatRate: number) => createTestGraph(device, new Properties({
        ...kGrid, ignition: 0, heatRate, fuelRate: 1.8, burnRate: 9, buoyancy: 0.001,
        pressureIterations: 8, detailStrength: 1, sourceVelocity: [0, 0.2, 0],
    }), scene, medium);
    const cold = make(70);
    const hot = make(7100);
    const c = await sample(device, cold.graph, 32, true);
    const h = await sample(device, hot.graph, 32, true);
    expectEq(c.image!.every((value) => Math.abs(value - 0.12) < 1e-6), true, "cool material produces no visible emission");
    const channels = [0, 0, 0];
    for (let i = 0; i < h.image!.length; i += 4) {
        for (let axis = 0; axis < 3; axis++) channels[axis]! += h.image![i + axis]! - c.image![i + axis]!;
    }
    expectEq(channels[0]! > 0.05 && channels[0]! > channels[1]! && channels[1]! >= channels[2]!,
        true, "the hot burn emits warm blackbody radiance");
});
