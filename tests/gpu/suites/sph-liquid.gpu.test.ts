import {
    Buffer,
    RenderGraph,
    createPass,
    decodeNormal2x16Host,
    type Device,
    type PropertyValue,
} from "@web-falcor/falcor";
import type { SPHLiquid } from "@web-falcor/render-passes";
import { checkPhysicsGraph } from "../../../v2r/physics-geometry.js";
import { expectEq, gpuTest } from "../harness/registry.js";

function fixture(device: Device, options: Record<string, PropertyValue>, extract = false, splashsurf = false) {
    const graph = new RenderGraph(device, "SPHLiquid fixture");
    const water = createPass(device, "SPHLiquid", options) as SPHLiquid;
    graph.addPass(water, "Water");
    graph.markOutput("Water.particles");
    if (extract) {
        graph.addPass(
            createPass(device, "LiquidSurface", {
                ...(splashsurf
                    ? { x: 12, y: 12, z: 12, origin: [-0.36, 0.14, -0.36], cellSize: [0.06, 0.06, 0.06] }
                    : { x: 8, y: 8, z: 8, origin: [-0.4, 0.1, -0.4], cellSize: [0.1, 0.1, 0.1] }),
                radius: 0.29,
                iso: splashsurf ? 0.2 / 3.5 : 0.2,
                splashsurf,
            }),
            "Surface",
        );
        graph.addEdge("Water.particles", "Surface.particles");
        graph.markOutput("Surface.vertices");
    }
    async function sample(step: number, field = "Water.particles") {
        water.setPhysicsStep(step);
        graph.execute(device.renderContext);
        const result = graph.getOutputResource(field);
        if (!(result instanceof Buffer)) throw new Error("Missing SPH output.");
        const bytes = await device.renderContext.readBuffer(result);
        return new Float32Array(bytes.buffer, bytes.byteOffset, bytes.byteLength / 4);
    }
    return { water, sample };
}

gpuTest("SPHLiquid.oneParticleConstrainedFreeFall", async ({ device }) => {
    const { sample } = fixture(device, {
        width: 1,
        height: 1,
        depth: 1,
        origin: [-1.12, 0.46, 0],
        gravity: [0, -10, 0],
        substeps: 1,
        stepSeconds: 0.025,
    });
    const start = await sample(0);
    const next = await sample(1);
    expectEq(Math.abs(next[1]! - start[1]! + 0.00625) < 1 / 4096, true);
    expectEq(next[5], start[1], "previous absolute step");
    expectEq(next[3], 1, "isolated particle's normalized density");
    const floor = await sample(50);
    expectEq(floor[1], Math.round(0.1 * 4096) / 4096, "fixed-point floor");
});

gpuTest("SPHLiquid.marchingTetrahedraApproximatesIsolatedKernel", async ({ device }) => {
    const { sample } = fixture(
        device,
        {
            width: 1,
            height: 1,
            depth: 1,
            origin: [0, 0.5, 0],
            gateOpen: true,
            low: [-1, 0.1, -0.5],
            high: [1, 1.2, 0.5],
            gateX: 0,
        },
        true,
    );
    const particle = await sample(0);
    const surface = await sample(0, "Surface.vertices");
    const analyticRadius = 0.29 * Math.sqrt(1 - Math.cbrt(0.2));
    let active = 0;
    for (let offset = 0; offset < surface.length; offset += 8) {
        if (surface[offset + 3] === 0) continue;
        active++;
        const radius = Math.hypot(
            surface[offset]! - particle[0]!,
            surface[offset + 1]! - particle[1]!,
            surface[offset + 2]! - particle[2]!,
        );
        expectEq(Math.abs(radius - analyticRadius) < 0.04, true, "vertex is within the lattice's interpolation error");
        expectEq(surface[offset], surface[offset + 4], "initial previous point");
    }
    expectEq(active > 300 && active % 3 === 0, true);
});

gpuTest("SPHLiquid.gateActionReplaysThroughSurfaceStage", async ({ device }) => {
    const result = await checkPhysicsGraph(
        device,
        {
            passes: [
                { id: "Water", type: "SPHLiquid", params: { width: 3, height: 4, depth: 3 } },
                { id: "Surface", type: "LiquidSurface", params: { x: 7, y: 5, z: 5 } },
            ],
            edges: ["Water.particles -> Surface.particles"],
            outputs: ["Water.particles", "Water.gate", "Surface.vertices"],
        },
        { finalStep: 18, fps: 60, actions: [{ pass: "Water", step: 7, value: { kind: "gate" } }] },
    );
    expectEq(result.replayExact, true);
    expectEq(result.outputs["Water.particles"], 36 * 48);
    expectEq(result.outputs["Surface.vertices"], 7 * 5 * 5 * 36 * 32);
});

gpuTest("SPHLiquid.splashsurfSplineReconstructsOutwardSphere", async ({ device }) => {
    const options = {
        width: 1,
        height: 1,
        depth: 1,
        origin: [0, 0.5, 0],
        gateOpen: true,
        low: [-1, 0.1, -0.5],
        high: [1, 1.2, 0.5],
        gateX: 0,
    };
    const { sample } = fixture(device, options, true, true);
    const p = await sample(0);
    const b = await sample(0, "Surface.vertices");
    const encoded = new Uint32Array(b.buffer, b.byteOffset, b.length);
    // At the selected contour, 0.25 * (2 - q)^3 = 0.2 and q = 2r / support.
    const analyticRadius = 0.29 * (2 - Math.cbrt(0.8)) * 0.5;
    let count = 0;
    for (let offset = 0; offset < b.length; offset += 8) {
        if (b[offset + 3] === 0) continue;
        count++;
        const [x, y, z] = decodeNormal2x16Host(encoded[offset + 7]!);
        const dx = b[offset]! - p[0]!,
            dy = b[offset + 1]! - p[1]!,
            dz = b[offset + 2]! - p[2]!;
        const radius = Math.hypot(dx, dy, dz);
        expectEq(
            Math.abs(radius - analyticRadius) < 0.03,
            true,
            `cubic spline contour at radius ${radius}, target ${analyticRadius}`,
        );
        const alignment = (x * dx + y * dy + z * dz) / radius;
        expectEq(alignment > 0.9, true, "gradient points outward along the sphere");
    }
    expectEq(count > 100 && count % 3 === 0, true);
});

gpuTest("SPHLiquid.reconstructedDensityIgnoresPublishedPressureDensity", async ({ device }) => {
    const check = async (restDensity: number, fluidDensity: boolean) => {
        const output = await checkPhysicsGraph(device, {
            passes: [
                { id: "Water", type: "SPHLiquid", params: {
                    width: 1, height: 1, depth: 1, origin: [0, 0.5, 0], gateOpen: true, restDensity,
                } },
                { id: "Surface", type: "LiquidSurface", params: {
                    x: 12, y: 12, z: 12, origin: [-0.36, 0.14, -0.36], cellSize: [0.06, 0.06, 0.06],
                    radius: 0.29, iso: 0.2, splashsurf: true, meshReconstruction: true, fluidDensity,
                } },
            ],
            edges: ["Water.particles -> Surface.particles"],
            outputs: ["Water.particles", "Surface.vertices"],
        }, { finalStep: 2, fps: 60, sampleSteps: [0] });
        expectEq(output.replayExact, true);
        return output.snapshots![0]!.sha256;
    };
    const isolated = await check(1, true);
    const wallDensity = await check(10, true);
    const legacy = await check(10, false);
    expectEq(isolated["Water.particles"] === wallDensity["Water.particles"], false, "pressure densities differ");
    expectEq(isolated["Surface.vertices"], wallDensity["Surface.vertices"], "surface normalization uses fluid weight");
    expectEq(wallDensity["Surface.vertices"] === legacy["Surface.vertices"], false, "the isolated contour remains visible");
});

gpuTest("SPHLiquid.sharedCubeEdgesSmoothAndReplay", async ({ device }) => {
    const spec = {
        passes: [
            { id: "Water", type: "SPHLiquid", params: { width: 3, height: 4, depth: 3 } },
            {
                id: "Surface",
                type: "LiquidSurface",
                params: { x: 13, y: 7, z: 7, iso: 0.24, splashsurf: true, meshReconstruction: true },
            },
        ],
        edges: ["Water.particles -> Surface.particles"],
        outputs: ["Water.particles", "Water.gate", "Surface.vertices"],
    };
    const check = { finalStep: 18, fps: 60, actions: [{ pass: "Water", step: 7, value: { kind: "gate" } }] };
    const smooth = await checkPhysicsGraph(device, spec, check);
    expectEq(smooth.replayExact, true);
    expectEq(smooth.outputs["Surface.vertices"], 13 * 7 * 7 * 15 * 32);
    Object.assign(spec.passes[1]!.params, { positionIterations: 0, normalIterations: 0 });
    const faceted = await checkPhysicsGraph(device, spec, check);
    expectEq(smooth.sha256["Water.particles"], faceted.sha256["Water.particles"]);
    expectEq(smooth.sha256["Surface.vertices"] !== faceted.sha256["Surface.vertices"], true);
});

gpuTest("SPHLiquid.dfsphRelievesCompressionAndReplays", async ({ device }) => {
    const params = {
        width: 5,
        height: 4,
        depth: 4,
        origin: [-0.25, 0.32, -0.17],
        low: [-1, 0.1, -0.5],
        high: [1, 1.2, 0.5],
        gateX: 0.5,
        dfsph: true,
        restDensity: 3.5,
        pressure: 530,
        gravity: [0, 0, 0],
    };
    const compressed = await fixture(device, { ...params, pressure: 0 }).sample(7);
    const expanded = await fixture(device, params).sample(7);
    const meanDensity = (p: Float32Array) => {
        let sum = 0;
        for (let i = 3; i < p.length; i += 12) sum += p[i]!;
        return (12 * sum) / p.length;
    };
    expectEq(meanDensity(expanded) < meanDensity(compressed) - 0.2, true, "projection reduces excess density");

    const checked = await checkPhysicsGraph(
        device,
        {
            passes: [{ id: "Water", type: "SPHLiquid", params }],
            edges: [],
            outputs: ["Water.particles", "Water.gate"],
        },
        {
            finalStep: 19,
            fps: 60,
            actions: [
                { pass: "Water", step: 7, value: { kind: "gate" } },
                { pass: "Water", step: 8, value: { kind: "viscosity", value: 11 } },
            ],
        },
    );
    expectEq(checked.replayExact, true);
});

gpuTest("SPHLiquid.staticWallContributesKernelSupport", async ({ device }) => {
    const options = {
        width: 1, height: 1, depth: 1, spacing: 0.08, smoothing: 0.176,
        low: [-1, 0, -1], high: [1, 1, 1], origin: [0, 0.04, 0],
        gateX: 0.5, gateOpen: true, gravity: [0, 0, 0], dfsph: true,
        restDensity: 9, substeps: 1, viscosity: 0, wallRestitution: 0,
    };
    const dry = fixture(device, options);
    const supported = fixture(device, { ...options, wallPressure: true });
    const initial = await supported.sample(0);
    const start = await supported.sample(1);
    const baseline = await dry.sample(1);
    expectEq(baseline[3], 1, "one isolated particle has only its own volume");
    expectEq(start[3]! > baseline[3]! + 1, true, "stationary wall samples contribute density");
    expectEq(start[1], initial[1], "a supported and unforced particle stays at rest");
    const compressed = fixture(device, { ...options, wallPressure: true, restDensity: 1.5 });
    const released = await compressed.sample(1);
    expectEq(released[1]! > initial[1]!, true, "solid volume pushes compressed liquid inward");
});

gpuTest("SPHLiquid.flagsAnExhaustedNeighbourBudget", async ({ device }) => {
    const { sample } = fixture(device, {
        dfsph: true, neighbourBudget: 1, width: 3, height: 3, depth: 3, substeps: 1,
    });
    const initial = await sample(0);
    const stepped = await sample(1);
    expectEq(initial[3]! > 0, true, "fresh state does not report overflow");
    expectEq(stepped[3], -1, "overflow is visible in particle state");
    expectEq((await sample(0))[3], initial[3], "rewind clears diagnostic state");
});

gpuTest("SPHLiquid.compactRefinedBlockReplaysWithReconstructedSurface", async ({ device }) => {
    const result = await checkPhysicsGraph(
        device,
        {
            passes: [
                { id: "Water", type: "SPHLiquid", params: {
                    width: 11, height: 10, depth: 10, origin: [-0.3, 0.18, -0.26],
                    spacing: 0.055, smoothing: 0.121, restDensity: 6.89,
                    gateX: 0.82, neighbourBudget: 128, wallPressure: true,
                    dfsph: true, substeps: 1,
                } },
                { id: "Surface", type: "LiquidSurface", params: {
                    x: 12, y: 9, z: 9, origin: [-0.43, 0.07, -0.39], cellSize: [0.075, 0.075, 0.09],
                    splashsurf: true, meshReconstruction: true, iso: 0.31, radius: 0.121,
                } },
            ],
            edges: ["Water.particles -> Surface.particles"],
            outputs: ["Water.particles", "Surface.vertices"],
        },
        { finalStep: 4, fps: 60, sampleSteps: [0, 2], actions: [{ pass: "Water", step: 1, value: { kind: "gate" } }] },
    );
    expectEq(result.replayExact, true);
    expectEq(result.outputs["Water.particles"], 1100 * 48);
    expectEq(result.outputs["Surface.vertices"], 12 * 9 * 9 * 15 * 32);
});

gpuTest("SPHLiquid.cubicReferenceKernelMatchesTwoParticleDensityAndReplays", async ({ device }) => {
    const { sample } = fixture(device, {
        width: 2, height: 1, depth: 1, origin: [-0.3, 0.5, 0],
        spacing: 0.01, smoothing: 0.02, dfsph: true, cubicKernel: true, gateX: 0.4,
        gravity: [0, 0, 0], restDensity: 3, substeps: 1,
    });
    const first = await sample(1);
    expectEq(first[3], 1.25, "cubic kernel is 1 at the origin and one quarter at half the support radius");
    expectEq(first[15], 1.25, "the neighbour's density is symmetric");
    const last = await sample(8);
    await sample(0);
    const replay = new Uint32Array((await sample(8)).buffer);
    expectEq(new Uint32Array(last.buffer).every((word, i) => word === replay[i]), true, "exact cubic rewind");
});
