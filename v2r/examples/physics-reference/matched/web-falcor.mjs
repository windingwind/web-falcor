import assert from "node:assert/strict";
import { createHash } from "node:crypto";
import { mkdir, readFile, writeFile } from "node:fs/promises";
import { join } from "node:path";
import { call, physicsRenderGraph, stateBytes } from "../../physics-replay.mjs";
import { boxProp, clothProp, physicsBenchSceneUrl } from "../../physics-scene.mjs";
import { planarSurfaceIso, referenceDensity } from "./water-density.mjs";

const [kind, output] = process.argv.slice(2);
const newton = process.env.V2R_NEWTON_REFERENCE === "1";
const settings = JSON.parse(await readFile(new URL("settings.json", import.meta.url)));
const spec = settings[kind];
if (!spec?.camera || !output)
    throw new Error("Usage: node web-falcor.mjs rigid|cloth|water|smoke OUTPUT");

const stepSeconds = 1 / settings.fps;
const readVector = (bytes, offset, count) =>
    Array.from({ length: count }, (_, i) => bytes.readFloatLE(offset + i * 4));
const deck = boxProp("Slate deck", [0, -0.05, 0], [2.3, 0.05, 1.35], [0.13, 0.16, 0.2]);

function fixtures() {
    const { steps, snapshot, camera, ...parameters } = spec;
    if (kind === "rigid") {
        const palette = [[0.26, 0.42, 0.59], [0.86, 0.35, 0.063], [0.36, 0.54, 0.27], [0.58, 0.17, 0.075]];
        const bodies = parameters.bodies.map((body, i) => boxProp("Crate " + (i + 1), [0, 0, 0], body.extent, palette[i]));
        const name = "Rigid.bodies";
        return {
            props: [deck, ...bodies],
            passes: [{ id: "Rigid", type: "RigidBodies", params: { ...parameters, gravity: settings.gravity, stepSeconds, rotation: true, contactManifold: true, ...(newton && { solver: "xpbd" }) } }],
            bindings: bodies.map((_, body) => ({ mesh: body + 1, output: name, stride: 24, previous: 4, body, orientation: [12, 16] })),
            outputs: [name],
            measure(result) {
                const bytes = stateBytes(result, name);
                return bodies.map((_, i) => ({
                    position: readVector(bytes, i * 96, 3),
                    orientation: readVector(bytes, i * 96 + 48, 4),
                }));
            },
        };
    }
    if (kind === "cloth") {
        const { columns, rows, spacing, origin, substeps, iterations, vertexMassKg, elasticStiffnessNPerM } = parameters;
        const mesh = clothProp(parameters);
        const support = boxProp("Cloth support", [0, origin[1] + 0.02, 0], [0.51, 0.02, 0.017], [0.28, 0.21, 0.1]);
        const name = "Cloth.vertices";
        const edges = new Map();
        for (let i = 0; i < mesh.indices.length; i += 3) {
            const tri = mesh.indices.subarray(i, i + 3);
            for (let edge = 0; edge < 3; edge++) {
                const [a, b] = [tri[edge], tri[(edge + 1) % 3]].sort((left, right) => left - right);
                if (!edges.has(a * columns * rows + b)) edges.set(a * columns * rows + b, [a, b]);
            }
        }
        return {
            props: [deck, support, mesh],
            passes: [{ id: "Cloth", type: "XPBDCloth", params: {
                columns, rows, spacing, origin, substeps, iterations, stepSeconds,
                gravity: settings.gravity, wind: [0, 0, 0], damping: 1, floor: -1000,
                ...(newton ? {
                    newton,
                    // Match Blender's total configured vertex mass across the full sheet area.
                    arealDensity: columns * rows * vertexMassKg / ((columns - 1) * (rows - 1) * spacing ** 2),
                    compliance: 1 / elasticStiffnessNPerM,
                } : { compliance: vertexMassKg / elasticStiffnessNPerM }),
            } }],
            actions: [["Cloth", 1, { kind: "pins", mask: 1 }]],
            bindings: [{ mesh: 2, output: name, stride: 12, previous: 4 }],
            outputs: [name],
            measure(result) {
                const bytes = stateBytes(result, name);
                const positions = Array.from({ length: columns * rows }, (_, i) => readVector(bytes, i * 48, 3));
                let maxStretch = 0;
                for (const [a, b] of edges.values()) {
                    const rest = Math.hypot(...mesh.positions.subarray(a * 3, a * 3 + 3).map((x, axis) => x - mesh.positions[b * 3 + axis]));
                    const current = Math.hypot(...positions[a].map((x, axis) => x - positions[b][axis]));
                    maxStretch = Math.max(maxStretch, current / rest - 1);
                }
                return { corner: positions[columns - 1], pin: positions[0], maxStretch };
            },
        };
    }
    if (kind === "water") return water();
    const {
        low, high, cellSize, source, radius, initialVelocity, windStep, windVelocity, windInletCenter, windInletHalfSize,
        windProbe, heatProbe, thermal, surfaceBandCells,
    } = parameters;
    const useThermal = process.env.V2R_SMOKE_THERMAL === "1";
    const reference = process.env.V2R_SMOKE_REFERENCE_STEP === "1";
    const pressureCg = process.env.V2R_SMOKE_CG === "1";
    const matchSurfaceBand = process.env.V2R_SMOKE_INLET_SHELL === "1";
    const gravityOverExtent = -settings.gravity[1] / Math.max(...high.map((x, i) => x - low[i]));
    const buoyancy = useThermal ? gravityOverExtent * thermal.thermalBuoyancy / thermal.kelvinPerHeatUnit : 0;
    const [width, height, depth] = high.map((v, i) => Math.round((v - low[i]) / cellSize));
    const base = boxProp("Smoke housing", [0, 0.03, 0], [0.13, 0.03, 0.13], [0.42, 0.23, 0.085]);
    return {
        props: [deck, base],
        passes: [{ id: "Smoke", type: "SmokeFireGrid", params: {
            width, height, depth, cellSize, low, source, radius, stepSeconds,
            sourceVelocity: initialVelocity, prescribedSource: true, sourceDensity: 1,
            smokeRate: 0, heatRate: 0, buoyancy, dissipation: 0, cooling: 0, pressureIterations: pressureCg ? 48 : 60,
            mantaflowStep: reference, pressureCg,
            secondOrderAdvection: process.env.V2R_SMOKE_SECOND_ORDER === "1",
            inletSurfaceBand: matchSurfaceBand ? cellSize * surfaceBandCells : 0,
            sourceTemperatureOffset: useThermal ? thermal.sourceHeat * thermal.kelvinPerHeatUnit : 0,
            densityBuoyancy: useThermal ? gravityOverExtent * thermal.densityBuoyancy : 0,
            windInletCenter, windInletHalfSize,
        } }],
        actions: [["Smoke", windStep, { kind: "wind", velocity: windVelocity }]],
        renderBindings: [{ output: "Smoke.cells", input: "Volume.cells" }, { output: "Smoke.domain", input: "Volume.domain" }],
        outputs: ["Smoke.cells", "Smoke.domain"],
        volume: { lightType: "Scene", steps: 60, shadowSteps: 5, densityScale: 27, ambient: [0.16, 0.18, 0.2] },
        measure(result) {
            const bytes = stateBytes(result, "Smoke.cells");
            const upper = Math.round((source[1] + 2 * radius - low[1]) / cellSize);
            let sumRho = 0, sumY = 0, upperRho = 0, upperX = 0;
            for (let z = 0; z < depth; z++) for (let y = 0; y < height; y++) for (let x = 0; x < width; x++) {
                const rho = bytes.readFloatLE(32 * (x + width * (y + height * z)) + 16);
                sumRho += rho;
                sumY += rho * (low[1] + (y + 0.5) * cellSize);
                if (y >= upper) {
                    upperRho += rho;
                    upperX += rho * (low[0] + (x + 0.5) * cellSize);
                }
            }
            const strides = [1, width, width * height];
            const probe = (world, axis) => {
                const grid = world.map((v, i) => Math.round((v - low[i]) / cellSize - 0.5));
                const cell = grid[0] + width * (grid[1] + height * grid[2]);
                // Web-Falcor stores positive-face velocities in metres per second.
                const at = (i) => bytes.readFloatLE(32 * i + 4 * axis);
                return 0.5 * (at(cell) + at(cell - strides[axis]));
            };
            return {
                centerHeight: sumRho ? sumY / sumRho : null,
                upperCenterX: upperRho ? upperX / upperRho : null,
                windProbeMps: probe(windProbe, 0), heatProbeMps: probe(heatProbe, 1),
            };
        },
    };
}

function water() {
    const { low, high, initialLow, initialHigh, substeps } = spec;
    const cubicKernel = process.env.V2R_WATER_CUBIC === "1";
    const fine = cubicKernel || process.env.V2R_WATER_FINE_WALL === "1";
    const spacing = fine ? spec.spacing / 2 : spec.spacing;
    const support = 2.2 * spacing;
    const [width, height, depth] = initialHigh.map((v, i) => Math.round((v - initialLow[i]) / spacing));
    const origin = initialLow.map((v) => v + spacing / 2);
    const dims = fine ? [41, 15, 10] : [40, 14, 11];
    const padding = fine ? 0.055 : 0.15;
    const restDensity = fine ? referenceDensity(spacing, support, cubicKernel) : 6.89;
    const surface = {
        x: dims[0], y: dims[1], z: dims[2],
        origin: low.map((v) => v - padding),
        cellSize: high.map((v, i) => (v - low[i] + padding * 2) / dims[i]),
        radius: support, iso: fine ? planarSurfaceIso(spacing, support, restDensity) : 0.31,
        splashsurf: true, meshReconstruction: true,
    };
    const count = width * height * depth;
    const vertices = dims.reduce((a, b) => a * b, 15);
    const positions = new Float32Array(vertices * 3);
    const indices = Uint32Array.from({ length: vertices }, (_, i) => i);
    for (let i = 0; i < vertices; i++) {
        const cell = Math.floor(i / 15);
        const x = cell % dims[0], y = Math.floor(cell / dims[0]) % dims[1], z = Math.floor(cell / (dims[0] * dims[1]));
        positions.set([surface.origin[0] + x * surface.cellSize[0] + i % 15 * 0.001,
            surface.origin[1] + y * surface.cellSize[1] + (i % 3 === 1 ? 0.01 : 0),
            surface.origin[2] + z * surface.cellSize[2] + (i % 3 === 2 ? 0.01 : 0)], i * 3);
    }
    const name = "Water.particles";
    const mesh = "Surface.vertices";
    return {
        props: [deck, { name: "Reconstructed liquid", positions, indices, color: [0.18, 0.53, 0.64], metallic: 0.12, roughness: 0.11 }],
        passes: [{ id: "Water", type: "SPHLiquid", params: {
            width, height, depth, spacing, smoothing: support, restDensity,
            pressure: 530, viscosity: 0, low, high, origin, gateX: initialHigh[0],
            stepSeconds, substeps, dfsph: true, gravity: settings.gravity,
            ...(fine && { wallPressure: true, wallRestitution: 0, neighbourBudget: 160 }),
            ...(cubicKernel && { cubicKernel }),
        } }, { id: "Surface", type: "LiquidSurface", params: surface }],
        edges: [name + " -> Surface.particles"],
        actions: [["Water", 1, { kind: "gate" }]],
        bindings: [{ mesh: 1, output: mesh, stride: 8, previous: 4, normalOct: 7 }],
        outputs: [name, mesh],
        measure(result) {
            const particles = stateBytes(result, name);
            assert.equal(particles.length, 48 * count);
            let particleFront = -Infinity, maxSpeed = 0;
            for (let i = 0; i < count; i++) {
                assert.ok(particles.readFloatLE(i * 48 + 12) >= 0, "liquid neighbour capacity exceeded");
                particleFront = Math.max(particleFront, particles.readFloatLE(i * 48));
                maxSpeed = Math.max(maxSpeed, Math.hypot(...readVector(particles, i * 48 + 32, 3)));
            }
            const bytes = stateBytes(result, mesh);
            let meshFront = -Infinity, wetFront = -Infinity, signedVolume = 0;
            const heights = [];
            for (let offset = 0; offset < bytes.length; offset += 96) {
                if (bytes.readFloatLE(offset + 12) !== 1) continue;
                const [a, b, c] = [0, 32, 64].map((o) => readVector(bytes, offset + o, 3));
                meshFront = Math.max(meshFront, a[0], b[0], c[0]);
                heights.push(a[1], b[1], c[1]);
                for (const p of [a, b, c])
                    if (p[1] <= initialLow[1] + 0.10) wetFront = Math.max(wetFront, p[0]);
                signedVolume += a[0] * (b[1] * c[2] - b[2] * c[1]) +
                    a[1] * (b[2] * c[0] - b[0] * c[2]) + a[2] * (b[0] * c[1] - b[1] * c[0]);
            }
            heights.sort((a, b) => a - b);
            assert.ok(heights.length > 0, "Expected at least one liquid triangle");
            return { meshFront, wetFront: Number.isFinite(wetFront) ? wetFront : null, meshHeight: heights[Math.round(0.95 * (heights.length - 1))],
                meshVolume: Math.abs(signedVolume / 6), particleFront, maxSpeed, particleVolume: count * spacing ** 3 };
        },
    };
}

function writePreview(path, image) {
    const { w, h, b64 } = image;
    const rgba = Buffer.from(b64, "base64");
    const rgb = Buffer.alloc(3 * w * h);
    const stride = rgba.length / h;
    for (let y = 0; y < h; y++)
        for (let x = 0; x < w; x++) {
            const from = stride * y + 4 * x;
            rgba.copy(rgb, 3 * (w * y + x), from, from + 3);
        }
    return writeFile(path, Buffer.concat([Buffer.from(`P6\n${w} ${h}\n255\n`), rgb]));
}

const fixture = fixtures();
const { props, passes, outputs, bindings = [], actions = [], edges = [], measure, volume } = fixture;
const graph = { passes, edges, outputs };
const render = physicsRenderGraph({ volume });
const useSharedClock = process.env.V2R_PHYSICS_CLOCK === "1";
const clock = useSharedClock ? { units: "SI", stepSeconds } : undefined;
const physics = { graph, bindings, bvh: "gpu", renderBindings: fixture.renderBindings, clock };
const cuts = ["Display.dst", "G.mvec", "Ray.posW"];
const otherCamera = { ...spec.camera, origin: [-spec.camera.origin[0], ...spec.camera.origin.slice(1)] };

async function start() {
    const fps = useSharedClock ? 24 : settings.fps;
    await call("beginSeq", render, { width: settings.size, height: settings.size, physics, fps });
    for (const [pass, step, action] of actions) await call("physicsAction", pass, step, action);
}
function frame(step, camera = spec.camera, cut = true, readback = [], time = step * stepSeconds) {
    return call("stepSeq", { physicsStep: step, time, camera, cut, readback, physicsReadback: outputs });
}
function compare(a, b, compareImages) {
    for (const name of outputs)
        assert.ok(stateBytes(a, name).equals(stateBytes(b, name)), name + " differs during replay");
    if (compareImages)
        for (const name of cuts)
            assert.equal(a.images[name].b64, b.images[name].b64, name + " differs during replay");
}

await mkdir(output, { recursive: true });
await call("init");
const adapter = await call("adapterReport");
await call("loadScene", physicsBenchSceneUrl(props, settings.lights), [0.042, 0.053, 0.072]);
const steps = [];
try {
    await start();
    let recorded;
    for (let step = 0; step <= spec.steps; step++) {
        const result = await frame(step, spec.camera, true, step === spec.snapshot ? cuts : []);
        steps.push(measure(result));
        if (step === spec.snapshot) recorded = result;
    }
    await call("endSeq");
    await start();
    compare(recorded, await frame(spec.snapshot, otherCamera, true, [], useSharedClock ? 10 : undefined), false);
    compare(recorded, await frame(spec.snapshot, spec.camera, true, cuts), true);
    await frame(0);
    compare(recorded, await frame(spec.snapshot, spec.camera, true, cuts), true);
    compare(recorded, await frame(spec.snapshot, spec.camera, true, cuts), true);
    await writePreview(join(output, "frame.ppm"), recorded.images["Display.dst"]);
    const stateDigests = Object.fromEntries(outputs.map((name) =>
        [name, createHash("sha256").update(stateBytes(recorded, name)).digest("hex")]));
    await writeFile(join(output, "metrics.json"), JSON.stringify({ engine: "Web-Falcor", adapter, steps, stateDigests }, null, 2) + "\n");
    if (clock) {
        await call("endSeq");
        const check = await call("checkPhysics", graph, {
            fps: 24, clock, finalStep: spec.snapshot, sampleSteps: [0, Math.floor(spec.snapshot / 2)],
            actions: actions.map(([pass, step, value]) => ({ pass, step, value })),
        });
        assert.deepEqual(check.sha256, stateDigests, "render and solver-only checkpoints must use the same clock");
        await writeFile(join(output, "replay-receipt.json"), JSON.stringify(check, null, 2) + "\n");
    }
} finally {
    await call("endSeq");
}
