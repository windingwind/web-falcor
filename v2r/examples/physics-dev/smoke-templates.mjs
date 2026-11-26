import assert from "node:assert/strict";
import { revolve } from "../bistro-physics.mjs";
import { stateBytes } from "../physics-replay.mjs";

const kCells = "Smoke.cells";
const kDomain = "Smoke.domain";
const kSource = "Smoke.source";
const kFine = "Smoke.fine";
const kBistroSource = [3.49, 1.38, -1.69];
const kCellBytes = 32;

function physics(params) {
    return () => ({
        graph: {
            passes: [{ id: "Smoke", type: "SmokeFireGrid", params }],
            edges: [],
            outputs: [kCells, kDomain, kSource, ...(params.detailStrength > 0 ? [kFine] : [])],
        },
        bindings: [],
        renderBindings: [
            { output: kCells, input: "Volume.cells" },
            { output: kDomain, input: "Volume.domain" },
            ...(params.detailStrength > 0 ? [{ output: kFine, input: "Volume.fine" }] : []),
        ],
    });
}

/** Meters for the centroid, Kelvin for temperature rise, and solver concentration units for fuel and smoke. */
export function smokeObservations(frame, plume = undefined) {
    const cells = stateBytes(frame, kCells);
    const domain = stateBytes(frame, kDomain);
    const width = domain.readUInt32LE(0);
    const height = domain.readUInt32LE(4);
    const depth = domain.readUInt32LE(8);
    const x0 = domain.readFloatLE(16);
    const y0 = domain.readFloatLE(20);
    const spacing = domain.readFloatLE(28);
    assert.equal(cells.length, width * height * depth * kCellBytes);
    let density = 0;
    let xMoment = 0;
    let yMoment = 0;
    let releaseRate = 0;
    let peakTemperatureRise = 0;
    let upperDensity = 0;
    let upperMoment = 0;
    for (let offset = 0; offset < cells.length; offset += kCellBytes) {
        const cell = offset / kCellBytes;
        const x = x0 + (cell % width + 0.5) * spacing;
        const y = y0 + (Math.floor(cell / width) % height + 0.5) * spacing;
        const weight = cells.readFloatLE(offset + 16);
        density += weight;
        xMoment += weight * x;
        yMoment += weight * y;
        if (plume && y >= plume.upperFromY) {
            upperDensity += weight;
            upperMoment += weight * x;
        }
        peakTemperatureRise = Math.max(peakTemperatureRise, cells.readFloatLE(offset + 20));
        releaseRate += cells.readFloatLE(offset + 28);
    }
    assert.ok(density > 0 && Number.isFinite(density + xMoment + yMoment + releaseRate + peakTemperatureRise));
    let plumeChecks;
    if (plume) {
        const source = stateBytes(frame, kSource);
        assert.equal(source.length, 16);
        const measured = [0, 4, 8].map((offset) => source.readFloatLE(offset));
        const sourceDisplacement = Math.hypot(...measured.map((value, axis) => value - plume.authoredSource[axis]));
        assert.ok(upperDensity > 0 && Number.isFinite(upperMoment + sourceDisplacement));
        plumeChecks = { upperSmokeCenterX: upperMoment / upperDensity, sourceDisplacement };
    }
    return {
        ...plumeChecks,
        smokeCenterX: xMoment / density,
        smokeCenterY: yMoment / density,
        smokeAmount: density * spacing ** 3,
        fuelConsumptionRate: releaseRate * spacing ** 3,
        peakTemperatureRise,
    };
}

function sourceHolder(name, center, color) {
    const holder = revolve(name, [[0, 0], [0, 0.068], [0.022, 0.066], [0.031, 0.05], [0.023, 0]], color, 0.6);
    for (let i = 0; i < holder.positions.length; i++) holder.positions[i] += center[i % 3];
    return holder;
}

export function smokeTemplates(sources, { fidelity = false } = {}) {
    const sharedGrid = {
        width: 22, height: 26, depth: 16, cellSize: 0.045, radius: 0.086,
        pressureIterations: 18, sourceVelocity: [0, 0.52, 0], smokeRate: 4.2, heatRate: 490,
        ...(fidelity && {
            width: 33, height: 39, depth: 24, cellSize: 0.03,
            pressureCg: true, pressureIterations: 14, vorticity: 5.5, detailStrength: 1,
        }),
    };
    const sharedVolume = {
        lightType: "Scene", steps: 52, shadowSteps: 4, densityScale: 25, ambient: [0.32, 0.34, 0.39],
        ...(fidelity && { steps: 88, shadowSteps: 14 }),

    };
    const wind = (speed, step) => ["Smoke", { kind: "wind", velocity: [speed, 0, 0] }, step];
    const off = (step) => ["Smoke", { kind: "emitter", enabled: false }, step];
    return {
        "bistro-plume-wind": {
            source: sources.G02,
            title: "用侧风吹偏香座上的烟柱",
            instruction: "第 18 步打开侧风，让桌上烟柱向世界坐标 +X 偏移，同时保留持续出烟。",
            edit: "timed-actions",
            checks: "核对烟源保持原位、上部烟柱随风偏移，并确认仍有足量的烟。",
            observations: [
                {
                    channel: "Smoke.cells", domain: "Smoke.domain", extractor: "upperSmokeCenterX", units: "m",
                    upperFromY: kBistroSource[1] + sharedGrid.radius,
                    failureRule: { minimumDownwindMetres: sharedGrid.radius / 2, rationale: "A shift below one quarter of the source diameter is not a visible deflection." },
                },
                {
                    channel: "Smoke.source", extractor: "sourceDisplacement", units: "m", authoredSource: kBistroSource,
                    failureRule: { movedMetres: sharedGrid.cellSize / 2, rationale: "Moving the source half a grid cell changes its placement." },
                },
                { channel: "Smoke.cells", domain: "Smoke.domain", extractor: "smokeAmount", units: "model concentration × m³" },
            ],
            build() {
                return {
                    lightScale: 0.065, sky: [2.8, 2.3, 1.9], exposureCompensation: -2.1,
                    volume: {
                        ...sharedVolume, densityScale: fidelity ? 20 : 13,
                        albedo: fidelity ? [0.17, 0.20, 0.24] : [0.34, 0.37, 0.42],
                        ambient: fidelity ? [0.21, 0.24, 0.29] : [0.67, 0.68, 0.7], shadowSteps: fidelity ? 14 : 6,
                    },
                    props: [sourceHolder("Brass incense dish", [3.49, 1.246, -1.69], [0.48, 0.27, 0.06])],
                    camera: { origin: [2.04, 1.95, -2.61], target: [3.48, 1.57, -1.68], fov: 40 },
                    otherCamera: { origin: [4.55, 1.99, -2.46], target: [3.49, 1.54, -1.69], fov: 40 },
                    makePhysics: physics({ ...sharedGrid, low: [3.03, 1.285, -2.05], source: kBistroSource }),
                    at: 18, end: 68,
                    actions: [wind(1.7, 18)],
                    partialActions: [wind(0.75, 18)],
                    evaluate(before, after, _followups, partial) {
                        const summary = [before, partial, after].map((frame) => smokeObservations(frame, {
                            authoredSource: kBistroSource,
                            upperFromY: kBistroSource[1] + sharedGrid.radius,
                        }));
                        assert.ok(summary.every((entry) => entry.sourceDisplacement < 0.0005), "the physical source must stay fixed");
                        assert.ok(summary[2].upperSmokeCenterX - summary[0].upperSmokeCenterX > 0.06, "wind must visibly displace the upper plume");
                        assert.ok(summary[2].upperSmokeCenterX > summary[1].upperSmokeCenterX &&
                            summary[1].upperSmokeCenterX > summary[0].upperSmokeCenterX, "partial wind should deflect less");
                        return { control: summary[0], partial: summary[1], target: summary[2] };
                    },
                };
            },
        },
        "replica-burner-cutoff": {
            source: sources.I10,
            title: "关掉台面测试灯的燃料",
            instruction: "第 30 步关掉测试灯的供给，让火焰逐渐变弱，同时留下上升的余烟。",
            edit: "timed-actions",
            checks: "核对燃料消耗速率下降和余烟存在，再看火光是否随放热变弱。",
            observations: [
                {
                    channel: "Smoke.cells", domain: "Smoke.domain", extractor: "fuelConsumptionRate", units: "model fuel amount per s",
                    failureRule: { fractionOfNominalFuelFeed: 0.3, rationale: "A burner still consuming 30% of its designed fuel feed is still burning." },
                },
                { channel: "Smoke.cells", domain: "Smoke.domain", extractor: "smokeAmount", units: "model concentration × m³" },
            ],
            build() {
                return {
                    lightScale: 0.006, sky: [1.2, 1.15, 1.05], exposureCompensation: -1.2,
                    volume: {
                        ...sharedVolume, medium: "Fire", densityScale: 54, emissionStrength: 76,
                        albedo: [0.35, 0.37, 0.41], ambient: [0.2, 0.23, 0.28],
                        ...(fidelity && { thermalEmission: true, emissionStrength: 10, densityScale: 33 }),

                    },
                    props: [sourceHolder("Ceramic burner", [-2.035, 0.862, 0.64], [0.17, 0.27, 0.34])],
                    camera: { origin: [-1.18, 1.36, 0.28], target: [-2.035, 1.07, 0.64], fov: 42 },
                    otherCamera: { origin: [-1.22, 1.42, 1.25], target: [-2.035, 1.07, 0.64], fov: 47 },
                    makePhysics: physics({
                        ...sharedGrid, low: [-2.53, 0.90, 0.28], source: [-2.035, 0.99, 0.64],
                        fuelRate: 2.4, smokeRate: 2.2, heatRate: 630, ignition: 20, burnRate: 6,
                        ...(fidelity && {
                            low: [-2.53, 0.85, 0.28], source: [-2.035, 0.925, 0.64],
                            radius: 0.065, sourceVelocity: [0, 0.95, 0], burnRate: 4.8,
                            vorticity: 7.2, detailSeed: 631,
                            buoyancy: 0.0012, heatRate: 5200, cooling: 0.9,
                        }),

                    }),
                    at: 30, end: 67,
                    actions: [off(30)],
                    partialActions: [off(48)],
                    evaluate(before, after, _followups, partial) {
                        const summary = [before, partial, after].map((frame) => smokeObservations(frame));
                        if (fidelity) {
                            assert.ok(summary[0].peakTemperatureRise > 600,
                                "the active burner must be visibly hot for thermal emission");
                        }
                        const [continuous, late, stopped] = summary;
                        assert.ok(stopped.fuelConsumptionRate < 0.35 * continuous.fuelConsumptionRate &&
                            stopped.smokeAmount > 0.00008, "fire must fade with residual smoke");
                        assert.ok(stopped.fuelConsumptionRate < late.fuelConsumptionRate &&
                            late.fuelConsumptionRate < continuous.fuelConsumptionRate, "delayed cutoff should have an intermediate burn rate");
                        return { control: continuous, partial: late, target: stopped };
                    },
                };
            },
        },
    };
}
