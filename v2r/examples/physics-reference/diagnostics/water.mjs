/** Controlled dam-break comparisons. Varies one numerical choice at a time from the declared baseline. */
import assert from "node:assert/strict";
import { createHash } from "node:crypto";
import { mkdir, readFile, writeFile } from "node:fs/promises";
import { join } from "node:path";
import { call } from "../../physics-replay.mjs";
import { referenceDensity } from "../matched/water-density.mjs";

const [output, variant] = process.argv.slice(2);
const options = {
    baseline: {},
    slip: { wallRestitution: 0 },
    wall: { wallPressure: true, wallRestitution: 0 },
    fine: { spacing: 0.04, neighbourBudget: 160 },
    "fine-wall": { spacing: 0.04, neighbourBudget: 160, wallPressure: true, wallRestitution: 0 },
    "fine-cubic": { spacing: 0.04, neighbourBudget: 160, wallPressure: true, wallRestitution: 0, cubicKernel: true },
    "fine-iterations": { spacing: 0.04, neighbourBudget: 160, wallPressure: true, wallRestitution: 0, pressureIterations: 8 },
    "fine-timestep": { spacing: 0.04, neighbourBudget: 160, wallPressure: true, wallRestitution: 0, pressureIterations: 8, substeps: 8 },
    shallow: { spacing: 0.02, neighbourBudget: 160, wallPressure: true, wallRestitution: 0 },
    "shallow-narrow": { spacing: 0.02, neighbourBudget: 160, wallPressure: true, wallRestitution: 0 },
    "shallow-finer": { spacing: 0.01, neighbourBudget: 160, wallPressure: true, wallRestitution: 0 },
    "shallow-cubic": { spacing: 0.01, neighbourBudget: 160, wallPressure: true, wallRestitution: 0, cubicKernel: true },
    "shallow-cubic-tight": { spacing: 0.01, neighbourBudget: 160, wallPressure: true, wallRestitution: 0, cubicKernel: true, supportRatio: 2 },
};
if (!output || !Object.hasOwn(options, variant))
    throw new Error("Usage: node water.mjs OUTPUT " + Object.keys(options).join("|"));

const { fps, gravity, water: original } = JSON.parse(await readFile(new URL("../matched/settings.json", import.meta.url)));
const halfWidth = variant === "shallow" ? 0.08 : 0.02;
const water = variant.startsWith("shallow") ? {
    ...original, low: [-1.2, 0, -halfWidth], high: [2, 0.64, halfWidth],
    initialLow: [-1.2, 0, -halfWidth], initialHigh: [-0.08, 0.16, halfWidth],
} : original;
const selected = options[variant];
const { supportRatio = 2.2, ...variantSettings } = selected;
const spacing = selected.spacing ?? water.spacing;
const smoothing = supportRatio * spacing;
const count = water.initialHigh.map((v, i) => Math.round((v - water.initialLow[i]) / spacing));
const [width, height, depth] = count;
const total = width * height * depth;
const initialVolumeM3 = total * spacing ** 3;
const origin = water.initialLow.map((v) => v + spacing / 2);
const stepSeconds = 1 / fps;

const params = {
    width, height, depth, spacing, smoothing, restDensity: referenceDensity(spacing, smoothing, selected.cubicKernel), gravity,
    pressure: 530, viscosity: 0, low: water.low, high: water.high, origin,
    gateX: water.initialHigh[0], stepSeconds, substeps: water.substeps, dfsph: true,
    ...variantSettings,
};
const name = "Water.particles";
const graph = { passes: [{ id: "Water", type: "SPHLiquid", params }], edges: [], outputs: [name] };
const action = { kind: "gate" };

function state(result) {
    return Buffer.from(result.images[name].b64, "base64");
}

function measure(result) {
    const bytes = state(result);
    assert.equal(bytes.length, total * 48);
    let front = -Infinity;
    let maxHeight = 0;
    let maxSpeed = 0;
    let wetParticleCount = 0;
    let energy = 0;
    for (let offset = 0; offset < bytes.length; offset += 48) {
        const x = bytes.readFloatLE(offset), y = bytes.readFloatLE(offset + 4), rho = bytes.readFloatLE(offset + 12);
        assert.ok(rho >= 0 && Number.isFinite(x) && Number.isFinite(y), "liquid reached neighbour capacity or became nonfinite");
        const speed = Math.hypot(bytes.readFloatLE(offset + 32), bytes.readFloatLE(offset + 36), bytes.readFloatLE(offset + 40));
        maxHeight = Math.max(maxHeight, y);
        maxSpeed = Math.max(maxSpeed, speed);
        energy += 0.5 * speed ** 2 - gravity[1] * (y - water.low[1]);
        if (y <= 0.10) {
            front = Math.max(front, x + spacing / 2);
            wetParticleCount++;
        }
    }
    return {
        estimatedWetFrontM: front,
        maxHeightM: maxHeight,
        maxSpeedMps: maxSpeed,
        specificEnergyJPerKg: energy / total,
        wetParticleCount,
        frameMs: result.frameMs,
    };
}

await mkdir(output, { recursive: true });
await call("init");
const adapter = await call("adapterReport");
const start = async () => {
    await call("beginSeq", graph, { width: 1, height: 1, withScene: false, fps });
    await call("physicsAction", "Water", 1, action);
};
const sample = (step) => call("stepSeq", { physicsStep: step, time: step * stepSeconds, readback: [name] });
const steps = [];
let expected;
try {
    await start();
    for (let step = 0; step <= water.steps; step++) {
        const sampled = await sample(step);
        steps.push(measure(sampled));
        if (step === water.snapshot) expected = state(sampled);
    }
    await call("endSeq");
    await start();
    assert.ok(expected.equals(state(await sample(water.snapshot))), "skip differs");
    await sample(0);
    assert.ok(expected.equals(state(await sample(water.snapshot))), "rewind differs");
    const stateHash = createHash("sha256").update(expected).digest("hex");
    const idealFrontSpeedMps = 2 * Math.sqrt(-gravity[1] * (water.initialHigh[1] - water.initialLow[1]));
    const data = { variant, adapter, params, total, initialVolumeM3, idealFrontSpeedMps, stateHash, steps };
    await writeFile(join(output, variant + ".json"), JSON.stringify(data, null, 2) + "\n");
} finally {
    await call("endSeq");
}
