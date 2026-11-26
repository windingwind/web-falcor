/** Web-Falcor side of the Mantaflow comparison. Requires a local renderer driver. */
import assert from "node:assert/strict";
import { mkdir, writeFile } from "node:fs/promises";
import { join } from "node:path";
import { boxProp, writePhysicsScene } from "../physics-scene.mjs";
import { runPhysicsDemo } from "../physics-replay.mjs";
import { smokeObservations } from "../physics-dev/smoke-templates.mjs";

const [output, kind] = process.argv.slice(2);
if (!output || !["smoke", "fire"].includes(kind))
    throw new Error("Usage: node smoke-fire-bench.mjs OUTPUT smoke|fire");

function benchBackdrop() {
    // Original fixture: one point light and no pre-existing geometry.
    const gltf = {
        asset: { version: "2.0" },
        extensionsUsed: ["KHR_lights_punctual"],
        extensions: {
            KHR_lights_punctual: { lights: [{ type: "point", intensity: 36, color: [1, 0.87, 0.72] }] },
        },
        nodes: [{ translation: [-0.85, 1.8, 1.1], extensions: { KHR_lights_punctual: { light: 0 } } }],
        scenes: [{ nodes: [0] }],
        scene: 0,
        buffers: [{ byteLength: 4 }],
        bufferViews: [],
        accessors: [],
        meshes: [],
        materials: [],
    };
    const data = Buffer.from(JSON.stringify(gltf));
    const aligned = Math.ceil(data.length / 4) * 4;
    const bytes = Buffer.alloc(28 + aligned + 4);
    bytes.writeUInt32LE(0x46546c67, 0);
    bytes.writeUInt32LE(2, 4);
    bytes.writeUInt32LE(bytes.length, 8);
    bytes.writeUInt32LE(aligned, 12);
    bytes.writeUInt32LE(0x4e4f534a, 16);
    bytes.fill(0x20, 20, 20 + aligned);
    data.copy(bytes, 20);
    bytes.writeUInt32LE(4, 20 + aligned);
    bytes.writeUInt32LE(0x004e4942, 24 + aligned);
    return bytes;
}

await mkdir(output, { recursive: true });
const background = join(output, "reference-backdrop.glb");
await writeFile(background, benchBackdrop());
const sceneUrl = await writePhysicsScene(background, join(output, "reference-scene.glb"), [
    boxProp("Slate deck", [0, -0.055, 0], [1.75, 0.05, 1.5], [0.13, 0.16, 0.2]),
    boxProp("Emitter housing", [0, 0.031, 0], [0.135, 0.031, 0.135], [0.42, 0.23, 0.085]),
]);
const fire = kind === "fire";
const actionStep = fire ? 30 : 18;
const action = fire ? { kind: "emitter", enabled: false } : { kind: "wind", velocity: [1.7, 0, 0] };
await runPhysicsDemo({
    output,
    sceneUrl,
    sky: [0.06, 0.076, 0.108],
    camera: { origin: [1.55, 1.03, 2.85], target: [0, 0.55, 0], fov: 51 },
    otherCamera: { origin: [-1.55, 1.03, 2.85], target: [0, 0.55, 0], fov: 51 },
    volume: {
        lightType: "Scene", steps: 60, shadowSteps: 5, densityScale: 27,
        ambient: [0.16, 0.18, 0.2], medium: fire ? "Fire" : "Smoke", emissionStrength: 36,
    },
    makePhysics: () => ({
        bindings: [],
        renderBindings: [
            { output: "Smoke.cells", input: "Volume.cells" },
            { output: "Smoke.domain", input: "Volume.domain" },
        ],
        graph: {
            passes: [{
                id: "Smoke", type: "SmokeFireGrid",
                params: {
                    width: 28, height: 32, depth: 20, cellSize: 0.05,
                    low: [-0.7, 0, -0.5], source: [0, 0.18, 0], radius: 0.085,
                    sourceVelocity: [0, 0.52, 0], smokeRate: fire ? 2.2 : 4.2, heatRate: fire ? 630 : 490,
                    fuelRate: fire ? 2.4 : 0, ignition: 20, burnRate: 6,
                },
            }],
            edges: [],
            outputs: ["Smoke.cells", "Smoke.domain"],
        },
    }),
    at: actionStep,
    end: fire ? 67 : 68,
    actions: [["Smoke", action]],
    evaluate(before, after) {
        const control = smokeObservations(before);
        const target = smokeObservations(after);
        assert.ok(control.smokeCenterY > 0.19, "smoke must rise above the source");
        if (fire) {
            assert.ok(target.fuelConsumptionRate < control.fuelConsumptionRate * 0.35 && target.smokeAmount > 0);
        } else {
            assert.ok(target.smokeCenterX > control.smokeCenterX + 0.03);
        }
        return { control, target };
    },
});
