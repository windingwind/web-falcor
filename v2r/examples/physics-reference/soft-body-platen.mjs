/** Compress and release a soft foam block on the ReplicaCAD counter. */
import assert from "node:assert/strict";
import { createHash } from "node:crypto";
import { readFile } from "node:fs/promises";
import { join } from "node:path";
import { boxProp, writePhysicsScene } from "../physics-scene.mjs";
import { kStepSeconds, runPhysicsDemo, stateBytes } from "../physics-replay.mjs";

const [output, background] = process.argv.slice(2);
if (!output || !background) throw new Error("Usage: soft-body-platen.mjs OUTPUT I10.glb");
const { I10 } = JSON.parse(await readFile(new URL("../physics-dev/scenes.json", import.meta.url)));
assert.equal(createHash("sha256").update(await readFile(background)).digest("hex"), I10.sha256);

const floor = 0.901;
const edge = 0.16;
const vertices = Array.from({ length: 8 }, (_, i) =>
    [-2.11 + edge * (i & 1), floor + edge * ((i >> 1) & 1), 0.58 + edge * ((i >> 2) & 1)]);
const tetrahedra = [[0, 1, 3, 7], [0, 3, 2, 7], [0, 2, 6, 7], [0, 6, 4, 7], [0, 4, 5, 7], [0, 5, 1, 7]];
const indices = [
    0, 2, 3, 0, 3, 1, 4, 5, 7, 4, 7, 6, 0, 1, 5, 0, 5, 4,
    2, 6, 7, 2, 7, 3, 0, 4, 6, 0, 6, 2, 1, 3, 7, 1, 7, 5,
];
const foam = {
    name: "Green foam block",
    positions: Float32Array.from(vertices.flat()), indices: Uint32Array.from(indices),
    color: [0.16, 0.43, 0.075], roughness: 0.95,
};
const platen = boxProp("Blue compression plate", [-2.03, 0.012, 0.66],
    [0.17, 0.012, 0.16], [0.16, 0.28, 0.43]);
const sceneUrl = await writePhysicsScene(background, join(output, "scene.glb"), [foam, platen], { lightScale: 0.006 });
const outputVertices = "Foam.vertices";
const outputPlaten = "Foam.platen";
const ceiling = floor + 0.23;

function dimensions(frame) {
    const bytes = stateBytes(frame, outputVertices);
    return [0, 1, 2].map((axis) => {
        const values = vertices.map((_, i) => bytes.readFloatLE(i * 48 + axis * 4));
        return Math.max(...values) - Math.min(...values);
    });
}

await runPhysicsDemo({
    output,
    sceneUrl,
    camera: { origin: [-1.32, 1.49, 1.08], target: [-2.03, 0.985, 0.66], fov: 36 },
    otherCamera: { origin: [-1.22, 1.46, 0.22], target: [-2.03, 0.98, 0.66], fov: 36 },
    sky: [1.2, 1.15, 1.05], exposureCompensation: -1.2,
    at: 8,
    end: 17,
    followupSteps: [48],
    actions: [
        ["Foam", { kind: "platen", height: floor + 0.10 }],
        ["Foam", { kind: "platen", height: ceiling }, 24],
    ],
    makePhysics(instances) {
        return {
            graph: {
                passes: [{ id: "Foam", type: "XPBDSoftBody", params: {
                    vertices, tetrahedra, floor, platen: ceiling, stepSeconds: kStepSeconds,
                    density: 100, shearStiffness: 1800, volumeStiffness: 24000, iterations: 14,
                } }],
                edges: [], outputs: [outputVertices, outputPlaten],
            },
            bindings: [
                { mesh: instances - 2, output: outputVertices, stride: 12, previous: 4 },
                { mesh: instances - 1, output: outputPlaten, stride: 8, previous: 4, body: 0 },
            ],
        };
    },
    evaluate(before, after, followups) {
        const rest = dimensions(before);
        const compressed = dimensions(after);
        const recovered = dimensions(followups.get(48));
        assert.ok(rest[1] > 0.14 && compressed[1] < 0.102 && recovered[1] > 0.13,
            `expected foam compression and recovery, got ${[rest[1], compressed[1], recovered[1]]}`);
        return { rest, compressed, recovered };
    },
});
