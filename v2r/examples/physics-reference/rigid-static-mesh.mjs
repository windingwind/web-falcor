/** A fast ceramic ball meeting a thin angled divider in the DEV ReplicaCAD counter scene. */
import assert from "node:assert/strict";
import { createHash } from "node:crypto";
import { readFile } from "node:fs/promises";
import { sphereProp, writePhysicsScene } from "../physics-scene.mjs";
import { kStepSeconds, runPhysicsDemo, stateBytes } from "../physics-replay.mjs";
import { join } from "node:path";

const [output, background] = process.argv.slice(2);
if (!output || !background) throw new Error("Usage: rigid-static-mesh.mjs OUTPUT I10.glb");
const { I10 } = JSON.parse(await readFile(new URL("../physics-dev/scenes.json", import.meta.url)));
assert.equal(createHash("sha256").update(await readFile(background)).digest("hex"), I10.sha256);

const a = [-2.085, 0.91, 0.52];
const b = [-2.025, 0.91, 0.79];
const c = [-2.025, 1.28, 0.79];
const d = [-2.085, 1.28, 0.52];
const triangles = [[a, b, c], [a, c, d]];
const divider = {
    name: "Thin ceramic counter divider",
    positions: Float32Array.from([a, b, c, d].flat()),
    indices: Uint32Array.from([0, 1, 2, 0, 2, 3, 0, 2, 1, 0, 3, 2]),
    color: [0.42, 0.56, 0.65],
    roughness: 0.64,
};
const radius = 0.025;
const sphere = sphereProp("Red ceramic counter ball", radius, [0.66, 0.035, 0.016]);
const sceneUrl = await writePhysicsScene(background, join(output, "scene.glb"), [divider, sphere], { lightScale: 0.006 });
const state = "Bodies.bodies";
const make = (mesh) => (instances) => ({
    graph: {
        passes: [{ id: "Bodies", type: "RigidBodies", params: {
            rotation: true, contactManifold: true, solver: "xpbd", stepSeconds: kStepSeconds,
            gravity: [0, 0, 0], floor: 0.9, restitution: 0.38, friction: 0,
            substeps: 1, iterations: 8,
            bodies: [{
                shape: "sphere", center: [-2.19, 1.105, 0.67], extent: [radius, radius, radius], mass: 0.2,
            }],
            ...(mesh && { staticTriangles: triangles }),
        } }],
        edges: [], outputs: [state],
    },
    bindings: [{ mesh: instances - 1, output: state, stride: 24, previous: 4, orientation: [12, 16], body: 0 }],
});
await runPhysicsDemo({
    output, sceneUrl,
    camera: { origin: [-1.70, 1.70, 1.50], target: [-2.05, 1.075, 0.65], fov: 42 },
    otherCamera: { origin: [-1.18, 1.46, 0.28], target: [-2.05, 1.08, 0.63], fov: 45 },
    sky: [1.2, 1.15, 1.05], exposureCompensation: -1.2,
    makeControlPhysics: make(false), makePhysics: make(true),
    at: 12, end: 13,
    actions: [["Bodies", { kind: "impulse", body: 0, momentum: [2.4, 0, 0] }]],
    evaluate(before, after) {
        const control = stateBytes(before, state), target = stateBytes(after, state);
        const values = { referenceX: control.readFloatLE(0), contactX: target.readFloatLE(0),
            vx: target.readFloatLE(32), vz: target.readFloatLE(40) };
        assert.ok(values.referenceX > -2 && values.contactX < -2.10 && values.vx < -2 &&
            Math.abs(values.vz) > 1, "the mesh must redirect the sphere within one step");
        return values;
    },
});
