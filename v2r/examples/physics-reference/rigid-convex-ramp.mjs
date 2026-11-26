/** The same counter ramp, using either its bounding box or its sloped convex surface. */
import assert from "node:assert/strict";
import { createHash } from "node:crypto";
import { readFile } from "node:fs/promises";
import { join } from "node:path";
import { sphereProp, writePhysicsScene } from "../physics-scene.mjs";
import { kStepSeconds, runPhysicsDemo, stateBytes } from "../physics-replay.mjs";

const [output, background] = process.argv.slice(2);
if (!output || !background) throw new Error("Usage: rigid-convex-ramp.mjs OUTPUT I10.glb");
const { I10 } = JSON.parse(await readFile(new URL("../physics-dev/scenes.json", import.meta.url)));
assert.equal(createHash("sha256").update(await readFile(background)).digest("hex"), I10.sha256);

// This triangular prism's vertices are relative to its centre of mass.
const vertices = [
    [-0.10, -0.04, -0.063], [0.10, -0.04, -0.063], [0.10, 0.08, -0.063],
    [-0.10, -0.04, 0.063], [0.10, -0.04, 0.063], [0.10, 0.08, 0.063],
].map(([x, y, z]) => [x - 1 / 30, y, z]);
const faces = [[0, 2, 1], [3, 4, 5], [0, 1, 4], [0, 4, 3],
    [1, 2, 5], [1, 5, 4], [0, 3, 5], [0, 5, 2]];
const rampCenter = [-2.04, 0.97, 0.65];
const ramp = {
    name: "Enamel counter ramp",
    positions: Float32Array.from(vertices.flatMap((v) => v.map((x, axis) => x + rampCenter[axis]))),
    indices: Uint32Array.from(faces.flat()), color: [0.11, 0.38, 0.66], roughness: 0.45,
};
const radius = 0.025;
const ball = sphereProp("Orange ceramic ball", radius, [0.72, 0.088, 0.014]);
const sceneUrl = await writePhysicsScene(background, join(output, "scene.glb"), [ramp, ball], { lightScale: 0.006 });

const state = "Bodies.bodies";
const make = (sloped) => (instances) => ({
    graph: {
        passes: [{ id: "Bodies", type: "RigidBodies", params: {
            rotation: true, contactManifold: true, solver: "xpbd", stepSeconds: kStepSeconds,
            gravity: [0, -9.81, 0], floor: 0.935, restitution: 0.28, friction: 0.06,
            substeps: 4, iterations: 8,
            bodies: [
                sloped
                    ? { shape: "hull", hull: { vertices, faces }, center: rampCenter, mass: 0 }
                    : { shape: "box", extent: [0.10, 0.06, 0.063], center: [rampCenter[0] - 1 / 30, 0.99, 0.65], mass: 0 },
                { shape: "sphere", extent: [radius, radius, radius], center: [-2.28, 0.962, 0.65],
                    mass: 0.10, velocity: [2.8, 0, 0] },
            ],
        } }],
        edges: [], outputs: [state],
    },
    bindings: [{ mesh: instances - 1, output: state, stride: 24, previous: 4, orientation: [12, 16], body: 1 }],
});
const inspect = (frame) => {
    const bytes = stateBytes(frame, state);
    return { x: bytes.readFloatLE(96), y: bytes.readFloatLE(100),
        vx: bytes.readFloatLE(128), vy: bytes.readFloatLE(132) };
};
await runPhysicsDemo({
    output, sceneUrl,
    camera: { origin: [-1.73, 1.55, 1.30], target: [-2.09, 0.998, 0.65], fov: 40 },
    otherCamera: { origin: [-2.66, 1.42, 1.12], target: [-2.09, 1.0, 0.65], fov: 45 },
    sky: [1.2, 1.15, 1.05], exposureCompensation: -1.2,
    makeControlPhysics: make(false), makePhysics: make(true),
    at: 0, end: 7, followupSteps: [10],
    evaluate(before, after) {
        const control = inspect(before), target = inspect(after);
        const values = { control, target };
        assert.ok(target.x - control.x > 0.07 && target.y - control.y > 0.025,
            `the sloped contact must redirect the ball: ${JSON.stringify(values)}`);
        return values;
    },
});
