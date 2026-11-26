/** Matched Web-Falcor setup for hinge-pendulum-blender.py. */
import assert from "node:assert/strict";
import { revolve } from "../bistro-physics.mjs";
import { boxProp, physicsBenchSceneUrl } from "../physics-scene.mjs";
import { runPhysicsDemo, stateBytes } from "../physics-replay.mjs";

const [output, solver] = process.argv.slice(2);
if (!output || (solver !== undefined && solver !== "xpbd"))
    throw new Error("Usage: node hinge-pendulum-bench.mjs OUTPUT [xpbd]");

const length = 0.65;
const radius = 0.065;
const angle = 0.15;
const pivot = [0, 2, 0];
const center = [length * Math.sin(angle), pivot[1] - length * Math.cos(angle), 0];

function orb(name, r, position, color) {
    const profile = Array.from({ length: 16 }, (_, index) => {
        const theta = (Math.PI * index) / 15;
        return [r * Math.cos(theta), r * Math.sin(theta)];
    });
    const shape = revolve(name, profile, color, 0.5);
    for (let i = 0; i < shape.positions.length; ++i) shape.positions[i] += position[i % 3];
    return shape;
}

const rod = boxProp("Pendulum shaft", [0, length / 2, 0], [0.009, length / 2, 0.009], [0.44, 0.29, 0.09]);
for (let i = 0; i < rod.positions.length; i += 3) {
    const x = rod.positions[i];
    const y = rod.positions[i + 1];
    rod.positions[i] = x * Math.cos(angle) - y * Math.sin(angle);
    rod.positions[i + 1] = x * Math.sin(angle) + y * Math.cos(angle);
}

const additions = [
    boxProp("Slate deck", [0, -0.042, 0], [1.85, 0.0425, 1.25], [0.13, 0.16, 0.20]),
    orb("Stationary pivot", 0.026, pivot, [0.49, 0.31, 0.1]),
    orb("Red bob", radius, [0, 0, 0], [0.7, 0.15, 0.045]),
    rod,
];

const rig = (gravity) => (instances) => ({
    graph: {
        passes: [{
            id: "Bodies", type: "RigidBodies",
            params: {
                rotation: true, contactManifold: true, substeps: 6, iterations: 10, gravity,
                ...(solver && { solver }),
                bodies: [{ shape: "sphere", center, mass: 1, extent: [radius, radius, radius] }],
                joints: [{ kind: "Hinge", anchorA: pivot, axis: [0, 0, 1] }],
            },
        }],
        edges: [],
        outputs: ["Bodies.bodies", "Bodies.joints"],
    },
    bindings: [instances - 2, instances - 1].map((mesh) => ({
        mesh, output: "Bodies.bodies", stride: 24, previous: 4, orientation: [12, 16], body: 0,
    })),
});
await runPhysicsDemo({
    output,
    sceneUrl: physicsBenchSceneUrl(additions, [
        { type: "point", intensity: 27, translation: [-0.9, 2.7, 1.3], color: [1, 0.94, 0.87] },
    ]),
    sky: [0.072, 0.09, 0.126],
    camera: { origin: [1.45, 1.78, 2.8], target: [0, 1.62, 0], fov: 48.5 },
    otherCamera: { origin: [-1.45, 1.78, 2.8], target: [0, 1.62, 0], fov: 48.5 },
    makePhysics: rig([0, -9.81, 0]),
    makeControlPhysics: rig([0, 0, 0]),
    at: 1,
    end: 49,
    evaluate(before, after) {
        const heldX = stateBytes(before, "Bodies.bodies").readFloatLE(0);
        const swingingX = stateBytes(after, "Bodies.bodies").readFloatLE(0);
        const pivotError = stateBytes(after, "Bodies.joints").readFloatLE(8);
        assert.ok(heldX > 0.07 && swingingX < -0.07 && pivotError < 0.004,
            "near the half-period, the bob should be across the anchor with the hinge intact");
        return { heldX, swingingX, pivotError };
    },
});
