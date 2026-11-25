import assert from "node:assert/strict";
import { readFile } from "node:fs/promises";
import { boxProp, physicsSceneUrl, sphereProp } from "./physics-scene.mjs";
import { kStepSeconds, runPhysicsDemo, stateBytes } from "./physics-replay.mjs";

const [output, backgroundPath] = process.argv.slice(2);
const floor = 0.241;
const extent = [0.31, 0.23, 0.28];
const radius = 0.19;
const settings = {
    bodies: [
        ...Array.from({ length: 4 }, (_, i) => ({
            shape: "box",
            extent,
            center: [-0.06 + 0.034 * i, floor + extent[1] + 0.464 * i, -0.01 * i],
            mass: 1,
            orientation: [0, Math.sin(0.076 * i), 0, Math.cos(0.076 * i)],
        })),
        { shape: "sphere", extent: [radius, radius, radius], center: [-1.04, floor + radius, 0.12], mass: 4 },
    ],
    rotation: true,
    contactManifold: (process.env.V2R_RIGID_CONTACTS ?? "jolt") === "jolt",
    stepSeconds: kStepSeconds,
    friction: 0.58,
    restitution: 0.08,
    substeps: 4,
    iterations: 12,
    floor,
};
const actions = [["Bodies", { kind: "impulse", body: 4, momentum: [23, 0, 0] }]];
const props = [];
const bodyIds = [];
const add = (id, mesh) => {
    props.push(mesh);
    bodyIds.push(id);
};
const paint = [
    [0.26, 0.42, 0.59],
    [0.86, 0.35, 0.063],
    [0.36, 0.54, 0.27],
    [0.58, 0.17, 0.075],
];
for (let i = 0; i < 4; ++i) {
    add(i, boxProp(`Painted cargo crate ${i + 1}`, [0, 0, 0], extent, paint[i]));
    for (const side of [-1, 1]) {
        add(i, boxProp("Dark lifting handle", [0, 0.045, side * 0.281], [0.115, 0.028, 0.009], [0.05, 0.042, 0.035]));
        for (const x of [-0.23, 0.23]) {
            add(i, boxProp("Wooden edge slat", [x, 0, side * 0.281], [0.026, 0.221, 0.008], [0.47, 0.32, 0.17]));
        }
    }
}
add(4, sphereProp("Workshop impact ball", radius, [0.16, 0.19, 0.21]));
const name = "Bodies.bodies";

await runPhysicsDemo({
    output,
    sceneUrl: physicsSceneUrl(await readFile(backgroundPath), props, /^(Weighted crate |Inset lifting grip[.])/),
    camera: { origin: [2.85, 2.24, 4.48], target: [0.02, 1.02, 0], fov: 47 },
    otherCamera: { origin: [-3.1, 2.42, 4.28], target: [0, 0.97, 0], fov: 48 },
    sky: [0.093, 0.1, 0.12],
    at: 31,
    end: 84,
    actions,
    makePhysics(instances) {
        return {
            graph: { passes: [{ id: "Bodies", type: "RigidBodies", params: settings }], edges: [], outputs: [name] },
            bindings: bodyIds.map((body, i) => ({
                mesh: instances - props.length + i, output: name, stride: 24, previous: 4,
                body, orientation: [12, 16],
            })),
        };
    },
    evaluate(before, after) {
        const top = 3 * 96;
        const initial = stateBytes(before, name);
        const hit = stateBytes(after, name);
        const untouchedTopY = initial.readFloatLE(top + 4);
        const hitTopY = hit.readFloatLE(top + 4);
        const untouchedTopDrift = Math.hypot(
            initial.readFloatLE(top) - settings.bodies[3].center[0],
            initial.readFloatLE(top + 8) - settings.bodies[3].center[2],
        );
        if (settings.contactManifold) {
            assert.ok(untouchedTopDrift < 0.035 && untouchedTopY > 1.81, "the untouched stack must stand");
            assert.ok(untouchedTopY - hitTopY > 0.15, "the upper crate must fall after the impact");
        }
        return { untouchedTopY, hitTopY, untouchedTopDrift };
    },
});
