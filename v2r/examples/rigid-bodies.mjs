import assert from "node:assert/strict";
import { readFile } from "node:fs/promises";
import { boxProp, courtyardSceneUrl, sphereProp } from "./physics-scene.mjs";
import { runPhysicsDemo, stateBytes, kStepSeconds } from "./physics-replay.mjs";

const [output, backgroundPath] = process.argv.slice(2);
const radius = 0.31;
const extent = [0.27, 0.235, 0.29];
const colors = [
    [0.54, 0.14, 0.035],
    [0.67, 0.24, 0.055],
    [0.38, 0.09, 0.022],
];
const z = 5.95;
const bodies = [
    { shape: "sphere", extent: [radius, radius, radius], center: [-1.36, radius + 0.015, z], mass: 3.2 },
    ...colors.map((_, i) => ({ shape: "box", extent, center: [0.19, extent[1] * (1 + 2 * i) + 0.015, z], mass: 1 })),
];
const settings = { bodies, stepSeconds: kStepSeconds, substeps: 4, iterations: 12, floor: 0.015, friction: 0.12 };
const props = [
    sphereProp("Glazed blue game ball", radius, [0.035, 0.21, 0.52]),
    ...colors.map((color, i) => boxProp(`Terracotta block ${i + 1}`, [0, 0, 0], extent, color)),
];
const name = "Bodies.bodies";

await runPhysicsDemo({
    output,
    sceneUrl: courtyardSceneUrl(await readFile(backgroundPath), props),
    camera: { origin: [1.7, 2.55, 10.35], target: [0.45, 0.67, 4.75], fov: 55 },
    makePhysics: (instances) => ({
        graph: { passes: [{ id: "Bodies", type: "RigidBodies", params: settings }], edges: [], outputs: [name] },
        bindings: bodies.map((_, body) => ({
            mesh: instances - bodies.length + body,
            output: name,
            stride: 12,
            previous: 4,
            body,
        })),
    }),
    at: 11,
    end: 47,
    actions: [["Bodies", { kind: "impulse", body: 0, momentum: [19, 0, 0] }]],
    evaluate(before, after) {
        const a = stateBytes(before, name),
            b = stateBytes(after, name);
        const bottomDisplacement = b.readFloatLE(48) - a.readFloatLE(48);
        const topDrop = a.readFloatLE(3 * 48 + 4) - b.readFloatLE(3 * 48 + 4);
        assert.ok(
            bottomDisplacement > 0.35 && topDrop > 0.15,
            `stack must collapse (${bottomDisplacement}, ${topDrop})`,
        );
        return { bodies: bodies.length, bottomDisplacement, topDrop };
    },
});
