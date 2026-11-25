import assert from "node:assert/strict";
import { readFile } from "node:fs/promises";
import { boxProp, courtyardSceneUrl, sphereProp } from "./physics-scene.mjs";
import { runPhysicsDemo, stateBytes, kStepSeconds } from "./physics-replay.mjs";

const [output, backgroundPath] = process.argv.slice(2);
const z = 5.95;
const radius = 0.32;
const extent = [0.18, 0.65, 0.27];
const pedestal = { shape: "box", extent: [0.45, 0.34, 0.42], center: [-1.35, 0.34, z], mass: 0 };
const bodies = [
    { shape: "sphere", extent: [radius, radius, radius], center: [-1.34, radius + 0.68, z], mass: 3 },
    { shape: "box", extent, center: [0.12, extent[1] + 0.015, z], mass: 1.5 },
    pedestal,
];
const settings = {
    bodies,
    rotation: true,
    stepSeconds: kStepSeconds,
    substeps: 8,
    iterations: 12,
    floor: 0.015,
    friction: 0.46,
    restitution: 0.12,
};
const ball = sphereProp("Glazed blue game ball", radius, [0.035, 0.21, 0.52]);
const mark = sphereProp("Ivory mark on blue ball", 0.052, [0.92, 0.72, 0.4]);
for (let i = 0; i < mark.positions.length; i += 3) {
    mark.positions[i + 1] += 0.19;
    mark.positions[i + 2] += 0.237;
}
const props = [
    boxProp("Stone launching plinth", pedestal.center, pedestal.extent, [0.35, 0.33, 0.26]),
    ball,
    mark,
    boxProp("Upright terracotta panel", [0, 0, 0], extent, [0.66, 0.22, 0.045]),
];
const name = "Bodies.bodies";
await runPhysicsDemo({
    output,
    sceneUrl: courtyardSceneUrl(await readFile(backgroundPath), props),
    camera: { origin: [1.7, 2.55, 10.35], target: [0.6, 0.58, 4.7], fov: 55 },
    makePhysics: (instances) => ({
        graph: { passes: [{ id: "Bodies", type: "RigidBodies", params: settings }], edges: [], outputs: [name] },
        bindings: [0, 0, 1].map((body, i) => ({
            mesh: instances - props.length + i + 1,
            output: name,
            stride: 24,
            previous: 4,
            body,
            orientation: [12, 16],
        })),
    }),
    at: 10,
    end: 50,
    actions: [["Bodies", { kind: "impulse", body: 0, momentum: [18, 0, 0] }]],
    evaluate(before, after) {
        const a = stateBytes(before, name),
            b = stateBytes(after, name);
        const angle = (buffer, body) =>
            (2 * Math.acos(Math.min(1, Math.abs(buffer.readFloatLE(body * 96 + 60)))) * 180) / Math.PI;
        const boxTurn = angle(b, 1),
            ballTurn = angle(b, 0);
        assert.ok(
            angle(a, 1) < 0.1 && boxTurn > 25 && ballTurn > 15,
            `expected tipping and rolling, got ${boxTurn}° and ${ballTurn}°`,
        );
        return { boxTurnDegrees: boxTurn, ballTurnDegrees: ballTurn };
    },
});
