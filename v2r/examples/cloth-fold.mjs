import assert from "node:assert/strict";
import { readFile } from "node:fs/promises";
import { boxProp, clothProp, physicsSceneUrl } from "./physics-scene.mjs";
import { kStepSeconds, runPhysicsDemo, stateBytes } from "./physics-replay.mjs";

const [output, backgroundPath] = process.argv.slice(2);
const useReference = (process.env.V2R_CLOTH_CONTACTS ?? "newton") === "newton";
const z = 0.71;
const settings = {
    origin: [-0.96, 2.39, z],
    columns: 17,
    rows: 19,
    spacing: 0.087,
    stepSeconds: kStepSeconds,
    foldAngle: 2.95,
    bendCompliance: 0.018,
    bending: useReference,
    selfThickness: useReference ? 0.037 : 0,
    edgeContacts: useReference,
    iterations: 14,
    substeps: 3,
    pinSpan: 1,
    damping: 0.986,
    wind: [0, 0, 0],
    floor: 0.015,
};
const props = [
    boxProp("Left textile frame post", [-1.06, 1.24, z], [0.038, 1.24, 0.038], [0.11, 0.088, 0.062]),
    boxProp("Right textile frame post", [0.75, 1.24, z], [0.038, 1.24, 0.038], [0.11, 0.088, 0.062]),
    boxProp("Textile frame crossbar", [-0.155, 2.44, z], [0.94, 0.031, 0.031], [0.2, 0.13, 0.065]),
    { ...clothProp(settings), name: "Folded linen curtain", color: [0.72, 0.35, 0.11], roughness: 0.82 },
];
const name = "Cloth.vertices";

await runPhysicsDemo({
    output,
    sceneUrl: physicsSceneUrl(await readFile(backgroundPath), props, /^Striped fabric[.]/),
    camera: { origin: [-2.85, 2.63, 4.56], target: [-0.23, 1.36, 0.23], fov: 47 },
    otherCamera: { origin: [2.85, 2.92, 4.75], target: [-0.28, 1.36, 0.23], fov: 52 },
    sky: [0.11, 0.105, 0.095],
    at: 12,
    end: 40,
    actions: [
        ["Cloth", { kind: "pins", mask: 1 }],
        ["Cloth", { kind: "wind", acceleration: [1.4, 0, 3.5] }],
    ],
    makePhysics(instances) {
        return {
            graph: { passes: [{ id: "Cloth", type: "XPBDCloth", params: settings }], edges: [], outputs: [name] },
            bindings: [{ mesh: instances - 1, output: name, stride: 12, previous: 4 }],
        };
    },
    evaluate(before, after) {
        const a = stateBytes(before, name);
        const b = stateBytes(after, name);
        const rightCorner = (settings.columns - 1) * 48;
        const span = Math.hypot(...[0, 4, 8].map((axis) => b.readFloatLE(rightCorner + axis) - b.readFloatLE(axis)));
        const cornerDrop = a.readFloatLE(rightCorner + 4) - b.readFloatLE(rightCorner + 4);
        assert.ok(cornerDrop > 0.35, "the free corner must fall");
        return { vertices: settings.columns * settings.rows, cornerDrop, cornerSpan: span };
    },
});
