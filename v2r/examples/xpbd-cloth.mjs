import assert from "node:assert/strict";
import { readFile } from "node:fs/promises";
import { boxProp, clothProp, physicsSceneUrl } from "./physics-scene.mjs";
import { runPhysicsDemo, stateBytes, kStepSeconds } from "./physics-replay.mjs";

const [output, backgroundPath] = process.argv.slice(2);
const imported = process.env.V2R_IMPORTED_SET === "1";
const z = imported ? 0.71 : 5.95;
const settings = {
    origin: [-1.05, 2.39, z],
    columns: 32,
    rows: 32,
    spacing: 0.059,
    stepSeconds: kStepSeconds,
    iterations: 24,
    substeps: 3,
    pinSpan: 4,
    damping: 0.97,
    wind: [0, 0, 2.8],
    floor: 0.015,
};
const props = [
    boxProp("Left wrought iron post", [-1.13, 1.24, z], [0.039, 1.24, 0.039], [0.095, 0.085, 0.068]),
    boxProp("Right wrought iron post", [0.86, 1.24, z], [0.039, 1.24, 0.039], [0.095, 0.085, 0.068]),
    boxProp("Canopy crossbar", [-0.135, 2.44, z], [1.04, 0.033, 0.033], [0.12, 0.1, 0.076]),
    clothProp(settings),
];
const name = "Cloth.vertices";
await runPhysicsDemo({
    output,
    sceneUrl: physicsSceneUrl(await readFile(backgroundPath), props, imported ? /^Striped fabric[.]/ : undefined),
    ...(imported && {
        camera: { origin: [3.3, 2.95, 5.8], target: [0, 1.1, -0.28], fov: 54 },
        otherCamera: { origin: [-3.2, 2.65, 5.6], target: [0, 1.12, 0], fov: 50 },
        sky: [0.055, 0.065, 0.085],
    }),
    makePhysics: (instances) => ({
        graph: { passes: [{ id: "Cloth", type: "XPBDCloth", params: settings }], edges: [], outputs: [name] },
        bindings: [{ mesh: instances - 1, output: name, stride: 12, previous: 4 }],
    }),
    at: 13,
    end: 46,
    actions: [
        ["Cloth", { kind: "pins", mask: 1 }],
        ["Cloth", { kind: "wind", acceleration: [0.1, 0, 4.4] }],
    ],
    evaluate(before, after) {
        const a = stateBytes(before, name),
            b = stateBytes(after, name);
        const topRightY = (settings.columns - 1) * 48 + 4;
        const fixedY = a.readFloatLE(topRightY);
        const releasedY = b.readFloatLE(topRightY);
        assert.ok(fixedY - releasedY > 0.4, "released corner must fall");
        let maxRelativeStretch = 0;
        let minimumY = Infinity;
        for (let row = 0; row < settings.rows; row++) {
            for (let col = 0; col < settings.columns; col++) {
                const i = row * settings.columns + col;
                minimumY = Math.min(minimumY, b.readFloatLE(48 * i + 4));
                const lengthTo = (j) =>
                    Math.hypot(...[0, 4, 8].map((axis) => b.readFloatLE(48 * i + axis) - b.readFloatLE(48 * j + axis)));
                if (col + 1 < settings.columns)
                    maxRelativeStretch = Math.max(maxRelativeStretch, lengthTo(i + 1) / settings.spacing - 1);
                if (row + 1 < settings.rows)
                    maxRelativeStretch = Math.max(
                        maxRelativeStretch,
                        lengthTo(i + settings.columns) / settings.spacing - 1,
                    );
            }
        }
        assert.ok(
            minimumY >= settings.floor - 1e-6 && maxRelativeStretch < 0.45,
            `cloth stays above floor and limits extension (y=${minimumY}, extension=${maxRelativeStretch})`,
        );
        return { vertices: settings.rows * settings.columns, fixedY, releasedY, minimumY, maxRelativeStretch };
    },
});
