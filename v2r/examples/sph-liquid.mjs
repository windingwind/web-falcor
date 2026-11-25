import assert from "node:assert/strict";
import { readFile } from "node:fs/promises";
import { boxProp, physicsSceneUrl } from "./physics-scene.mjs";
import { runPhysicsDemo, stateBytes, kStepSeconds } from "./physics-replay.mjs";

const [output, backgroundPath] = process.argv.slice(2);
const reconstruction = process.env.V2R_LIQUID_RECONSTRUCTION ?? "mesh";
const splashsurf = reconstruction !== "legacy";
const meshReconstruction = reconstruction === "mesh";
const dfsph = (process.env.V2R_LIQUID_SOLVER ?? "dfsph") === "dfsph";
const smoothDrops = (process.env.V2R_LIQUID_SMOOTH_DROPS ?? "1") === "1";
const imported = process.env.V2R_IMPORTED_SET === "1";
const scale = imported ? 1.72 : 1;
const scaled = (vector) => vector.map((v) => v * scale);
const point = ([x, y, z]) => (imported ? [scale * x, 0.15 + scale * (y - 0.165), scale * (z - 5.86)] : [x, y, z]);
const settings = {
    width: 7,
    height: 8,
    depth: 7,
    spacing: 0.087 * scale,
    smoothing: 0.192 * scale,
    restDensity: dfsph ? 5.5 : 3.5,
    dfsph,
    pressure: 530 * scale,
    gravity: scaled([0, -9.81, 0]),
    viscosity: 7,
    low: point([-1.47, 0.165, 5.28]),
    high: point([1.47, 1.12, 6.44]),
    origin: point([-1.34, 0.185, 5.6]),
    gateX: -0.58 * scale,
    stepSeconds: kStepSeconds,
    substeps: dfsph ? 1 : 4,
};
const coarseSurface = {
    x: 18,
    y: 8,
    z: 9,
    cellSize: scaled([0.18, 0.153, 0.16]),
    origin: point([-1.61, 0.035, 5.12]),
    radius: 0.19 * scale,
    iso: 0.51,
};
const dimensions = meshReconstruction
    ? [36, 12, 15]
    : process.env.V2R_LIQUID_FINE === "1"
      ? [24, 10, 11]
      : [coarseSurface.x, coarseSurface.y, coarseSurface.z];
const surface = {
    ...coarseSurface,
    x: dimensions[0],
    y: dimensions[1],
    z: dimensions[2],
    cellSize: coarseSurface.cellSize.map(
        (unit, i) => (unit * [coarseSurface.x, coarseSurface.y, coarseSurface.z][i]) / dimensions[i],
    ),
};
const slots = meshReconstruction ? 15 : 36;
const vertexCount = surface.x * surface.y * surface.z * slots;
const name = "Water.particles";
const gate = "Water.gate";
const mesh = "Surface.vertices";

// Each vertex is unique on import, so the fixed triangle slot numbers survive glTF vertex merging.
const positions = new Float32Array(vertexCount * 3);
const indices = Uint32Array.from({ length: vertexCount }, (_, i) => i);
for (let i = 0; i < vertexCount; i++) {
    const cell = Math.floor(i / slots);
    const col = cell % surface.x,
        row = Math.floor(cell / surface.x) % surface.y;
    const layer = Math.floor(cell / (surface.x * surface.y));
    positions.set(
        [
            surface.origin[0] + col * surface.cellSize[0] + (i % slots) * 0.001,
            surface.origin[1] + 0.07 + row * surface.cellSize[1] + (i % 3 === 1 ? 0.01 : 0),
            surface.origin[2] + layer * surface.cellSize[2] + (i % 3 === 2 ? 0.01 : 0),
        ],
        i * 3,
    );
}
const sand = [0.41, 0.32, 0.21],
    brick = [0.26, 0.15, 0.075],
    bronze = imported ? [0.71, 0.43, 0.17] : [0.51, 0.27, 0.1];
const props = [
    ...(!imported
        ? [
              boxProp("Limestone channel", [0, 0.08, 5.86], [1.55, 0.08, 0.64], sand),
              boxProp("Low foreground coping", [0, 0.13, 6.52], [1.58, 0.13, 0.075], brick),
              boxProp("Rear coping", [0, 0.25, 5.2], [1.58, 0.25, 0.075], brick),
              boxProp("Left end", [-1.56, 0.24, 5.86], [0.08, 0.24, 0.64], brick),
              boxProp("Right end", [1.56, 0.24, 5.86], [0.08, 0.24, 0.64], brick),
          ]
        : []),
    boxProp(
        "Near sluice rail",
        imported ? point([-0.58, 0.93, 6.49]) : [settings.gateX, 0.88, 6.49],
        scaled(imported ? [0.055, 0.8, 0.037] : [0.055, 0.88, 0.037]),
        bronze,
    ),
    boxProp(
        "Far sluice rail",
        imported ? point([-0.58, 0.93, 5.23]) : [settings.gateX, 0.88, 5.23],
        scaled(imported ? [0.055, 0.8, 0.037] : [0.055, 0.88, 0.037]),
        bronze,
    ),
    boxProp("Sluice gate", [0, 0, 0], scaled([0.035, 0.479, 0.57]), bronze),
    {
        name: "Extracted water",
        positions,
        indices,
        color: imported ? [0.06, 0.49, 0.67] : [0.027, 0.33, 0.51],
        metallic: imported ? 0.2 : 0.35,
        roughness: 0.23,
    },
];
await runPhysicsDemo({
    output,
    sceneUrl: physicsSceneUrl(
        await readFile(backgroundPath),
        props,
        imported ? /^(Split-flow obstacle|Liquid surface)[.]/ : undefined,
    ),
    ...(imported && {
        otherCamera: { origin: [-3.8, 3.55, 5.2], target: [0, 0.7, 0], fov: 57 },
        sky: [0.16, 0.18, 0.2],
    }),
    camera: imported
        ? { origin: [2.7, 3.65, 5.3], target: [0, 0.59, -0.12], fov: 59 }
        : { origin: [1.65, 3.1, 9.52], target: [0, 0.56, 5.4], fov: 56 },
    makePhysics: (instances) => ({
        graph: {
            passes: [
                { id: "Water", type: "SPHLiquid", params: settings },
                {
                    id: "Surface",
                    type: "LiquidSurface",
                    params: {
                        ...surface,
                        splashsurf,
                        meshReconstruction,
                        featureMinWeight: smoothDrops ? 0.42 : 0,
                        ...(splashsurf && { iso: 0.31 }),
                    },
                },
            ],
            edges: [`${name} -> Surface.particles`],
            outputs: [name, gate, mesh],
        },
        bindings: [
            { mesh: instances - 2, output: gate, stride: 8, previous: 4, body: 0 },
            { mesh: instances - 1, output: mesh, stride: 8, previous: 4, ...(splashsurf && { normalOct: 7 }) },
        ],
    }),
    at: 9,
    end: 38,
    actions: [["Water", { kind: "gate" }]],
    evaluate(before, after) {
        const crossing = (result) => {
            const bytes = stateBytes(result, name);
            let total = 0;
            for (let offset = 0; offset < bytes.length; offset += 48) {
                if (bytes.readFloatLE(offset) > settings.gateX + 0.02) total++;
            }
            return total;
        };
        const triangles = (result) => {
            const bytes = stateBytes(result, mesh);
            let total = 0;
            for (let offset = 0; offset < bytes.length; offset += 3 * 32) {
                if (bytes.readFloatLE(offset + 12) === 1) total++;
            }
            return total;
        };
        const particles = settings.width * settings.height * settings.depth;
        const closedPastGate = crossing(before),
            openPastGate = crossing(after);
        const closedTriangles = triangles(before),
            openTriangles = triangles(after);
        assert.ok(
            closedPastGate === 0 && openPastGate > particles * 0.08,
            `gate must change flow (${openPastGate} crossed)`,
        );
        assert.ok(closedTriangles > 0 && openTriangles > 0, "surface must contain triangles in both variants");
        return {
            particles,
            closedPastGate,
            openPastGate,
            closedTriangles,
            openTriangles,
            cells: surface.x * surface.y * surface.z,
        };
    },
});
