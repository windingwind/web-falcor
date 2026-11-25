import assert from "node:assert/strict";
import { readFile } from "node:fs/promises";
import { boxProp, courtyardSceneUrl } from "./physics-scene.mjs";
import { runPhysicsDemo, stateBytes, kStepSeconds } from "./physics-replay.mjs";

const [output, backgroundPath] = process.argv.slice(2);
const settings = {
    width: 7,
    height: 8,
    depth: 7,
    spacing: 0.087,
    smoothing: 0.192,
    restDensity: 3.5,
    pressure: 530,
    viscosity: 7,
    low: [-1.47, 0.165, 5.28],
    high: [1.47, 1.12, 6.44],
    origin: [-1.34, 0.185, 5.6],
    gateX: -0.58,
    stepSeconds: kStepSeconds,
    substeps: 4,
};
const coarseSurface = {
    x: 18,
    y: 8,
    z: 9,
    cellSize: [0.18, 0.153, 0.16],
    origin: [-1.61, 0.035, 5.12],
    radius: 0.19,
    iso: 0.51,
};
const surface =
    process.env.V2R_LIQUID_FINE === "1"
        ? {
              ...coarseSurface,
              x: 24,
              y: 10,
              z: 11,
              cellSize: [
                  (coarseSurface.x * coarseSurface.cellSize[0]) / 24,
                  (coarseSurface.y * coarseSurface.cellSize[1]) / 10,
                  (coarseSurface.z * coarseSurface.cellSize[2]) / 11,
              ],
          }
        : coarseSurface;
const vertexCount = surface.x * surface.y * surface.z * 36;
const name = "Water.particles";
const gate = "Water.gate";
const mesh = "Surface.vertices";

// Each vertex is unique on import, so the fixed tetrahedron slot numbers survive glTF vertex merging.
const positions = new Float32Array(vertexCount * 3);
const indices = Uint32Array.from({ length: vertexCount }, (_, i) => i);
for (let i = 0; i < vertexCount; i++) {
    const cell = Math.floor(i / 36);
    const col = cell % surface.x,
        row = Math.floor(cell / surface.x) % surface.y;
    const layer = Math.floor(cell / (surface.x * surface.y));
    positions.set(
        [
            surface.origin[0] + col * surface.cellSize[0] + (i % 36) * 0.001,
            surface.origin[1] + 0.07 + row * surface.cellSize[1] + (i % 3 === 1 ? 0.01 : 0),
            surface.origin[2] + layer * surface.cellSize[2] + (i % 3 === 2 ? 0.01 : 0),
        ],
        i * 3,
    );
}
const sand = [0.41, 0.32, 0.21],
    brick = [0.26, 0.15, 0.075],
    bronze = [0.51, 0.27, 0.1];
const props = [
    boxProp("Limestone channel", [0, 0.08, 5.86], [1.55, 0.08, 0.64], sand),
    boxProp("Low foreground coping", [0, 0.13, 6.52], [1.58, 0.13, 0.075], brick),
    boxProp("Rear coping", [0, 0.25, 5.2], [1.58, 0.25, 0.075], brick),
    boxProp("Left end", [-1.56, 0.24, 5.86], [0.08, 0.24, 0.64], brick),
    boxProp("Right end", [1.56, 0.24, 5.86], [0.08, 0.24, 0.64], brick),
    boxProp("Near sluice rail", [settings.gateX, 0.88, 6.49], [0.055, 0.88, 0.037], bronze),
    boxProp("Far sluice rail", [settings.gateX, 0.88, 5.23], [0.055, 0.88, 0.037], bronze),
    boxProp("Sluice gate", [0, 0, 0], [0.035, 0.479, 0.57], bronze),
    { name: "Extracted water", positions, indices, color: [0.027, 0.33, 0.51], metallic: 0.35, roughness: 0.23 },
];
await runPhysicsDemo({
    output,
    sceneUrl: courtyardSceneUrl(await readFile(backgroundPath), props),
    camera: { origin: [1.65, 3.1, 9.52], target: [0, 0.56, 5.4], fov: 56 },
    makePhysics: (instances) => ({
        graph: {
            passes: [
                { id: "Water", type: "SPHLiquid", params: settings },
                { id: "Surface", type: "LiquidSurface", params: surface },
            ],
            edges: [`${name} -> Surface.particles`],
            outputs: [name, gate, mesh],
        },
        bindings: [
            { mesh: instances - 2, output: gate, stride: 8, previous: 4, body: 0 },
            { mesh: instances - 1, output: mesh, stride: 8, previous: 4 },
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
