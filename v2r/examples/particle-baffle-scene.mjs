/** Self-contained synthetic glTF scene for the fixed-step particle example. */
import { Buffer } from "node:buffer";

const kCubeCorners = [
    [-1, -1, -1],
    [1, -1, -1],
    [1, 1, -1],
    [-1, 1, -1],
    [-1, -1, 1],
    [1, -1, 1],
    [1, 1, 1],
    [-1, 1, 1],
];
const kCubeFaces = [
    [1, 0, 3, 2],
    [4, 5, 6, 7],
    [0, 4, 7, 3],
    [5, 1, 2, 6],
    [0, 1, 5, 4],
    [7, 6, 2, 3],
];
const kCubeTriangles = [0, 1, 2, 0, 2, 3];
const kFloatComponent = 5126;

/** Encodes a small lab set and the baffle's visible pose in an embedded glTF URL. */
export function particleLabUrl(baffle, move, stepSeconds, lastStep) {
    const accessors = [];
    const bufferViews = [];
    const chunks = [];
    let byteLength = 0;
    function addFloats(values, type, count, bounds = {}) {
        const floats = new Float32Array(values);
        const bytes = Buffer.from(floats.buffer);
        bufferViews.push({ buffer: 0, byteOffset: byteLength, byteLength: bytes.length });
        accessors.push({ bufferView: bufferViews.length - 1, componentType: kFloatComponent, type, count, ...bounds });
        chunks.push(bytes);
        byteLength += bytes.length;
        return accessors.length - 1;
    }

    const vertices = kCubeFaces.flatMap((face) => kCubeTriangles.flatMap((corner) => kCubeCorners[face[corner]]));
    const positions = addFloats(vertices, "VEC3", vertices.length / 3, { min: [-1, -1, -1], max: [1, 1, 1] });
    const colours = [
        [0.15, 0.24, 0.28],
        [0.11, 0.16, 0.19],
        [0.37, 0.44, 0.49],
        [0.74, 0.28, 0.055],
        [0.55, 0.63, 0.65],
    ];
    const materials = colours.map((color) => ({
        pbrMetallicRoughness: { baseColorFactor: [...color, 1], roughnessFactor: 0.55, metallicFactor: 0.12 },
    }));
    const meshes = materials.map((_, material) => ({
        primitives: [{ attributes: { POSITION: positions }, material }],
    }));
    const nodes = [];
    function box(name, translation, scale, mesh) {
        nodes.push({ name, mesh, translation, scale });
        return nodes.length - 1;
    }
    box("Test bench", [0, -0.91, 0], [3.0, 0.13, 2.1], 0);
    box("Wall panels", [0, 0.92, -2.42], [3.55, 1.8, 0.09], 2);
    box("Equipment rail", [0, 1.31, -2.29], [3.5, 0.075, 0.09], 1);
    for (const x of [-2.66, 2.66]) {
        box("Instrument cabinet", [x, -0.37, -1.68], [0.27, 0.41, 0.25], 1);
        box("Instrument fascia", [x, -0.33, -1.41], [0.24, 0.11, 0.025], 4);
    }
    for (let x = -11; x <= 11; x++) {
        box("Bench scale mark", [x * 0.23, -0.775, 1.64], [0.012, 0.004, x % 5 === 0 ? 0.085 : 0.04], 4);
    }
    const baffleNode = box("Movable baffle visual", baffle.center, baffle.halfExtent, 3);
    nodes.push({
        name: "Overhead lamp",
        translation: [-2, 5, 3],
        rotation: [-0.42, 0, 0, 0.9075241],
        extensions: { KHR_lights_punctual: { light: 0 } },
    });
    const animations = [];
    if (move) {
        // Place the STEP key between two integer samples, avoiding f32 key time rounding at the action frame.
        const keys = [0, (move.step - 0.5) * stepSeconds, (lastStep + 1) * stepSeconds];
        const input = addFloats(keys, "SCALAR", keys.length, { min: [0], max: [keys[2]] });
        const output = addFloats([...baffle.center, ...move.center, ...move.center], "VEC3", keys.length);
        animations.push({
            samplers: [{ input, output, interpolation: "STEP" }],
            channels: [{ sampler: 0, target: { node: baffleNode, path: "translation" } }],
        });
    }
    const bufferUri = "data:application/octet-stream;base64," + Buffer.concat(chunks).toString("base64");
    const gltf = {
        asset: { version: "2.0" },
        scene: 0,
        scenes: [{ nodes: nodes.map((_, index) => index) }],
        extensionsUsed: ["KHR_lights_punctual"],
        extensions: {
            KHR_lights_punctual: { lights: [{ type: "directional", intensity: 2.1, color: [0.92, 0.97, 1] }] },
        },
        nodes,
        meshes,
        materials,
        animations,
        accessors,
        bufferViews,
        buffers: [{ byteLength, uri: bufferUri }],
    };
    return "data:model/gltf+json;base64," + Buffer.from(JSON.stringify(gltf)).toString("base64");
}
