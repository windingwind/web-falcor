import { createWriteStream } from "node:fs";
import { mkdir, readFile } from "node:fs/promises";
import { dirname, resolve } from "node:path";
import { Readable } from "node:stream";
import { pipeline } from "node:stream/promises";
import { readBackground } from "./particle-baffle-scene.mjs";

/** Composes a self-contained batch snapshot with bind-pose meshes for the live solver. */
function composePhysicsScene({ gltf, binary }, additions, removeActors) {
    const buffers = [binary];
    let offset = binary.length;
    function append(data, type, components, bounds = {}) {
        const bytes = Buffer.from(data.buffer, data.byteOffset, data.byteLength);
        const bufferView = gltf.bufferViews.length;
        gltf.bufferViews.push({ buffer: 0, byteOffset: offset, byteLength: bytes.length });
        const accessor = gltf.accessors.length;
        gltf.accessors.push({
            bufferView,
            componentType: data instanceof Uint32Array ? 5125 : 5126,
            count: data.length / components,
            type,
            ...bounds,
        });
        buffers.push(bytes);
        offset += bytes.length;
        return accessor;
    }
    const roots = gltf.scenes[gltf.scene ?? 0].nodes;
    if (removeActors) {
        const retained = roots.filter((index) => !removeActors.test(gltf.nodes[index].name ?? ""));
        if (retained.length === roots.length) throw new Error("The imported snapshot has no matching baked actors.");
        roots.splice(0, roots.length, ...retained);
    }
    for (const { name, positions, indices, color, metallic = 0, roughness = 0.7 } of additions) {
        const min = [Infinity, Infinity, Infinity],
            max = [-Infinity, -Infinity, -Infinity];
        for (let i = 0; i < positions.length; i++) {
            const axis = i % 3;
            min[axis] = Math.min(min[axis], positions[i]);
            max[axis] = Math.max(max[axis], positions[i]);
        }
        const position = append(positions, "VEC3", 3, { min, max });
        const elements = append(indices, "SCALAR", 1);
        const material = gltf.materials.length;
        gltf.materials.push({
            doubleSided: true,
            pbrMetallicRoughness: {
                baseColorFactor: [...color, 1],
                metallicFactor: metallic,
                roughnessFactor: roughness,
            },
        });
        const mesh = gltf.meshes.length;
        gltf.meshes.push({ name, primitives: [{ attributes: { POSITION: position }, indices: elements, material }] });
        roots.push(gltf.nodes.length);
        gltf.nodes.push({ name, mesh });
    }
    gltf.buffers = [{ byteLength: offset }];
    return { gltf, buffers };
}

function embeddedSceneUrl({ gltf, buffers }) {
    gltf.buffers[0].uri = "data:application/octet-stream;base64," + Buffer.concat(buffers).toString("base64");
    return "data:model/gltf+json;base64," + Buffer.from(JSON.stringify(gltf)).toString("base64");
}

export function physicsSceneUrl(background, additions, removeActors) {
    return embeddedSceneUrl(composePhysicsScene(readBackground(background), additions, removeActors));
}

/** Original geometry and authored analytical lights for a controlled solver comparison. */
export function physicsBenchSceneUrl(additions, lights) {
    const gltf = {
        asset: { version: "2.0" },
        scene: 0,
        scenes: [{ nodes: lights.map((_, index) => index) }],
        extensionsUsed: ["KHR_lights_punctual"],
        extensions: { KHR_lights_punctual: { lights: lights.map(({ translation, ...light }) => light) } },
        nodes: lights.map(({ translation }, light) => ({ translation, extensions: { KHR_lights_punctual: { light } } })),
        meshes: [],
        materials: [],
        accessors: [],
        bufferViews: [],
    };
    return embeddedSceneUrl(composePhysicsScene({ gltf, binary: Buffer.alloc(0) }, additions));
}

/** Large assets stay in binary form and are served by the loopback driver. */
export async function writePhysicsScene(backgroundPath, output, additions, { removeActors, lightScale = 1 } = {}) {
    const path = resolve(output);
    const { gltf, buffers } = composePhysicsScene(readBackground(await readFile(backgroundPath)), additions, removeActors);
    for (const light of gltf.extensions?.KHR_lights_punctual?.lights ?? [])
        light.intensity = (light.intensity ?? 1) * lightScale;
    const json = Buffer.from(JSON.stringify(gltf));
    const padding = Buffer.alloc((4 - json.length % 4) % 4, 0x20);
    const header = Buffer.alloc(20);
    const binaryHeader = Buffer.alloc(8);
    header.writeUInt32LE(0x46546c67, 0);
    header.writeUInt32LE(2, 4);
    header.writeUInt32LE(28 + json.length + padding.length + gltf.buffers[0].byteLength, 8);
    header.writeUInt32LE(json.length + padding.length, 12);
    header.writeUInt32LE(0x4e4f534a, 16);
    binaryHeader.writeUInt32LE(gltf.buffers[0].byteLength, 0);
    binaryHeader.writeUInt32LE(0x004e4942, 4);
    await mkdir(dirname(path), { recursive: true });
    await pipeline(Readable.from([header, json, padding, binaryHeader, ...buffers]), createWriteStream(path));
    return "/@fs/" + path.split("/").map(encodeURIComponent).join("/");
}

export function boxProp(name, center, extent, color) {
    const corners = [
        [-1, -1, -1],
        [1, -1, -1],
        [1, 1, -1],
        [-1, 1, -1],
        [-1, -1, 1],
        [1, -1, 1],
        [1, 1, 1],
        [-1, 1, 1],
    ];
    const sides = [
        [0, 3, 2, 1],
        [4, 5, 6, 7],
        [0, 1, 5, 4],
        [1, 2, 6, 5],
        [2, 3, 7, 6],
        [3, 0, 4, 7],
    ];
    const positions = new Float32Array(24 * 3);
    const indices = new Uint32Array(36);
    for (const [face, side] of sides.entries()) {
        for (const [vertex, corner] of side.entries()) {
            positions.set(
                corners[corner].map((value, axis) => center[axis] + value * extent[axis]),
                (face * 4 + vertex) * 3,
            );
        }
        indices.set(
            [0, 1, 2, 0, 2, 3].map((index) => index + face * 4),
            face * 6,
        );
    }
    return { name, positions, indices, color };
}

export function clothProp({ origin, spacing, columns, rows }) {
    const positions = new Float32Array(columns * rows * 3);
    const indices = [];
    for (let row = 0; row < rows; row++) {
        for (let column = 0; column < columns; column++) {
            const i = row * columns + column;
            positions.set([origin[0] + spacing * column, origin[1] - spacing * row, origin[2]], i * 3);
            if (column + 1 < columns && row + 1 < rows) {
                indices.push(i, i + columns, i + 1, i + 1, i + columns, i + columns + 1);
            }
        }
    }
    return { name: "Woven copper awning", positions, indices: Uint32Array.from(indices), color: [0.68, 0.18, 0.047] };
}

export function sphereProp(name, radius, color) {
    const rings = 12,
        segments = 24;
    const positions = [0, radius, 0];
    const indices = [];
    for (let row = 1; row < rings; row++) {
        const theta = (Math.PI * row) / rings;
        for (let col = 0; col < segments; col++) {
            const phi = (2 * Math.PI * col) / segments;
            positions.push(
                radius * Math.sin(theta) * Math.cos(phi),
                radius * Math.cos(theta),
                radius * Math.sin(theta) * Math.sin(phi),
            );
        }
    }
    const bottom = positions.length / 3;
    positions.push(0, -radius, 0);
    for (let col = 0; col < segments; col++) {
        const next = (col + 1) % segments;
        indices.push(0, next + 1, col + 1);
        for (let row = 0; row + 2 < rings; row++) {
            const a = 1 + row * segments + col,
                b = 1 + row * segments + next;
            indices.push(a, b, a + segments, b, b + segments, a + segments);
        }
        indices.push(bottom, bottom - segments + col, bottom - segments + next);
    }
    return {
        name,
        positions: Float32Array.from(positions),
        indices: Uint32Array.from(indices),
        color,
        roughness: 0.32,
    };
}
