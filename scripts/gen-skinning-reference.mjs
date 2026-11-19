#!/usr/bin/env node
/**
 * Generates tests/gpu/assets/skinning-reference.json: world-space bounds of every glTF triangle primitive, posed by
 * three.js (GLTFLoader, AnimationMixer, SkinnedMesh.getVertexPosition) at fixed clip times. three.js renders
 * RobotExpressive correctly in its webgl_animation_skinning_morph example, so its poses are the reference that the
 * skinning tests compare web-falcor's import and animation against (CPU: per primitive; GPU: rendered extents).
 *
 * Usage: node scripts/gen-skinning-reference.mjs   (rewrites the JSON; three is a pinned dev dependency)
 */

import { readFileSync, writeFileSync } from "node:fs";
import { resolve, dirname } from "node:path";
import { fileURLToPath } from "node:url";
import { AnimationMixer, Vector3, REVISION } from "three";
import { GLTFLoader } from "three/examples/jsm/loaders/GLTFLoader.js";

const kRepoRoot = resolve(dirname(fileURLToPath(import.meta.url)), "..");
const kAssetDir = resolve(kRepoRoot, "tests/gpu/assets");
const kOutput = resolve(kAssetDir, "skinning-reference.json");
// Six decimals keep the file small; poses agree with web-falcor to ~1e-6 and the tests allow 1e-4.
const kDecimals = 6;

/**
 * Poses to record per asset. A null clip is the bind pose. Times stay inside each clip's key range
 * (RobotExpressive's Walking ends at 0.9583 s), where clip looping cannot differ between engines.
 */
const kPoses = [
    {
        file: "RobotExpressive.glb",
        poses: [
            { clip: null, time: 0 },
            { clip: "Walking", time: 0 },
            { clip: "Walking", time: 0.25 },
            { clip: "Walking", time: 0.5 },
            { clip: "Walking", time: 0.75 },
        ],
    },
    {
        file: "batch1-synthetic-rig.gltf",
        poses: [
            { clip: null, time: 0 },
            { clip: "Walk", time: 0.5 },
        ],
    },
];

// three's FileLoader reads a .gltf's data: URI buffers and reports progress with ProgressEvent, which Node lacks.
globalThis.ProgressEvent ??= class ProgressEvent extends Event {
    constructor(type, init = {}) {
        super(type);
        Object.assign(this, init);
    }
};

/** Loads a .glb or .gltf (embedded buffers) from the asset directory. */
async function loadGltf(file) {
    const bytes = readFileSync(resolve(kAssetDir, file));
    const data = file.endsWith(".glb") ? bytes.buffer.slice(bytes.byteOffset, bytes.byteOffset + bytes.byteLength) : bytes.toString("utf8");
    return new GLTFLoader().parseAsync(data, "");
}

/** glTF node index and primitive index of a three.js mesh (multi-primitive meshes are children of the node's group). */
function primitiveOf(gltf, mesh) {
    const association = gltf.parser.associations.get(mesh);
    const node = association.nodes ?? gltf.parser.associations.get(mesh.parent).nodes;
    return { node, primitive: association.primitives ?? 0 };
}

const round = (value) => Number(value.toFixed(kDecimals));

/** World-space bounds of every mesh primitive at one pose, in glTF node order. Each pose loads a fresh copy, so no
 *  bone keeps an earlier pose's transform. */
async function posePrimitives(file, clip, time) {
    const gltf = await loadGltf(file);
    const mixer = new AnimationMixer(gltf.scene);
    if (clip !== null) {
        const animation = gltf.animations.find((candidate) => candidate.name === clip);
        if (!animation) throw new Error(`gen-skinning-reference: no clip '${clip}'`);
        mixer.clipAction(animation).play();
    }
    mixer.setTime(time);
    gltf.scene.updateMatrixWorld(true);

    const primitives = [];
    const vertex = new Vector3();
    gltf.scene.traverse((object) => {
        if (!object.isMesh) return;
        const min = [Infinity, Infinity, Infinity];
        const max = [-Infinity, -Infinity, -Infinity];
        const positions = object.geometry.attributes.position;
        for (let i = 0; i < positions.count; i++) {
            // getVertexPosition applies morph targets and skinning; matrixWorld then places the mesh.
            object.getVertexPosition(i, vertex).applyMatrix4(object.matrixWorld);
            vertex.toArray().forEach((value, axis) => {
                min[axis] = Math.min(min[axis], value);
                max[axis] = Math.max(max[axis], value);
            });
        }
        primitives.push({ ...primitiveOf(gltf, object), min: min.map(round), max: max.map(round) });
    });
    primitives.sort((a, b) => a.node - b.node || a.primitive - b.primitive);
    return primitives;
}

const assets = [];
for (const { file, poses } of kPoses) {
    const posed = [];
    for (const { clip, time } of poses) posed.push({ clip, time, primitives: await posePrimitives(file, clip, time) });
    assets.push({ file, poses: posed });
}
const reference = {
    generator: `scripts/gen-skinning-reference.mjs, three.js r${REVISION}`,
    assets,
};
// One primitive per line keeps the file reviewable.
const lines = JSON.stringify(reference, null, 1).replace(/\{\s+("node"[^{}]*?)\s+\}/g, (_match, body) => `{ ${body.replace(/\s+/g, " ")} }`);
writeFileSync(kOutput, lines + "\n");
console.log(`gen-skinning-reference: wrote ${assets.length} assets to ${kOutput}`);
