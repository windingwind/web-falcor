/**
 * glTF skinning against three.js reference poses (tests/gpu/assets/skinning-reference.json, written by
 * scripts/gen-skinning-reference.mjs). RobotExpressive has two skins over the same 43 joints, and its hands' float
 * weights sum to up to 1.75; the synthetic rig is a single skin with normalized weights. Meshes are posed the way
 * Scene.animate poses them. Also covers a pyscene's {"animationClip": None}, which must import the bind pose.
 */

import { readFile } from "node:fs/promises";
import { createRequire } from "node:module";
import { dirname, join } from "node:path";
import { beforeAll, describe, expect, it } from "vitest";
import { GltfImporter, normalizeSkinWeights } from "../src/Scene/Importer/GltfImporter.js";
import { importSceneOptionsFromBridge, type ImportSceneOptions } from "../src/Scene/SceneBuilder.js";
import { applyMorph, computeSkinMatrices, evaluateGlobals, sampleMorphWeights, skinVertices } from "../src/Scene/Animation/SceneAnimation.js";
import { transformPoint } from "../src/Utils/Math/Matrix.js";
import type { float3 } from "../src/Utils/Math/Vector.js";

const kAssetDir = new URL("../../../tests/gpu/assets/", import.meta.url);
// three.js and web-falcor agree to ~1e-6 (the fixture keeps six decimals); the unnormalized hands were off by 0.4 to 1.1.
const kPositionTolerance = 1e-4;

/** World-space bounds of one glTF triangle primitive (node index, primitive index within its mesh). */
interface PrimitiveBounds {
    node: number;
    primitive: number;
    min: number[];
    max: number[];
}

interface ReferencePose {
    clip: string | null;
    time: number;
    primitives: PrimitiveBounds[];
}

interface SkinningReference {
    assets: { file: string; poses: ReferencePose[] }[];
}

type ParsedGltf = Awaited<ReturnType<typeof GltfImporter.parseToDescs>>;

const readAsset = async (file: string): Promise<Uint8Array> => new Uint8Array(await readFile(new URL(file, kAssetDir)));

const reference = JSON.parse(new TextDecoder().decode(await readAsset("skinning-reference.json"))) as SkinningReference;
const referencePoses = reference.assets.flatMap(({ file, poses }) =>
    poses.map((pose) => ({ file, label: `${file} ${pose.clip ?? "bind pose"} at ${pose.time} s`, ...pose })),
);

function boundsOf(positions: float3[]): { min: number[]; max: number[] } {
    const min = [Infinity, Infinity, Infinity];
    const max = [-Infinity, -Infinity, -Infinity];
    for (const p of positions) {
        [p.x, p.y, p.z].forEach((value, axis) => {
            min[axis] = Math.min(min[axis]!, value);
            max[axis] = Math.max(max[axis]!, value);
        });
    }
    return { min, max };
}

/** Bounds of every imported primitive at `time`, posed as Scene.animate does: morph, then skin or node matrix. */
function posePrimitives(parsed: ParsedGltf, time: number): PrimitiveBounds[] {
    const globals = evaluateGlobals({ nodes: parsed.nodes, channels: parsed.animations, start: 0, duration: 0, weightTracks: parsed.weightTracks }, time);
    const primitivesPerNode = new Map<number, number>();
    return parsed.meshes.map((mesh) => {
        const node = mesh.nodeID!;
        const primitive = primitivesPerNode.get(node) ?? 0;
        primitivesPerNode.set(node, primitive + 1);
        const vertices = mesh.morph ? applyMorph(mesh.vertices, mesh.morph, sampleMorphWeights(mesh.morph, parsed.weightTracks, time)) : mesh.vertices;
        const positions = mesh.skin
            ? skinVertices(vertices, mesh.skin, computeSkinMatrices(mesh.skin, globals)).map((v) => v.position)
            : vertices.map((v) => transformPoint(globals[node]!, v.position));
        return { node, primitive, ...boundsOf(positions) };
    });
}

describe("glTF skinning", () => {
    it("normalizes each vertex's weights in place, like native, and keeps normalized ones bit-identical", () => {
        const weights = Float32Array.of(0.5, 0.75, 0.5, 0, 0.25, 0.25, 0.5, 0, 0, 0, 0, 0);
        expect(normalizeSkinWeights(weights)).toBe(weights);
        const unnormalized = Array.from(weights.subarray(0, 4));
        [0.5 / 1.75, 0.75 / 1.75, 0.5 / 1.75, 0].forEach((expected, k) => expect(unnormalized[k]).toBeCloseTo(expected, 6));
        expect(Array.from(weights.subarray(4, 8))).toEqual([0.25, 0.25, 0.5, 0]);
        expect(Array.from(weights.subarray(8, 12))).toEqual([0, 0, 0, 0]); // no influences: left as is
    });

    it.each(referencePoses)("$label matches three.js", async ({ file, clip, time, primitives }) => {
        const parsed = await GltfImporter.parseToDescs(await readAsset(file), "", undefined, { animationClip: clip });
        const posed = posePrimitives(parsed, time);
        expect(posed.map(({ node, primitive }) => [node, primitive])).toEqual(primitives.map(({ node, primitive }) => [node, primitive]));
        posed.forEach((bounds, i) => {
            const expected = primitives[i]!;
            for (let axis = 0; axis < 3; axis++) {
                expect(Math.abs(bounds.min[axis]! - expected.min[axis]!), `node ${bounds.node} min[${axis}]`).toBeLessThan(kPositionTolerance);
                expect(Math.abs(bounds.max[axis]! - expected.max[axis]!), `node ${bounds.node} max[${axis}]`).toBeLessThan(kPositionTolerance);
            }
        });
    });

    it("imports a single skin's normalized weights unchanged", async () => {
        const parsed = await GltfImporter.parseToDescs(await readAsset("batch1-synthetic-rig.gltf"));
        expect(Array.from(parsed.meshes[0]!.skin!.weights)).toEqual([1, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0]);
    });

    it("gives both RobotExpressive skins the same joints", async () => {
        const parsed = await GltfImporter.parseToDescs(await readAsset("RobotExpressive.glb"), "", undefined, { animationClip: null });
        const skins = parsed.meshes.flatMap((mesh) => (mesh.skin ? [mesh.skin] : []));
        expect(skins).toHaveLength(4); // two primitives per hand
        for (const skin of skins) expect(skin.boneNodeIDs).toEqual(skins[0]!.boneNodeIDs);
    });
});

describe("importScene options from a pyscene", () => {
    /** Evaluates a Python expression to the PyProxy a pyscene's importScene call receives. */
    let pythonDict: (expression: string) => ImportSceneOptions & { destroy(): void };

    beforeAll(async () => {
        const pyodideDir = dirname(createRequire(import.meta.url).resolve("pyodide/package.json"));
        const { loadPyodide } = (await import(join(pyodideDir, "pyodide.mjs"))) as { loadPyodide(options: { indexURL: string }): Promise<{ runPython(source: string): unknown }> };
        const pyodide = await loadPyodide({ indexURL: pyodideDir });
        pythonDict = (expression) => pyodide.runPython(expression) as ImportSceneOptions & { destroy(): void };
    }, 60_000);

    const convert = (expression: string): ImportSceneOptions => {
        const dict = pythonDict(expression);
        const values = importSceneOptionsFromBridge(dict);
        dict.destroy();
        return values;
    };

    it("reads None as the bind pose (Pyodide hands it over as undefined)", () => {
        expect(convert('{"animationClip": None}').animationClip).toBeNull();
    });

    it("keeps every clip when the dict has no animationClip key", () => {
        expect("animationClip" in convert("{}")).toBe(false);
    });

    it("passes names and indices through", () => {
        expect(convert('{"animationClip": "Walking"}').animationClip).toBe("Walking");
        expect(convert('{"animationClip": 3}').animationClip).toBe(3);
    });

    it("leaves plain JS options as they are", () => {
        const options: ImportSceneOptions = { animationClip: undefined };
        expect(importSceneOptionsFromBridge(options)).toBe(options);
    });
});
