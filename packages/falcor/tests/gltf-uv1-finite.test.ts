/**
 * CPU check of the importer side of the X02 non-finite pixels: after parsing and the tangent merge, every mesh's
 * TEXCOORD_1 stream must match its vertex count and every vertex attribute must be finite (the Scene fills its texCrd1
 * buffer from mesh.texCrd1[i], so a short stream would write NaN). Set GLTF_FINITE_PROBE=/path/a.glb[:/path/b.glb] to
 * also report counts for real assets (numbers only, nothing is written).
 */
import { readFileSync } from "node:fs";
import { describe, expect, it } from "vitest";
import { GltfImporter } from "../src/Scene/Importer/GltfImporter.js";
import { SceneBuilderBridge, SceneBuilderFlags } from "../src/Scene/SceneBuilder.js";
import type { SceneMeshDesc } from "../src/Scene/Scene.js";

// Node has no image decoding API; the mesh data does not depend on the decoded pixels.
const g = globalThis as Record<string, unknown>;
g["ImageData"] ??= class {
    constructor(readonly data: Uint8ClampedArray, readonly width: number, readonly height: number) {}
};
g["createImageBitmap"] ??= async (image: { width: number; height: number }) => ({ width: image.width, height: image.height, close() {} });

interface MeshReport {
    mesh: number;
    vertices: number;
    uv1Length: number | null;
    uv1LengthMismatch: boolean;
    nonFinite: { position: number; normal: number; tangent: number; uv0: number; uv1: number };
    zeroNormal: number;
    zeroTangent: number;
}

function inspect(meshes: SceneMeshDesc[]): MeshReport[] {
    return meshes.map((m, mesh) => {
        const bad = { position: 0, normal: 0, tangent: 0, uv0: 0, uv1: 0 };
        let zeroNormal = 0,
            zeroTangent = 0;
        const finite = (...v: number[]) => v.every(Number.isFinite);
        for (const v of m.vertices) {
            if (!finite(v.position.x, v.position.y, v.position.z)) bad.position++;
            if (!finite(v.normal.x, v.normal.y, v.normal.z)) bad.normal++;
            if (!finite(v.tangent.x, v.tangent.y, v.tangent.z, v.tangent.w)) bad.tangent++;
            if (!finite(v.texCrd.x, v.texCrd.y)) bad.uv0++;
            if (Math.hypot(v.normal.x, v.normal.y, v.normal.z) < 1e-8) zeroNormal++;
            if (Math.hypot(v.tangent.x, v.tangent.y, v.tangent.z) < 1e-8) zeroTangent++;
        }
        if (m.texCrd1) for (const x of m.texCrd1) if (!Number.isFinite(x)) bad.uv1++;
        const uv1Length = m.texCrd1 ? m.texCrd1.length : null;
        return { mesh, vertices: m.vertices.length, uv1Length, uv1LengthMismatch: uv1Length !== null && uv1Length !== m.vertices.length * 2, nonFinite: bad, zeroNormal, zeroTangent };
    });
}

/** The importer's CPU stages as importFromBytes runs them (parse, then the tangent merge when a normal map exists). */
async function importMeshes(bytes: Uint8Array): Promise<SceneMeshDesc[]> {
    const parsed = await GltfImporter.parseToDescs(bytes);
    if (parsed.materials.some((material) => material.basic.texNormalMap !== undefined)) {
        await new SceneBuilderBridge(SceneBuilderFlags.Default).prepareImportedMeshTangents(parsed.meshes);
    }
    return parsed.meshes;
}

/** Two quads sharing one buffer: quad A with TEXCOORD_1 (optionally degenerate), quad B without it. */
function x02LikeGltf(degenerateUv1: boolean, normalMap: boolean): Uint8Array {
    const corners = [[-1, -1], [1, -1], [1, 1], [-1, 1]] as const;
    const pos = corners.flatMap(([x, y]) => [x, y, 0]);
    const nrm = corners.flatMap(() => [0, 0, 1]);
    const uv0 = corners.flatMap(([x, y]) => [(x + 1) / 2, (1 - y) / 2]);
    const uv1 = degenerateUv1 ? corners.flatMap(() => [0.5, 0.5]) : corners.flatMap(([x, y]) => [(1 - x) / 2, (1 - y) / 2]);
    const floats = new Float32Array([...pos, ...nrm, ...uv0, ...uv1]);
    const indices = new Uint16Array([0, 1, 2, 0, 2, 3]);
    const pixel = Uint8Array.from(atob("iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mP8z8DwHwAFBQIAX8jx0gAAAABJRU5ErkJggg=="), (c) => c.charCodeAt(0));
    const buffer = new Uint8Array(floats.byteLength + 12 + ((pixel.byteLength + 3) & ~3));
    buffer.set(new Uint8Array(floats.buffer), 0);
    buffer.set(new Uint8Array(indices.buffer), floats.byteLength);
    buffer.set(pixel, floats.byteLength + 12);
    const json = {
        asset: { version: "2.0" },
        scene: 0,
        scenes: [{ nodes: [0, 1] }],
        nodes: [{ mesh: 0 }, { mesh: 1, translation: [3, 0, 0] }],
        meshes: [
            { primitives: [{ attributes: { POSITION: 0, NORMAL: 1, TEXCOORD_0: 2, TEXCOORD_1: 3 }, indices: 4, material: 0 }] },
            { primitives: [{ attributes: { POSITION: 0, NORMAL: 1, TEXCOORD_0: 2 }, indices: 4, material: 1 }] },
        ],
        materials: [
            { emissiveFactor: [1, 1, 1], emissiveTexture: { index: 0, texCoord: 1 }, ...(normalMap ? { normalTexture: { index: 0 } } : {}) },
            { extensions: { KHR_materials_unlit: {} }, pbrMetallicRoughness: { baseColorFactor: [0.2, 0.4, 0.8, 1] } },
        ],
        extensionsUsed: ["KHR_materials_unlit"],
        textures: [{ source: 0 }],
        images: [{ bufferView: 5, mimeType: "image/png" }],
        accessors: [
            { bufferView: 0, componentType: 5126, count: 4, type: "VEC3", min: [-1, -1, 0], max: [1, 1, 0] },
            { bufferView: 1, componentType: 5126, count: 4, type: "VEC3" },
            { bufferView: 2, componentType: 5126, count: 4, type: "VEC2" },
            { bufferView: 3, componentType: 5126, count: 4, type: "VEC2" },
            { bufferView: 4, componentType: 5123, count: 6, type: "SCALAR" },
        ],
        bufferViews: [
            { buffer: 0, byteOffset: 0, byteLength: 48 },
            { buffer: 0, byteOffset: 48, byteLength: 48 },
            { buffer: 0, byteOffset: 96, byteLength: 32 },
            { buffer: 0, byteOffset: 128, byteLength: 32 },
            { buffer: 0, byteOffset: 160, byteLength: 12 },
            { buffer: 0, byteOffset: 172, byteLength: pixel.byteLength },
        ],
        buffers: [{ byteLength: buffer.byteLength, uri: `data:application/octet-stream;base64,${btoa(String.fromCharCode(...buffer))}` }],
    };
    return new TextEncoder().encode(JSON.stringify(json));
}

describe("glTF TEXCOORD_1 stream stays finite (X02)", () => {
    for (const degenerate of [false, true])
        for (const normalMap of [false, true])
            it(`degenerate UV1 ${degenerate}, normal map ${normalMap}`, async () => {
                const report = inspect(await importMeshes(x02LikeGltf(degenerate, normalMap)));
                for (const mesh of report) {
                    expect(mesh.uv1LengthMismatch, JSON.stringify(mesh)).toBe(false);
                    expect(Object.values(mesh.nonFinite).every((n) => n === 0), JSON.stringify(mesh)).toBe(true);
                }
                expect(report[0]!.uv1Length).not.toBeNull();
            });

    const probe = process.env["GLTF_FINITE_PROBE"];
    it.runIf(!!probe)("probe real assets (numbers only)", async () => {
        for (const path of probe!.split(":")) {
            const report = inspect(await importMeshes(new Uint8Array(readFileSync(path))));
            const flagged = report.filter((m) => m.uv1LengthMismatch || Object.values(m.nonFinite).some((n) => n > 0) || m.zeroNormal > 0);
            const sum = (f: (m: MeshReport) => number) => report.reduce((s, m) => s + f(m), 0);
            console.log(
                JSON.stringify({
                    asset: path.split("/").pop(),
                    meshes: report.length,
                    meshesWithUv1: report.filter((m) => m.uv1Length !== null).length,
                    uv1LengthMismatch: report.filter((m) => m.uv1LengthMismatch).length,
                    nonFinite: { position: sum((m) => m.nonFinite.position), normal: sum((m) => m.nonFinite.normal), tangent: sum((m) => m.nonFinite.tangent), uv0: sum((m) => m.nonFinite.uv0), uv1: sum((m) => m.nonFinite.uv1) },
                    zeroNormal: sum((m) => m.zeroNormal),
                    zeroTangent: sum((m) => m.zeroTangent),
                    flagged: flagged.slice(0, 20),
                }),
            );
        }
    }, 300_000); // real scenes take seconds to import
});
