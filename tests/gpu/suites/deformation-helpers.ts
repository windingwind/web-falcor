/**
 * Shared fixtures of the ConsistentDeformation and WorldBend GPU tests: a small synthetic city (a tessellated ground
 * strip and tessellated boxes, one of them on a rotated and scaled node transform), its baked copy (the deformed
 * vertices given to a new Scene as static geometry), private scene-buffer readback, and the motion-vector reference
 * computed from the CPU deformation.
 */

import {
    LightType,
    Scene,
    deformVertex,
    deformedPosition,
    float2,
    float3,
    float4,
    inverse,
    matrixFromRotationXYZ,
    matrixFromScaling,
    matrixFromTranslation,
    mulMat,
    normalize3,
    transformPoint,
    transformVector,
    transpose,
    type Buffer,
    type Device,
    type float4x4,
    type SceneMeshDesc,
    type StaticVertex,
    type VertexDeformation,
} from "@web-falcor/falcor";
import { saveArtifact } from "../harness/registry.js";
import type { V3 } from "./stylize-helpers.js";

/** Camera looking down the street towards the fold (the region starts at z = -4 and runs to z = -10). */
export const kCityCamera = { pos: [5, 2.5, 6] as V3, target: [0, 3.2, -7] as V3 };
/** Directional light from above and behind the camera: buildings cast shadows towards -z, onto the folded wall. */
export const kCityLightDirW: V3 = [0.3, -0.8, -0.6];
const kGroundAlbedo: V3 = [0.7, 0.7, 0.7];
const kBuildingAlbedo: V3 = [0.75, 0.35, 0.2];

/** Ground strip: x in [-6, 6], z from 3 to -14, in 0.5 unit steps along z (the bend needs vertices along it). */
const kGround = { x0: -6, x1: 6, z0: 3, z1: -14, columns: 12, rows: 34 };
/** Buildings [min, max]: one before the pivot (never moves), two in the bend region, one beyond it. */
export const kBuildings: [V3, V3][] = [
    [
        [-2.2, 0, -1],
        [-1.2, 1.5, 0],
    ],
    [
        [0.4, 0, -6],
        [1.6, 2.0, -4.8],
    ],
    [
        [-1.8, 0, -9.5],
        [-0.6, 1.2, -8],
    ],
    [
        [0.5, 0, -13],
        [1.7, 1.0, -11.5],
    ],
];
/** Subdivision length of building faces along z and y. */
const kBuildingStep = 0.25;

/** Mesh index of the transformed building (a unit cube on a scaled, rotated and translated node). */
export const kTransformedMesh = 1 + kBuildings.length;
/** The transformed building's node: unit cube [-0.5, 0.5]^3 scaled to 0.8 x 1.4 x 1.0, turned 0.3 rad about y, at x = 2.2, z = -7. */
export function transformedBuildingMatrix(): float4x4 {
    const scale = matrixFromScaling(new float3(0.8, 1.4, 1.0));
    const rotate = matrixFromRotationXYZ(0, 0.3, 0);
    const translate = matrixFromTranslation(new float3(2.2, 0.7, -7));
    return mulMat(translate, mulMat(rotate, scale));
}

/** A vertex with every component rounded to float32, so the Scene's own float32 rounding is a no-op. */
function vertex(p: V3, n: V3, t: V3, uv: [number, number]): StaticVertex {
    const f = Math.fround;
    return {
        position: new float3(f(p[0]), f(p[1]), f(p[2])),
        normal: new float3(f(n[0]), f(n[1]), f(n[2])),
        tangent: new float4(f(t[0]), f(t[1]), f(t[2]), 1),
        texCrd: new float2(f(uv[0]), f(uv[1])),
    };
}

/** A tessellated parallelogram origin + u * edgeU + v * edgeV, appended to `vertices` / `indices`; normal = edgeU x edgeV. */
function appendPatch(vertices: StaticVertex[], indices: number[], origin: V3, edgeU: V3, edgeV: V3, nu: number, nv: number): void {
    const cross: V3 = [
        edgeU[1] * edgeV[2] - edgeU[2] * edgeV[1],
        edgeU[2] * edgeV[0] - edgeU[0] * edgeV[2],
        edgeU[0] * edgeV[1] - edgeU[1] * edgeV[0],
    ];
    const nl = Math.hypot(...cross);
    const tl = Math.hypot(...edgeU);
    const normal = cross.map((c) => c / nl) as V3;
    const tangent = edgeU.map((c) => c / tl) as V3;
    const first = vertices.length;
    for (let j = 0; j <= nv; j++) {
        for (let i = 0; i <= nu; i++) {
            const u = i / nu;
            const v = j / nv;
            const p: V3 = [0, 1, 2].map((k) => origin[k]! + u * edgeU[k]! + v * edgeV[k]!) as V3;
            vertices.push(vertex(p, normal, tangent, [u, v]));
        }
    }
    for (let j = 0; j < nv; j++) {
        for (let i = 0; i < nu; i++) {
            const a = first + j * (nu + 1) + i;
            const b = a + 1;
            const c = a + nu + 2;
            const d = a + nu + 1;
            indices.push(a, b, c, a, c, d);
        }
    }
}

/** A closed box without its bottom, faces subdivided every `step` along z and y. */
function boxMesh(min: V3, max: V3, materialID: number, step = kBuildingStep): SceneMeshDesc {
    const [x0, y0, z0] = min;
    const [x1, y1, z1] = max;
    const nz = Math.max(1, Math.round((z1 - z0) / step));
    const ny = Math.max(1, Math.round((y1 - y0) / step));
    const nx = Math.max(1, Math.round((x1 - x0) / step));
    const vertices: StaticVertex[] = [];
    const indices: number[] = [];
    appendPatch(vertices, indices, [x0, y1, z1], [x1 - x0, 0, 0], [0, 0, z0 - z1], nx, nz); // top, +y
    appendPatch(vertices, indices, [x1, y0, z1], [0, 0, z0 - z1], [0, y1 - y0, 0], nz, ny); // +x
    appendPatch(vertices, indices, [x0, y0, z0], [0, 0, z1 - z0], [0, y1 - y0, 0], nz, ny); // -x
    appendPatch(vertices, indices, [x0, y0, z1], [x1 - x0, 0, 0], [0, y1 - y0, 0], nx, ny); // +z
    appendPatch(vertices, indices, [x1, y0, z0], [x0 - x1, 0, 0], [0, y1 - y0, 0], nx, ny); // -z
    return { vertices, indices: Uint32Array.from(indices), materialID };
}

/** The city: ground (mesh 0), kBuildings (meshes 1..4) and the transformed building (mesh kTransformedMesh). */
export function cityMeshes(): SceneMeshDesc[] {
    const g = kGround;
    const vertices: StaticVertex[] = [];
    const indices: number[] = [];
    appendPatch(vertices, indices, [g.x0, 0, g.z0], [g.x1 - g.x0, 0, 0], [0, 0, g.z1 - g.z0], g.columns, g.rows); // +y
    const ground: SceneMeshDesc = { vertices, indices: Uint32Array.from(indices), materialID: 0 };
    const buildings = kBuildings.map(([min, max]) => boxMesh(min, max, 1));
    const transformed = { ...boxMesh([-0.5, -0.5, -0.5], [0.5, 0.5, 0.5], 1, 0.125), transform: transformedBuildingMatrix() };
    return [ground, ...buildings, transformed];
}

/** World-space vertices of a mesh, computed as Scene.animate does before deforming (normal by the inverse transpose). */
export function worldVertices(mesh: SceneMeshDesc): StaticVertex[] {
    const m = mesh.transform;
    if (!m) return mesh.vertices;
    const normalMatrix = transpose(inverse(m, true));
    return mesh.vertices.map((v) => {
        const tangent = normalize3(transformVector(m, new float3(v.tangent.x, v.tangent.y, v.tangent.z)));
        return {
            position: transformPoint(m, v.position),
            normal: normalize3(transformVector(normalMatrix, v.normal)),
            tangent: new float4(tangent.x, tangent.y, tangent.z, v.tangent.w),
            texCrd: v.texCrd,
        };
    });
}

/** Whether `deformation` moves any world vertex of the mesh (the scene writes such meshes deformed). */
export function meshMoves(mesh: SceneMeshDesc, deformation: VertexDeformation): boolean {
    return worldVertices(mesh).some((v) => deformation.moves(v.position));
}

/**
 * The city with `deformation` baked in: moved meshes become static world-space meshes with deformed vertices, the others
 * stay as they are. A scene of these meshes is what the deformation stage must render, bit for bit.
 */
export function bakedCityMeshes(deformation: VertexDeformation): SceneMeshDesc[] {
    return cityMeshes().map((mesh) => {
        if (!meshMoves(mesh, deformation)) return mesh;
        return {
            vertices: worldVertices(mesh).map((v) => deformVertex(deformation, v)),
            indices: mesh.indices,
            materialID: mesh.materialID,
        };
    });
}

/** A scene of `meshes` with the city materials, light and camera. */
export function makeCityScene(device: Device, meshes: SceneMeshDesc[] = cityMeshes()): Scene {
    const albedo = [kGroundAlbedo, kBuildingAlbedo];
    const mats = albedo.map((c) => ({ basic: { baseColor: new float4(c[0], c[1], c[2], 1), specular: new float4(0, 0.6, 0, 0) } }));
    const scene = new Scene(device, meshes, mats, [
        { type: LightType.Directional, dirW: new float3(...kCityLightDirW), intensity: new float3(3, 3, 3) },
    ]);
    scene.camera.setPosition(new float3(...kCityCamera.pos));
    scene.camera.setTarget(new float3(...kCityCamera.target));
    scene.camera.setUpVector(new float3(0, 1, 0));
    scene.camera.setAspectRatio(1);
    return scene;
}

/** Bytes of one of the scene's GPU buffers ("vertices", "prevVertices", ...); a test-only look at private state. */
export async function sceneBufferBytes(scene: Scene, name: string): Promise<Uint8Array> {
    const buffers = (scene as unknown as { buffers: Record<string, Buffer> }).buffers;
    const buffer = buffers[name];
    if (!buffer) throw new Error(`scene has no buffer ${name}`);
    return new Uint8Array((await buffer.getBlob()).slice());
}

/** A triangle of the deformed city: current and previous world positions of its corners. */
interface DeformedTriangle {
    current: [float3, float3, float3];
    previous: [float3, float3, float3];
}

/** All triangles of the city under the current / previous deformation (static meshes: no motion of their own). */
export function deformedTriangles(current: VertexDeformation, previous: VertexDeformation): DeformedTriangle[] {
    const out: DeformedTriangle[] = [];
    for (const mesh of cityMeshes()) {
        const world = worldVertices(mesh);
        const moved = world.some((v) => current.moves(v.position) || previous.moves(v.position));
        const cur = world.map((v) => (moved ? deformedPosition(current, v.position) : v.position));
        const prev = world.map((v) => (moved ? deformedPosition(previous, v.position) : v.position));
        for (let t = 0; t < mesh.indices.length; t += 3) {
            const [a, b, c] = [mesh.indices[t]!, mesh.indices[t + 1]!, mesh.indices[t + 2]!];
            out.push({ current: [cur[a]!, cur[b]!, cur[c]!], previous: [prev[a]!, prev[b]!, prev[c]!] });
        }
    }
    return out;
}

/** Barycentrics of `p` on triangle (a, b, c) and its distance to the triangle's plane. */
function barycentrics(p: float3, [a, b, c]: [float3, float3, float3]): { weights: V3; planeDistance: number } {
    const e0: V3 = [b.x - a.x, b.y - a.y, b.z - a.z];
    const e1: V3 = [c.x - a.x, c.y - a.y, c.z - a.z];
    const d: V3 = [p.x - a.x, p.y - a.y, p.z - a.z];
    const dot = (u: V3, v: V3) => u[0] * v[0] + u[1] * v[1] + u[2] * v[2];
    const d00 = dot(e0, e0),
        d01 = dot(e0, e1),
        d11 = dot(e1, e1),
        d20 = dot(d, e0),
        d21 = dot(d, e1);
    const det = d00 * d11 - d01 * d01;
    const v = (d11 * d20 - d01 * d21) / det;
    const w = (d00 * d21 - d01 * d20) / det;
    const n: V3 = [e0[1] * e1[2] - e0[2] * e1[1], e0[2] * e1[0] - e0[0] * e1[2], e0[0] * e1[1] - e0[1] * e1[0]];
    const planeDistance = Math.abs(dot(d, n)) / Math.hypot(...n);
    return { weights: [1 - v - w, v, w], planeDistance };
}

/**
 * Reference motion vector of each pixel with geometry, from the G-buffer's posW: the triangle containing posW gives
 * the barycentrics, the previous position is the same barycentric blend of the previous deformed corners, and the
 * motion vector is its screen position (prevViewProjMatNoJitter, UV with y down) minus the pixel centre's UV, as
 * GBufferRaster's calcMotionVector. Returns NaN pairs where no triangle contains posW (silhouette pixels).
 */
export function referenceMotionVectors(scene: Scene, posW: Float32Array, size: number, triangles: DeformedTriangle[]): Float32Array {
    const viewProj = scene.camera.getData().prevViewProjMatNoJitter;
    const row = (r: number) => [0, 1, 2, 3].map((c) => viewProj.get(r, c));
    const [r0, r1, , r3] = [row(0), row(1), row(2), row(3)];
    const out = new Float32Array(size * size * 2).fill(Number.NaN);
    // Containment tolerances: posW is float32 (relative 6e-8 at |p| ~ 10) on a planar triangle.
    const kPlaneTolerance = 2e-5;
    const kInsideTolerance = 1e-4;
    for (let i = 0; i < size * size; i++) {
        if (posW[i * 4 + 3] === 0) continue;
        const p = new float3(posW[i * 4]!, posW[i * 4 + 1]!, posW[i * 4 + 2]!);
        let best: { weights: V3; planeDistance: number; triangle: DeformedTriangle } | null = null;
        for (const triangle of triangles) {
            const { weights, planeDistance } = barycentrics(p, triangle.current);
            if (planeDistance > kPlaneTolerance || weights.some((w) => w < -kInsideTolerance)) continue;
            if (!best || planeDistance < best.planeDistance) best = { weights, planeDistance, triangle };
        }
        if (!best) continue;
        const [w0, w1, w2] = best.weights;
        const [a, b, c] = best.triangle.previous;
        const prev = [w0 * a.x + w1 * b.x + w2 * c.x, w0 * a.y + w1 * b.y + w2 * c.y, w0 * a.z + w1 * b.z + w2 * c.z, 1];
        const clip = (r: number[]) => r[0]! * prev[0]! + r[1]! * prev[1]! + r[2]! * prev[2]! + r[3]!;
        const w = clip(r3);
        const x = i % size;
        const y = Math.floor(i / size);
        out[i * 2] = (clip(r0) / w) * 0.5 + 0.5 - (x + 0.5) / size;
        out[i * 2 + 1] = (clip(r1) / w) * -0.5 + 0.5 - (y + 0.5) / size;
    }
    return out;
}

/** Saves an RGBA float readback as a PNG artifact (Reinhard tone map, sRGB-like gamma) for visual inspection. */
export async function saveColor(name: string, rgba: Float32Array, size: number): Promise<void> {
    const bytes = new Uint8Array(size * size * 4);
    const stride = rgba.length / (size * size);
    for (let i = 0; i < size * size; i++) {
        for (let c = 0; c < 3; c++) {
            const x = Math.max(rgba[i * stride + c]!, 0);
            bytes[i * 4 + c] = Math.round(255 * Math.pow(x / (1 + x), 1 / 2.2));
        }
        bytes[i * 4 + 3] = 255;
    }
    await saveArtifact(name, bytes, size, size, false);
}
