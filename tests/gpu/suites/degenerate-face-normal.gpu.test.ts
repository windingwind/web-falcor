/**
 * Degenerate-triangle face normals (fix/degenerate-face-normal; see docs/degenerate-face-normal.md).
 *
 * Scene: a floor, an occluder quad, one valid tilted triangle and a mesh of exactly collinear and zero-area triangles
 * hovering above the floor. All coordinates of the degenerate triangles are dyadic (multiples of 1/128), so their
 * object-space edge vectors are exact and cross(e1, e2) is exactly zero, as for the T-junction fillers of the Kenney
 * tiles in the scene-import repro. After projection and subpixel snapping the collinear triangles are thin but not
 * empty, so the rasterizer covers single pixels of them; before the fix those pixels had a NaN face normal, and
 * DeferredLighting's shadow-map mode turned it into NaN radiance.
 *  1. gbufferFinite: GBufferRaster faceNormalW is finite on every pixel, in both shader paths (vertex pulling, used
 *     when the V-buffer is connected, and the screen-space-derivative path). With vertex pulling, the pixels of the
 *     collinear triangles carry the interpolated shading normal (the documented fallback).
 *  2. lightingFinite: DeferredLighting color and visibility are finite on every pixel in the None, ShadowMap and
 *     RayTraced shadow modes, and two fresh graphs give bitwise the same outputs.
 *  3. validTriangleUnchanged: the valid triangle's face normal is the CPU face normal on every pixel; hashes of every
 *     output with the degenerate pixels masked out are printed (run on this branch and on the test-only commit before
 *     the fix: the hashes must be equal, i.e. every other pixel is bit-identical).
 */

import {
    LightType,
    RenderGraph,
    Scene,
    createPass,
    float2,
    float3,
    float4,
    type Device,
    type SceneMaterialDesc,
    type SceneMeshDesc,
    type StaticVertex,
} from "@web-falcor/falcor";
import "@web-falcor/render-passes";
import { gpuTest, expectEq } from "../harness/registry.js";
import { bitwiseEqual, log, norm3, read, type V3 } from "./stylize-helpers.js";

/** Square frame size: large enough for the thin triangles to cover a few pixels, small enough for quick readbacks. */
const kSize = 128;
/** Number of collinear triangles. A snapped sliver covers a pixel centre only occasionally (the repro had 1-3 px from
    four triangles), so many of them keep the covered-pixel count well above zero. */
const kSliverCount = 256;
/** Grid of the degenerate triangles' coordinates (1/128): sums and differences stay exact in float32. */
const kGrid = 1 / 128;
/** Shading (vertex) normal of the degenerate triangles: tilted, so that their pixels are told apart by G.normW. */
const kSliverNormal: V3 = norm3([0.3, 1, 0.2]);
/** The valid tilted triangle (counter-clockwise seen from above, i.e. from the camera). */
const kTiltedTriangle: [V3, V3, V3] = [
    [-1.6, 0.35, 1.1],
    [-0.4, 0.75, 1.3],
    [-0.9, 0.2, 0.2],
];
/** Light direction (towards the scene), as in the stylization fixtures. */
const kLightDirW: V3 = [0.4, -1, 0.3];
/** dot(G.normW, normal) above which a pixel belongs to the surface of that normal (normals differ by > 10 degrees). */
const kSameNormalDot = 0.9999;
/** The valid triangle's face normal on the GPU (pulled path: from the float32 vertices) vs float64 on the CPU: the
    float32 rounding of the vertices and a few ulps of a unit vector. */
const kFaceNormalTolerance = 2e-6;
/** The same for the derivative path, whose normal comes from per-pixel position differences (float32 positions of
    magnitude ~3 differ by ~0.03 between neighbouring pixels: a relative error of ~1e-5 per difference). */
const kDerivativeFaceNormalTolerance = 1e-3;

type ShadowMode = "None" | "ShadowMap" | "RayTraced";
const kShadowModes: ShadowMode[] = ["None", "ShadowMap", "RayTraced"];

/** The face normal of a triangle (normalized cross(p1 - p0, p2 - p0)) in float64. */
function faceNormal(p: [V3, V3, V3]): V3 {
    const e1 = [p[1][0] - p[0][0], p[1][1] - p[0][1], p[1][2] - p[0][2]];
    const e2 = [p[2][0] - p[0][0], p[2][1] - p[0][1], p[2][2] - p[0][2]];
    return norm3([e1[1]! * e2[2]! - e1[2]! * e2[1]!, e1[2]! * e2[0]! - e1[0]! * e2[2]!, e1[0]! * e2[1]! - e1[1]! * e2[0]!]);
}

function vertex(p: V3, n: V3): StaticVertex {
    return { position: new float3(...p), normal: new float3(...n), tangent: new float4(1, 0, 0, 1), texCrd: new float2(0, 0) };
}

/** A mesh of independent triangles, all with vertex normal `n`. */
function triangleMesh(triangles: [V3, V3, V3][], n: V3, materialID: number): SceneMeshDesc {
    const vertices = triangles.flat().map((p) => vertex(p, n));
    return { vertices, indices: Uint32Array.from(vertices.keys()), materialID };
}

/** Axis-aligned horizontal quad at height y (two triangles, counter-clockwise seen from above). */
function horizontalQuad(x0: number, x1: number, z0: number, z1: number, y: number, materialID: number): SceneMeshDesc {
    const c: V3[] = [
        [x0, y, z1],
        [x1, y, z1],
        [x1, y, z0],
        [x0, y, z0],
    ];
    return triangleMesh(
        [
            [c[0]!, c[1]!, c[2]!],
            [c[0]!, c[2]!, c[3]!],
        ],
        [0, 1, 0],
        materialID,
    );
}

/**
 * Exactly collinear triangles p0, p0 + d, p0 + 2d (every other one with its vertices reordered) on dyadic coordinates,
 * plus zero-area triangles with two and with three coincident vertices.
 */
function degenerateTriangles(): [V3, V3, V3][] {
    const triangles: [V3, V3, V3][] = [];
    const kGoldenAngle = Math.PI * (3 - Math.sqrt(5)); // spreads the line directions evenly
    for (let k = 0; k < kSliverCount; k++) {
        const angle = k * kGoldenAngle;
        const origin: V3 = [(((k * 37) % 97) - 48) * 4 * kGrid, 32 * kGrid + (k % 16) * 2 * kGrid, (((k * 53) % 89) - 44) * 4 * kGrid];
        const d: V3 = [Math.round(Math.cos(angle) * 64) * kGrid, ((k % 5) - 2) * kGrid, Math.round(Math.sin(angle) * 64) * kGrid];
        const middle: V3 = [origin[0] + d[0], origin[1] + d[1], origin[2] + d[2]];
        const end: V3 = [origin[0] + 2 * d[0], origin[1] + 2 * d[1], origin[2] + 2 * d[2]];
        triangles.push(k % 2 === 0 ? [origin, middle, end] : [origin, end, middle]);
    }
    const a: V3 = [0.25, 0.5, 0.5];
    const b: V3 = [0.75, 0.5, 0.25];
    triangles.push([a, a, b], [b, a, a], [a, a, a], [b, b, b]);
    return triangles;
}

/** Floor (material 0), occluder (1), valid tilted triangle (1) and degenerate triangles (2); one directional light. */
function makeScene(device: Device): Scene {
    const meshes: SceneMeshDesc[] = [
        horizontalQuad(-3, 3, -3, 3, 0, 0),
        horizontalQuad(0.4, 1.4, -1.2, -0.2, 1.2, 1),
        triangleMesh([kTiltedTriangle], faceNormal(kTiltedTriangle), 1),
        triangleMesh(degenerateTriangles(), kSliverNormal, 2),
    ];
    const albedo: V3[] = [
        [0.8, 0.8, 0.8],
        [0.75, 0.12, 0.1],
        [0.1, 0.25, 0.7],
    ];
    const materials: SceneMaterialDesc[] = albedo.map((c) => ({
        basic: { baseColor: new float4(c[0], c[1], c[2], 1), specular: new float4(0, 0.6, 0, 0) },
    }));
    const scene = new Scene(device, meshes, materials, [
        { type: LightType.Directional, dirW: new float3(...kLightDirW), intensity: new float3(3, 3, 3) },
    ]);
    scene.camera.setPosition(new float3(0.2, 3.4, 3.2));
    scene.camera.setTarget(new float3(0, 0.2, -0.1));
    scene.camera.setUpVector(new float3(0, 1, 0));
    scene.camera.setAspectRatio(1);
    return scene;
}

let graphCount = 0;

/**
 * GBufferRaster "G" (+ DeferredLighting "L" with its shadow inputs when `mode` is given). A connected or marked
 * G.vbuffer selects GBufferRaster's vertex-pulling shader path (always the case with "L"); without it the face normal
 * comes from position derivatives.
 */
function buildGraph(device: Device, scene: Scene, mode: ShadowMode | null, pulling: boolean): RenderGraph {
    const g = new RenderGraph(device, `DegenerateFaceNormal${++graphCount}`);
    g.onResize(kSize, kSize);
    g.addPass(createPass(device, "GBufferRaster", { samplePattern: "Center" }), "G");
    const outputs = ["G.posW", "G.normW", "G.faceNormalW"];
    if (pulling && !mode) outputs.push("G.vbuffer");
    if (mode) {
        g.addPass(createPass(device, "DeferredLighting", { brdf: "LambertGGX", shadowMode: mode, skyLighting: "Off" }), "L");
        g.addEdge("G.vbuffer", "L.vbuffer");
        g.addEdge("G.viewW", "L.viewW");
        outputs.push("L.color", "L.visibility");
        if (mode === "ShadowMap") {
            g.addPass(createPass(device, "CascadedShadowMap", { mapSize: 1024 }), "CSM");
            g.addEdge("CSM.shadowMap", "L.shadowMap");
            g.addEdge("CSM.cascadeData", "L.cascadeData");
        }
    }
    for (const o of outputs) g.markOutput(o);
    g.setScene(scene);
    return g;
}

/** Executes the graph twice (the second frame is read) and reads every marked output except the V-buffer. */
async function render(device: Device, g: RenderGraph, names: string[]): Promise<Record<string, Float32Array>> {
    g.execute(device.renderContext);
    g.execute(device.renderContext);
    const out: Record<string, Float32Array> = {};
    for (const name of names) out[name] = await read(device, g.getOutput(name)!);
    return out;
}

const kGBufferOutputs = ["G.posW", "G.normW", "G.faceNormalW"];
const kLightingOutputs = [...kGBufferOutputs, "L.color", "L.visibility"];

/** Floats per pixel of a readback (handles padded / expanded single-channel readbacks). */
const channelsOf = (a: Float32Array): number => a.length / (kSize * kSize);

/** Number of non-finite floats in a readback. */
function countNonFinite(a: Float32Array): number {
    let n = 0;
    for (const x of a) if (!Number.isFinite(x)) n++;
    return n;
}

/** Pixels whose shading normal (G.normW) is `n`, i.e. pixels of the surface with that vertex normal. */
function pixelsWithNormal(r: Record<string, Float32Array>, n: V3): number[] {
    const pos = r["G.posW"]!,
        nrm = r["G.normW"]!;
    const pixels: number[] = [];
    for (let i = 0; i < kSize * kSize; i++) {
        if (pos[i * 4 + 3] === 0) continue;
        const d = nrm[i * 4]! * n[0] + nrm[i * 4 + 1]! * n[1] + nrm[i * 4 + 2]! * n[2];
        if (d > kSameNormalDot) pixels.push(i);
    }
    return pixels;
}

/** FNV-1a hash of a readback with the given pixels zeroed. */
function maskedHash(a: Float32Array, masked: number[]): string {
    const copy = a.slice();
    const c = channelsOf(a);
    for (const i of masked) copy.fill(0, i * c, (i + 1) * c);
    const bytes = new Uint8Array(copy.buffer);
    let h = 0x811c9dc5;
    for (const byte of bytes) h = Math.imul(h ^ byte, 0x01000193) >>> 0;
    return h.toString(16).padStart(8, "0");
}

gpuTest("DegenerateFaceNormal.gbufferFinite", async ({ device }) => {
    const scene = makeScene(device);
    let ok = true;
    for (const pulling of [true, false]) {
        const r = await render(device, buildGraph(device, scene, null, pulling), kGBufferOutputs);
        const face = r["G.faceNormalW"]!;
        const slivers = pixelsWithNormal(r, kSliverNormal);
        let notUnit = 0;
        let notFallback = 0;
        for (const i of slivers) {
            const n: V3 = [face[i * 4]!, face[i * 4 + 1]!, face[i * 4 + 2]!];
            if (!(Math.abs(Math.hypot(...n) - 1) < 1e-5)) notUnit++;
            if (!(n[0] * kSliverNormal[0] + n[1] * kSliverNormal[1] + n[2] * kSliverNormal[2] > kSameNormalDot)) notFallback++;
        }
        const nonFinite = countNonFinite(face);
        // Only the pulled path reads the triangle's vertices; the derivative path may see a tiny but non-zero cross
        // product of the position derivatives (a finite, arbitrary direction) instead of the fallback.
        const pathOk = nonFinite === 0 && slivers.length > 0 && notUnit === 0 && (!pulling || notFallback === 0);
        log(
            `DegenerateFaceNormal ${pulling ? "pulled" : "derivative"} path: degenerate px ${slivers.length}, non-finite faceNormalW floats ${nonFinite}, non-unit ${notUnit}, not the shading normal ${notFallback}`,
        );
        ok &&= pathOk;
    }
    expectEq(ok, true, "faceNormalW finite on every pixel; degenerate triangles cover pixels and get the shading normal (pulled path)");
});

gpuTest("DegenerateFaceNormal.lightingFinite", async ({ device }) => {
    const scene = makeScene(device);
    let ok = true;
    for (const mode of kShadowModes) {
        const a = await render(device, buildGraph(device, scene, mode, true), kLightingOutputs);
        const b = await render(device, buildGraph(device, scene, mode, true), kLightingOutputs);
        const slivers = pixelsWithNormal(a, kSliverNormal);
        const nonFinite = ["G.faceNormalW", "L.color", "L.visibility"].map((o) => countNonFinite(a[o]!));
        const repeatable = kLightingOutputs.every((o) => bitwiseEqual(a[o]!, b[o]!));
        log(
            `DegenerateFaceNormal ${mode}: degenerate px ${slivers.length}; non-finite floats faceNormalW/color/visibility ${nonFinite.join("/")}; fresh graphs bitwise equal ${repeatable}`,
        );
        ok &&= slivers.length > 0 && nonFinite.every((n) => n === 0) && repeatable;
    }
    expectEq(ok, true, "DeferredLighting outputs finite in every shadow mode and repeatable");
});

gpuTest("DegenerateFaceNormal.validTriangleUnchanged", async ({ device }) => {
    const scene = makeScene(device);
    const expected = faceNormal(kTiltedTriangle);
    let ok = true;
    for (const pulling of [true, false]) {
        const r = await render(device, buildGraph(device, scene, null, pulling), kGBufferOutputs);
        const face = r["G.faceNormalW"]!;
        const tilted = pixelsWithNormal(r, expected);
        let maxError = 0;
        for (const i of tilted) for (let c = 0; c < 3; c++) maxError = Math.max(maxError, Math.abs(face[i * 4 + c]! - expected[c]!));
        const masked = pixelsWithNormal(r, kSliverNormal);
        log(
            `DegenerateFaceNormal ${pulling ? "pulled" : "derivative"} path: valid triangle px ${tilted.length}, max |faceNormalW - CPU| ${maxError.toExponential(2)}`,
        );
        log(
            `defaultHash DegenerateFaceNormal G ${pulling ? "pulled" : "derivative"} ${kGBufferOutputs.map((o) => `${o}=${maskedHash(r[o]!, masked)}`).join(" ")}`,
        );
        ok &&= tilted.length > 50 && maxError < (pulling ? kFaceNormalTolerance : kDerivativeFaceNormalTolerance);
    }
    for (const mode of kShadowModes) {
        const r = await render(device, buildGraph(device, scene, mode, true), kLightingOutputs);
        const masked = pixelsWithNormal(r, kSliverNormal);
        log(`defaultHash DegenerateFaceNormal L ${mode} ${kLightingOutputs.map((o) => `${o}=${maskedHash(r[o]!, masked)}`).join(" ")}`);
    }
    expectEq(ok, true, "the valid triangle's face normal matches the CPU face normal; masked hashes printed");
});
