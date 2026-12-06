/**
 * ConsistentDeformationStage GPU tests on a synthetic city (deformation-helpers.ts) folded up by a BendDeformation.
 * The reference of the deformed scene is the same city with the deformation baked into static meshes: every consumer
 * the stage promises to keep consistent must render it bit for bit.
 *  1. The vertex and previous-position buffers hold exactly the CPU formula's float32 values; meshes the fold does not
 *     reach keep their original bytes.
 *  2. Raster G-buffer channels, the cascaded shadow map and shadow-mapped lighting equal the baked scene (and differ
 *     from the flat one).
 *  3. Ray tracing (GBufferRT over the software BVH, ray-traced shadow visibility) equals the baked scene.
 *  4. Motion vectors equal the projection difference of the previous and current deformed positions.
 *  5. An identity stage (angle 0) and a removed stage render bit for bit like the scene without a stage.
 *  6. Cold vs consecutive: a fresh scene given the stage at one time renders like a scene that went through others first.
 */

import {
    BendDeformation,
    DeformationStage,
    deformVertex,
    deformedPosition,
    float3,
    packPrevVertices,
    packStaticVertices,
    type BendDeformationDesc,
    type Device,
    type RenderGraph,
    type Scene,
} from "@web-falcor/falcor";
import "@web-falcor/render-passes";
import { gpuTest, expectEq } from "../harness/registry.js";
import { bitwiseEqual, kSize, log, read, type PassDecl } from "./stylize-helpers.js";
import { buildGraph } from "./fx-helpers.js";
import {
    bakedCityMeshes,
    cityMeshes,
    deformedTriangles,
    makeCityScene,
    meshMoves,
    referenceMotionVectors,
    saveColor,
    sceneBufferBytes,
    worldVertices,
} from "./deformation-helpers.js";

/** The street folds up (towards +y) beyond z = -4, over 6 units: a quarter turn turns the far street into a wall. */
const kFoldDesc: BendDeformationDesc = {
    pivot: new float3(0, 0, -4),
    direction: new float3(0, 0, -1),
    up: new float3(0, 1, 0),
    angle: 0.5 * Math.PI,
    bendLength: 6,
};
const fold = (angle: number) => BendDeformation.create({ ...kFoldDesc, angle });
const kAngle = 0.5 * Math.PI;
const kPreviousAngle = 0.42 * Math.PI;
const kGBufferOutputs = ["G.posW", "G.normW", "G.faceNormalW", "G.texC", "G.mvec"];
const kShadowOutputs = ["CSM.shadowMap", "L.color", "L.visibility"];
const kRayTracedOutputs = ["RT.posW", "RT.normW", "L.color", "L.visibility"];

type Outputs = Record<string, Float32Array>;

function gbufferGraph(device: Device, scene: Scene): RenderGraph {
    return buildGraph(device, scene, [], [], kGBufferOutputs, kSize, kSize);
}

/** G-buffer + cascaded shadow map + DeferredLighting with shadow-map visibility. */
function shadowGraph(device: Device, scene: Scene): RenderGraph {
    const passes: PassDecl[] = [
        ["CascadedShadowMap", "CSM", { mapSize: 1024 }],
        ["DeferredLighting", "L", { brdf: "LambertGGX", skyLighting: "Off", shadowMode: "ShadowMap" }],
    ];
    const edges: [string, string][] = [
        ["G.vbuffer", "L.vbuffer"],
        ["G.viewW", "L.viewW"],
        ["CSM.shadowMap", "L.shadowMap"],
        ["CSM.cascadeData", "L.cascadeData"],
    ];
    return buildGraph(device, scene, passes, edges, kShadowOutputs, kSize, kSize);
}

/** GBufferRT (software BVH) + DeferredLighting with ray-traced visibility on the raster G-buffer. */
function rayTracedGraph(device: Device, scene: Scene): RenderGraph {
    const passes: PassDecl[] = [
        ["GBufferRT", "RT", { samplePattern: "Center" }],
        ["DeferredLighting", "L", { brdf: "LambertGGX", skyLighting: "Off", shadowMode: "RayTraced" }],
    ];
    const edges: [string, string][] = [
        ["G.vbuffer", "L.vbuffer"],
        ["G.viewW", "L.viewW"],
    ];
    return buildGraph(device, scene, passes, edges, kRayTracedOutputs, kSize, kSize);
}

/** Applies `stage` (undefined: leave the scene alone), animates to `time`, renders once on a new graph and reads `outputs`. */
async function render(
    device: Device,
    scene: Scene,
    graph: (d: Device, s: Scene) => RenderGraph,
    outputs: string[],
    stage?: DeformationStage | null,
    time = 0,
): Promise<Outputs> {
    if (stage !== undefined) scene.setDeformationStage(stage);
    scene.animate(time);
    const g = graph(device, scene);
    g.execute(device.renderContext);
    const out: Outputs = {};
    for (const name of outputs) out[name] = await read(device, g.getOutput(name)!);
    return out;
}

/** Output names whose readbacks differ bitwise. */
function differing(a: Outputs, b: Outputs): string[] {
    return Object.keys(a).filter((name) => !bitwiseEqual(a[name]!, b[name]!));
}

/**
 * Compares `actual` with a reference rendered before and after it: drivers may swap a pipeline for a re-optimised
 * variant that differs in the last bit some time after creation (see fx-helpers coldVsConsecutive), so an output counts
 * as equal when it matches either reference render.
 */
async function equalsReference(reference: () => Promise<Outputs>, actual: () => Promise<Outputs>): Promise<string[]> {
    const before = await reference();
    const result = await actual();
    const after = await reference();
    return Object.keys(result).filter((name) => !bitwiseEqual(result[name]!, before[name]!) && !bitwiseEqual(result[name]!, after[name]!));
}

/** Pixels where two RGBA readbacks differ by more than `tolerance` in any channel. */
function changedPixels(a: Float32Array, b: Float32Array, tolerance = 1e-3): number {
    const stride = a.length / (kSize * kSize);
    let changed = 0;
    for (let i = 0; i < kSize * kSize; i++) {
        for (let c = 0; c < Math.min(stride, 3); c++) {
            if (Math.abs(a[i * stride + c]! - b[i * stride + c]!) > tolerance) {
                changed++;
                break;
            }
        }
    }
    return changed;
}

gpuTest("ConsistentDeformation.vertexBuffersMatchCpuFormula", async ({ device }) => {
    const current = fold(kAngle);
    const previous = fold(kPreviousAngle);
    const scene = makeCityScene(device);
    scene.setDeformationStage(DeformationStage.create(current, previous));
    scene.animate(0);
    const vertices = await sceneBufferBytes(scene, "vertices");
    const prevVertices = await sceneBufferBytes(scene, "prevVertices");
    let offset = 0;
    const report: string[] = [];
    let ok = true;
    for (const [meshID, mesh] of cityMeshes().entries()) {
        const moved = meshMoves(mesh, current) || meshMoves(mesh, previous);
        // Moved meshes: deformed world-space vertices; the others: their object-space vertices, untouched.
        const expected = moved ? worldVertices(mesh).map((v) => deformVertex(current, v)) : mesh.vertices;
        const expectedBytes = new Uint8Array(packStaticVertices(expected));
        const actualBytes = vertices.subarray(offset * 48, (offset + mesh.vertices.length) * 48);
        const vertexMatch = expectedBytes.every((b, i) => b === actualBytes[i]);
        let prevMatch = true;
        if (moved) {
            const expectedPrev = new Uint8Array(
                packPrevVertices(worldVertices(mesh).map((v) => ({ position: deformedPosition(previous, v.position) }))).buffer,
            );
            const actualPrev = prevVertices.subarray(offset * 16, (offset + mesh.vertices.length) * 16);
            prevMatch = expectedPrev.every((b, i) => b === actualPrev[i]);
        }
        report.push(`mesh ${meshID} moved=${moved} vertices=${vertexMatch} prev=${prevMatch}`);
        ok &&= vertexMatch && prevMatch;
        offset += mesh.vertices.length;
    }
    log(`ConsistentDeformation vertex buffers vs CPU formula: ${report.join("; ")}`);
    const movedCount = cityMeshes().filter((m) => meshMoves(m, current)).length;
    expectEq(movedCount >= 3 && movedCount < cityMeshes().length, true, `the fold moves some meshes but not all (${movedCount})`);
    expectEq(ok, true, "vertex and previous-position bytes equal the CPU formula");
});

gpuTest("ConsistentDeformation.rasterAndShadowsMatchBakedGeometry", async ({ device }) => {
    const current = fold(kAngle);
    const stage = DeformationStage.create(current);
    const baked = makeCityScene(device, bakedCityMeshes(current));
    const deformed = makeCityScene(device);
    const outputs = [...kGBufferOutputs.filter((o) => o !== "G.mvec")];
    const gbufferDiff = await equalsReference(
        () => render(device, baked, gbufferGraph, outputs),
        () => render(device, deformed, gbufferGraph, outputs, stage),
    );
    const shadowDiff = await equalsReference(
        () => render(device, baked, shadowGraph, kShadowOutputs),
        () => render(device, deformed, shadowGraph, kShadowOutputs),
    );
    const flat = await render(device, makeCityScene(device), shadowGraph, kShadowOutputs);
    const folded = await render(device, deformed, shadowGraph, kShadowOutputs);
    await saveColor("consistent-deformation-flat", flat["L.color"]!, kSize);
    await saveColor("consistent-deformation-folded", folded["L.color"]!, kSize);
    const litChanged = changedPixels(flat["L.color"]!, folded["L.color"]!);
    const mapChanged = changedPixels(flat["CSM.shadowMap"]!, folded["CSM.shadowMap"]!, 1e-4);
    log(
        `ConsistentDeformation raster vs baked: G-buffer differing [${gbufferDiff.join(", ")}], shadows differing [${shadowDiff.join(", ")}]; vs flat city: ${litChanged} lit px, ${mapChanged} shadow-map texels changed`,
    );
    expectEq(litChanged > 0.1 * kSize * kSize, true, `the fold changes the image (${litChanged} px)`);
    expectEq(mapChanged > 0, true, "the fold changes the shadow map");
    expectEq(gbufferDiff.length, 0, "raster G-buffer equals the baked geometry bit for bit");
    expectEq(shadowDiff.length, 0, "shadow map and shadow-mapped lighting equal the baked geometry bit for bit");
});

gpuTest("ConsistentDeformation.rayTracingMatchesBakedGeometry", async ({ device }) => {
    const current = fold(kAngle);
    const baked = makeCityScene(device, bakedCityMeshes(current));
    const deformed = makeCityScene(device);
    deformed.setDeformationStage(DeformationStage.create(current));
    const diff = await equalsReference(
        () => render(device, baked, rayTracedGraph, kRayTracedOutputs),
        () => render(device, deformed, rayTracedGraph, kRayTracedOutputs),
    );
    // The ray-traced G-buffer sees the same surface as the raster one (BVH and vertex buffer agree).
    const r = await render(device, deformed, rayTracedGraph, ["RT.posW"]);
    const g = await render(device, deformed, gbufferGraph, ["G.posW"]);
    let both = 0;
    let far = 0;
    for (let i = 0; i < kSize * kSize; i++) {
        if (r["RT.posW"]![i * 4 + 3] === 0 || g["G.posW"]![i * 4 + 3] === 0) continue;
        both++;
        const d = Math.hypot(...[0, 1, 2].map((c) => r["RT.posW"]![i * 4 + c]! - g["G.posW"]![i * 4 + c]!));
        if (d > 1e-3) far++;
    }
    log(
        `ConsistentDeformation ray tracing vs baked: differing [${diff.join(", ")}]; RT vs raster posW: ${far} of ${both} px farther than 1e-3`,
    );
    expectEq(both > 0.4 * kSize * kSize, true, `RT and raster both hit (${both} px)`);
    expectEq(far <= 0.01 * both, true, `RT and raster see the same deformed surface (${far} px apart)`);
    expectEq(diff.length, 0, "ray-traced G-buffer and ray-traced shadows equal the baked geometry bit for bit");
});

gpuTest("ConsistentDeformation.motionVectorsFromPrevAndCurrent", async ({ device }) => {
    const current = fold(kAngle);
    const previous = fold(kPreviousAngle);
    const scene = makeCityScene(device);
    const out = await render(device, scene, gbufferGraph, ["G.posW", "G.mvec"], DeformationStage.create(current, previous));
    const reference = referenceMotionVectors(scene, out["G.posW"]!, kSize, deformedTriangles(current, previous));
    const mvec = out["G.mvec"]!;
    const stride = mvec.length / (kSize * kSize);
    let compared = 0;
    let bad = 0;
    let maxError = 0;
    let maxMotion = 0;
    for (let i = 0; i < kSize * kSize; i++) {
        if (Number.isNaN(reference[i * 2]!)) continue;
        compared++;
        const error = Math.max(Math.abs(mvec[i * stride]! - reference[i * 2]!), Math.abs(mvec[i * stride + 1]! - reference[i * 2 + 1]!));
        maxError = Math.max(maxError, error);
        maxMotion = Math.max(maxMotion, Math.hypot(reference[i * 2]!, reference[i * 2 + 1]!));
        // 1e-4 UV = 0.013 px at 128 px: float32 interpolation of prevPosH and posW.
        if (error > 1e-4) bad++;
    }
    log(
        `ConsistentDeformation mvec vs CPU reference: ${compared} px compared, ${bad} above 1e-4 UV, max error ${maxError.toExponential(2)}, max motion ${maxMotion.toFixed(4)} UV`,
    );
    expectEq(compared > 0.4 * kSize * kSize, true, `enough pixels compared (${compared})`);
    expectEq(maxMotion > 0.02, true, `the fold moves between the frames (${maxMotion})`);
    expectEq(bad <= 0.002 * compared, true, `motion vectors match the prev/current deformation (${bad} bad)`);
});

gpuTest("ConsistentDeformation.identityAtAngleZero", async ({ device }) => {
    const identity = DeformationStage.create(fold(0));
    const outputs = [...kGBufferOutputs, ...kShadowOutputs.filter((o) => o !== "L.visibility")];
    const both = (d: Device, s: Scene) => {
        const g = shadowGraph(d, s);
        for (const o of kGBufferOutputs) g.markOutput(o);
        return g;
    };
    const plain = makeCityScene(device);
    const staged = makeCityScene(device);
    const rasterDiff = await equalsReference(
        () => render(device, plain, both, outputs),
        () => render(device, staged, both, outputs, identity),
    );
    const rtDiff = await equalsReference(
        () => render(device, plain, rayTracedGraph, kRayTracedOutputs),
        () => render(device, staged, rayTracedGraph, kRayTracedOutputs),
    );
    const vertices = await sceneBufferBytes(staged, "vertices");
    const original = new Uint8Array(packStaticVertices(cityMeshes().flatMap((m) => m.vertices)));
    const vertexBytesEqual = original.every((b, i) => b === vertices[i]);
    log(
        `ConsistentDeformation angle 0: raster/shadow differing [${rasterDiff.join(", ")}], ray traced differing [${rtDiff.join(", ")}], vertex bytes equal ${vertexBytesEqual}`,
    );
    expectEq(vertexBytesEqual, true, "an identity stage leaves the vertex buffer untouched");
    expectEq(rasterDiff.length, 0, "an identity stage renders the raster, shadow and motion outputs bit for bit");
    expectEq(rtDiff.length, 0, "an identity stage renders the ray-traced outputs bit for bit");
});

gpuTest("ConsistentDeformation.removedStageRestoresScene", async ({ device }) => {
    const outputs = [...kGBufferOutputs, ...kShadowOutputs];
    const both = (d: Device, s: Scene) => {
        const g = shadowGraph(d, s);
        for (const o of kGBufferOutputs) g.markOutput(o);
        return g;
    };
    const plain = makeCityScene(device);
    const staged = makeCityScene(device);
    await render(device, staged, both, outputs, DeformationStage.create(fold(kAngle), fold(kPreviousAngle)), 0);
    await render(device, staged, both, outputs, DeformationStage.create(fold(kPreviousAngle), fold(kAngle)), 1);
    // The previous frame was folded, so one frame of motion back to the flat city; a second frame is fully at rest.
    await render(device, staged, both, outputs, null, 2);
    const diff = await equalsReference(
        () => render(device, plain, both, outputs),
        () => render(device, staged, both, outputs, null, 3),
    );
    const vertices = await sceneBufferBytes(staged, "vertices");
    const original = new Uint8Array(packStaticVertices(cityMeshes().flatMap((m) => m.vertices)));
    const vertexBytesEqual = original.every((b, i) => b === vertices[i]);
    log(`ConsistentDeformation removed stage: differing [${diff.join(", ")}], vertex bytes restored ${vertexBytesEqual}`);
    expectEq(vertexBytesEqual, true, "removing the stage restores the original vertices");
    expectEq(diff.length, 0, "a removed stage renders the undeformed city bit for bit");
});

gpuTest("ConsistentDeformation.coldVsConsecutive", async ({ device }) => {
    const outputs = [...kGBufferOutputs, ...kShadowOutputs];
    const both = (d: Device, s: Scene) => {
        const g = shadowGraph(d, s);
        for (const o of kGBufferOutputs) g.markOutput(o);
        return g;
    };
    // The fold opens over a shot: the angle at time t is (0.1 + 0.2 t) pi; the previous frame is 1/24 s earlier.
    const angleAt = (time: number) => (0.1 + 0.2 * time) * Math.PI;
    const stageAt = (time: number) => DeformationStage.create(fold(angleAt(time)), fold(angleAt(time - 1 / 24)));
    const target = 2;
    const cold = () => render(device, makeCityScene(device), both, outputs, stageAt(target), target);
    const consecutive = async () => {
        const scene = makeCityScene(device);
        const g = both(device, scene);
        for (const time of [0, 0.5, 1.25, 1.5, target]) {
            scene.setDeformationStage(stageAt(time));
            scene.animate(time);
            g.execute(device.renderContext);
        }
        const out: Outputs = {};
        for (const name of outputs) out[name] = await read(device, g.getOutput(name)!);
        return out;
    };
    const diff = await equalsReference(cold, consecutive);
    const other = await render(device, makeCityScene(device), both, outputs, stageAt(1.5), 1.5);
    const coldTarget = await cold();
    const control = differing(coldTarget, other);
    log(
        `ConsistentDeformation cold vs consecutive: differing [${diff.join(", ")}]; control (t = 1.5 vs 2) differing [${control.join(", ")}]`,
    );
    expectEq(control.includes("G.posW") && control.includes("G.mvec"), true, "control: another time renders differently");
    expectEq(diff.length, 0, "consecutive frames end bit for bit at the cold render");
});
