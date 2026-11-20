/**
 * SkinnedSurfaceAnchors (H06): anchors and surface frames on synthetic scenes, checked against CPU expectations.
 *  - anchors on a two-bone skinned tube follow the skinned surface through animate(): positions match CPU skinning,
 *    lie on the G-buffer surface at their pixel within one pixel footprint, normals and UV tangents match the CPU frame;
 *  - previous-pose values equal the current values of the frame before (positions bitwise; rigid instances entirely),
 *    and a static mesh gives identical frames for both poses;
 *  - degenerate triangles and UVs are flagged with the documented fallbacks, out-of-range indices give empty records;
 *  - anchors behind a nearer surface are flagged occluded, offscreen ones offscreen, and the screen position matches
 *    the CPU projection;
 *  - the per-pixel frames from the V-buffer match the G-buffer normal, texture coordinate and tangent;
 *  - fresh graphs repeat bit for bit, and invalid updates are rejected atomically.
 */

import {
    LightType,
    Properties,
    RenderGraph,
    Scene,
    createPass,
    float2,
    float3,
    float4,
    float4x4,
    quatf,
    type Buffer,
    type Device,
} from "@web-falcor/falcor";
import type { AnimationChannel, SceneNode, SkinDesc } from "../../../packages/falcor/src/Scene/Animation/SceneAnimation.js";
import {
    SurfaceAnchorFlags,
    SurfaceFrameFlags,
    buildSurfaceFrame,
    decodeSurfaceAnchorRecords,
    orthonormalBasisTangent,
    type SkinnedSurfaceAnchors,
    type SurfaceAnchor,
    type SurfaceAnchorRecord,
    type SurfaceTriangle,
} from "@web-falcor/render-passes";
import { gpuTest, expectEq } from "../harness/registry.js";
import { bitwiseEqual, log } from "./stylize-helpers.js";

type V2 = [number, number];
type V3 = [number, number, number];

const kSize = 256;
const kFovYDegrees = 45;
const kFrameHeightMm = 24;
const kRadiansPerDegree = Math.PI / 180;

// Tube along x in [-1, 1] with radius 0.3; fine enough that a pixel covers at most one triangle edge.
const kTubeRings = 40;
const kTubeSegments = 48;
const kTubeRadius = 0.3;
// The upper bone takes over between x = -0.3 and x = +0.3 (smoothstep weights).
const kBlendStart = -0.3;
const kBlendEnd = 0.3;
// Root translation and elbow bend at t = 1 (linear from t = 0, held until t = 2 so t = 1 lies inside the loop).
const kRootTranslation: V3 = [0.3, 0.2, 0];
const kBendDegrees = 60;

// float32 skinning on the CPU side of the scene versus float64 here.
const kPositionTolerance = 1e-4;
// Vertex normals are stored as float16 (relative error 2^-11 per component).
const kNormalTolerance = 2e-3;
const kTangentTolerance = 3e-3;

/** A vertex as the scene takes it. */
interface Vertex {
    position: float3;
    normal: float3;
    tangent: float4;
    texCrd: float2;
}

/** Mesh description as the scene takes it (SceneMeshDesc). */
interface MeshDesc {
    vertices: Vertex[];
    indices: Uint32Array;
    materialID: number;
    skin?: SkinDesc;
    nodeID?: number;
    transform?: float4x4;
}

function vertex(position: V3, normal: V3, texCoord: V2, tangent: [number, number, number, number] = [0, 0, 0, 0]): Vertex {
    return {
        position: new float3(...position),
        normal: new float3(...normal),
        tangent: new float4(...tangent),
        texCrd: new float2(...texCoord),
    };
}

/** Quad with corners ordered so that (c1 - c0) x (c2 - c0) points along `normal`; triangles (0, 1, 2) and (0, 2, 3). */
function quad(
    corners: [V3, V3, V3, V3],
    normal: V3,
    tangent: [number, number, number, number] = [0, 0, 0, 0],
    extra: Partial<MeshDesc> = {},
): MeshDesc {
    const uvs: V2[] = [
        [0, 0],
        [1, 0],
        [1, 1],
        [0, 1],
    ];
    return {
        vertices: corners.map((corner, index) => vertex(corner, normal, uvs[index]!, tangent)),
        indices: new Uint32Array([0, 1, 2, 0, 2, 3]),
        materialID: 0,
        ...extra,
    };
}

/** Upper-bone weight of a tube vertex at x. */
function upperWeight(x: number): number {
    const t = Math.min(Math.max((x - kBlendStart) / (kBlendEnd - kBlendStart), 0), 1);
    return t * t * (3 - 2 * t);
}

/** Bind-pose tube vertex (ring i along x, segment j around); u along x, v around. */
function tubeVertex(ring: number, segment: number): { position: V3; normal: V3; texCoord: V2 } {
    const x = -1 + (2 * ring) / kTubeRings;
    const phi = (2 * Math.PI * segment) / kTubeSegments;
    const normal: V3 = [0, Math.cos(phi), Math.sin(phi)];
    return {
        position: [x, kTubeRadius * normal[1], kTubeRadius * normal[2]],
        normal,
        texCoord: [ring / kTubeRings, segment / kTubeSegments],
    };
}

/** Vertex index in the tube mesh. */
function tubeIndex(ring: number, segment: number): number {
    return ring * (kTubeSegments + 1) + segment;
}

/** Corner vertex indices of tube triangle `triangle` (two per quad, outward counter-clockwise). */
function tubeTriangleCorners(triangle: number): [number, number, number] {
    const quadIndex = Math.floor(triangle / 2);
    const ring = Math.floor(quadIndex / kTubeSegments);
    const segment = quadIndex % kTubeSegments;
    const [a, b, c, d] = [
        tubeIndex(ring, segment),
        tubeIndex(ring + 1, segment),
        tubeIndex(ring + 1, segment + 1),
        tubeIndex(ring, segment + 1),
    ];
    return triangle % 2 === 0 ? [a, d, c] : [a, c, b];
}

/** Triangle of the tube quad at (ring, segment); `second` picks its second triangle. */
function tubeTriangle(ring: number, segment: number, second: boolean): number {
    return 2 * (ring * kTubeSegments + segment) + (second ? 1 : 0);
}

/** The two-bone skinned tube: node 0 = root (translates), node 1 = elbow child of the root (bends about z). */
function makeTubeMesh(): MeshDesc {
    const vertices: Vertex[] = [];
    for (let ring = 0; ring <= kTubeRings; ring++) {
        for (let segment = 0; segment <= kTubeSegments; segment++) {
            const bind = tubeVertex(ring, segment);
            // A vertex tangent the scene does not skin: the anchors must not use it on dynamic meshes.
            vertices.push(vertex(bind.position, bind.normal, bind.texCoord, [1, 0, 0, 1]));
        }
    }
    const triangles = 2 * kTubeRings * kTubeSegments;
    const indices = new Uint32Array(triangles * 3);
    for (let triangle = 0; triangle < triangles; triangle++) indices.set(tubeTriangleCorners(triangle), triangle * 3);
    const boneIDs = new Uint32Array(vertices.length * 4);
    const weights = new Float32Array(vertices.length * 4);
    vertices.forEach((entry, index) => {
        const upper = upperWeight(entry.position.x);
        boneIDs[index * 4 + 1] = 1;
        weights[index * 4] = 1 - upper;
        weights[index * 4 + 1] = upper;
    });
    const skin: SkinDesc = { boneNodeIDs: [0, 1], inverseBind: [float4x4.identity(), float4x4.identity()], boneIDs, weights };
    return { vertices, indices, materialID: 0, skin };
}

function tubeNodesAndChannels(): { nodes: SceneNode[]; channels: AnimationChannel[] } {
    const identity = () => ({ t: new float3(0, 0, 0), r: new quatf(0, 0, 0, 1), s: new float3(1, 1, 1) });
    const nodes: SceneNode[] = [
        { parent: -1, ...identity() },
        { parent: 0, ...identity() },
    ];
    const half = 0.5 * kBendDegrees * kRadiansPerDegree;
    const channels: AnimationChannel[] = [
        {
            nodeID: 0,
            path: "translation",
            interp: "LINEAR",
            times: new Float32Array([0, 1, 2]),
            values: new Float32Array([0, 0, 0, ...kRootTranslation, ...kRootTranslation]),
        },
        {
            nodeID: 1,
            path: "rotation",
            interp: "LINEAR",
            times: new Float32Array([0, 1, 2]),
            values: new Float32Array([0, 0, 0, 1, 0, 0, Math.sin(half), Math.cos(half), 0, 0, Math.sin(half), Math.cos(half)]),
        },
    ];
    return { nodes, channels };
}

/** Root translation and bend angle at t (t = 0, 0.5 or 1: where linear and spherical interpolation agree exactly). */
function tubePose(time: number): { translation: V3; angle: number } {
    const blend = Math.min(time, 1);
    return { translation: kRootTranslation.map((component) => component * blend) as V3, angle: kBendDegrees * kRadiansPerDegree * blend };
}

function rotateZ(vector: V3, angle: number): V3 {
    const [c, s] = [Math.cos(angle), Math.sin(angle)];
    return [c * vector[0] - s * vector[1], s * vector[0] + c * vector[1], vector[2]];
}

/** Linear-blend skinning of one bind vertex at a pose, in float64 (normal renormalised like Scene.animate). */
function skinTubeVertex(index: number, time: number): { position: V3; normal: V3; texCoord: V2 } {
    const ring = Math.floor(index / (kTubeSegments + 1));
    const bind = tubeVertex(ring, index % (kTubeSegments + 1));
    const { translation, angle } = tubePose(time);
    const upper = upperWeight(bind.position[0]);
    const bent = rotateZ(bind.position, angle);
    const position = bind.position.map((component, axis) => (1 - upper) * component + upper * bent[axis]! + translation[axis]!) as V3;
    const bentNormal = rotateZ(bind.normal, angle);
    const normal = normalize(bind.normal.map((component, axis) => (1 - upper) * component + upper * bentNormal[axis]!) as V3);
    return { position, normal, texCoord: bind.texCoord };
}

/** CPU expectation of an anchor on the skinned tube at a pose (dynamic mesh: no vertex tangents). */
function expectedTubeFrame(anchor: SurfaceAnchor, time: number) {
    const corners = tubeTriangleCorners(anchor.triangle).map((index) => skinTubeVertex(index, time));
    const triangle: SurfaceTriangle = {
        positions: [corners[0]!.position, corners[1]!.position, corners[2]!.position],
        normals: [corners[0]!.normal, corners[1]!.normal, corners[2]!.normal],
        tangents: null,
        texCoords: [corners[0]!.texCoord, corners[1]!.texCoord, corners[2]!.texCoord],
    };
    return buildSurfaceFrame(triangle, [
        1 - anchor.barycentrics[0] - anchor.barycentrics[1],
        anchor.barycentrics[0],
        anchor.barycentrics[1],
    ]);
}

/** Anchors on the camera-facing side of the tube, along its length (a few slanted ones off the front line). */
function tubeAnchors(): SurfaceAnchor[] {
    const front = kTubeSegments / 4;
    const anchors: SurfaceAnchor[] = [];
    [4, 12, 18, 22, 28, 36].forEach((ring, index) => {
        anchors.push({ instance: 0, triangle: tubeTriangle(ring, front, index % 2 === 1), barycentrics: [0.3, 0.2] });
        anchors.push({ instance: 0, triangle: tubeTriangle(ring, front + (index % 2 === 0 ? 3 : -3), false), barycentrics: [0.25, 0.5] });
    });
    return anchors;
}

function placeCamera(scene: Scene, position: V3, target: V3): void {
    scene.camera.setPosition(new float3(...position));
    scene.camera.setTarget(new float3(...target));
    scene.camera.setUpVector(new float3(0, 1, 0));
    scene.camera.setAspectRatio(1);
    scene.camera.setFrameHeight(kFrameHeightMm);
    scene.camera.setFocalLength((0.5 * kFrameHeightMm) / Math.tan(0.5 * kFovYDegrees * kRadiansPerDegree));
}

const kMaterials = [{ name: "Surface", basic: { baseColor: new float4(0.7, 0.7, 0.7, 1) } }];
const kLight = { type: LightType.Directional, dirW: new float3(0.3, -1, -0.4), intensity: new float3(2, 2, 2) };

/** The skinned tube (instance 0), optionally with a rigid animated quad (instance 1, node 2) and a static quad. */
function makeTubeScene(device: Device, withRigid = false): Scene {
    const { nodes, channels } = tubeNodesAndChannels();
    const meshes: MeshDesc[] = [makeTubeMesh()];
    if (withRigid) {
        nodes.push({ parent: -1, t: new float3(-1.2, -1, -0.5), r: new quatf(0, 0, 0, 1), s: new float3(1, 1, 1) });
        const turn = 0.5 * 40 * kRadiansPerDegree;
        channels.push({
            nodeID: 2,
            path: "rotation",
            interp: "LINEAR",
            times: new Float32Array([0, 1, 2]),
            values: new Float32Array([0, 0, 0, 1, 0, Math.sin(turn), 0, Math.cos(turn), 0, Math.sin(turn), 0, Math.cos(turn)]),
        });
        const corners: [V3, V3, V3, V3] = [
            [0, 0, 0],
            [0.6, 0, 0],
            [0.6, 0.6, 0],
            [0, 0.6, 0],
        ];
        meshes.push(quad(corners, [0, 0, 1], [1, 0, 0, 1], { nodeID: 2 }));
    }
    const scene = new Scene(device, meshes, kMaterials, [kLight], undefined, [], nodes, channels);
    placeCamera(scene, [0, 0.3, 4.5], [0, 0.3, 0]);
    return scene;
}

let graphCount = 0;

/** GBufferRaster "G" -> SkinnedSurfaceAnchors "A" (depth and, with `perPixel`, the V-buffer and frame outputs). */
function buildGraph(
    device: Device,
    scene: Scene,
    properties: Record<string, unknown>,
    options: { depth?: boolean; perPixel?: boolean } = {},
): RenderGraph {
    const graph = new RenderGraph(device, `SkinnedSurfaceAnchorsTest${++graphCount}`);
    graph.onResize(kSize, kSize);
    graph.addPass(createPass(device, "GBufferRaster", { samplePattern: "Center" }), "G");
    graph.addPass(createPass(device, "SkinnedSurfaceAnchors", properties), "A");
    if (options.depth !== false) graph.addEdge("G.depth", "A.depth");
    const outputs = ["A.anchors", "G.posW", "G.normW", "G.texC", "G.tangentW"];
    if (options.perPixel) {
        graph.addEdge("G.vbuffer", "A.vbuffer");
        outputs.push("A.surfaceNormal", "A.surfaceTangent", "A.surfaceTexC");
    }
    for (const output of outputs) graph.markOutput(output);
    graph.setScene(scene);
    return graph;
}

async function readTexture(device: Device, graph: RenderGraph, name: string): Promise<Float32Array> {
    const raw = await device.renderContext.readTextureSubresource(graph.getOutput(name)!);
    return new Float32Array(raw.buffer, raw.byteOffset, raw.byteLength / 4).slice();
}

async function readAnchorBytes(graph: RenderGraph): Promise<Uint8Array> {
    const buffer = graph.getOutputResource("A.anchors") as Buffer;
    return (await buffer.getBlob()).slice();
}

async function readAnchors(graph: RenderGraph): Promise<SurfaceAnchorRecord[]> {
    const pass = graph.getPass("A") as SkinnedSurfaceAnchors;
    return decodeSurfaceAnchorRecords(await readAnchorBytes(graph), pass.anchorRecordCount);
}

function distance(a: readonly number[], b: readonly number[]): number {
    return Math.hypot(a[0]! - b[0]!, a[1]! - b[1]!, a[2]! - b[2]!);
}

function normalize(vector: V3): V3 {
    const length = Math.hypot(...vector);
    return [vector[0] / length, vector[1] / length, vector[2] / length];
}

function hasFlag(flags: number, flag: number): boolean {
    return (flags & flag) !== 0;
}

/** Bitwise equality of float vectors (as stored in float32). */
function sameBits(a: readonly number[], b: readonly number[]): boolean {
    const left = new Float32Array(a);
    const right = new Float32Array(b);
    return bitwiseEqual(left, right);
}

/** Pixel position (x right, y down) of a world point. */
function projectToPixel(scene: Scene, point: readonly number[]): V2 {
    const viewProj = scene.camera.getViewProjMatrix();
    const row = (r: number) =>
        viewProj.get(r, 0) * point[0]! + viewProj.get(r, 1) * point[1]! + viewProj.get(r, 2) * point[2]! + viewProj.get(r, 3);
    const w = row(3);
    return [(0.5 * (row(0) / w) + 0.5) * kSize, (0.5 - 0.5 * (row(1) / w)) * kSize];
}

gpuTest("SkinnedSurfaceAnchors.followsSkinnedSurface", async ({ device }) => {
    const scene = makeTubeScene(device);
    const anchors = tubeAnchors();
    const graph = buildGraph(device, scene, { anchors });
    const camera = scene.camera.getPosition();
    const pixelSizePerDepth = (2 * Math.tan(0.5 * kFovYDegrees * kRadiansPerDegree)) / kSize;
    for (const time of [0, 0.5, 1]) {
        scene.animate(time);
        graph.execute(device.renderContext);
        const records = await readAnchors(graph);
        const posW = await readTexture(device, graph, "G.posW");
        let worstCpu = 0;
        let worstNormal = 0;
        let worstTangent = 0;
        let worstSurfaceRatio = 0;
        let worstBindRatio = Infinity;
        records.forEach((record, index) => {
            const anchor = anchors[index]!;
            const expected = expectedTubeFrame(anchor, time);
            worstCpu = Math.max(worstCpu, distance(record.positionW, expected.positionW));
            worstNormal = Math.max(worstNormal, distance(record.normalW, expected.normalW));
            worstTangent = Math.max(worstTangent, distance(record.tangentW, expected.tangentW));
            expectEq(record.tangentW[3], expected.bitangentSign, `t=${time} anchor ${index}: bitangent sign`);
            const required = SurfaceFrameFlags.Valid | SurfaceFrameFlags.TangentFromUv | SurfaceAnchorFlags.DepthTested;
            expectEq(record.flags, required, `t=${time} anchor ${index}: valid, UV tangent, depth tested, visible (flags ${record.flags})`);

            // The G-buffer surface at the anchor's pixel lies within one pixel footprint (over the surface slope).
            const pixel = Math.floor(record.screen[1]) * kSize + Math.floor(record.screen[0]);
            const surface = Array.from(posW.subarray(pixel * 4, pixel * 4 + 4));
            expectEq(surface[3] !== 0, true, `t=${time} anchor ${index}: the G-buffer has geometry under it`);
            const toCamera = normalize([camera.x - record.positionW[0], camera.y - record.positionW[1], camera.z - record.positionW[2]]);
            const facing = Math.max(
                Math.abs(toCamera[0] * record.normalW[0] + toCamera[1] * record.normalW[1] + toCamera[2] * record.normalW[2]),
                0.3,
            );
            const bound = (record.viewDepth * pixelSizePerDepth) / facing;
            worstSurfaceRatio = Math.max(worstSurfaceRatio, distance(record.positionW, surface) / bound);
            // Sensitivity: on the bent half the bind-pose point is many footprints away from the posed surface.
            if (time === 1 && anchor.triangle >= tubeTriangle(28, 0, false)) {
                const bind = expectedTubeFrame(anchor, 0).positionW;
                worstBindRatio = Math.min(worstBindRatio, distance(bind, surface) / bound);
            }
        });
        log(
            `t=${time}: |anchor - CPU skinning| <= ${worstCpu.toExponential(2)}, normal ${worstNormal.toExponential(2)}, tangent ${worstTangent.toExponential(2)}; |anchor - G posW| <= ${worstSurfaceRatio.toFixed(3)} footprints`,
        );
        expectEq(worstCpu <= kPositionTolerance, true, `t=${time}: positions follow the skinned surface (${worstCpu})`);
        expectEq(worstNormal <= kNormalTolerance, true, `t=${time}: shading normals match (${worstNormal})`);
        expectEq(worstTangent <= kTangentTolerance, true, `t=${time}: UV tangents match (${worstTangent})`);
        expectEq(worstSurfaceRatio <= 1, true, `t=${time}: anchors lie on the rasterised surface (${worstSurfaceRatio} footprints)`);
        if (time === 1) {
            log(`t=1: bind-pose points of the bent half are >= ${worstBindRatio.toFixed(1)} footprints off the posed surface`);
            expectEq(worstBindRatio > 20, true, "the posed surface is far from the bind pose (the check is sensitive)");
        }
    }
});

gpuTest("SkinnedSurfaceAnchors.previousPoseIsPriorCurrent", async ({ device }) => {
    const scene = makeTubeScene(device, true);
    const rigidAnchors: SurfaceAnchor[] = [
        { instance: 1, triangle: 0, barycentrics: [0.3, 0.3] },
        { instance: 1, triangle: 1, barycentrics: [0.1, 0.6] },
    ];
    const anchors = [...tubeAnchors(), ...rigidAnchors];
    const graph = buildGraph(device, scene, { anchors });
    scene.animate(0.25);
    graph.execute(device.renderContext);
    const before = await readAnchors(graph);
    scene.animate(0.5);
    graph.execute(device.renderContext);
    const after = await readAnchors(graph);
    // Worst |previous - prior current| of skinned anchors, on triangles that one bone moves rigidly and in the blend region.
    const worst = { rigidBone: { normal: 0, tangent: 0 }, blend: { normal: 0, tangent: 0 } };
    after.forEach((record, index) => {
        const prior = before[index]!;
        const rigid = index >= anchors.length - rigidAnchors.length;
        const label = `${rigid ? "rigid" : "skinned"} anchor ${index}`;
        expectEq(sameBits(record.prevPositionW, prior.positionW), true, `${label}: previous position = prior current, bit for bit`);
        expectEq(sameBits(record.prevFaceNormalW, prior.faceNormalW), true, `${label}: previous face normal = prior current`);
        expectEq(record.prevFlags, prior.flags & 0xff, `${label}: previous frame flags = prior current`);
        expectEq(distance(record.positionW, record.prevPositionW) > 1e-3, true, `${label}: the surface moved`);
        if (rigid) {
            expectEq(sameBits(record.prevNormalW, prior.normalW), true, `${label}: previous normal = prior current`);
            expectEq(sameBits(record.prevTangentW, prior.tangentW), true, `${label}: previous tangent = prior current`);
            expectEq(hasFlag(record.flags, SurfaceFrameFlags.TangentFromVertex), true, `${label}: rigid meshes use the vertex tangent`);
            return;
        }
        const weights = tubeTriangleCorners(anchors[index]!.triangle).map((corner) => upperWeight(skinTubeVertex(corner, 0).position[0]));
        const region = weights.every((weight) => weight === weights[0] && (weight === 0 || weight === 1)) ? worst.rigidBone : worst.blend;
        region.normal = Math.max(region.normal, distance(record.prevNormalW, prior.normalW));
        region.tangent = Math.max(region.tangent, distance(record.prevTangentW, prior.tangentW));
    });
    log(
        `skinned |previous - prior current|: one-bone triangles normal ${worst.rigidBone.normal.toExponential(2)}, tangent ${worst.rigidBone.tangent.toExponential(2)}; ` +
            `blend region normal ${worst.blend.normal.toExponential(2)}, tangent ${worst.blend.tangent.toExponential(2)}`,
    );
    // The previous normal is the current one carried with the triangle. Where one bone moves the triangle rigidly that is
    // the skinned normal of the frame before (float16 normals); in the blend region linear-blend skinning turns the
    // vertex normals by the weighted bone rotation while the surface also turns with the weight gradient, so the two
    // differ by a few hundredths for this 15-degree step.
    expectEq(worst.rigidBone.normal <= 1e-3 && worst.rigidBone.tangent <= 1e-3, true, "one-bone triangles: previous frame = prior frame");
    expectEq(worst.blend.normal <= 5e-2 && worst.blend.tangent <= 5e-2, true, "blend region: within the stated skinning bound");
});

gpuTest("SkinnedSurfaceAnchors.staticMeshPosesAgreeBitwise", async ({ device }) => {
    const meshes = [
        quad(
            [
                [-1, -1, 0],
                [1, -1, 0],
                [1, 1, 0],
                [-1, 1, 0],
            ],
            [0, 0, 1],
            [1, 0, 0, 1],
            { transform: rotationY(0.4) },
        ),
    ];
    const scene = new Scene(device, meshes, kMaterials, [kLight]);
    placeCamera(scene, [0, 0, 4], [0, 0, 0]);
    const graph = buildGraph(device, scene, { anchors: [{ instance: 0, triangle: 1, barycentrics: [0.2, 0.7] }] });
    graph.execute(device.renderContext);
    const [record] = await readAnchors(graph);
    expectEq(hasFlag(record!.flags, SurfaceFrameFlags.TangentFromVertex), true, `a valid frame with the vertex tangent (${record!.flags})`);
    const current = [...record!.positionW, ...record!.normalW, ...record!.faceNormalW, ...record!.tangentW];
    const previous = [...record!.prevPositionW, ...record!.prevNormalW, ...record!.prevFaceNormalW, ...record!.prevTangentW];
    expectEq(sameBits(current, previous), true, "a static mesh gives the same frame at both poses, bit for bit");
    expectEq(record!.prevFlags, record!.flags & 0xff, "and the same frame flags");
});

function rotationY(angle: number): float4x4 {
    const matrix = float4x4.identity();
    matrix.set(0, 0, Math.cos(angle));
    matrix.set(0, 2, Math.sin(angle));
    matrix.set(2, 0, -Math.sin(angle));
    matrix.set(2, 2, Math.cos(angle));
    return matrix;
}

gpuTest("SkinnedSurfaceAnchors.flagsDegenerateAndOutOfRange", async ({ device }) => {
    const z: V3 = [0, 0, 1];
    const special: MeshDesc = {
        vertices: [
            // 0: two corners coincide.
            vertex([2, 0, 0], z, [0, 0]),
            vertex([2.5, 0, 0], z, [1, 0]),
            vertex([2.5, 0, 0], z, [1, 1]),
            // 1: a good triangle whose UVs coincide.
            vertex([3, 0, 0], z, [0.5, 0.5]),
            vertex([4, 0, 0], z, [0.5, 0.5]),
            vertex([3, 1, 0], z, [0.5, 0.5]),
            // 2: a sliver, twice the area 1e-7 of its longest squared edge.
            vertex([5, 0, 0], z, [0, 0]),
            vertex([6, 0, 0], z, [1, 0]),
            vertex([5.5, 1e-7, 0], z, [0.5, 1]),
            // 3: a point without normals.
            vertex([7, 0, 0], [0, 0, 0], [0, 0]),
            vertex([7, 0, 0], [0, 0, 0], [1, 0]),
            vertex([7, 0, 0], [0, 0, 0], [0, 1]),
        ],
        indices: new Uint32Array([0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11]),
        materialID: 0,
    };
    const meshes = [
        quad(
            [
                [-1, -1, 0],
                [1, -1, 0],
                [1, 1, 0],
                [-1, 1, 0],
            ],
            z,
        ),
        special,
    ];
    const scene = new Scene(device, meshes, kMaterials, [kLight]);
    placeCamera(scene, [3, 0, 8], [3, 0, 0]);
    const anchors: SurfaceAnchor[] = [
        { instance: 0, triangle: 0, barycentrics: [0.2, 0.3] },
        { instance: 1, triangle: 0, barycentrics: [0.2, 0.3] },
        { instance: 1, triangle: 1, barycentrics: [0.2, 0.3] },
        { instance: 1, triangle: 2, barycentrics: [0.2, 0.3] },
        { instance: 1, triangle: 3, barycentrics: [0.2, 0.3] },
        { instance: 2, triangle: 0, barycentrics: [0.2, 0.3] },
        { instance: 0, triangle: 2, barycentrics: [0.2, 0.3] },
        { instance: 0xffffffff, triangle: 0xffffffff, barycentrics: [0, 0] },
    ];
    const graph = buildGraph(device, scene, { anchors });
    graph.execute(device.renderContext);
    const records = await readAnchors(graph);
    const frameFlags = (record: SurfaceAnchorRecord) => record.flags & 0xff;

    const good = records[0]!;
    expectEq(
        frameFlags(good),
        SurfaceFrameFlags.Valid | SurfaceFrameFlags.TangentFromUv,
        "a regular triangle without vertex tangents: UV tangent",
    );
    expectEq(
        distance(good.tangentW, [1, 0, 0]) < 1e-6 && good.tangentW[3] === 1,
        true,
        `its tangent is +x, bitangent +y (${good.tangentW.join(", ")})`,
    );

    const collapsed = records[1]!;
    expectEq(
        frameFlags(collapsed),
        SurfaceFrameFlags.Valid | SurfaceFrameFlags.DegenerateTriangle,
        "coincident corners: degenerate, fallback tangent",
    );
    expectEq(distance(collapsed.positionW, [2.5 * 0.5 + 2 * 0.5, 0, 0]) < 1e-6, true, "its position is still interpolated");
    expectEq(
        sameBits(collapsed.faceNormalW, collapsed.normalW) && sameBits(collapsed.normalW, z),
        true,
        "its face normal is the shading normal",
    );
    expectEq(distance(collapsed.tangentW, orthonormalBasisTangent(z)) < 1e-6, true, "its tangent is the fixed basis of the normal");

    const flatUv = records[2]!;
    expectEq(
        frameFlags(flatUv),
        SurfaceFrameFlags.Valid | SurfaceFrameFlags.DegenerateUv,
        "coincident UVs: degenerate UV, fallback tangent",
    );
    expectEq(distance(flatUv.tangentW, orthonormalBasisTangent(z)) < 1e-6, true, "the fallback tangent is deterministic");

    const sliver = records[3]!;
    expectEq(hasFlag(sliver.flags, SurfaceFrameFlags.DegenerateTriangle), true, "a sliver below the area ratio is degenerate");

    const bare = records[4]!;
    expectEq(
        sameBits(bare.normalW, [0, 1, 0]) && sameBits(bare.faceNormalW, [0, 1, 0]),
        true,
        "no normal anywhere: the fallback normal +y",
    );
    expectEq(distance(bare.tangentW, [1, 0, 0]) < 1e-6, true, "with the basis tangent +x");

    for (const [index, label] of [
        [5, "instance past the end"],
        [6, "triangle past the end"],
        [7, "largest indices"],
    ] as const) {
        const record = records[index]!;
        const values = [
            ...record.positionW,
            ...record.normalW,
            ...record.tangentW,
            ...record.screen,
            ...record.texC,
            record.flags,
            record.prevFlags,
        ];
        expectEq(
            values.every((value) => value === 0),
            true,
            `${label}: an all-zero record without the Valid flag`,
        );
    }
});

gpuTest("SkinnedSurfaceAnchors.flagsOccludedAndOffscreen", async ({ device }) => {
    const z: V3 = [0, 0, 1];
    const meshes = [
        // 0: back wall at z = -1; 1: front panel covering its left half at z = 0.
        quad(
            [
                [-1, -1, -1],
                [1, -1, -1],
                [1, 1, -1],
                [-1, 1, -1],
            ],
            z,
        ),
        quad(
            [
                [-1.2, -1.2, 0],
                [0, -1.2, 0],
                [0, 1.2, 0],
                [-1.2, 1.2, 0],
            ],
            z,
        ),
        // 2: far to the side; 3: behind the camera.
        quad(
            [
                [20, -1, 0],
                [22, -1, 0],
                [22, 1, 0],
                [20, 1, 0],
            ],
            z,
        ),
        quad(
            [
                [-1, -1, 6],
                [1, -1, 6],
                [1, 1, 6],
                [-1, 1, 6],
            ],
            z,
        ),
    ];
    const scene = new Scene(device, meshes, kMaterials, [kLight]);
    placeCamera(scene, [0, 0, 4], [0, 0, 0]);
    const anchors: SurfaceAnchor[] = [
        // (-0.8, 0.4, -1): behind the front panel.
        { instance: 0, triangle: 1, barycentrics: [0.1, 0.6] },
        // (0.6, -0.6, -1): visible.
        { instance: 0, triangle: 0, barycentrics: [0.6, 0.2] },
        { instance: 1, triangle: 0, barycentrics: [0.3, 0.3] },
        { instance: 2, triangle: 0, barycentrics: [0.3, 0.3] },
        { instance: 3, triangle: 0, barycentrics: [0.3, 0.3] },
    ];
    const graph = buildGraph(device, scene, { anchors });
    graph.execute(device.renderContext);
    const records = await readAnchors(graph);
    const anchorFlags = (record: SurfaceAnchorRecord) => record.flags & ~0xff;
    expectEq(anchorFlags(records[0]!), SurfaceAnchorFlags.DepthTested | SurfaceAnchorFlags.Occluded, "behind the panel: occluded");
    expectEq(anchorFlags(records[1]!), SurfaceAnchorFlags.DepthTested, "visible part of the wall: not occluded");
    expectEq(anchorFlags(records[2]!), SurfaceAnchorFlags.DepthTested, "on the panel itself: not occluded");
    expectEq(anchorFlags(records[3]!), SurfaceAnchorFlags.Offscreen, "outside the frame: offscreen, not tested");
    expectEq(anchorFlags(records[4]!), SurfaceAnchorFlags.Offscreen, "behind the eye: offscreen, not tested");
    const occluded = records[0]!;
    log(`occluded anchor at view depth ${occluded.viewDepth.toFixed(4)}, scene surface ${occluded.sceneViewDepth.toFixed(4)}`);
    expectEq(Math.abs(occluded.sceneViewDepth - 4) < 1e-3, true, "the occluder's view depth is reconstructed from the depth buffer");
    let worstScreen = 0;
    for (const record of records.slice(0, 3)) {
        const expected = projectToPixel(scene, record.positionW);
        worstScreen = Math.max(worstScreen, Math.hypot(record.screen[0] - expected[0], record.screen[1] - expected[1]));
    }
    log(`screen positions within ${worstScreen.toExponential(2)} px of the CPU projection`);
    expectEq(worstScreen < 1e-2, true, "screen positions match the CPU projection");

    const withoutDepth = buildGraph(device, scene, { anchors }, { depth: false });
    withoutDepth.execute(device.renderContext);
    const untested = await readAnchors(withoutDepth);
    expectEq(anchorFlags(untested[0]!), 0, "without a depth input nothing is depth tested or occluded");
});

gpuTest("SkinnedSurfaceAnchors.perPixelFramesMatchGBuffer", async ({ device }) => {
    const scene = makeTubeScene(device, true);
    const graph = buildGraph(device, scene, { anchors: [] }, { perPixel: true });
    scene.animate(0.5);
    graph.execute(device.renderContext);
    const posW = await readTexture(device, graph, "G.posW");
    const normW = await readTexture(device, graph, "G.normW");
    const texC = await readTexture(device, graph, "G.texC");
    const tangentW = await readTexture(device, graph, "G.tangentW");
    const normal = await readTexture(device, graph, "A.surfaceNormal");
    const tangent = await readTexture(device, graph, "A.surfaceTangent");
    const frameTexC = await readTexture(device, graph, "A.surfaceTexC");
    let covered = 0;
    let vertexTangentPixels = 0;
    let worstNormal = 0;
    let worstTexC = 0;
    let worstTangent = 0;
    let background = 0;
    for (let pixel = 0; pixel < kSize * kSize; pixel++) {
        const at = (buffer: Float32Array, stride = 4) => Array.from(buffer.subarray(pixel * stride, pixel * stride + stride));
        if (posW[pixel * 4 + 3] === 0) {
            if ([...at(normal), ...at(tangent), ...at(frameTexC)].some((value) => value !== 0)) background++;
            continue;
        }
        covered++;
        worstNormal = Math.max(worstNormal, distance(at(normal), normalize(at(normW).slice(0, 3) as V3)));
        const uv = at(texC, 2);
        const frame = at(frameTexC);
        worstTexC = Math.max(worstTexC, Math.abs(frame[0]! - uv[0]!), Math.abs(frame[1]! - uv[1]!));
        if (hasFlag(frame[2]!, SurfaceFrameFlags.TangentFromVertex)) {
            vertexTangentPixels++;
            worstTangent = Math.max(worstTangent, distance(at(tangent), normalize(at(tangentW).slice(0, 3) as V3)));
            if (Math.sign(at(tangentW)[3]!) !== at(tangent)[3]) worstTangent = Infinity;
        }
    }
    log(
        `${covered} px: normal <= ${worstNormal.toExponential(2)}, uv <= ${worstTexC.toExponential(2)}; ${vertexTangentPixels} vertex-tangent px <= ${worstTangent.toExponential(2)}`,
    );
    expectEq(covered > 3000 && vertexTangentPixels > 500, true, "the tube and the rigid quad cover the frame");
    expectEq(worstNormal <= 1e-3, true, `per-pixel normals match G.normW (${worstNormal})`);
    expectEq(worstTexC <= 1e-4, true, `per-pixel UVs match G.texC (${worstTexC})`);
    expectEq(worstTangent <= 1e-3, true, `per-pixel vertex tangents match G.tangentW (${worstTangent})`);
    expectEq(background, 0, "background pixels are zero");
});

gpuTest("SkinnedSurfaceAnchors.freshGraphsRepeatBitwise", async ({ device }) => {
    const render = async () => {
        const scene = makeTubeScene(device, true);
        const graph = buildGraph(device, scene, { anchors: tubeAnchors() }, { perPixel: true });
        scene.animate(0.25);
        graph.execute(device.renderContext);
        scene.animate(0.4);
        graph.execute(device.renderContext);
        const anchors = await readAnchorBytes(graph);
        const tangent = await readTexture(device, graph, "A.surfaceTangent");
        return { anchors: new Float32Array(anchors.buffer, anchors.byteOffset, anchors.byteLength / 4), tangent };
    };
    const first = await render();
    const second = await render();
    expectEq(bitwiseEqual(first.anchors, second.anchors), true, "anchor records repeat bit for bit");
    expectEq(bitwiseEqual(first.tangent, second.tangent), true, "per-pixel frames repeat bit for bit");
});

gpuTest("SkinnedSurfaceAnchors.invalidUpdateKeepsState", async ({ device }) => {
    const scene = makeTubeScene(device);
    const graph = buildGraph(device, scene, { anchors: tubeAnchors().slice(0, 4), occlusionTolerance: 0.02 });
    scene.animate(0.5);
    graph.execute(device.renderContext);
    const before = await readAnchorBytes(graph);
    const pass = graph.getPass("A") as SkinnedSurfaceAnchors;
    const properties = JSON.stringify(pass.getProperties().toJSON());
    const invalid: Record<string, unknown>[] = [
        { occlusionTolerance: 0.5, anchors: [{ instance: 0, triangle: 0, barycentrics: [0.7, 0.6] }] },
        { occlusionTolerance: 0.5, anchors: [{ instance: 0, triangle: -1, barycentrics: [0.1, 0.1] }] },
        { occlusionTolerance: 0.5, anchors: [{ instance: 0, triangle: 0, barycentrics: [0.1, 0.1], weight: 1 }] },
        { occlusionTolerance: 0.5, anchors: { instance: 0 } },
        { anchors: [], occlusionTolerance: 2 },
        { anchors: [], occlusionTolerence: 0.5 },
    ];
    for (const update of invalid) {
        let message = "";
        try {
            pass.setProperties(new Properties(update as ConstructorParameters<typeof Properties>[0]));
        } catch (error) {
            message = (error as Error).message;
        }
        expectEq(message.startsWith("SkinnedSurfaceAnchors:"), true, `invalid update throws (${message})`);
        expectEq(JSON.stringify(pass.getProperties().toJSON()), properties, "the previous properties are kept");
    }
    graph.execute(device.renderContext);
    const after = await readAnchorBytes(graph);
    expectEq(
        bitwiseEqual(new Float32Array(before.buffer), new Float32Array(after.buffer)),
        true,
        "the output still follows the previous anchors",
    );
});
