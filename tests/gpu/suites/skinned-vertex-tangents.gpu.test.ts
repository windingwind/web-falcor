/**
 * Skinned and morphed vertex tangents (Scene.animate -> skinVertices / applyMorph) seen through GBufferRaster:
 *  - on a two-bone skinned tube bent at the elbow, G.tangentW matches the CPU-skinned tangents (blended with the bone
 *    matrices, re-orthonormalised against the skinned normal) interpolated over each triangle, where the bind-pose
 *    tangent the scene used to keep is far off on the bent half;
 *  - across triangle edges in the bent region the per-pixel tangent changes no more than inside the triangles;
 *  - a morph target with normal and tangent deltas turns the G-buffer tangent as the CPU expects;
 *  - fresh scenes and graphs repeat bit for bit.
 * The expectations are float64 math here, independent of the engine's CPU skinning code.
 */

import { LightType, RenderGraph, Scene, createPass, float2, float3, float4, float4x4, quatf, type Device } from "@web-falcor/falcor";
import type {
    AnimationChannel,
    MorphDesc,
    SceneNode,
    SkinDesc,
    WeightTrack,
} from "../../../packages/falcor/src/Scene/Animation/SceneAnimation.js";
import { gpuTest, expectEq } from "../harness/registry.js";
import { bitwiseEqual, log } from "./stylize-helpers.js";

type V2 = [number, number];
type V3 = [number, number, number];

const kSize = 256;
const kFovYDegrees = 45;
const kFrameHeightMm = 24;
const kRadiansPerDegree = Math.PI / 180;

// The tube of the SkinnedSurfaceAnchors suite: along x in [-1, 1], radius 0.3, u along x and v around.
const kTubeRings = 40;
const kTubeSegments = 48;
const kTubeRadius = 0.3;
// The upper bone takes over between x = -0.3 and x = +0.3 (smoothstep weights).
const kBlendStart = -0.3;
const kBlendEnd = 0.3;
// Elbow bend about z at t >= 1 (linear from t = 0); t = 1 is where linear and spherical interpolation agree exactly.
const kBendDegrees = 60;
const kPoseTime = 1;

// Vertex tangents are stored as float16 (relative error 2^-11 per component), then interpolated and normalised.
const kTangentTolerance = 3e-3;
// Pixels this close to the tube's silhouette (|normal . view| below it) are skipped: their texture coordinates come
// from a sample that grazes the surface, so the texC-derived triangle is unreliable there.
const kMinFacing = 0.2;
// The continuity check uses well-facing pixels only (|normal . view| at least this): at grazing angles neighbouring
// pixels lie far apart on the surface, and the folded inner side of the elbow faces away from the camera.
const kMinContinuityFacing = 0.5;
// Tangent change per unit of surface distance across a triangle edge, relative to the largest change inside the
// triangles: interpolated vertex tangents are continuous, so an edge pair changes at most at the rate of the two
// triangles it straddles; the factor leaves room for the normalisation and the per-pixel sampling.
const kEdgeRateFactor = 1.5;
// The bind-pose tangent misses the posed one by 2 sin(30 degrees) = 1 on the fully bent half; require a clear gap.
const kMinBindPoseError = 0.5;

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
    morph?: MorphDesc;
    nodeID?: number;
}

const kMaterials = [{ name: "Surface", basic: { baseColor: new float4(0.7, 0.7, 0.7, 1) } }];
const kLight = { type: LightType.Directional, dirW: new float3(0.3, -1, -0.4), intensity: new float3(2, 2, 2) };

function vertex(position: V3, normal: V3, texCoord: V2, tangent: [number, number, number, number]): Vertex {
    return {
        position: new float3(...position),
        normal: new float3(...normal),
        tangent: new float4(...tangent),
        texCrd: new float2(...texCoord),
    };
}

function dot(a: readonly number[], b: readonly number[]): number {
    return a[0]! * b[0]! + a[1]! * b[1]! + a[2]! * b[2]!;
}

function normalize(vector: V3): V3 {
    const length = Math.hypot(...vector);
    return [vector[0] / length, vector[1] / length, vector[2] / length];
}

function distance(a: readonly number[], b: readonly number[]): number {
    return Math.hypot(a[0]! - b[0]!, a[1]! - b[1]!, a[2]! - b[2]!);
}

/** `direction` minus its component along the unit `normal`, normalised (Gram-Schmidt). */
function orthonormalize(direction: V3, normal: V3): V3 {
    const along = dot(direction, normal);
    return normalize([direction[0] - along * normal[0], direction[1] - along * normal[1], direction[2] - along * normal[2]]);
}

function rotateZ(vector: V3, angle: number): V3 {
    const [c, s] = [Math.cos(angle), Math.sin(angle)];
    return [c * vector[0] - s * vector[1], s * vector[0] + c * vector[1], vector[2]];
}

/** Upper-bone weight of a tube vertex at x. */
function upperWeight(x: number): number {
    const t = Math.min(Math.max((x - kBlendStart) / (kBlendEnd - kBlendStart), 0), 1);
    return t * t * (3 - 2 * t);
}

/** Bind-pose tube vertex (ring i along x, segment j around); its tangent is +x (the direction of increasing u). */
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

function tubeIndex(ring: number, segment: number): number {
    return ring * (kTubeSegments + 1) + segment;
}

/** The two-bone skinned tube with +x vertex tangents (handedness +1). */
function makeTubeMesh(): MeshDesc {
    const vertices: Vertex[] = [];
    for (let ring = 0; ring <= kTubeRings; ring++) {
        for (let segment = 0; segment <= kTubeSegments; segment++) {
            const bind = tubeVertex(ring, segment);
            vertices.push(vertex(bind.position, bind.normal, bind.texCoord, [1, 0, 0, 1]));
        }
    }
    const indices: number[] = [];
    for (let ring = 0; ring < kTubeRings; ring++) {
        for (let segment = 0; segment < kTubeSegments; segment++) {
            const [a, b, c, d] = [
                tubeIndex(ring, segment),
                tubeIndex(ring + 1, segment),
                tubeIndex(ring + 1, segment + 1),
                tubeIndex(ring, segment + 1),
            ];
            indices.push(a, d, c, a, c, b);
        }
    }
    const boneIDs = new Uint32Array(vertices.length * 4);
    const weights = new Float32Array(vertices.length * 4);
    vertices.forEach((entry, index) => {
        const upper = upperWeight(entry.position.x);
        boneIDs[index * 4 + 1] = 1;
        weights[index * 4] = 1 - upper;
        weights[index * 4 + 1] = upper;
    });
    const skin: SkinDesc = { boneNodeIDs: [0, 1], inverseBind: [float4x4.identity(), float4x4.identity()], boneIDs, weights };
    return { vertices, indices: Uint32Array.from(indices), materialID: 0, skin };
}

function identityNode(parent: number): SceneNode {
    return { parent, t: new float3(0, 0, 0), r: new quatf(0, 0, 0, 1), s: new float3(1, 1, 1) };
}

/** Root (node 0, still) and elbow (node 1, bends about z by kBendDegrees from t = 0 to t = 1, then holds). */
function tubeNodesAndChannels(): { nodes: SceneNode[]; channels: AnimationChannel[] } {
    const half = 0.5 * kBendDegrees * kRadiansPerDegree;
    const bent = [0, 0, Math.sin(half), Math.cos(half)];
    const channels: AnimationChannel[] = [
        {
            nodeID: 1,
            path: "rotation",
            interp: "LINEAR",
            times: new Float32Array([0, 1, 2]),
            values: new Float32Array([0, 0, 0, 1, ...bent, ...bent]),
        },
    ];
    return { nodes: [identityNode(-1), identityNode(0)], channels };
}

function placeCamera(scene: Scene, position: V3, target: V3): void {
    scene.camera.setPosition(new float3(...position));
    scene.camera.setTarget(new float3(...target));
    scene.camera.setUpVector(new float3(0, 1, 0));
    scene.camera.setAspectRatio(1);
    scene.camera.setFrameHeight(kFrameHeightMm);
    scene.camera.setFocalLength((0.5 * kFrameHeightMm) / Math.tan(0.5 * kFovYDegrees * kRadiansPerDegree));
}

function makeTubeScene(device: Device): Scene {
    const { nodes, channels } = tubeNodesAndChannels();
    const scene = new Scene(device, [makeTubeMesh()], kMaterials, [kLight], undefined, [], nodes, channels);
    placeCamera(scene, [0, 0.3, 4.5], [0, 0.3, 0]);
    return scene;
}

/** Skinned normal and tangent of a tube vertex at the bend angle, in float64 (what skinVertices computes). */
function skinnedTubeFrame(ring: number, segment: number, angle: number): { normal: V3; tangent: V3 } {
    const bind = tubeVertex(ring, segment);
    const upper = upperWeight(bind.position[0]);
    const blend = (vector: V3): V3 => {
        const rotated = rotateZ(vector, angle);
        return [0, 1, 2].map((axis) => (1 - upper) * vector[axis]! + upper * rotated[axis]!) as V3;
    };
    const normal = normalize(blend(bind.normal));
    return { normal, tangent: orthonormalize(blend([1, 0, 0]), normal) };
}

/**
 * Triangle and barycentrics of a tube surface point from its texture coordinates (u along the rings, v around):
 * the parametrisation is affine over every triangle, so the barycentrics in uv equal the raster ones.
 */
function tubeTriangleAt(texCoord: V2): { triangle: number; corners: [V2, V2, V2]; weights: V3 } {
    const u = Math.min(Math.max(texCoord[0] * kTubeRings, 0), kTubeRings - 1e-6);
    const v = Math.min(Math.max(texCoord[1] * kTubeSegments, 0), kTubeSegments - 1e-6);
    const [ring, segment] = [Math.floor(u), Math.floor(v)];
    const [fu, fv] = [u - ring, v - segment];
    const quad = ring * kTubeSegments + segment;
    // Triangles (a, d, c) above the diagonal a-c (fv >= fu) and (a, c, b) below it, with a = (ring, segment).
    if (fv >= fu) {
        return {
            triangle: 2 * quad,
            corners: [
                [ring, segment],
                [ring, segment + 1],
                [ring + 1, segment + 1],
            ],
            weights: [1 - fv, fv - fu, fu],
        };
    }
    return {
        triangle: 2 * quad + 1,
        corners: [
            [ring, segment],
            [ring + 1, segment + 1],
            [ring + 1, segment],
        ],
        weights: [1 - fu, fv, fu - fv],
    };
}

/** Expected G-buffer tangent at a tube point: the corner tangents interpolated and normalised, as the raster does. */
function expectedTubeTangent(texCoord: V2, angle: number): { triangle: number; tangent: V3 } {
    const { triangle, corners, weights } = tubeTriangleAt(texCoord);
    const tangents = corners.map(([ring, segment]) => skinnedTubeFrame(ring, segment, angle).tangent);
    const interpolate = (axis: number): number => tangents.reduce((sum, tangent, corner) => sum + weights[corner]! * tangent[axis]!, 0);
    return { triangle, tangent: normalize([interpolate(0), interpolate(1), interpolate(2)]) };
}

let graphCount = 0;

/** GBufferRaster "G" with the outputs the tests read. */
function buildGraph(device: Device, scene: Scene): RenderGraph {
    const graph = new RenderGraph(device, `SkinnedVertexTangentsTest${++graphCount}`);
    graph.onResize(kSize, kSize);
    graph.addPass(createPass(device, "GBufferRaster", { samplePattern: "Center" }), "G");
    for (const output of ["G.posW", "G.normW", "G.tangentW", "G.texC"]) graph.markOutput(output);
    graph.setScene(scene);
    return graph;
}

async function readTexture(device: Device, graph: RenderGraph, name: string): Promise<Float32Array> {
    const raw = await device.renderContext.readTextureSubresource(graph.getOutput(name)!);
    return new Float32Array(raw.buffer, raw.byteOffset, raw.byteLength / 4).slice();
}

/** One pixel of the posed tube: G-buffer tangent and position, the CPU expectation and where on the tube it lies. */
interface TubePixel {
    tangent: V3;
    expected: V3;
    positionW: V3;
    facing: number;
    triangle: number;
    /** Continuous ring and segment coordinates (texture coordinates scaled by the tube resolution). */
    ring: number;
    segment: number;
    u: number;
}

/** Renders the tube at kPoseTime and pairs every well-facing tube pixel with its expected tangent. */
async function renderPosedTube(device: Device): Promise<(TubePixel | null)[]> {
    const scene = makeTubeScene(device);
    const graph = buildGraph(device, scene);
    scene.animate(kPoseTime);
    graph.execute(device.renderContext);
    const posW = await readTexture(device, graph, "G.posW");
    const normW = await readTexture(device, graph, "G.normW");
    const tangentW = await readTexture(device, graph, "G.tangentW");
    const texC = await readTexture(device, graph, "G.texC");
    const camera = scene.camera.getPosition();
    const angle = kBendDegrees * kRadiansPerDegree;
    const pixels: (TubePixel | null)[] = [];
    for (let pixel = 0; pixel < kSize * kSize; pixel++) {
        const at = pixel * 4;
        if (posW[at + 3] === 0) {
            pixels.push(null);
            continue;
        }
        const positionW: V3 = [posW[at]!, posW[at + 1]!, posW[at + 2]!];
        const toCamera = normalize([camera.x - positionW[0], camera.y - positionW[1], camera.z - positionW[2]]);
        const facing = Math.abs(dot(toCamera, [normW[at]!, normW[at + 1]!, normW[at + 2]!]));
        if (facing < kMinFacing) {
            pixels.push(null);
            continue;
        }
        const texCoord: V2 = [texC[pixel * 2]!, texC[pixel * 2 + 1]!];
        const { triangle, tangent } = expectedTubeTangent(texCoord, angle);
        pixels.push({
            tangent: [tangentW[at]!, tangentW[at + 1]!, tangentW[at + 2]!],
            expected: tangent,
            positionW,
            facing,
            triangle,
            ring: texCoord[0] * kTubeRings,
            segment: texCoord[1] * kTubeSegments,
            u: texCoord[0],
        });
    }
    return pixels;
}

/** Bind u range of the blend region (kBlendStart <= x <= kBlendEnd), where the skinned tangent turns. */
const kBlendStartU = (kBlendStart + 1) / 2;
const kBlendEndU = (kBlendEnd + 1) / 2;

/** A tube pixel the continuity check uses: well facing and inside the blend region. */
function inBentRegion(pixel: TubePixel | null | undefined): pixel is TubePixel {
    return !!pixel && pixel.facing >= kMinContinuityFacing && pixel.u >= kBlendStartU && pixel.u <= kBlendEndU;
}

/** True when two pixels lie on the same or neighbouring tube cells (not on two sheets that overlap on screen). */
function onNeighbouringCells(a: TubePixel, b: TubePixel): boolean {
    return Math.abs(Math.floor(a.ring) - Math.floor(b.ring)) <= 1 && Math.abs(Math.floor(a.segment) - Math.floor(b.segment)) <= 1;
}

gpuTest("SkinnedVertexTangents.gBufferTangentFollowsSkinning", async ({ device }) => {
    const pixels = await renderPosedTube(device);
    let count = 0;
    let worst = 0;
    let bentCount = 0;
    let bindPoseError = Infinity;
    for (const pixel of pixels) {
        if (!pixel) continue;
        count++;
        worst = Math.max(worst, distance(pixel.tangent, pixel.expected));
        // Contrast: on the fully bent half (x >= kBlendEnd) the bind-pose tangent +x (the pre-fix output) is far off.
        if (pixel.u >= (kBlendEnd + 1) / 2) {
            bentCount++;
            bindPoseError = Math.min(bindPoseError, distance([1, 0, 0], pixel.expected));
        }
    }
    log(
        `${count} tube pixels (${bentCount} on the bent half): |G.tangentW - CPU skinned| <= ${worst.toExponential(2)}; bind-pose tangent error >= ${bindPoseError.toFixed(3)}`,
    );
    expectEq(count > 0.05 * kSize * kSize, true, `the tube covers the image (${count} px)`);
    expectEq(bentCount > 0.01 * kSize * kSize, true, `the bent half is visible (${bentCount} px)`);
    expectEq(worst <= kTangentTolerance, true, `G-buffer tangents match the CPU-skinned tangents (${worst})`);
    expectEq(
        bindPoseError >= kMinBindPoseError,
        true,
        `the bind-pose tangent is far from the posed one (${bindPoseError}): the check is sensitive`,
    );
});

gpuTest("SkinnedVertexTangents.continuousAcrossTriangleEdges", async ({ device }) => {
    const pixels = await renderPosedTube(device);
    let insideRate = 0;
    let edgeRate = 0;
    let edgePairs = 0;
    for (let y = 0; y < kSize; y++) {
        for (let x = 0; x < kSize; x++) {
            const pixel = pixels[y * kSize + x];
            if (!inBentRegion(pixel)) continue;
            const neighbours = [x + 1 < kSize ? pixels[y * kSize + x + 1] : null, y + 1 < kSize ? pixels[(y + 1) * kSize + x] : null];
            for (const neighbour of neighbours) {
                if (!inBentRegion(neighbour) || !onNeighbouringCells(pixel, neighbour)) continue;
                const rate = distance(pixel.tangent, neighbour.tangent) / distance(pixel.positionW, neighbour.positionW);
                if (neighbour.triangle === pixel.triangle) insideRate = Math.max(insideRate, rate);
                else {
                    edgeRate = Math.max(edgeRate, rate);
                    edgePairs++;
                }
            }
        }
    }
    log(
        `bent region: tangent change per unit length inside triangles <= ${insideRate.toFixed(3)}, across ${edgePairs} edge pairs <= ${edgeRate.toFixed(3)}`,
    );
    expectEq(edgePairs > 100, true, `enough pixel pairs straddle triangle edges (${edgePairs})`);
    expectEq(insideRate > 0, true, "the tangent turns inside the bent region");
    expectEq(edgeRate <= kEdgeRateFactor * insideRate, true, `no tangent jump at triangle edges (${edgeRate} vs ${insideRate})`);
});

/** A camera-facing unit quad at z = 0 (normal +z, tangent +x), morphed by one target on node 0. */
function makeMorphScene(device: Device, normalDelta: V3, tangentDelta: V3): Scene {
    const corners: V3[] = [
        [-0.5, -0.5, 0],
        [0.5, -0.5, 0],
        [0.5, 0.5, 0],
        [-0.5, 0.5, 0],
    ];
    const uvs: V2[] = [
        [0, 0],
        [1, 0],
        [1, 1],
        [0, 1],
    ];
    const repeat = (delta: V3) => new Float32Array(Array.from({ length: 4 }, () => delta).flat());
    const morph: MorphDesc = {
        nodeID: 0,
        baseWeights: [0],
        targets: [{ position: new Float32Array(12), normal: repeat(normalDelta), tangent: repeat(tangentDelta) }],
    };
    const mesh: MeshDesc = {
        vertices: corners.map((corner, index) => vertex(corner, [0, 0, 1], uvs[index]!, [1, 0, 0, 1])),
        indices: new Uint32Array([0, 1, 2, 0, 2, 3]),
        materialID: 0,
        morph,
        nodeID: 0,
    };
    const track: WeightTrack = {
        nodeID: 0,
        numTargets: 1,
        interp: "LINEAR",
        times: new Float32Array([0, 1, 2]),
        values: new Float32Array([0, 1, 1]),
    };
    const scene = new Scene(device, [mesh], kMaterials, [kLight], undefined, [], [identityNode(-1)], [], undefined, [track]);
    placeCamera(scene, [0, 0, 3], [0, 0, 0]);
    return scene;
}

gpuTest("SkinnedVertexTangents.morphTargetTurnsTangent", async ({ device }) => {
    const normalDelta: V3 = [0, 0.5, 0];
    const tangentDelta: V3 = [0, 1, 0];
    const scene = makeMorphScene(device, normalDelta, tangentDelta);
    const graph = buildGraph(device, scene);
    // Weight 0 at t = 0 (bind tangent), weight 1 at t = 1 (normal and tangent deltas added, then orthonormalised); the
    // track holds until t = 2 so that t = 1 lies inside the looped clip.
    const normal = normalize([0, 0.5, 1]);
    const expectations: [number, V3][] = [
        [0, [1, 0, 0]],
        [1, orthonormalize([1, 1, 0], normal)],
    ];
    for (const [time, expected] of expectations) {
        scene.animate(time);
        graph.execute(device.renderContext);
        const posW = await readTexture(device, graph, "G.posW");
        const tangentW = await readTexture(device, graph, "G.tangentW");
        let count = 0;
        let worst = 0;
        for (let pixel = 0; pixel < kSize * kSize; pixel++) {
            if (posW[pixel * 4 + 3] === 0) continue;
            count++;
            worst = Math.max(worst, distance(Array.from(tangentW.subarray(pixel * 4, pixel * 4 + 3)), expected));
        }
        log(`t=${time}: ${count} quad pixels, |G.tangentW - expected| <= ${worst.toExponential(2)}`);
        expectEq(count > 0.1 * kSize * kSize, true, `t=${time}: the quad covers the image (${count} px)`);
        expectEq(worst <= kTangentTolerance, true, `t=${time}: the morphed tangent matches (${worst})`);
    }
});

gpuTest("SkinnedVertexTangents.freshScenesRepeatBitwise", async ({ device }) => {
    const render = async (): Promise<Float32Array> => {
        const scene = makeTubeScene(device);
        const graph = buildGraph(device, scene);
        scene.animate(kPoseTime);
        graph.execute(device.renderContext);
        return readTexture(device, graph, "G.tangentW");
    };
    const first = await render();
    const second = await render();
    expectEq(bitwiseEqual(first, second), true, "G.tangentW of two fresh scenes and graphs is bitwise equal");
});
