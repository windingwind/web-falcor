/**
 * FaceSdfShadow: the face shadow follows the head-space threshold map, the light angle in the head frame and the head pose.
 *
 * Fixture: an ellipsoid head "A" on an animated node (yaw keyframes) in front of a backdrop, plus a static second
 * ellipsoid "B" that is a second face in one test and an unbound object elsewhere. CharacterStyleMask supplies the style
 * input, GBufferRaster posW, texC and the diffuse albedo used as colour. Expectations are computed on the CPU from the
 * readbacks with the exported mirror (FaceShadowMap.ts) and the scene's node poses:
 *  - face pixels carry the CPU map value, light threshold and coverage, and dst = color * tint; other pixels are bitwise
 *    copies of the colour (non-face objects, backdrop, background);
 *  - the shadow grows pixel by pixel as the light turns from the front to behind;
 *  - light from the other side gives the mirrored shadow, compared on the GPU outputs in head-planar coordinates;
 *  - turning the head with the light keeps the head-planar shadow (points paired by head-planar position), turning only
 *    the head changes it;
 *  - the first frame without a pose and strength 0 leave the colour untouched; the scene key light path agrees;
 *  - a map provided as a texture, a second head with its own map, and the texture-coordinate mapping;
 *  - fresh graphs repeat bit for bit; an invalid update is rejected as a whole.
 */

import {
    LightType,
    Properties,
    RenderGraph,
    ResourceBindFlags,
    ResourceFormat,
    Scene,
    createPass,
    float2,
    float3,
    float4,
    quatf,
    type Device,
    type PropertyValue,
    type float4x4,
} from "@web-falcor/falcor";
import {
    CharacterPart,
    faceShadowCoverage,
    faceShadowThreshold,
    generateFaceShadowMap,
    headFrameProjection,
    projectToFace,
    sampleFaceShadowMap,
    worldDirectionToLocal,
    type CharacterHeadBinding,
    type FaceSdfShadow,
    type FaceShadowMap,
} from "@web-falcor/render-passes";
import type { AnimationChannel, SceneNode } from "../../../packages/falcor/src/Scene/Animation/SceneAnimation.js";
import { gpuTest, expectEq } from "../harness/registry.js";
import { bitwiseEqual, log, read } from "./stylize-helpers.js";

const kSize = 160;
const kPixelCount = kSize * kSize;
// Head A: an ellipsoid about the size of an anime head, centred on its node; head B sits to the right.
const kHeadRadii: [number, number, number] = [0.09, 0.115, 0.09];
const kHeadBOffset: [number, number, number] = [0.23, 0, 0];
const kHeadNode = 1;
const kHeadBNode = 2;
// Animation keys of head A (seconds -> yaw in degrees about +Y).
const kYawKeys: readonly [number, number][] = [
    [0, 0],
    [1, 40],
    [2, -40],
    [3, 0],
];
const kRestTime = 0;
const kTurnedTime = 1;
const kTurnedYawDegrees = 40;
const kFaceSize = 0.24;
const kMaterialNames = ["Backdrop", "Face_A_SKIN", "Face_B_SKIN"];
const kHeadA: CharacterHeadBinding = { node: kHeadNode, origin: [0, 0, 0], forward: [0, 0, 1], up: [0, 1, 0], faceShadowMap: "" };
const kHeadB: CharacterHeadBinding = { node: kHeadBNode, origin: [0, 0, 0], forward: [0, 0, 1], up: [0, 1, 0], faceShadowMap: "" };
const kBindings = {
    materials: [{ material: "Face_A_SKIN", part: "Face", head: 0 }],
    heads: [{ node: kHeadNode, origin: [0, 0, 0], forward: [0, 0, 1], up: [0, 1, 0] }],
};
const kBaseProperties = { bindings: kBindings, faceSize: kFaceSize, light: "Explicit", softness: 0.02 };
// The scene's directional light shines from the upper left front (dirW points away from the light).
const kSceneLightDirW: [number, number, number] = [0.8, -0.3, -0.5];

const kEdges: [string, string][] = [
    ["G.vbuffer", "M.vbuffer"],
    ["M.style", "F.style"],
    ["G.posW", "F.posW"],
    ["G.diffuseOpacity", "F.color"],
    ["G.texC", "F.texC"],
];
const kOutputs = ["F.dst", "F.faceShadow", "G.diffuseOpacity", "G.posW", "G.texC", "M.style"];

/** Readbacks of one frame. texC is RG32Float (two floats per pixel); the others are RGBA32Float. */
interface Frame {
    readonly dst: Float32Array;
    readonly faceShadow: Float32Array;
    readonly color: Float32Array;
    readonly posW: Float32Array;
    readonly texC: Float32Array;
    readonly style: Float32Array;
}

/** A UV sphere scaled to `radii`, centred at `center` in its node's space. */
function ellipsoid(nodeID: number, materialID: number, radii: readonly number[], center: readonly number[]) {
    const rings = 24;
    const segments = 48;
    const vertices = [];
    for (let ring = 0; ring <= rings; ring++) {
        const polar = (Math.PI * ring) / rings;
        for (let segment = 0; segment <= segments; segment++) {
            // u = 0.5 faces forward (+Z) and grows towards +X, the character's left, as the map's u does.
            const azimuth = (2 * Math.PI * segment) / segments - Math.PI;
            const unit = [Math.sin(polar) * Math.sin(azimuth), Math.cos(polar), Math.sin(polar) * Math.cos(azimuth)];
            const normal = [unit[0]! / radii[0]!, unit[1]! / radii[1]!, unit[2]! / radii[2]!];
            const length = Math.hypot(normal[0]!, normal[1]!, normal[2]!);
            vertices.push({
                position: new float3(
                    center[0]! + radii[0]! * unit[0]!,
                    center[1]! + radii[1]! * unit[1]!,
                    center[2]! + radii[2]! * unit[2]!,
                ),
                normal: new float3(normal[0]! / length, normal[1]! / length, normal[2]! / length),
                tangent: new float4(Math.cos(azimuth), 0, -Math.sin(azimuth), 1),
                // v = 0 at the crown, as image rows run downwards.
                texCrd: new float2(segment / segments, ring / rings),
            });
        }
    }
    const indices: number[] = [];
    for (let ring = 0; ring < rings; ring++) {
        for (let segment = 0; segment < segments; segment++) {
            const a = ring * (segments + 1) + segment;
            const b = a + segments + 1;
            indices.push(a, b, a + 1, a + 1, b, b + 1);
        }
    }
    return { nodeID, materialID, vertices, indices: new Uint32Array(indices) };
}

/** A backdrop quad behind the heads, smaller than the view so background pixels remain. */
function backdrop() {
    const corners: [number, number][] = [
        [-0.3, -0.3],
        [0.3, -0.3],
        [0.3, 0.3],
        [-0.3, 0.3],
    ];
    return {
        materialID: 0,
        vertices: corners.map(([x, y], index) => ({
            position: new float3(x, y, -0.3),
            normal: new float3(0, 0, 1),
            tangent: new float4(1, 0, 0, 1),
            texCrd: new float2(index === 1 || index === 2 ? 1 : 0, index >= 2 ? 1 : 0),
        })),
        indices: new Uint32Array([0, 1, 2, 0, 2, 3]),
    };
}

function yawQuaternion(degrees: number): number[] {
    const half = (degrees * Math.PI) / 360;
    return [0, Math.sin(half), 0, Math.cos(half)];
}

/** Root node 0, animated head A (node 1) and static head B (node 2), backdrop, one directional light. */
function makeHeadScene(device: Device): Scene {
    const identity = () => new quatf(0, 0, 0, 1);
    const nodes: SceneNode[] = [
        { parent: -1, t: new float3(0, 0, 0), r: identity(), s: new float3(1, 1, 1) },
        { parent: 0, t: new float3(0, 0, 0), r: identity(), s: new float3(1, 1, 1) },
        { parent: 0, t: new float3(...kHeadBOffset), r: identity(), s: new float3(1, 1, 1) },
    ];
    const channels: AnimationChannel[] = [
        {
            nodeID: kHeadNode,
            path: "rotation",
            interp: "LINEAR",
            times: new Float32Array(kYawKeys.map(([time]) => time)),
            values: new Float32Array(kYawKeys.flatMap(([, yaw]) => yawQuaternion(yaw))),
        },
    ];
    const albedo = [new float4(0.5, 0.55, 0.6, 1), new float4(0.95, 0.8, 0.7, 1), new float4(0.9, 0.75, 0.65, 1)];
    const scene = new Scene(
        device,
        [backdrop(), ellipsoid(kHeadNode, 1, kHeadRadii, [0, 0, 0]), ellipsoid(kHeadBNode, 2, kHeadRadii, [0, 0, 0])],
        albedo.map((baseColor) => ({ basic: { baseColor } })),
        [{ type: LightType.Directional, dirW: new float3(...kSceneLightDirW), intensity: new float3(3, 3, 3) }],
        undefined,
        [],
        nodes,
        channels,
    );
    scene.materials.forEach((material, index) => (material.name = kMaterialNames[index]));
    scene.camera.setPosition(new float3(0, 0, 0.55));
    scene.camera.setTarget(new float3(0, 0, 0));
    scene.camera.setUpVector(new float3(0, 1, 0));
    scene.camera.setAspectRatio(1);
    return scene;
}

let graphCount = 0;

/** G + CharacterStyleMask + FaceSdfShadow; not executed. */
function buildFaceGraph(device: Device, scene: Scene, faceProperties: Record<string, PropertyValue> = kBaseProperties): RenderGraph {
    const graph = new RenderGraph(device, `FaceSdfShadowTest${++graphCount}`);
    graph.onResize(kSize, kSize);
    graph.addPass(createPass(device, "GBufferRaster", { samplePattern: "Center" }), "G");
    graph.addPass(createPass(device, "CharacterStyleMask", { bindings: faceProperties["bindings"] ?? kBindings }), "M");
    graph.addPass(createPass(device, "FaceSdfShadow", faceProperties), "F");
    for (const [from, to] of kEdges) graph.addEdge(from, to);
    for (const output of kOutputs) graph.markOutput(output);
    graph.setScene(scene);
    return graph;
}

async function readFrame(device: Device, graph: RenderGraph): Promise<Frame> {
    const [dst, faceShadow, color, posW, texC, style] = await (async () => {
        const result: Float32Array[] = [];
        for (const output of kOutputs) result.push(await read(device, graph.getOutput(output)!));
        return result;
    })();
    return { dst: dst!, faceShadow: faceShadow!, color: color!, posW: posW!, texC: texC!, style: style! };
}

/** Animates the scene to `time`, applies `properties` to the face pass, executes and reads the frame. */
async function renderAt(
    device: Device,
    scene: Scene,
    graph: RenderGraph,
    time: number,
    properties: Record<string, PropertyValue> = {},
): Promise<Frame> {
    scene.animate(time);
    (graph.getPass("F") as FaceSdfShadow).setProperties(new Properties(properties));
    graph.execute(device.renderContext);
    return readFrame(device, graph);
}

function headWorld(scene: Scene, node: number): float4x4 {
    const pose = scene.getAnimationNodePose(node);
    if (!pose) throw new Error(`no pose for node ${node}`);
    return pose.world;
}

/** A world direction towards the light at `azimuthDegrees` from the head's forward, turned towards the character's left (+X). */
function lightAt(azimuthDegrees: number, elevationDegrees = 0, headYawDegrees = 0): [number, number, number] {
    const azimuth = ((azimuthDegrees + headYawDegrees) * Math.PI) / 180;
    const elevation = (elevationDegrees * Math.PI) / 180;
    return [Math.sin(azimuth) * Math.cos(elevation), Math.sin(elevation), Math.cos(azimuth) * Math.cos(elevation)];
}

/** Head index of a face pixel from the style readback (b = head + 1), or -1. */
function faceHead(frame: Frame, pixel: number): number {
    const base = pixel * 4;
    if (frame.style[base + 3] === 0 || Math.round(frame.style[base]!) !== CharacterPart.Face) return -1;
    if (frame.posW[base + 3] === 0) return -1;
    return Math.round(frame.style[base + 2]!) - 1;
}

/** CPU expectation of one head: projection, light threshold and mirroring for the frame's pose and light. */
interface HeadExpectation {
    readonly binding: CharacterHeadBinding;
    readonly map: FaceShadowMap;
    readonly world: float4x4;
    readonly threshold: number;
    readonly mirrored: boolean;
}

function expectHead(
    scene: Scene,
    binding: CharacterHeadBinding,
    map: FaceShadowMap,
    lightWorld: readonly number[],
    fadeStart = 60,
): HeadExpectation {
    const world = headWorld(scene, binding.node);
    const projection = headFrameProjection(binding, world, kFaceSize);
    const light = faceShadowThreshold(worldDirectionToLocal(world, lightWorld), projection.axes, fadeStart);
    return { binding, map, world, threshold: light.threshold, mirrored: light.mirrored };
}

/** Head-planar map coordinates of a pixel (before mirroring). */
function headPlanarUv(expectation: HeadExpectation, frame: Frame, pixel: number): [number, number] {
    const projection = headFrameProjection(expectation.binding, expectation.world, kFaceSize);
    return projectToFace(projection, [frame.posW[pixel * 4]!, frame.posW[pixel * 4 + 1]!, frame.posW[pixel * 4 + 2]!]);
}

interface Comparison {
    faces: number;
    shadowed: number;
    lit: number;
    worstMap: number;
    worstCoverage: number;
    worstTint: number;
    classificationMismatches: number;
    passThroughMismatches: number;
}

/**
 * Compares a frame with the CPU expectation: map value, threshold, coverage and tint on face pixels; bitwise colour
 * copies with an empty mask everywhere else. `uvOf` gives a face pixel's map coordinates before mirroring.
 */
function compareWithCpu(
    frame: Frame,
    heads: readonly HeadExpectation[],
    settings: { softness: number; strength: number; shadowColor: readonly number[] },
    uvOf: (head: HeadExpectation, pixel: number) => [number, number],
): Comparison {
    const result: Comparison = {
        faces: 0,
        shadowed: 0,
        lit: 0,
        worstMap: 0,
        worstCoverage: 0,
        worstTint: 0,
        classificationMismatches: 0,
        passThroughMismatches: 0,
    };
    const dstBits = new Uint32Array(frame.dst.buffer);
    const colorBits = new Uint32Array(frame.color.buffer);
    for (let pixel = 0; pixel < kPixelCount; pixel++) {
        const base = pixel * 4;
        const headIndex = faceHead(frame, pixel);
        const head = headIndex >= 0 ? heads[headIndex] : undefined;
        if (!head) {
            const copied = [0, 1, 2, 3].every((channel) => dstBits[base + channel] === colorBits[base + channel]);
            const emptyMask = [0, 1, 2, 3].every((channel) => frame.faceShadow[base + channel] === 0);
            if (!copied || !emptyMask) result.passThroughMismatches++;
            continue;
        }
        result.faces++;
        const [u, v] = uvOf(head, pixel);
        const mapValue = sampleFaceShadowMap(head.map, head.mirrored ? 1 - u : u, v);
        const coverage = faceShadowCoverage(mapValue, head.threshold, settings.softness);
        const gpuCoverage = frame.faceShadow[base]!;
        result.worstMap = Math.max(result.worstMap, Math.abs(frame.faceShadow[base + 1]! - mapValue));
        result.worstMap = Math.max(result.worstMap, Math.abs(frame.faceShadow[base + 2]! - head.threshold));
        result.worstCoverage = Math.max(result.worstCoverage, Math.abs(gpuCoverage - coverage));
        // Pixels whose map value sits within float32 noise of the threshold may fall either way.
        if (gpuCoverage > 0.5 !== coverage > 0.5 && Math.abs(mapValue - head.threshold) > 1e-4) result.classificationMismatches++;
        if (coverage > 0.5) result.shadowed++;
        else result.lit++;
        const weight = settings.strength * gpuCoverage;
        for (let channel = 0; channel < 3; channel++) {
            const expected = frame.color[base + channel]! * (1 + (settings.shadowColor[channel]! - 1) * weight);
            result.worstTint = Math.max(result.worstTint, Math.abs(frame.dst[base + channel]! - expected));
        }
        if (frame.dst[base + 3] !== frame.color[base + 3]) result.worstTint = Infinity;
    }
    return result;
}

function headPlanarOf(frame: Frame) {
    return (head: HeadExpectation, pixel: number): [number, number] => headPlanarUv(head, frame, pixel);
}

function expectFaithful(comparison: Comparison, what: string): void {
    log(`${what}: ${JSON.stringify(comparison)}`);
    expectEq(comparison.faces > 800, true, `${what}: the face covers enough pixels`);
    expectEq(comparison.worstMap < 1e-4, true, `${what}: map value and threshold match the CPU`);
    expectEq(comparison.worstCoverage < 2e-3, true, `${what}: coverage matches the CPU`);
    expectEq(comparison.classificationMismatches, 0, `${what}: lit/shadow classification matches the CPU`);
    expectEq(comparison.worstTint < 1e-5, true, `${what}: dst = color * tint`);
    expectEq(comparison.passThroughMismatches, 0, `${what}: every other pixel is a bitwise copy with an empty mask`);
}

const kDefaultTint = { softness: 0.02, strength: 1, shadowColor: [0.75, 0.6, 0.6] };

// Head-planar pairing cells. The mirror test renders the same view twice, so fine cells of 1/200 (1.2 mm on the face)
// find partners; a turned head samples the face at other points, so its pairs use cells of 1/60 (4 mm).
const kMirrorPairCells = 200;
const kTurnPairCells = 60;

/**
 * Pairs the face pixels of two frames by head-planar position (frame B's point (u, v) with frame A's point in the same
 * cell, or in the cell of (1 - u, v) when `mirror`; cells of 1/`cells`) and counts pairs whose lit/shadow classification
 * differs. Paired points are up to one cell apart, so points within a cell of the boundary may differ.
 */
function pairedMismatch(
    a: Frame,
    headA: HeadExpectation,
    b: Frame,
    headB: HeadExpectation,
    mirror: boolean,
    cells: number,
): { pairs: number; share: number } {
    const cellOf = (u: number, v: number): number => Math.floor(v * cells) * cells + Math.floor(u * cells);
    const shadowedA = new Map<number, boolean>();
    for (let pixel = 0; pixel < kPixelCount; pixel++) {
        if (faceHead(a, pixel) !== 0) continue;
        const [u, v] = headPlanarUv(headA, a, pixel);
        shadowedA.set(cellOf(u, v), a.faceShadow[pixel * 4]! > 0.5);
    }
    let pairs = 0;
    let mismatches = 0;
    for (let pixel = 0; pixel < kPixelCount; pixel++) {
        if (faceHead(b, pixel) !== 0) continue;
        const [u, v] = headPlanarUv(headB, b, pixel);
        const partner = shadowedA.get(cellOf(mirror ? 1 - u : u, v));
        if (partner === undefined) continue;
        pairs++;
        if (b.faceShadow[pixel * 4]! > 0.5 !== partner) mismatches++;
    }
    return { pairs, share: mismatches / Math.max(pairs, 1) };
}

const kProceduralMap = generateFaceShadowMap();

gpuTest("FaceSdfShadow.matchesCpuClassification", async ({ device }) => {
    const scene = makeHeadScene(device);
    const graph = buildFaceGraph(device, scene);
    // Head turned by 40 deg; the light 70 deg from its forward and 15 deg up: a partial shadow across the face.
    const light = lightAt(70, 15, kTurnedYawDegrees);
    const frame = await renderAt(device, scene, graph, kTurnedTime, { lightDirection: light });
    const head = expectHead(scene, kHeadA, kProceduralMap, light);
    const comparison = compareWithCpu(frame, [head], kDefaultTint, headPlanarOf(frame));
    expectFaithful(comparison, "turned head");
    expectEq(comparison.shadowed > 100 && comparison.lit > 100, true, "the face is partly lit and partly shadowed");
});

// Steps (of 15 deg) between which the boundary crosses the visible face: 30 and 150 deg.
const kSweepFirstStep = 2;
const kSweepLastStep = 10;

gpuTest("FaceSdfShadow.boundarySweepsMonotonically", async ({ device }) => {
    const scene = makeHeadScene(device);
    const graph = buildFaceGraph(device, scene);
    let previous: Frame | null = null;
    const shares: number[] = [];
    let decreases = 0;
    for (let azimuth = 0; azimuth <= 180; azimuth += 15) {
        const frame = await renderAt(device, scene, graph, kRestTime, { lightDirection: lightAt(azimuth) });
        let faces = 0;
        let shadow = 0;
        for (let pixel = 0; pixel < kPixelCount; pixel++) {
            if (faceHead(frame, pixel) !== 0) continue;
            faces++;
            shadow += frame.faceShadow[pixel * 4]!;
            if (previous && frame.faceShadow[pixel * 4]! < previous.faceShadow[pixel * 4]!) decreases++;
        }
        shares.push(shadow / faces);
        previous = frame;
    }
    log(`shadow share per 15 deg of azimuth: ${shares.map((share) => share.toFixed(3)).join(" ")}`);
    expectEq(decreases, 0, "no face pixel gets lighter as the light turns towards the back");
    expectEq(
        shares.every((share, index) => index === 0 || share >= shares[index - 1]!),
        true,
        "the shadow share never shrinks",
    );
    // The visible face spans map values of about 0.14 to 0.86, i.e. light angles of about 25 to 155 deg.
    const sweeping = shares.slice(kSweepFirstStep, kSweepLastStep + 1);
    expectEq(
        sweeping.every((share, index) => index === 0 || share > sweeping[index - 1]!),
        true,
        "the shadow grows at every step from 30 to 150 deg",
    );
    expectEq(shares[0]! === 0 && shares[shares.length - 1]! === 1, true, "front light: no shadow; light from behind: all shadow");
});

gpuTest("FaceSdfShadow.mirroredLightMirrorsShadow", async ({ device }) => {
    const scene = makeHeadScene(device);
    const graph = buildFaceGraph(device, scene);
    const fromLeft = await renderAt(device, scene, graph, kRestTime, { lightDirection: lightAt(65, 10) });
    const fromRight = await renderAt(device, scene, graph, kRestTime, { lightDirection: lightAt(-65, 10) });
    const leftHead = expectHead(scene, kHeadA, kProceduralMap, lightAt(65, 10));
    const rightHead = expectHead(scene, kHeadA, kProceduralMap, lightAt(-65, 10));
    expectEq(rightHead.mirrored && !leftHead.mirrored, true, "light from the character's right mirrors the map");
    expectFaithful(compareWithCpu(fromRight, [rightHead], kDefaultTint, headPlanarOf(fromRight)), "light from the right");

    // GPU against GPU: a face point at (u, v) under the right light matches the point at (1 - u, v) under the left light.
    const mirrored = pairedMismatch(fromLeft, leftHead, fromRight, rightHead, true, kMirrorPairCells);
    log(`mirror pairs ${mirrored.pairs}, classification mismatch share ${mirrored.share}`);
    expectEq(mirrored.pairs > 300, true, "enough mirrored point pairs");
    // Paired points are up to one cell apart, so only points at the boundary may differ.
    expectEq(mirrored.share < 0.02, true, "the shadow under the mirrored light is the mirrored shadow");
});

gpuTest("FaceSdfShadow.shadowFollowsHead", async ({ device }) => {
    const scene = makeHeadScene(device);
    const graph = buildFaceGraph(device, scene);
    const restLight = lightAt(60, 10);
    const turnedLight = lightAt(60, 10, kTurnedYawDegrees);
    const rest = await renderAt(device, scene, graph, kRestTime, { lightDirection: restLight });
    const restHead = expectHead(scene, kHeadA, kProceduralMap, restLight);
    const together = await renderAt(device, scene, graph, kTurnedTime, { lightDirection: turnedLight });
    const togetherHead = expectHead(scene, kHeadA, kProceduralMap, turnedLight);
    expectFaithful(compareWithCpu(together, [togetherHead], kDefaultTint, headPlanarOf(together)), "head and light turned");
    const headOnly = await renderAt(device, scene, graph, kTurnedTime, { lightDirection: restLight });
    const headOnlyHead = expectHead(scene, kHeadA, kProceduralMap, restLight);

    const same = pairedMismatch(rest, restHead, together, togetherHead, false, kTurnPairCells);
    const changed = pairedMismatch(rest, restHead, headOnly, headOnlyHead, false, kTurnPairCells);
    log(`head-planar mismatch: head with light ${JSON.stringify(same)}, head only ${JSON.stringify(changed)}`);
    expectEq(Math.abs(togetherHead.threshold - restHead.threshold) < 1e-6, true, "turning head and light together keeps the threshold");
    // A 1/60 cell is about 2 % of the visible face width, which bounds the share of pairs straddling the boundary.
    expectEq(same.pairs > 300 && same.share < 0.05, true, "the head-planar shadow follows the head");
    expectEq(changed.share > 0.1, true, "turning only the head changes the head-planar shadow");
});

gpuTest("FaceSdfShadow.firstFrameStrengthZeroAndSceneLight", async ({ device }) => {
    const scene = makeHeadScene(device);
    const graph = buildFaceGraph(device, scene, { ...kBaseProperties, light: "SceneKeyLight" });
    const pass = graph.getPass("F") as FaceSdfShadow;
    expectEq(scene.getAnimationNodePose(kHeadNode), null, "setScene enabled tracking but nothing animated yet");
    graph.execute(device.renderContext);
    const first = await readFrame(device, graph);
    expectEq(JSON.stringify(pass.unposedHeads), "[0]", "the head without a pose is reported");
    expectEq(bitwiseEqual(first.dst, first.color), true, "first frame without a pose: dst is the colour");
    expectEq(
        first.faceShadow.every((value) => value === 0),
        true,
        "first frame without a pose: empty mask",
    );

    const keyLight = [-kSceneLightDirW[0], -kSceneLightDirW[1], -kSceneLightDirW[2]];
    const posed = await renderAt(device, scene, graph, kRestTime);
    expectEq(pass.unposedHeads.length, 0, "the animated frame has a pose");
    const comparison = compareWithCpu(posed, [expectHead(scene, kHeadA, kProceduralMap, keyLight)], kDefaultTint, headPlanarOf(posed));
    expectFaithful(comparison, "scene key light");
    expectEq(comparison.shadowed > 100, true, "the key light shadows part of the face");

    const zero = await renderAt(device, scene, graph, kRestTime, { strength: 0 });
    expectEq(bitwiseEqual(zero.dst, zero.color), true, "strength 0: dst is the colour bit for bit");
    expectEq(bitwiseEqual(zero.faceShadow, posed.faceShadow), true, "strength 0 keeps the coverage mask");
});

gpuTest("FaceSdfShadow.providedMapSecondHeadAndTextureCoordinates", async ({ device }) => {
    const scene = makeHeadScene(device);
    // Head B gets its own map: a diagonal ramp, unlike the procedural sweep.
    const mapPath = "test/face-b-threshold";
    const resolution = 32;
    const data = new Float32Array(resolution * resolution);
    for (let row = 0; row < resolution; row++) {
        for (let column = 0; column < resolution; column++)
            data[row * resolution + column] = 0.05 + 0.45 * (column / 31) + 0.45 * (row / 31);
    }
    const providedMap: FaceShadowMap = { width: resolution, height: resolution, data };
    const texture = device.createTexture2D(resolution, resolution, ResourceFormat.R32Float, 1, 1, data, ResourceBindFlags.ShaderResource);
    const bindings: PropertyValue = {
        materials: [
            { material: "Face_A_SKIN", part: "Face", head: 0 },
            { material: "Face_B_SKIN", part: "Face", head: 1 },
        ],
        heads: [
            { node: kHeadNode, origin: [0, 0, 0], forward: [0, 0, 1], up: [0, 1, 0], faceShadowMap: "" },
            { node: kHeadBNode, origin: [0, 0, 0], forward: [0, 0, 1], up: [0, 1, 0], faceShadowMap: mapPath },
        ],
    };
    const graph = buildFaceGraph(device, scene, { ...kBaseProperties, bindings: { heads: [] } });
    graph.getPass("M")!.setProperties(new Properties({ bindings }));
    const pass = graph.getPass("F") as FaceSdfShadow;
    let message = "";
    try {
        pass.setProperties(new Properties({ bindings }));
        scene.animate(kRestTime);
        graph.execute(device.renderContext);
    } catch (error) {
        message = (error as Error).message;
    }
    expectEq(/face shadow map 'test\/face-b-threshold' is not loaded/.test(message), true, `a missing map is reported (${message})`);
    pass.setFaceShadowMapTexture(mapPath, texture);

    const light = lightAt(-80, 5);
    const planar = await renderAt(device, scene, graph, kRestTime, { lightDirection: light });
    const heads = [expectHead(scene, kHeadA, kProceduralMap, light), expectHead(scene, kHeadB, providedMap, light)];
    const planarComparison = compareWithCpu(planar, heads, kDefaultTint, headPlanarOf(planar));
    expectFaithful(planarComparison, "two heads, procedural and provided maps");

    const uv = await renderAt(device, scene, graph, kRestTime, { faceMapping: "TextureCoordinates" });
    const textureCoordinatesOf = (_head: HeadExpectation, pixel: number): [number, number] => [
        uv.texC[pixel * 2]!,
        uv.texC[pixel * 2 + 1]!,
    ];
    expectFaithful(compareWithCpu(uv, heads, kDefaultTint, textureCoordinatesOf), "texture-coordinate mapping");
    expectEq(bitwiseEqual(uv.faceShadow, planar.faceShadow), false, "the mapping changes the shadow");
});

gpuTest("FaceSdfShadow.freshGraphsRepeatAndInvalidRejected", async ({ device }) => {
    const light = lightAt(50, 20, kTurnedYawDegrees);
    const render = async () => {
        const scene = makeHeadScene(device);
        const graph = buildFaceGraph(device, scene, { ...kBaseProperties, lightDirection: light });
        return { graph, scene, frame: await renderAt(device, scene, graph, kTurnedTime) };
    };
    const first = await render();
    const second = await render();
    expectEq(bitwiseEqual(first.frame.dst, second.frame.dst), true, "fresh graphs repeat dst bit for bit");
    expectEq(bitwiseEqual(first.frame.faceShadow, second.frame.faceShadow), true, "fresh graphs repeat the mask bit for bit");

    const pass = second.graph.getPass("F") as FaceSdfShadow;
    const before = JSON.stringify(pass.getProperties().toJSON());
    const invalid: Record<string, PropertyValue>[] = [
        { strength: 0.3, softness: -0.1 },
        { strength: 0.3, faceMapping: "Cylindrical" },
        { strength: 0.3, shadowColor: [0.5, 0.5] },
        { strength: 0.3, lightDirection: [0, 0, 0] },
        { strength: 0.3, bindings: { heads: [{ node: 1, up: [0, 0, 1] }] } },
        { strength: 0.3, colour: [1, 0, 0] },
    ];
    let rejected = 0;
    for (const update of invalid) {
        try {
            pass.setProperties(new Properties(update));
        } catch {
            rejected++;
        }
    }
    expectEq(rejected, invalid.length, "every invalid update throws");
    expectEq(JSON.stringify(pass.getProperties().toJSON()), before, "the previous properties are kept");
    const after = await renderAt(device, second.scene, second.graph, kTurnedTime);
    expectEq(bitwiseEqual(after.dst, first.frame.dst), true, "the output is unchanged after the rejected updates");
});
