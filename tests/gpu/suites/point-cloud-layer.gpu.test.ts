/**
 * PointCloudLayer on synthetic quad scenes, checked against CPU expectations:
 *  - the evaluated points are the CPU sampling (count, order, IDs) at the CPU-evaluated positions, and every point lies
 *    on its (transformed) quad;
 *  - a near quad drawn first hides a far quad drawn after it (depth test, not draw order); the depth output is the view
 *    depth and the ID output the ID of the visible point, whose albedo is the colour;
 *  - splats are exactly `pixelSize` pixels wide (squares, and discs by a CPU pixel count), and World splats have the
 *    width of a fronto-parallel square of `worldSize` at the point's depth;
 *  - the same seed repeats bit for bit on fresh graphs, another seed moves the points;
 *  - an explicit time renders the same cold and after other times, and the drift is the CPU formula;
 *  - density 0 gives the empty layer, invalid updates are rejected atomically;
 *  - the Shaded colour equals DeferredLighting (material BSDF, no shadows, no env light) at the same pixels.
 */

import {
    LightType,
    Properties,
    RenderGraph,
    Scene,
    TextureManager,
    createPass,
    float2,
    float3,
    float4,
    float4x4,
    normalize3,
    type Device,
} from "@web-falcor/falcor";
import {
    anchorWorldPosition,
    kNoPointDepth,
    kPointRecordStride,
    pointDrift,
    samplePointAnchors,
    splatPixelSize,
    PointSizeMode,
    type PointCloudLayer,
} from "@web-falcor/render-passes";
import "@web-falcor/render-passes";
import { buildGltfMaterials } from "../../../packages/falcor/src/Scene/Importer/GltfMaterialTextures.js";
import { gpuTest, expectEq } from "../harness/registry.js";
import { bitwiseEqual, log } from "./stylize-helpers.js";

type V3 = [number, number, number];

const kSize = 128;
// Film-back height used to set the vertical FOV through the focal length.
const kFrameHeightMm = 24;
const kFovYDegrees = 45;
const kRadiansPerDegree = Math.PI / 180;
// Positions are evaluated in float32 from float32 matrices; 1e-5 is a few ulps at the scene scale (|p| < 10).
const kPositionTolerance = 1e-5;
// Floats per PointRecord (position, id, colour, flags).
const kRecordFloats = kPointRecordStride / 4;
// Material albedos; base colours are stored as half floats, hence the 1e-3 colour tolerance.
const kAlbedo: V3[] = [
    [0.8, 0.3, 0.2],
    [0.2, 0.5, 0.9],
];
const kColorTolerance = 1e-3;

/** A flat mesh: `corners` (counter-clockwise seen from the side it faces) joined by `indices`. */
function flatMesh(corners: readonly V3[], indices: readonly number[], materialID: number, transform?: float4x4) {
    const edge1 = corners[1]!.map((value, axis) => value - corners[0]![axis]!);
    const edge2 = corners[2]!.map((value, axis) => value - corners[0]![axis]!);
    const normal = normalize3(
        new float3(
            edge1[1]! * edge2[2]! - edge1[2]! * edge2[1]!,
            edge1[2]! * edge2[0]! - edge1[0]! * edge2[2]!,
            edge1[0]! * edge2[1]! - edge1[1]! * edge2[0]!,
        ),
    );
    return {
        vertices: corners.map((corner) => ({
            position: new float3(...corner),
            normal,
            tangent: new float4(1, 0, 0, 1),
            texCrd: new float2(0, 0),
        })),
        indices: Uint32Array.from(indices),
        materialID,
        ...(transform ? { transform } : {}),
    };
}

type TestMesh = ReturnType<typeof flatMesh>;

/** A quad with corners c0..c3 as two triangles. */
function quadMesh(corners: readonly [V3, V3, V3, V3], materialID: number, transform?: float4x4): TestMesh {
    return flatMesh(corners, [0, 1, 2, 0, 2, 3], materialID, transform);
}

/** Square of half-size `half` centred on (centreX, 0, z), facing +z. */
function square(centreX: number, half: number, z: number, materialID: number): TestMesh {
    return quadMesh(
        [
            [centreX - half, -half, z],
            [centreX + half, -half, z],
            [centreX + half, half, z],
            [centreX - half, half, z],
        ],
        materialID,
    );
}

function makeScene(device: Device, meshes: TestMesh[], eye: V3, lightDirection: V3 = [0.3, -0.4, -1]): Scene {
    const materials = kAlbedo.map((albedo) => ({
        basic: { baseColor: new float4(albedo[0], albedo[1], albedo[2], 1), specular: new float4(0, 0.6, 0, 0) },
    }));
    const light = { type: LightType.Directional, dirW: new float3(...lightDirection), intensity: new float3(2, 2, 2) };
    const scene = new Scene(device, meshes, materials, [light]);
    scene.camera.setPosition(new float3(...eye));
    scene.camera.setTarget(new float3(eye[0], eye[1], 0));
    scene.camera.setUpVector(new float3(0, 1, 0));
    scene.camera.setAspectRatio(1);
    scene.camera.setFrameHeight(kFrameHeightMm);
    scene.camera.setFocalLength((0.5 * kFrameHeightMm) / Math.tan(0.5 * kFovYDegrees * kRadiansPerDegree));
    return scene;
}

/** A graph holding one PointCloudLayer "P", with its outputs marked. */
interface LayerGraph {
    readonly graph: RenderGraph;
    readonly pass: PointCloudLayer;
}

let graphCount = 0;

function buildGraph(device: Device, scene: Scene, properties: Record<string, unknown>): LayerGraph {
    const graph = new RenderGraph(device, `PointCloudLayerTest${++graphCount}`);
    graph.onResize(kSize, kSize);
    const pass = createPass(device, "PointCloudLayer", properties) as PointCloudLayer;
    graph.addPass(pass, "P");
    for (const output of ["P.color", "P.depth", "P.pointId"]) graph.markOutput(output);
    graph.setScene(scene);
    return { graph, pass };
}

/** The three outputs and the point records of one frame. */
interface Frame {
    readonly color: Float32Array;
    readonly depth: Float32Array;
    readonly pointId: Uint32Array;
    /** PointRecord floats (kRecordFloats per point); ids and flags are reinterpreted through recordWords. */
    readonly records: Float32Array;
    readonly recordWords: Uint32Array;
}

async function readTexture(device: Device, graph: RenderGraph, name: string): Promise<ArrayBuffer> {
    const raw = await device.renderContext.readTextureSubresource(graph.getOutput(name)!);
    return raw.slice().buffer;
}

async function readFrame(device: Device, layer: LayerGraph): Promise<Frame> {
    const color = new Float32Array(await readTexture(device, layer.graph, "P.color"));
    const depth = new Float32Array(await readTexture(device, layer.graph, "P.depth"));
    const pointId = new Uint32Array(await readTexture(device, layer.graph, "P.pointId"));
    const points = layer.pass.points;
    const bytes = points ? (await points.getBlob()).slice().buffer : new ArrayBuffer(0);
    return { color, depth, pointId, records: new Float32Array(bytes), recordWords: new Uint32Array(bytes) };
}

async function renderFrame(device: Device, scene: Scene, properties: Record<string, unknown>): Promise<Frame> {
    const layer = buildGraph(device, scene, properties);
    layer.graph.execute(device.renderContext);
    return readFrame(device, layer);
}

function recordPosition(frame: Frame, point: number): V3 {
    const base = point * kRecordFloats;
    return [frame.records[base]!, frame.records[base + 1]!, frame.records[base + 2]!];
}

function recordCount(frame: Frame): number {
    return frame.records.length / kRecordFloats;
}

function viewDepth(scene: Scene, point: V3): number {
    const eye = scene.camera.getPosition();
    const target = scene.camera.getTarget();
    const forward = [target.x - eye.x, target.y - eye.y, target.z - eye.z];
    const length = Math.hypot(forward[0]!, forward[1]!, forward[2]!);
    return ((point[0] - eye.x) * forward[0]! + (point[1] - eye.y) * forward[1]! + (point[2] - eye.z) * forward[2]!) / length;
}

/** Pixel position (x right, y down, pixel centres at +0.5) of a world point. */
function projectToPixel(scene: Scene, point: V3): [number, number] {
    const viewProj = scene.camera.getViewProjMatrix();
    const row = (r: number) =>
        viewProj.get(r, 0) * point[0] + viewProj.get(r, 1) * point[1] + viewProj.get(r, 2) * point[2] + viewProj.get(r, 3);
    const w = row(3);
    return [(0.5 * (row(0) / w) + 0.5) * kSize, (0.5 - 0.5 * (row(1) / w)) * kSize];
}

function distance3(a: V3, b: V3): number {
    return Math.hypot(a[0] - b[0], a[1] - b[1], a[2] - b[2]);
}

function maxDifference3(a: V3, b: V3): number {
    return Math.max(Math.abs(a[0] - b[0]), Math.abs(a[1] - b[1]), Math.abs(a[2] - b[2]));
}

/** Row-major rotation about y by `degrees` followed by a translation. */
function rotationYTranslation(degrees: number, translation: V3): float4x4 {
    const angle = degrees * kRadiansPerDegree;
    return float4x4.fromRows([
        [Math.cos(angle), 0, Math.sin(angle), translation[0]],
        [0, 1, 0, translation[1]],
        [-Math.sin(angle), 0, Math.cos(angle), translation[2]],
        [0, 0, 0, 1],
    ]);
}

function transformPoint(matrix: float4x4, point: V3): V3 {
    return [0, 1, 2].map(
        (row) => matrix.get(row, 0) * point[0] + matrix.get(row, 1) * point[1] + matrix.get(row, 2) * point[2] + matrix.get(row, 3),
    ) as V3;
}

// The two quads of surfaceScene do not overlap on screen: the square spans x in [-1.5, -0.2], the tilted quad about
// [0.4, 1.3], both inside the +-1.66 half-width the camera sees at depth 4.
const kSquareCentreX = -0.85;
const kSquareHalf = 0.65;
const kTilted = rotationYTranslation(30, [0.85, -0.1, -0.4]);
const kTiltedCorners: [V3, V3, V3, V3] = [
    [-0.5, -0.5, 0],
    [0.5, -0.5, 0],
    [0.5, 0.5, 0],
    [-0.5, 0.5, 0],
];

/** A camera-facing square plus a rotated, translated one (build transform). */
function surfaceScene(device: Device): Scene {
    return makeScene(device, [square(kSquareCentreX, kSquareHalf, 0, 0), quadMesh(kTiltedCorners, 1, kTilted)], [0, 0, 4]);
}

gpuTest("PointCloudLayer.pointsMatchCpuSampling", async ({ device }) => {
    const scene = surfaceScene(device);
    const properties = { density: 300, seed: 21 };
    const layer = buildGraph(device, scene, properties);
    layer.graph.execute(device.renderContext);
    const frame = await readFrame(device, layer);

    const meshes = scene.getTriangleMeshSources();
    const expected = samplePointAnchors(meshes, { density: 300, maxPoints: layer.pass.settings.maxPoints, seed: 21 });
    log(`points per instance: ${expected.instanceCounts.join(", ")} (areas ${expected.instanceAreas.map((a) => a.toFixed(3)).join(", ")})`);
    expectEq(expected.anchors.length > 500, true, "the scene gets a few hundred points per instance");
    expectEq(recordCount(frame), expected.anchors.length, "point count = CPU sampling");
    expectEq(JSON.stringify(layer.pass.sampling!.anchors) === JSON.stringify(expected.anchors), true, "anchors = CPU sampling");

    let worstPosition = 0;
    let wrongIds = 0;
    let hidden = 0;
    expected.anchors.forEach((anchor, point) => {
        worstPosition = Math.max(worstPosition, distance3(recordPosition(frame, point), anchorWorldPosition(meshes, anchor)));
        if (frame.recordWords[point * kRecordFloats + 3] !== point + 1) wrongIds++;
        if (frame.recordWords[point * kRecordFloats + 7] !== 1) hidden++;
    });
    log(`largest GPU - CPU position difference: ${worstPosition.toExponential(2)}`);
    expectEq(worstPosition < kPositionTolerance, true, "GPU positions = CPU-evaluated anchors");
    expectEq(wrongIds, 0, "point ID = index + 1");
    expectEq(hidden, 0, "opaque materials: every point is visible");
});

gpuTest("PointCloudLayer.pointsLieOnSurface", async ({ device }) => {
    const scene = surfaceScene(device);
    const frame = await renderFrame(device, scene, { density: 2000, seed: 3 });
    // World corners of the tilted quad (instance 1); instance 0 is the square at z = 0 (the tilted quad never reaches it).
    const corners = kTiltedCorners.map((corner) => transformPoint(kTilted, corner));
    const origin = corners[0]!;
    const edgeU = corners[1]!.map((value, axis) => value - origin[axis]!) as V3;
    const edgeV = corners[3]!.map((value, axis) => value - origin[axis]!) as V3;
    const normal: V3 = [
        edgeU[1] * edgeV[2] - edgeU[2] * edgeV[1],
        edgeU[2] * edgeV[0] - edgeU[0] * edgeV[2],
        edgeU[0] * edgeV[1] - edgeU[1] * edgeV[0],
    ];
    const dot = (a: V3, b: V3) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
    const normalLength = Math.hypot(...normal);

    let offSurface = 0;
    let outside = 0;
    let worstDistance = 0;
    for (let point = 0; point < recordCount(frame); point++) {
        const position = recordPosition(frame, point);
        if (Math.abs(position[2]) < kPositionTolerance) {
            worstDistance = Math.max(worstDistance, Math.abs(position[2]));
            const offsetX = Math.abs(position[0] - kSquareCentreX);
            if (offsetX > kSquareHalf + kPositionTolerance || Math.abs(position[1]) > kSquareHalf + kPositionTolerance) outside++;
            continue;
        }
        const relative = position.map((value, axis) => value - origin[axis]!) as V3;
        const distance = Math.abs(dot(relative, normal)) / normalLength;
        worstDistance = Math.max(worstDistance, distance);
        if (distance > kPositionTolerance) {
            offSurface++;
            continue;
        }
        // Rectangle coordinates along the two (orthogonal) edges must be in [0, 1].
        const u = dot(relative, edgeU) / dot(edgeU, edgeU);
        const v = dot(relative, edgeV) / dot(edgeV, edgeV);
        if (u < -kPositionTolerance || u > 1 + kPositionTolerance || v < -kPositionTolerance || v > 1 + kPositionTolerance) outside++;
    }
    log(`${recordCount(frame)} points, largest distance to their plane ${worstDistance.toExponential(2)}`);
    expectEq(recordCount(frame) > 3000, true, "dense sampling");
    expectEq(offSurface, 0, "every point lies on one of the quads");
    expectEq(outside, 0, "every point lies inside its quad");
});

gpuTest("PointCloudLayer.depthTestAgainstOccluder", async ({ device }) => {
    // Instance 0 = near square (z = 0, view depth 5), drawn first; instance 1 = far square (z = -3, view depth 8). The
    // painter's order would put the far points on top; the depth test must keep the near ones.
    const eye: V3 = [0, 0, 5];
    const scene = makeScene(device, [square(0, 1, 0, 0), square(0, 4, -3, 1)], eye);
    // 3-pixel splats at these densities leave a pixel uncovered with probability below exp(-20).
    const layer = buildGraph(device, scene, { density: 5000, pixelSize: 3, maxPoints: 2_000_000, seed: 8 });
    layer.graph.execute(device.renderContext);
    const frame = await readFrame(device, layer);
    const nearCount = layer.pass.sampling!.instanceCounts[0]!;
    log(`near points ${nearCount}, far points ${layer.pass.sampling!.instanceCounts[1]}`);

    // Projected extent of the near square: |x|, |y| <= 1 at view depth 5.
    const [minimumX, minimumY] = projectToPixel(scene, [-1, 1, 0]);
    const [maximumX, maximumY] = projectToPixel(scene, [1, -1, 0]);
    const margin = 3;
    let interior = 0;
    let wrongInterior = 0;
    let exterior = 0;
    let wrongExterior = 0;
    let depthMismatch = 0;
    let colorMismatch = 0;
    for (let y = 0; y < kSize; y++) {
        for (let x = 0; x < kSize; x++) {
            const pixel = y * kSize + x;
            const id = frame.pointId[pixel]!;
            if (id === 0) {
                wrongExterior++;
                continue;
            }
            const point = id - 1;
            const isNear = point < nearCount;
            const [px, py] = [x + 0.5, y + 0.5];
            const insideNear = px > minimumX + margin && px < maximumX - margin && py > minimumY + margin && py < maximumY - margin;
            const outsideNear = px < minimumX - margin || px > maximumX + margin || py < minimumY - margin || py > maximumY + margin;
            if (insideNear) {
                interior++;
                if (!isNear) wrongInterior++;
            } else if (outsideNear) {
                exterior++;
                if (isNear) wrongExterior++;
            }
            if (Math.abs(frame.depth[pixel]! - viewDepth(scene, recordPosition(frame, point))) > kPositionTolerance) depthMismatch++;
            const shown: V3 = [frame.color[pixel * 4]!, frame.color[pixel * 4 + 1]!, frame.color[pixel * 4 + 2]!];
            if (maxDifference3(shown, kAlbedo[isNear ? 0 : 1]!) > kColorTolerance || frame.color[pixel * 4 + 3] !== 1) colorMismatch++;
        }
    }
    log(`interior ${interior} px, exterior ${exterior} px`);
    expectEq(interior > 2000 && exterior > 5000, true, "both regions are large");
    expectEq(wrongInterior, 0, "only near points inside the near square's projection");
    expectEq(wrongExterior, 0, "far points everywhere else (no gaps, no near points)");
    expectEq(depthMismatch, 0, "depth = view depth of the visible point");
    expectEq(colorMismatch, 0, "colour = albedo of the visible point's material, alpha 1");
});

/** A tiny triangle that gets exactly one point at density 2^19 (area 2^-19, so density x area = 1). */
function singlePointScene(device: Device, eye: V3): Scene {
    const side = 2 ** -9;
    const triangle = flatMesh(
        [
            [0, 0, 0],
            [side, 0, 0],
            [0, side, 0],
        ],
        [0, 1, 2],
        0,
    );
    return makeScene(device, [triangle], eye);
}
const kSinglePointDensity = 2 ** 19;

/** Covered pixels of the frame and their bounding box. */
function coverage(frame: Frame): { count: number; width: number; height: number; centre: [number, number] } {
    let count = 0;
    let [minX, minY, maxX, maxY] = [kSize, kSize, -1, -1];
    for (let pixel = 0; pixel < kSize * kSize; pixel++) {
        if (frame.pointId[pixel] === 0) continue;
        count++;
        const [x, y] = [pixel % kSize, Math.floor(pixel / kSize)];
        [minX, minY, maxX, maxY] = [Math.min(minX, x), Math.min(minY, y), Math.max(maxX, x), Math.max(maxY, y)];
    }
    return { count, width: maxX - minX + 1, height: maxY - minY + 1, centre: [(minX + maxX + 1) / 2, (minY + maxY + 1) / 2] };
}

/** Pixel centres i + 0.5 inside [centre - width / 2, centre + width / 2) along one axis. */
function coveredSpan(centre: number, width: number): number {
    return Math.ceil(centre + width / 2 - 0.5) - Math.ceil(centre - width / 2 - 0.5);
}

gpuTest("PointCloudLayer.splatSizeInPixels", async ({ device }) => {
    const scene = singlePointScene(device, [0.3, 0.2, 4]);
    for (const pixelSize of [1, 4, 7]) {
        const frame = await renderFrame(device, scene, { density: kSinglePointDensity, pixelSize, shape: "Square" });
        expectEq(recordCount(frame), 1, "exactly one point");
        const covered = coverage(frame);
        const [cx, cy] = projectToPixel(scene, recordPosition(frame, 0));
        log(
            `square ${pixelSize} px: ${covered.width} x ${covered.height} (${covered.count} px) around (${cx.toFixed(2)}, ${cy.toFixed(2)})`,
        );
        expectEq(covered.width === pixelSize && covered.height === pixelSize, true, "square is pixelSize wide and high");
        expectEq(covered.count, pixelSize * pixelSize, "square is filled");
        expectEq(Math.abs(covered.centre[0] - cx) <= 0.5 && Math.abs(covered.centre[1] - cy) <= 0.5, true, "centred on the point");
    }

    // A 9-pixel disc covers the pixel centres within 4.5 pixels of the projected point.
    const discSize = 9;
    const frame = await renderFrame(device, scene, { density: kSinglePointDensity, pixelSize: discSize, shape: "Disc" });
    const [cx, cy] = projectToPixel(scene, recordPosition(frame, 0));
    let expected = 0;
    for (let y = 0; y < kSize; y++) {
        for (let x = 0; x < kSize; x++) if (Math.hypot(x + 0.5 - cx, y + 0.5 - cy) <= discSize / 2) expected++;
    }
    const covered = coverage(frame);
    log(`disc ${discSize} px: ${covered.count} px covered, CPU count ${expected}`);
    // Pixel centres within ~1e-3 px of the circle may go either way (interpolated corner coordinates).
    expectEq(Math.abs(covered.count - expected) <= 2, true, "disc covers the CPU pixel count");
    expectEq(covered.width <= discSize && covered.height <= discSize, true, "disc stays inside its square");
});

gpuTest("PointCloudLayer.worldSizeAtKnownDepth", async ({ device }) => {
    const worldSize = 0.3;
    for (const eyeDistance of [4, 8]) {
        const scene = singlePointScene(device, [0.1, -0.15, eyeDistance]);
        const layer = buildGraph(device, scene, { density: kSinglePointDensity, sizeMode: "World", worldSize, shape: "Square" });
        layer.graph.execute(device.renderContext);
        const frame = await readFrame(device, layer);
        expectEq(recordCount(frame), 1, "exactly one point");
        const position = recordPosition(frame, 0);
        const depth = viewDepth(scene, position);
        const widthPixels = splatPixelSize(layer.pass.settings, { fovY: scene.camera.getFovY(), viewportHeight: kSize }, depth);
        // Cross-check the formula: worldSize / (depth * 2 tan(fovY / 2) / H).
        const direct = worldSize / ((depth * 2 * Math.tan(0.5 * kFovYDegrees * kRadiansPerDegree)) / kSize);
        expectEq(Math.abs(widthPixels - direct) < 1e-6 * direct, true, "splat width formula");
        const [cx, cy] = projectToPixel(scene, position);
        const covered = coverage(frame);
        const expectedWidth = coveredSpan(cx, widthPixels);
        const expectedHeight = coveredSpan(cy, widthPixels);
        log(
            `depth ${depth.toFixed(4)}: ${widthPixels.toFixed(3)} px expected, ${covered.width} x ${covered.height} covered (CPU ${expectedWidth} x ${expectedHeight})`,
        );
        expectEq(covered.width, expectedWidth, "World splat width = projected worldSize");
        expectEq(covered.height, expectedHeight, "World splat height = projected worldSize");
        expectEq(covered.count, expectedWidth * expectedHeight, "World splat is filled");
        expectEq(layer.pass.settings.sizeMode, PointSizeMode.World, "World mode");
    }
});

gpuTest("PointCloudLayer.seededDeterminism", async ({ device }) => {
    const scene = surfaceScene(device);
    const properties = { density: 800, seed: 99, pixelSize: 2, shape: "Disc", fragmentation: 0.02, fragmentShare: 0.5, time: 0.4 };
    const first = await renderFrame(device, scene, properties);
    const second = await renderFrame(device, scene, properties);
    expectEq(bitwiseEqual(first.color, second.color), true, "colour repeats bit for bit");
    expectEq(bitwiseEqual(first.depth, second.depth), true, "depth repeats bit for bit");
    expectEq(bitwiseEqual(new Float32Array(first.pointId.buffer), new Float32Array(second.pointId.buffer)), true, "IDs repeat");
    expectEq(bitwiseEqual(first.records, second.records), true, "point records repeat bit for bit");

    const otherSeed = await renderFrame(device, scene, { ...properties, seed: 100 });
    let moved = 0;
    const comparable = Math.min(recordCount(first), recordCount(otherSeed));
    for (let point = 0; point < comparable; point++) {
        if (distance3(recordPosition(first, point), recordPosition(otherSeed, point)) > 1e-3) moved++;
    }
    log(`another seed moves ${moved} of ${comparable} points`);
    expectEq(moved > 0.95 * comparable, true, "another seed places the points elsewhere");
    expectEq(bitwiseEqual(first.color, otherSeed.color), false, "and changes the image");
});

gpuTest("PointCloudLayer.coldVsConsecutive", async ({ device }) => {
    const scene = surfaceScene(device);
    const properties = { density: 600, seed: 5, fragmentation: 0.05, fragmentShare: 0.6, fragmentFrequency: 2 };
    const time = 1.25;
    const cold = await renderFrame(device, scene, { ...properties, time });

    const layer = buildGraph(device, scene, { ...properties, time: 0 });
    for (const earlier of [0, 0.5, 3.75]) {
        layer.pass.setTime(earlier);
        layer.graph.execute(device.renderContext);
    }
    layer.pass.setTime(time);
    layer.graph.execute(device.renderContext);
    const consecutive = await readFrame(device, layer);

    expectEq(bitwiseEqual(cold.color, consecutive.color), true, "colour: cold = after other times");
    expectEq(bitwiseEqual(cold.depth, consecutive.depth), true, "depth: cold = after other times");
    expectEq(
        bitwiseEqual(new Float32Array(cold.pointId.buffer), new Float32Array(consecutive.pointId.buffer)),
        true,
        "IDs: cold = consecutive",
    );
    expectEq(bitwiseEqual(cold.records, consecutive.records), true, "points: cold = consecutive");
});

gpuTest("PointCloudLayer.fragmentationFollowsCpuDrift", async ({ device }) => {
    const scene = surfaceScene(device);
    const properties = { density: 400, seed: 13, fragmentation: 0.1, fragmentShare: 0.5, fragmentFrequency: 3, time: 2.2 };
    const layer = buildGraph(device, scene, properties);
    layer.graph.execute(device.renderContext);
    const frame = await readFrame(device, layer);
    const meshes = scene.getTriangleMeshSources();
    const anchors = layer.pass.sampling!.anchors;

    let worst = 0;
    let drifting = 0;
    anchors.forEach((anchor, point) => {
        const expectedDrift = pointDrift(layer.pass.settings, point);
        if (expectedDrift.some((component) => component !== 0)) drifting++;
        const surface = anchorWorldPosition(meshes, anchor);
        const expected = surface.map((value, axis) => value + expectedDrift[axis]!) as V3;
        worst = Math.max(worst, distance3(recordPosition(frame, point), expected));
    });
    log(`${drifting} of ${anchors.length} points drift; largest GPU - CPU difference ${worst.toExponential(2)}`);
    expectEq(Math.abs(drifting / anchors.length - 0.5) < 0.1, true, "about fragmentShare of the points drift");
    // Position tolerance plus a few ulps of the interpolated noise times the 0.1 amplitude.
    expectEq(worst < 2 * kPositionTolerance, true, "drifted positions = surface anchor + CPU drift");

    // Time 0 vs 2.2 moves the drifting points only.
    layer.pass.setTime(0);
    layer.graph.execute(device.renderContext);
    const atZero = await readFrame(device, layer);
    let movedStill = 0;
    let movedDrifting = 0;
    anchors.forEach((_anchor, point) => {
        const moved = distance3(recordPosition(frame, point), recordPosition(atZero, point)) > 0;
        if (pointDrift(layer.pass.settings, point).some((component) => component !== 0)) movedDrifting += moved ? 1 : 0;
        else movedStill += moved ? 1 : 0;
    });
    expectEq(movedStill, 0, "points that do not drift stay on the surface at every time");
    expectEq(movedDrifting > 0.9 * drifting, true, "drifting points move with time");
});

gpuTest("PointCloudLayer.densityZeroIsEmpty", async ({ device }) => {
    const scene = surfaceScene(device);
    const layer = buildGraph(device, scene, { density: 400 });
    layer.graph.execute(device.renderContext);
    layer.pass.setProperties(new Properties({ density: 0 }));
    layer.graph.execute(device.renderContext);
    const frame = await readFrame(device, layer);
    expectEq(layer.pass.points, null, "no point buffer");
    expectEq(layer.pass.sampling!.anchors.length, 0, "no points");
    expectEq(
        frame.color.every((value) => value === 0),
        true,
        "colour is transparent black",
    );
    expectEq(
        frame.depth.every((value) => value === Math.fround(kNoPointDepth)),
        true,
        "depth is kNoPointDepth everywhere",
    );
    expectEq(
        frame.pointId.every((value) => value === 0),
        true,
        "every pixel is background (ID 0)",
    );
});

gpuTest("PointCloudLayer.invalidPropertiesRejectedAtomically", async ({ device }) => {
    const scene = surfaceScene(device);
    const layer = buildGraph(device, scene, { density: 100, pixelSize: 3 });
    const before = JSON.stringify([...layer.pass.getProperties().entries()]);
    const attempts: Record<string, unknown>[] = [
        { density: 200, pixelSize: 100 },
        { seed: 1, sizeMode: 1 },
        { time: 2, fragmentShare: -0.1 },
        { pixelSize: 4, pointSize: 4 },
    ];
    for (const attempt of attempts) {
        let threw = false;
        try {
            layer.pass.setProperties(new Properties(attempt as never));
        } catch {
            threw = true;
        }
        expectEq(threw, true, `rejects ${JSON.stringify(attempt)}`);
        expectEq(JSON.stringify([...layer.pass.getProperties().entries()]), before, "and keeps every previous value");
    }
    // getProperties feeds back as a no-op.
    layer.pass.setProperties(layer.pass.getProperties());
    expectEq(JSON.stringify([...layer.pass.getProperties().entries()]), before, "getProperties round-trips");
});

gpuTest("PointCloudLayer.shadedMatchesDeferredLighting", async ({ device }) => {
    // A camera-facing square and a tilted one, lit by one directional light; no env map, so DeferredLighting with
    // shadows off is the material BSDF times the light, the Shaded colour's definition.
    const scene = surfaceScene(device);
    const graph = new RenderGraph(device, `PointCloudLayerTest${++graphCount}`);
    graph.onResize(kSize, kSize);
    const pass = createPass(device, "PointCloudLayer", { density: 4000, pixelSize: 1, colorSource: "Shaded" }) as PointCloudLayer;
    graph.addPass(pass, "P");
    graph.addPass(createPass(device, "GBufferRaster", { samplePattern: "Center" }), "G");
    graph.addPass(createPass(device, "DeferredLighting", { brdf: "Material", shadowMode: "None", envLighting: false }), "L");
    graph.addEdge("G.vbuffer", "L.vbuffer");
    for (const output of ["P.color", "P.pointId", "L.color", "G.posW"]) graph.markOutput(output);
    graph.setScene(scene);
    graph.execute(device.renderContext);

    const points = new Float32Array(await readTexture(device, graph, "P.color"));
    const lit = new Float32Array(await readTexture(device, graph, "L.color"));
    const positions = new Float32Array(await readTexture(device, graph, "G.posW"));
    let compared = 0;
    let mismatched = 0;
    let worst = 0;
    let differsFromAlbedo = 0;
    for (let pixel = 0; pixel < kSize * kSize; pixel++) {
        if (points[pixel * 4 + 3] !== 1 || positions[pixel * 4 + 3] === 0) continue;
        compared++;
        const shaded: V3 = [points[pixel * 4]!, points[pixel * 4 + 1]!, points[pixel * 4 + 2]!];
        const reference: V3 = [lit[pixel * 4]!, lit[pixel * 4 + 1]!, lit[pixel * 4 + 2]!];
        // The point sits within about a pixel of the pixel's surface point: only the view-dependent specular differs.
        const error = maxDifference3(shaded, reference) / Math.max(...reference, 1e-3);
        worst = Math.max(worst, error);
        if (error > 5e-3) mismatched++;
        if (maxDifference3(shaded, kAlbedo[0]!) > 0.05 && maxDifference3(shaded, kAlbedo[1]!) > 0.05) differsFromAlbedo++;
    }
    log(`${compared} pixels compared, worst relative difference ${worst.toExponential(2)}`);
    expectEq(compared > 1500, true, "points cover both squares");
    expectEq(mismatched, 0, "Shaded colour = DeferredLighting at the same pixel");
    expectEq(differsFromAlbedo > 0.9 * compared, true, "and differs from the plain albedo");
});

gpuTest("PointCloudLayer.unlitPointsKeepTheirColour", async ({ device }) => {
    // Regression (stack/6 eye review, cause 195f57ea): a glTF KHR_materials_unlit surface is imported as base-colour
    // emission over a lobe-less BSDF, and its Albedo-coloured points rendered black. The importer now marks the material
    // unlit and the layer reads that flag. Coloured unlit points stay coloured (front and back of a single-sided panel,
    // and Shaded), a plain lit panel keeps its albedo, and a genuinely black lit material stays black.
    const orange: V3 = [1, 0.3, 0.05];
    const inputs = [
        // A211 p2: Albedo points show the layered diffuse albedo; ior 1 removes the dielectric layer (diffuse = base colour).
        { name: "plain", pbrMetallicRoughness: { baseColorFactor: [...orange, 1], metallicFactor: 0, roughnessFactor: 0.5 }, extensions: { KHR_materials_ior: { ior: 1 } } },
        { name: "unlit", pbrMetallicRoughness: { baseColorFactor: [...orange, 1] }, extensions: { KHR_materials_unlit: {} } },
        { name: "black", pbrMetallicRoughness: { baseColorFactor: [0, 0, 0, 1], metallicFactor: 0, roughnessFactor: 0.5 } },
    ];
    const quad = (materialID: number, x: number) => ({
        materialID,
        vertices: [new float3(x - 0.9, -0.9, 0), new float3(x + 0.9, -0.9, 0), new float3(x + 0.9, 0.9, 0), new float3(x - 0.9, 0.9, 0)].map((position, index) => ({
            position, normal: new float3(0, 0, 1), tangent: new float4(1, 0, 0, 1), texCrd: new float2(index === 1 || index === 2 ? 1 : 0, index >= 2 ? 1 : 0),
        })),
        indices: new Uint32Array([0, 1, 2, 0, 2, 3]),
    });
    // Panels 4 units apart (plain x=-4, unlit x=0, black x=4): each camera sees only its own panel.
    const points = async (colorSource: string, x: number, z = 2): Promise<{ count: number; rgb: V3; black: number }> => {
        const manager = new TextureManager(device);
        const materials = await buildGltfMaterials(inputs as never, [], manager);
        const sun = { type: LightType.Directional, dirW: new float3(0, 0, -1), intensity: new float3(1, 1, 1) };
        const scene = new Scene(device, [quad(0, -4), quad(1, 0), quad(2, 4)], materials, [sun], manager);
        scene.camera.setPosition(new float3(x, 0, z));
        scene.camera.setTarget(new float3(x, 0, 0));
        scene.camera.setAspectRatio(1);
        const graph = new RenderGraph(device, `PointCloudLayerTest${++graphCount}`);
        graph.onResize(kSize, kSize);
        graph.addPass(createPass(device, "PointCloudLayer", { density: 4000, pixelSize: 1, colorSource }), "P");
        graph.markOutput("P.color");
        graph.setScene(scene);
        graph.execute(device.renderContext);
        const color = new Float32Array(await readTexture(device, graph, "P.color"));
        let count = 0, black = 0;
        const rgb: V3 = [0, 0, 0];
        for (let pixel = 0; pixel < kSize * kSize; pixel++) {
            if (color[pixel * 4 + 3] !== 1) continue;
            count++;
            for (let c = 0; c < 3; c++) rgb[c] += color[pixel * 4 + c]!;
            if (Math.max(color[pixel * 4]!, color[pixel * 4 + 1]!, color[pixel * 4 + 2]!) < 0.02) black++;
        }
        return { count, rgb: rgb.map((v) => v / Math.max(count, 1)) as V3, black: black / Math.max(count, 1) };
    };
    const plain = await points("Albedo", -4);
    const unlit = await points("Albedo", 0);
    const unlitBack = await points("Albedo", 0, -2);
    const unlitShaded = await points("Shaded", 0);
    const black = await points("Albedo", 4);
    const f = (p: { rgb: V3; black: number }) => `${p.rgb.map((v) => v.toFixed(3))} black ${p.black.toFixed(3)}`;
    log(`Albedo plain ${f(plain)}; unlit ${f(unlit)}; unlit back ${f(unlitBack)}; Shaded unlit ${f(unlitShaded)}; black lit ${f(black)}`);
    expectEq(Math.min(plain.count, unlit.count, unlitBack.count, black.count) > 1000, true, "points cover every panel");
    expectEq(maxDifference3(plain.rgb, orange) < 1e-3, true, "plain Albedo points show the base colour");
    expectEq(maxDifference3(unlit.rgb, orange) < 1e-3, true, "unlit Albedo points show the base colour, not black");
    expectEq(maxDifference3(unlitBack.rgb, orange) < 1e-3, true, "and from behind the single-sided unlit panel");
    expectEq(unlit.black + unlitBack.black, 0, "no unlit point is black");
    expectEq(unlitShaded.black, 0, "Shaded unlit points are not black");
    expectEq(black.black, 1, "a black lit material stays black");
});
