/**
 * SkinnedInvertedHull: inverted-hull outlines on synthetic sphere scenes, checked against CPU expectations.
 *  - ScreenSpace: the ring around a sphere is `width` pixels wide (within 0.5 px) at two distances and two FOVs, a dolly
 *    zoom included; the exact ring of the expanded sphere is computed on the CPU and logged next to the measurement;
 *  - WorldSpace keeps the world width of the reference (the ring halves at twice the distance); Blend and
 *    maxWorldOffset follow their formulas;
 *  - per-material colours and width multipliers apply, a multiplier of 0 removes the ring, and no shell ever covers the
 *    visible surface of its own object;
 *  - `unboundMaterials` switches the outline of a material no binding selects;
 *  - an object in front of another draws its contour line over the other one;
 *  - nothing selected, width 0 or only zero multipliers: dst equals color bit for bit;
 *  - the shell follows a skinned pose (ring around the moved sphere, none at its bind position);
 *  - fresh graphs repeat bit for bit, and an invalid update is rejected atomically.
 * Spheres are tessellated finely (96 x 48) with smooth normals; colour is GBufferRaster's diffuseOpacity.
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
    type Device,
} from "@web-falcor/falcor";
import type { AnimationChannel, SceneNode, SkinDesc } from "../../../packages/falcor/src/Scene/Animation/SceneAnimation.js";
import type { SkinnedInvertedHull } from "@web-falcor/render-passes";
import "@web-falcor/render-passes";
import { gpuTest, expectEq } from "../harness/registry.js";
import { bitwiseEqual, log } from "./stylize-helpers.js";

type V3 = [number, number, number];

const kSize = 256;
const kLongitudes = 96;
const kLatitudes = 48;
// Film-back height used to set the vertical FOV through the focal length.
const kFrameHeightMm = 24;
const kRadiansPerDegree = Math.PI / 180;
// Shell offsets in these scenes stay below 0.2 world units; a large cap keeps the clamp out of the width tests.
const kNoClamp = 10;

/** A sphere of the test scene and the material it uses. */
interface Sphere {
    readonly center: V3;
    readonly radius: number;
    readonly material: number;
}

/** UV sphere with smooth normals, counter-clockwise seen from outside. */
function sphereMesh(sphere: Sphere, skin?: SkinDesc) {
    const vertices = [];
    for (let ring = 0; ring <= kLatitudes; ring++) {
        const theta = (Math.PI * ring) / kLatitudes;
        for (let segment = 0; segment <= kLongitudes; segment++) {
            const phi = (2 * Math.PI * segment) / kLongitudes;
            const normal: V3 = [Math.sin(theta) * Math.cos(phi), Math.cos(theta), Math.sin(theta) * Math.sin(phi)];
            const position = normal.map((component, axis) => sphere.center[axis]! + sphere.radius * component) as V3;
            vertices.push({
                position: new float3(...position),
                normal: new float3(...normal),
                tangent: new float4(1, 0, 0, 1),
                texCrd: new float2(segment / kLongitudes, ring / kLatitudes),
            });
        }
    }
    const indices: number[] = [];
    const vertex = (ring: number, segment: number) => ring * (kLongitudes + 1) + segment;
    for (let ring = 0; ring < kLatitudes; ring++) {
        for (let segment = 0; segment < kLongitudes; segment++) {
            const [a, b, c, d] = [
                vertex(ring, segment),
                vertex(ring + 1, segment),
                vertex(ring + 1, segment + 1),
                vertex(ring, segment + 1),
            ];
            indices.push(a, c, b, a, d, c);
        }
    }
    return { vertices, indices: new Uint32Array(indices), materialID: sphere.material, ...(skin ? { skin } : {}) };
}

/** Camera placement with the vertical FOV in degrees. */
interface CameraSetup {
    readonly position: V3;
    readonly target: V3;
    readonly fovYDegrees: number;
}

function placeCamera(scene: Scene, camera: CameraSetup): void {
    scene.camera.setPosition(new float3(...camera.position));
    scene.camera.setTarget(new float3(...camera.target));
    scene.camera.setUpVector(new float3(0, 1, 0));
    scene.camera.setAspectRatio(1);
    scene.camera.setFrameHeight(kFrameHeightMm);
    scene.camera.setFocalLength((0.5 * kFrameHeightMm) / Math.tan(0.5 * camera.fovYDegrees * kRadiansPerDegree));
}

const kMaterialNames = ["Hero_Body", "Hero_Hair", "Prop_Rock", "Hero_Eye"];
const kAlbedo: V3[] = [
    [0.8, 0.6, 0.5],
    [0.3, 0.2, 0.6],
    [0.5, 0.5, 0.45],
    [0.9, 0.9, 0.9],
];

function makeMaterials() {
    return kMaterialNames.map((name, index) => {
        const albedo = kAlbedo[index]!;
        return { name, basic: { baseColor: new float4(albedo[0], albedo[1], albedo[2], 1) } };
    });
}

function makeScene(device: Device, spheres: readonly Sphere[], camera: CameraSetup): Scene {
    const light = { type: LightType.Directional, dirW: new float3(0.3, -1, -0.4), intensity: new float3(2, 2, 2) };
    const scene = new Scene(
        device,
        spheres.map((sphere) => sphereMesh(sphere)),
        makeMaterials(),
        [light],
    );
    placeCamera(scene, camera);
    return scene;
}

/** The outputs of one frame: the hull result, its colour input and the G-buffer positions. */
interface Frame {
    readonly dst: Float32Array;
    readonly color: Float32Array;
    readonly posW: Float32Array;
}

let graphCount = 0;

/** GBufferRaster "G" -> SkinnedInvertedHull "H" (color = diffuseOpacity, depth = G.depth). */
function buildGraph(device: Device, scene: Scene, properties: Record<string, unknown>): RenderGraph {
    const graph = new RenderGraph(device, `SkinnedInvertedHullTest${++graphCount}`);
    graph.onResize(kSize, kSize);
    graph.addPass(createPass(device, "GBufferRaster", { samplePattern: "Center" }), "G");
    graph.addPass(createPass(device, "SkinnedInvertedHull", properties), "H");
    graph.addEdge("G.diffuseOpacity", "H.color");
    graph.addEdge("G.depth", "H.depth");
    for (const output of ["H.dst", "G.diffuseOpacity", "G.posW"]) graph.markOutput(output);
    graph.setScene(scene);
    return graph;
}

async function read(device: Device, graph: RenderGraph, name: string): Promise<Float32Array> {
    const raw = await device.renderContext.readTextureSubresource(graph.getOutput(name)!);
    return new Float32Array(raw.buffer, raw.byteOffset, raw.byteLength / 4).slice();
}

async function readFrame(device: Device, graph: RenderGraph): Promise<Frame> {
    const dst = await read(device, graph, "H.dst");
    const color = await read(device, graph, "G.diffuseOpacity");
    const posW = await read(device, graph, "G.posW");
    return { dst, color, posW };
}

async function renderFrame(device: Device, scene: Scene, properties: Record<string, unknown>): Promise<Frame> {
    const graph = buildGraph(device, scene, properties);
    graph.execute(device.renderContext);
    return readFrame(device, graph);
}

/** True where the hull changed the pixel. */
function isChanged(frame: Frame, pixel: number): boolean {
    for (let channel = 0; channel < 4; channel++) if (frame.dst[pixel * 4 + channel] !== frame.color[pixel * 4 + channel]) return true;
    return false;
}

/** True where dst holds the opaque outline colour `rgb` (float32-rounded) and differs from the input. */
function isOutline(frame: Frame, pixel: number, rgb: V3): boolean {
    const texel = frame.dst.subarray(pixel * 4, pixel * 4 + 4);
    return isChanged(frame, pixel) && texel[3] === 1 && rgb.every((value, channel) => texel[channel] === Math.fround(value));
}

/** True where the visible surface lies on `sphere`. */
function onSphere(frame: Frame, pixel: number, sphere: Sphere): boolean {
    const p = frame.posW.subarray(pixel * 4, pixel * 4 + 4);
    if (p[3] === 0) return false;
    return Math.abs(Math.hypot(p[0]! - sphere.center[0], p[1]! - sphere.center[1], p[2]! - sphere.center[2]) - sphere.radius) < 0.02;
}

/** Pixel position (x right, y down) of a world point. */
function projectToPixel(scene: Scene, point: V3): [number, number] {
    const viewProj = scene.camera.getViewProjMatrix();
    const row = (r: number) =>
        viewProj.get(r, 0) * point[0] + viewProj.get(r, 1) * point[1] + viewProj.get(r, 2) * point[2] + viewProj.get(r, 3);
    const w = row(3);
    return [(0.5 * (row(0) / w) + 0.5) * kSize, (0.5 - 0.5 * (row(1) / w)) * kSize];
}

/**
 * Ring width of a lone sphere from areas: radius of (surface + ring pixels) minus radius of the surface pixels. Area
 * radii average the pixel grid out, so the estimate is good to a few hundredths of a pixel.
 */
function measuredRingWidth(frame: Frame): number {
    let surface = 0;
    let ring = 0;
    for (let pixel = 0; pixel < kSize * kSize; pixel++) {
        if (frame.posW[pixel * 4 + 3] !== 0) surface++;
        else if (isChanged(frame, pixel)) ring++;
    }
    return Math.sqrt((surface + ring) / Math.PI) - Math.sqrt(surface / Math.PI);
}

/**
 * Exact ring width in pixels of a sphere of radius R at distance D on the view axis when every vertex at view depth z
 * moves out by offset(z): the largest projected radius of the expanded sphere minus the projected sphere radius.
 */
function expectedRingWidth(radius: number, distance: number, fovY: number, offset: (viewDepth: number) => number): number {
    const focalPixels = kSize / (2 * Math.tan(0.5 * fovY));
    const inner = (focalPixels * radius) / Math.sqrt(distance * distance - radius * radius);
    let outer = 0;
    const steps = 20000;
    for (let step = 0; step <= steps; step++) {
        const theta = (Math.PI * step) / steps;
        const viewDepth = distance - radius * Math.cos(theta);
        const expanded = radius + offset(viewDepth);
        outer = Math.max(outer, (focalPixels * expanded * Math.sin(theta)) / (distance - expanded * Math.cos(theta)));
    }
    return outer - inner;
}

/** World size of one pixel at a view depth. */
function pixelSize(viewDepth: number, fovY: number): number {
    return (viewDepth * 2 * Math.tan(0.5 * fovY)) / kSize;
}

const kLoneSphere: Sphere = { center: [0, 0, 0], radius: 0.5, material: 0 };
const kBodyOnly = { materials: [{ material: "Hero_Body", outlineColor: [0, 1, 0] }] };

gpuTest("SkinnedInvertedHull.screenSpaceWidthAcrossDistanceAndFov", async ({ device }) => {
    const width = 3;
    // Two distances x two FOVs; the last pair is a dolly zoom (the sphere keeps its screen size).
    const setups = [
        { distance: 4, fovYDegrees: 45 },
        { distance: 4, fovYDegrees: 30 },
        { distance: 8, fovYDegrees: 45 },
        { distance: 8, fovYDegrees: (2 * Math.atan(0.5 * Math.tan(22.5 * kRadiansPerDegree))) / kRadiansPerDegree },
    ];
    for (const setup of setups) {
        const scene = makeScene(device, [kLoneSphere], {
            position: [0, 0, setup.distance],
            target: [0, 0, 0],
            fovYDegrees: setup.fovYDegrees,
        });
        const fovY = scene.camera.getFovY();
        const frame = await renderFrame(device, scene, { bindings: kBodyOnly, width, maxWorldOffset: kNoClamp });
        const measured = measuredRingWidth(frame);
        const exact = expectedRingWidth(kLoneSphere.radius, setup.distance, fovY, (z) => width * pixelSize(z, fovY));
        log(
            `distance ${setup.distance} fovY ${setup.fovYDegrees.toFixed(2)}: ring ${measured.toFixed(3)} px (exact shell ${exact.toFixed(3)} px)`,
        );
        expectEq(Math.abs(measured - width) <= 0.5, true, `ring ${measured.toFixed(3)} px is the 3 px width`);
        expectEq(Math.abs(measured - exact) <= 0.25, true, `ring matches the expanded sphere (${exact.toFixed(3)} px)`);
    }
});

gpuTest("SkinnedInvertedHull.worldSpaceWidthFollowsDistance", async ({ device }) => {
    const width = 4;
    const fovYDegrees = 40;
    const referenceDistance = 4;
    type Compensation = "WorldSpace" | "Blend" | "ScreenSpace";
    const cases: { distance: number; properties: { compensation: Compensation; [name: string]: unknown }; label: string }[] = [
        { distance: 4, properties: { compensation: "WorldSpace" }, label: "WorldSpace at the reference" },
        { distance: 8, properties: { compensation: "WorldSpace" }, label: "WorldSpace at twice the reference" },
        { distance: 8, properties: { compensation: "Blend", compensationBlend: 0.5 }, label: "Blend 0.5 at twice the reference" },
        { distance: 4, properties: { compensation: "ScreenSpace", maxWorldOffset: 0.03 }, label: "ScreenSpace clamped to 0.03" },
    ];
    const rings: number[] = [];
    for (const { distance, properties, label } of cases) {
        const scene = makeScene(device, [kLoneSphere], { position: [0, 0, distance], target: [0, 0, 0], fovYDegrees });
        const fovY = scene.camera.getFovY();
        const frame = await renderFrame(device, scene, {
            bindings: kBodyOnly,
            width,
            referenceDistance,
            referenceFovY: fovYDegrees,
            maxWorldOffset: kNoClamp,
            ...properties,
        });
        const referenceOffset = width * pixelSize(referenceDistance, fovY);
        const offset = {
            WorldSpace: () => referenceOffset,
            Blend: (z: number) => referenceOffset * Math.sqrt(pixelSize(z, fovY) / pixelSize(referenceDistance, fovY)),
            ScreenSpace: (z: number) => Math.min(width * pixelSize(z, fovY), 0.03),
        }[properties.compensation];
        const measured = measuredRingWidth(frame);
        const exact = expectedRingWidth(kLoneSphere.radius, distance, fovY, offset);
        log(`${label}: ring ${measured.toFixed(3)} px, expected ${exact.toFixed(3)} px`);
        expectEq(Math.abs(measured - exact) <= 0.5, true, `${label}: ring ${measured.toFixed(3)} px vs ${exact.toFixed(3)} px`);
        rings.push(measured);
    }
    // A constant world width covers half the pixels at twice the distance; the half blend covers 1 / sqrt(2).
    expectEq(
        Math.abs(rings[0]! / rings[1]! - 2) < 0.25,
        true,
        `WorldSpace ring halves at twice the distance (${(rings[0]! / rings[1]!).toFixed(3)})`,
    );
    expectEq(rings[2]! > rings[1]! && rings[2]! < width, true, "Blend lies between WorldSpace and ScreenSpace");
});

// Scene of the material tests, seen from (0, 0, 6): body in front of hair (overlapping on screen), a rock prop and an eye.
const kBody: Sphere = { center: [-0.45, 0, 1], radius: 0.5, material: 0 };
const kHair: Sphere = { center: [0.25, 0.1, -0.5], radius: 0.6, material: 1 };
const kRock: Sphere = { center: [1.3, -1.1, 0], radius: 0.35, material: 2 };
const kEye: Sphere = { center: [-1.3, 1.1, 0], radius: 0.3, material: 3 };
const kCharacterSpheres = [kBody, kHair, kRock, kEye];
const kCharacterCamera: CameraSetup = { position: [0, 0, 6], target: [0, 0, 0], fovYDegrees: 40 };
const kBodyColor: V3 = [0, 1, 0];
const kHairColor: V3 = [1, 0, 1];
const kEyeColor: V3 = [1, 1, 0];
const kUnboundColor: V3 = [0, 0, 0];
const kCharacterBindings = {
    materials: [
        { material: "Hero_Body", part: "Body", outlineWidth: 1, outlineColor: kBodyColor },
        { material: "Hero_Hair", part: "Hair", outlineWidth: 2, outlineColor: kHairColor },
        { material: "Hero_Eye", part: "Eye", outlineWidth: 0, outlineColor: kEyeColor },
    ],
};
const kCharacterProperties = { bindings: kCharacterBindings, width: 3, maxWorldOffset: kNoClamp };

/** Mean run of `rgb` outline pixels going outwards from a sphere's silhouette along rows near its centre. */
function radialRunWidth(frame: Frame, scene: Scene, sphere: Sphere, direction: 1 | -1, rgb: V3): number {
    const [centerX, centerY] = projectToPixel(scene, sphere.center);
    let total = 0;
    const rows = [-3, -2, -1, 0, 1, 2, 3].map((offset) => Math.round(centerY) + offset);
    for (const y of rows) {
        let x = Math.round(centerX);
        while (x >= 0 && x < kSize && onSphere(frame, y * kSize + x, sphere)) x += direction;
        let run = 0;
        while (x >= 0 && x < kSize && isOutline(frame, y * kSize + x, rgb)) {
            run++;
            x += direction;
        }
        total += run;
    }
    return total / rows.length;
}

/** Pixels of `sphere`'s visible surface painted with `rgb`. */
function countOutlineOnSurface(frame: Frame, sphere: Sphere, rgb: V3): number {
    let count = 0;
    for (let pixel = 0; pixel < kSize * kSize; pixel++) if (onSphere(frame, pixel, sphere) && isOutline(frame, pixel, rgb)) count++;
    return count;
}

function countOutline(frame: Frame, rgb: V3): number {
    let count = 0;
    for (let pixel = 0; pixel < kSize * kSize; pixel++) if (isOutline(frame, pixel, rgb)) count++;
    return count;
}

gpuTest("SkinnedInvertedHull.perMaterialWidthAndColour", async ({ device }) => {
    const scene = makeScene(device, kCharacterSpheres, kCharacterCamera);
    const frame = await renderFrame(device, scene, kCharacterProperties);
    // Body (multiplier 1) measured on its free left side, hair (multiplier 2) on its free right side.
    const bodyRun = radialRunWidth(frame, scene, kBody, -1, kBodyColor);
    const hairRun = radialRunWidth(frame, scene, kHair, 1, kHairColor);
    log(`body ring ${bodyRun.toFixed(2)} px, hair ring ${hairRun.toFixed(2)} px`);
    expectEq(Math.abs(bodyRun - 3) <= 1, true, `body ring ${bodyRun.toFixed(2)} px for 3 px x 1`);
    expectEq(Math.abs(hairRun - 6) <= 1, true, `hair ring ${hairRun.toFixed(2)} px for 3 px x 2`);
    expectEq(countOutline(frame, kEyeColor), 0, "the eye (multiplier 0) has no ring");
    expectEq(countOutline(frame, kUnboundColor), 0, "the unbound rock has no ring by default");
    for (const [sphere, rgb] of [
        [kBody, kBodyColor],
        [kHair, kHairColor],
    ] as const) {
        expectEq(countOutlineOnSurface(frame, sphere, rgb), 0, "no shell covers the visible surface of its own object");
    }
    // Every changed pixel carries one of the two bound outline colours.
    let foreign = 0;
    for (let pixel = 0; pixel < kSize * kSize; pixel++) {
        if (isChanged(frame, pixel) && !isOutline(frame, pixel, kBodyColor) && !isOutline(frame, pixel, kHairColor)) foreign++;
    }
    expectEq(foreign, 0, "only the bound outline colours are drawn");
});

gpuTest("SkinnedInvertedHull.unboundMaterialSwitch", async ({ device }) => {
    const scene = makeScene(device, kCharacterSpheres, kCharacterCamera);
    const without = await renderFrame(device, scene, { ...kCharacterProperties, unboundMaterials: "None" });
    const withOutline = await renderFrame(device, scene, { ...kCharacterProperties, unboundMaterials: "Outline" });
    const rockRun = radialRunWidth(withOutline, scene, kRock, 1, kUnboundColor);
    log(
        `rock ring without ${countOutline(without, kUnboundColor)} px, with ${countOutline(withOutline, kUnboundColor)} px, run ${rockRun.toFixed(2)} px`,
    );
    expectEq(countOutline(without, kUnboundColor), 0, "None: the unbound rock has no ring");
    expectEq(Math.abs(rockRun - 3) <= 1, true, `Outline: the rock gets a black 3 px ring (${rockRun.toFixed(2)} px)`);
    expectEq(countOutline(withOutline, kEyeColor), 0, "the bound eye keeps its zero multiplier");
});

gpuTest("SkinnedInvertedHull.innerContourOverOverlappedObject", async ({ device }) => {
    const scene = makeScene(device, kCharacterSpheres, kCharacterCamera);
    const frame = await renderFrame(device, scene, kCharacterProperties);
    const [bodyX, bodyY] = projectToPixel(scene, kBody.center);
    let bodyArea = 0;
    for (let pixel = 0; pixel < kSize * kSize; pixel++) if (onSphere(frame, pixel, kBody)) bodyArea++;
    const bodyRadius = Math.sqrt(bodyArea / Math.PI);
    // Body contour pixels drawn over the hair surface behind it, and where they lie relative to the body's silhouette.
    let contour = 0;
    let misplaced = 0;
    for (let pixel = 0; pixel < kSize * kSize; pixel++) {
        if (!onSphere(frame, pixel, kHair) || !isOutline(frame, pixel, kBodyColor)) continue;
        contour++;
        const distance = Math.hypot((pixel % kSize) + 0.5 - bodyX, Math.floor(pixel / kSize) + 0.5 - bodyY);
        if (distance < bodyRadius - 1.5 || distance > bodyRadius + 3 + 2) misplaced++;
    }
    log(`body contour over the hair: ${contour} px (${misplaced} away from the body silhouette), body radius ${bodyRadius.toFixed(1)} px`);
    expectEq(contour > 30, true, `the body draws its contour over the hair (${contour} px)`);
    expectEq(misplaced, 0, "the contour hugs the body silhouette");
    expectEq(countOutlineOnSurface(frame, kBody, kHairColor), 0, "the hair behind draws nothing over the body");
});

gpuTest("SkinnedInvertedHull.identityWithoutSelection", async ({ device }) => {
    const scene = makeScene(device, kCharacterSpheres, kCharacterCamera);
    const variants: [string, Record<string, unknown>][] = [
        ["no bindings", { width: 3 }],
        ["width 0", { ...kCharacterProperties, unboundMaterials: "Outline", width: 0 }],
        ["maxWorldOffset 0", { ...kCharacterProperties, maxWorldOffset: 0 }],
        ["only zero multipliers", { bindings: { materials: [{ material: "Hero", match: "NameContains", outlineWidth: 0 }] }, width: 3 }],
    ];
    for (const [label, properties] of variants) {
        const frame = await renderFrame(device, scene, properties);
        expectEq(bitwiseEqual(frame.dst, frame.color), true, `${label}: dst equals color bit for bit`);
    }
});

gpuTest("SkinnedInvertedHull.followsSkinnedPose", async ({ device }) => {
    // One sphere skinned to joint node 0, which slides from x = -0.8 to x = +0.8 within the first second.
    const from: V3 = [-0.8, 0, 0];
    const to: V3 = [0.8, 0, 0];
    const nodes: SceneNode[] = [{ parent: -1, t: new float3(...from), r: new quatf(0, 0, 0, 1), s: new float3(1, 1, 1) }];
    const slide: AnimationChannel = {
        nodeID: 0,
        path: "translation",
        interp: "LINEAR",
        // Held until t = 2: the scene loops time over the clip length, so t = 1 must lie inside the clip.
        times: new Float32Array([0, 1, 2]),
        values: new Float32Array([...from, ...to, ...to]),
    };
    const vertexCount = (kLatitudes + 1) * (kLongitudes + 1);
    const weights = new Float32Array(vertexCount * 4);
    for (let vertex = 0; vertex < vertexCount; vertex++) weights[vertex * 4] = 1;
    const skin: SkinDesc = { boneNodeIDs: [0], inverseBind: [float4x4.identity()], boneIDs: new Uint32Array(vertexCount * 4), weights };
    // Bind pose at the origin; the joint transform places it.
    const mesh = sphereMesh({ center: [0, 0, 0], radius: 0.4, material: 0 }, skin);
    const light = { type: LightType.Directional, dirW: new float3(0.3, -1, -0.4), intensity: new float3(2, 2, 2) };
    const scene = new Scene(device, [mesh], makeMaterials(), [light], undefined, [], nodes, [slide]);
    placeCamera(scene, { position: [0, 0, 5], target: [0, 0, 0], fovYDegrees: 40 });

    const graph = buildGraph(device, scene, { bindings: kBodyOnly, width: 3, maxWorldOffset: kNoClamp });
    const ringAround = async (time: number, center: V3) => {
        scene.animate(time);
        graph.execute(device.renderContext);
        const frame = await readFrame(device, graph);
        const [centerX, centerY] = projectToPixel(scene, center);
        let surface = 0;
        let inside = 0;
        let outside = 0;
        for (let pixel = 0; pixel < kSize * kSize; pixel++) {
            const distance = Math.hypot((pixel % kSize) + 0.5 - centerX, Math.floor(pixel / kSize) + 0.5 - centerY);
            if (frame.posW[pixel * 4 + 3] !== 0) surface++;
            if (!isOutline(frame, pixel, kBodyColor)) continue;
            if (distance < 60) inside++;
            else outside++;
        }
        return { surface, inside, outside, width: measuredRingWidth(frame) };
    };
    const atStart = await ringAround(0, from);
    const atEnd = await ringAround(1, to);
    log(
        `t=0: ${atStart.inside} ring px around x=-0.8, ${atStart.outside} elsewhere; t=1: ${atEnd.inside} around x=+0.8, ${atEnd.outside} elsewhere`,
    );
    log(`ring widths ${atStart.width.toFixed(3)} / ${atEnd.width.toFixed(3)} px`);
    expectEq(atStart.surface > 1000 && atEnd.surface > 1000, true, "the skinned sphere is visible in both poses");
    expectEq(atStart.inside > 100 && atStart.outside === 0, true, "bind pose: the ring surrounds the sphere at x = -0.8");
    expectEq(atEnd.inside > 100 && atEnd.outside === 0, true, "posed: the ring surrounds the moved sphere, none is left at x = -0.8");
    expectEq(Math.abs(atEnd.width - 3) <= 0.5, true, `posed ring ${atEnd.width.toFixed(3)} px wide`);
});

gpuTest("SkinnedInvertedHull.freshGraphsRepeatBitwise", async ({ device }) => {
    const properties = { ...kCharacterProperties, unboundMaterials: "Outline" };
    const first = await renderFrame(device, makeScene(device, kCharacterSpheres, kCharacterCamera), properties);
    const second = await renderFrame(device, makeScene(device, kCharacterSpheres, kCharacterCamera), properties);
    expectEq(countOutline(first, kBodyColor) > 0, true, "the frame has outlines");
    expectEq(bitwiseEqual(first.dst, second.dst), true, "fresh graphs repeat bit for bit");
});

gpuTest("SkinnedInvertedHull.invalidUpdateKeepsState", async ({ device }) => {
    const scene = makeScene(device, kCharacterSpheres, kCharacterCamera);
    const graph = buildGraph(device, scene, kCharacterProperties);
    graph.execute(device.renderContext);
    const before = await readFrame(device, graph);
    const pass = graph.getPass("H") as SkinnedInvertedHull;
    const properties = JSON.stringify(pass.getProperties().toJSON());
    const invalid: Record<string, unknown>[] = [
        { width: 6, compensation: "Isometric" },
        { width: 6, bindings: { materials: [{ material: "Hero_Body", outlineWidth: -1 }] } },
        { width: 6, unboundMaterial: "Outline" },
    ];
    for (const update of invalid) {
        let message = "";
        try {
            pass.setProperties(new Properties(update as ConstructorParameters<typeof Properties>[0]));
        } catch (error) {
            message = (error as Error).message;
        }
        expectEq(message.startsWith("SkinnedInvertedHull:"), true, `invalid update throws (${message})`);
        expectEq(JSON.stringify(pass.getProperties().toJSON()), properties, "the previous properties are kept");
    }
    graph.execute(device.renderContext);
    const after = await readFrame(device, graph);
    expectEq(bitwiseEqual(before.dst, after.dst), true, "the output still follows the previous properties");

    // A selector that matches no scene material fails at execution with a clear message.
    pass.setProperties(new Properties({ bindings: { materials: [{ material: "Cape" }] } }));
    let resolveMessage = "";
    try {
        graph.execute(device.renderContext);
    } catch (error) {
        resolveMessage = (error as Error).message;
    }
    expectEq(/Name selector "Cape" matches no material/.test(resolveMessage), true, `unmatched selector reported (${resolveMessage})`);
});
