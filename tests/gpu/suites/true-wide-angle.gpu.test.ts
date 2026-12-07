/**
 * TrueWideAngleProjection tests in a closed room around the camera with three marker cards, one of them 80 degrees off
 * the optical axis (no 60 degree perspective camera sees it) and one 100 degrees off it (behind the camera plane).
 * The faces render unlit albedo and world position, so every expectation follows from the CPU projection reference
 * (WideAngleProjection.ts): marker positions per lens model, the angle of every pixel's ray, the 90 degree equidistant
 * image against a perspective render, the image circle, determinism, the untouched main camera, resources and
 * property validation. A last test renders the default lit faces for the gallery and logs the cost.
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
    fovYToFocalLength,
    type Device,
    type PropertyValue,
    type Vector3,
    type ViewGraphBuilder,
} from "@web-falcor/falcor";
import {
    FisheyeFraming,
    LensProjection,
    TrueWideAngleProjection,
    directionPixel,
    pixelDirection,
    type WideAngleSettings,
} from "@web-falcor/render-passes";
import { gpuTest, expectEq, saveArtifact } from "../harness/registry.js";
import { warmUp } from "./fx-helpers.js";
import { bitwiseEqual, makeScene, read, type V3 } from "./stylize-helpers.js";

const kDegrees = Math.PI / 180;
const kImageSize = 384;
const kFaceResolution = 512;
const kRoomHalfSize: V3 = [4, 3, 4];

/** A square card facing the camera at the origin. */
interface Marker {
    readonly name: string;
    readonly direction: Vector3;
    readonly distance: number;
    readonly halfSize: number;
    readonly albedo: V3;
}

/** A unit direction `offAxisDegrees` from the optical axis (-z), `azimuthDegrees` counter-clockwise from image right (+x). */
function directionAt(offAxisDegrees: number, azimuthDegrees: number): Vector3 {
    const theta = offAxisDegrees * kDegrees;
    const phi = azimuthDegrees * kDegrees;
    return [Math.sin(theta) * Math.cos(phi), Math.sin(theta) * Math.sin(phi), -Math.cos(theta)];
}

// 0.4 m cards at 2.5-3 m subtend about 8 degrees: some 200 pixels in a 180 degree image of 384 pixels. Albedos are
// exact in half precision, the precision of material colors, so they arrive unchanged.
const kSideMarker: Marker = { name: "side80", direction: directionAt(80, 0), distance: 3, halfSize: 0.2, albedo: [0.875, 0.125, 0.125] };
const kRearMarker: Marker = {
    name: "rear100",
    direction: directionAt(100, 135),
    distance: 2.5,
    halfSize: 0.2,
    albedo: [0.125, 0.75, 0.25],
};
const kFrontMarker: Marker = { name: "front20", direction: directionAt(20, 270), distance: 3, halfSize: 0.2, albedo: [0.125, 0.25, 0.875] };
const kMarkers: readonly Marker[] = [kSideMarker, kRearMarker, kFrontMarker];
const kWallAlbedo: V3 = [0.5, 0.5, 0.5];

// Marker centroids against the projected marker centre: pixel quantization plus the slight asymmetry the lens
// distortion gives an 8 degree card.
const kCentroidTolerancePixels = 1;
// Nearest-texel positions on 512 pixel faces: up to ~0.75 of a 0.22 degree texel, plus float32 rounding.
const kRayAngleToleranceDegrees = 0.25;
// Nearest-texel positions (up to ~0.75 face texel off the pixel ray, ~1 cm on a wall 4 m away) against a bilinear
// read of the perspective render; silhouettes, where neither is meaningful, stay below the 3% allowance.
const kPositionMatchMetres = 0.02;

/** The marker's centre and corner frame: right x up = normal (towards the camera), as Scene meshes expect. */
function markerFrame(marker: Marker): { center: Vector3; right: Vector3; up: Vector3; normal: Vector3 } {
    const normal: Vector3 = [-marker.direction[0], -marker.direction[1], -marker.direction[2]];
    const center: Vector3 = [
        marker.direction[0] * marker.distance,
        marker.direction[1] * marker.distance,
        marker.direction[2] * marker.distance,
    ];
    const reference: Vector3 = Math.abs(normal[1]) > 0.9 ? [0, 0, -1] : [0, 1, 0];
    const right = normalize(cross(reference, normal));
    return { center, right, up: cross(normal, right), normal };
}

function cross(a: Vector3, b: Vector3): Vector3 {
    return [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
}

function normalize(v: Vector3): Vector3 {
    const length = Math.hypot(...v);
    return [v[0] / length, v[1] / length, v[2] / length];
}

/** A rectangle mesh centred at `center` spanning ±halfRight along `right` and ±halfUp along `up`, facing right x up. */
function rectangle(center: Vector3, right: Vector3, up: Vector3, halfRight: number, halfUp: number, materialID: number) {
    const normal = cross(right, up);
    const corner = (sx: number, sy: number) =>
        new float3(...([0, 1, 2].map((i) => center[i]! + sx * halfRight * right[i]! + sy * halfUp * up[i]!) as V3));
    const texCoords = [new float2(0, 0), new float2(1, 0), new float2(1, 1), new float2(0, 1)];
    const corners = [corner(-1, -1), corner(1, -1), corner(1, 1), corner(-1, 1)];
    return {
        vertices: corners.map((position, i) => ({
            position,
            normal: new float3(...normal),
            tangent: new float4(...right, 1),
            texCrd: texCoords[i]!,
        })),
        indices: new Uint32Array([0, 1, 2, 0, 2, 3]),
        materialID,
    };
}

/** A closed room around the origin (walls facing inwards) with the three markers; camera at the origin looking down -z. */
function makeRoomScene(device: Device): Scene {
    const [hx, hy, hz] = kRoomHalfSize;
    const walls = [
        rectangle([0, -hy, 0], [1, 0, 0], [0, 0, -1], hx, hz, 0), // floor
        rectangle([0, hy, 0], [1, 0, 0], [0, 0, 1], hx, hz, 0), // ceiling
        rectangle([hx, 0, 0], [0, 0, 1], [0, 1, 0], hz, hy, 0), // right wall
        rectangle([-hx, 0, 0], [0, 0, -1], [0, 1, 0], hz, hy, 0), // left wall
        rectangle([0, 0, -hz], [-1, 0, 0], [0, 1, 0], hx, hy, 0), // front wall
        rectangle([0, 0, hz], [1, 0, 0], [0, 1, 0], hx, hy, 0), // back wall
    ];
    const markers = kMarkers.map((marker, index) => {
        const frame = markerFrame(marker);
        return rectangle(frame.center, frame.right, frame.up, marker.halfSize, marker.halfSize, index + 1);
    });
    const materials = [kWallAlbedo, ...kMarkers.map((marker) => marker.albedo)].map((albedo) => ({
        // A211 p2: the reported diffuse albedo is the layered BSDF's (diffuse x (1 - dielectric specular albedo)); ior 1 removes the dielectric layer, so it equals the base colour.
        header: { ior: 1 },
        basic: { baseColor: new float4(albedo[0], albedo[1], albedo[2], 1), specular: new float4(0, 0.6, 0, 0) },
    }));
    const scene = new Scene(device, [...walls, ...markers], materials, [
        { type: LightType.Directional, dirW: new float3(0.3, -1, -0.2), intensity: new float3(2, 2, 2) },
    ]);
    scene.camera.setPosition(new float3(0, 0, 0));
    scene.camera.setTarget(new float3(0, 0, -1));
    scene.camera.setUpVector(new float3(0, 1, 0));
    scene.camera.setAspectRatio(1);
    return scene;
}

/** Unlit faces: albedo as color, so marker pixels have exactly the marker's albedo. */
const albedoFaceGraph: ViewGraphBuilder = (device, view) => {
    const graph = new RenderGraph(device, `WideAngleTest:${view.name}`);
    graph.addPass(createPass(device, "GBufferRaster", { samplePattern: "Center" }), "G");
    return graph;
};
const kAlbedoOutputs = { color: "G.diffuseOpacity", position: "G.posW" };

interface WideAngleImage {
    readonly color: Float32Array;
    readonly position: Float32Array;
    readonly width: number;
    readonly height: number;
}

/** A graph with one TrueWideAngleProjection "W" (albedo faces) of the given size; both outputs marked. */
function wideAngleGraph(device: Device, scene: Scene, properties: Record<string, PropertyValue>, width = kImageSize, height = kImageSize) {
    const pass = new TrueWideAngleProjection(device, new Properties({ faceResolution: kFaceResolution, ...properties }));
    pass.setViewGraph(albedoFaceGraph, kAlbedoOutputs);
    const graph = new RenderGraph(device, "WideAngleTest");
    graph.onResize(width, height);
    graph.addPass(pass, "W");
    graph.markOutput("W.dst");
    graph.markOutput("W.posW");
    graph.setScene(scene);
    return { graph, pass };
}

async function renderWideAngle(
    device: Device,
    scene: Scene,
    properties: Record<string, PropertyValue>,
    width = kImageSize,
    height = kImageSize,
): Promise<WideAngleImage> {
    const { graph, pass } = wideAngleGraph(device, scene, properties, width, height);
    graph.execute(device.renderContext);
    const image = {
        color: await read(device, graph.getOutput("W.dst")!),
        position: await read(device, graph.getOutput("W.posW")!),
        width,
        height,
    };
    pass.dispose(device.renderContext);
    return image;
}

/** A plain perspective render (GBufferRaster posW) with the scene camera at `fovYDegrees`. */
async function renderPerspective(device: Device, scene: Scene, fovYDegrees: number, size: number): Promise<Float32Array> {
    scene.camera.setFocalLength(fovYToFocalLength(fovYDegrees * kDegrees, scene.camera.getFrameHeight()));
    const graph = albedoFaceGraph(device, { name: "perspective", forward: [0, 0, -1], up: [0, 1, 0], fovYDegrees, aspectRatio: 1 }, 0);
    graph.onResize(size, size);
    graph.markOutput("G.posW");
    graph.setScene(scene);
    graph.execute(device.renderContext);
    return read(device, graph.getOutput("G.posW")!);
}

/** Whether a world position lies on the marker card. */
function onMarker(marker: Marker, x: number, y: number, z: number): boolean {
    const frame = markerFrame(marker);
    const offset: Vector3 = [x - frame.center[0], y - frame.center[1], z - frame.center[2]];
    const dot = (a: Vector3, b: Vector3) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
    const slack = 1e-3;
    return (
        Math.abs(dot(offset, frame.normal)) < slack &&
        Math.abs(dot(offset, frame.right)) <= marker.halfSize + slack &&
        Math.abs(dot(offset, frame.up)) <= marker.halfSize + slack
    );
}

/** Pixel count and centroid (pixel centres at +0.5) of the marker in a position image. */
function markerPixels(marker: Marker, positions: Float32Array, width: number): { count: number; centroid: [number, number] } {
    let count = 0;
    let sumX = 0;
    let sumY = 0;
    for (let pixel = 0; pixel < positions.length / 4; pixel++) {
        if (positions[pixel * 4 + 3] === 0) continue;
        if (!onMarker(marker, positions[pixel * 4]!, positions[pixel * 4 + 1]!, positions[pixel * 4 + 2]!)) continue;
        count++;
        sumX += (pixel % width) + 0.5;
        sumY += Math.floor(pixel / width) + 0.5;
    }
    return { count, centroid: [sumX / count, sumY / count] };
}

function settingsOf(projection: LensProjection, fieldOfViewDegrees: number, framing = FisheyeFraming.Circular): WideAngleSettings {
    return { projection, fieldOfViewDegrees, framing };
}

/** Largest angle, in degrees, between each covered pixel's ray (CPU reference) and the direction to its position. */
function maxRayAngleError(image: WideAngleImage, settings: WideAngleSettings): { maxErrorDegrees: number; checked: number } {
    let maxErrorDegrees = 0;
    let checked = 0;
    for (let y = 0; y < image.height; y++) {
        for (let x = 0; x < image.width; x++) {
            const pixel = y * image.width + x;
            const expected = pixelDirection(x + 0.5, y + 0.5, image.width, image.height, settings);
            if (!expected || image.position[pixel * 4 + 3] === 0) continue;
            const seen = normalize([image.position[pixel * 4]!, image.position[pixel * 4 + 1]!, image.position[pixel * 4 + 2]!]);
            const cosine = Math.min(1, seen[0] * expected[0] + seen[1] * expected[1] + seen[2] * expected[2]);
            maxErrorDegrees = Math.max(maxErrorDegrees, Math.acos(cosine) / kDegrees);
            checked++;
        }
    }
    return { maxErrorDegrees, checked };
}

/** Linear RGB to 8-bit sRGB-ish bytes with a soft shoulder, for PNG artifacts. */
function displayBytes(color: Float32Array): Uint8ClampedArray {
    const bytes = new Uint8ClampedArray(color.length);
    for (let i = 0; i < color.length; i++) bytes[i] = i % 4 === 3 ? 255 : 255 * Math.pow(1 - Math.exp(-color[i]!), 1 / 2.2);
    return bytes;
}

gpuTest("TrueWideAngleProjection.markersAppearAtPredictedRadius", async ({ device }) => {
    const scene = makeRoomScene(device);
    await warmUp(device, scene);

    // Control: a 60 degree perspective camera sees the front marker, but neither the 80 nor the 100 degree one.
    const perspective = await renderPerspective(device, scene, 60, kImageSize);
    expectEq(markerPixels(kFrontMarker, perspective, kImageSize).count > 0, true, "the perspective camera sees the front marker");
    expectEq(markerPixels(kSideMarker, perspective, kImageSize).count, 0, "the perspective camera cannot see the 80 degree marker");
    expectEq(markerPixels(kRearMarker, perspective, kImageSize).count, 0, "the perspective camera cannot see the 100 degree marker");

    const lenses: [LensProjection, number][] = [
        [LensProjection.Equidistant, 180],
        [LensProjection.Stereographic, 180],
        [LensProjection.Equisolid, 180],
        [LensProjection.Equidistant, 220],
        [LensProjection.Stereographic, 240],
    ];
    for (const [projection, fieldOfView] of lenses) {
        const label = `${LensProjection[projection]} ${fieldOfView}`;
        const settings = settingsOf(projection, fieldOfView);
        const image = await renderWideAngle(device, scene, { projection: LensProjection[projection], fieldOfView });
        for (const marker of kMarkers) {
            const predicted = directionPixel(marker.direction, kImageSize, kImageSize, settings);
            const { count, centroid } = markerPixels(marker, image.position, kImageSize);
            if (!predicted) {
                expectEq(count, 0, `${label}: ${marker.name} lies outside the field of view`);
                continue;
            }
            const error = Math.hypot(centroid[0] - predicted[0], centroid[1] - predicted[1]);
            const radius = Math.hypot(predicted[0] - kImageSize / 2, predicted[1] - kImageSize / 2);
            console.error(`# ${label}: ${marker.name} ${count} px at radius ${radius.toFixed(2)}, centroid error ${error.toFixed(3)} px`);
            expectEq(count > 50, true, `${label}: ${marker.name} is visible (${count} px)`);
            expectEq(
                error <= kCentroidTolerancePixels,
                true,
                `${label}: ${marker.name} centroid within ${kCentroidTolerancePixels} px of the prediction (error ${error})`,
            );
            // The marker's albedo arrives through the color path at its predicted centre.
            const centre = Math.floor(predicted[1]) * kImageSize + Math.floor(predicted[0]);
            const color = Array.from(image.color.subarray(centre * 4, centre * 4 + 3));
            expectEq(
                color.every((value, channel) => Math.abs(value - marker.albedo[channel]!) < 1e-6),
                true,
                `${label}: ${marker.name} color ${color}`,
            );
        }
        // Every pixel's ray, not only the markers: the direction to the position it shows is its lens ray.
        const rays = maxRayAngleError(image, settings);
        console.error(`# ${label}: max ray angle error ${rays.maxErrorDegrees.toFixed(4)} deg over ${rays.checked} px`);
        expectEq(
            rays.maxErrorDegrees <= kRayAngleToleranceDegrees,
            true,
            `${label}: every pixel looks along its lens ray (max error ${rays.maxErrorDegrees} deg)`,
        );
    }
});

gpuTest("TrueWideAngleProjection.equidistant90MatchesPerspectiveCentre", async ({ device }) => {
    const scene = makeRoomScene(device);
    await warmUp(device, scene);
    const size = 256;
    const half = size / 2;
    const perspective = await renderPerspective(device, scene, 90, size);
    const fisheye = await renderWideAngle(device, scene, { projection: "Equidistant", fieldOfView: 90 }, size, size);
    const rectilinear = await renderWideAngle(device, scene, { projection: "Rectilinear", fieldOfView: 90 }, size, size);

    /** The perspective render's position at continuous pixel coordinates (texel centres at +0.5), bilinearly. */
    const samplePerspective = (x: number, y: number): V3 => {
        const left = Math.min(size - 2, Math.max(0, Math.floor(x - 0.5)));
        const top = Math.min(size - 2, Math.max(0, Math.floor(y - 0.5)));
        const fx = Math.min(1, Math.max(0, x - 0.5 - left));
        const fy = Math.min(1, Math.max(0, y - 0.5 - top));
        const at = (column: number, row: number, axis: number) => perspective[(row * size + column) * 4 + axis]!;
        return [0, 1, 2].map(
            (axis) =>
                (1 - fy) * ((1 - fx) * at(left, top, axis) + fx * at(left + 1, top, axis)) +
                fy * ((1 - fx) * at(left, top + 1, axis) + fx * at(left + 1, top + 1, axis)),
        ) as V3;
    };
    /** Share of image-circle pixels whose position matches the perspective render at the point `map` gives. */
    const matchShare = (image: WideAngleImage, map: (radius: number) => number): number => {
        let matched = 0;
        let total = 0;
        for (let y = 0; y < size; y++) {
            for (let x = 0; x < size; x++) {
                const offsetX = x + 0.5 - half;
                const offsetY = half - (y + 0.5);
                const radius = Math.hypot(offsetX, offsetY) / half;
                if (radius > 1) continue;
                const scale = radius === 0 ? 1 : map(radius) / radius;
                const expected = samplePerspective(half + offsetX * scale, half - offsetY * scale);
                const a = (y * size + x) * 4;
                total++;
                const distance = Math.hypot(
                    image.position[a]! - expected[0],
                    image.position[a + 1]! - expected[1],
                    image.position[a + 2]! - expected[2],
                );
                if (distance <= kPositionMatchMetres) matched++;
            }
        }
        return matched / total;
    };
    // Equidistant: radius r is the angle r * 45 degrees, which a 90 degree perspective image shows at radius tan(theta).
    const equidistantRelation = (radius: number) => Math.tan(radius * 45 * kDegrees);
    const identity = (radius: number) => radius;
    const fisheyeShare = matchShare(fisheye, equidistantRelation);
    const fisheyeAsPerspective = matchShare(fisheye, identity);
    const rectilinearShare = matchShare(rectilinear, identity);
    console.error(
        `# 90 degree match shares: equidistant ${fisheyeShare.toFixed(4)}, equidistant read as perspective ${fisheyeAsPerspective.toFixed(4)}, rectilinear ${rectilinearShare.toFixed(4)}`,
    );
    expectEq(fisheyeShare >= 0.97, true, `equidistant image follows r = theta / 45 deg against the perspective render (${fisheyeShare})`);
    expectEq(
        fisheyeAsPerspective < 0.6,
        true,
        `negative control: the equidistant image is not a perspective image (${fisheyeAsPerspective})`,
    );
    expectEq(rectilinearShare >= 0.97, true, `rectilinear lens through the cube faces equals the perspective camera (${rectilinearShare})`);
});

gpuTest("TrueWideAngleProjection.imageCircleMasking", async ({ device }) => {
    const scene = makeRoomScene(device);
    await warmUp(device, scene);
    const [width, height] = [192, 128];
    const outsideColor = [1, 0, 1, 0.5];
    for (const [framing, fieldOfView] of [
        [FisheyeFraming.Circular, 180],
        [FisheyeFraming.Circular, 360],
        [FisheyeFraming.FullFrame, 180],
    ] as const) {
        const label = `${FisheyeFraming[framing]} ${fieldOfView}`;
        const settings = settingsOf(LensProjection.Equidistant, fieldOfView, framing);
        const image = await renderWideAngle(device, scene, { fieldOfView, framing: FisheyeFraming[framing], outsideColor }, width, height);
        let expectedOutside = 0;
        let mismatches = 0;
        for (let y = 0; y < height; y++) {
            for (let x = 0; x < width; x++) {
                const pixel = y * width + x;
                const outside = pixelDirection(x + 0.5, y + 0.5, width, height, settings) === null;
                const color = Array.from(image.color.subarray(pixel * 4, pixel * 4 + 4));
                const showsFill = color.every((value, channel) => value === outsideColor[channel]);
                // Inside, the closed room covers every ray: opaque albedo and a position.
                const insideValid = color[3] === 1 && image.position[pixel * 4 + 3] !== 0;
                if (outside) expectedOutside++;
                if (outside ? !showsFill || image.position[pixel * 4 + 3] !== 0 : !insideValid) mismatches++;
            }
        }
        console.error(`# ${label}: ${expectedOutside} pixels outside the image circle, ${mismatches} mismatches`);
        expectEq(mismatches, 0, `${label}: outside pixels show the fill without position, inside pixels show the room`);
        if (framing === FisheyeFraming.FullFrame) expectEq(expectedOutside, 0, `${label}: the full frame has no outside pixels`);
        else expectEq(expectedOutside > 0, true, `${label}: the circular frame masks its corners`);
    }
});

gpuTest("TrueWideAngleProjection.deterministic", async ({ device }) => {
    const scene = makeRoomScene(device);
    await warmUp(device, scene);
    const properties = { projection: "Stereographic", fieldOfView: 200 };
    const { graph, pass } = wideAngleGraph(device, scene, properties);
    graph.execute(device.renderContext);
    const first = await read(device, graph.getOutput("W.dst")!);
    graph.execute(device.renderContext);
    const repeated = await read(device, graph.getOutput("W.dst")!);
    pass.dispose(device.renderContext);
    graph.execute(device.renderContext);
    const afterDispose = await read(device, graph.getOutput("W.dst")!);
    const fresh = await renderWideAngle(device, scene, properties);
    expectEq(bitwiseEqual(first, repeated), true, "the same frame twice");
    expectEq(bitwiseEqual(first, afterDispose), true, "after dispose and re-render");
    expectEq(bitwiseEqual(first, fresh.color), true, "a new pass instance");
    pass.dispose(device.renderContext);
});

gpuTest("TrueWideAngleProjection.mainCameraAndOuterGraphUnchanged", async ({ device }) => {
    // Lockstep: the same moving camera in two identical scenes, the wide-angle pass in only one of the graphs.
    const scenes = [makeRoomScene(device), makeRoomScene(device)];
    for (const scene of scenes) await warmUp(device, scene);
    const graphs = scenes.map((scene, index) => {
        const graph = new RenderGraph(device, `WideAngleOuter${index}`);
        graph.onResize(128, 128);
        if (index === 0) {
            const pass = new TrueWideAngleProjection(device, new Properties({ faceResolution: 128 }));
            pass.setViewGraph(albedoFaceGraph, kAlbedoOutputs);
            graph.addPass(pass, "W");
            graph.markOutput("W.dst");
        }
        graph.addPass(createPass(device, "GBufferRaster", { samplePattern: "Halton" }), "G");
        graph.markOutput("G.posW");
        graph.markOutput("G.mvec");
        graph.setScene(scene);
        return graph;
    });
    for (let frame = 0; frame < 3; frame++) {
        // Moving sideways and turning.
        const x = 0.1 * frame;
        for (const scene of scenes) {
            scene.camera.setPosition(new float3(x, 0, 0));
            scene.camera.setTarget(new float3(x + 0.2 * frame, 0, -1));
        }
        graphs.forEach((graph) => graph.execute(device.renderContext));
        for (const output of ["G.posW", "G.mvec"]) {
            const [withPass, without] = [
                await read(device, graphs[0]!.getOutput(output)!),
                await read(device, graphs[1]!.getOutput(output)!),
            ];
            expectEq(bitwiseEqual(withPass, without), true, `frame ${frame}: ${output} unaffected by the wide-angle pass`);
        }
        const state = (scene: Scene) =>
            JSON.stringify({ data: scene.camera.getData(), epoch: scene.camera.historyEpoch, key: scene.camera.getChangeKey() });
        expectEq(state(scenes[0]!), state(scenes[1]!), `frame ${frame}: main camera state`);
    }
    (graphs[0]!.getPass("W") as TrueWideAngleProjection).dispose(device.renderContext);
});

gpuTest("TrueWideAngleProjection.resourcesAndFaceResolution", async ({ device }) => {
    const scene = makeRoomScene(device);
    await warmUp(device, scene);
    const { graph, pass } = wideAngleGraph(device, scene, { faceResolution: 64 });
    expectEq(pass.allocatedBytes, 0, "nothing allocated before the first execute");
    graph.execute(device.renderContext);
    // Per face: posW (16) + diffuseOpacity (16) + depth (4) bytes per pixel in the face graph, plus color and posW arrays (32).
    const bytesPerFacePixel = 16 + 16 + 4 + 32;
    expectEq(pass.allocatedBytes, 6 * 64 * 64 * bytesPerFacePixel, "face graphs plus face arrays");
    expectEq(pass.faces!.width, 64, "face resolution");

    pass.setProperties(new Properties({ faceResolution: 96 }));
    graph.execute(device.renderContext);
    expectEq(pass.faces!.width, 96, "a new face resolution rebuilds the faces");
    expectEq(pass.allocatedBytes, 6 * 96 * 96 * bytesPerFacePixel, "only the new faces are owned");

    pass.setProperties(new Properties({ faceResolution: 1024, viewBudgetMiB: 1 }));
    let message = "";
    try {
        graph.execute(device.renderContext);
    } catch (error) {
        message = (error as Error).message;
    }
    expectEq(/exceeding maxBytes/.test(message), true, `over-budget faces rejected (${message})`);
    expectEq(pass.allocatedBytes, 0, "nothing left allocated after the rejection");
    expectEq(scene.hasCameraOverride(), false, "no camera override left active");

    pass.setProperties(new Properties({ faceResolution: 64, viewBudgetMiB: 64 }));
    graph.execute(device.renderContext);
    pass.dispose(device.renderContext);
    expectEq(pass.allocatedBytes, 0, "dispose releases everything");
});

gpuTest("TrueWideAngleProjection.propertiesValidatedAtomically", async ({ device }) => {
    const pass = new TrueWideAngleProjection(device, new Properties({ projection: "Equisolid", fieldOfView: 200, framing: "FullFrame" }));
    const before = JSON.stringify(pass.getProperties().toJSON());
    const expected = {
        projection: "Equisolid",
        fieldOfView: 200,
        framing: "FullFrame",
        faceResolution: 512,
        outsideColor: [0, 0, 0, 1],
        viewBudgetMiB: 1024,
    };
    expectEq(pass.getProperties().toJSON(), expected, "properties by name");
    pass.setProperties(pass.getProperties());
    expectEq(JSON.stringify(pass.getProperties().toJSON()), before, "getProperties round-trips");
    const cases: [Record<string, unknown>, RegExp][] = [
        [{ projection: "Orthographic" }, /'projection' must be one of Equidistant, Stereographic, Equisolid, Rectilinear/],
        [{ projection: "Rectilinear" }, /'fieldOfView' must be a number in \[1, 160\]/],
        [{ fieldOfView: 361 }, /'fieldOfView'/],
        [{ projection: "Stereographic", fieldOfView: 310 }, /\[1, 300\]/],
        [{ framing: "Square" }, /'framing' must be one of Circular, FullFrame/],
        [{ faceResolution: 100.5 }, /'faceResolution' must be an integer/],
        [{ faceResolution: 8 }, /\[16, 4096\]/],
        [{ outsideColor: [0, 0, 0] }, /'outsideColor' must be four non-negative numbers/],
        [{ viewBudgetMiB: 0 }, /'viewBudgetMiB'/],
        [{ fieldOfView: 120, zoom: 2 }, /unknown property 'zoom'/],
    ];
    for (const [update, pattern] of cases) {
        let message = "";
        try {
            pass.setProperties(new Properties(update as Record<string, never>));
        } catch (error) {
            message = (error as Error).message;
        }
        expectEq(pattern.test(message), true, `${JSON.stringify(update)} rejected (${message})`);
        expectEq(JSON.stringify(pass.getProperties().toJSON()), before, `${JSON.stringify(update)} leaves the previous state`);
    }
    let graphMessage = "";
    try {
        pass.setViewGraph(albedoFaceGraph, { color: "diffuseOpacity", position: "G.posW" });
    } catch (error) {
        graphMessage = (error as Error).message;
    }
    expectEq(/"Pass.field"/.test(graphMessage), true, `invalid face graph output rejected (${graphMessage})`);
    const created = createPass(device, "TrueWideAngleProjection", { projection: "Rectilinear", fieldOfView: 120 });
    expectEq(created.getProperties().toJSON()["projection"], "Rectilinear", "registered pass created by name");
});

gpuTest("TrueWideAngleProjection.defaultLitFactoryRendersForwardGraph", async ({ device }) => {
    const scene = makeScene(device, [0.3, 0.35, 0.45], { pos: [0.3, 0.5, 1.4], target: [0, 0.6, -1] });
    const pass = createPass(device, "TrueWideAngleProjection", { faceResolution: 64, fieldOfView: 120 });
    const graph = new RenderGraph(device, "WideAngleForwardFactory");
    graph.onResize(64, 64);
    graph.addPass(pass, "W");
    graph.markOutput("W.dst");
    graph.setScene(scene);
    graph.execute(device.renderContext);
    const color = await read(device, graph.getOutput("W.dst")!);
    expectEq(color.some((value, i) => i % 4 !== 3 && value > 0.05), true, "built-in face graph produces lit color");
    (pass as TrueWideAngleProjection).dispose(device.renderContext);
});

gpuTest("TrueWideAngleProjection.galleryArtifacts", async ({ device }) => {
    // The stylization scene (floor, two boxes, sky) seen from just above the floor near the boxes, lit by the default
    // face graph (GBufferRaster + DeferredLighting with ray-traced shadows).
    const scene = makeScene(device, [0.3, 0.35, 0.45], { pos: [0.3, 0.5, 1.4], target: [0, 0.6, -1] });
    await warmUp(device, scene);
    const size = 384;
    const shots: [string, Record<string, PropertyValue>][] = [
        ["equidistant-180", { projection: "Equidistant", fieldOfView: 180 }],
        ["equidistant-220", { projection: "Equidistant", fieldOfView: 220 }],
        ["stereographic-180-fullframe", { projection: "Stereographic", fieldOfView: 180, framing: "FullFrame" }],
        ["rectilinear-120", { projection: "Rectilinear", fieldOfView: 120, framing: "FullFrame" }],
    ];
    for (const [name, properties] of shots) {
        const pass = new TrueWideAngleProjection(device, new Properties(properties));
        const graph = new RenderGraph(device, `WideAngleGallery-${name}`);
        graph.onResize(size, size);
        graph.addPass(pass, "W");
        graph.markOutput("W.dst");
        graph.setScene(scene);
        graph.execute(device.renderContext);
        const color = await read(device, graph.getOutput("W.dst")!);
        let lit = 0;
        for (let i = 0; i < color.length; i += 4) if (color[i]! + color[i + 1]! + color[i + 2]! > 0) lit++;
        expectEq(lit > 0.5 * size * size, true, `${name}: the lit faces show the scene (${lit} px)`);
        await saveArtifact(`true-wide-angle-${name}`, displayBytes(color), size, size, false);

        // Cost: six face graphs plus the assembly, timed over a few frames after the first (shader compilation).
        const frames = 4;
        const start = performance.now();
        for (let frame = 0; frame < frames; frame++) graph.execute(device.renderContext);
        device.renderContext.submit();
        await device.gpuDevice.queue.onSubmittedWorkDone();
        console.error(
            `# ${name}: ${((performance.now() - start) / frames).toFixed(2)} ms per frame (six 512^2 faces, ${size}^2 output, CPU + GPU wall time)`,
        );
        pass.dispose(device.renderContext);
    }
    // The same camera as an ordinary 60 degree perspective render, for comparison.
    scene.camera.setFocalLength(fovYToFocalLength(60 * kDegrees, scene.camera.getFrameHeight()));
    const perspective = new RenderGraph(device, "WideAngleGallery-perspective");
    perspective.onResize(size, size);
    perspective.addPass(createPass(device, "GBufferRaster", { samplePattern: "Center" }), "G");
    perspective.addPass(createPass(device, "EnvPrefilterPass", { resolution: 256, mipLevels: 6, sampleCount: 256, updatePolicy: "OnChange" }), "Env");
    perspective.addPass(createPass(device, "DeferredLighting", { shadowMode: "RayTraced" }), "L");
    perspective.addEdge("Env.envPrefiltered", "L.envPrefiltered");
    perspective.addEdge("Env.envIrradianceSH", "L.envIrradianceSH");
    perspective.addEdge("G.vbuffer", "L.vbuffer");
    perspective.addPass(createPass(device, "SkyVisibility", { brdf: "Material" }), "Sky");
    perspective.addEdge("G.vbuffer", "Sky.vbuffer");
    perspective.addEdge("G.viewW", "Sky.viewW");
    perspective.addEdge("Sky.skyIndirect", "L.skyIndirect");
    perspective.addEdge("G.viewW", "L.viewW");
    perspective.markOutput("L.color");
    perspective.setScene(scene);
    perspective.execute(device.renderContext);
    await saveArtifact(
        "true-wide-angle-perspective-60",
        displayBytes(await read(device, perspective.getOutput("L.color")!)),
        size,
        size,
        false,
    );
});
