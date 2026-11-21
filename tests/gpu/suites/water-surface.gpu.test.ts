/**
 * WaterSurface tests on the stylize test scene (floor at y = 0, box A 1 m and box B 1.6 m tall) with a water plane at
 * y = 0.5, so both boxes stick out of the water. GBufferRaster's albedo stands in for the lit scene colour. Every
 * expectation is computed on the CPU from the camera rays and the G-buffer readback, from the documented model rather
 * than from the shader:
 *  - per-pixel ray-plane intersection (view depth, hit position, mask, which pixels the water covers);
 *  - Schlick Fresnel at water IOR 1.33 at near-normal and grazing incidence (sky colour and constant env map);
 *  - a box above the water occludes it bit for bit, the submerged part and the floor get the Beer-Lambert tint,
 *    shore fade and foam;
 *  - Gerstner wave height and normal at the hit's (x, z, t); the fixed-point hit on the displaced surface;
 *  - Ripples slopes bend the normal by Ripples' formula, both from a synthetic slope image and from a live Ripples node
 *    fed by the water's own hit positions;
 *  - amplitude 0 + opacity 0 is the identity, fresh graphs repeat bitwise, cold = consecutive, invalid updates are
 *    rejected atomically.
 */

import {
    Properties,
    ResourceBindFlags,
    ResourceFormat,
    float3,
    type Device,
    type RenderGraph,
    type Scene,
    type Texture,
} from "@web-falcor/falcor";
import { WaterSurface, kDefaultWaterSurfaceSettings } from "@web-falcor/render-passes";
import { expectEq, gpuTest, saveArtifact } from "../harness/registry.js";
import { buildGraph, coldVsConsecutive, warmUp } from "./fx-helpers.js";
import { bitwiseEqual, kSize, log, makeScene, read, type PassDecl, type V3 } from "./stylize-helpers.js";

const kLevel = 0.5;
const kUp: V3 = [0, 1, 0];
// ripplesBasis([0, 1, 0]): tangent = +x, bitangent = -z.
const kTangent: V3 = [1, 0, 0];
const kBitangent: V3 = [0, 0, -1];
// Mirrors kNoDepth in WaterSurface.cs.slang (DepthComposite's "no depth" value), as stored in float32.
const kNoDepth = Math.fround(3.4e38);
// Schlick normal-incidence reflectance of water: ((1.33 - 1) / (1.33 + 1))^2.
const kWaterF0 = (0.33 / 2.33) ** 2;
// Pixels whose scene point lies this close (relative) to the plane hit are left out of the classification checks:
// float32 rounding may put them on either side of the depth test.
const kDepthTieTolerance = 1e-4;
// Float32 shading against a float64 reference: a few ulps of the inputs times the largest derivative of the model.
const kShadingTolerance = 2e-4;
// Sine of the steepest-ray threshold of the fixed-point comparison (27 degrees below the horizon).
const kSteepRay = 0.45;
const kOutputs = ["W.dst", "W.mask", "W.viewDepth", "W.waterNormW", "W.waterPosW", "G.diffuseOpacity"];

// Half the water's edge: a 40 m square around the origin, larger than the 12 m floor.
const kHalfExtent = 20;

/** Flat water at y = 0.5, no shore effects, so only the tested term is active. */
const kFlatWater: Record<string, unknown> = {
    height: kLevel,
    extent: [2 * kHalfExtent, 2 * kHalfExtent],
    waveSource: "Explicit",
    waves: [],
    shoreFadeDepth: 0,
    foamDepth: 0,
};

/** Three authored waves: Gerstner (steep) and sine waves of different lengths and headings. */
const kAuthoredWaves = [
    { wavelength: 1.7, amplitude: 0.03, direction: [1, 0, 0.3], speed: 1.2, steepness: 0.4, phase: 0.3 },
    { wavelength: 0.9, amplitude: 0.015, direction: [-0.4, 0, 1], speed: 0.8, steepness: 0.6, phase: 1.1 },
    { wavelength: 3.1, amplitude: 0.05, direction: [0.7, 0, -0.7], speed: 2.2, steepness: 0, phase: 2 },
];

// ---------------------------------------------------------------------------------------------------------------------
// CPU reference
// ---------------------------------------------------------------------------------------------------------------------

/** The camera as the pass reads it: pixel ray = ndc.x U + ndc.y V + W from the camera position. */
interface RayCamera {
    readonly origin: V3;
    readonly u: V3;
    readonly v: V3;
    readonly w: V3;
}

function rayCamera(scene: Scene): RayCamera {
    const data = scene.camera.getData();
    const vector = (value: { x: number; y: number; z: number }): V3 => [value.x, value.y, value.z];
    return { origin: vector(data.posW), u: vector(data.cameraU), v: vector(data.cameraV), w: vector(data.cameraW) };
}

/** Unit direction of the pixel-centre ray. */
function pixelRay(camera: RayCamera, pixel: number): V3 {
    const x = pixel % kSize;
    const y = Math.floor(pixel / kSize);
    const ndcX = (2 * (x + 0.5)) / kSize - 1;
    const ndcY = 1 - (2 * (y + 0.5)) / kSize;
    return normalize([0, 1, 2].map((axis) => ndcX * camera.u[axis]! + ndcY * camera.v[axis]! + camera.w[axis]!) as V3);
}

/** A wave in the pass's planar frame (wavenumber, unit planar direction), as documented in WaterWaves.ts. */
interface ReferenceWave {
    readonly direction: [number, number];
    readonly wavenumber: number;
    readonly amplitude: number;
    readonly speed: number;
    readonly steepness: number;
    readonly phase: number;
}

function referenceWaves(authored: typeof kAuthoredWaves): ReferenceWave[] {
    return authored.map((wave) => {
        const planar = [dot(wave.direction as V3, kTangent), dot(wave.direction as V3, kBitangent)];
        const length = Math.hypot(planar[0]!, planar[1]!);
        return {
            direction: [planar[0]! / length, planar[1]! / length],
            wavenumber: (2 * Math.PI) / wave.wavelength,
            amplitude: wave.amplitude,
            speed: wave.speed,
            steepness: wave.steepness,
            phase: wave.phase,
        };
    });
}

/** Gerstner height and normal at world position (x, z) and time t. */
function referenceSurface(waves: readonly ReferenceWave[], position: V3, time: number): { height: number; normal: V3 } {
    const planar = [dot(position, kTangent), dot(position, kBitangent)];
    let height = 0;
    let upTerm = 1;
    let slope: [number, number] = [0, 0];
    for (const wave of waves) {
        const theta = wave.wavenumber * (wave.direction[0] * planar[0]! + wave.direction[1] * planar[1]! - wave.speed * time) + wave.phase;
        const steepSlope = wave.wavenumber * wave.amplitude;
        height += wave.amplitude * Math.sin(theta);
        upTerm -= wave.steepness * steepSlope * Math.sin(theta);
        slope = [slope[0] + steepSlope * Math.cos(theta) * wave.direction[0], slope[1] + steepSlope * Math.cos(theta) * wave.direction[1]];
    }
    const normal = [0, 1, 2].map((axis) => kUp[axis]! * upTerm - kTangent[axis]! * slope[0] - kBitangent[axis]! * slope[1]) as V3;
    return { height, normal: normalize(normal) };
}

/** Distance along the ray to the mean plane y = level (null when the ray does not reach it from above). */
function planeDistance(camera: RayCamera, direction: V3, level = kLevel): number | null {
    if (!(direction[1] < 0) || !(camera.origin[1] > level)) return null;
    return (level - camera.origin[1]) / direction[1];
}

/** Distance along the ray to the flat water: the mean plane hit, if it lies inside the extent. */
function waterDistance(camera: RayCamera, direction: V3): number | null {
    const distance = planeDistance(camera, direction);
    if (distance === null) return null;
    const x = camera.origin[0] + distance * direction[0];
    const z = camera.origin[2] + distance * direction[2];
    return Math.abs(x) <= kHalfExtent && Math.abs(z) <= kHalfExtent ? distance : null;
}

/** True when the plane hit lies on the extent's border, where float32 rounding decides inside or outside. */
function extentTie(camera: RayCamera, direction: V3): boolean {
    const distance = planeDistance(camera, direction);
    if (distance === null) return false;
    const x = camera.origin[0] + distance * direction[0];
    const z = camera.origin[2] + distance * direction[2];
    return Math.abs(Math.abs(x) - kHalfExtent) < 1e-3 || Math.abs(Math.abs(z) - kHalfExtent) < 1e-3;
}

/** Schlick Fresnel at the water's F0. */
function fresnel(cosine: number): number {
    const clamped = Math.min(Math.max(cosine, 0), 1);
    return kWaterF0 + (1 - kWaterF0) * Math.pow(1 - clamped, 5);
}

/** Distance from the camera to the scene point of a pixel (kNoDepth without geometry). */
function sceneDistance(camera: RayCamera, position: Float32Array, pixel: number): number {
    if (position[pixel * 4 + 3] === 0) return kNoDepth;
    return Math.hypot(...([0, 1, 2].map((axis) => position[pixel * 4 + axis]! - camera.origin[axis]!) as V3));
}

/** Water shading of a flat surface (the full documented model with N = up). Null where the pixel shows no water. */
interface FlatShading {
    readonly sky: V3;
    readonly absorption: V3;
    readonly shallowTint: V3;
    readonly deepColour: V3;
    readonly shoreFadeDepth: number;
    readonly foamDepth: number;
    readonly foamIntensity: number;
    readonly foamColour: V3;
}

function referenceFlatPixel(
    camera: RayCamera,
    shading: FlatShading,
    color: Float32Array,
    position: Float32Array,
    pixel: number,
): V3 | null {
    const direction = pixelRay(camera, pixel);
    const distance = waterDistance(camera, direction);
    const scene = sceneDistance(camera, position, pixel);
    if (distance === null || distance >= scene) return null;
    const verticalDepth = position[pixel * 4 + 3] === 0 ? kNoDepth : kLevel - position[pixel * 4 + 1]!;
    const pathLength = scene - distance;
    const reflectance = fresnel(-direction[1]);
    const foam = shading.foamDepth > 0 ? shading.foamIntensity * (1 - clamp01(verticalDepth / shading.foamDepth)) : 0;
    const coverage = shading.shoreFadeDepth > 0 ? clamp01(verticalDepth / shading.shoreFadeDepth) : verticalDepth > 0 ? 1 : 0;
    return [0, 1, 2].map((channel) => {
        const transmittance = Math.exp(-shading.absorption[channel]! * pathLength);
        const refraction =
            shading.shallowTint[channel]! * color[pixel * 4 + channel]! * transmittance +
            shading.deepColour[channel]! * (1 - transmittance);
        let water = reflectance * shading.sky[channel]! + (1 - reflectance) * refraction;
        water += (shading.foamColour[channel]! - water) * foam;
        return color[pixel * 4 + channel]! * (1 - coverage) + water * coverage;
    }) as V3;
}

// ---------------------------------------------------------------------------------------------------------------------
// Graph fixtures
// ---------------------------------------------------------------------------------------------------------------------

/** GBufferRaster "G" -> WaterSurface "W" (albedo as colour), plus optional extra passes and edges. */
function waterGraph(
    device: Device,
    scene: Scene,
    properties: Record<string, unknown>,
    outputs: string[] = kOutputs,
    extraPasses: PassDecl[] = [],
    extraEdges: [string, string][] = [],
    inputs: Record<string, Texture> = {},
): RenderGraph {
    const edges: [string, string][] = [["G.diffuseOpacity", "W.color"], ["G.posW", "W.posW"], ...extraEdges];
    return buildGraph(device, scene, [...extraPasses, ["WaterSurface", "W", properties]], edges, outputs, kSize, kSize, inputs);
}

/** Readbacks of one frame (the scalar outputs widened to float). */
interface WaterFrame {
    readonly destination: Float32Array;
    readonly mask: Float32Array;
    readonly viewDepth: Float32Array;
    readonly normal: Float32Array;
    readonly hit: Float32Array;
    readonly color: Float32Array;
    readonly position: Float32Array;
}

async function readFrame(device: Device, graph: RenderGraph): Promise<WaterFrame> {
    const output = (name: string): Texture => graph.getOutput(name)!;
    const maskBytes = await device.renderContext.readTextureSubresource(output("W.mask"));
    return {
        destination: await read(device, output("W.dst")),
        mask: Float32Array.from(maskBytes, (value) => value / 255),
        viewDepth: await read(device, output("W.viewDepth")),
        normal: await read(device, output("W.waterNormW")),
        hit: await read(device, output("W.waterPosW")),
        color: await read(device, output("G.diffuseOpacity")),
        position: await read(device, output("G.posW")),
    };
}

async function renderFrame(device: Device, scene: Scene, properties: Record<string, unknown>): Promise<WaterFrame> {
    const graph = waterGraph(device, scene, properties);
    graph.execute(device.renderContext);
    return readFrame(device, graph);
}

/** Pose the camera (y up, square frame) and mark a cut. */
function placeCamera(scene: Scene, position: V3, target: V3): void {
    scene.camera.setPosition(new float3(...position));
    scene.camera.setTarget(new float3(...target));
    scene.camera.setUpVector(new float3(0, 1, 0));
    scene.camera.setAspectRatio(1);
    scene.camera.resetHistory();
}

function pixelRgba(buffer: Float32Array, pixel: number): Float32Array {
    return buffer.subarray(pixel * 4, pixel * 4 + 4);
}

function isWater(frame: WaterFrame, pixel: number): boolean {
    return frame.hit[pixel * 4 + 3] === 1;
}

/** True when the scene point and the plane hit (or the extent border) are too close to call on the CPU. */
function depthTie(camera: RayCamera, frame: WaterFrame, pixel: number): boolean {
    if (extentTie(camera, pixelRay(camera, pixel))) return true;
    const distance = planeDistance(camera, pixelRay(camera, pixel));
    if (distance === null) return false;
    return Math.abs(sceneDistance(camera, frame.position, pixel) - distance) <= kDepthTieTolerance * distance;
}

async function saveRgb(name: string, buffer: Float32Array): Promise<void> {
    const bytes = Array.from(buffer, (value) => Math.round(255 * Math.pow(clamp01(value), 1 / 2.2)));
    await saveArtifact(name, bytes, kSize, kSize, false);
}

// ---------------------------------------------------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------------------------------------------------

gpuTest("WaterSurface.flatPlaneIntersectionMatchesCpu", async ({ device }) => {
    const scene = makeScene(device);
    await warmUp(device, scene);
    const camera = rayCamera(scene);
    const forward = normalize(camera.w);
    const frame = await renderFrame(device, scene, kFlatWater);

    let water = 0;
    let classified = 0;
    let classificationErrors = 0;
    let depthError = 0;
    let hitError = 0;
    let dryCopies = 0;
    let dry = 0;
    for (let pixel = 0; pixel < kSize * kSize; pixel++) {
        if (depthTie(camera, frame, pixel)) continue;
        classified++;
        const direction = pixelRay(camera, pixel);
        const distance = waterDistance(camera, direction);
        const expectWater = distance !== null && distance < sceneDistance(camera, frame.position, pixel);
        if (expectWater !== isWater(frame, pixel)) classificationErrors++;
        if (!expectWater) {
            dry++;
            const untouched =
                bitwiseEqual(pixelRgba(frame.destination, pixel), pixelRgba(frame.color, pixel)) &&
                frame.mask[pixel] === 0 &&
                frame.viewDepth[pixel] === kNoDepth;
            if (untouched) dryCopies++;
            continue;
        }
        water++;
        const hit = [0, 1, 2].map((axis) => camera.origin[axis]! + distance! * direction[axis]!) as V3;
        const viewDepth = dot(sub(hit, camera.origin), forward);
        depthError = Math.max(depthError, Math.abs(frame.viewDepth[pixel]! - viewDepth) / viewDepth);
        for (let axis = 0; axis < 3; axis++) hitError = Math.max(hitError, Math.abs(frame.hit[pixel * 4 + axis]! - hit[axis]!));
        if (frame.mask[pixel] !== 1) classificationErrors++;
    }
    log(
        `WaterSurface flat plane: ${classified} px classified (${water} water, ${dry} dry), ${classificationErrors} disagreements; ` +
            `view depth max rel err ${depthError.toExponential(2)}, hit max abs err ${hitError.toExponential(2)}; dry px copied ${dryCopies}/${dry}`,
    );
    expectEq(water > 0.3 * kSize * kSize && dry > 0.1 * kSize * kSize, true, "the view shows water and dry pixels");
    expectEq(classificationErrors, 0, "water exactly where the plane is in front of the scene (mask 1 there)");
    expectEq(depthError < 1e-5, true, "view depth = CPU ray-plane view depth (rel 1e-5)");
    expectEq(hitError < 1e-4, true, "hit position = CPU ray-plane hit (1e-4 world units)");
    expectEq(dryCopies, dry, "dry pixels copy the colour bit for bit, mask 0, view depth 3.4e38");
});

gpuTest("WaterSurface.fresnelMatchesSchlickAtNormalAndGrazing", async ({ device }) => {
    // Sky 1, an opaque-black water body (absorption 1e4 / m, deep colour 0): the output is F itself.
    const properties = { ...kFlatWater, skyColour: [1, 1, 1], absorption: [1e4, 1e4, 1e4], deepColour: [0, 0, 0] };
    const poses: { name: string; position: V3; target: V3 }[] = [
        { name: "near-normal", position: [0.2, 6, 0.5], target: [0, 0, 0] },
        { name: "grazing", position: [0, 0.62, 5.8], target: [0, 0.5, -6] },
    ];
    const scene = makeScene(device);
    await warmUp(device, scene);
    const results: string[] = [];
    let worstError = 0;
    // F at the steepest pixel of each pose and at its most grazing pixel.
    const atSteepest: number[] = [];
    const atGrazing: number[] = [];
    for (const pose of poses) {
        placeCamera(scene, pose.position, pose.target);
        const camera = rayCamera(scene);
        const frame = await renderFrame(device, scene, properties);
        let count = 0;
        let error = 0;
        let minimumCosine = 1;
        let maximumCosine = 0;
        let smallestCosineFresnel = 0;
        let largestCosineFresnel = 1;
        for (let pixel = 0; pixel < kSize * kSize; pixel++) {
            if (!isWater(frame, pixel)) continue;
            const distance = planeDistance(camera, pixelRay(camera, pixel))!;
            // The water must be opaque here: at least 1 cm of water path (exp(-100) is 0 in float32).
            if (sceneDistance(camera, frame.position, pixel) - distance < 0.01) continue;
            const cosine = -pixelRay(camera, pixel)[1];
            const expected = fresnel(cosine);
            error = Math.max(error, Math.abs(frame.destination[pixel * 4]! - expected));
            if (cosine < minimumCosine) {
                minimumCosine = cosine;
                smallestCosineFresnel = frame.destination[pixel * 4]!;
            }
            if (cosine > maximumCosine) {
                maximumCosine = cosine;
                largestCosineFresnel = frame.destination[pixel * 4]!;
            }
            count++;
        }
        worstError = Math.max(worstError, error);
        atSteepest.push(largestCosineFresnel);
        atGrazing.push(smallestCosineFresnel);
        results.push(
            `${pose.name}: ${count} px, cos ${minimumCosine.toFixed(4)}..${maximumCosine.toFixed(4)}, max err ${error.toExponential(2)}`,
        );
        expectEq(count > 1000, true, `${pose.name}: the water fills the view`);
    }
    log(
        `WaterSurface Fresnel (F0 ${kWaterF0.toFixed(6)}): ${results.join("; ")}; F at the steepest near-normal pixel ${atSteepest[0]!.toFixed(5)}, at the most grazing pixel ${atGrazing[1]!.toFixed(4)}`,
    );
    expectEq(worstError < kShadingTolerance, true, "F = Schlick(F0 = 0.0201, cos) per pixel");
    expectEq(Math.abs(atSteepest[0]! - kWaterF0) < 1e-3, true, "near-normal incidence reflects about 2 %");
    expectEq(atGrazing[1]! > 0.5, true, "grazing incidence reflects most of the light");

    // The env map in the reflected direction: a constant env map gives F x env colour.
    const sky: V3 = [0.3, 0.5, 0.9];
    const envScene = makeScene(device, sky);
    await warmUp(device, envScene);
    const camera = rayCamera(envScene);
    const frame = await renderFrame(device, envScene, { ...properties, reflectionSource: "EnvMap", skyColour: [0, 0, 0] });
    let envError = 0;
    let envPixels = 0;
    for (let pixel = 0; pixel < kSize * kSize; pixel++) {
        if (!isWater(frame, pixel)) continue;
        const distance = planeDistance(camera, pixelRay(camera, pixel))!;
        if (sceneDistance(camera, frame.position, pixel) - distance < 0.01) continue;
        const reflectance = fresnel(-pixelRay(camera, pixel)[1]);
        for (let channel = 0; channel < 3; channel++) {
            envError = Math.max(envError, Math.abs(frame.destination[pixel * 4 + channel]! - reflectance * sky[channel]!));
        }
        envPixels++;
    }
    log(`WaterSurface env-map reflection: ${envPixels} px, max err vs F x env ${envError.toExponential(2)}`);
    expectEq(envPixels > 1000 && envError < kShadingTolerance, true, "env-map reflection = F x env radiance");
});

gpuTest("WaterSurface.boxOccludesWaterAndSubmergedPartIsTinted", async ({ device }) => {
    const shading: FlatShading = {
        sky: [0.6, 0.7, 0.9],
        absorption: [1.5, 0.6, 0.2],
        shallowTint: [0.9, 1, 0.95],
        deepColour: [0.02, 0.1, 0.15],
        shoreFadeDepth: 0.08,
        foamDepth: 0.15,
        foamIntensity: 0.5,
        foamColour: [1, 1, 1],
    };
    const properties = {
        ...kFlatWater,
        skyColour: shading.sky,
        absorption: shading.absorption,
        shallowTint: shading.shallowTint,
        deepColour: shading.deepColour,
        shoreFadeDepth: shading.shoreFadeDepth,
        foamDepth: shading.foamDepth,
        foamIntensity: shading.foamIntensity,
        foamColour: shading.foamColour,
    };
    const scene = makeScene(device);
    await warmUp(device, scene);
    const camera = rayCamera(scene);
    const frame = await renderFrame(device, scene, properties);
    await saveRgb("water-surface-boxes", frame.destination);

    // Box A spans x in [-1.2, -0.2], z in [-0.6, 0.4]; its faces are the pixels whose scene point lies on it.
    const onBoxA = (pixel: number): boolean => {
        const [x, , z] = [frame.position[pixel * 4]!, frame.position[pixel * 4 + 1]!, frame.position[pixel * 4 + 2]!];
        return frame.position[pixel * 4 + 3] !== 0 && x > -1.2 - 1e-3 && x < -0.2 + 1e-3 && z > -0.6 - 1e-3 && z < 0.4 + 1e-3;
    };
    let aboveWater = 0;
    let aboveExact = 0;
    let submergedBox = 0;
    let submergedTint = 0;
    let shore = 0;
    let shaded = 0;
    let error = 0;
    for (let pixel = 0; pixel < kSize * kSize; pixel++) {
        if (depthTie(camera, frame, pixel)) continue;
        const height = frame.position[pixel * 4 + 1]!;
        const expected = referenceFlatPixel(camera, shading, frame.color, frame.position, pixel);
        if (onBoxA(pixel) && height > kLevel + 1e-3) {
            aboveWater++;
            if (bitwiseEqual(pixelRgba(frame.destination, pixel), pixelRgba(frame.color, pixel))) aboveExact++;
        }
        if (!expected) continue;
        shaded++;
        for (let channel = 0; channel < 3; channel++)
            error = Math.max(error, Math.abs(frame.destination[pixel * 4 + channel]! - expected[channel]!));
        if (kLevel - height < shading.foamDepth) shore++;
        if (onBoxA(pixel) && height < kLevel - shading.foamDepth) {
            submergedBox++;
            const change = Math.abs(frame.destination[pixel * 4]! - frame.color[pixel * 4]!);
            if (change > 0.05) submergedTint++;
        }
    }
    log(
        `WaterSurface boxes: box A above water ${aboveExact}/${aboveWater} px unchanged; ${shaded} water px vs CPU Beer-Lambert ` +
            `max err ${error.toExponential(2)}; submerged box A px ${submergedBox} (${submergedTint} tinted); shore/foam px ${shore}`,
    );
    expectEq(aboveWater > 100 && aboveExact === aboveWater, true, "the box above the water occludes it (colour bit for bit)");
    expectEq(submergedBox > 50 && submergedTint === submergedBox, true, "the submerged part of the box is seen through the water");
    expectEq(shore > 20, true, "the waterlines around the boxes are in view");
    expectEq(error < kShadingTolerance, true, "water colour = CPU Fresnel / Beer-Lambert / shore fade / foam model");
});

gpuTest("WaterSurface.waveHeightAndNormalMatchCpu", async ({ device }) => {
    const scene = makeScene(device);
    await warmUp(device, scene);
    const camera = rayCamera(scene);
    const waves = referenceWaves(kAuthoredWaves);
    const times = [1.7, 2.45];
    const frames: WaterFrame[] = [];
    for (const time of times) {
        // Water only over the 12 m floor keeps the phase arguments small (float32 sin stays accurate).
        const frame = await renderFrame(device, scene, { ...kFlatWater, waves: kAuthoredWaves, time, extent: [12, 12] });
        frames.push(frame);
        let count = 0;
        let heightError = 0;
        let normalError = 0;
        let hitError = 0;
        let hitChecks = 0;
        let largestHeight = 0;
        for (let pixel = 0; pixel < kSize * kSize; pixel++) {
            if (!isWater(frame, pixel)) continue;
            const hit: V3 = [frame.hit[pixel * 4]!, frame.hit[pixel * 4 + 1]!, frame.hit[pixel * 4 + 2]!];
            const surface = referenceSurface(waves, hit, time);
            heightError = Math.max(heightError, Math.abs(frame.normal[pixel * 4 + 3]! - surface.height));
            for (let axis = 0; axis < 3; axis++)
                normalError = Math.max(normalError, Math.abs(frame.normal[pixel * 4 + axis]! - surface.normal[axis]!));
            largestHeight = Math.max(largestHeight, Math.abs(surface.height));
            count++;
            // The fixed-point hit: three steps from the mean plane, each to the plane at the previous point's height.
            // Compared where the ray falls steeper than 27 degrees: there the step map contracts (wave slope x
            // cot(angle) < 1), so float32 and float64 iterations stay together; at grazing rays they may not.
            const direction = pixelRay(camera, pixel);
            if (-direction[1] < kSteepRay) continue;
            hitChecks++;
            let distance = planeDistance(camera, direction)!;
            for (let step = 0; step < 3; step++) {
                const point = [0, 1, 2].map((axis) => camera.origin[axis]! + distance * direction[axis]!) as V3;
                distance = planeDistance(camera, direction, kLevel + referenceSurface(waves, point, time).height)!;
            }
            for (let axis = 0; axis < 3; axis++)
                hitError = Math.max(hitError, Math.abs(hit[axis]! - (camera.origin[axis]! + distance * direction[axis]!)));
        }
        log(
            `WaterSurface waves t = ${time}: ${count} px, max |h| ${largestHeight.toFixed(4)}; height err ${heightError.toExponential(2)}, ` +
                `normal err ${normalError.toExponential(2)}, refined hit err ${hitError.toExponential(2)} over ${hitChecks} steep px`,
        );
        expectEq(count > 1000 && largestHeight > 0.05, true, `t = ${time}: waves on the water`);
        expectEq(heightError < 2e-5, true, `t = ${time}: wave height = CPU Gerstner sum at the hit's (x, z, t)`);
        expectEq(normalError < kShadingTolerance, true, `t = ${time}: normal = CPU Gerstner normal`);
        expectEq(hitChecks > 500 && hitError < 1e-4, true, `t = ${time}: hit = CPU fixed-point intersection with the displaced surface`);
    }
    expectEq(bitwiseEqual(frames[0]!.normal, frames[1]!.normal), false, "the waves move with the explicit time");
});

gpuTest("WaterSurface.ripplesSlopesBendTheNormal", async ({ device }) => {
    const scene = makeScene(device);
    await warmUp(device, scene);
    const rippleStrength = 1.5;
    const slopes = (pixel: number): [number, number, number] => {
        const x = pixel % kSize;
        const y = Math.floor(pixel / kSize);
        return [(x % 3) / 2, 0.3 * Math.sin(0.1 * x), 0.2 * Math.cos(0.13 * y)];
    };
    const expectedNormal = (pixel: number): V3 => {
        const [weight, slopeTangent, slopeBitangent] = slopes(pixel);
        const bent = [0, 1, 2].map(
            (axis) => kUp[axis]! - rippleStrength * weight * (slopeTangent * kTangent[axis]! + slopeBitangent * kBitangent[axis]!),
        ) as V3;
        return weight > 0 && (slopeTangent !== 0 || slopeBitangent !== 0) ? normalize(bent) : kUp;
    };

    // 1. A synthetic Ripples.height image: h, weight, slope along t1, slope along t2.
    const data = new Float32Array(kSize * kSize * 4);
    for (let pixel = 0; pixel < kSize * kSize; pixel++) {
        const [weight, slopeTangent, slopeBitangent] = slopes(pixel);
        data.set([0, weight, slopeTangent, slopeBitangent], pixel * 4);
    }
    const image = device.createTexture2D(kSize, kSize, ResourceFormat.RGBA32Float, 1, 1, data, ResourceBindFlags.ShaderResource);
    const graph = waterGraph(device, scene, { ...kFlatWater, rippleStrength }, kOutputs, [], [], { "W.ripples": image });
    graph.execute(device.renderContext);
    const frame = await readFrame(device, graph);
    let water = 0;
    let bent = 0;
    let error = 0;
    for (let pixel = 0; pixel < kSize * kSize; pixel++) {
        if (!isWater(frame, pixel)) continue;
        water++;
        const expected = expectedNormal(pixel);
        if (expected[1] < 1 - 1e-4) bent++;
        for (let axis = 0; axis < 3; axis++) error = Math.max(error, Math.abs(frame.normal[pixel * 4 + axis]! - expected[axis]!));
    }
    log(`WaterSurface ripples (synthetic slopes): ${water} water px, ${bent} bent, normal max err ${error.toExponential(2)}`);
    expectEq(water > 1000 && bent > 500, true, "the slope image bends the water normals");
    expectEq(error < 1e-5, true, "normal = normalize(N - rippleStrength x weight x (slope1 t1 + slope2 t2)) as in Ripples");

    // 2. A live Ripples node fed by the water's own hit positions and normals (W1 -> Ripples -> W2).
    const ripples = {
        centre: [0, kLevel, 0],
        size: 8,
        resolution: 64,
        dropsPerStep: 0,
        emitters: [{ position: [0, kLevel, 0], radius: 0.4, strength: 0.01, period: 0.4, phase: 0 }],
        planeTolerance: 0.01,
    };
    const live = buildGraph(
        device,
        scene,
        [
            ["WaterSurface", "W1", kFlatWater],
            ["Ripples", "R", ripples],
            ["WaterSurface", "W", { ...kFlatWater, rippleStrength }],
        ],
        [
            ["G.diffuseOpacity", "W1.color"],
            ["G.posW", "W1.posW"],
            ["W1.waterPosW", "R.posW"],
            ["W1.waterNormW", "R.normW"],
            ["G.diffuseOpacity", "W.color"],
            ["G.posW", "W.posW"],
            ["R.height", "W.ripples"],
        ],
        ["W.waterNormW", "W.waterPosW", "R.height"],
        kSize,
        kSize,
    );
    for (let index = 0; index < 8; index++) live.execute(device.renderContext);
    const height = await read(device, live.getOutput("R.height")!);
    const normal = await read(device, live.getOutput("W.waterNormW")!);
    const hits = await read(device, live.getOutput("W.waterPosW")!);
    let liveWater = 0;
    let liveBent = 0;
    let liveError = 0;
    for (let pixel = 0; pixel < kSize * kSize; pixel++) {
        if (hits[pixel * 4 + 3] !== 1) continue;
        liveWater++;
        const [weight, slopeTangent, slopeBitangent] = [height[pixel * 4 + 1]!, height[pixel * 4 + 2]!, height[pixel * 4 + 3]!];
        const flat = weight === 0 || (slopeTangent === 0 && slopeBitangent === 0);
        const expected = flat
            ? kUp
            : normalize(
                  [0, 1, 2].map(
                      (axis) =>
                          kUp[axis]! - rippleStrength * weight * (slopeTangent * kTangent[axis]! + slopeBitangent * kBitangent[axis]!),
                  ) as V3,
              );
        if (expected[1] < 1 - 1e-6) liveBent++;
        for (let axis = 0; axis < 3; axis++) liveError = Math.max(liveError, Math.abs(normal[pixel * 4 + axis]! - expected[axis]!));
    }
    log(`WaterSurface ripples (live Ripples node): ${liveWater} water px, ${liveBent} bent, normal max err ${liveError.toExponential(2)}`);
    expectEq(liveBent > 200, true, "Ripples on the water's own hit positions sees the water and bends it");
    expectEq(liveError < 1e-5, true, "normal = Ripples formula on the Ripples.height readback");
    image.destroy();
});

gpuTest("WaterSurface.zeroAmplitudeAndOpacityIsIdentity", async ({ device }) => {
    const scene = makeScene(device);
    await warmUp(device, scene);
    const cases: [string, Record<string, unknown>][] = [
        ["wind waves", { height: kLevel, amplitudeScale: 0, opacity: 0 }],
        ["authored waves", { ...kFlatWater, waves: kAuthoredWaves, amplitudeScale: 0, opacity: 0, foamDepth: 0.2, shoreFadeDepth: 0.1 }],
    ];
    for (const [name, properties] of cases) {
        const frame = await renderFrame(device, scene, properties);
        let water = 0;
        for (let pixel = 0; pixel < kSize * kSize; pixel++) if (isWater(frame, pixel)) water++;
        const identical = bitwiseEqual(frame.destination, frame.color);
        log(`WaterSurface identity (${name}): ${water} water px, dst = color bitwise: ${identical}`);
        expectEq(water > 1000, true, `${name}: the plane is still intersected`);
        expectEq(identical, true, `${name}: amplitude 0 and opacity 0 leave the colour bit for bit`);
    }
});

gpuTest("WaterSurface.freshGraphsRepeatBitwise", async ({ device }) => {
    const scene = makeScene(device);
    await warmUp(device, scene);
    const properties = { height: kLevel, windSpeed: 1.5, waveCount: 6, seed: 7, time: 3.25, choppiness: 0.7 };
    const first = waterGraph(device, scene, properties);
    first.execute(device.renderContext);
    const a = await readFrame(device, first);
    first.execute(device.renderContext);
    const again = await readFrame(device, first);
    const b = await renderFrame(device, scene, properties);
    const same = (x: WaterFrame, y: WaterFrame): boolean =>
        bitwiseEqual(x.destination, y.destination) &&
        bitwiseEqual(x.mask, y.mask) &&
        bitwiseEqual(x.viewDepth, y.viewDepth) &&
        bitwiseEqual(x.normal, y.normal) &&
        bitwiseEqual(x.hit, y.hit);
    expectEq(same(a, again), true, "a second execution of the same graph repeats every output bit for bit");
    expectEq(same(a, b), true, "a fresh graph with the same properties repeats every output bit for bit");

    // Freezing the generated wind waves as explicit waves reproduces the surface (up to float64 -> float32 rounding).
    const pass = first.getPass("W") as unknown as WaterSurface;
    const frozen = await renderFrame(device, scene, { height: kLevel, time: 3.25, waveSource: "Explicit", waves: pass.waveSpecs });
    let difference = 0;
    for (let index = 0; index < a.normal.length; index++)
        difference = Math.max(difference, Math.abs(a.normal[index]! - frozen.normal[index]!));
    log(
        `WaterSurface fresh graphs: repeat bitwise ${same(a, again)}, fresh bitwise ${same(a, b)}; frozen wind waves max normal diff ${difference.toExponential(2)}`,
    );
    expectEq(difference < 1e-5, true, "waveSpecs as explicit waves reproduce the wind surface");
});

gpuTest("WaterSurface.coldVsConsecutive", async ({ device }) => {
    const scene = makeScene(device);
    const outputs = ["W.dst", "W.viewDepth", "W.waterNormW"];
    const properties = { height: kLevel, waveSource: "Explicit", waves: kAuthoredWaves, time: 4.5 };
    const results = await coldVsConsecutive(device, scene, () => waterGraph(device, scene, properties, outputs), outputs, [
        "camera-reset",
        "prime",
        "explicit",
        "none",
    ]);
    for (const result of results) {
        log(
            `WaterSurface cold vs consecutive [${result.method}]: X frames bitwise equal ${result.equalFrames}/${result.frames} (cold drift ${result.coldDrift})`,
        );
    }
    // The pass keeps no state, so even without a cut ("none") shot X equals the cold render.
    for (const result of results) expectEq(result.equalFrames, result.frames, `cold = consecutive (${result.method})`);
});

gpuTest("WaterSurface.invalidPropertiesKeepPreviousState", async ({ device }) => {
    const pass = new WaterSurface(
        device,
        new Properties({ height: 0.25, windSpeed: 3, waveCount: 5, opacity: 0.8, skyColour: [0.2, 0.3, 0.4] }),
    );
    const before = JSON.stringify(pass.getProperties().toJSON());
    const invalidUpdates: Record<string, unknown>[] = [
        { height: Number.NaN },
        { upAxis: [0, 0, 0] },
        { upAxis: [0, 1] },
        { extent: [0, 10] },
        { waveSource: "Gerstner" },
        { waveSource: 1 },
        { windSpeed: 0 },
        { windDirection: [0, 1, 0] },
        { waveCount: 0 },
        { waveCount: 9 },
        { seed: -1 },
        { seed: 1.5 },
        { choppiness: 1.5 },
        { ior: 0.9 },
        { reflectionSource: "Mirror" },
        { skyColour: [1, 1] },
        { absorption: [-1, 0, 0] },
        { shallowTint: [2, 1, 1] },
        { opacity: 1.1 },
        { foamIntensity: -0.1 },
        { refractionOffset: 300 },
        { waves: [{ wavelength: 0, amplitude: 0.1, direction: [1, 0, 0] }] },
        { waves: [{ wavelength: 1, amplitude: 0.1, direction: [0, 1, 0] }], waveSource: "Explicit" },
        { waves: [{ wavelength: 1, amplitude: 0.1, direction: [1, 0, 0], colour: 1 }] },
        { waves: Array.from({ length: 9 }, () => ({ wavelength: 1, amplitude: 0.01, direction: [1, 0, 0] })) },
        // Folding Gerstner crests: steepness x k x A = 1 x 2 pi x 0.5 > 1.
        { waves: [{ wavelength: 1, amplitude: 0.5, direction: [1, 0, 0], steepness: 1 }], waveSource: "Explicit" },
        { waterLevel: 1 },
        // A valid change in the same update must not be applied either.
        { height: 2, opacity: 2 },
    ];
    for (const update of invalidUpdates) {
        let threw = false;
        try {
            pass.setProperties(new Properties(update as never));
        } catch {
            threw = true;
        }
        expectEq(threw, true, `rejects ${JSON.stringify(update)}`);
        expectEq(JSON.stringify(pass.getProperties().toJSON()), before, `state unchanged after ${JSON.stringify(update)}`);
    }
    pass.setProperties(pass.getProperties());
    expectEq(JSON.stringify(pass.getProperties().toJSON()), before, "getProperties round-trips through setProperties");
    expectEq(kDefaultWaterSurfaceSettings.ior, 1.33, "water IOR default");
});

// ---------------------------------------------------------------------------------------------------------------------
// Vector helpers
// ---------------------------------------------------------------------------------------------------------------------

function dot(a: V3, b: V3): number {
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
}

function sub(a: V3, b: V3): V3 {
    return [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
}

function normalize(vector: V3): V3 {
    const length = Math.hypot(...vector);
    return [vector[0] / length, vector[1] / length, vector[2] / length];
}

function clamp01(value: number): number {
    return Math.min(Math.max(value, 0), 1);
}
