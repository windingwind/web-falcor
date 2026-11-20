/**
 * HairHighlights on a synthetic character: a unit sphere "head" whose tangents run along the meridians (crown to chin,
 * the +U direction of its texture coordinates), bound as Hair through CharacterStyleBindings, next to a floor, a box
 * bound as Body and a hair-bound box without tangents. The graph is GBufferRaster -> CharacterStyleMask -> HairHighlights
 * with the G-buffer albedo as the colour input. Expectations come from the Kajiya-Kay model, not from the kernel:
 *  - every hair pixel equals a CPU evaluation of the two-lobe formula on the G-buffer readbacks;
 *  - non-hair pixels, background, tangent-less hair and the whole frame at strength 0 are the colour input bit for bit;
 *  - a positive shift moves the band towards +T (down the strand) by atan(shift) in latitude; Bitangent turns the band;
 *  - the band centroid moves in bounded, even steps under small camera orbits and head rotations (no popping);
 *  - MikkTSpace-generated tangents (SceneBuilder's path for meshes with texture coordinates) give the same band;
 *  - fresh graphs repeat bit for bit and an invalid property update changes nothing.
 */

import {
    LightType,
    Properties,
    Scene,
    float2,
    float3,
    float4,
    generateTangentsAndMerge,
    loadMikkTSpace,
    matrixFromRotationAxisAngle,
    type Device,
    type RenderGraph,
    type SceneMeshDesc,
    type StaticVertex,
    type float4x4,
} from "@web-falcor/falcor";
import type { HairHighlights } from "@web-falcor/render-passes";
import { expectEq, gpuTest, saveArtifact } from "../harness/registry.js";
import { bitwiseEqual, kSize, log, readAll, runGraph, type V3 } from "./stylize-helpers.js";

// Material names as a character export would carry them; the indices are the scene's material ids.
const kMaterialNames = ["Stage_Floor", "Head_Hair", "Body_Skin", "Ahoge_Hair_NoTangent"];
const kHeadMaterial = 1;
const kBodyMaterial = 2;
const kNoTangentMaterial = 3;
const kAlbedo: V3[] = [
    [0.6, 0.6, 0.6],
    [0.25, 0.12, 0.06],
    [0.9, 0.7, 0.6],
    [0.3, 0.15, 0.1],
];
// A unit sphere at the origin; enough rings that the interpolated tangent follows the meridian closely.
const kHeadRings = 48;
const kHeadSegments = 96;
const kFloorHeight = -1.2;
const kBodyBox: [V3, V3] = [
    [1.3, -1.2, -0.5],
    [1.9, -0.2, 0.1],
];
const kNoTangentBox: [V3, V3] = [
    [-1.9, -1.2, -0.5],
    [-1.3, -0.4, 0.1],
];
// Unit direction towards the light: upper front right, so the ring sits above the equator on the visible side.
const kTowardsLight: V3 = normalize([0.3, 0.8, 0.5]);
const kCamera = { position: [0, 0.6, 3.6] as V3, target: [0, 0, 0] as V3 };

const kGraphOutputs = ["H.dst", "G.diffuseOpacity", "G.normW", "G.tangentW", "G.posW", "G.texC", "M.hair"];
// Float32 evaluation differs from the float64 reference by a few ulps, amplified by the exponent inside pow.
const kAbsoluteTolerance = 1e-4;
const kRelativeTolerance = 1e-3;
// Painted mode with a hard edge: lobe values this close to the threshold may round either way.
const kThresholdAmbiguity = 1e-4;
const kDegreesPerRadian = 180 / Math.PI;

/** The pass's properties under test (a subset; omitted ones keep the pass defaults, mirrored in kPassDefaults). */
interface HighlightProperties {
    strength?: number;
    primaryShift?: number;
    primaryExponent?: number;
    primaryIntensity?: number;
    secondaryShift?: number;
    secondaryExponent?: number;
    secondaryIntensity?: number;
    secondaryTint?: V3;
    sparkle?: number;
    sparkleFrequency?: number;
    seed?: number;
    bandMode?: "Continuous" | "Painted";
    bandThreshold?: number;
    bandSoftness?: number;
    lightColor?: V3;
    lightIntensity?: number;
}

/** The documented defaults of the pass (docs/hair-highlights.md); the reference applies them like the pass does. */
const kPassDefaults: Required<HighlightProperties> = {
    strength: 1,
    primaryShift: 0.1,
    primaryExponent: 80,
    primaryIntensity: 0.6,
    secondaryShift: -0.15,
    secondaryExponent: 16,
    secondaryIntensity: 0.4,
    secondaryTint: [0.8, 0.55, 0.35],
    sparkle: 0.5,
    sparkleFrequency: 48,
    seed: 0,
    bandMode: "Continuous",
    bandThreshold: 0.5,
    bandSoftness: 0.05,
    lightColor: [1, 1, 1],
    lightIntensity: 1,
};

/** A clearly visible white primary lobe only: the band measurements look at one lobe. */
const kPrimaryOnly: HighlightProperties = { secondaryIntensity: 0, sparkle: 0, primaryIntensity: 1, lightIntensity: 2 };

/** The readbacks of one frame (texC has two floats per pixel, the others four). */
interface Frame {
    readonly dst: Float32Array;
    readonly color: Float32Array;
    readonly normal: Float32Array;
    readonly tangent: Float32Array;
    readonly position: Float32Array;
    readonly texC: Float32Array;
    readonly hair: Float32Array;
}

// ---- vector helpers ----

function dot(a: ArrayLike<number>, b: ArrayLike<number>): number {
    return a[0]! * b[0]! + a[1]! * b[1]! + a[2]! * b[2]!;
}

function normalize(a: ArrayLike<number>): V3 {
    const length = Math.hypot(a[0]!, a[1]!, a[2]!);
    return [a[0]! / length, a[1]! / length, a[2]! / length];
}

function cross(a: ArrayLike<number>, b: ArrayLike<number>): V3 {
    return [a[1]! * b[2]! - a[2]! * b[1]!, a[2]! * b[0]! - a[0]! * b[2]!, a[0]! * b[1]! - a[1]! * b[0]!];
}

function smoothstep(edge0: number, edge1: number, x: number): number {
    const t = Math.min(Math.max((x - edge0) / (edge1 - edge0), 0), 1);
    return t * t * (3 - 2 * t);
}

function texel(buffer: Float32Array, index: number): [number, number, number, number] {
    return [buffer[index * 4]!, buffer[index * 4 + 1]!, buffer[index * 4 + 2]!, buffer[index * 4 + 3]!];
}

// ---- scene ----

function vertex(position: V3, normal: V3, tangent: [number, number, number, number], texCrd: [number, number]): StaticVertex {
    return {
        position: new float3(...position),
        normal: new float3(...normal),
        tangent: new float4(...tangent),
        texCrd: new float2(...texCrd),
    };
}

/**
 * The head: latitude phi = 90 deg - 180 deg * u, longitude lambda = 360 deg * v, position (cos phi cos lambda, sin phi,
 * cos phi sin lambda). The authored tangent is dP/du (down the meridian); its handedness makes cross(N, T) * w point
 * along dP/dv (east), as MikkTSpace would. Without authored tangents the tangents are zero (invalid).
 */
function headMesh(authoredTangents: boolean, transform?: float4x4): SceneMeshDesc {
    const vertices: StaticVertex[] = [];
    for (let ring = 0; ring <= kHeadRings; ring++) {
        for (let segment = 0; segment <= kHeadSegments; segment++) {
            const u = ring / kHeadRings;
            const v = segment / kHeadSegments;
            const latitude = 0.5 * Math.PI - Math.PI * u;
            const longitude = 2 * Math.PI * v;
            const normal: V3 = [Math.cos(latitude) * Math.cos(longitude), Math.sin(latitude), Math.cos(latitude) * Math.sin(longitude)];
            const down: V3 = [Math.sin(latitude) * Math.cos(longitude), -Math.cos(latitude), Math.sin(latitude) * Math.sin(longitude)];
            const east: V3 = [-Math.sin(longitude), 0, Math.cos(longitude)];
            const handedness = dot(cross(normal, down), east) >= 0 ? 1 : -1;
            const tangent: [number, number, number, number] = authoredTangents ? [...down, handedness] : [0, 0, 0, 0];
            vertices.push(vertex(normal, normal, tangent, [u, v]));
        }
    }
    const indices: number[] = [];
    const row = kHeadSegments + 1;
    for (let ring = 0; ring < kHeadRings; ring++) {
        for (let segment = 0; segment < kHeadSegments; segment++) {
            const a = ring * row + segment;
            const b = a + row;
            const c = b + 1;
            const d = a + 1;
            // Counter-clockwise seen from outside: east, then south.
            indices.push(a, d, b, d, c, b);
        }
    }
    return { vertices, indices: new Uint32Array(indices), materialID: kHeadMaterial, transform };
}

/** The head with tangents generated as SceneBuilder generates them for meshes with texture coordinates. */
async function generatedTangentHead(): Promise<SceneMeshDesc> {
    await loadMikkTSpace();
    const bare = headMesh(false);
    const generated = generateTangentsAndMerge(bare.vertices, bare.indices);
    if (!generated) throw new Error("MikkTSpace is unavailable; the generated-tangent case cannot be checked");
    return { ...bare, vertices: generated.vertices, indices: generated.indices };
}

function quad(corners: V3[], normal: V3, materialID: number, tangent: [number, number, number, number]): SceneMeshDesc {
    const uvs: [number, number][] = [
        [0, 0],
        [1, 0],
        [1, 1],
        [0, 1],
    ];
    return {
        vertices: corners.map((corner, index) => vertex(corner, normal, tangent, uvs[index]!)),
        indices: new Uint32Array([0, 1, 2, 0, 2, 3]),
        materialID,
    };
}

/** Top, front and side faces of an axis-aligned box (the faces the camera can see). */
function box([low, high]: [V3, V3], materialID: number, tangent: [number, number, number, number]): SceneMeshDesc[] {
    const [x0, y0, z0] = low;
    const [x1, y1, z1] = high;
    return [
        quad(
            [
                [x0, y1, z1],
                [x1, y1, z1],
                [x1, y1, z0],
                [x0, y1, z0],
            ],
            [0, 1, 0],
            materialID,
            tangent,
        ),
        quad(
            [
                [x0, y0, z1],
                [x1, y0, z1],
                [x1, y1, z1],
                [x0, y1, z1],
            ],
            [0, 0, 1],
            materialID,
            tangent,
        ),
        quad(
            [
                [x1, y0, z1],
                [x1, y0, z0],
                [x1, y1, z0],
                [x1, y1, z1],
            ],
            [1, 0, 0],
            materialID,
            tangent,
        ),
        quad(
            [
                [x0, y0, z0],
                [x0, y0, z1],
                [x0, y1, z1],
                [x0, y1, z0],
            ],
            [-1, 0, 0],
            materialID,
            tangent,
        ),
    ];
}

/** The test scene around `head`; the camera looks at the head from the front, slightly above. */
function characterScene(device: Device, head: SceneMeshDesc, camera = kCamera): Scene {
    const extent = 6;
    const floor = quad(
        [
            [-extent, kFloorHeight, extent],
            [extent, kFloorHeight, extent],
            [extent, kFloorHeight, -extent],
            [-extent, kFloorHeight, -extent],
        ],
        [0, 1, 0],
        0,
        [1, 0, 0, 1],
    );
    const meshes = [floor, head, ...box(kBodyBox, kBodyMaterial, [1, 0, 0, 1]), ...box(kNoTangentBox, kNoTangentMaterial, [0, 0, 0, 0])];
    const materials = kAlbedo.map((albedo) => ({
        basic: { baseColor: new float4(albedo[0], albedo[1], albedo[2], 1), specular: new float4(0, 0.5, 0, 0) },
    }));
    const towardsScene = new float3(-kTowardsLight[0], -kTowardsLight[1], -kTowardsLight[2]);
    const scene = new Scene(device, meshes, materials, [
        { type: LightType.Directional, dirW: towardsScene, intensity: new float3(3, 3, 3) },
    ]);
    scene.materials.forEach((material, index) => (material.name = kMaterialNames[index]));
    placeCamera(scene, camera.position, camera.target);
    return scene;
}

function placeCamera(scene: Scene, position: V3, target: V3): void {
    scene.camera.setPosition(new float3(...position));
    scene.camera.setTarget(new float3(...target));
    scene.camera.setUpVector(new float3(0, 1, 0));
    scene.camera.setAspectRatio(1);
}

/** Bindings: the head is hair with the given strand axis and shift, the body box is Body, the tangent-less box hair. */
function bindings(strandAxis: "Tangent" | "Bitangent" = "Tangent", hairShift = 0): Record<string, unknown> {
    return {
        materials: [
            { material: kMaterialNames[kHeadMaterial], part: "Hair", hairStrandAxis: strandAxis, hairShift },
            { material: kMaterialNames[kBodyMaterial], part: "Body" },
            { material: kMaterialNames[kNoTangentMaterial], part: "Hair" },
        ],
    };
}

// ---- graph ----

async function highlightGraph(
    device: Device,
    scene: Scene,
    properties: HighlightProperties,
    styleBindings = bindings(),
): Promise<RenderGraph> {
    const edges: [string, string][] = [
        ["G.vbuffer", "M.vbuffer"],
        ["M.hair", "H.hair"],
        ["G.diffuseOpacity", "H.color"],
        ["G.normW", "H.normW"],
        ["G.tangentW", "H.tangentW"],
        ["G.posW", "H.posW"],
        ["G.texC", "H.texC"],
    ];
    return runGraph(
        device,
        scene,
        [
            ["CharacterStyleMask", "M", { bindings: styleBindings }],
            ["HairHighlights", "H", { ...properties }],
        ],
        edges,
        kGraphOutputs,
    );
}

async function readFrame(device: Device, graph: RenderGraph): Promise<Frame> {
    const [dst, color, normal, tangent, position, texC, hair] = await readAll(device, graph, kGraphOutputs);
    return { dst: dst!, color: color!, normal: normal!, tangent: tangent!, position: position!, texC: texC!, hair: hair! };
}

async function renderFrame(device: Device, scene: Scene, properties: HighlightProperties, styleBindings = bindings()): Promise<Frame> {
    return readFrame(device, await highlightGraph(device, scene, properties, styleBindings));
}

// ---- CPU reference ----

/** Mirrors the lowbias32 hash of the kernel (Chris Wellons, public domain). */
function hashUint(value: number): number {
    let x = value >>> 0;
    x ^= x >>> 16;
    x = Math.imul(x, 0x7feb352d) >>> 0;
    x ^= x >>> 15;
    x = Math.imul(x, 0x846ca68b) >>> 0;
    x ^= x >>> 16;
    return x >>> 0;
}

/** Noise value in [0, 1) of an integer cell: the top 24 bits of the hash, as in the kernel. */
function cellNoise(cell: number, seed: number): number {
    return (hashUint(((cell >>> 0) + hashUint(seed)) >>> 0) >>> 8) / 2 ** 24;
}

/** Smooth value noise across the strands: hashed integer cells, smoothstep-interpolated. */
function strandNoise(coordinate: number, frequency: number, seed: number): number {
    const scaled = Math.fround(coordinate * frequency);
    const cell = Math.floor(scaled);
    const fraction = scaled - cell;
    const weight = fraction * fraction * (3 - 2 * fraction);
    const low = cellNoise(cell, seed);
    return low + (cellNoise(cell + 1, seed) - low) * weight;
}

/** Expected highlight of a pixel, or null where the pass must copy the colour. `ambiguous`: a painted edge case. */
interface ExpectedHighlight {
    readonly rgb: V3;
    readonly ambiguous: boolean;
}

/**
 * The documented formula on the G-buffer of one pixel: strand axis from the tangent (or bitangent), each lobe
 * sin(S', H)^exponent with S' = normalize(S + (lobe shift + material shift) N), painted bands, sparkle, terminator.
 */
function expectedHighlight(frame: Frame, index: number, properties: HighlightProperties, camera: V3): ExpectedHighlight | null {
    const p = { ...kPassDefaults, ...properties };
    const hair = texel(frame.hair, index);
    const position = texel(frame.position, index);
    const tangent = texel(frame.tangent, index);
    if (p.strength === 0 || hair[3] === 0 || position[3] === 0 || tangent[3] === 0) return null;

    const normal = normalize(texel(frame.normal, index));
    const tangentDotNormal = dot(tangent, normal);
    const inPlane: V3 = [
        tangent[0] - tangentDotNormal * normal[0],
        tangent[1] - tangentDotNormal * normal[1],
        tangent[2] - tangentDotNormal * normal[2],
    ];
    const view = normalize([camera[0] - position[0], camera[1] - position[1], camera[2] - position[2]]);
    const halfSum: V3 = [kTowardsLight[0] + view[0], kTowardsLight[1] + view[1], kTowardsLight[2] + view[2]];
    if (dot(inPlane, inPlane) < 1e-12 || dot(halfSum, halfSum) < 1e-12) return null;
    const orthogonalTangent = normalize(inPlane);
    const alongBitangent = hair[0] > 0.5;
    const bitangent = cross(normal, orthogonalTangent).map((component) => component * tangent[3]);
    const strand = alongBitangent ? bitangent : orthogonalTangent;
    const halfVector = normalize(halfSum);

    let ambiguous = false;
    const lobe = (shift: number, exponent: number): number => {
        const shifted = normalize([strand[0]! + shift * normal[0], strand[1]! + shift * normal[1], strand[2]! + shift * normal[2]]);
        const cosine = dot(shifted, halfVector);
        const term = Math.pow(Math.sqrt(Math.max(1 - cosine * cosine, 0)), exponent);
        if (p.bandMode === "Continuous") return term;
        if (p.bandSoftness <= 0) {
            if (Math.abs(term - p.bandThreshold) < kThresholdAmbiguity) ambiguous = true;
            return term >= p.bandThreshold ? 1 : 0;
        }
        return smoothstep(p.bandThreshold - 0.5 * p.bandSoftness, p.bandThreshold + 0.5 * p.bandSoftness, term);
    };
    const primary = lobe(p.primaryShift + hair[1], p.primaryExponent);
    let secondary = lobe(p.secondaryShift + hair[1], p.secondaryExponent);
    if (p.sparkle > 0) {
        const acrossStrands = alongBitangent ? frame.texC[index * 2]! : frame.texC[index * 2 + 1]!;
        secondary *= 1 - p.sparkle * strandNoise(acrossStrands, p.sparkleFrequency, p.seed);
    }
    const terminator = smoothstep(0, 0.2, dot(normal, kTowardsLight));
    const rgb = [0, 1, 2].map((channel) => {
        const radiance = p.lightColor[channel]! * p.lightIntensity;
        const primaryColor = radiance * p.primaryIntensity;
        const secondaryColor = radiance * p.secondaryIntensity * p.secondaryTint[channel]!;
        return p.strength * terminator * (primaryColor * primary + secondaryColor * secondary);
    }) as V3;
    return { rgb, ambiguous };
}

/** Compares every pixel with the reference: hair pixels within tolerance, all others bit for bit equal to the colour. */
function compareWithReference(frame: Frame, properties: HighlightProperties, camera: V3) {
    const dstBits = new Uint32Array(frame.dst.buffer, frame.dst.byteOffset, frame.dst.length);
    const colorBits = new Uint32Array(frame.color.buffer, frame.color.byteOffset, frame.color.length);
    let highlighted = 0;
    let copied = 0;
    let copyMismatches = 0;
    let valueMismatches = 0;
    let ambiguous = 0;
    let maximumError = 0;
    let maximumHighlight = 0;
    for (let index = 0; index < kSize * kSize; index++) {
        const expected = expectedHighlight(frame, index, properties, camera);
        if (!expected) {
            copied++;
            for (let channel = 0; channel < 4; channel++) {
                if (dstBits[index * 4 + channel] !== colorBits[index * 4 + channel]) {
                    copyMismatches++;
                    break;
                }
            }
            continue;
        }
        highlighted++;
        if (expected.ambiguous) {
            ambiguous++;
            continue;
        }
        let bad = frame.dst[index * 4 + 3] !== frame.color[index * 4 + 3];
        for (let channel = 0; channel < 3; channel++) {
            const want = frame.color[index * 4 + channel]! + expected.rgb[channel]!;
            const error = Math.abs(frame.dst[index * 4 + channel]! - want);
            maximumError = Math.max(maximumError, error);
            maximumHighlight = Math.max(maximumHighlight, expected.rgb[channel]!);
            if (!(error <= kAbsoluteTolerance + kRelativeTolerance * Math.abs(want))) bad = true;
        }
        if (bad) valueMismatches++;
    }
    return { highlighted, copied, copyMismatches, valueMismatches, ambiguous, maximumError, maximumHighlight };
}

function expectMatchesReference(frame: Frame, properties: HighlightProperties, camera: V3, what: string): void {
    const result = compareWithReference(frame, properties, camera);
    log(
        `${what}: ${result.highlighted} hair px (max highlight ${result.maximumHighlight.toFixed(3)}, max error ${result.maximumError.toExponential(2)}, ` +
            `${result.ambiguous} on a painted edge), ${result.copied} copied px`,
    );
    expectEq(result.highlighted > 1500, true, `${what}: the head covers many hair pixels`);
    expectEq(result.maximumHighlight > 0.5, true, `${what}: a visible highlight`);
    expectEq(result.valueMismatches, 0, `${what}: every hair pixel matches the Kajiya-Kay reference`);
    expectEq(result.copyMismatches, 0, `${what}: every other pixel is the colour input bit for bit`);
}

// ---- band measurements ----

/** Highlight luminance per pixel (dst - color, Rec. 709 weights); 0 off the head. */
function highlightWeights(frame: Frame): Float64Array {
    const weights = new Float64Array(kSize * kSize);
    for (let index = 0; index < kSize * kSize; index++) {
        if (frame.hair[index * 4 + 3] === 0 || frame.tangent[index * 4 + 3] === 0) continue;
        const difference = [0, 1, 2].map((channel) => frame.dst[index * 4 + channel]! - frame.color[index * 4 + channel]!);
        weights[index] = 0.2126 * difference[0]! + 0.7152 * difference[1]! + 0.0722 * difference[2]!;
    }
    return weights;
}

/** Highlight-weighted screen centroid (pixels, y down). */
function bandCentroid(weights: Float64Array): { x: number; y: number } {
    let total = 0;
    let sumX = 0;
    let sumY = 0;
    for (let index = 0; index < weights.length; index++) {
        total += weights[index]!;
        sumX += weights[index]! * (index % kSize);
        sumY += weights[index]! * Math.floor(index / kSize);
    }
    return { x: sumX / total, y: sumY / total };
}

/**
 * Orientation of the band in the image from the highlight-weighted second moments: the major axis in degrees from
 * horizontal, in [0, 180), and the ratio of the standard deviations along the major and the minor axis.
 */
function bandOrientation(weights: Float64Array): { axisDegrees: number; elongation: number } {
    const centroid = bandCentroid(weights);
    let total = 0;
    let xx = 0;
    let yy = 0;
    let xy = 0;
    for (let index = 0; index < weights.length; index++) {
        const dx = (index % kSize) - centroid.x;
        const dy = centroid.y - Math.floor(index / kSize);
        total += weights[index]!;
        xx += weights[index]! * dx * dx;
        yy += weights[index]! * dy * dy;
        xy += weights[index]! * dx * dy;
    }
    [xx, yy, xy] = [xx / total, yy / total, xy / total];
    const mean = 0.5 * (xx + yy);
    const spread = Math.hypot(0.5 * (xx - yy), xy);
    const axis = 0.5 * Math.atan2(2 * xy, xx - yy) * kDegreesPerRadian;
    return { axisDegrees: (axis + 180) % 180, elongation: Math.sqrt((mean + spread) / Math.max(mean - spread, 1e-12)) };
}

/**
 * Mean latitude (degrees) of the band's peak along the meridian band facing the half vector: pixels within 10 degrees
 * of longitude `facing` whose highlight exceeds half the local maximum.
 */
function peakLatitude(frame: Frame, weights: Float64Array, facingDegrees: number): number {
    const candidates: { latitude: number; weight: number }[] = [];
    for (let index = 0; index < weights.length; index++) {
        if (weights[index]! <= 0) continue;
        const [x, y, z] = texel(frame.position, index);
        const longitude = Math.atan2(z, x) * kDegreesPerRadian;
        if (Math.abs(longitude - facingDegrees) > 10) continue;
        candidates.push({
            latitude: Math.asin(Math.min(Math.max(y / Math.hypot(x, y, z), -1), 1)) * kDegreesPerRadian,
            weight: weights[index]!,
        });
    }
    const peak = Math.max(...candidates.map((candidate) => candidate.weight));
    const strong = candidates.filter((candidate) => candidate.weight > 0.5 * peak);
    const total = strong.reduce((sum, candidate) => sum + candidate.weight, 0);
    return strong.reduce((sum, candidate) => sum + candidate.weight * candidate.latitude, 0) / total;
}

/** Longitude (degrees) of the half vector between the light and the view from the camera to the head centre. */
function halfVectorLongitude(camera: V3): number {
    const half = normalize(kTowardsLight.map((component, axis) => component + normalize(camera)[axis]!));
    return Math.atan2(half[2], half[0]) * kDegreesPerRadian;
}

/** Screen radius of the head in pixels, from its pixel count. */
function headRadiusPixels(frame: Frame): number {
    let count = 0;
    for (let index = 0; index < kSize * kSize; index++) {
        const [x, y, z, w] = texel(frame.position, index);
        if (w !== 0 && Math.abs(Math.hypot(x, y, z) - 1) < 1e-2) count++;
    }
    return Math.sqrt(count / Math.PI);
}

/** Limits of a continuity check, in the unit of the centroids. */
interface StepLimits {
    /** Largest step the motion can explain. */
    readonly bound: number;
    /** Measurement noise allowed on top of 2.5x the median step. */
    readonly noise: number;
    /** Distance between the first and the last centroid that shows the band moved at all. */
    readonly minimumTravel: number;
    readonly unit: string;
}

/**
 * Asserts that a sequence of band centroids moves in bounded, even steps: each step within the bound, no step more than
 * 2.5x the median step (+ the noise allowance), and some motion overall.
 */
function expectContinuousSteps(centroids: readonly (readonly number[])[], limits: StepLimits, what: string): void {
    const distance = (a: readonly number[], b: readonly number[]): number => Math.hypot(...a.map((value, axis) => value - b[axis]!));
    const steps = centroids.slice(1).map((centroid, index) => distance(centroid, centroids[index]!));
    const sorted = [...steps].sort((a, b) => a - b);
    const median = sorted[Math.floor(sorted.length / 2)]!;
    const largest = sorted[sorted.length - 1]!;
    const travel = distance(centroids[centroids.length - 1]!, centroids[0]!);
    const format = (value: number): string => value.toPrecision(3);
    log(`${what}: steps ${steps.map(format).join(" ")} ${limits.unit} (bound ${format(limits.bound)}), travel ${format(travel)}`);
    expectEq(
        largest <= limits.bound,
        true,
        `${what}: every step within ${format(limits.bound)} ${limits.unit} (largest ${format(largest)})`,
    );
    expectEq(
        largest <= 2.5 * median + limits.noise,
        true,
        `${what}: no step pops out of the sequence (largest ${format(largest)}, median ${format(median)})`,
    );
    expectEq(travel > limits.minimumTravel, true, `${what}: the band actually moves (${format(travel)} ${limits.unit})`);
}

/** Highlight-weighted mean world position of the band on the head (scene units; the head has radius 1). */
function surfaceCentroid(frame: Frame, weights: Float64Array): V3 {
    let [sumX, sumY, sumZ, total] = [0, 0, 0, 0];
    for (let index = 0; index < weights.length; index++) {
        const weight = weights[index]!;
        if (weight <= 0) continue;
        const [x, y, z] = texel(frame.position, index);
        sumX += weight * x;
        sumY += weight * y;
        sumZ += weight * z;
        total += weight;
    }
    return [sumX / total, sumY / total, sumZ / total];
}

/** Saves a Reinhard tone-mapped sRGB view of an HDR readback. */
async function saveToneMapped(name: string, buffer: Float32Array): Promise<void> {
    const bytes = new Uint8Array(kSize * kSize * 4);
    for (let index = 0; index < kSize * kSize; index++) {
        for (let channel = 0; channel < 3; channel++) {
            const value = buffer[index * 4 + channel]!;
            const mapped = value / (1 + value);
            const encoded = mapped <= 0.0031308 ? 12.92 * mapped : 1.055 * Math.pow(mapped, 1 / 2.4) - 0.055;
            bytes[index * 4 + channel] = Math.round(Math.min(Math.max(encoded, 0), 1) * 255);
        }
        bytes[index * 4 + 3] = 255;
    }
    await saveArtifact(name, bytes, kSize, kSize, false);
}

// ---- tests ----

gpuTest("HairHighlights.matchesKajiyaKayReference", async ({ device }) => {
    const scene = characterScene(device, headMesh(true));
    const frame = await renderFrame(device, scene, {});
    await saveToneMapped("hair-highlights-default", frame.dst);
    expectMatchesReference(frame, {}, kCamera.position, "defaults (two lobes, sparkle)");

    const custom: HighlightProperties = {
        strength: 1.5,
        primaryShift: -0.2,
        primaryExponent: 200,
        secondaryExponent: 8,
        seed: 77,
        lightColor: [1, 0.8, 0.6],
    };
    expectMatchesReference(await renderFrame(device, scene, custom, bindings("Tangent", 0.15)), custom, kCamera.position, "custom lobes");
});

gpuTest("HairHighlights.nonHairAndTangentlessPixelsUntouched", async ({ device }) => {
    const scene = characterScene(device, headMesh(true));
    const frame = await renderFrame(device, scene, {});
    const dstBits = new Uint32Array(frame.dst.buffer);
    const colorBits = new Uint32Array(frame.color.buffer);
    const counts = { background: 0, nonHair: 0, tangentless: 0, mismatches: 0 };
    let tangentlessHandedness = 0;
    for (let index = 0; index < kSize * kSize; index++) {
        const [x, y, z, w] = texel(frame.position, index);
        const isHair = frame.hair[index * 4 + 3] !== 0;
        const inTangentlessBox =
            x >= kNoTangentBox[0][0] - 1e-3 &&
            x <= kNoTangentBox[1][0] + 1e-3 &&
            y > kNoTangentBox[0][1] + 1e-2 &&
            y <= kNoTangentBox[1][1] + 1e-3 &&
            z <= kNoTangentBox[1][2] + 1e-3;
        if (w === 0) counts.background++;
        else if (!isHair) counts.nonHair++;
        else if (inTangentlessBox) {
            counts.tangentless++;
            tangentlessHandedness = Math.max(tangentlessHandedness, Math.abs(frame.tangent[index * 4 + 3]!));
        } else continue;
        for (let channel = 0; channel < 4; channel++) {
            if (dstBits[index * 4 + channel] !== colorBits[index * 4 + channel]) {
                counts.mismatches++;
                break;
            }
        }
    }
    log(
        `background ${counts.background}, non-hair ${counts.nonHair}, tangent-less hair ${counts.tangentless} px, ${counts.mismatches} changed`,
    );
    expectEq(counts.background > 500 && counts.nonHair > 3000 && counts.tangentless > 200, true, "all three kinds of pixels are in view");
    expectEq(tangentlessHandedness, 0, "GBufferRaster marks the missing tangent with handedness 0");
    expectEq(counts.mismatches, 0, "background, non-hair and tangent-less hair pixels are the colour input bit for bit");
});

gpuTest("HairHighlights.zeroStrengthIsIdentity", async ({ device }) => {
    const scene = characterScene(device, headMesh(true));
    const frame = await renderFrame(device, scene, { strength: 0, primaryIntensity: 4 });
    expectEq(bitwiseEqual(frame.dst, frame.color), true, "strength 0 copies the whole frame bit for bit");
});

gpuTest("HairHighlights.shiftMovesBandAlongStrand", async ({ device }) => {
    const scene = characterScene(device, headMesh(true));
    const facing = halfVectorLongitude(kCamera.position);
    const sharp: HighlightProperties = { ...kPrimaryOnly, primaryShift: 0, primaryExponent: 400 };
    const latitudeOf = async (properties: HighlightProperties, hairShift: number): Promise<{ latitude: number; frame: Frame }> => {
        const frame = await renderFrame(device, scene, properties, bindings("Tangent", hairShift));
        return { latitude: peakLatitude(frame, highlightWeights(frame), facing), frame };
    };
    const kShift = 0.3;
    const unshifted = await latitudeOf(sharp, 0);
    const down = await latitudeOf(sharp, kShift);
    const up = await latitudeOf(sharp, -kShift);
    const viaPass = await latitudeOf({ ...sharp, primaryShift: kShift }, 0);
    // On the meridian facing H the band sits where tan(latitude - elevation(H)) = -shift: atan(0.3) = 16.7 degrees.
    const expected = Math.atan(kShift) * kDegreesPerRadian;
    log(
        `band latitude: shift 0 ${unshifted.latitude.toFixed(2)}, +${kShift} ${down.latitude.toFixed(2)}, -${kShift} ${up.latitude.toFixed(2)} deg ` +
            `(expected +-${expected.toFixed(2)})`,
    );
    expectEq(
        Math.abs(unshifted.latitude - down.latitude - expected) < 0.25 * expected,
        true,
        "a positive shift moves the band down the strand (+T) by atan(shift)",
    );
    expectEq(Math.abs(up.latitude - unshifted.latitude - expected) < 0.25 * expected, true, "a negative shift moves it up by atan(shift)");
    expectEq(bitwiseEqual(viaPass.frame.dst, down.frame.dst), true, "the pass's lobe shift and the material's hairShift add (same image)");
});

gpuTest("HairHighlights.bitangentAxisTurnsBand", async ({ device }) => {
    const scene = characterScene(device, headMesh(true));
    const properties: HighlightProperties = { ...kPrimaryOnly, primaryShift: 0, primaryExponent: 120 };
    const alongTangent = await renderFrame(device, scene, properties, bindings("Tangent"));
    const alongBitangent = await renderFrame(device, scene, properties, bindings("Bitangent"));
    expectMatchesReference(alongBitangent, properties, kCamera.position, "bitangent strand axis");
    const ring = bandOrientation(highlightWeights(alongTangent));
    const stripe = bandOrientation(highlightWeights(alongBitangent));
    log(
        `band axis from horizontal: tangent ${ring.axisDegrees.toFixed(1)} deg (elongation ${ring.elongation.toFixed(2)}), ` +
            `bitangent ${stripe.axisDegrees.toFixed(1)} deg (elongation ${stripe.elongation.toFixed(2)})`,
    );
    // Strands down the meridians: the band is the ring over the crown, crossing the meridian that faces H (wider than
    // tall in the image). Strands along the parallels: the band lies on that meridian, a vertical stripe.
    expectEq(Math.min(ring.axisDegrees, 180 - ring.axisDegrees) < 30, true, "tangent axis: the band runs across the strands (horizontal)");
    expectEq(
        Math.abs(stripe.axisDegrees - 90) < 30 && stripe.elongation > 2,
        true,
        "bitangent axis: the band is turned to a vertical stripe",
    );
});

gpuTest("HairHighlights.paintedBandMatchesThreshold", async ({ device }) => {
    const scene = characterScene(device, headMesh(true));
    const soft: HighlightProperties = { bandMode: "Painted", bandThreshold: 0.4, bandSoftness: 0.1 };
    expectMatchesReference(await renderFrame(device, scene, soft), soft, kCamera.position, "painted, soft edge");
    const hard: HighlightProperties = { ...kPrimaryOnly, bandMode: "Painted", bandThreshold: 0.6, bandSoftness: 0 };
    const frame = await renderFrame(device, scene, hard);
    expectMatchesReference(frame, hard, kCamera.position, "painted, hard edge");
    // Where the light is fully on (terminator 1), a hard band is either off or exactly the primary colour.
    const levels = new Set<number>();
    for (let index = 0; index < kSize * kSize; index++) {
        const expected = expectedHighlight(frame, index, hard, kCamera.position);
        const normal = normalize(texel(frame.normal, index));
        if (!expected || expected.ambiguous || dot(normal, kTowardsLight) < 0.2) continue;
        levels.add(Math.round((frame.dst[index * 4]! - frame.color[index * 4]!) * 1000) / 1000);
    }
    log(`hard band levels: ${[...levels].sort().join(", ")}`);
    expectEq([...levels].sort().join(","), "0,2", "a hard painted band is flat: 0 or the full primary colour");
});

gpuTest("HairHighlights.continuousUnderCameraOrbit", async ({ device }) => {
    const scene = characterScene(device, headMesh(true));
    const graph = await highlightGraph(device, scene, {});
    const distance = Math.hypot(...kCamera.position);
    const kStepDegrees = 1;
    const orbit = async (elevationDegrees: number, azimuthDegrees: number): Promise<Frame> => {
        const elevation = elevationDegrees / kDegreesPerRadian;
        const azimuth = azimuthDegrees / kDegreesPerRadian;
        const position: V3 = [
            distance * Math.cos(elevation) * Math.sin(azimuth),
            distance * Math.sin(elevation),
            distance * Math.cos(elevation) * Math.cos(azimuth),
        ];
        placeCamera(scene, position, kCamera.target);
        graph.execute(device.renderContext);
        return readFrame(device, graph);
    };
    // The band's position on the hair: H turns by about half the camera step, so the band slides about half a degree
    // of arc (0.0087 units on the unit head) per 1 degree step; 1.5 degrees of arc bounds a step.
    const stepRadians = kStepDegrees / kDegreesPerRadian;
    const limits: StepLimits = { bound: 1.5 * stepRadians, noise: 0.002, minimumTravel: 0.25 * 12 * 0.5 * stepRadians, unit: "units" };
    const elevationCentroids: V3[] = [];
    for (let step = 0; step <= 12; step++) {
        const frame = await orbit(4 + step * kStepDegrees, 0);
        elevationCentroids.push(surfaceCentroid(frame, highlightWeights(frame)));
    }
    const azimuthCentroids: V3[] = [];
    for (let step = 0; step <= 12; step++) {
        const frame = await orbit(9, -6 + step * kStepDegrees);
        azimuthCentroids.push(surfaceCentroid(frame, highlightWeights(frame)));
    }
    expectContinuousSteps(elevationCentroids, limits, "camera elevation orbit, 1 deg steps, band on the hair");
    expectContinuousSteps(azimuthCentroids, limits, "camera azimuth orbit, 1 deg steps, band on the hair");
});

gpuTest("HairHighlights.continuousUnderHeadRotation", async ({ device }) => {
    const kStepDegrees = 2;
    const centroids: number[][] = [];
    let radius = 0;
    for (let step = 0; step <= 8; step++) {
        // The head nods about the x axis through its centre: the silhouette stays, only the strand frame turns.
        const angle = (-8 + step * kStepDegrees) / kDegreesPerRadian;
        const head = headMesh(true, matrixFromRotationAxisAngle(angle, new float3(1, 0, 0)));
        const frame = await renderFrame(device, characterScene(device, head), {});
        radius = Math.max(radius, headRadiusPixels(frame));
        const centroid = bandCentroid(highlightWeights(frame));
        centroids.push([centroid.x, centroid.y]);
    }
    // A surface point moves at most radius * angle pixels per step; the band, which also slides over the turning
    // surface, stays within three times that (+ half a pixel of rasterisation).
    const limits: StepLimits = { bound: 3 * radius * (kStepDegrees / kDegreesPerRadian) + 0.5, noise: 0.25, minimumTravel: 1, unit: "px" };
    expectContinuousSteps(centroids, limits, "head nod, 2 deg steps, band in the image");
});

gpuTest("HairHighlights.generatedTangentsGiveSameBand", async ({ device }) => {
    const authored = await renderFrame(device, characterScene(device, headMesh(true)), {});
    const generated = await renderFrame(device, characterScene(device, await generatedTangentHead()), {});
    expectMatchesReference(generated, {}, kCamera.position, "MikkTSpace tangents");
    // The generated tangents follow +U, the meridians, like the authored ones (away from the poles).
    let compared = 0;
    let minimumAlignment = 1;
    for (let index = 0; index < kSize * kSize; index++) {
        const [x, y, z, w] = texel(authored.position, index);
        if (w === 0 || generated.tangent[index * 4 + 3] === 0 || Math.abs(Math.hypot(x, y, z) - 1) > 1e-2 || Math.abs(y) > 0.9) continue;
        compared++;
        minimumAlignment = Math.min(minimumAlignment, dot(texel(authored.tangent, index), texel(generated.tangent, index)));
    }
    const shapeAuthored = bandCentroid(highlightWeights(authored));
    const shapeGenerated = bandCentroid(highlightWeights(generated));
    const offset = Math.hypot(shapeAuthored.x - shapeGenerated.x, shapeAuthored.y - shapeGenerated.y);
    log(
        `${compared} head px compared, minimum tangent alignment ${minimumAlignment.toFixed(4)}, band centroid offset ${offset.toFixed(3)} px`,
    );
    expectEq(compared > 1500 && minimumAlignment > 0.99, true, "generated tangents run along the meridians");
    expectEq(offset < 0.5, true, "the band sits where it sits with authored tangents");
});

gpuTest("HairHighlights.freshGraphsRepeat", async ({ device }) => {
    const first = await renderFrame(device, characterScene(device, headMesh(true)), {});
    const second = await renderFrame(device, characterScene(device, headMesh(true)), {});
    expectEq(bitwiseEqual(first.dst, second.dst), true, "fresh graphs and scenes repeat bit for bit");
});

gpuTest("HairHighlights.invalidUpdateRejectedAtomically", async ({ device }) => {
    const scene = characterScene(device, headMesh(true));
    const graph = await highlightGraph(device, scene, {});
    const before = await readFrame(device, graph);
    const pass = graph.getPass("H") as HairHighlights;
    const properties = JSON.stringify(pass.getProperties().toJSON());
    let message = "";
    try {
        pass.setProperties(new Properties({ strength: 3, primaryShift: 0.5, secondaryTint: [1, 1] }));
    } catch (error) {
        message = (error as Error).message;
    }
    expectEq(/property 'secondaryTint' is invalid/.test(message), true, `the invalid value is reported (${message})`);
    expectEq(JSON.stringify(pass.getProperties().toJSON()), properties, "no property changed");
    graph.execute(device.renderContext);
    const after = await readFrame(device, graph);
    expectEq(bitwiseEqual(before.dst, after.dst), true, "the next frame renders as before");
});
