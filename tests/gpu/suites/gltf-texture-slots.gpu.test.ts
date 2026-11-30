/**
 * Per-slot UV sets and KHR_texture_transform (glTF importer A3), through the real importer: a material whose slots
 * disagree goes through the extension record and must render like an equivalent material that the importer bakes.
 */
import { encode } from "fast-png";
import { EnvMap, GltfImporter, LightType, float3, type Device, type Scene } from "@web-falcor/falcor";
import { gpuTest, expectEq } from "../harness/registry.js";
import { buildGraph, type PassDecl } from "./fx-helpers.js";
import { read } from "./stylize-helpers.js";

const kSize = 96;

/** RGBA8 PNG bytes of a w x h image from a texel function. */
function png(w: number, h: number, texel: (x: number, y: number) => [number, number, number, number]): Uint8Array {
    const data = new Uint8Array(w * h * 4);
    for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) data.set(texel(x, y), (y * w + x) * 4);
    return new Uint8Array(encode({ width: w, height: h, channels: 4, depth: 8, data }));
}

/**
 * A one-quad glTF (a size x size panel in z = 0 facing +Z, no TANGENT so MikkTSpace runs) with the given material and
 * images embedded in a data-URI buffer. uv1 maps each vertex's TEXCOORD_0 to its TEXCOORD_1 when given.
 */
function quadGltf(material: object, images: Uint8Array[], size: number, uv1?: (u: number, v: number) => [number, number]): Uint8Array {
    const corners = [[-1, -1], [1, -1], [1, 1], [-1, 1]] as const;
    const uv0 = corners.map(([x, y]) => [(x + 1) / 2, (1 - y) / 2] as [number, number]);
    const floats = [
        ...corners.flatMap(([x, y]) => [x * size, y * size, 0]),
        ...corners.flatMap(() => [0, 0, 1]),
        ...uv0.flat(),
        ...(uv1 ? uv0.flatMap(([u, v]) => uv1(u, v)) : []),
    ];
    const geometry = new Uint8Array(new Float32Array(floats).buffer);
    const indices = new Uint8Array(new Uint16Array([0, 1, 2, 0, 2, 3]).buffer);
    const parts = [geometry, indices, ...images];
    const offsets: number[] = [];
    let length = 0;
    for (const part of parts) {
        offsets.push(length);
        length += (part.byteLength + 3) & ~3;
    }
    const buffer = new Uint8Array(length);
    parts.forEach((part, i) => buffer.set(part, offsets[i]));
    const view = (i: number, byteLength: number, byteOffset = 0) => ({ buffer: 0, byteOffset: offsets[i]! + byteOffset, byteLength });
    const json = {
        asset: { version: "2.0" },
        scene: 0,
        scenes: [{ nodes: [0] }],
        nodes: [{ mesh: 0 }],
        meshes: [{ primitives: [{ attributes: { POSITION: 0, NORMAL: 1, TEXCOORD_0: 2, ...(uv1 ? { TEXCOORD_1: 3 } : {}) }, indices: uv1 ? 4 : 3, material: 0 }] }],
        materials: [material],
        textures: images.map((_image, i) => ({ source: i })),
        images: images.map((image, i) => ({ bufferView: (uv1 ? 6 : 5) + i, mimeType: "image/png" })),
        accessors: [
            { bufferView: 0, componentType: 5126, count: 4, type: "VEC3", min: [-size, -size, 0], max: [size, size, 0] },
            { bufferView: 1, componentType: 5126, count: 4, type: "VEC3" },
            { bufferView: 2, componentType: 5126, count: 4, type: "VEC2" },
            ...(uv1 ? [{ bufferView: 3, componentType: 5126, count: 4, type: "VEC2" }] : []),
            { bufferView: uv1 ? 4 : 3, componentType: 5123, count: 6, type: "SCALAR" },
        ],
        bufferViews: [
            view(0, 48, 0),
            view(0, 48, 48),
            view(0, 32, 96),
            ...(uv1 ? [view(0, 32, 128)] : []),
            view(1, 12),
            view(1, 12), // unused placeholder keeps image views at a fixed index
            ...images.map((image, i) => view(2 + i, image.byteLength)),
        ],
        buffers: [{ byteLength: length, uri: `data:application/octet-stream;base64,${btoa(String.fromCharCode(...buffer))}` }],
    };
    return new TextEncoder().encode(JSON.stringify(json));
}

async function load(device: Device, gltf: Uint8Array, sun: float3, sky: number): Promise<Scene> {
    const scene = await GltfImporter.importFromBytes(device, gltf, "", [{ type: LightType.Directional, dirW: sun, intensity: new float3(3, 3, 3) }]);
    scene.setEnvMap(new EnvMap(device, { width: 1, height: 1, data: new Float32Array([sky, sky, sky, 1]) } as never));
    return scene;
}

/** Renders the outputs at a camera on +Z (distance `distance`) and returns them as float arrays. */
async function render(device: Device, scene: Scene, distance: number, passes: PassDecl[], edges: [string, string][], outputs: string[]): Promise<Float32Array[]> {
    scene.camera.setPosition(new float3(0.3, 0.2, distance));
    scene.camera.setTarget(new float3(0, 0, 0));
    scene.camera.setAspectRatio(1);
    const graph = buildGraph(device, scene, passes, edges, outputs, kSize, kSize);
    graph.execute(device.renderContext);
    return Promise.all(outputs.map((name) => read(device, graph.getOutput(name)!)));
}

/** Mean and max absolute difference over the RGB of pixels both images cover (alpha/coverage from posW). */
function difference(a: Float32Array, b: Float32Array, coverage: Float32Array): { mean: number; max: number; pixels: number } {
    let sum = 0,
        max = 0,
        pixels = 0;
    for (let p = 0; p < kSize * kSize; p++) {
        if (coverage[p * 4 + 3] === 0) continue;
        pixels++;
        for (let c = 0; c < 3; c++) {
            const d = Math.abs(a[p * 4 + c]! - b[p * 4 + c]!);
            sum += d;
            max = Math.max(max, d);
        }
    }
    return { mean: sum / Math.max(1, pixels * 3), max, pixels };
}

const kLighting: PassDecl[] = [["DeferredLighting", "Light", { brdf: "Material", shadowMode: "None" }]];
const kLightingEdges: [string, string][] = [
    ["G.vbuffer", "Light.vbuffer"],
    ["G.viewW", "Light.viewW"],
];

gpuTest("GltfTextureSlots.scaledSlotMatchesBakedWhenMinified", async ({ device }) => {
    // A high-frequency checker tiled 7x: the baked material (one common transform) against the same base colour slot
    // through the record (a metal-rough texture with no transform forces per-slot mapping). G.diffuseOpacity uses
    // gradient LOD, so a far camera checks that the slot's footprint scales with its transform.
    const checker = png(64, 64, (x, y) => (((x >> 1) + (y >> 1)) % 2 ? [230, 200, 40, 255] : [20, 40, 160, 255]));
    const white = png(1, 1, () => [255, 255, 255, 255]);
    const tiled = { index: 0, extensions: { KHR_texture_transform: { scale: [7, 7], offset: [0.25, -0.5] } } };
    const baked = { pbrMetallicRoughness: { baseColorTexture: tiled, metallicFactor: 0, roughnessFactor: 0.7 } };
    const mapped = { pbrMetallicRoughness: { baseColorTexture: tiled, metallicRoughnessTexture: { index: 1 }, metallicFactor: 0, roughnessFactor: 0.7 } };
    // 0.8: magnified; 3: ~9x and 8: ~24x minified (448 texels across a panel tens of pixels wide).
    for (const distance of [0.8, 3, 8]) {
        const sun = new float3(0.2, -0.3, -1);
        const [albedoA, colorA, cover] = await render(device, await load(device, quadGltf(baked, [checker, white], 1), sun, 0.5), distance, kLighting, kLightingEdges, ["G.diffuseOpacity", "Light.color", "G.posW"]);
        const [albedoB, colorB] = await render(device, await load(device, quadGltf(mapped, [checker, white], 1), sun, 0.5), distance, kLighting, kLightingEdges, ["G.diffuseOpacity", "Light.color", "G.posW"]);
        const albedo = difference(albedoA!, albedoB!, cover!);
        const lit = difference(colorA!, colorB!, cover!);
        expectEq(albedo.pixels > 100, true, `panel covers pixels at distance ${distance}`);
        expectEq(albedo.mean < 2e-3 && albedo.max < 0.05, true, `distance ${distance}: record vs baked albedo mean ${albedo.mean} max ${albedo.max}`);
        expectEq(lit.mean < 3e-3, true, `distance ${distance}: record vs baked lit colour mean ${lit.mean}`);
    }
});

gpuTest("GltfTextureSlots.rotatedNormalMapMatchesBaked", async ({ device }) => {
    // A normal map tilted towards +u. Rotating the UVs by 90 degrees must rotate the bump with them: the baked path
    // gets that from MikkTSpace tangents on the rotated UVs, the record path from the inverse slot rotation.
    const tilted = png(1, 1, () => [218, 128, 218, 255]); // ~ (0.71, 0, 0.71)
    const white = png(1, 1, () => [255, 255, 255, 255]);
    const rotate = (index: number) => ({ index, extensions: { KHR_texture_transform: { rotation: Math.PI / 2 } } });
    const base = { metallicFactor: 0, roughnessFactor: 0.8, baseColorFactor: [0.8, 0.8, 0.8, 1] };
    const baked = { pbrMetallicRoughness: { ...base, baseColorTexture: rotate(1) }, normalTexture: rotate(0) };
    const mapped = { pbrMetallicRoughness: { ...base, baseColorTexture: { index: 1 } }, normalTexture: rotate(0) };
    const unrotated = { pbrMetallicRoughness: { ...base, baseColorTexture: { index: 1 } }, normalTexture: { index: 0 } };
    const sun = new float3(0.6, 0.0, -0.8);
    const shade = async (material: object) => (await render(device, await load(device, quadGltf(material, [tilted, white], 1), sun, 0), 3, kLighting, kLightingEdges, ["Light.color", "G.posW"]));
    const [a, cover] = await shade(baked);
    const [b] = await shade(mapped);
    const [c] = await shade(unrotated);
    const same = difference(a!, b!, cover!);
    const changed = difference(a!, c!, cover!);
    expectEq(same.mean < 3e-3, true, `rotated normal map: record vs baked mean ${same.mean} max ${same.max}`);
    expectEq(changed.mean > 0.02, true, `the rotation matters (baked vs unrotated mean ${changed.mean})`);
});

gpuTest("GltfTextureSlots.emissiveOnSecondUvSet", async ({ device }) => {
    // X02-like: an emissive texture on TEXCOORD_1, where TEXCOORD_1 mirrors TEXCOORD_0 horizontally. It must render
    // like the mirrored texture on TEXCOORD_0. A base colour on TEXCOORD_0 keeps the slots disagreeing.
    const split = png(8, 8, (x) => (x < 4 ? [255, 0, 0, 255] : [0, 255, 0, 255]));
    const mirrored = png(8, 8, (x) => (x < 4 ? [0, 255, 0, 255] : [255, 0, 0, 255]));
    const white = png(1, 1, () => [255, 255, 255, 255]);
    const common = { pbrMetallicRoughness: { baseColorTexture: { index: 1 }, metallicFactor: 0 }, emissiveFactor: [1, 1, 1] };
    const sun = new float3(0, 0, -1);
    const [onUv1, cover] = await render(device, await load(device, quadGltf({ ...common, emissiveTexture: { index: 0, texCoord: 1 } }, [split, white], 1, (u, v) => [1 - u, v]), sun, 0), 3, kLighting, kLightingEdges, ["G.emissive", "G.posW"]);
    const [reference] = await render(device, await load(device, quadGltf({ ...common, emissiveTexture: { index: 0 } }, [mirrored, white], 1), sun, 0), 3, kLighting, kLightingEdges, ["G.emissive", "G.posW"]);
    const diff = difference(onUv1!, reference!, cover!);
    expectEq(diff.mean < 2e-3, true, `emissive on TEXCOORD_1 vs mirrored reference mean ${diff.mean} max ${diff.max}`);
});

gpuTest("GltfTextureSlots.maskCutoutFollowsSlotTransform", async ({ device }) => {
    // Alpha MASK on a scaled base colour slot (record path) must cut the same holes as the baked equivalent, in the
    // G-buffer and the shadow map: both alpha tests sample through the base colour slot.
    const holes = png(16, 16, (x, y) => [255, 255, 255, (x >> 2) % 2 && (y >> 2) % 2 ? 0 : 255]);
    const white = png(1, 1, () => [255, 255, 255, 255]);
    const scaled = { index: 0, extensions: { KHR_texture_transform: { scale: [3, 2] } } };
    const baked = { pbrMetallicRoughness: { baseColorTexture: scaled, metallicFactor: 0 }, alphaMode: "MASK", alphaCutoff: 0.5 };
    const mapped = { ...baked, pbrMetallicRoughness: { ...baked.pbrMetallicRoughness, metallicRoughnessTexture: { index: 1 } } };
    const sun = new float3(0.2, -0.3, -1);
    const shadowed: PassDecl[] = [
        ["CascadedShadowMap", "CSM"],
        ["DeferredLighting", "Light", { brdf: "LambertGGX", shadowMode: "ShadowMap" }],
    ];
    const edges: [string, string][] = [...kLightingEdges, ["CSM.shadowMap", "Light.shadowMap"]];
    const [posA, colorA] = await render(device, await load(device, quadGltf(baked, [holes, white], 1), sun, 0.3), 3, shadowed, edges, ["G.posW", "Light.color"]);
    const [posB, colorB] = await render(device, await load(device, quadGltf(mapped, [holes, white], 1), sun, 0.3), 3, shadowed, edges, ["G.posW", "Light.color"]);
    let mismatched = 0,
        covered = 0;
    for (let p = 0; p < kSize * kSize; p++) {
        const a = posA![p * 4 + 3] !== 0,
            b = posB![p * 4 + 3] !== 0;
        if (a) covered++;
        if (a !== b) mismatched++;
    }
    expectEq(covered > 100 && covered < kSize * kSize, true, `cutout leaves holes (${covered} covered pixels)`);
    expectEq(mismatched <= 2, true, `record vs baked coverage differs in ${mismatched} pixels`);
    expectEq(difference(colorA!, colorB!, posA!).mean < 3e-3, true, "record vs baked shading with the shadow map matches");
});
