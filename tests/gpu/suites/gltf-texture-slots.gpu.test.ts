/**
 * Per-slot UV sets and KHR_texture_transform (glTF importer A3), through the real importer: a material whose slots
 * disagree goes through the extension record and must render like an equivalent material that the importer bakes.
 */
import { encode } from "fast-png";
import { EnvMap, GltfImporter, LightType, RenderGraph, createPass, float3, type Device, type Scene } from "@web-falcor/falcor";
import { gpuTest, expectEq } from "../harness/registry.js";
import { buildGraph, type PassDecl } from "./fx-helpers.js";
import { readOutput } from "./gltf-finite-read.js";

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
function quadGltf(
    material: object,
    images: Uint8Array[],
    size: number,
    uv1?: (u: number, v: number) => [number, number],
    uv0Map: (u: number, v: number) => [number, number] = (u, v) => [u, v],
    normal: [number, number, number] = [0, 0, 1],
    tangent?: [number, number, number, number],
): Uint8Array {
    const corners = [[-1, -1], [1, -1], [1, 1], [-1, 1]] as const;
    const uv0 = corners.map(([x, y]) => uv0Map((x + 1) / 2, (1 - y) / 2));
    const floats = [
        ...corners.flatMap(([x, y]) => [x * size, y * size, 0]),
        ...corners.flatMap(() => normal),
        ...uv0.flat(),
        ...(uv1 ? uv0.flatMap(([u, v]) => uv1(u, v)) : []),
        ...(tangent ? corners.flatMap(() => tangent) : []),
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
        meshes: [{ primitives: [{ attributes: { POSITION: 0, NORMAL: 1, TEXCOORD_0: 2, ...(uv1 ? { TEXCOORD_1: 3 } : {}), ...(tangent ? { TANGENT: uv1 ? 5 : 4 } : {}) }, indices: uv1 ? 4 : 3, material: 0 }] }],
        materials: [material],
        textures: images.map((_image, i) => ({ source: i })),
        images: images.map((image, i) => ({ bufferView: (uv1 ? 6 : 5) + i, mimeType: "image/png" })),
        accessors: [
            { bufferView: 0, componentType: 5126, count: 4, type: "VEC3", min: [-size, -size, 0], max: [size, size, 0] },
            { bufferView: 1, componentType: 5126, count: 4, type: "VEC3" },
            { bufferView: 2, componentType: 5126, count: 4, type: "VEC2" },
            ...(uv1 ? [{ bufferView: 3, componentType: 5126, count: 4, type: "VEC2" }] : []),
            { bufferView: uv1 ? 4 : 3, componentType: 5123, count: 6, type: "SCALAR" },
            ...(tangent ? [{ bufferView: (uv1 ? 6 : 5) + images.length, componentType: 5126, count: 4, type: "VEC4" }] : []),
        ],
        bufferViews: [
            view(0, 48, 0),
            view(0, 48, 48),
            view(0, 32, 96),
            ...(uv1 ? [view(0, 32, 128)] : []),
            view(1, 12),
            view(1, 12), // unused placeholder keeps image views at a fixed index
            ...images.map((image, i) => view(2 + i, image.byteLength)),
            ...(tangent ? [view(0, 64, uv1 ? 160 : 128)] : []),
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
    return Promise.all(outputs.map((name) => readOutput(device, graph, name)));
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

const kLighting: PassDecl[] = [["SkyVisibility", "Sky", {}], ["DeferredLighting", "Light", { shadowMode: "None" }]];
const kLightingEdges: [string, string][] = [
    ["G.vbuffer", "Sky.vbuffer"], ["G.viewW", "Sky.viewW"], ["Sky.skyIndirect", "Light.skyIndirect"],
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
        ["SkyVisibility", "Sky", {}],
        ["DeferredLighting", "Light", { shadowMode: "ShadowMap" }],
    ];
    const edges: [string, string][] = [...kLightingEdges, ["CSM.shadowMap", "Light.shadowMap"], ["CSM.cascadeData", "Light.cascadeData"]];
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

gpuTest("GltfTextureSlots.envSpecularIsNeverNegative", async ({ device }) => {
    // X02 (negative L.specular): the LambertGGX env term is Lspec * (F0 * A + F90 * B) from Karis' analytic fit, whose B
    // goes slightly negative at high roughness. A material with F0 = 0 and F90 = 1 (KHR_materials_specular with a black
    // specularColorFactor) and black base colour isolates it under a bright sky; every radiance output must be >= 0
    // (readOutput's invalid-pixel assert), for a range of roughness and view angles.
    const passes: PassDecl[] = [["SkyVisibility", "Sky", {}], ["DeferredLighting", "Light", { shadowMode: "None" }]];
    for (const roughness of [0.5, 0.85, 1]) {
        const material = { pbrMetallicRoughness: { baseColorFactor: [0, 0, 0, 1], metallicFactor: 0, roughnessFactor: roughness }, extensions: { KHR_materials_specular: { specularFactor: 1, specularColorFactor: [0, 0, 0] } } };
        for (const distance of [1.5, 4]) await render(device, await load(device, quadGltf(material, [], 1), new float3(0, 0, -1), 20), distance, passes, kLightingEdges, ["Light.color", "Light.specular"]);
    }
});

gpuTest("GltfTextureSlots.normalMapLightsProductionGraph", async ({ device }) => {
    // D90 (on by default since render-fix step 7; fails before it, where LambertGGX ignored the map): a constant normal map tilting every normal 30 degrees towards the tangent (+X, MikkTSpace from TEXCOORD_0)
    // under a raking sun from +X, no sky. The mapped/flat brightness ratio of the LambertGGX production graph must
    // match Lambert's N.L with the mapped normal and roughly the material BRDF graph's (which always honoured normal
    // maps); before D90 LambertGGX ignored the map (ratio 1).
    const tilt = Math.PI / 6;
    const encoded = [Math.sin(tilt), 0, Math.cos(tilt)].map((c) => Math.round(((c + 1) / 2) * 255));
    const normal = png(1, 1, () => [encoded[0]!, encoded[1]!, encoded[2]!, 255]);
    const white = png(1, 1, () => [255, 255, 255, 255]);
    const flat = { pbrMetallicRoughness: { baseColorTexture: { index: 1 }, metallicFactor: 0, roughnessFactor: 1 } };
    const mapped = { ...flat, normalTexture: { index: 0 } };
    const sun = new float3(-0.94, 0, -0.34);
    const mean = (color: Float32Array, cover: Float32Array) => {
        let sum = 0,
            n = 0;
        for (let p = 0; p < kSize * kSize; p++) if (cover[p * 4 + 3] !== 0) (sum += color[p * 4]!), n++;
        return { value: sum / Math.max(1, n), n };
    };
    let ratio = 0;
    {
        const passes: PassDecl[] = [["SkyVisibility", "Sky", {}], ["DeferredLighting", "Light", { shadowMode: "None" }]];
        const [colorFlat, cover] = await render(device, await load(device, quadGltf(flat, [normal, white], 1), sun, 0), 3, passes, kLightingEdges, ["Light.color", "G.posW"]);
        const [colorMapped] = await render(device, await load(device, quadGltf(mapped, [normal, white], 1), sun, 0), 3, passes, kLightingEdges, ["Light.color", "G.posW"]);
        const a = mean(colorFlat!, cover!),
            b = mean(colorMapped!, cover!);
        expectEq(a.n > 100 && a.value > 0, true, `flat panel is lit (${a.value} over ${a.n} px)`);
        ratio = b.value / a.value;
    }
    // At roughness 1 the BSDF is nearly pure Lambert: the ratio is N.L of the decoded (8-bit) map normal over the flat one.
    const decoded = encoded.map((c) => (c / 255) * 2 - 1);
    const length = Math.hypot(...decoded);
    const expected = ((decoded[0]! / length) * 0.94 + (decoded[2]! / length) * 0.34) / 0.34;
    expectEq(Math.abs(ratio / expected - 1) < 0.03, true, `ratio ${ratio} vs Lambert ${expected}`);
    expectEq(ratio > 1.5, true, `normal map changes the lighting (ratio ${ratio})`);
});

gpuTest("GltfTextureSlots.productionLodFiltersMinifiedTexture", async ({ device }) => {
    // D90 (on by default since render-fix step 7; fails before it, at LOD 0): a fine checker tiled 7x on a panel ~24x minified (448 texels across a few dozen pixels). DeferredLighting's
    // ray-cone LOD must sample a mip close to the checker's mean, so the lit panel matches the same panel with a uniform
    // texture of the mean colour (linear average, the supersampled limit). LOD 0 aliases: every pixel lands on one of
    // the two colours and the per-pixel error is about half their difference (the pre-D90 run must fail this bar).
    const a = [230, 200, 40],
        b = [20, 40, 160];
    const toLinear = (c: number) => ((c /= 255) <= 0.04045 ? c / 12.92 : ((c + 0.055) / 1.055) ** 2.4);
    const toSrgb = (l: number) => Math.round(255 * (l <= 0.0031308 ? l * 12.92 : 1.055 * l ** (1 / 2.4) - 0.055));
    const mean = a.map((c, i) => toSrgb((toLinear(c) + toLinear(b[i]!)) / 2));
    const checker = png(64, 64, (x, y) => [...(((x >> 1) + (y >> 1)) % 2 ? a : b), 255] as [number, number, number, number]);
    const uniform = png(1, 1, () => [mean[0]!, mean[1]!, mean[2]!, 255]);
    const tiled = { index: 0, extensions: { KHR_texture_transform: { scale: [7, 7] } } };
    const material = { pbrMetallicRoughness: { baseColorTexture: tiled, metallicFactor: 0, roughnessFactor: 0.7 } };
    const passes: PassDecl[] = [["SkyVisibility", "Sky", {}], ["DeferredLighting", "Light", { shadowMode: "None" }]];
    const sun = new float3(0.2, -0.3, -1);
    const [colorChecker, cover] = await render(device, await load(device, quadGltf(material, [checker], 1), sun, 0.5), 8, passes, kLightingEdges, ["Light.color", "G.posW"]);
    const [colorUniform] = await render(device, await load(device, quadGltf(material, [uniform], 1), sun, 0.5), 8, passes, kLightingEdges, ["Light.color", "G.posW"]);
    const diff = difference(colorChecker!, colorUniform!, cover!);
    let level = 0;
    for (let p = 0; p < kSize * kSize; p++) if (cover![p * 4 + 3] !== 0) level += colorUniform![p * 4 + 1]!;
    level /= Math.max(1, diff.pixels);
    expectEq(diff.pixels > 100, true, `panel covers pixels (${diff.pixels})`);
    // Bar: mean |delta| under 5 % of the lit level (LOD 0 gives roughly 30 % with these colours).
    expectEq(diff.mean < 0.05 * level, true, `minified checker vs mean-colour panel: mean |delta| ${diff.mean} (max ${diff.max}) at level ${level}`);
});

gpuTest("GltfTextureSlots.productionNormalsLodIsOnWithoutASwitch", async ({ device }) => {
    // D90 is on by default (render-fix step 7): the old productionNormalsLod property is ignored (absent == false ==
    // true, bitwise) for five materials from both sides, and the default render of a normal-mapped panel differs from
    // the same panel without its normal map. Fails before step 7 (default off, the property switched it).
    const tilt = Math.PI / 6;
    const encoded = [Math.sin(tilt), 0, Math.cos(tilt)].map((c) => Math.round(((c + 1) / 2) * 255));
    const normal = png(1, 1, () => [encoded[0]!, encoded[1]!, encoded[2]!, 255]);
    const white = png(1, 1, () => [255, 255, 255, 255]);
    const mapped = { pbrMetallicRoughness: { baseColorTexture: { index: 1 }, metallicFactor: 0, roughnessFactor: 1 }, normalTexture: { index: 0 } };
    const cases: [string, object, Uint8Array[]][] = [
        ["plain", { pbrMetallicRoughness: { baseColorFactor: [0.8, 0.5, 0.3, 1], metallicFactor: 0, roughnessFactor: 0.4 } }, []],
        ["metal", { pbrMetallicRoughness: { baseColorFactor: [0.9, 0.9, 0.9, 1], metallicFactor: 1, roughnessFactor: 0.25 } }, []],
        ["doubleSided", { doubleSided: true, pbrMetallicRoughness: { baseColorFactor: [0.3, 0.7, 0.4, 1], metallicFactor: 0 } }, []],
        ["clearcoat", { pbrMetallicRoughness: { baseColorFactor: [0.6, 0.1, 0.1, 1], metallicFactor: 0 }, extensions: { KHR_materials_clearcoat: { clearcoatFactor: 1, clearcoatRoughnessFactor: 0.1 } } }, []],
        ["normalMapped", mapped, [normal, white]],
    ];
    const same = (a: Float32Array, b: Float32Array) => a.length === b.length && a.every((x, i) => Object.is(x, b[i]));
    const shadeOf = async (material: object, images: Uint8Array[], distance: number, extra: object) =>
        (await render(device, await load(device, quadGltf(material, images, 1), new float3(0.3, -0.4, -1), 0.5), distance, [["SkyVisibility", "Sky", {}], ["DeferredLighting", "Light", { shadowMode: "None", ...extra }]], kLightingEdges, ["Light.color"]))[0]!;
    for (const [name, material, images] of cases)
        for (const distance of [3, -3]) {
            await shadeOf(material, images, distance, {});
            for (const v of [false, true]) {
                let threw = false;
                try {
                    await shadeOf(material, images, distance, { productionNormalsLod: v });
                } catch (e) {
                    threw = String(e).includes("removed property");
                }
                expectEq(threw, true, `${name} ${distance > 0 ? "front" : "back"}: removed property productionNormalsLod ${v} throws`);
            }
        }
    const flat = { pbrMetallicRoughness: { baseColorTexture: { index: 1 }, metallicFactor: 0, roughnessFactor: 1 } };
    expectEq(same(await shadeOf(mapped, [normal, white], 3, {}), await shadeOf(flat, [normal, white], 3, {})), false, "default: the normal map changes the shading");
});

gpuTest("GltfTextureSlots.anisotropyUsesGeneratedTangents", async ({ device }) => {
    // KHR_materials_anisotropy on a mesh without TANGENT (and without a normal map): the direction lives in the
    // generated MikkTSpace tangent frame, so rotating the UVs by 90 degrees must rotate the stretched highlight.
    const material = { pbrMetallicRoughness: { baseColorFactor: [0, 0, 0, 1], metallicFactor: 0, roughnessFactor: 0.3 }, extensions: { KHR_materials_anisotropy: { anisotropyStrength: 0.9 } } };
    const stretch = async (uv0Map?: (u: number, v: number) => [number, number]) => {
        const scene = await GltfImporter.importFromBytes(device, quadGltf(material, [], 1, undefined, uv0Map), "", [{ type: LightType.Directional, dirW: new float3(0, 0, -1), intensity: new float3(5, 5, 5) }]);
        scene.setEnvMap(new EnvMap(device, { width: 1, height: 1, data: new Float32Array([0, 0, 0, 1]) } as never));
        const [color] = await render(device, scene, 1.6, kLighting, kLightingEdges, ["Light.color"]);
        let sum = 0, sx = 0, sy = 0, sxx = 0, syy = 0;
        for (let y = 0; y < kSize; y++)
            for (let x = 0; x < kSize; x++) {
                const w = color![(y * kSize + x) * 4]!;
                sum += w; sx += w * x; sy += w * y; sxx += w * x * x; syy += w * y * y;
            }
        const mx = sx / sum, my = sy / sum;
        return (sxx / sum - mx * mx) / (syy / sum - my * my);
    };
    const straight = await stretch();
    const rotated = await stretch((u, v) => [v, 1 - u]);
    expectEq(Math.abs(Math.log(straight)) > 0.4 && Math.abs(Math.log(rotated)) > 0.4 && Math.sign(Math.log(straight)) !== Math.sign(Math.log(rotated)), true, `generated tangents follow the UVs (xx/yy ${straight} vs rotated UVs ${rotated})`);
});

gpuTest("SkyVisibility.followsItsConnectedVBufferNormalPolicy", async ({ device }) => {
    const normalMap = png(1, 1, () => [204, 128, 230, 255]);
    const material = { pbrMetallicRoughness: { metallicFactor: 0, roughnessFactor: 1 }, normalTexture: { index: 0 } };
    const scene = await load(device, quadGltf(material, [normalMap], 2, undefined, undefined, [Math.sqrt(0.84), 0, -0.4],
        [0.4, 0, Math.sqrt(0.84), 1]), new float3(0, 0, -1), 1);
    scene.camera.setPosition(new float3(-3, 0, 0.6));
    scene.camera.setTarget(new float3(0, 0, 0));
    scene.camera.setAspectRatio(1);
    const graph = new RenderGraph(device, "SkyVisibilityConnectedVBufferPolicy");
    graph.onResize(kSize, kSize);
    graph.addPass(createPass(device, "GBufferRaster", { samplePattern: "Center", adjustShadingNormals: false }), "Raw");
    graph.addPass(createPass(device, "GBufferRaster", { samplePattern: "Center", adjustShadingNormals: true }), "Adjusted");
    for (const [producer, sky] of [["Raw", "RawSky"], ["Adjusted", "AdjustedSky"]]) {
        graph.addPass(createPass(device, "SkyVisibility", { analyticLights: false, gridSize: 16 }), sky!);
        graph.addEdge(`${producer}.vbuffer`, `${sky}.vbuffer`);
        graph.addEdge(`${producer}.viewW`, `${sky}.viewW`);
        graph.markOutput(`${sky}.skyIndirect`);
    }
    graph.markOutput("Raw.posW");
    graph.markOutput("Raw.guideNormalW");
    graph.markOutput("Adjusted.guideNormalW");
    graph.setScene(scene);
    await graph.init();
    graph.execute(device.renderContext);
    const [raw, adjusted, pos, rawNormal, adjustedNormal] = await Promise.all(["RawSky.skyIndirect", "AdjustedSky.skyIndirect", "Raw.posW", "Raw.guideNormalW", "Adjusted.guideNormalW"].map(
        name => readOutput(device, graph, name)));
    let rawVisibility = 0, adjustedVisibility = 0, pixels = 0;
    for (let i = 0; i < raw!.length; i += 4) {
        if (pos![i + 3] === 0) continue;
        rawVisibility += raw![i + 3]!;
        adjustedVisibility += adjusted![i + 3]!;
        pixels++;
    }
    expectEq(pixels > 100, true, "grazing panel covers sufficient pixels");
    rawVisibility /= pixels;
    adjustedVisibility /= pixels;
    const pixel = (kSize / 2 * kSize + kSize / 2) * 4;
    console.error(`# per-V-buffer sky: pixels=${pixels} raw=${rawVisibility}, normal=${rawNormal!.slice(pixel, pixel + 3)} adjusted=${adjustedVisibility}, normal=${adjustedNormal!.slice(pixel, pixel + 3)}`);
    expectEq(adjustedVisibility - rawVisibility > 0.15, true, "SkyVisibility reads the policy from its own V-buffer producer");

    // Keep the actual textures alive and rebind them as externals after deleting their producer.
    // Nothing publishes a policy for these textures in the next execution.
    const rebindVBuffer = graph.getOutput("Adjusted.vbuffer")!;
    const rebindView = graph.getOutput("Adjusted.viewW")!;
    graph.unmarkOutput("Adjusted.guideNormalW");
    graph.removePass("Adjusted");
    graph.setInput("AdjustedSky.vbuffer", rebindVBuffer);
    graph.setInput("AdjustedSky.viewW", rebindView);
    graph.execute(device.renderContext);
    const rebound = await readOutput(device, graph, "AdjustedSky.skyIndirect");
    const freshRaw = await readOutput(device, graph, "RawSky.skyIndirect");
    let differentComponents = 0;
    for (let i = 0; i < rebound.length; i++) {
        if (rebound[i] !== freshRaw[i]) differentComponents++;
    }
    console.error(`# rebind V-buffer sky: components differing from raw=${differentComponents}`);
    expectEq(differentComponents, 0, "external V-buffer must not retain the removed producer's adjustment policy");
});

gpuTest("GltfTextureSlots.requiredSpecGlossUsesLinearFactorsAndGlossAlpha", async ({ device }) => {
    const name = "KHR_materials_pbrSpecularGlossiness";
    const diffuse = png(1, 1, () => [128, 200, 80, 192]);
    // The diffuse slot uses UV0, while the gloss slot uses UV1 to read the right texel.
    // Zero alpha is valid gloss data and must not erase the specular RGB.
    const linear = (byte: number) => ((byte / 255 + 0.055) / 1.055) ** 2.4;
    const diffuseFactor = [0.8, 0.6, 0.4, 0.8];
    const specularFactor = [0.6, 0.2, 0.9];
    const sun = new float3(0, 0, -1);

    const image = async (extension: object, images: Uint8Array[]) => {
        const material = {
            alphaMode: "MASK",
            alphaCutoff: 0.5,
            pbrMetallicRoughness: { baseColorFactor: [0, 0, 0, 0], metallicFactor: 1 },
            extensions: { [name]: extension },
        };
        const doc = JSON.parse(new TextDecoder().decode(quadGltf(material, images, 1, () => [0.75, 0.5])));
        doc.extensionsUsed = [name];
        doc.extensionsRequired = [name];
        const scene = await load(device, new TextEncoder().encode(JSON.stringify(doc)), sun, 0);
        const [spec, diff, pos] = await render(device, scene, 3, [], [], ["G.specRough", "G.diffuseOpacity", "G.posW"]);
        scene.destroy();
        const i = (kSize * (kSize / 2) + kSize / 2) * 4;
        expectEq(pos![i + 3] !== 0, true, "extension diffuse alpha passes the mask despite the core fallback's zero alpha");
        return { spec: Array.from(spec!.subarray(i, i + 4)), diff: Array.from(diff!.subarray(i, i + 4)) };
    };

    for (const glossByte of [0, 128]) {
        const expectedRoughness = 1 - 0.75 * glossByte / 255;
        const specular = png(2, 1, (x) => x === 0 ? [16, 32, 64, 224] : [220, 128, 192, glossByte]);
        const result = await image({
            diffuseFactor,
            diffuseTexture: { index: 0 },
            specularFactor,
            specularGlossinessTexture: { index: 1, texCoord: 1 },
            glossinessFactor: 0.75,
        }, [diffuse, specular]);
        const f0 = specularFactor.map((factor, c) => factor * linear([220, 128, 192][c]!));
        const reference = await image({
            diffuseFactor: [0.8 * linear(128), 0.6 * linear(200), 0.4 * linear(80), 0.8 * 192 / 255],
            specularFactor: f0,
            glossinessFactor: 1 - expectedRoughness,
        }, []);
        const expected = [...f0, expectedRoughness];
        expectEq(result.spec.every((v, c) => Math.abs(v - expected[c]!) < 4e-3), true,
            `specular F0 and roughness: got ${result.spec}, expected ${expected}`);
        expectEq(result.diff.slice(0, 3).every((v, c) => v > 0 && Math.abs(v - reference.diff[c]!) < 4e-3), true,
            `textured and constant diffuse agree: ${result.diff} vs ${reference.diff}`);
    }
});

gpuTest("GltfTextureSlots.authoredFiltersAndWrapPerTexture", async ({ device }) => {
    const palette = png(2, 2, (x, y) => [255 * x, 255 * y, 0, 255]);
    const material = { pbrMetallicRoughness: { baseColorTexture: { index: 0 }, metallicFactor: 0 }, emissiveFactor: [1, 1, 1], emissiveTexture: { index: 1 } };
    const source = JSON.parse(new TextDecoder().decode(quadGltf(material, [palette], 1, undefined,
        (u, v) => [1.17 + u * 0.04, -0.27 + v * 0.04])));
    source.samplers = [
        { magFilter: 9728, minFilter: 9728, wrapS: 33071, wrapT: 33648 },
        { magFilter: 9729, minFilter: 9729, wrapS: 10497, wrapT: 10497 },
    ];
    // Both texture objects reference one image, with different filter and wrap modes.
    source.textures = [{ source: 0, sampler: 0 }, { source: 0, sampler: 1 }];
    const scene = await GltfImporter.importFromBytes(device, new TextEncoder().encode(JSON.stringify(source)), "");
    const base = scene.materials[0]!.basic.texBaseColor!;
    const emission = scene.materials[0]!.basic.texEmissive!;
    const baseSampler = scene.getMaterialTextureSampler(base)!;
    expectEq(baseSampler.magFilter, "nearest", "base filter is visible as a material texture property");
    expectEq(baseSampler.wrapV, "mirror-repeat", "mirror is retained");
    expectEq(scene.getMaterialTextureSampler(emission)?.minFilter, "linear", "shared image keeps independent settings");

    const names = ["G.diffuseOpacity", "G.emissive", "G.posW"];
    const [albedo, emissive, cover] = await render(device, scene, 3, [], [], names);
    const center = (Math.floor(kSize / 2) * kSize + Math.floor(kSize / 2)) * 4;
    expectEq(cover![center + 3] !== 0, true, "quad covers the measured pixel");
    expectEq(albedo![center]! > 0.9 && albedo![center + 1]! < 1e-4, true, `clamp U and mirror V select the red corner (${albedo![center]}, ${albedo![center + 1]})`);
    expectEq(emissive![center]! < 0.19 && emissive![center + 1]! > 0.94, true, "the second slot independently repeats to the green corner");

    scene.setMaterialTextureSampler(base, { ...baseSampler, wrapU: "repeat" });
    const [edited, emissiveAfter] = await render(device, scene, 3, [], [], names);
    expectEq(edited![center]! < 1e-4, true, "editing wrap U changes the first slot to the left column");
    expectEq(emissiveAfter![center + 1], emissive![center + 1], "the second slot is unchanged");

    // With linear magnification, the seam repeats and interpolates its two edge texels.
    scene.setMaterialTextureSampler(base, { ...baseSampler, magFilter: "linear", wrapU: "repeat" });
    const [linear] = await render(device, scene, 3, [], [], names);
    expectEq(linear![center]! > 0.06 && linear![center]! < 0.19, true, "linear filtering blends at the repeat seam");
});

gpuTest("GltfTextureSlots.authoredMinFilterChoosesMipChain", async ({ device }) => {
    const checker = png(64, 64, (x, y) => {
        const c = ((x + y) & 1) * 255;
        return [c, c, c, 255];
    });
    // G.emissive reads sampled radiance directly, without the BSDF albedo weight.
    const material = { emissiveFactor: [1, 1, 1], emissiveTexture: { index: 0 } };
    const source = JSON.parse(new TextDecoder().decode(quadGltf(material, [checker], 1, undefined, (u, v) => [u * 16, v * 16])));
    source.samplers = [{ magFilter: 9728, minFilter: 9986 }];
    source.textures[0].sampler = 0;
    const scene = await GltfImporter.importFromBytes(device, new TextEncoder().encode(JSON.stringify(source)), "");
    const handle = scene.materials[0]!.basic.texEmissive!;
    const [mipped, cover] = await render(device, scene, 3, [], [], ["G.emissive", "G.posW"]);
    scene.setMaterialTextureSampler(handle, { ...scene.getMaterialTextureSampler(handle)!, mipFilter: "none" });
    const [base] = await render(device, scene, 3, [], [], ["G.emissive"]);
    let covered = 0;
    let mippedMidtones = 0;
    let baseMidtones = 0;
    for (let i = 0; i < cover!.length; i += 4) {
        if (cover![i + 3] === 0) continue;
        covered++;
        if (mipped![i]! > 0.4 && mipped![i]! < 0.6) mippedMidtones++;
        if (base![i]! > 1e-4 && base![i]! < 0.9999) baseMidtones++;
    }
    expectEq(covered > 100 && mippedMidtones > 0.95 * covered, true, `mip filter averages the checker (${mippedMidtones}/${covered})`);
    expectEq(baseMidtones, 0, "nearest with no mips only samples original checker texels");
});
