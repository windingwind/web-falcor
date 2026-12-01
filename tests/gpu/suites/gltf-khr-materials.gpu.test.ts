/** Rendered behaviour of the glTF material-extension mappings (CPU tests cover the material descriptions). */
import { encode } from "fast-png";
import { EnvMap, LightType, Scene, TextureManager, float2, float3, float4, type Device, type SceneMaterialDesc } from "@web-falcor/falcor";
import { decodeGltfTextureImage } from "../../../packages/falcor/src/Scene/Importer/GltfTextureImage.js";
import { buildGltfMaterials, type GltfMaterialInput } from "../../../packages/falcor/src/Scene/Importer/GltfMaterialTextures.js";
import samples from "../../../packages/falcor/tests/fixtures/khronos/materials.json" with { type: "json" };
import { gpuTest, expectEq } from "../harness/registry.js";
import { buildGraph, type PassDecl } from "./fx-helpers.js";
import { readOutput } from "./gltf-finite-read.js";

const kSize = 64;
const kCenter = ((kSize / 2) * kSize + kSize / 2) * 4;

/** A unit panel in the z = 0 plane facing +Z. */
function panel() {
    return {
        materialID: 0,
        vertices: [new float3(-1, -1, 0), new float3(1, -1, 0), new float3(1, 1, 0), new float3(-1, 1, 0)].map((position, index) => ({
            position,
            normal: new float3(0, 0, 1),
            tangent: new float4(1, 0, 0, 1),
            texCrd: new float2(index === 1 || index === 2 ? 1 : 0, index >= 2 ? 1 : 0),
        })),
        indices: new Uint32Array([0, 1, 2, 0, 2, 3]),
    };
}

/** Linear radiance at the panel centre under a sun and a uniform sky, seen from +Z or from behind. */
async function renderCenter(
    device: Device,
    materials: SceneMaterialDesc[],
    manager: TextureManager,
    o: { sun: number; sky: number; behind?: boolean; graph?: "Raster" | "PathTracer" | "Production"; exposure?: number },
): Promise<number[]> {
    // Grazing mirror geometry: the camera sits at 78.7 degrees from the normal and the sun shines from the mirrored
    // direction, so H = N and Schlick's Fresnel at F0 = 0 is 0.8^5 = 0.34; any lobe left active shows a glint.
    const sun = { type: LightType.Directional, dirW: new float3(0, 0.98, -0.196), intensity: new float3(o.sun, o.sun, o.sun) };
    const scene = new Scene(device, [panel()], materials, [sun], manager);
    scene.setEnvMap(new EnvMap(device, { width: 1, height: 1, data: new Float32Array([o.sky, o.sky, o.sky, 1]) } as never));
    scene.camera.setPosition(new float3(0, 4, o.behind ? -0.8 : 0.8));
    scene.camera.setTarget(new float3(0, 0, 0));
    scene.camera.setAspectRatio(1);
    const edges: [string, string][] = [
        ["G.vbuffer", "Light.vbuffer"],
        ["G.viewW", "Light.viewW"],
    ];
    let passes: PassDecl[];
    let output = "Light.color";
    if (o.graph === "Production") {
        // recipes.base_program: CSM -> DeferredLighting(LambertGGX, ShadowMap, envSpecularOcclusion Auto) -> ToneMapper(Aces).
        passes = [
            ["CascadedShadowMap", "CSM"],
            ["DeferredLighting", "Light", { brdf: "LambertGGX", shadowMode: "ShadowMap", envSpecularOcclusion: "Auto" }],
            ["ToneMapper", "T", { ...kProductionToneMapper, exposureCompensation: o.exposure ?? 0 }],
        ];
        edges.push(["CSM.shadowMap", "Light.shadowMap"], ["Light.color", "T.src"]);
        output = "T.dst";
    } else if (o.graph === "PathTracer") passes = [["MinimalPathTracer", "Light", { maxBounces: 2 }]];
    else passes = [["DeferredLighting", "Light", { brdf: "Material", shadowMode: "None" }]];
    const graph = buildGraph(device, scene, passes, edges, ["Light.color", output], kSize, kSize);
    graph.execute(device.renderContext);
    const pixel = async (name: string) => {
        const color = await readOutput(device, graph, name);
        return [color[kCenter]!, color[kCenter + 1]!, color[kCenter + 2]!];
    };
    return o.graph === "Production" ? [...(await pixel("Light.color")), ...(await pixel(output))] : pixel(output);
}

const kProductionToneMapper = {
    operator: "Aces",
    autoExposure: false,
    useSceneMetadata: false,
    filmSpeed: 100,
    fNumber: 1,
    shutter: 1,
    outputFormat: "RGBA32Float",
    whiteBalance: false,
};

const close = (a: number[], b: readonly number[], tolerance: number) => a.every((value, index) => Math.abs(value - b[index]!) <= tolerance);

gpuTest("GltfKhrMaterials.unlitShowsLinearBaseColourUnderAnyLight", async ({ device }) => {
    const manager = new TextureManager();
    const materials = await buildGltfMaterials(samples.UnlitTest as GltfMaterialInput[], [], manager);
    const orange = [1, 0.217637640824031, 0];
    for (const graph of ["Raster", "PathTracer"] as const) {
        for (const [sun, sky] of [[0, 0], [3, 0.5], [30, 2]] as const) {
            const pixel = await renderCenter(device, materials, manager, { sun, sky, graph });
            expectEq(close(pixel, orange, 2e-3), true, `${graph}: unlit pixel ${pixel} equals the base colour with sun ${sun}, sky ${sky}`);
        }
    }
});

gpuTest("GltfKhrMaterials.unlitTextureAndBackFace", async ({ device }) => {
    const manager = new TextureManager();
    // sRGB 188 decodes to linear ~0.5; factor 0.5 makes the expected linear red ~0.25.
    const texture = await decodeGltfTextureImage(
        new Blob([new Uint8Array(encode({ width: 1, height: 1, channels: 4, depth: 8, data: new Uint8Array([188, 188, 188, 255]) }))]),
    );
    const material: GltfMaterialInput = {
        pbrMetallicRoughness: { baseColorTexture: { index: 0 }, baseColorFactor: [0.5, 1, 1, 1] },
        doubleSided: true,
        extensions: { KHR_materials_unlit: {} },
    };
    const materials = await buildGltfMaterials([material], [texture], manager);
    const linear = ((188 / 255 + 0.055) / 1.055) ** 2.4;
    const expected = [0.5 * linear, linear, linear];
    for (const behind of [false, true]) {
        const pixel = await renderCenter(device, materials, manager, { sun: 10, sky: 1, behind });
        expectEq(close(pixel, expected, 6e-3), true, `textured unlit ${behind ? "back" : "front"} face ${pixel} equals ${expected}`);
    }
});

gpuTest("GltfKhrMaterials.singleSidedEmissionShowsFromBehind", async ({ device }) => {
    // Regression (A90): Blender's render (Cycles 4.4.3, synthetic quad) shows a single-sided KHR_materials_unlit
    // surface in its base colour from both sides and a single-sided lit emissive quad from both sides.
    const manager = new TextureManager();
    const unlit = await buildGltfMaterials([{ ...samples.UnlitTest[0]!, doubleSided: false }] as GltfMaterialInput[], [], manager);
    const orange = [1, 0.217637640824031, 0];
    for (const graph of ["Raster", "PathTracer", "Production"] as const) {
        for (const behind of [false, true]) {
            const pixel = (await renderCenter(device, unlit, manager, { sun: 3, sky: 0.5, behind, graph })).slice(0, 3);
            expectEq(close(pixel, orange, 2e-3), true, `${graph}: single-sided unlit ${behind ? "back" : "front"} face ${pixel} equals the base colour`);
        }
    }
    const litEmissive = await buildGltfMaterials([{ pbrMetallicRoughness: { baseColorFactor: [0, 0, 0, 1], metallicFactor: 1 }, emissiveFactor: [1, 0.2, 0], doubleSided: false }] as GltfMaterialInput[], [], manager);
    const front = await renderCenter(device, litEmissive, manager, { sun: 0, sky: 0, graph: "Raster" });
    const back = await renderCenter(device, litEmissive, manager, { sun: 0, sky: 0, behind: true, graph: "Raster" });
    expectEq(front[0]! > 0.5 && close(back, front, 2e-3), true, `lit emissive emits from both faces (front ${front}, back ${back})`);
});

gpuTest("GltfKhrMaterials.unlitInProductionGraph", async ({ device }) => {
    // The v2r graph: LambertGGX has its own Schlick and envBRDFApprox has a bias, neither of which reads the lobes.
    const manager = new TextureManager();
    const materials = await buildGltfMaterials(samples.UnlitTest as GltfMaterialInput[], [], manager);
    const orange = [1, 0.217637640824031, 0];
    for (const exposure of [0, 2]) {
        let reference: number[] | undefined;
        for (const [sun, sky] of [[0, 0], [3, 0.5], [30, 2]] as const) {
            const pixel = await renderCenter(device, materials, manager, { sun, sky, graph: "Production", exposure });
            const linear = pixel.slice(0, 3),
                mapped = pixel.slice(3);
            expectEq(close(linear, orange, 2e-3), true, `production lighting ${linear} equals the base colour with sun ${sun}, sky ${sky}`);
            reference ??= mapped;
            expectEq(close(mapped, reference, 1e-5), true, `tone-mapped unlit ${mapped} at EV ${exposure} ignores sun ${sun}, sky ${sky}`);
        }
    }
});

/** Production-graph linear radiance at the panel centre, camera and sun mirrored to the front (+Z) or back (-Z). */
async function renderLitSide(device: Device, materials: SceneMaterialDesc[], manager: TextureManager, back: boolean, backFaceShadingNormal?: boolean, lighting: Record<string, unknown> = {}): Promise<number[]> {
    const side = back ? -1 : 1;
    const sun = { type: LightType.Directional, dirW: new float3(0.2, -0.3, -side), intensity: new float3(3, 3, 3) };
    const scene = new Scene(device, [panel()], materials, [sun], manager);
    scene.setEnvMap(new EnvMap(device, { width: 1, height: 1, data: new Float32Array([0.4, 0.5, 0.7, 1]) } as never));
    scene.camera.setPosition(new float3(0.5, 1, 3 * side));
    scene.camera.setTarget(new float3(0, 0, 0));
    scene.camera.setAspectRatio(1);
    const graph = buildGraph(
        device,
        scene,
        [
            ["CascadedShadowMap", "CSM"],
            ["DeferredLighting", "Light", { brdf: "LambertGGX", shadowMode: "ShadowMap", envSpecularOcclusion: "Auto", ...(backFaceShadingNormal !== undefined && { backFaceShadingNormal }), ...lighting }],
        ],
        [
            ["G.vbuffer", "Light.vbuffer"],
            ["G.viewW", "Light.viewW"],
            ["CSM.shadowMap", "Light.shadowMap"],
        ],
        ["Light.color"],
        kSize,
        kSize,
    );
    graph.execute(device.renderContext);
    const color = await readOutput(device, graph, "Light.color");
    return [color[kCenter]!, color[kCenter + 1]!, color[kCenter + 2]!];
}

gpuTest("GltfKhrMaterials.doubleSidedBackFaceIsLitLikeFront", async ({ device }) => {
    // Temple lead (f7ce grass cards): a double-sided lit surface seen from behind must shade like its mirrored front.
    // A1c is behind the DeferredLighting flag backFaceShadingNormal (off in stack/6, on in stack/6.1); this runs it on.
    const texture = await decodeGltfTextureImage(
        new Blob([new Uint8Array(encode({ width: 1, height: 1, channels: 4, depth: 8, data: new Uint8Array([120, 200, 90, 255]) }))]),
    );
    const cases: [string, GltfMaterialInput][] = [
        ["opaque", { pbrMetallicRoughness: { baseColorFactor: [0.8, 0.6, 0.4, 1], metallicFactor: 0, roughnessFactor: 0.6 }, doubleSided: true }],
        [
            "textured MASK",
            { pbrMetallicRoughness: { baseColorTexture: { index: 0 }, metallicFactor: 0, roughnessFactor: 0.8 }, alphaMode: "MASK", doubleSided: true },
        ],
    ];
    for (const [label, material] of cases) {
        const manager = new TextureManager();
        const materials = await buildGltfMaterials([material], [texture], manager);
        const front = await renderLitSide(device, materials, manager, false, true);
        const back = await renderLitSide(device, materials, manager, true, true);
        expectEq(front[1]! > 0.05, true, `${label}: the lit front ${front} is not dark`);
        expectEq(close(back, front, 1e-3 + 1e-3 * Math.max(...front)), true, `${label}: back face ${back} shades like the mirrored front ${front}`);
    }
});

gpuTest("GltfKhrMaterials.backFaceShadingNormalIsOffByDefault", async ({ device }) => {
    // Stack/6 gate (conductor ruling on the rc4 Blender COMPAT): without the backFaceShadingNormal property DeferredLighting
    // shades as before A1c (d9598322), so a double-sided panel lit from behind keeps the interpolated normal and stays
    // darker than its mirrored front (no direct light). Fails on rc4 b8e17e0f, where A1c was always on.
    const manager = new TextureManager();
    const material: GltfMaterialInput = { pbrMetallicRoughness: { baseColorFactor: [0.8, 0.6, 0.4, 1], metallicFactor: 0, roughnessFactor: 0.6 }, doubleSided: true };
    const materials = await buildGltfMaterials([material], [], manager);
    const front = await renderLitSide(device, materials, manager, false);
    const back = await renderLitSide(device, materials, manager, true);
    expectEq(front[1]! > 0.05, true, `the lit front ${front} is not dark`);
    expectEq(back[1]! < 0.5 * front[1]!, true, `default (flag off): back face ${back} stays darker than the mirrored front ${front}`);
});

gpuTest("GltfKhrMaterials.transmissionCompositeIsOffByDefault", async ({ device }) => {
    // A2b (unfinished feature, default-off switch): DeferredLighting's in-lighting glass composite is Off unless the
    // transmission property says Auto. With the importer gate open, so the material really has specularTransmission,
    // the default render is bitwise the explicit Off render, and Auto differs (the switch reaches the composite).
    const yellow = (samples.TransmissionTest as GltfMaterialInput[]).find((material) => material.name === "YellowTrans")!;
    const manager = new TextureManager();
    const materials = await buildGltfMaterials([{ ...yellow, doubleSided: true }], [], manager, false, {}, true);
    const absent = await renderLitSide(device, materials, manager, false);
    const off = await renderLitSide(device, materials, manager, false, undefined, { transmission: "Off" });
    const auto = await renderLitSide(device, materials, manager, false, undefined, { transmission: "Auto" });
    console.log(`[transmissionDefault] absent=${absent.join(",")} auto=${auto.join(",")}`);
    expectEq(absent.every((v, i) => Object.is(v, off[i])), true, `default ${absent} is bitwise the explicit Off render ${off}`);
    expectEq(auto.some((v, i) => v !== off[i]), true, `Auto ${auto} differs from Off ${off}`);
});

gpuTest("GltfKhrMaterials.glassRendersAsTodayWhileGated", async ({ device }) => {
    // Stack/6 glass fallback: with kImportGltfTransmission false, TransmissionTest's factor-only YellowTrans renders the
    // pre-A2a glass pixel (1.118, 1.242, 0.181, measured on the aaa13c12-era importer, records run1); with the gate open
    // it is the near-black reflection-only look until the A2b composite (stack/6.1).
    const yellow = (samples.TransmissionTest as GltfMaterialInput[]).find((material) => material.name === "YellowTrans")!;
    const shade = async (importTransmission: boolean) => {
        const manager = new TextureManager();
        const materials = await buildGltfMaterials([{ ...yellow, doubleSided: true }], [], manager, false, {}, importTransmission);
        return renderLitSide(device, materials, manager, false);
    };
    const gated = await shade(false);
    const open = await shade(true);
    console.log(`[glassGate] gated=${gated.join(",")} open=${open.join(",")}`);
    expectEq(close(gated, [1.117858648300171, 1.241997241973877, 0.1812944859266281], 1e-5), true, `gated glass ${gated} matches the pre-A2a render`);
    expectEq(open[0]! < 0.1, true, `open gate gives the reflection-only interim look (${open})`);
});

/** Production-graph linear radiance at the panel points nearest (x, 0, 0) for each x, viewed from +Z. */
async function renderPanelPoints(device: Device, materials: SceneMaterialDesc[], manager: TextureManager, xs: number[]): Promise<number[][]> {
    const sun = { type: LightType.Directional, dirW: new float3(0.2, -0.3, -1), intensity: new float3(3, 3, 3) };
    const scene = new Scene(device, [panel()], materials, [sun], manager);
    scene.setEnvMap(new EnvMap(device, { width: 1, height: 1, data: new Float32Array([0.4, 0.5, 0.7, 1]) } as never));
    scene.camera.setPosition(new float3(0, 0, 3));
    scene.camera.setTarget(new float3(0, 0, 0));
    scene.camera.setAspectRatio(1);
    const graph = buildGraph(
        device,
        scene,
        [
            ["CascadedShadowMap", "CSM"],
            ["DeferredLighting", "Light", { brdf: "LambertGGX", shadowMode: "ShadowMap", envSpecularOcclusion: "Auto" }],
        ],
        [
            ["G.vbuffer", "Light.vbuffer"],
            ["G.viewW", "Light.viewW"],
            ["CSM.shadowMap", "Light.shadowMap"],
        ],
        ["Light.color"],
        kSize,
        kSize,
    );
    graph.execute(device.renderContext);
    const color = await readOutput(device, graph, "Light.color");
    const position = await readOutput(device, graph, "G.posW");
    return xs.map((x) => {
        let best = -1,
            bestDistance = Infinity;
        for (let pixel = 0; pixel < kSize * kSize; pixel++) {
            if (position[pixel * 4 + 3] === 0) continue;
            const distance = Math.hypot(position[pixel * 4]! - x, position[pixel * 4 + 1]!);
            if (distance < bestDistance) [best, bestDistance] = [pixel, distance];
        }
        return [color[best * 4]!, color[best * 4 + 1]!, color[best * 4 + 2]!];
    });
}

gpuTest("GltfKhrMaterials.transmissionTextureMasksPerTexel", async ({ device }) => {
    // A2c: transmissionTexture R is a per-texel weight. Left texel R 0 must shade exactly like the opaque material,
    // right texel R 255 exactly like the untextured transmitter (TransmissionTest's masked cases in miniature).
    // 8 texels, left half R 0 and right half R 255, so bilinear filtering (wrapping) at u = 0.25 and 0.75 only meets
    // texels of the same value.
    const maskTexels = new Uint8Array(8 * 4).map((_value, index) => (index % 4 === 3 || index >= 16 ? 255 : 0));
    const mask = await decodeGltfTextureImage(new Blob([new Uint8Array(encode({ width: 8, height: 1, channels: 4, depth: 8, data: maskTexels }))]));
    const base = { baseColorFactor: [0.9, 0.8, 0.7, 1], metallicFactor: 0, roughnessFactor: 0.5 };
    const render = async (material: GltfMaterialInput, textures: (typeof mask)[]) => {
        const manager = new TextureManager();
        return renderPanelPoints(device, await buildGltfMaterials([material], textures, manager, false, {}, true), manager, [-0.5, 0.5]);
    };
    const [maskedLeft, maskedRight] = await render(
        { pbrMetallicRoughness: base, extensions: { KHR_materials_transmission: { transmissionFactor: 1, transmissionTexture: { index: 0 } } } },
        [mask],
    );
    const [opaqueLeft] = await render({ pbrMetallicRoughness: base, doubleSided: true }, []);
    const [, glassRight] = await render({ pbrMetallicRoughness: base, extensions: { KHR_materials_transmission: { transmissionFactor: 1 } } }, []);
    expectEq(close(maskedLeft!, opaqueLeft!, 2e-3), true, `weight-0 texel ${maskedLeft} shades like the opaque material ${opaqueLeft}`);
    expectEq(close(maskedRight!, glassRight!, 2e-3), true, `weight-1 texel ${maskedRight} shades like the untextured transmitter ${glassRight}`);
    expectEq(maskedLeft![0]! > maskedRight![0]! + 0.05, true, `the opaque half ${maskedLeft} is brighter than the transmitting half ${maskedRight}`);
});

gpuTest("GltfKhrMaterials.specularScalesDielectricF0", async ({ device }) => {
    // KHR_materials_specular: F0 = min(F0(ior) * specularColor, 1) * specularFactor. With a black base colour, no lights
    // and a white sky, DeferredLighting's material BRDF shows exactly sky * specular reflectance = F0.
    const halfAlpha = await decodeGltfTextureImage(
        new Blob([new Uint8Array(encode({ width: 1, height: 1, channels: 4, depth: 8, data: new Uint8Array([0, 0, 0, 128]) }))]),
    );
    const base = { baseColorFactor: [0, 0, 0, 1], metallicFactor: 0, roughnessFactor: 0.5 };
    const shade = async (material: GltfMaterialInput, textures: (typeof halfAlpha)[] = []) => {
        const manager = new TextureManager();
        const materials = await buildGltfMaterials([material], textures, manager, false, {}, undefined, true); // specular gate open
        const scene = new Scene(device, [panel()], materials, [], manager);
        scene.setEnvMap(new EnvMap(device, { width: 1, height: 1, data: new Float32Array([1, 1, 1, 1]) } as never));
        scene.camera.setPosition(new float3(0, 0, 3));
        scene.camera.setTarget(new float3(0, 0, 0));
        scene.camera.setAspectRatio(1);
        const graph = buildGraph(device, scene, [["DeferredLighting", "Light", { brdf: "Material", shadowMode: "None", analyticLights: false }]], [["G.vbuffer", "Light.vbuffer"], ["G.viewW", "Light.viewW"]], ["Light.color"], kSize, kSize);
        graph.execute(device.renderContext);
        const color = await readOutput(device, graph, "Light.color");
        return [color[kCenter]!, color[kCenter + 1]!, color[kCenter + 2]!];
    };
    const plain = await shade({ pbrMetallicRoughness: base });
    const tinted = await shade({ pbrMetallicRoughness: base, extensions: { KHR_materials_specular: { specularFactor: 0.5, specularColorFactor: [1, 0.5, 0.25] } } });
    const textured = await shade({ pbrMetallicRoughness: base, extensions: { KHR_materials_specular: { specularTexture: { index: 0 } } } }, [halfAlpha]);
    expectEq(close(plain, [0.04, 0.04, 0.04], 2e-3), true, `no extension keeps F0 0.04: ${plain}`);
    expectEq(close(tinted, [0.02, 0.01, 0.005], 1e-3), true, `factor 0.5, colour (1, 0.5, 0.25): ${tinted}`);
    expectEq(close(textured, [0.04 * (128 / 255), 0.04 * (128 / 255), 0.04 * (128 / 255)], 1e-3), true, `specularTexture alpha 128: ${textured}`);
});

/** Centre pixel of a panel material in DeferredLighting under a sun and a uniform sky, camera at `eye`. */
async function shadePanel(device: Device, material: GltfMaterialInput, o: { brdf: "LambertGGX" | "Material"; eye: float3; sunDir: float3; sun: number; sky: number }): Promise<number[]> {
    const manager = new TextureManager();
    const materials = await buildGltfMaterials([material], [], manager, false, {}, undefined, true); // specular gate open
    const scene = new Scene(device, [panel()], materials, [{ type: LightType.Directional, dirW: o.sunDir, intensity: new float3(o.sun, o.sun, o.sun) }], manager);
    scene.setEnvMap(new EnvMap(device, { width: 1, height: 1, data: new Float32Array([o.sky, o.sky, o.sky, 1]) } as never));
    scene.camera.setPosition(o.eye);
    scene.camera.setTarget(new float3(0, 0, 0));
    scene.camera.setAspectRatio(1);
    const graph = buildGraph(device, scene, [["DeferredLighting", "Light", { brdf: o.brdf, shadowMode: "None" }]], [["G.vbuffer", "Light.vbuffer"], ["G.viewW", "Light.viewW"]], ["Light.color"], kSize, kSize);
    graph.execute(device.renderContext);
    const color = await readOutput(device, graph, "Light.color");
    return [color[kCenter]!, color[kCenter + 1]!, color[kCenter + 2]!];
}

gpuTest("GltfKhrMaterials.specularFactorZeroHasNoGrazingReflection", async ({ device }) => {
    // The specular weight scales F90 too: specularFactor 0 means no specular, even at grazing angles.
    const grazing = { eye: new float3(0, 4, 0.8), sunDir: new float3(0, 0.98, -0.196), sun: 3, sky: 1 };
    const black = { baseColorFactor: [0, 0, 0, 1], metallicFactor: 0, roughnessFactor: 0.4 };
    for (const brdf of ["LambertGGX", "Material"] as const) {
        const plain = await shadePanel(device, { pbrMetallicRoughness: black }, { brdf, ...grazing });
        const none = await shadePanel(device, { pbrMetallicRoughness: black, extensions: { KHR_materials_specular: { specularFactor: 0 } } }, { brdf, ...grazing });
        expectEq(plain[0]! > 0.05, true, `${brdf}: a black dielectric shows a grazing reflection without the extension (${plain})`);
        expectEq(Math.max(...none) < 2e-3, true, `${brdf}: specularFactor 0 leaves no grazing reflection (${none})`);
        // Blender/Cycles semantics: a weight above 0 only rescales F0 and keeps F90 = 1, so the grazing reflection of
        // specularFactor 0.25 stays close to the unweighted one (the Khronos F90 = w scaling would leave a quarter).
        const quarter = await shadePanel(device, { pbrMetallicRoughness: black, extensions: { KHR_materials_specular: { specularFactor: 0.25 } } }, { brdf, ...grazing });
        expectEq(quarter[0]! > 0.6 * plain[0]! && quarter[0]! <= plain[0]! + 1e-4, true, `${brdf}: specularFactor 0.25 keeps F90 = 1 (${quarter} vs ${plain})`);
    }
});

gpuTest("GltfKhrMaterials.clearcoatAddsWhiteReflection", async ({ device }) => {
    // A red diffuse material under a white sky and sun: the coat attenuates the base (red drops) and adds an
    // uncoloured reflection (blue rises), in both raster BRDF models. A zero coat factor changes nothing.
    const red = { baseColorFactor: [1, 0, 0, 1], metallicFactor: 0, roughnessFactor: 1 };
    const view = { eye: new float3(0, 2.5, 1.2), sunDir: new float3(0, 0.9, -0.43), sun: 3, sky: 1 };
    for (const brdf of ["LambertGGX", "Material"] as const) {
        const plain = await shadePanel(device, { pbrMetallicRoughness: red }, { brdf, ...view });
        const zero = await shadePanel(device, { pbrMetallicRoughness: red, extensions: { KHR_materials_clearcoat: { clearcoatFactor: 0 } } }, { brdf, ...view });
        const coated = await shadePanel(device, { pbrMetallicRoughness: red, extensions: { KHR_materials_clearcoat: { clearcoatFactor: 1, clearcoatRoughnessFactor: 0.1 } } }, { brdf, ...view });
        expectEq(close(zero, plain, 1e-6), true, `${brdf}: clearcoatFactor 0 changes nothing (${zero} vs ${plain})`);
        expectEq(coated[2]! > plain[2]! + 0.02, true, `${brdf}: the coat adds an uncoloured reflection (blue ${plain[2]} -> ${coated[2]})`);
        expectEq(coated[0]! < plain[0]! + coated[2]! - plain[2]!, true, `${brdf}: the coat attenuates the base (red ${plain[0]} -> ${coated[0]})`);
    }
});

gpuTest("GltfKhrMaterials.factorOnlyMaskCutsOut", async ({ device }) => {
    // A7: a MASK material without a base colour texture is cut out by baseColorFactor.a against alphaCutoff.
    const coverage = async (alpha: number) => {
        const manager = new TextureManager();
        const materials = await buildGltfMaterials([{ pbrMetallicRoughness: { baseColorFactor: [1, 1, 1, alpha], metallicFactor: 0 }, alphaMode: "MASK", alphaCutoff: 0.5 }], [], manager);
        const scene = new Scene(device, [panel()], materials, [], manager);
        scene.camera.setPosition(new float3(0, 0, 3));
        scene.camera.setTarget(new float3(0, 0, 0));
        scene.camera.setAspectRatio(1);
        const graph = buildGraph(device, scene, [], [], ["G.posW"], kSize, kSize);
        graph.execute(device.renderContext);
        const position = await readOutput(device, graph, "G.posW");
        let covered = 0;
        for (let p = 0; p < kSize * kSize; p++) if (position[p * 4 + 3] !== 0) covered++;
        return covered;
    };
    const kept = await coverage(0.7);
    const cut = await coverage(0.3);
    expectEq(kept > 100, true, `factor alpha 0.7 >= cutoff keeps the panel (${kept} px)`);
    expectEq(cut, 0, "factor alpha 0.3 < cutoff cuts the whole panel out");
});
