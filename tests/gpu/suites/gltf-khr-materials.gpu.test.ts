/** Rendered behaviour of the glTF material-extension mappings (CPU tests cover the material descriptions). */
import { encode } from "fast-png";
import { EnvMap, LightType, Properties, RenderGraph, Scene, TextureManager, createPass, float2, float3, float4, type Device, type SceneMaterialDesc } from "@web-falcor/falcor";
import { decodeGltfTextureImage } from "../../../packages/falcor/src/Scene/Importer/GltfTextureImage.js";
import { buildGltfMaterials, type GltfMaterialInput } from "../../../packages/falcor/src/Scene/Importer/GltfMaterialTextures.js";
import samples from "../../../packages/falcor/tests/fixtures/khronos/materials.json" with { type: "json" };
import { gpuTest, expectClose, expectEq } from "../harness/registry.js";
import { buildGraph, type PassDecl } from "./fx-helpers.js";
import { readOutput } from "./gltf-finite-read.js";
import { principledEnergy, sheenAlbedo } from "./principled-energy-ref.js";

const kSize = 64;
const kCenter = ((kSize / 2) * kSize + kSize / 2) * 4;

/** A unit panel in the z = 0 plane facing +Z. */
/** A246: emissive textures are read from the GPU before a Scene is constructed. */
async function sceneWith(device: Device, meshes: ConstructorParameters<typeof Scene>[1], materials: SceneMaterialDesc[], lights: ConstructorParameters<typeof Scene>[3], manager: TextureManager): Promise<Scene> {
    await Scene.prepareEmissiveTextures(device, materials, manager);
    return new Scene(device, meshes, materials, lights, manager);
}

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
    const scene = await sceneWith(device, [panel()], materials, [sun], manager);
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
            ["SkyVisibility", "Sky", { brdf: "LambertGGX" }],
            ["DeferredLighting", "Light", { brdf: "LambertGGX", shadowMode: "ShadowMap", envSpecularOcclusion: "Auto" }],
            ["ToneMapper", "T", { ...kProductionToneMapper, exposureCompensation: o.exposure ?? 0 }],
        ];
        edges.push(["G.vbuffer", "Sky.vbuffer"], ["G.viewW", "Sky.viewW"], ["Sky.skyIndirect", "Light.skyIndirect"], ["CSM.shadowMap", "Light.shadowMap"], ["CSM.cascadeData", "Light.cascadeData"], ["Light.color", "T.src"]);
        output = "T.dst";
    } else if (o.graph === "PathTracer") passes = [["MinimalPathTracer", "Light", { maxBounces: 2 }]];
    else {
        passes = [["SkyVisibility", "Sky", { brdf: "Material" }], ["DeferredLighting", "Light", { brdf: "Material", shadowMode: "None" }]];
        edges.push(["G.vbuffer", "Sky.vbuffer"], ["G.viewW", "Sky.viewW"], ["Sky.skyIndirect", "Light.skyIndirect"]);
    }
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
    // The v2r graph: LambertGGX has its own Schlick and Principled energy terms, neither of which reads the lobes.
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
async function renderLitSide(device: Device, materials: SceneMaterialDesc[], manager: TextureManager, back: boolean, lighting: Record<string, unknown> = {}): Promise<number[]> {
    const side = back ? -1 : 1;
    const sun = { type: LightType.Directional, dirW: new float3(0.2, -0.3, -side), intensity: new float3(3, 3, 3) };
    const scene = await sceneWith(device, [panel()], materials, [sun], manager);
    scene.setEnvMap(new EnvMap(device, { width: 1, height: 1, data: new Float32Array([0.4, 0.5, 0.7, 1]) } as never));
    scene.camera.setPosition(new float3(0.5, 1, 3 * side));
    scene.camera.setTarget(new float3(0, 0, 0));
    scene.camera.setAspectRatio(1);
    const graph = buildGraph(
        device,
        scene,
        [
            ["CascadedShadowMap", "CSM"],
            ["SkyVisibility", "Sky", { brdf: "LambertGGX" }],
            ["DeferredLighting", "Light", { brdf: "LambertGGX", shadowMode: "ShadowMap", envSpecularOcclusion: "Auto", ...lighting }],
        ],
        [
            ["G.vbuffer", "Sky.vbuffer"], ["G.viewW", "Sky.viewW"], ["Sky.skyIndirect", "Light.skyIndirect"],
            ["G.vbuffer", "Light.vbuffer"],
            ["G.viewW", "Light.viewW"],
            ["CSM.shadowMap", "Light.shadowMap"],
            ["CSM.cascadeData", "Light.cascadeData"],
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
    // A1c, always on (default DeferredLighting, render-fix step 5). Regression test: fails on main before step 5, where A1c
    // was behind the default-off flag backFaceShadingNormal and the back face kept the interpolated normal.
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
        const front = await renderLitSide(device, materials, manager, false);
        const back = await renderLitSide(device, materials, manager, true);
        expectEq(front[1]! > 0.05, true, `${label}: the lit front ${front} is not dark`);
        expectEq(close(back, front, 1e-3 + 1e-3 * Math.max(...front)), true, `${label}: back face ${back} shades like the mirrored front ${front}`);
    }
});

gpuTest("GltfKhrMaterials.a371SingleSidedPbrBackFaceShadesLikeFront", async ({ device }) => {
    // Regression (A371): Littlest Tokyo's inverted-hull outline mesh has doubleSided=false.
    // 1. Authored doubleSided=false is preserved for explicit backface culling (RaytracingInline.slang).
    // 2. When backfaces are NOT culled (default VBufferRT/PathTracer/DeferredLighting, matching Cycles 4.4.3),
    //    opaque glTF PBR sets twoSidedShading so already-accepted backfaces flip their shading normal instead of blacking out.
    const outlineMat: GltfMaterialInput = {
        name: "outline",
        doubleSided: false,
        pbrMetallicRoughness: { baseColorFactor: [0.4, 0.3, 0.2, 1], metallicFactor: 0, roughnessFactor: 1 },
    };
    const manager = new TextureManager();
    const materials = await buildGltfMaterials([outlineMat], [], manager);
    expectEq(materials[0]!.header?.doubleSided, false, "authored doubleSided=false is preserved");
    expectEq(materials[0]!.header?.twoSidedShading, true, "opaque single-sided PBR sets twoSidedShading");

    const dlFront = await renderLitSide(device, materials, manager, false);
    const dlBack = await renderLitSide(device, materials, manager, true);
    expectEq(dlFront[0]! > 0.1, true, `DeferredLighting front ${dlFront} is lit`);
    expectEq(close(dlBack, dlFront, 1e-3 + 1e-3 * Math.max(...dlFront)), true, `DeferredLighting back ${dlBack} shades like front ${dlFront}`);

    const ptFront = await renderCenter(device, materials, manager, { sun: 0, sky: 1.0, behind: false, graph: "PathTracer" });
    const ptBack = await renderCenter(device, materials, manager, { sun: 0, sky: 1.0, behind: true, graph: "PathTracer" });
    expectEq(ptFront[0]! > 0.1, true, `PathTracer front ${ptFront} is lit`);
    expectEq(ptBack[0]! > 0.1, true, `PathTracer back ${ptBack} is not black`);
    expectEq(close(ptBack, ptFront, 0.05), true, `PathTracer back ${ptBack} shades like front ${ptFront}`);

    // Explicit culling control: VBufferRT(forceCullMode=true, cull=Back) must still cull doubleSided=false backfaces
    // (exposing the sky) while keeping doubleSided=true backfaces visible.
    const renderCulledBack = async (doubleSided: boolean): Promise<number[]> => {
        const m = new TextureManager();
        const mats = await buildGltfMaterials([{ ...outlineMat, doubleSided }], [], m);
        const scene = await sceneWith(device, [panel()], mats, [], m);
        scene.setEnvMap(new EnvMap(device, { width: 1, height: 1, data: new Float32Array([0.2, 0.4, 0.8, 1]) } as never));
        scene.camera.setPosition(new float3(0, 0, -2));
        scene.camera.setTarget(new float3(0, 0, 0));
        scene.camera.setAspectRatio(1);
        const graph = new RenderGraph(device, `A371CullControl_${doubleSided}`);
        graph.onResize(kSize, kSize);
        graph.addPass(createPass(device, "VBufferRT", { forceCullMode: true, cull: "Back", useAlphaTest: false }), "V");
        graph.addPass(createPass(device, "MinimalPathTracer", { maxBounces: 1 }), "PT");
        graph.addEdge("V.vbuffer", "PT.vbuffer");
        graph.addEdge("V.viewW", "PT.viewW");
        graph.markOutput("PT.color");
        graph.setScene(scene);
        graph.execute(device.renderContext);
        const color = await readOutput(device, graph, "PT.color");
        return [color[kCenter]!, color[kCenter + 1]!, color[kCenter + 2]!];
    };
    const culledSingle = await renderCulledBack(false);
    const unculledDouble = await renderCulledBack(true);
    expectEq(close(culledSingle, [0.2, 0.4, 0.8], 2e-2), true, `explicit Back cull hides doubleSided=false backface (${culledSingle})`);
    expectEq(unculledDouble[2]! < 0.4, true, `explicit Back cull keeps doubleSided=true backface visible (${unculledDouble})`);
});

gpuTest("GltfKhrMaterials.glassIsSeeThroughAsAGraphNode", async ({ device }) => {
    // render-fix step 8 (conductor rule 12-01: no pass inside a pass): KHR_materials_transmission is always imported and
    // the glass is shown by a GlassRefraction node after DeferredLighting (the production graph's node contract:
    // GB.vbuffer -> Glass.vbuffer, L.color -> Glass.color, Glass.dst -> tone mapper). DeferredLighting alone shows the
    // transmitter as reflection only (near black: its diffuse is scaled by 1 - T); the node shows the sky behind it.
    const yellow = (samples.TransmissionTest as GltfMaterialInput[]).find((material) => material.name === "YellowTrans")!;
    const manager = new TextureManager();
    const materials = await buildGltfMaterials([{ ...yellow, doubleSided: true }], [], manager);
    const sun = { type: LightType.Directional, dirW: new float3(0.2, -0.3, -1), intensity: new float3(3, 3, 3) };
    const scene = await sceneWith(device, [panel()], materials, [sun], manager);
    scene.setEnvMap(new EnvMap(device, { width: 1, height: 1, data: new Float32Array([0.4, 0.5, 0.7, 1]) } as never));
    scene.camera.setPosition(new float3(0.5, 1, 3));
    scene.camera.setTarget(new float3(0, 0, 0));
    scene.camera.setAspectRatio(1);
    const graph = buildGraph(
        device,
        scene,
        [
            ["CascadedShadowMap", "CSM"],
            ["SkyVisibility", "Sky", { brdf: "LambertGGX" }],
            ["DeferredLighting", "Light", { brdf: "LambertGGX", shadowMode: "ShadowMap", envSpecularOcclusion: "Auto" }],
            ["GlassRefraction", "Glass", { brdf: "LambertGGX" }],
        ],
        [
            ["G.vbuffer", "Sky.vbuffer"], ["G.viewW", "Sky.viewW"], ["Sky.skyIndirect", "Light.skyIndirect"],
            ["G.vbuffer", "Light.vbuffer"],
            ["G.viewW", "Light.viewW"],
            ["CSM.shadowMap", "Light.shadowMap"],
            ["CSM.cascadeData", "Light.cascadeData"],
            ["G.vbuffer", "Glass.vbuffer"],
            ["Light.color", "Glass.color"],
        ],
        ["Light.color", "Glass.dst"],
        kSize,
        kSize,
    );
    graph.execute(device.renderContext);
    const lit = await readOutput(device, graph, "Light.color");
    const glass = await readOutput(device, graph, "Glass.dst");
    const opaque = [lit[kCenter]!, lit[kCenter + 1]!, lit[kCenter + 2]!], seen = [glass[kCenter]!, glass[kCenter + 1]!, glass[kCenter + 2]!];
    console.log(`[glassNode] light=${opaque.join(",")} glass=${seen.join(",")}`);
    expectEq(opaque[0]! < 0.1, true, `DeferredLighting alone ${opaque} shows the transmitter as reflection only`);
    expectEq(seen[0]! > opaque[0]! + 0.2, true, `the GlassRefraction node shows the scene behind the glass (${seen} vs ${opaque})`);
});

/** Production-graph linear radiance at the panel points nearest (x, 0, 0) for each x, viewed from +Z. */
async function renderPanelPoints(device: Device, materials: SceneMaterialDesc[], manager: TextureManager, xs: number[]): Promise<number[][]> {
    const sun = { type: LightType.Directional, dirW: new float3(0.2, -0.3, -1), intensity: new float3(3, 3, 3) };
    const scene = await sceneWith(device, [panel()], materials, [sun], manager);
    scene.setEnvMap(new EnvMap(device, { width: 1, height: 1, data: new Float32Array([0.4, 0.5, 0.7, 1]) } as never));
    scene.camera.setPosition(new float3(0, 0, 3));
    scene.camera.setTarget(new float3(0, 0, 0));
    scene.camera.setAspectRatio(1);
    const graph = buildGraph(
        device,
        scene,
        [
            ["CascadedShadowMap", "CSM"],
            ["SkyVisibility", "Sky", { brdf: "LambertGGX" }],
            ["DeferredLighting", "Light", { brdf: "LambertGGX", shadowMode: "ShadowMap", envSpecularOcclusion: "Auto" }],
        ],
        [
            ["G.vbuffer", "Sky.vbuffer"], ["G.viewW", "Sky.viewW"], ["Sky.skyIndirect", "Light.skyIndirect"],
            ["G.vbuffer", "Light.vbuffer"],
            ["G.viewW", "Light.viewW"],
            ["CSM.shadowMap", "Light.shadowMap"],
            ["CSM.cascadeData", "Light.cascadeData"],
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
        return renderPanelPoints(device, await buildGltfMaterials([material], textures, manager), manager, [-0.5, 0.5]);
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
        const materials = await buildGltfMaterials([material], textures, manager); // KHR_materials_specular always mapped (step 6)
        const scene = await sceneWith(device, [panel()], materials, [], manager);
        scene.setEnvMap(new EnvMap(device, { width: 1, height: 1, data: new Float32Array([1, 1, 1, 1]) } as never));
        scene.camera.setPosition(new float3(0, 0, 3));
        scene.camera.setTarget(new float3(0, 0, 0));
        scene.camera.setAspectRatio(1);
        const graph = buildGraph(device, scene, [["SkyVisibility", "Sky", { brdf: "Material", analyticLights: false }], ["DeferredLighting", "Light", { brdf: "Material", shadowMode: "None", analyticLights: false }]], [["G.vbuffer", "Sky.vbuffer"], ["G.viewW", "Sky.viewW"], ["Sky.skyIndirect", "Light.skyIndirect"], ["G.vbuffer", "Light.vbuffer"], ["G.viewW", "Light.viewW"]], ["Light.color"], kSize, kSize);
        graph.execute(device.renderContext);
        const color = await readOutput(device, graph, "Light.color");
        return [color[kCenter]!, color[kCenter + 1]!, color[kCenter + 2]!];
    };
    const plain = await shade({ pbrMetallicRoughness: base });
    const tinted = await shade({ pbrMetallicRoughness: base, extensions: { KHR_materials_specular: { specularFactor: 0.5, specularColorFactor: [1, 0.5, 0.25] } } });
    const textured = await shade({ pbrMetallicRoughness: base, extensions: { KHR_materials_specular: { specularTexture: { index: 0 } } } }, [halfAlpha]);
    // The reflected sky is the layered BSDF's specular directional albedo (A211 phase 2: Cycles' Principled energy, the
    // single-scatter loss and multiscatter compensation included), which is F0 plus a small roughness-dependent term. The
    // expected values come from the table reference (principled-energy-ref.ts, as the shader) at the centre pixel (cos 1).
    const albedo = (f0: number[]) => principledEnergy(0, [0, 0, 0], f0, 0.5, 1).specularAlbedo;
    const t04 = 0.04 * (128 / 255);
    expectEq(close(plain, albedo([0.04, 0.04, 0.04]), 2e-3), true, `no extension: specular albedo of F0 0.04 ${albedo([0.04, 0.04, 0.04])}: ${plain}`);
    expectEq(close(tinted, albedo([0.02, 0.01, 0.005]), 1e-3), true, `factor 0.5, colour (1, 0.5, 0.25): ${tinted} vs ${albedo([0.02, 0.01, 0.005])}`);
    expectEq(close(textured, albedo([t04, t04, t04]), 1e-3), true, `specularTexture alpha 128: ${textured} vs ${albedo([t04, t04, t04])}`);
    // The scaling of F0 is monotone and proportional to first order: halving F0 roughly halves the reflected sky.
    expectEq(textured[0]! < plain[0]! && tinted[0]! < plain[0]!, true, `F0 scaling lowers the reflection: ${plain} > ${tinted}, ${textured}`);
});

/** Centre pixel of a panel material in DeferredLighting under a sun and a uniform sky, camera at `eye`. */
async function shadePanel(device: Device, material: GltfMaterialInput, o: { brdf: "LambertGGX" | "Material"; eye: float3; sunDir: float3; sun: number; sky: number }): Promise<number[]> {
    const manager = new TextureManager();
    const materials = await buildGltfMaterials([material], [], manager); // KHR_materials_specular always mapped (step 6)
    const scene = await sceneWith(device, [panel()], materials, [{ type: LightType.Directional, dirW: o.sunDir, intensity: new float3(o.sun, o.sun, o.sun) }], manager);
    scene.setEnvMap(new EnvMap(device, { width: 1, height: 1, data: new Float32Array([o.sky, o.sky, o.sky, 1]) } as never));
    scene.camera.setPosition(o.eye);
    scene.camera.setTarget(new float3(0, 0, 0));
    scene.camera.setAspectRatio(1);
    const graph = buildGraph(device, scene, [["SkyVisibility", "Sky", { brdf: o.brdf }], ["DeferredLighting", "Light", { brdf: o.brdf, shadowMode: "None" }]], [["G.vbuffer", "Sky.vbuffer"], ["G.viewW", "Sky.viewW"], ["Sky.skyIndirect", "Light.skyIndirect"], ["G.vbuffer", "Light.vbuffer"], ["G.viewW", "Light.viewW"]], ["Light.color"], kSize, kSize);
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
        const scene = await sceneWith(device, [panel()], materials, [], manager);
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

gpuTest("GltfKhrMaterials.sheenAddsGrazingTint", async ({ device }) => {
    // KHR_materials_sheen on a black, rough base: a red sheen shows up (strongest at grazing), black sheen is a no-op.
    const black = { baseColorFactor: [0, 0, 0, 1], metallicFactor: 0, roughnessFactor: 1 };
    const view = { eye: new float3(0, 3, 0.9), sunDir: new float3(0, -0.3, -1), sun: 3, sky: 0.5 };
    for (const brdf of ["LambertGGX", "Material"] as const) {
        const plain = await shadePanel(device, { pbrMetallicRoughness: black }, { brdf, ...view });
        const none = await shadePanel(device, { pbrMetallicRoughness: black, extensions: { KHR_materials_sheen: { sheenRoughnessFactor: 0.8 } } }, { brdf, ...view });
        const sheen = await shadePanel(device, { pbrMetallicRoughness: black, extensions: { KHR_materials_sheen: { sheenColorFactor: [1, 0, 0], sheenRoughnessFactor: 0.8 } } }, { brdf, ...view });
        expectEq(close(none, plain, 1e-6), true, `${brdf}: a black sheen changes nothing (${none} vs ${plain})`);
        // Both models layer as Cycles does: 1 - albedo(NoV, r) of the Zeltner lobe (LambertGGX since render-fix step 9;
        // the Material model, StandardMaterialInstance / path tracer, since A211 phase 2 replaced three.js's Charlie layer).
        const eyeDir = [0, 3, 0.9], cosV = eyeDir[2]! / Math.hypot(eyeDir[0]!, eyeDir[1]!, eyeDir[2]!);
        const scale = 1 - sheenAlbedo(cosV, 0.8);
        expectEq(sheen[0]! > plain[0]! + 0.02 && Math.abs(sheen[1]! - plain[1]! * scale) < 0.02, true, `${brdf}: red sheen ${sheen} over ${plain} (green scale ${scale})`);
    }
});

gpuTest("GltfKhrMaterials.sheenWhiteFurnaceMatchesCycles", async ({ device }) => {
    // render-fix step 9: a black rough dielectric with a white KHR sheen under a constant sky (no light) reflects
    // L * (albedo + (1 - albedo) * E_spec): the Zeltner lobe's albedo from Cycles' sheen_ltc table (normalised lobe, env
    // light = albedo * irradiance / pi) over the base's dielectric specular albedo (P1). Fails with the Charlie layer.
    const L = 0.6, eye = new float3(0, 1.2, 2.4);
    // Exact view cosine at pixel (kSize/2, kSize/2) = (32.5, 32.5) on the 64x64 image (camera focalLength 21, frameHeight 24).
    const inv5 = 1 / Math.sqrt(5), ndcY = -1 / kSize, tanHalf = 12 / 21;
    const rayY = -inv5 + ndcY * tanHalf * (2 * inv5), rayZ = -2 * inv5 + ndcY * tanHalf * (-inv5);
    const hitY = 1.2 + (-2.4 / rayZ) * rayY;
    const cosV = 2.4 / Math.hypot(1.2 - hitY, 2.4);
    const base = principledEnergy(0, [0, 0, 0], [0.04, 0.04, 0.04], 1, cosV).specularAlbedo[1]!;
    // Control: the same base without sheen reflects L * E_spec.
    const control = await shadePanel(device, { pbrMetallicRoughness: { baseColorFactor: [0, 0, 0, 1], metallicFactor: 0, roughnessFactor: 1 } },
        { brdf: "LambertGGX", eye, sunDir: new float3(0, -1, 0), sun: 0, sky: L });
    console.log(`[sheenFurnace] control pixel=${control[1]!.toFixed(5)} expected=${(L * base).toFixed(5)}`);
    const results: [number, number, number][] = [];
    for (const r of [0.3, 0.6, 1.0]) {
        const pixel = await shadePanel(device, { pbrMetallicRoughness: { baseColorFactor: [0, 0, 0, 1], metallicFactor: 0, roughnessFactor: 1 }, extensions: { KHR_materials_sheen: { sheenColorFactor: [1, 1, 1], sheenRoughnessFactor: r } } },
            { brdf: "LambertGGX", eye, sunDir: new float3(0, -1, 0), sun: 0, sky: L });
        const albedo = sheenAlbedo(cosV, r);
        const expected = L * (albedo + (1 - albedo) * base);
        console.log(`[sheenFurnace] r=${r} albedo=${albedo.toFixed(4)} pixel=${pixel[1]!.toFixed(5)} expected=${expected.toFixed(5)}`);
        results.push([r, pixel[1]!, expected]);
    }
    const A196_TASK5631_DIELECTRIC_R1_MAXREL = 1.0482e-2; // Cycles 1024-spp per-pixel maxRel, dielectric r=1.0 (A196 ruling R1)
    const SHEEN_LAYER_REL = 5e-3;                         // unchanged: the Zeltner LTC sheen layer is analytic
    expectEq(Math.abs(control[1]! / (L * base) - 1) <= A196_TASK5631_DIELECTRIC_R1_MAXREL, true, `control (no sheen): ${control[1]} vs L E_spec ${L * base}`);
    for (const [r, pixel, expected] of results) {
        const albedo = sheenAlbedo(cosV, r);
        // Convex error budget: the (1 - albedo) base share carries the R1 ceiling, the sheen share keeps 5e-3.
        const bound = (albedo * SHEEN_LAYER_REL + (1 - albedo) * base * A196_TASK5631_DIELECTRIC_R1_MAXREL) / (albedo + (1 - albedo) * base);
        expectEq(Math.abs(pixel / expected - 1) <= bound, true, `sheen roughness ${r}: ${pixel} vs Cycles ${expected} (bound ${bound})`);
    }
});

gpuTest("GltfKhrMaterials.anisotropyStretchesHighlight", async ({ device }) => {
    // KHR_materials_anisotropy (render-fix step 10): the highlight of a black panel under a directional light stretches
    // along one axis, and a 90-degree anisotropyRotation stretches it along the other. Strength 0 changes nothing.
    const black = { baseColorFactor: [0, 0, 0, 1], metallicFactor: 0, roughnessFactor: 0.3 };
    const moments = async (material: GltfMaterialInput, brdf: "LambertGGX" | "Material") => {
        const manager = new TextureManager();
        const materials = await buildGltfMaterials([material], [], manager);
        const scene = await sceneWith(device, [panel()], materials, [{ type: LightType.Directional, dirW: new float3(0, 0, -1), intensity: new float3(5, 5, 5) }], manager);
        scene.setEnvMap(new EnvMap(device, { width: 1, height: 1, data: new Float32Array([0, 0, 0, 1]) } as never));
        scene.camera.setPosition(new float3(0, 0, 1.6));
        scene.camera.setTarget(new float3(0, 0, 0));
        scene.camera.setAspectRatio(1);
        const graph = buildGraph(device, scene, [["SkyVisibility", "Sky", { brdf: brdf }], ["DeferredLighting", "Light", { brdf, shadowMode: "None" }]], [["G.vbuffer", "Sky.vbuffer"], ["G.viewW", "Sky.viewW"], ["Sky.skyIndirect", "Light.skyIndirect"], ["G.vbuffer", "Light.vbuffer"], ["G.viewW", "Light.viewW"]], ["Light.color"], kSize, kSize);
        graph.execute(device.renderContext);
        const color = await readOutput(device, graph, "Light.color");
        let sum = 0, sx = 0, sy = 0, sxx = 0, syy = 0;
        for (let y = 0; y < kSize; y++)
            for (let x = 0; x < kSize; x++) {
                const w = color[(y * kSize + x) * 4]!;
                sum += w; sx += w * x; sy += w * y; sxx += w * x * x; syy += w * y * y;
            }
        const mx = sx / sum, my = sy / sum;
        return { sum, xx: sxx / sum - mx * mx, yy: syy / sum - my * my, pixels: Array.from(color) };
    };
    for (const brdf of ["LambertGGX", "Material"] as const) {
        const iso = await moments({ pbrMetallicRoughness: black }, brdf);
        const zero = await moments({ pbrMetallicRoughness: black, extensions: { KHR_materials_anisotropy: { anisotropyStrength: 0 } } }, brdf);
        const along = await moments({ pbrMetallicRoughness: black, extensions: { KHR_materials_anisotropy: { anisotropyStrength: 0.9 } } }, brdf);
        const across = await moments({ pbrMetallicRoughness: black, extensions: { KHR_materials_anisotropy: { anisotropyStrength: 0.9, anisotropyRotation: Math.PI / 2 } } }, brdf);
        expectEq(zero.pixels.every((v, i) => v === iso.pixels[i]), true, `${brdf}: strength 0 is byte-identical to no extension`);
        const isoRatio = iso.xx / iso.yy, alongRatio = along.xx / along.yy, acrossRatio = across.xx / across.yy;
        expectEq(Math.abs(Math.log(isoRatio)) < 0.2, true, `${brdf}: isotropic highlight is round (xx/yy ${isoRatio})`);
        expectEq(Math.abs(Math.log(alongRatio)) > 0.4 && Math.abs(Math.log(acrossRatio)) > 0.4 && Math.sign(Math.log(alongRatio)) !== Math.sign(Math.log(acrossRatio)), true, `${brdf}: anisotropic highlight stretches one way, rotated the other (xx/yy ${alongRatio} vs ${acrossRatio})`);
    }
});

gpuTest("GltfKhrMaterials.anisotropyMatchesCyclesAlphasAndBentEnv", async ({ device }) => {
    // render-fix step 10:
    // 1) Blender Cycles alpha mapping ax = r^2 / sqrt(1 - 0.9 a), ay = r^2 * sqrt(1 - 0.9 a) satisfies ax * ay = r^4,
    //    so at normal incidence (N = V = L = +Z) the specular peak D(0) = 1 / (pi * ax * ay) is invariant to strength a
    //    (KHR's mix(r^2, 1, a^2) drops the peak by ~5.25x at r=0.4, a=0.9).
    // 2) Bent-normal env reflection bends R toward zenith when viewing in the rougher T-N plane, while leaving the
    //    smoother B-N plane unbent.
    const base = { baseColorFactor: [0, 0, 0, 1], metallicFactor: 0, roughnessFactor: 0.4 };
    const normalView = { brdf: "LambertGGX" as const, eye: new float3(0, 0, 3), sunDir: new float3(0, 0, -1), sun: 5, sky: 0 };
    const isoPeak = await shadePanel(device, { pbrMetallicRoughness: base }, normalView);
    const anisoPeak = await shadePanel(device, { pbrMetallicRoughness: base, extensions: { KHR_materials_anisotropy: { anisotropyStrength: 0.9 } } }, normalView);
    expectEq(Math.abs(anisoPeak[0]! / isoPeak[0]! - 1) < 0.02, true, `Cycles ax*ay=r^4 normal-incidence peak invariance: aniso ${anisoPeak[0]} vs iso ${isoPeak[0]}`);

    // Bent-normal env test: equirectangular env map with red (+X) and blue (+Z) separated so bending R from -X toward +Z
    // increases blue relative to isotropic. Panel is in z=0 facing +Z, tangent +X, bitangent +Y; eye at (+2, 0, 1) views
    // in the T-N (X-Z) plane so unbent R points toward (-2, 0, 1).
    const W = 64, H = 32;
    const envData = new Float32Array(W * H * 4);
    for (let y = 0; y < H; y++) {
        const theta = ((y + 0.5) / H) * Math.PI;
        const sinT = Math.sin(theta), cosT = Math.cos(theta);
        for (let x = 0; x < W; x++) {
            const phi = ((x + 0.5) / W) * 2 * Math.PI - Math.PI;
            // WebFalcor EnvMap lat-long direction: z = cos(phi)*sin(theta), x = -sin(phi)*sin(theta), y = cos(theta)
            // Use a simple directional gradient on world-space dir: encode max(0, dir.z) in B and max(0, -dir.x) in R.
            // Note: EnvMap lat-long convention maps u=[0,1] across azimuth and v=[0,1] from +Y to -Y; use dir.z via
            // sin(theta)*... — simpler: make top half (+Y) and bottom half (-Y) identical, vary strictly with azimuth
            // around +Z vs -X using actual env sampling by comparing iso vs along vs across!
            const idx = (y * W + x) * 4;
            envData[idx] = Math.max(0, cosT);     // +Y
            envData[idx + 1] = Math.max(0, sinT * Math.cos(phi)); // azimuth 0
            envData[idx + 2] = Math.max(0, sinT * Math.sin(phi)); // azimuth pi/2
            envData[idx + 3] = 1;
        }
    }
    const envShade = async (material: GltfMaterialInput) => {
        const manager = new TextureManager();
        const materials = await buildGltfMaterials([material], [], manager);
        const scene = await sceneWith(device, [panel()], materials, [], manager);
        scene.setEnvMap(new EnvMap(device, { width: W, height: H, data: envData } as never));
        scene.camera.setPosition(new float3(2, 0, 1));
        scene.camera.setTarget(new float3(0, 0, 0));
        scene.camera.setAspectRatio(1);
        const graph = buildGraph(device, scene, [["SkyVisibility", "Sky", { brdf: "LambertGGX" }], ["DeferredLighting", "Light", { brdf: "LambertGGX", shadowMode: "None" }]], [["G.vbuffer", "Sky.vbuffer"], ["G.viewW", "Sky.viewW"], ["Sky.skyIndirect", "Light.skyIndirect"], ["G.vbuffer", "Light.vbuffer"], ["G.viewW", "Light.viewW"]], ["Light.specular"], kSize, kSize);
        const light = graph.getPass("Light")!;
        const c = ((kSize >> 1) * kSize + (kSize >> 1)) * 4;
        const sum: [number, number, number] = [0, 0, 0];
        const kSeeds = 16; // 16 x N=256 = 4096 samples, sample-matched to Cycles 4096 spp (A398)
        for (let seed = 0; seed < kSeeds; seed++) {
            light.setProperties(new Properties({ skySpecularSeed: seed }));
            graph.execute(device.renderContext);
            const spec = await readOutput(device, graph, "Light.specular");
            sum[0] += spec[c]!;
            sum[1] += spec[c + 1]!;
            sum[2] += spec[c + 2]!;
        }
        return [sum[0] / kSeeds, sum[1] / kSeeds, sum[2] / kSeeds] as [number, number, number];
    };
    const metal = { baseColorFactor: [1, 1, 1, 1], metallicFactor: 1, roughnessFactor: 0.25 };
    const envIso = await envShade({ pbrMetallicRoughness: metal });
    const envAlong = await envShade({ pbrMetallicRoughness: metal, extensions: { KHR_materials_anisotropy: { anisotropyStrength: 0.9 } } });
    const envAcross = await envShade({ pbrMetallicRoughness: metal, extensions: { KHR_materials_anisotropy: { anisotropyStrength: 0.9, anisotropyRotation: Math.PI / 2 } } });
    // Blender 4.4.3 Cycles, 4096 spp CPU, visuspool03 (A397 receipt). Engine: 16-seed mean = 4096 samples (A398;
    // ruling: reports/v2r/2026-12-07-A398-sampled-sky-ggx-aniso-open-lobe/A398-ANISO-BAND-RULING-UNI.md).
    const CYCLES_ACROSS_DR = 0.052583 - 0.032891;   // +0.019692: bitangent roughness widens the +Y (R) lobe
    const CYCLES_ACROSS_DB = 0.000096 - 0.002105;   // -0.002009: the viewing-plane +X (B) lobe stays unbent
    const CYCLES_ALONG_DB  = 0.017224 - 0.002105;   // +0.015119: tangent roughness bends toward +X (B)
    const ACROSS_DR_BAND = 0.08;  // >= Cycles-MPT 4096-spp spread (7.4 %); dense +Y lobe, measured +1.84 %
    const ALONG_DB_BAND  = 0.12;  // 3 sigma of (16-seed engine mean - Cycles 4096 spp); sigma/seed 11.2 % of dB (A398 receipt); measured +0.85 %
    const dR = envAcross[0] - envIso[0], dBacross = envAcross[2] - envIso[2], dBalong = envAlong[2] - envIso[2];
    expectEq(Math.abs(dR - CYCLES_ACROSS_DR) <= ACROSS_DR_BAND * CYCLES_ACROSS_DR, true, `across dR ${dR} vs Cycles ${CYCLES_ACROSS_DR}`);
    expectEq(Math.abs(dBalong - CYCLES_ALONG_DB) <= ALONG_DB_BAND * CYCLES_ALONG_DB, true, `along dB ${dBalong} vs Cycles ${CYCLES_ALONG_DB}`);
    expectEq(Math.abs(dBacross) < 5e-3, true, `across dB ${dBacross} (Cycles ${CYCLES_ACROSS_DB})`);
});

gpuTest("GltfKhrMaterials.blendFiftyPercentQuadEqualsMix", async ({ device }) => {
    // render-fix step 11 (I10 BLEND): a 50% alpha unlit BLEND quad in front of an opaque unlit background quad
    // blends to 0.5 * fg + 0.5 * bg through ForwardAlphaBlend; a scene without BLEND is bitwise identical to L.color.
    const quadAt = (z: number, materialID: number) => ({
        materialID,
        vertices: [new float3(-1, -1, z), new float3(1, -1, z), new float3(1, 1, z), new float3(-1, 1, z)].map((position, index) => ({
            position,
            normal: new float3(0, 0, 1),
            tangent: new float4(1, 0, 0, 1),
            texCrd: new float2(index === 1 || index === 2 ? 1 : 0, index >= 2 ? 1 : 0),
        })),
        indices: new Uint32Array([0, 1, 2, 0, 2, 3]),
    });
    const fg = [0.8, 0.2, 0.1] as const, bg = [0.1, 0.6, 0.9] as const;
    const manager = new TextureManager();
    const materials = await buildGltfMaterials([
        { alphaMode: "OPAQUE", pbrMetallicRoughness: { baseColorFactor: [...bg, 1] }, extensions: { KHR_materials_unlit: {} } },
        { alphaMode: "BLEND", pbrMetallicRoughness: { baseColorFactor: [...fg, 0.5] }, extensions: { KHR_materials_unlit: {} } },
    ], [], manager);
    const scene = await sceneWith(device, [quadAt(0, 0), quadAt(0.5, 1)], materials, [], manager);
    scene.setEnvMap(new EnvMap(device, { width: 1, height: 1, data: new Float32Array([0, 0, 0, 1]) } as never));
    scene.camera.setPosition(new float3(0, 0, 3));
    scene.camera.setTarget(new float3(0, 0, 0));
    scene.camera.setAspectRatio(1);
    const graph = buildGraph(
        device,
        scene,
        [
            ["SkyVisibility", "Sky", { brdf: "LambertGGX" }],
            ["DeferredLighting", "Light", { brdf: "LambertGGX", shadowMode: "None" }],
            ["ForwardAlphaBlend", "Blend", { shadowMode: "None" }],
        ],
        [
            ["G.vbuffer", "Sky.vbuffer"], ["G.viewW", "Sky.viewW"], ["Sky.skyIndirect", "Light.skyIndirect"],
            ["G.vbuffer", "Light.vbuffer"],
            ["G.viewW", "Light.viewW"],
            ["Light.color", "Blend.color"],
            ["G.depth", "Blend.depth"],
        ],
        ["Light.color", "Blend.dst"],
        kSize,
        kSize,
    );
    graph.execute(device.renderContext);
    const dst = await readOutput(device, graph, "Blend.dst");
    const got = [dst[kCenter]!, dst[kCenter + 1]!, dst[kCenter + 2]!];
    const expected = fg.map((c, i) => 0.5 * c + 0.5 * bg[i]!);
    expectEq(close(got, expected, 5e-3), true, `50% BLEND over opaque: got ${got} vs expected ${expected}`);

    // Byte-identity when scene has no BLEND material.
    const noBlendMgr = new TextureManager();
    const opaqueOnly = await buildGltfMaterials([{ alphaMode: "OPAQUE", pbrMetallicRoughness: { baseColorFactor: [...bg, 1] }, extensions: { KHR_materials_unlit: {} } }], [], noBlendMgr);
    const opaqueScene = await sceneWith(device, [quadAt(0, 0)], opaqueOnly, [], noBlendMgr);
    opaqueScene.setEnvMap(new EnvMap(device, { width: 1, height: 1, data: new Float32Array([0, 0, 0, 1]) } as never));
    opaqueScene.camera.setPosition(new float3(0, 0, 3));
    opaqueScene.camera.setTarget(new float3(0, 0, 0));
    opaqueScene.camera.setAspectRatio(1);
    const g2 = buildGraph(
        device,
        opaqueScene,
        [
            ["SkyVisibility", "Sky", { brdf: "LambertGGX" }],
            ["DeferredLighting", "Light", { brdf: "LambertGGX", shadowMode: "None" }],
            ["ForwardAlphaBlend", "Blend", { shadowMode: "None" }],
        ],
        [
            ["G.vbuffer", "Sky.vbuffer"], ["G.viewW", "Sky.viewW"], ["Sky.skyIndirect", "Light.skyIndirect"],
            ["G.vbuffer", "Light.vbuffer"],
            ["G.viewW", "Light.viewW"],
            ["Light.color", "Blend.color"],
            ["G.depth", "Blend.depth"],
        ],
        ["Light.color", "Blend.dst"],
        kSize,
        kSize,
    );
    g2.execute(device.renderContext);
    const l2 = await readOutput(device, g2, "Light.color");
    const b2 = await readOutput(device, g2, "Blend.dst");
    expectEq(b2.every((v, i) => Object.is(v, l2[i])), true, "no-BLEND scene: ForwardAlphaBlend.dst is bitwise identical to Light.color");
});

gpuTest("GltfKhrMaterials.diffuseOnlyKeepsAuthoredGrazingNormal", async ({ device }) => {
    const manager = new TextureManager();
    const materials = await buildGltfMaterials([{
        pbrMetallicRoughness: { baseColorFactor: [0.8, 0.8, 0.8, 1], metallicFactor: 0 },
        extensions: { KHR_materials_specular: { specularFactor: 0 } },
    }], [], manager);
    const mesh = panel();
    const normal = new float3(Math.sqrt(1 - 0.02 ** 2), 0, 0.02);
    mesh.vertices = mesh.vertices.map(vertex => ({ ...vertex, normal, tangent: new float4(0, 1, 0, 1) }));
    const lightDir = new float3(-Math.sqrt(1 - 0.2 ** 2), 0, -0.2);
    const light = { type: LightType.Directional, dirW: lightDir, intensity: new float3(1, 1, 1) };
    const scene = await sceneWith(device, [mesh], materials, [light], manager);
    scene.camera.setPosition(new float3(0, 0, 3));
    scene.camera.setTarget(new float3(0, 0, 0));
    scene.camera.setAspectRatio(1);
    const graph = new RenderGraph(device, "A447AuthoredDiffuse");
    graph.onResize(kSize, kSize);
    graph.addPass(createPass(device, "VBufferRT", { samplePattern: "Center", adjustShadingNormals: true }), "V");
    graph.addPass(createPass(device, "PathTracer", { maxSurfaceBounces: 1 }), "PT");
    graph.addEdge("V.vbuffer", "PT.vbuffer");
    graph.markOutput("PT.color");
    graph.setScene(scene);
    graph.execute(device.renderContext);
    const actual = (await readOutput(device, graph, "PT.color"))[kCenter]!;
    const expected = 0.8 * (-normal.x * lightDir.x - normal.z * lightDir.z) / Math.PI;
    expectClose(actual, expected, 0.006, "Lambert direct light uses the authored grazing normal");
});

gpuTest("GltfKhrMaterials.blendKeepsCameraFarClip", async ({ device }) => {
    const manager = new TextureManager();
    const materials = await buildGltfMaterials([
        { pbrMetallicRoughness: { baseColorFactor: [1, 0, 0, 1] }, extensions: { KHR_materials_unlit: {} } },
        { alphaMode: "BLEND", pbrMetallicRoughness: { baseColorFactor: [1, 1, 1, 0] } },
    ], [], manager);
    const background = panel();
    const separator = panel();
    separator.materialID = 1;
    separator.vertices = separator.vertices.map(v => ({ ...v, position: new float3(v.position.x, v.position.y, 0.5) }));
    const scene = await sceneWith(device, [background, separator], materials, [], manager);
    scene.setEnvMap(new EnvMap(device, { width: 1, height: 1, data: new Float32Array([0, 0, 0, 1]) } as never));
    scene.camera.setPosition(new float3(0, 0, 3));
    scene.camera.setTarget(new float3(0, 0, 0));
    scene.camera.setAspectRatio(1);
    for (const tracer of ["PathTracer", "MinimalPathTracer"]) {
        const graph = buildGraph(device, scene, [[tracer, "PT"]], [["G.vbuffer", "PT.vbuffer"]],
            ["PT.color"], kSize, kSize);
        scene.camera.setDepthRange(0.1, 4);
        graph.execute(device.renderContext);
        expectClose((await readOutput(device, graph, "PT.color"))[kCenter]!, 1, 1e-4, `${tracer} sees the panel through BLEND`);
        scene.camera.setDepthRange(0.1, 2.75);
        graph.execute(device.renderContext);
        expectClose((await readOutput(device, graph, "PT.color"))[kCenter]!, 0, 1e-4, `${tracer} clips the panel beyond BLEND`);
    }
});

gpuTest("GltfKhrMaterials.blendShadowTransmittance", async ({ device }) => {
    // render-fix step 11 (I10 BLEND): a 50% alpha BLEND blocker between a directional light and an opaque white
    // receiver transmits (1 - alpha) = 0.5 of the light in both RayTraced and ShadowMap modes (not 0 as opaque).
    const quadAt = (z: number, size: number, materialID: number) => ({
        materialID,
        vertices: [new float3(-size, -size, z), new float3(size, -size, z), new float3(size, size, z), new float3(-size, size, z)].map((position, index) => ({
            position,
            normal: new float3(0, 0, 1),
            tangent: new float4(1, 0, 0, 1),
            texCrd: new float2(index === 1 || index === 2 ? 1 : 0, index >= 2 ? 1 : 0),
        })),
        indices: new Uint32Array([0, 1, 2, 0, 2, 3]),
    });
    const measure = async (blockerMaterials: readonly number[], shadowMode: "RayTraced" | "ShadowMap") => {
        const manager = new TextureManager();
        const materials = await buildGltfMaterials([
            { alphaMode: "OPAQUE", pbrMetallicRoughness: { baseColorFactor: [0.8, 0.8, 0.8, 1], metallicFactor: 0, roughnessFactor: 1 } },
            { alphaMode: "BLEND", pbrMetallicRoughness: { baseColorFactor: [0.2, 0.2, 0.2, 0.5], metallicFactor: 0, roughnessFactor: 1 } },
            { alphaMode: "MASK", alphaCutoff: 0.5, pbrMetallicRoughness: { baseColorFactor: [0.2, 0.2, 0.2, 0.25] } },
            { alphaMode: "MASK", alphaCutoff: 0.5, pbrMetallicRoughness: { baseColorFactor: [0.2, 0.2, 0.2, 0.75] } },
        ], [], manager);
        const meshes = [quadAt(0, 2, 0), ...blockerMaterials.map((material, i) => quadAt(0.5 + 0.125 * i, 2, material))];
        const scene = await sceneWith(device, meshes, materials, [{ type: LightType.Directional, dirW: new float3(0, 0, -1), intensity: new float3(4, 4, 4) }], manager);
        scene.setEnvMap(new EnvMap(device, { width: 1, height: 1, data: new Float32Array([0, 0, 0, 1]) } as never));
        // Camera looks at receiver (z=0) from z=0.25 (in front of receiver, behind blocker at z=0.5).
        scene.camera.setPosition(new float3(0, 0, 0.25));
        scene.camera.setTarget(new float3(0, 0, 0));
        scene.camera.setAspectRatio(1);
        const passes: PassDecl[] = shadowMode === "ShadowMap"
            ? [["CascadedShadowMap", "CSM"], ["DeferredLighting", "Light", { brdf: "LambertGGX", shadowMode }]]
            : [["DeferredLighting", "Light", { brdf: "LambertGGX", shadowMode }]];
        passes.push(["SkyVisibility", "Sky", { brdf: "LambertGGX" }]);
        const edges: [string, string][] = [["G.vbuffer", "Sky.vbuffer"], ["G.viewW", "Sky.viewW"], ["Sky.skyIndirect", "Light.skyIndirect"], ["G.vbuffer", "Light.vbuffer"], ["G.viewW", "Light.viewW"]];
        if (shadowMode === "ShadowMap") edges.push(["CSM.shadowMap", "Light.shadowMap"], ["CSM.cascadeData", "Light.cascadeData"]);
        const graph = buildGraph(device, scene, passes, edges, ["Light.color"], kSize, kSize);
        graph.execute(device.renderContext);
        const color = await readOutput(device, graph, "Light.color");
        return color[kCenter]!;
    };
    for (const mode of ["RayTraced", "ShadowMap"] as const) {
        const open = await measure([], mode);
        const through = await measure([1], mode);
        expectEq(open > 0.1 && Math.abs(through / open - 0.5) < 0.02, true, `${mode}: 50% BLEND shadow transmittance ${through / open} (open ${open}, through ${through})`);
        if (mode === "RayTraced") {
            const layers = await measure([1, 2, 1, 1, 1, 1], mode);
            expectClose(layers / open, 0.5 ** 5, 0.003, "five BLEND layers transmit once each through a cut-out MASK");
            const opaque = await measure([1, 0], mode);
            expectClose(opaque / open, 0, 0.003, "an OPAQUE blocker stops a partially transmitted ray");
            const mask = await measure([1, 3], mode);
            expectClose(mask / open, 0, 0.003, "a passing MASK blocker stops a partially transmitted ray");
        }
    }
});

gpuTest("GltfKhrMaterials.blendTerminatorShiftsOnlyDiffuse", async ({ device }) => {
    for (const metallicFactor of [0, 1]) {
        const manager = new TextureManager();
        const materials = await buildGltfMaterials([{
            alphaMode: "BLEND",
            pbrMetallicRoughness: { baseColorFactor: [0.8, 0.8, 0.8, 0.5], metallicFactor, roughnessFactor: 0.4 },
        }], [], manager);
        const sun = { type: LightType.Directional, dirW: new float3(-Math.sqrt(0.75), 0, -0.5), intensity: new float3(8, 8, 8) };
        const scene = new Scene(device, [panel()], materials, [sun], manager);
        scene.camera.setPosition(new float3(0, 0, 3));
        scene.camera.setTarget(new float3(0, 0, 0));
        scene.camera.setAspectRatio(1);
        try {
            const graph = buildGraph(device, scene, [
                ["DeferredLighting", "Light", { shadowMode: "None", skyLighting: "Off", envBackground: false }],
                ["ForwardAlphaBlend", "Blend", { shadowMode: "None", skyLighting: "Off" }],
            ], [["G.vbuffer", "Light.vbuffer"], ["Light.color", "Blend.color"], ["G.depth", "Blend.depth"]],
            ["Blend.dst"], kSize, kSize);
            const measure = async (offset: number) => {
                graph.getPass("Blend")!.setProperties(new Properties({ shadowTerminatorShadingOffset: offset }));
                graph.execute(device.renderContext);
                return (await readOutput(device, graph, "Blend.dst"))[kCenter]!;
            };
            const neutral = await measure(0);
            const shifted = await measure(0.5);
            expectEq(neutral > 1e-4, true, `lit control (metallic=${metallicFactor})`);
            if (metallicFactor === 1) expectEq(shifted, neutral, "metal reflection is unchanged");
            else expectEq(shifted < neutral * 0.9, true, "cutoff attenuates the dielectric's diffuse reflection");
        } finally {
            scene.destroy();
        }
    }
});

/** Mean linear radiance of the central 16x16 pixels of a unit panel under a uniform sky (MinimalPathTracer, 1 spp per pixel). */
async function ptPatchMean(device: Device, material: GltfMaterialInput, behind: boolean, sky: number): Promise<number[]> {
    const manager = new TextureManager();
    const materials = await buildGltfMaterials([material], [], manager);
    const scene = await sceneWith(device, [panel()], materials, [], manager);
    scene.setEnvMap(new EnvMap(device, { width: 1, height: 1, data: new Float32Array([sky, sky, sky, 1]) } as never));
    scene.camera.setPosition(new float3(0, 0, behind ? -2 : 2));
    scene.camera.setTarget(new float3(0, 0, 0));
    scene.camera.setAspectRatio(1);
    const graph = buildGraph(device, scene, [["MinimalPathTracer", "PT", { maxBounces: 3 }]], [["G.vbuffer", "PT.vbuffer"], ["G.viewW", "PT.viewW"]], ["PT.color"], kSize, kSize);
    graph.execute(device.renderContext);
    const color = await readOutput(device, graph, "PT.color");
    const mean = [0, 0, 0];
    for (let y = kSize / 2 - 8; y < kSize / 2 + 8; y++) {
        for (let x = kSize / 2 - 8; x < kSize / 2 + 8; x++) for (let c = 0; c < 3; c++) mean[c]! += color[(y * kSize + x) * 4 + c]! / 256;
    }
    return mean;
}

gpuTest("GltfKhrMaterials.diffuseTransmissionTintsWhatShowsThroughThePanel", async ({ device }) => {
    // A351: KHR_materials_diffuse_transmission on a white, rough dielectric under a uniform sky (white furnace).
    // The material instance sends a diffuseTransmission share of the diffuse energy through the thin surface, tinted by
    // diffuseTransmissionColor, and keeps (1 - factor) as diffuse reflection (Blender mapping: Mix(Principled, Translucent)).
    const base = { pbrMetallicRoughness: { baseColorFactor: [1, 1, 1, 1], metallicFactor: 0, roughnessFactor: 1 }, doubleSided: true };
    const dt = (factor: number, color: number[]): GltfMaterialInput => ({ ...base, extensions: { KHR_materials_diffuse_transmission: { diffuseTransmissionFactor: factor, diffuseTransmissionColorFactor: color } } });
    const L = 1;
    const control = await ptPatchMean(device, base, false, L);
    const white = await ptPatchMean(device, dt(1, [1, 1, 1]), false, L);
    const red = await ptPatchMean(device, dt(1, [1, 0, 0]), false, L);
    const half = await ptPatchMean(device, dt(0.5, [1, 0, 0]), false, L);
    const redBehind = await ptPatchMean(device, dt(1, [1, 0, 0]), true, L);
    const fmt = (v: number[]) => v.map((x) => x.toFixed(4)).join(",");
    console.log(`[diffTrans] control=${fmt(control)} white=${fmt(white)} red=${fmt(red)} half=${fmt(half)} redBehind=${fmt(redBehind)}`);
    expectEq(control.every((v) => v > 0.8), true, `furnace control keeps the energy (${control})`);
    expectEq(close(white, control, 0.1), true, `a white transmitter conserves the furnace energy (${white} vs ${control})`);
    expectEq(red[0]! > 0.8 && red[1]! < 0.2 && red[2]! < 0.2, true, `red transmission shows red sky and only specular otherwise (${red})`);
    expectEq(half[0]! > 0.8 && half[1]! > 0.3 && half[1]! < 0.75, true, `factor 0.5 keeps about half the green as diffuse reflection (${half})`);
    expectEq(close(redBehind, red, 0.1), true, `thin transmission is symmetric between the two sides (${redBehind} vs ${red})`);
});
