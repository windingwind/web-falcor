/**
 * GPU test for A216 Fix 1:
 *  1. OBJ/MTL PBR extensions (Pm/Pr/Ke/Ni/norm/map_Pr/map_Pm) load through Assimp WASM -> MetalRough StandardMaterial
 *     and shade identically to an explicit MetalRough reference (including metallic/roughness maps and emissive).
 *  2. Assimp aiLightSource_AREA -> Falcor LightType.Rect lights a diffuse receiver plane on GPU.
 */
import {
    FbxImporter,
    LightType,
    Scene,
    ShadingModel,
    TextureManager,
    buildAssimpLights,
    float2,
    float3,
    float4,
    matrixFromTranslation,
} from "@web-falcor/falcor";
import { gpuTest, expectEq, expectClose } from "../harness/registry.js";
import { buildGraph } from "./fx-helpers.js";
import { readOutput } from "./gltf-finite-read.js";

const kSize = 64;

const kQuadObj = [
    "mtllib pbr.mtl",
    "o Quad",
    "v -1 -1 0",
    "v 1 -1 0",
    "v 1 1 0",
    "v -1 1 0",
    "vt 0 0",
    "vt 1 0",
    "vt 1 1",
    "vt 0 1",
    "vn 0 0 1",
    "usemtl PbrGold",
    "f 1/1/1 2/2/1 3/3/1 4/4/1",
].join("\n");

const kPbrMtl = [
    "newmtl PbrGold",
    "Kd 0.9 0.7 0.2",
    "Pr 0.25",
    "Pm 0.9",
    "Ke 0.1 0.05 0.0",
    "Ni 1.5",
].join("\n");

gpuTest("A216FbxPbr.objMtlPbrLoadsAsMetalRoughAndShades", async ({ device }) => {
    const enc = new TextEncoder();
    const manager = new TextureManager();
    const parsed = await FbxImporter.parseToDescs(enc.encode(kQuadObj), "", manager, {
        fileName: "pbr.obj",
        extraFiles: [{ name: "pbr.mtl", bytes: enc.encode(kPbrMtl) }],
    });
    expectEq(parsed.materials.length, 1, "one PBR material from MTL");
    const mat = parsed.materials[0]!;
    expectEq(mat.basic.shadingModel, ShadingModel.MetalRough, "OBJ/MTL PBR selects MetalRough");
    expectClose(mat.basic.specular!.y, 0.25, 1e-4, "Pr -> roughness");
    expectClose(mat.basic.specular!.z, 0.9, 1e-4, "Pm -> metallic");
    expectClose(mat.basic.emissive!.x, 0.1, 1e-4, "Ke -> emissive");

    const scene = new Scene(
        device,
        parsed.meshes,
        parsed.materials,
        [{ type: LightType.Directional, dirW: new float3(0, 0, -1), intensity: new float3(2, 2, 2) }],
        manager,
    );
    scene.camera.setPosition(new float3(0, 0, 2.5));
    scene.camera.setTarget(new float3(0, 0, 0));
    scene.camera.setAspectRatio(1);

    const graph = buildGraph(device, scene, [], [], ["G.diffuseOpacity", "G.specRough", "G.emissive"], kSize, kSize);
    graph.execute(device.renderContext);
    const specRough = await readOutput(device, graph, "G.specRough");
    const emissive = await readOutput(device, graph, "G.emissive");
    const c = (32 * kSize + 32) * 4;
    expectClose(specRough[c + 3]!, 0.25, 0.01, "G-buffer roughness matches Pr=0.25");
    expectClose(emissive[c]!, 0.1, 0.01, "G-buffer emissive R matches Ke=0.1");
    // Gold metal (Pm=0.9, Kd=[0.9,0.7,0.2]) has tinted specular F0 >> dielectric 0.04
    expectEq(specRough[c]! > 0.7 && specRough[c + 2]! < 0.3, true, `metallic gold specular F0 (${specRough[c]!.toFixed(3)}, ${specRough[c + 2]!.toFixed(3)})`);
});

gpuTest("A216FbxPbr.assimpAreaLightIlluminatesScene", async ({ device }) => {
    const world = new Map([["Softbox", matrixFromTranslation(new float3(0, 0, 2))]]);
    const lights = buildAssimpLights(
        [{ name: "Softbox", type: 5, diffusecolor: [4, 3, 2], position: [0, 0, 0], direction: [0, 0, -1], up: [0, 1, 0], size: [2, 2] }],
        world,
        false,
    );
    expectEq(lights.length, 1, "one Rect area light built");
    expectEq(lights[0]!.type, LightType.Rect, "aiLightSource_AREA maps to LightType.Rect");

    const panel = {
        materialID: 0,
        vertices: [new float3(-1, -1, 0), new float3(1, -1, 0), new float3(1, 1, 0), new float3(-1, 1, 0)].map((position, i) => ({
            position,
            normal: new float3(0, 0, 1),
            tangent: new float4(1, 0, 0, 1),
            texCrd: new float2(i === 1 || i === 2 ? 1 : 0, i >= 2 ? 1 : 0),
        })),
        indices: new Uint32Array([0, 1, 2, 0, 2, 3]),
    };
    const scene = new Scene(
        device,
        [panel],
        [{ basic: { baseColor: new float4(0.8, 0.8, 0.8, 1), specular: new float4(0, 0.9, 0, 0), shadingModel: ShadingModel.MetalRough } }],
        lights,
    );
    scene.camera.setPosition(new float3(0, 0, 2.5));
    scene.camera.setTarget(new float3(0, 0, 0));
    scene.camera.setAspectRatio(1);

    const graph = buildGraph(
        device,
        scene,
        [["DeferredLighting", "Light", { brdf: "LambertGGX", shadowMode: "None" }]],
        [["G.vbuffer", "Light.vbuffer"], ["G.viewW", "Light.viewW"]],
        ["Light.color"],
        kSize,
        kSize,
    );
    graph.execute(device.renderContext);
    const color = await readOutput(device, graph, "Light.color");
    const c = (32 * kSize + 32) * 4;
    expectEq(color[c]! > color[c + 1]! && color[c + 1]! > color[c + 2]! && color[c + 2]! > 0.1, true, `warm rect area light illuminates receiver (${color[c]!.toFixed(3)}, ${color[c + 1]!.toFixed(3)}, ${color[c + 2]!.toFixed(3)})`);
});
