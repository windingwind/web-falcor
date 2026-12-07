import {
    AlphaMode, EnvMap, LightType, MaterialType, RenderGraph, Scene, TextureHandleMode, TextureManager,
    createPass, float2, float3, float4, packTextureHandle,
    type AnalyticLight, type Device, type SceneMaterialDesc, type SceneMeshDesc,
} from "@web-falcor/falcor";
import { convertLightingOpsToNodes, convertMaterialEditsToNodes } from "@web-falcor/render-passes";
import { setItemMaterials } from "../../../v2r/material-controls.js";
import { applySceneLighting, rememberSceneLighting } from "../../../v2r/scene-light-rig.js";
import { evaluateLighting } from "../../../v2r/scene-light-program.js";
import { gpuTest } from "../harness/registry.js";
import { readOutput } from "./gltf-finite-read.js";

function quad(z: number, materialID: number, x0 = -2, x1 = 2, y0 = -2, y1 = 2): SceneMeshDesc {
    return {
        materialID,
        vertices: [
            new float3(x0, y0, z), new float3(x1, y0, z),
            new float3(x1, y1, z), new float3(x0, y1, z),
        ].map((position, index) => ({
            position,
            normal: new float3(0, 0, 1),
            tangent: new float4(1, 0, 0, 1),
            texCrd: new float2(index === 1 || index === 2 ? 1 : 0, index >= 2 ? 1 : 0),
        })),
        indices: new Uint32Array([0, 1, 2, 0, 2, 3]),
    };
}

async function makeTwoQuadTexturedScene(device: Device): Promise<Scene> {
    const manager = new TextureManager();
    // 2x2 high-contrast red/blue checkerboard texture on material 0.
    const checker = await createImageBitmap(
        new ImageData(
            new Uint8ClampedArray([
                255, 0, 0, 255,   0, 0, 255, 255,
                0, 0, 255, 255,   255, 0, 0, 255,
            ]),
            2,
            2,
        ),
    );
    const texHandle = packTextureHandle(TextureHandleMode.Texture, manager.addTexture({ bitmap: checker, srgb: true }));
    const mat0: SceneMaterialDesc = {
        name: "left",
        header: { materialType: MaterialType.Standard, alphaMode: AlphaMode.Opaque },
        basic: {
            baseColor: new float4(1, 1, 1, 1),
            texBaseColor: texHandle,
            unfactoredBaseColor: texHandle,
            applyBaseColorFactor: true,
            specular: new float4(0, 0.6, 0, 0),
        },
    };
    const mat1: SceneMaterialDesc = {
        name: "right",
        header: { materialType: MaterialType.Standard, alphaMode: AlphaMode.Opaque },
        basic: {
            baseColor: new float4(0.2, 0.8, 0.3, 1),
            specular: new float4(0, 0.5, 0, 0),
        },
    };
    const keyLight: AnalyticLight = {
        type: LightType.Directional,
        name: "Key",
        dirW: new float3(0, 0, -1),
        intensity: new float3(2, 2, 2),
        active: true,
        castShadow: false,
    };
    const scene = new Scene(
        device,
        [quad(0, 0, -2, 0, -2, 2), quad(0, 1, 0, 2, -2, 2)],
        [mat0, mat1],
        [keyLight],
        manager,
    );
    scene.setEnvMap(new EnvMap(device, { width: 1, height: 1, data: new Float32Array([0.1, 0.1, 0.1, 1]) } as never));
    scene.camera.setPosition(new float3(0, 0, 3));
    scene.camera.setTarget(new float3(0, 0, 0));
    scene.camera.setAspectRatio(1);
    return scene;
}

function maxDiff(a: Float32Array, b: Float32Array): number {
    let m = 0;
    for (let i = 0; i < a.length; i++) {
        const d = Math.abs(a[i]! - b[i]!);
        if (d > m) m = d;
    }
    return m;
}

function leftHalfSpatialVariance(buf: Float32Array, size: number): number {
    let minR = Infinity, maxR = -Infinity;
    for (let y = Math.floor(size * 0.25); y < Math.floor(size * 0.75); y++) {
        for (let x = Math.floor(size * 0.1); x < Math.floor(size * 0.4); x++) {
            const r = buf[(y * size + x) * 4]!;
            if (r < minR) minR = r;
            if (r > maxR) maxR = r;
        }
    }
    return maxR - minR;
}

gpuTest("A223.materialEditChainClayLookAndBaselineRestore", async ({ device }) => {
    const size = 32;
    const scene = await makeTwoQuadTexturedScene(device);

    // 1. Baseline render (no MaterialEdit).
    const baseGraph = new RenderGraph(device, "A223 base");
    baseGraph.onResize(size, size);
    baseGraph.addPass(createPass(device, "GBufferRaster", {}), "G");
    baseGraph.addPass(createPass(device, "DeferredLighting", { envLighting: true, shadowMode: "None" }), "L");
    baseGraph.addEdge("G.vbuffer", "L.vbuffer");
    baseGraph.markOutput("L.color");
    baseGraph.setScene(scene);
    baseGraph.execute(device.getRenderContext());
    const baseBuf = await readOutput(device, baseGraph, "L.color", size, size);
    const baseVar = leftHalfSpatialVariance(baseBuf, size);
    if (baseVar < 0.1) throw new Error(`Expected textured checkerboard variance on left quad, got ${baseVar}`);

    // 2. Clay look via MaterialEdit(targetMode="All", preserveTextures=false) wired into DeferredLighting.materialState.
    const clayGraph = new RenderGraph(device, "A223 clay");
    clayGraph.onResize(size, size);
    const clayPass = createPass(device, "MaterialEdit", {
        targetMode: "All",
        preserveTextures: false,
        baseColor: [0.7, 0.7, 0.7],
        roughness: 0.75,
        metallic: 0,
    });
    clayGraph.addPass(clayPass, "Clay");
    clayGraph.addPass(createPass(device, "GBufferRaster", {}), "G");
    clayGraph.addPass(createPass(device, "DeferredLighting", { envLighting: true, shadowMode: "None" }), "L");
    clayGraph.addEdge("Clay.state", "G.materialState");
    clayGraph.addEdge("Clay.state", "L.materialState");
    clayGraph.addEdge("G.vbuffer", "L.vbuffer");
    clayGraph.markOutput("L.color");
    clayGraph.setScene(scene);
    clayGraph.execute(device.getRenderContext());
    const clayBuf = await readOutput(device, clayGraph, "L.color", size, size);
    const clayVar = leftHalfSpatialVariance(clayBuf, size);
    if (clayVar > 0.02) throw new Error(`Expected clay-look preserveTextures=false to flatten texture variance, got ${clayVar}`);

    // 3. Disabling the head MaterialEdit restores the imported baseline identically.
    clayPass.setProperties(new (await import("@web-falcor/falcor")).Properties({ enabled: false }));
    clayGraph.execute(device.getRenderContext());
    const restoredBuf = await readOutput(device, clayGraph, "L.color", size, size);
    const err = maxDiff(baseBuf, restoredBuf);
    if (err > 1e-5) throw new Error(`Expected disabling MaterialEdit to restore baseline identically, maxDiff=${err}`);
});

gpuTest("A223.lightEditChainAndConverterEquivalence", async ({ device }) => {
    const size = 32;
    const legacyMaterialOps = [
        { index: 0, baseColor: [0.8, 0.4, 0.2, 1] as const, roughness: 0.35 },
        { index: 1, metallic: 0.9, roughness: 0.2 },
    ];
    const legacyLightingOps = [
        { op: "enable_light" as const, light_id: "scene:0", enabled: false },
        {
            op: "add_light" as const,
            light: {
                id: "user:warmKey",
                type: "directional",
                direction: [0.2, -0.3, -1],
                intensity: 3.0,
                colorTemperatureK: 3200,
                castShadow: false,
            },
        },
        { op: "set_light" as const, light_id: "env:world", patch: { color: [0.15, 0.2, 0.35], intensity: 0.8 } },
    ];

    // Path A: legacy ir.materials + ir.lighting side channels.
    const sceneLegacy = await makeTwoQuadTexturedScene(device);
    rememberSceneLighting(sceneLegacy);
    setItemMaterials(sceneLegacy, legacyMaterialOps);
    const evaluated = evaluateLighting(
        [
            {
                id: "scene:0", name: "Key", type: "directional", unit: "lx", enabled: true, castShadow: false,
                intensity: 2, color: [1, 1, 1], direction: [0, 0, -1],
            },
            { id: "env:world", name: "Environment", type: "environment", unit: "multiplier", enabled: true, present: true, intensity: 1, rotationDeg: [0, 0, 0] },
        ],
        legacyLightingOps,
    );
    applySceneLighting(sceneLegacy, evaluated, device);

    const legacyGraph = new RenderGraph(device, "A223 legacy");
    legacyGraph.onResize(size, size);
    legacyGraph.addPass(createPass(device, "GBufferRaster", {}), "G");
    legacyGraph.addPass(createPass(device, "DeferredLighting", { envLighting: true, shadowMode: "None" }), "L");
    legacyGraph.addEdge("G.vbuffer", "L.vbuffer");
    legacyGraph.markOutput("L.color");
    legacyGraph.setScene(sceneLegacy);
    legacyGraph.execute(device.getRenderContext());
    const legacyBuf = await readOutput(device, legacyGraph, "L.color", size, size);

    // Path B: converted MaterialEdit + LightEdit node chains (D146).
    const sceneNodes = await makeTwoQuadTexturedScene(device);
    const matChain = convertMaterialEditsToNodes(legacyMaterialOps);
    const lightChain = convertLightingOpsToNodes(legacyLightingOps);
    const nodeGraph = new RenderGraph(device, "A223 nodes");
    nodeGraph.onResize(size, size);
    for (const n of [...matChain.nodes, ...lightChain.nodes]) {
        nodeGraph.addPass(createPass(device, n.type, n.properties), n.id);
    }
    for (const [src, dst] of [...matChain.edges, ...lightChain.edges]) {
        nodeGraph.addEdge(src, dst);
    }
    nodeGraph.addPass(createPass(device, "GBufferRaster", {}), "G");
    nodeGraph.addPass(createPass(device, "DeferredLighting", { envLighting: true, shadowMode: "None" }), "L");
    nodeGraph.addEdge(matChain.tailPort!, "G.materialState");
    nodeGraph.addEdge(matChain.tailPort!, "L.materialState");
    nodeGraph.addEdge(lightChain.tailPort!, "L.lightingState");
    nodeGraph.addEdge("G.vbuffer", "L.vbuffer");
    nodeGraph.markOutput("L.color");
    nodeGraph.setScene(sceneNodes);
    nodeGraph.execute(device.getRenderContext());
    const nodeBuf = await readOutput(device, nodeGraph, "L.color", size, size);

    const diff = maxDiff(legacyBuf, nodeBuf);
    if (diff > 1e-4) {
        throw new Error(`Expected converted MaterialEdit+LightEdit chain to match legacy ir.materials+ir.lighting (DeferredLighting), maxDiff=${diff}`);
    }

    // Also verify PathTracer equivalence on the same converted node chain vs legacy side channels.
    const ptLegacyGraph = new RenderGraph(device, "A223 pt legacy");
    ptLegacyGraph.onResize(size, size);
    ptLegacyGraph.addPass(createPass(device, "VBufferRT", {}), "V");
    ptLegacyGraph.addPass(createPass(device, "PathTracer", { samplesPerPixel: 8, maxSurfaceBounces: 2 }), "PT");
    ptLegacyGraph.addEdge("V.vbuffer", "PT.vbuffer");
    ptLegacyGraph.addEdge("V.viewW", "PT.viewW");
    ptLegacyGraph.markOutput("PT.color");
    ptLegacyGraph.setScene(sceneLegacy);
    ptLegacyGraph.execute(device.getRenderContext());
    const ptLegacyBuf = await readOutput(device, ptLegacyGraph, "PT.color", size, size);

    const ptNodeGraph = new RenderGraph(device, "A223 pt nodes");
    ptNodeGraph.onResize(size, size);
    for (const n of [...matChain.nodes, ...lightChain.nodes]) {
        ptNodeGraph.addPass(createPass(device, n.type, n.properties), n.id);
    }
    for (const [src, dst] of [...matChain.edges, ...lightChain.edges]) {
        ptNodeGraph.addEdge(src, dst);
    }
    ptNodeGraph.addPass(createPass(device, "VBufferRT", {}), "V");
    ptNodeGraph.addPass(createPass(device, "PathTracer", { samplesPerPixel: 8, maxSurfaceBounces: 2 }), "PT");
    ptNodeGraph.addEdge(matChain.tailPort!, "PT.materialState");
    ptNodeGraph.addEdge(lightChain.tailPort!, "PT.lightingState");
    ptNodeGraph.addEdge("V.vbuffer", "PT.vbuffer");
    ptNodeGraph.addEdge("V.viewW", "PT.viewW");
    ptNodeGraph.markOutput("PT.color");
    ptNodeGraph.setScene(sceneNodes);
    ptNodeGraph.execute(device.getRenderContext());
    const ptNodeBuf = await readOutput(device, ptNodeGraph, "PT.color", size, size);

    const ptDiff = maxDiff(ptLegacyBuf, ptNodeBuf);
    if (ptDiff > 1e-4) {
        throw new Error(`Expected converted MaterialEdit+LightEdit chain to match legacy ir.materials+ir.lighting (PathTracer), maxDiff=${ptDiff}`);
    }
});
