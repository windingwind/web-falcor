import {
    AlphaMode, EnvMap, LightType, MaterialType, RenderGraph, Scene,
    createPass, float2, float3, float4,
    type AnalyticLight, type Device, type SceneMaterialDesc, type SceneMeshDesc,
} from "@web-falcor/falcor";
import { gpuTest } from "../harness/registry.js";
import { readOutput } from "./gltf-finite-read.js";

function assert(cond: boolean, msg: string): void {
    if (!cond) throw new Error(msg);
}

function makeQuad(z: number, materialID: number, x0 = -2, x1 = 2, y0 = -2, y1 = 2): SceneMeshDesc {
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

function maxAbsDiff(a: Float32Array, b: Float32Array): number {
    let m = 0;
    for (let i = 0; i < a.length; i++) {
        const d = Math.abs(a[i]! - b[i]!);
        if (d > m) m = d;
    }
    return m;
}

function regionMeanRgb(
    rgba: Float32Array,
    w: number,
    x0: number,
    x1: number,
    y0: number,
    y1: number,
): [number, number, number] {
    let r = 0, g = 0, b = 0, n = 0;
    for (let y = y0; y < y1; y++) {
        for (let x = x0; x < x1; x++) {
            const o = (y * w + x) * 4;
            r += rgba[o]!;
            g += rgba[o + 1]!;
            b += rgba[o + 2]!;
            n++;
        }
    }
    return n > 0 ? [r / n, g / n, b / n] : [0, 0, 0];
}

gpuTest("A410.connectedMatchesUnconnectedMultiLight", async ({ device }) => {
    const W = 64, H = 64;
    const receiverMat: SceneMaterialDesc = {
        name: "Receiver",
        header: { materialType: MaterialType.Standard, alphaMode: AlphaMode.Opaque },
        basic: { baseColor: new float4(0.8, 0.8, 0.8, 1), specular: new float4(0, 0.8, 0, 0) },
    };
    const occluderMat: SceneMaterialDesc = {
        name: "Occluder",
        header: { materialType: MaterialType.Standard, alphaMode: AlphaMode.Opaque },
        basic: { baseColor: new float4(0.3, 0.3, 0.3, 1), specular: new float4(0, 0.7, 0, 0) },
    };

    // 6 active shadow-casting lights (>4 lights: proves zero 4-light cap!).
    const lights: AnalyticLight[] = [
        { type: LightType.Directional, name: "Sun", dirW: new float3(0.2, -0.2, -1), intensity: new float3(1.2, 1.1, 1.0), active: true, castShadow: true },
        { type: LightType.Point, name: "P1", posW: new float3(-2.5, 1.5, 2.5), intensity: new float3(6, 2, 2), active: true, castShadow: true },
        { type: LightType.Point, name: "P2", posW: new float3(2.5, 1.5, 2.5), intensity: new float3(2, 6, 2), active: true, castShadow: true },
        { type: LightType.Point, name: "P3", posW: new float3(-2.5, -1.5, 2.5), intensity: new float3(2, 2, 6), active: true, castShadow: true },
        { type: LightType.Point, name: "P4", posW: new float3(2.5, -1.5, 2.5), intensity: new float3(5, 5, 1), active: true, castShadow: true },
        { type: LightType.Point, name: "P5", posW: new float3(0, 2.5, 2.5), intensity: new float3(4, 1, 5), active: true, castShadow: true },
    ];

    const scene = new Scene(
        device,
        [
            makeQuad(0, 0, -3, 3, -3, 3),            // large receiver plane at z=0
            makeQuad(1.0, 1, -0.5, 0.5, -0.5, 0.5),  // small occluder casting 6 distinct shadows
        ],
        [receiverMat, occluderMat],
        lights,
    );
    scene.setEnvMap(new EnvMap(device, { width: 1, height: 1, data: new Float32Array([0, 0, 0, 1]) } as never));
    scene.camera.setPosition(new float3(0, 0, 5));
    scene.camera.setTarget(new float3(0, 0, 0));
    scene.camera.setAspectRatio(1);

    for (const mode of ["RayTraced", "ShadowMap"] as const) {
        // 1. Unconnected DeferredLighting (inline ShadowVisibility.slangh)
        const gUnconn = new RenderGraph(device, `A410_Unconn_${mode}`);
        gUnconn.onResize(W, H);
        gUnconn.addPass(createPass(device, "GBufferRaster", {}), "GBuf");
        gUnconn.addPass(createPass(device, "DeferredLighting", {
            brdf: "LambertGGX",
            shadowMode: mode,
            envLighting: false,
            areaLightGrid: 2,
        }), "Light");
        gUnconn.addEdge("GBuf.vbuffer", "Light.vbuffer");
        if (mode === "ShadowMap") {
            gUnconn.addPass(createPass(device, "CascadedShadowMap", { mapSize: 256 }), "CSM");
            gUnconn.addEdge("CSM.shadowMap", "Light.shadowMap");
            gUnconn.addEdge("CSM.cascadeData", "Light.cascadeData");
        }
        gUnconn.markOutput("Light.color");
        gUnconn.setScene(scene);
        gUnconn.execute(device.getRenderContext());
        const imgUnconn = await readOutput(device, gUnconn, "Light.color", W, H);

        // 2. Connected ShadowVisibility -> DeferredLighting (ALL 6 lights via buffer!)
        const gConn = new RenderGraph(device, `A410_Conn_${mode}`);
        gConn.onResize(W, H);
        gConn.addPass(createPass(device, "GBufferRaster", {}), "GBuf");
        gConn.addPass(createPass(device, "ShadowVisibility", {
            shadowMode: mode,
            areaLightGrid: 2,
        }), "ShadowVis");
        gConn.addPass(createPass(device, "DeferredLighting", {
            brdf: "LambertGGX",
            shadowMode: mode,
            envLighting: false,
            areaLightGrid: 2,
        }), "Light");
        gConn.addEdge("GBuf.vbuffer", "ShadowVis.vbuffer");
        gConn.addEdge("GBuf.vbuffer", "Light.vbuffer");
        gConn.addEdge("ShadowVis.shadowVisibility", "Light.shadowVisibility");
        if (mode === "ShadowMap") {
            gConn.addPass(createPass(device, "CascadedShadowMap", { mapSize: 256 }), "CSM");
            gConn.addEdge("CSM.shadowMap", "ShadowVis.shadowMap");
            gConn.addEdge("CSM.cascadeData", "ShadowVis.cascadeData");
        }
        gConn.markOutput("Light.color");
        gConn.setScene(scene);
        gConn.execute(device.getRenderContext());
        const imgConn = await readOutput(device, gConn, "Light.color", W, H);

        const diff = maxAbsDiff(imgUnconn, imgConn);
        assert(diff === 0, `A410 ${mode}: expected connected == unconnected pixel-identical, got maxAbsDiff=${diff}`);
    }
});

gpuTest("A410.cyclesBlendAndUnlitConsistency", async ({ device }) => {
    const W = 64, H = 64;
    const receiverMat: SceneMaterialDesc = {
        name: "Receiver",
        header: { materialType: MaterialType.Standard, alphaMode: AlphaMode.Opaque },
        basic: { baseColor: new float4(1, 1, 1, 1), specular: new float4(0, 0.9, 0, 0) },
    };
    const blendMat: SceneMaterialDesc = {
        name: "BlendHalf",
        header: { materialType: MaterialType.Standard, alphaMode: AlphaMode.Opaque, alphaBlend: true },
        basic: { baseColor: new float4(1, 1, 1, 0.5), applyBaseColorFactor: true, specular: new float4(0, 0.8, 0, 0) },
    };
    const unlitMat: SceneMaterialDesc = {
        name: "UnlitOccluder",
        header: { materialType: MaterialType.Standard, alphaMode: AlphaMode.Opaque, unlit: true },
        basic: { baseColor: new float4(1, 0, 0, 1), specular: new float4(0, 0.8, 0, 0) },
    };

    // Light shines straight along -Z onto receiver at z=0.
    // Left half (x in [-2, 0]) is behind 3 BLEND layers (alpha=0.5 each -> transmittance = 0.5^3 = 0.125).
    // Right half (x in [0, 2]) is behind an unlit surface (Cycles camera-only -> transmittance = 1.0).
    // Camera sits at z=0.8 looking at z=0 so it sees the receiver directly without hitting the occluders at z=1.5..2.5.
    const scene = new Scene(
        device,
        [
            makeQuad(0.0, 0, -2, 2, -2, 2),       // receiver
            makeQuad(1.5, 1, -2, 0, -2, 2),       // BLEND layer 1 (left)
            makeQuad(2.0, 1, -2, 0, -2, 2),       // BLEND layer 2 (left)
            makeQuad(2.5, 1, -2, 0, -2, 2),       // BLEND layer 3 (left)
            makeQuad(1.8, 2, 0, 2, -2, 2),        // Unlit occluder (right)
        ],
        [receiverMat, blendMat, unlitMat],
        [{ type: LightType.Directional, name: "Sun", dirW: new float3(0, 0, -1), intensity: new float3(3, 3, 3), active: true, castShadow: true }],
    );
    scene.setEnvMap(new EnvMap(device, { width: 1, height: 1, data: new Float32Array([0, 0, 0, 1]) } as never));
    scene.camera.setPosition(new float3(0, 0, 1.0));
    scene.camera.setTarget(new float3(0, 0, 0));
    scene.camera.setAspectRatio(1);

    // 1. VisibilityQuery (through Visibility.slangh -> ShadowVisibility.slangh)
    const gVq = new RenderGraph(device, "A410_VQ");
    gVq.onResize(W, H);
    gVq.addPass(createPass(device, "GBufferRaster", {}), "GBuf");
    gVq.addPass(createPass(device, "VisibilityQuery", { mode: "RayTraced" }), "VQ");
    gVq.addEdge("GBuf.vbuffer", "VQ.vbuffer");
    gVq.markOutput("VQ.visibility");
    gVq.setScene(scene);
    gVq.execute(device.getRenderContext());
    const vqImg = await readOutput(device, gVq, "VQ.visibility", W, H);
    const leftVq = regionMeanRgb(vqImg, W, 8, 24, 20, 44)[0];
    const rightVq = regionMeanRgb(vqImg, W, 40, 56, 20, 44)[0];
    assert(Math.abs(leftVq - 0.125) < 0.01, `VisibilityQuery expected 3-layer BLEND transmittance 0.125, got ${leftVq}`);
    assert(Math.abs(rightVq - 1.0) < 0.01, `VisibilityQuery expected unlit pass-through 1.0, got ${rightVq}`);

    // 2. ShadowVisibility AOV matches VisibilityQuery identically
    const gSv = new RenderGraph(device, "A410_SV");
    gSv.onResize(W, H);
    gSv.addPass(createPass(device, "GBufferRaster", {}), "GBuf");
    gSv.addPass(createPass(device, "ShadowVisibility", { shadowMode: "RayTraced" }), "SV");
    gSv.addEdge("GBuf.vbuffer", "SV.vbuffer");
    gSv.markOutput("SV.visibility");
    gSv.setScene(scene);
    gSv.execute(device.getRenderContext());
    const svImg = await readOutput(device, gSv, "SV.visibility", W, H);
    const leftSv = regionMeanRgb(svImg, W, 8, 24, 20, 44)[0];
    const rightSv = regionMeanRgb(svImg, W, 40, 56, 20, 44)[0];
    assert(Math.abs(leftSv - 0.125) < 0.01, `ShadowVisibility expected 3-layer BLEND transmittance 0.125, got ${leftSv}`);
    assert(Math.abs(rightSv - 1.0) < 0.01, `ShadowVisibility expected unlit pass-through 1.0, got ${rightSv}`);
});
