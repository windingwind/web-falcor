import {
    AlphaMode, EnvMap, MaterialType, RenderGraph, ResourceFormat, Scene,
    createPass, float2, float3, float4,
    type Device, type SceneMaterialDesc, type SceneMeshDesc,
} from "@web-falcor/falcor";
import "@web-falcor/render-passes";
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

function makeWhiteEnv(device: Device): EnvMap {
    return new EnvMap(device, { width: 1, height: 1, data: new Float32Array([1, 1, 1, 1]) } as never);
}

function renderDeferred(device: Device, scene: Scene, size: number) {
    const graph = new RenderGraph(device, "A408 deferred");
    graph.onResize(size, size);
    graph.addPass(createPass(device, "GBufferRaster", {}), "G");
    graph.addPass(createPass(device, "DeferredLighting", { envLighting: true, shadowMode: "None" }), "L");
    graph.addEdge("G.vbuffer", "L.vbuffer");
    graph.markOutput("L.color");
    graph.setScene(scene);
    graph.execute(device.getRenderContext());
    return readOutput(device, graph, "L.color", size, size);
}

function renderPathTracer(device: Device, scene: Scene, size: number, spp = 16) {
    const graph = new RenderGraph(device, "A408 pt");
    graph.onResize(size, size);
    graph.addPass(createPass(device, "VBufferRT", {}), "V");
    graph.addPass(createPass(device, "PathTracer", { samplesPerPixel: spp, maxSurfaceBounces: 4, maxTransmissionBounces: 4 }), "PT");
    graph.addEdge("V.vbuffer", "PT.vbuffer");
    graph.addEdge("V.viewW", "PT.viewW");
    graph.markOutput("PT.color");
    graph.setScene(scene);
    graph.execute(device.getRenderContext());
    return readOutput(device, graph, "PT.color", size, size);
}

function renderForwardTranslucency(device: Device, scene: Scene, size: number) {
    const graph = new RenderGraph(device, "A408 forward translucency");
    graph.onResize(size, size);
    graph.addPass(createPass(device, "GBufferRaster", { alphaBlendPolicy: "Exclude", transmissionPolicy: "Exclude" }), "G");
    graph.addPass(createPass(device, "DeferredLighting", { envLighting: true, shadowMode: "None" }), "L");
    graph.addPass(createPass(device, "SceneColorPyramid", {}), "P");
    graph.addPass(createPass(device, "ForwardTranslucency", { slabThickness: 0.8 }), "F");
    graph.addEdge("G.vbuffer", "L.vbuffer");
    graph.addEdge("L.color", "P.color");
    graph.addEdge("P.pyramid", "F.color");
    graph.addEdge("G.depth", "F.depth");
    graph.markOutput("F.dst");
    graph.setScene(scene);
    graph.execute(device.getRenderContext());
    return readOutput(device, graph, "F.dst", size, size);
}

function renderGlassRefraction(device: Device, scene: Scene, size: number, backgroundSource: "ScreenSpace" | "RayTraced") {
    const graph = new RenderGraph(device, "A408 glass refraction");
    graph.onResize(size, size);
    graph.addPass(createPass(device, "GBufferRaster", {}), "G");
    graph.addPass(createPass(device, "DeferredLighting", { envLighting: true, shadowMode: "None" }), "L");
    graph.addPass(createPass(device, "GlassRefraction", { backgroundSource, thicknessModel: "Slab", thickness: 0.8 }), "GR");
    graph.addEdge("G.vbuffer", "L.vbuffer");
    graph.addEdge("G.vbuffer", "GR.vbuffer");
    graph.addEdge("L.color", "GR.color");
    graph.addEdge("L.color", "GR.background");
    graph.markOutput("GR.dst");
    graph.setScene(scene);
    graph.execute(device.getRenderContext());
    return readOutput(device, graph, "GR.dst", size, size);
}

function makeIridescenceScene(device: Device, iridescence?: NonNullable<SceneMaterialDesc["extension"]>["iridescence"]): Scene {
    const mat: SceneMaterialDesc = {
        name: "irid",
        header: { materialType: MaterialType.Standard, ior: 1.5, alphaMode: AlphaMode.Opaque },
        basic: {
            baseColor: new float4(0.8, 0.8, 0.8, 1),
            specular: new float4(0, 0.08, 0.9, 0), // smooth metallic-leaning surface for strong thin-film shift
        },
        ...(iridescence && { extension: { iridescence } }),
    };
    const scene = new Scene(device, [quad(0, 0)], [mat], []);
    scene.setEnvMap(makeWhiteEnv(device));
    scene.camera.setPosition(new float3(0, 0, 2));
    scene.camera.setTarget(new float3(0, 0, 0));
    scene.camera.setAspectRatio(1);
    return scene;
}

function makeDispersionStepScene(device: Device, dispersion?: number, angleRad = 0.65): Scene {
    // Angled glass slab (front z=1.0, back z=0.2 -> thickness 0.8) in front of a sharp vertical white/black step edge at z=0.
    const glassMat: SceneMaterialDesc = {
        name: "glass",
        header: { materialType: MaterialType.Standard, ior: 1.6, thinSurface: false, doubleSided: true, alphaMode: AlphaMode.Opaque },
        basic: {
            baseColor: new float4(1, 1, 1, 1),
            transmission: new float3(1, 1, 1),
            specularTransmission: 1.0,
            specular: new float4(0, 0.0, 0, 0),
        },
        ...(dispersion !== undefined && { extension: { dispersion } }),
    };
    const backQuad: SceneMeshDesc = {
        materialID: 0,
        vertices: [
            new float3(-2, -2, 0.2), new float3(-2, 2, 0.2),
            new float3(2, 2, 0.2), new float3(2, -2, 0.2),
        ].map((position, index) => ({
            position,
            normal: new float3(0, 0, -1),
            tangent: new float4(-1, 0, 0, 1),
            texCrd: new float2(index >= 2 ? 1 : 0, index === 1 || index === 2 ? 1 : 0),
        })),
        indices: new Uint32Array([0, 1, 2, 0, 2, 3]),
    };
    const whiteMat: SceneMaterialDesc = {
        name: "white",
        header: { materialType: MaterialType.Standard, emissive: true, twoSidedEmission: true, alphaMode: AlphaMode.Opaque },
        basic: { baseColor: new float4(0, 0, 0, 1), emissive: new float3(4, 4, 4), emissiveFactor: 1, specular: new float4(0, 1, 0, 0) },
    };
    const blackMat: SceneMaterialDesc = {
        name: "black",
        header: { materialType: MaterialType.Standard, alphaMode: AlphaMode.Opaque },
        basic: { baseColor: new float4(0, 0, 0, 1), specular: new float4(0, 1, 0, 0) },
    };
    const scene = new Scene(
        device,
        [quad(1.0, 0, -2, 2, -2, 2), backQuad, quad(0.0, 1, 0.0, 4.0, -4, 4), quad(0.0, 2, -4.0, 0.0, -4, 4)],
        [glassMat, whiteMat, blackMat],
        [],
    );
    scene.setEnvMap(new EnvMap(device, { width: 1, height: 1, data: new Float32Array([0, 0, 0, 1]) } as never));
    scene.camera.setPosition(new float3(2.2 * Math.sin(angleRad), 0, 1.0 + 2.2 * Math.cos(angleRad)));
    scene.camera.setTarget(new float3(0, 0, 1.0));
    scene.camera.setAspectRatio(1);
    return scene;
}

function centerRgb(buf: Float32Array, size: number): [number, number, number] {
    const c = (Math.floor(size / 2) * size + Math.floor(size / 2)) * 4;
    return [buf[c]!, buf[c + 1]!, buf[c + 2]!];
}

function maxChromaticSpread(buf: Float32Array): number {
    let best = 0;
    for (let i = 0; i < buf.length; i += 4) {
        const r = buf[i]!, g = buf[i + 1]!, b = buf[i + 2]!;
        const spread = Math.max(Math.abs(r - g), Math.abs(g - b), Math.abs(r - b));
        if (spread > best) best = spread;
    }
    return best;
}

gpuTest("A408.iridescenceZeroIsBitwiseIdentity", async ({ device }) => {
    const size = 32;
    const baseScene = makeIridescenceScene(device, undefined);
    const zeroScene = makeIridescenceScene(device, { factor: 0, ior: 1.33, thicknessMinimum: 100, thicknessMaximum: 400 });

    const defBase = await renderDeferred(device, baseScene, size);
    const defZero = await renderDeferred(device, zeroScene, size);
    const ptBase = await renderPathTracer(device, baseScene, size, 8);
    const ptZero = await renderPathTracer(device, zeroScene, size, 8);

    const bDefBase = new Uint32Array(defBase.buffer), bDefZero = new Uint32Array(defZero.buffer);
    const bPtBase = new Uint32Array(ptBase.buffer), bPtZero = new Uint32Array(ptZero.buffer);
    for (let i = 0; i < bDefBase.length; i++) {
        if (bDefBase[i] !== bDefZero[i]) throw new Error(`Deferred iridescence=0 mismatch at u32[${i}]`);
        if (bPtBase[i] !== bPtZero[i]) throw new Error(`PT iridescence=0 mismatch at u32[${i}]`);
    }
});

gpuTest("A408.iridescenceThicknessShiftsHueInPtAndRaster", async ({ device }) => {
    const size = 32;
    const s200 = makeIridescenceScene(device, { factor: 1, ior: 1.33, thicknessMinimum: 200, thicknessMaximum: 200 });
    const s450 = makeIridescenceScene(device, { factor: 1, ior: 1.33, thicknessMinimum: 450, thicknessMaximum: 450 });

    const def200 = centerRgb(await renderDeferred(device, s200, size), size);
    const def450 = centerRgb(await renderDeferred(device, s450, size), size);
    const pt200 = centerRgb(await renderPathTracer(device, s200, size, 16), size);
    const pt450 = centerRgb(await renderPathTracer(device, s450, size, 16), size);

    const defChroma200 = Math.max(...def200) - Math.min(...def200);
    const defChroma450 = Math.max(...def450) - Math.min(...def450);
    const ptChroma200 = Math.max(...pt200) - Math.min(...pt200);
    const ptChroma450 = Math.max(...pt450) - Math.min(...pt450);
    if (Math.max(defChroma200, defChroma450) < 0.05) {
        throw new Error(`Expected visible thin-film chroma in DeferredLighting, got 200nm=${def200} 450nm=${def450}`);
    }
    if (Math.max(ptChroma200, ptChroma450) < 0.05) {
        throw new Error(`Expected visible thin-film chroma in PathTracer, got 200nm=${pt200} 450nm=${pt450}`);
    }
    const defShift = Math.hypot(def200[0] - def450[0], def200[1] - def450[1], def200[2] - def450[2]);
    const ptShift = Math.hypot(pt200[0] - pt450[0], pt200[1] - pt450[1], pt200[2] - pt450[2]);
    if (defShift < 0.05 || ptShift < 0.05) {
        throw new Error(`Expected thickness hue shift: defShift=${defShift} ptShift=${ptShift}`);
    }
});

gpuTest("A408.dispersionZeroIsBitwiseIdentity", async ({ device }) => {
    const size = 32;
    const baseScene = makeDispersionStepScene(device, undefined);
    const zeroScene = makeDispersionStepScene(device, 0);

    for (const [label, fn] of [
        ["PT", (s: Scene) => renderPathTracer(device, s, size, 8)],
        ["ForwardTranslucency", (s: Scene) => renderForwardTranslucency(device, s, size)],
        ["GlassRefraction", (s: Scene) => renderGlassRefraction(device, s, size, "RayTraced")],
    ] as const) {
        const a = new Uint32Array((await fn(baseScene)).buffer);
        const b = new Uint32Array((await fn(zeroScene)).buffer);
        for (let i = 0; i < a.length; i++) {
            if (a[i] !== b[i]) throw new Error(`${label} dispersion=0 mismatch at u32[${i}]`);
        }
    }
});

gpuTest("A408.dispersionSplitsRgbInPtForwardTranslucencyAndGlassRefraction", async ({ device }) => {
    const size = 64;
    const dispScene = makeDispersionStepScene(device, 6.0, 0.65);

    const ptBuf = await renderPathTracer(device, dispScene, size, 16);
    const fwdBuf = await renderForwardTranslucency(device, dispScene, size);
    const grRtBuf = await renderGlassRefraction(device, dispScene, size, "RayTraced");

    const ptSpread = maxChromaticSpread(ptBuf);
    const fwdSpread = maxChromaticSpread(fwdBuf);
    const grRtSpread = maxChromaticSpread(grRtBuf);
    const maxVal = (b: Float32Array) => { let m = 0; for (let i = 0; i < b.length; i += 4) m = Math.max(m, b[i]!, b[i + 1]!, b[i + 2]!); return m; };
    const diag = `ptSpread=${ptSpread.toFixed(4)} (max=${maxVal(ptBuf).toFixed(3)}), fwdSpread=${fwdSpread.toFixed(4)} (max=${maxVal(fwdBuf).toFixed(3)}), grRtSpread=${grRtSpread.toFixed(4)} (max=${maxVal(grRtBuf).toFixed(3)})`;

    if (ptSpread < 0.25) throw new Error(`Expected chromatic dispersion fringe in PathTracer: ${diag}`);
    if (fwdSpread < 0.25) throw new Error(`Expected chromatic dispersion fringe in ForwardTranslucency: ${diag}`);
    if (grRtSpread < 0.25) throw new Error(`Expected chromatic dispersion fringe in GlassRefraction(RayTraced): ${diag}`);
});

gpuTest("A408.editableMaterialParametersUpdateRuntime", async ({ device }) => {
    const size = 32;
    const scene = makeIridescenceScene(device, { factor: 1, ior: 1.33, thicknessMinimum: 200, thicknessMaximum: 200 });
    const before = centerRgb(await renderDeferred(device, scene, size), size);
    const mat = scene.getMaterial("irid") as { iridescenceThicknessMaximum: number };
    mat.iridescenceThicknessMaximum = 450;
    const after = centerRgb(await renderDeferred(device, scene, size), size);
    const delta = Math.hypot(before[0] - after[0], before[1] - after[1], before[2] - after[2]);
    if (delta < 0.05) {
        throw new Error(`Expected runtime iridescenceThicknessMaximum edit to change rendered hue, before=${before} after=${after}`);
    }
});
