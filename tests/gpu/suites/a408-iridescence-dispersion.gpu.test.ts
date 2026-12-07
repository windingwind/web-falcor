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
    // 1. Same live Deferred + PathTracer graphs: iridescence 0 (no extension record) -> 1 (grows materialBuffer0) -> 0.
    const iridScene = makeIridescenceScene(device, undefined);
    const defGraph = new RenderGraph(device, "A408 live deferred");
    defGraph.onResize(size, size);
    defGraph.addPass(createPass(device, "GBufferRaster", {}), "G");
    defGraph.addPass(createPass(device, "DeferredLighting", { envLighting: true, shadowMode: "None" }), "L");
    defGraph.addEdge("G.vbuffer", "L.vbuffer");
    defGraph.markOutput("L.color");
    defGraph.setScene(iridScene);

    const ptGraph = new RenderGraph(device, "A408 live pt irid");
    ptGraph.onResize(size, size);
    ptGraph.addPass(createPass(device, "VBufferRT", {}), "V");
    ptGraph.addPass(createPass(device, "PathTracer", { samplesPerPixel: 16, maxSurfaceBounces: 4, maxTransmissionBounces: 4 }), "PT");
    ptGraph.addEdge("V.vbuffer", "PT.vbuffer");
    ptGraph.addEdge("V.viewW", "PT.viewW");
    ptGraph.markOutput("PT.color");
    ptGraph.setScene(iridScene);

    const runDef = async () => { defGraph.execute(device.getRenderContext()); return centerRgb(await readOutput(device, defGraph, "L.color", size, size), size); };
    const runPt = async () => { ptGraph.execute(device.getRenderContext()); return centerRgb(await readOutput(device, ptGraph, "PT.color", size, size), size); };

    const def0 = await runDef();
    const pt0 = await runPt();

    const mat = iridScene.getMaterial("irid") as { iridescenceFactor: number; iridescenceIor: number; iridescenceThicknessMaximum: number };
    mat.iridescenceFactor = 1.0;
    mat.iridescenceIor = 1.33;
    mat.iridescenceThicknessMaximum = 450;
    const defOn = await runDef();
    const ptOn = await runPt();
    const chroma = (c: [number, number, number]) => Math.max(...c) - Math.min(...c);
    if (chroma(defOn) < 0.05 || chroma(ptOn) < 0.05) {
        throw new Error(`Expected live-graph 0->1 iridescence chroma: def=${defOn} pt=${ptOn}`);
    }

    mat.iridescenceFactor = 0.0;
    const defBack = await runDef();
    const ptBack = await runPt();
    const dist = (a: [number, number, number], b: [number, number, number]) => Math.hypot(a[0] - b[0], a[1] - b[1], a[2] - b[2]);
    if (dist(def0, defBack) > 1e-5 || dist(pt0, ptBack) > 0.05) {
        throw new Error(`Expected live-graph 1->0 iridescence to restore baseline: def0=${def0} defBack=${defBack} pt0=${pt0} ptBack=${ptBack}`);
    }

    // 2. Same live ForwardTranslucency + PathTracer graphs: dispersion 0 (no extension record) -> 6 (grows materialBuffer0) -> 0.
    const dispSize = 64;
    const dispScene = makeDispersionStepScene(device, undefined, 0.65);
    const fwdGraph = new RenderGraph(device, "A408 live fwd disp");
    fwdGraph.onResize(dispSize, dispSize);
    fwdGraph.addPass(createPass(device, "GBufferRaster", { alphaBlendPolicy: "Exclude", transmissionPolicy: "Exclude" }), "G");
    fwdGraph.addPass(createPass(device, "DeferredLighting", { envLighting: true, shadowMode: "None" }), "L");
    fwdGraph.addPass(createPass(device, "SceneColorPyramid", {}), "P");
    fwdGraph.addPass(createPass(device, "ForwardTranslucency", { slabThickness: 0.8 }), "F");
    fwdGraph.addEdge("G.vbuffer", "L.vbuffer");
    fwdGraph.addEdge("L.color", "P.color");
    fwdGraph.addEdge("P.pyramid", "F.color");
    fwdGraph.addEdge("G.depth", "F.depth");
    fwdGraph.markOutput("F.dst");
    fwdGraph.setScene(dispScene);

    const ptDispGraph = new RenderGraph(device, "A408 live pt disp");
    ptDispGraph.onResize(dispSize, dispSize);
    ptDispGraph.addPass(createPass(device, "VBufferRT", {}), "V");
    ptDispGraph.addPass(createPass(device, "PathTracer", { samplesPerPixel: 16, maxSurfaceBounces: 4, maxTransmissionBounces: 4 }), "PT");
    ptDispGraph.addEdge("V.vbuffer", "PT.vbuffer");
    ptDispGraph.addEdge("V.viewW", "PT.viewW");
    ptDispGraph.markOutput("PT.color");
    ptDispGraph.setScene(dispScene);

    const runFwdDisp = async () => { fwdGraph.execute(device.getRenderContext()); return maxChromaticSpread(await readOutput(device, fwdGraph, "F.dst", dispSize, dispSize)); };
    const runPtDisp = async () => { ptDispGraph.execute(device.getRenderContext()); return maxChromaticSpread(await readOutput(device, ptDispGraph, "PT.color", dispSize, dispSize)); };

    const fwdDisp0 = await runFwdDisp();
    const ptDisp0 = await runPtDisp();
    if (fwdDisp0 > 1e-4 || ptDisp0 > 1e-4) {
        throw new Error(`Expected zero dispersion spread initially: fwd=${fwdDisp0} pt=${ptDisp0}`);
    }

    const glassMat = dispScene.getMaterial("glass") as { dispersion: number };
    glassMat.dispersion = 6.0;
    const fwdDispOn = await runFwdDisp();
    const ptDispOn = await runPtDisp();
    if (fwdDispOn < 0.25 || ptDispOn < 0.25) {
        throw new Error(`Expected live-graph 0->6 dispersion fringe: fwd=${fwdDispOn} pt=${ptDispOn}`);
    }

    glassMat.dispersion = 0.0;
    const fwdDispBack = await runFwdDisp();
    const ptDispBack = await runPtDisp();
    if (fwdDispBack > 1e-4 || ptDispBack > 1e-4) {
        throw new Error(`Expected live-graph 6->0 dispersion to restore zero spread: fwd=${fwdDispBack} pt=${ptDispBack}`);
    }
});

gpuTest("A408.glassRefractionDispersionNearCriticalTirConservesEnergy", async ({ device }) => {
    const size = 32;
    // Backface exit interface (normal -Z facing away from +Z camera -> frontFacing=false, eta = ior_c > 1).
    // With ior = 1.6, dispersion = 8.0 -> halfSpread = 0.6 * 0.025 * 8 = 0.12 -> ior_R = 1.48, ior_G = 1.60, ior_B = 1.72.
    // Critical angles: sin(theta_c) = 1 / ior_c -> R: 0.6757 (42.5 deg), G: 0.6250 (38.7 deg), B: 0.5814 (35.5 deg).
    // At camera angle 38.0 deg (sin = 0.6157): Blue is in TOTAL INTERNAL REFLECTION (eta_B * sin = 1.059 > 1),
    // while Red and Green still refract! Under a uniform white (1,1,1) env map, Blue must route 100% of its energy
    // to reflection (output B ~= 1.0) in both sharp (roughness=0) and rough (roughness=0.15, ROUGH_BLUR) modes.
    for (const roughness of [0.0, 0.15]) {
        const glassMat: SceneMaterialDesc = {
            name: "tirGlass",
            header: { materialType: MaterialType.Standard, ior: 1.6, thinSurface: false, doubleSided: true, alphaMode: AlphaMode.Opaque },
            basic: {
                baseColor: new float4(1, 1, 1, 1),
                transmission: new float3(1, 1, 1),
                specularTransmission: 1.0,
                specular: new float4(0, roughness, 0, 0),
            },
            extension: { dispersion: 8.0 },
        };
        // Winding facing -Z so camera at +Z sees the backface (frontFacing=false -> exiting glass into air).
        const backFacingQuad: SceneMeshDesc = {
            materialID: 0,
            vertices: [
                new float3(-2, -2, 0), new float3(-2, 2, 0),
                new float3(2, 2, 0), new float3(2, -2, 0),
            ].map((position, index) => ({
                position,
                normal: new float3(0, 0, -1),
                tangent: new float4(-1, 0, 0, 1),
                texCrd: new float2(index >= 2 ? 1 : 0, index === 1 || index === 2 ? 1 : 0),
            })),
            indices: new Uint32Array([0, 1, 2, 0, 2, 3]),
        };
        const scene = new Scene(device, [backFacingQuad], [glassMat], []);
        scene.setEnvMap(makeWhiteEnv(device));
        const angle = (38.0 * Math.PI) / 180.0;
        scene.camera.setPosition(new float3(2.0 * Math.sin(angle), 0, 2.0 * Math.cos(angle)));
        scene.camera.setTarget(new float3(0, 0, 0));
        scene.camera.setAspectRatio(1);

        const buf = await renderGlassRefraction(device, scene, size, "RayTraced");
        const c = centerRgb(buf, size);
        // Blue is in entry TIR -> entryFresnel.b = 1.0 -> reflected = 1.0 -> output B must be ~1.0 (not dropped to base Fresnel < 0.3!).
        if (c[2] < 0.95 || c[2] > 1.05) {
            throw new Error(`Expected TIR Blue channel energy conservation (~1.0) at roughness=${roughness}, got RGB=${c}`);
        }
        // Red is below critical angle (transmits with exit loss 1 - F_R, plus entry reflection F_R -> lower than TIR 1.0, > 0.3).
        if (c[0] < 0.3 || c[0] >= c[2] - 0.01) {
            throw new Error(`Expected Red channel (transmitting) < Blue channel (TIR) at roughness=${roughness}, got RGB=${c}`);
        }
    }
});
