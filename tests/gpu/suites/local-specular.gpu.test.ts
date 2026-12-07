/**
 * A385 (D143 Option 1): GPU tests for the standalone LocalSpecular render-graph node and its composition with
 * SkyVisibility, DeferredLighting, and the separate optional SSR node.
 */
import { EnvMap, RenderGraph, ResourceBindFlags, ResourceFormat, Scene, createPass, float2, float3, float4, generateTangents, type Device, type StaticVertex } from "@web-falcor/falcor";
import "@web-falcor/render-passes";
import { gpuTest, expectEq } from "../harness/registry.js";

const size = 128;
const sky = [0.6, 0.7, 0.9] as const;
const eye = [0.8, 2.2, 2.4] as const;
const occ = { y: 0.6, x0: -0.2, x1: 0.6, z0: -0.3, z1: 0.5 };

function quad(cx: number, y: number, cz: number, half: number): { vertices: StaticVertex[]; indices: Uint32Array } {
    const n = new float3(0, 1, 0);
    const t0 = new float4(0, 0, 0, 0);
    const vertices: StaticVertex[] = [
        { position: new float3(cx - half, y, cz - half), normal: n, tangent: t0, texCrd: new float2(0, 0) },
        { position: new float3(cx + half, y, cz - half), normal: n, tangent: t0, texCrd: new float2(1, 0) },
        { position: new float3(cx - half, y, cz + half), normal: n, tangent: t0, texCrd: new float2(0, 1) },
        { position: new float3(cx + half, y, cz + half), normal: n, tangent: t0, texCrd: new float2(1, 1) },
    ];
    const indices = new Uint32Array([0, 2, 1, 1, 2, 3]);
    generateTangents(vertices, indices);
    return { vertices, indices };
}

function makeScene(device: Device, withOccluder: boolean, roughness: number, blackBlocker = false): Scene {
    const meshes: { vertices: StaticVertex[]; indices: Uint32Array; materialID: number }[] = [
        { ...quad(0, 0, 0, 2.5), materialID: 0 },
    ];
    const mats = [
        { basic: { baseColor: new float4(0.8, 0.8, 0.8, 1), specular: new float4(0, roughness, 0, 0) } },
    ];
    if (withOccluder) {
        const q = quad((occ.x0 + occ.x1) / 2, occ.y, (occ.z0 + occ.z1) / 2, (occ.x1 - occ.x0) / 2);
        meshes.push({ ...q, materialID: 1 });
        mats.push(
            blackBlocker
                ? { basic: { baseColor: new float4(0, 0, 0, 1), specular: new float4(0, 1.0, 0, 0) }, header: { ior: 1.0, doubleSided: true } }
                : { basic: { baseColor: new float4(0.6, 0.8, 0.6, 1), specular: new float4(0, 0.3, 0, 0) }, header: { doubleSided: true } },
        );
    }
    const scene = new Scene(device, meshes, mats);
    scene.setEnvMap(new EnvMap(device, { width: 1, height: 1, data: new Float32Array([sky[0], sky[1], sky[2], 1]) }));
    scene.camera.setPosition(new float3(...eye));
    scene.camera.setTarget(new float3(0.2, 0, 0.1));
    scene.camera.setAspectRatio(1);
    return scene;
}

function bitwiseDiff(a: Float32Array, b: Float32Array): number {
    const ua = new Uint32Array(a.buffer, a.byteOffset, a.length);
    const ub = new Uint32Array(b.buffer, b.byteOffset, b.length);
    let d = 0;
    for (let i = 0; i < ua.length; i++) if (ua[i] !== ub[i]) d++;
    return d;
}

async function runUpstream(
    device: Device,
    scene: Scene,
    localSpecProps: Record<string, unknown> | null,
    lightingProps: Record<string, unknown> = {},
): Promise<Record<string, Float32Array>> {
    const g = new RenderGraph(device, "LocalSpecUpstream");
    g.onResize(size, size);
    g.addPass(createPass(device, "GBufferRaster", { samplePattern: "Center" }), "GB");
    g.addPass(createPass(device, "SkyVisibility", { gridSize: 8, analyticLights: false }), "Sky");
    g.addEdge("GB.vbuffer", "Sky.vbuffer");
    g.addEdge("GB.viewW", "Sky.viewW");
    if (localSpecProps !== null) {
        g.addPass(createPass(device, "LocalSpecular", localSpecProps), "Loc");
        g.addEdge("GB.vbuffer", "Loc.vbuffer");
        g.addEdge("GB.viewW", "Loc.viewW");
        g.addEdge("Sky.skyBounce", "Loc.skyBounce");
    }
    g.addPass(createPass(device, "DeferredLighting", {
        brdf: "LambertGGX",
        shadowMode: "None",
        envSpecularOcclusion: "On",
        indirectSpecular: localSpecProps !== null,
        ...lightingProps,
    }), "L");
    g.addEdge("GB.vbuffer", "L.vbuffer");
    g.addEdge("GB.viewW", "L.viewW");
    g.addEdge("Sky.skyIndirect", "L.skyIndirect");
    if (localSpecProps !== null) g.addEdge("Loc.localSpecular", "L.skyBounce");
    g.markOutput("L.specular");
    g.markOutput("L.diffuse");
    g.markOutput("GB.posW");
    if (localSpecProps !== null) g.markOutput("Loc.localSpecular");
    g.setScene(scene);
    await g.init();
    g.compile(device.renderContext);
    g.execute(device.renderContext);
    const read = async (name: string) => new Float32Array((await device.renderContext.readTextureSubresource(g.getOutput(name)!)).buffer);
    const out: Record<string, Float32Array> = {
        specular: await read("L.specular"),
        diffuse: await read("L.diffuse"),
        posW: await read("GB.posW"),
    };
    if (localSpecProps !== null) out.localSpecular = await read("Loc.localSpecular");
    return out;
}

gpuTest("LocalSpecular.openSkyBlackBlockerAndRoughnessRange", async ({ device }) => {
    const rough = 0.85;
    // Open sky: no blocked rays -> LocalSpecular adds bitwise zero to DeferredLighting.
    const openScene = makeScene(device, false, rough);
    const openOff = await runUpstream(device, openScene, null);
    const openOn = await runUpstream(device, openScene, { raysPerPixel: 4, minRoughness: 0.1, maxRoughness: 1.0, resolve: true, bounceShading: true });
    expectEq(bitwiseDiff(openOff.specular!, openOn.specular!), 0, "open sky: LocalSpecular matches unwired bitwise");

    // Non-emissive black blocker: blocked rays hit zero-radiance surface -> zero specular fill.
    const blackScene = makeScene(device, true, rough, true);
    const blackOff = await runUpstream(device, blackScene, null);
    const blackOn = await runUpstream(device, blackScene, { raysPerPixel: 4, minRoughness: 0.1, maxRoughness: 1.0, resolve: true, bounceShading: true });
    expectEq(bitwiseDiff(blackOff.specular!, blackOn.specular!), 0, "black blocker: LocalSpecular adds zero fill bitwise");

    // Roughness outside [minRoughness, maxRoughness]: LocalSpecular outputs zero -> matches unwired bitwise.
    const occScene = makeScene(device, true, rough);
    const occOff = await runUpstream(device, occScene, null);
    const outOfRange = await runUpstream(device, occScene, { raysPerPixel: 4, minRoughness: 0.1, maxRoughness: 0.5, resolve: true, bounceShading: true });
    expectEq(bitwiseDiff(occOff.specular!, outOfRange.specular!), 0, "roughness outside [minRoughness, maxRoughness] is a bitwise no-op");
});

gpuTest("LocalSpecular.reflectiveBlockerLiftsSpecularAndHonorsBounceAndResolve", async ({ device }) => {
    // Ground (metallic 0.8, roughness 0.6) in front of a vertical sky-lit wall at x = -0.8 facing +x:
    // the camera at (+1.8, 1.2, 0) looks toward the ground so broad GGX reflection rays hit the vertical wall.
    // The wall faces horizontally (+x), so half its hemisphere sees open sky (bounceShading=true lifts it over false).
    const wn = new float3(1, 0, 0), t0 = new float4(0, 0, 0, 0);
    const wallMesh = {
        vertices: [
            { position: new float3(-0.8, 0, -2.0), normal: wn, tangent: t0, texCrd: new float2(0, 0) },
            { position: new float3(-0.8, 0, 2.0), normal: wn, tangent: t0, texCrd: new float2(1, 0) },
            { position: new float3(-0.8, 2.5, -2.0), normal: wn, tangent: t0, texCrd: new float2(0, 1) },
            { position: new float3(-0.8, 2.5, 2.0), normal: wn, tangent: t0, texCrd: new float2(1, 1) },
        ] as StaticVertex[],
        indices: new Uint32Array([0, 1, 2, 2, 1, 3]),
        materialID: 1,
    };
    generateTangents(wallMesh.vertices, wallMesh.indices);
    const groundMat = { basic: { baseColor: new float4(0.8, 0.8, 0.8, 1), specular: new float4(0, 0.6, 0.8, 0) } };
    const wallMat = { basic: { baseColor: new float4(0.7, 0.85, 0.7, 1), specular: new float4(0, 0.5, 0, 0) } };
    const setupCam = (s: Scene) => {
        s.setEnvMap(new EnvMap(device, { width: 1, height: 1, data: new Float32Array([sky[0], sky[1], sky[2], 1]) }));
        s.camera.setPosition(new float3(1.8, 1.2, 0));
        s.camera.setTarget(new float3(-0.2, 0, 0));
        s.camera.setAspectRatio(1);
    };
    const scene = new Scene(device, [{ ...quad(0, 0, 0, 2.5), materialID: 0 }, wallMesh], [groundMat, wallMat]);
    const openScene = new Scene(device, [{ ...quad(0, 0, 0, 2.5), materialID: 0 }], [groundMat]);
    setupCam(scene);
    setupCam(openScene);

    const off = await runUpstream(device, scene, null);
    const unocc = await runUpstream(device, openScene, null);
    const bounceOn = await runUpstream(device, scene, { raysPerPixel: 4, minRoughness: 0.1, maxRoughness: 1.0, resolve: true, bounceShading: true });
    const bounceOff = await runUpstream(device, scene, { raysPerPixel: 4, minRoughness: 0.1, maxRoughness: 1.0, resolve: true, bounceShading: false });
    const resolveOff = await runUpstream(device, scene, { raysPerPixel: 4, minRoughness: 0.1, maxRoughness: 1.0, resolve: false, bounceShading: true });

    let shaded = 0, lifted = 0, exceeded = 0, sumOff = 0, sumBounceOn = 0, sumBounceOff = 0, sumResolveOff = 0;
    for (let i = 0; i < size * size; i++) {
        const y = off.posW![i * 4 + 1]!;
        const x = off.posW![i * 4]!;
        const z = off.posW![i * 4 + 2]!;
        if (Math.abs(y) > 0.01) continue;
        if (x < -0.7 || x > 0.4 || Math.abs(z) > 0.8) continue;
        shaded++;
        const vOff = off.specular![i * 4 + 1]!;
        const vOn = bounceOn.specular![i * 4 + 1]!;
        const vNoB = bounceOff.specular![i * 4 + 1]!;
        const vNoR = resolveOff.specular![i * 4 + 1]!;
        const vUnocc = unocc.specular![i * 4 + 1]!;
        if (vOn > vOff + 1e-3) lifted++;
        if (vOn > vUnocc + 1e-2) exceeded++;
        sumOff += vOff;
        sumBounceOn += vOn;
        sumBounceOff += vNoB;
        sumResolveOff += vNoR;
    }
    console.error(`# a385-local-spec: shaded=${shaded} lifted=${lifted} off=${(sumOff / shaded).toFixed(4)} bounceOn=${(sumBounceOn / shaded).toFixed(4)} bounceOff=${(sumBounceOff / shaded).toFixed(4)} resolveOff=${(sumResolveOff / shaded).toFixed(4)}`);
    expectEq(shaded > 200 && lifted > shaded * 0.9, true, `occluded broad specular lifted (${lifted}/${shaded})`);
    expectEq(exceeded, 0, "LocalSpecular never exceeds unoccluded env specular");
    expectEq(sumBounceOn > sumBounceOff * 1.1, true, `bounceShading=true lifts sky-lit wall over direct-only (${sumBounceOn} > ${sumBounceOff})`);
    expectEq(sumResolveOff > sumOff * 1.05, true, `resolve=false also lifts occluded broad specular (${sumResolveOff} > ${sumOff})`);
});

gpuTest("LocalSpecular.composesConfidenceBlendedWithSSR", async ({ device }) => {
    // Acyclic graph: GB -> SkyVisibility -> DeferredLighting -> (HiZBuild -> SSR) -> LocalSpecular (color + ssrReflection -> dst, reflection).
    const scene = makeScene(device, true, 0.5);
    const g = new RenderGraph(device, "LocalSpecWithSSR");
    g.onResize(size, size);
    g.addPass(createPass(device, "GBufferRaster", { samplePattern: "Center" }), "GB");
    g.addPass(createPass(device, "SkyVisibility", { gridSize: 8, analyticLights: false }), "Sky");
    g.addPass(createPass(device, "DeferredLighting", { brdf: "LambertGGX", shadowMode: "None", envSpecularOcclusion: "On" }), "L");
    g.addPass(createPass(device, "HiZBuild", {}), "Z");
    g.addPass(createPass(device, "SSR", { maxRoughness: 0.6, temporal: false }), "S");
    g.addPass(createPass(device, "LocalSpecular", { raysPerPixel: 4, minRoughness: 0.1, maxRoughness: 1.0, resolve: true, bounceShading: true }), "Loc");

    g.addEdge("GB.vbuffer", "Sky.vbuffer");
    g.addEdge("GB.viewW", "Sky.viewW");
    g.addEdge("GB.vbuffer", "L.vbuffer");
    g.addEdge("GB.viewW", "L.viewW");
    g.addEdge("Sky.skyIndirect", "L.skyIndirect");
    g.addEdge("GB.depth", "Z.depth");
    g.addEdge("L.color", "S.color");
    g.addEdge("GB.depth", "S.depth");
    g.addEdge("GB.normW", "S.normW");
    g.addEdge("GB.specRough", "S.specRough");
    g.addEdge("Z.hiz", "S.hiz");
    g.addEdge("GB.vbuffer", "Loc.vbuffer");
    g.addEdge("GB.viewW", "Loc.viewW");
    g.addEdge("Sky.skyBounce", "Loc.skyBounce");
    g.addEdge("L.color", "Loc.color");
    g.addEdge("S.reflection", "Loc.ssrReflection");

    g.markOutput("L.color");
    g.markOutput("S.reflection");
    g.markOutput("Loc.reflection");
    g.markOutput("Loc.dst");
    g.setScene(scene);
    await g.init();
    g.compile(device.renderContext);
    g.execute(device.renderContext);

    const read = async (name: string) => new Float32Array((await device.renderContext.readTextureSubresource(g.getOutput(name)!)).buffer);
    const base = await read("L.color");
    const ssrRefl = await read("S.reflection");
    const compRefl = await read("Loc.reflection");
    const dst = await read("Loc.dst");

    let bvhFallbackCount = 0, nonFinite = 0, maxAddErr = 0;
    for (let i = 0; i < size * size; i++) {
        for (let c = 0; c < 3; c++) {
            const v = dst[i * 4 + c]!;
            if (!Number.isFinite(v)) nonFinite++;
            const expected = base[i * 4 + c]! + compRefl[i * 4 + c]!;
            maxAddErr = Math.max(maxAddErr, Math.abs(v - expected));
        }
        if (ssrRefl[i * 4 + 3]! === 0 && compRefl[i * 4 + 1]! > 1e-4) bvhFallbackCount++;
    }
    console.error(`# a385-ssr-compose: bvhFallback=${bvhFallbackCount} maxAddErr=${maxAddErr.toExponential(2)} nonFinite=${nonFinite}`);
    expectEq(nonFinite, 0, "composed dst is finite everywhere");
    expectEq(maxAddErr < 1e-5, true, `dst == color + confidence-blended reflection (maxErr=${maxAddErr})`);
    expectEq(bvhFallbackCount > 100, true, `BVH LocalSpecular fills where SSR confidence is 0 (${bvhFallbackCount} px)`);
});

gpuTest("LocalSpecular.emptyScenePreservesColorAndSSRComposite", async ({ device }) => {
    // Empty scene (worldBounds === null): BVH contributes zero (localSpecular == 0), while dst and reflection
    // must preserve the documented composite formula: reflection = (ssr.rgb, saturate(ssr.a)), dst = color + ssr.rgb.
    const w = 16, h = 16;
    const emptyScene = new Scene(device, [], []);
    const colorData = new Float32Array(w * h * 4);
    const ssrData = new Float32Array(w * h * 4);
    for (let i = 0; i < w * h; i++) {
        colorData.set([0.2, 0.4, 0.6, 1.0], i * 4);
        ssrData.set([0.1, 0.25, 0.35, 0.75], i * 4);
    }
    const vbufTex = device.createTexture2D(w, h, ResourceFormat.RGBA32Uint, 1, 1, new Uint32Array(w * h * 4), ResourceBindFlags.ShaderResource);
    const colorTex = device.createTexture2D(w, h, ResourceFormat.RGBA32Float, 1, 1, colorData, ResourceBindFlags.ShaderResource);
    const ssrTex = device.createTexture2D(w, h, ResourceFormat.RGBA32Float, 1, 1, ssrData, ResourceBindFlags.ShaderResource);

    const g = new RenderGraph(device, "LocalSpecEmptyScene");
    g.onResize(w, h);
    g.addPass(createPass(device, "LocalSpecular", { raysPerPixel: 2 }), "Loc");
    g.setInput("Loc.vbuffer", vbufTex);
    g.setInput("Loc.color", colorTex);
    g.setInput("Loc.ssrReflection", ssrTex);
    g.markOutput("Loc.localSpecular");
    g.markOutput("Loc.reflection");
    g.markOutput("Loc.dst");
    g.setScene(emptyScene);
    await g.init();
    g.compile(device.renderContext);
    g.execute(device.renderContext);

    const read = async (name: string) => new Float32Array((await device.renderContext.readTextureSubresource(g.getOutput(name)!)).buffer);
    const loc = await read("Loc.localSpecular");
    const refl = await read("Loc.reflection");
    const dst = await read("Loc.dst");
    for (let i = 0; i < w * h; i++) {
        const j = i * 4;
        expectEq(loc[j], 0, "empty scene localSpecular.r == 0");
        expectEq(loc[j + 3], 0, "empty scene localSpecular.a == 0");
        expectEq(Math.abs(refl[j]! - 0.1) < 1e-6, true, `empty scene reflection.r == 0.1 (got ${refl[j]})`);
        expectEq(Math.abs(refl[j + 1]! - 0.25) < 1e-6, true, `empty scene reflection.g == 0.25 (got ${refl[j + 1]})`);
        expectEq(Math.abs(refl[j + 2]! - 0.35) < 1e-6, true, `empty scene reflection.b == 0.35 (got ${refl[j + 2]})`);
        expectEq(Math.abs(refl[j + 3]! - 0.75) < 1e-6, true, `empty scene reflection.a == 0.75 (got ${refl[j + 3]})`);
        expectEq(Math.abs(dst[j]! - 0.3) < 1e-6, true, `empty scene dst.r == 0.3 (got ${dst[j]})`);
        expectEq(Math.abs(dst[j + 1]! - 0.65) < 1e-6, true, `empty scene dst.g == 0.65 (got ${dst[j + 1]})`);
        expectEq(Math.abs(dst[j + 2]! - 0.95) < 1e-6, true, `empty scene dst.b == 0.95 (got ${dst[j + 2]})`);
        expectEq(Math.abs(dst[j + 3]! - 1.0) < 1e-6, true, `empty scene dst.a == 1.0 (got ${dst[j + 3]})`);
    }
});
