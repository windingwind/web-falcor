/**
 * Raster deferred lighting + cascaded shadow map (web-only passes, packages/render-passes/src/RasterLighting).
 * Scene: a ground quad (y = 0) under a floating occluder quad, one directional light, optional constant sky.
 *  1. DeferredLighting (scene-material BRDF, ray-traced visibility, no sky) equals MinimalPathTracer
 *     maxBounces = 0 (one directional light => its direct term is deterministic) to fp32 precision.
 *  2. CascadedShadowMap visibility agrees with ray-traced visibility except along the penumbra.
 *  3. Constant sky: the SH9 diffuse irradiance gives albedo * L exactly on an unoccluded plane (Material model, whose
 *     env diffuse is the plain albedo; LambertGGX layers it under the specular, see 7).
 *  4. Env specular occlusion: Auto is on in every shadow mode when the scene has an env map; the occluded ground
 *     pixels match a CPU mirror-ray / occluder-quad intersection.
 *  5. Without an env map, envSpecularOcclusion changes nothing (bitwise, every shadow mode).
 *  6. Rough walls (ground roughness 0.9 and 1.0, default occlusion properties): the mirror-blocked ground pixels are
 *     darkened and the open ones are unchanged. #44's test (4.) uses roughness 0.5 only, below the 0.6 cutoff that
 *     let rough walls leak the sky on stack/6-rc2 (env_spec_gate GHOST2), so it missed that leak.
 *  7. White furnace (LambertGGX = the production model): white dielectrics and white metals under a constant sky, no
 *     lights, reflect exactly the sky radiance at every roughness and view angle, as Cycles' Principled BSDF does
 *     (multiscatter GGX + the specular layered over the diffuse). Fails before render-fix P1: diffuse + Karis env
 *     specular gave about 1.04-1.1 for the dielectrics and about 0.45 for the roughness-1 metal.
 */

import {
    EnvMap,
    LightType,
    RenderGraph,
    Scene,
    createPass,
    float2,
    float3,
    float4,
    generateTangents,
    type Device,
    type StaticVertex,
} from "@web-falcor/falcor";
import "@web-falcor/render-passes";
import { gpuTest, expectEq } from "../harness/registry.js";

const size = 128;

function quad(cx: number, y: number, cz: number, half: number): { vertices: StaticVertex[]; indices: Uint32Array } {
    const n = new float3(0, 1, 0);
    const t0 = new float4(0, 0, 0, 0);
    const vertices: StaticVertex[] = [
        { position: new float3(cx - half, y, cz - half), normal: n, tangent: t0, texCrd: new float2(0, 0) },
        { position: new float3(cx + half, y, cz - half), normal: n, tangent: t0, texCrd: new float2(1, 0) },
        { position: new float3(cx - half, y, cz + half), normal: n, tangent: t0, texCrd: new float2(0, 1) },
        { position: new float3(cx + half, y, cz + half), normal: n, tangent: t0, texCrd: new float2(1, 1) },
    ];
    const indices = new Uint32Array([2, 1, 0, 1, 2, 3]);
    generateTangents(vertices, indices);
    return { vertices, indices };
}

/** Ground strip y = 0, x in [cx - hx, cx + hx], z in [-hz, hz], facing +y. */
function strip(cx: number, hx: number, hz: number): { vertices: StaticVertex[]; indices: Uint32Array } {
    const n = new float3(0, 1, 0);
    const t0 = new float4(0, 0, 0, 0);
    const vertices: StaticVertex[] = [
        { position: new float3(cx - hx, 0, -hz), normal: n, tangent: t0, texCrd: new float2(0, 0) },
        { position: new float3(cx + hx, 0, -hz), normal: n, tangent: t0, texCrd: new float2(1, 0) },
        { position: new float3(cx - hx, 0, hz), normal: n, tangent: t0, texCrd: new float2(0, 1) },
        { position: new float3(cx + hx, 0, hz), normal: n, tangent: t0, texCrd: new float2(1, 1) },
    ];
    const indices = new Uint32Array([2, 1, 0, 1, 2, 3]);
    generateTangents(vertices, indices);
    return { vertices, indices };
}

function makeScene(device: Device, sky: number[] | null, groundRoughness = 0.5, occluder = true): Scene {
    const scene = new Scene(
        device,
        [
            { ...quad(0, 0, 0, 2), materialID: 0 },
            ...(occluder ? [{ ...quad(0.2, 0.6, 0.1, 0.4), materialID: 1 }] : []),
        ],
        [
            { basic: { baseColor: new float4(0.8, 0.8, 0.8, 1), specular: new float4(0, groundRoughness, 0, 0) } },
            { basic: { baseColor: new float4(0.7, 0.3, 0.2, 1), specular: new float4(0, 0.3, 0, 0) } },
        ],
        [{ type: LightType.Directional, dirW: new float3(0.3, -1, 0.2), intensity: new float3(3, 3, 3) }],
    );
    if (sky) scene.setEnvMap(new EnvMap(device, { width: 1, height: 1, data: new Float32Array([sky[0]!, sky[1]!, sky[2]!, 1]) } as never));
    scene.camera.setPosition(new float3(0.8, 2.2, 2.4));
    scene.camera.setTarget(new float3(0, 0, 0));
    scene.camera.setAspectRatio(1.0);
    return scene;
}

async function renderLighting(device: Device, scene: Scene, lightingProps: Record<string, unknown>, outputs: string[], withRef = false, withPosW = false, withSky = false) {
    const graph = new RenderGraph(device, "RasterLightingTest");
    graph.onResize(size, size);
    graph.addPass(createPass(device, "GBufferRaster", { samplePattern: "Center" }), "GBuffer");
    graph.addPass(createPass(device, "CascadedShadowMap", { cascadeCount: 2, mapSize: 1024 }), "CSM");
    graph.addPass(createPass(device, "DeferredLighting", lightingProps), "Lighting");
    graph.addEdge("GBuffer.vbuffer", "Lighting.vbuffer");
    graph.addEdge("GBuffer.viewW", "Lighting.viewW");
    graph.addEdge("CSM.shadowMap", "Lighting.shadowMap");
    graph.addEdge("CSM.cascadeData", "Lighting.cascadeData");
    if (withSky) {
        graph.addPass(createPass(device, "SkyVisibility", { brdf: "LambertGGX", analyticLights: Boolean(lightingProps["analyticLights"] ?? true) }), "SkyVis");
        graph.addEdge("GBuffer.vbuffer", "SkyVis.vbuffer");
        graph.addEdge("GBuffer.viewW", "SkyVis.viewW");
        graph.addEdge("SkyVis.skyIndirect", "Lighting.skyIndirect");
    }
    if (withRef) {
        graph.addPass(createPass(device, "MinimalPathTracer", { maxBounces: 0 }), "Ref");
        graph.addEdge("GBuffer.vbuffer", "Ref.vbuffer");
        graph.addEdge("GBuffer.viewW", "Ref.viewW");
        graph.markOutput("Ref.color");
    }
    for (const o of outputs) graph.markOutput(`Lighting.${o}`);
    graph.markOutput("GBuffer.mask");
    if (withPosW) graph.markOutput("GBuffer.posW");
    graph.setScene(scene);
    await graph.init();
    const ctx = device.renderContext;
    graph.execute(ctx);
    const read = async (name: string) => new Float32Array((await ctx.readTextureSubresource(graph.getOutput(name)!)).buffer);
    const out: Record<string, Float32Array> = {};
    for (const o of outputs) out[o] = await read(`Lighting.${o}`);
    out["mask"] = await read("GBuffer.mask");
    if (withRef) out["ref"] = await read("Ref.color");
    if (withPosW) out["posW"] = await read("GBuffer.posW");
    return out;
}

gpuTest("DeferredLighting.rayTracedMatchesMinimalPathTracerDirect", async ({ device }) => {
    const scene = makeScene(device, null);
    const r = await renderLighting(device, scene, { brdf: "Material", shadowMode: "RayTraced", envLighting: false }, ["color", "visibility"], true);
    let maxDiff = 0, lit = 0, shadowed = 0;
    for (let i = 0; i < size * size; i++) {
        for (let c = 0; c < 3; c++) maxDiff = Math.max(maxDiff, Math.abs(r["color"]![i * 4 + c]! - r["ref"]![i * 4 + c]!));
        if (r["mask"]![i] === 1) (r["visibility"]![i]! > 0.5 ? lit++ : shadowed++);
    }
    console.error(`# rt-vs-mpt: maxAbs=${maxDiff.toExponential(2)} lit=${lit} shadowed=${shadowed}`);
    expectEq(lit > 1000 && shadowed > 200, true, `scene has lit and shadowed pixels (${lit}/${shadowed})`);
    expectEq(maxDiff < 1e-4, true, `DeferredLighting(RT) vs MinimalPathTracer max abs ${maxDiff}`);
});

gpuTest("CascadedShadowMap.visibilityMatchesRayTraced", async ({ device }) => {
    const scene = makeScene(device, null);
    const sm = await renderLighting(device, scene, { brdf: "Material", shadowMode: "ShadowMap", envLighting: false, pcfRadius: 0 }, ["visibility", "color"]);
    const rt = await renderLighting(device, scene, { brdf: "Material", shadowMode: "RayTraced", envLighting: false }, ["visibility", "color"]);
    let hits = 0, mismatch = 0, shadowed = 0;
    for (let i = 0; i < size * size; i++) {
        if (sm["mask"]![i] !== 1) continue;
        hits++;
        if (rt["visibility"]![i]! < 0.5) shadowed++;
        if (Math.abs(sm["visibility"]![i]! - rt["visibility"]![i]!) > 0.5) mismatch++;
    }
    console.error(`# csm-vs-rt: hits=${hits} shadowed=${shadowed} mismatch=${mismatch}`);
    expectEq(shadowed > 200, true, `occluder casts a shadow (${shadowed})`);
    expectEq(mismatch < hits * 0.01, true, `shadow-map vs ray-traced visibility mismatches ${mismatch}/${hits}`);
});

gpuTest("DeferredLighting.constantSkyIrradiance", async ({ device }) => {
    const sky = [0.4, 0.5, 0.6];
    // No occluder: since render-fix P3 the sky light is traced, so an occluder really shadows the ground (exact values
    // under it: sky-visibility.gpu.test.ts). On the open plane the cosine integral of a constant sky is exact.
    const scene = makeScene(device, sky, 0.5, false);
    const r = await renderLighting(device, scene, { brdf: "Material", analyticLights: false, envBackground: true }, ["diffuse", "color"]);
    // Ground pixels: diffuse = albedo (0.8) * L for a constant sky (SH9 is exact for constants).
    let n = 0, maxRel = 0;
    for (let i = 0; i < size * size; i++) {
        if (r["mask"]![i] !== 1) continue;
        const d = r["diffuse"]!;
        if (Math.abs(d[i * 4 + 1]! - 0.8 * sky[1]!) > 0.1) continue; // skip the occluder quad (green albedo 0.3)
        n++;
        for (let c = 0; c < 3; c++) maxRel = Math.max(maxRel, Math.abs(d[i * 4 + c]! / (0.8 * sky[c]!) - 1));
    }
    // Background pixel (top-left corner looks at the sky) = sky radiance.
    const bg = r["color"]!;
    console.error(`# sky: ground px=${n} maxRel=${maxRel.toExponential(2)} bg=${bg[0]!.toFixed(4)},${bg[1]!.toFixed(4)},${bg[2]!.toFixed(4)}`);
    expectEq(n > 1000, true, `ground pixels ${n}`);
    expectEq(maxRel < 2e-3, true, `SH irradiance rel error ${maxRel}`);
    expectEq(r["mask"]![0] === 0 && Math.abs(bg[0]! - sky[0]!) < 1e-5, true, "background = sky");
});

function bitwiseDiff(a: Float32Array, b: Float32Array): number {
    const ua = new Uint32Array(a.buffer, a.byteOffset, a.length), ub = new Uint32Array(b.buffer, b.byteOffset, b.length);
    let n = 0;
    for (let i = 0; i < ua.length; i++) if (ua[i] !== ub[i]) n++;
    return n;
}

gpuTest("DeferredLighting.envSpecOcclusionAutoInEveryShadowMode", async ({ device }) => {
    const scene = makeScene(device, [0.4, 0.5, 0.6]);
    const base = { brdf: "LambertGGX", analyticLights: false };
    const spec: Record<string, Float32Array> = {};
    let posW: Float32Array | null = null, mask: Float32Array | null = null;
    for (const mode of ["ShadowMap", "None", "RayTraced"]) {
        for (const eo of ["Auto", "On", "Off"]) {
            const r = await renderLighting(device, scene, { ...base, shadowMode: mode, envSpecularOcclusion: eo }, ["specular"], false, true);
            spec[`${mode}/${eo}`] = r["specular"]!;
            posW = r["posW"]!; mask = r["mask"]!;
        }
    }
    // Auto == On in every mode, and (no analytic lights) the env specular does not depend on the shadow mode.
    for (const mode of ["ShadowMap", "None", "RayTraced"]) {
        expectEq(bitwiseDiff(spec[`${mode}/Auto`]!, spec[`${mode}/On`]!), 0, `${mode}: Auto == On (bitwise)`);
        expectEq(bitwiseDiff(spec[`${mode}/Off`]!, spec["RayTraced/Off"]!), 0, `${mode}: Off independent of shadow mode`);
        expectEq(bitwiseDiff(spec[`${mode}/Auto`]!, spec["RayTraced/Auto"]!), 0, `${mode}: Auto independent of shadow mode`);
    }
    // render-fix P4 (B2 on): broad lobes (this ground, roughness 0.5) are occluded by Lagarde's term of the traced sky
    // visibility, not by the single mirror ray (exact values: sky-visibility.gpu.test.ts). Here: occlusion is real and
    // never raises the specular.
    const on = spec["ShadowMap/Auto"]!, off = spec["ShadowMap/Off"]!;
    let ground = 0, darkened = 0, raised = 0;
    for (let i = 0; i < size * size; i++) {
        if (mask![i] !== 1 || Math.abs(posW![i * 4 + 1]!) > 1e-4) continue;
        ground++;
        if (on[i * 4 + 1]! < off[i * 4 + 1]!) darkened++;
        for (let c = 0; c < 3; c++) if (on[i * 4 + c]! > off[i * 4 + c]!) raised++;
    }
    console.error(`# env-spec-occlusion: ground=${ground} darkened=${darkened} raised=${raised}`);
    expectEq(ground > 1000 && darkened > 200, true, `ground ${ground}, occluded ${darkened}`);
    expectEq(raised, 0, "occlusion never raises the specular term");
});

gpuTest("DeferredLighting.envSpecOcclusionWithoutEnvMapIsNoOp", async ({ device }) => {
    const scene = makeScene(device, null);
    for (const mode of ["ShadowMap", "None", "RayTraced"]) {
        const ref = await renderLighting(device, scene, { brdf: "LambertGGX", shadowMode: mode, envSpecularOcclusion: "Off" }, ["color", "specular"]);
        for (const eo of ["Auto", "On"]) {
            const r = await renderLighting(device, scene, { brdf: "LambertGGX", shadowMode: mode, envSpecularOcclusion: eo }, ["color", "specular"]);
            expectEq(bitwiseDiff(r["color"]!, ref["color"]!) + bitwiseDiff(r["specular"]!, ref["specular"]!), 0, `no env map, ${mode}: ${eo} == Off (bitwise)`);
        }
    }
});

gpuTest("DeferredLighting.roughSurfaceDoesNotUseASingleMirrorRay", async ({ device }) => {
    const scene = makeScene(device, [0.4, 0.5, 0.6]);
    const common = { brdf: "LambertGGX", analyticLights: false, shadowMode: "None" };
    const requested = ["specular"];
    const on = await renderLighting(device, scene, { ...common, envSpecularOcclusion: "On" }, requested, false, false, true);
    const off = await renderLighting(device, scene, { ...common, envSpecularOcclusion: "Off" }, requested, false, false, true);
    const limited = await renderLighting(device, scene, {
        ...common, envSpecularOcclusion: "On", envSpecularOcclusionMaxRoughness: 0,
    }, requested, false, false, true);
    expectEq(bitwiseDiff(on["specular"]!, off["specular"]!) > 0, true);
    // render-fix P4: with sky visibility (env map + geometry) the occlusion is B2's roughness blend; the legacy mirror-ray
    // properties (envSpecularOcclusionMaxRoughness / Fade) no longer apply, so the limited render is occluded as well.
    expectEq(bitwiseDiff(limited["specular"]!, on["specular"]!), 0);
});

/** CPU mirror-ray test on the ground plane (y = 0, N = +y): blocked iff the ray crosses the occluder quad
    (y = 0.6, x in [-0.2, 0.6], z in [-0.3, 0.5]); edge = distance of the hit to the quad border. */
function groundMirrorBlocked(p: number[]): { blocked: boolean; edge: number } {
    const eye = [0.8, 2.2, 2.4];
    const v = [eye[0]! - p[0]!, eye[1]! - p[1]!, eye[2]! - p[2]!];
    const l = Math.hypot(v[0]!, v[1]!, v[2]!);
    const rd = [-v[0]! / l, v[1]! / l, -v[2]! / l];
    const t = 0.6 / rd[1]!;
    const hx = p[0]! + t * rd[0]!, hz = p[2]! + t * rd[2]!;
    const edge = Math.min(Math.abs(hx + 0.2), Math.abs(hx - 0.6), Math.abs(hz + 0.3), Math.abs(hz - 0.5));
    return { blocked: hx > -0.2 && hx < 0.6 && hz > -0.3 && hz < 0.5, edge };
}

gpuTest("DeferredLighting.envSpecOcclusionDarkensRoughWalls", async ({ device }) => {
    // Default occlusion properties (no envSpecularOcclusionMaxRoughness / envSpecularOcclusionFade given): a blocked
    // mirror ray must darken the env specular on rough surfaces too. Fails on stack/6-rc2 (default max roughness 0.6:
    // weight 0 at roughness >= 0.6, so the blocked pixels keep the full sky reflection).
    for (const roughness of [0.9, 1.0]) {
        const scene = makeScene(device, [0.4, 0.5, 0.6], roughness);
        for (const mode of ["ShadowMap", "None", "RayTraced"]) {
            const common = { brdf: "LambertGGX", analyticLights: false, shadowMode: mode };
            const on = await renderLighting(device, scene, { ...common, envSpecularOcclusion: "Auto" }, ["specular"], false, true);
            const off = await renderLighting(device, scene, { ...common, envSpecularOcclusion: "Off" }, ["specular"]);
            const s = on["specular"]!, o = off["specular"]!, posW = on["posW"]!, mask = on["mask"]!;
            let ground = 0, blocked = 0, darkened = 0, leaked = 0, openChanged = 0, raised = 0;
            for (let i = 0; i < size * size; i++) {
                if (mask[i] !== 1) continue;
                const p = [posW[i * 4]!, posW[i * 4 + 1]!, posW[i * 4 + 2]!];
                if (Math.abs(p[1]!) > 1e-4) continue;
                ground++;
                let raisedPx = false;
                for (let c = 0; c < 3; c++) if (s[i * 4 + c]! > o[i * 4 + c]!) raisedPx = true;
                if (raisedPx) raised++;
                const { blocked: cpuBlocked, edge } = groundMirrorBlocked(p);
                if (edge <= 0.01) continue;
                if (cpuBlocked) {
                    blocked++;
                    if (o[i * 4 + 1]! > 0 && s[i * 4 + 1]! < o[i * 4 + 1]!) darkened++;
                    else leaked++;
                }
            }
            const tag = `roughness ${roughness}, ${mode}`;
            console.error(`# env-spec-rough-wall: ${tag} ground=${ground} blocked=${blocked} darkened=${darkened} leaked=${leaked} openChanged=${openChanged} raised=${raised}`);
            expectEq(ground > 1000 && blocked > 200, true, `${tag}: ground ${ground}, mirror-blocked ${blocked}`);
            expectEq(leaked, 0, `${tag}: every mirror-blocked ground pixel is darkened by the default occlusion`);
            expectEq(raised, 0, `${tag}: occlusion never raises the specular term`);
        }
    }
});

gpuTest("CascadedShadowMap.cascadeDataBufferEdgeMatchesDictionaryBitExact", async ({ device }) => {
    const scene = makeScene(device, [0.3, 0.4, 0.5]);
    const props = { brdf: "LambertGGX", shadowMode: "ShadowMap", envLighting: true, pcfRadius: 1 };
    const legacy = await renderLighting(device, scene, props, ["color", "visibility"]);

    const graph = new RenderGraph(device, "CsmBufferEdgeTest");
    graph.onResize(size, size);
    graph.addPass(createPass(device, "GBufferRaster", { samplePattern: "Center" }), "GBuffer");
    graph.addPass(createPass(device, "CascadedShadowMap", { cascadeCount: 2, mapSize: 1024 }), "CSM");
    graph.addPass(createPass(device, "DeferredLighting", props), "Lighting");
    graph.addEdge("GBuffer.vbuffer", "Lighting.vbuffer");
    graph.addEdge("GBuffer.viewW", "Lighting.viewW");
    graph.addEdge("CSM.shadowMap", "Lighting.shadowMap");
    graph.addEdge("CSM.cascadeData", "Lighting.cascadeData");
    graph.addEdge("CSM.cascadeData", "Lighting.cascadeData");
    graph.markOutput("Lighting.color");
    graph.markOutput("Lighting.visibility");
    graph.setScene(scene);
    await graph.init();
    const ctx = device.renderContext;
    graph.execute(ctx);
    const bufColor = new Float32Array((await ctx.readTextureSubresource(graph.getOutput("Lighting.color")!)).buffer);
    const bufVis = new Float32Array((await ctx.readTextureSubresource(graph.getOutput("Lighting.visibility")!)).buffer);

    const diffColor = bitwiseDiff(legacy["color"]!, bufColor);
    const diffVis = bitwiseDiff(legacy["visibility"]!, bufVis);
    console.error(`# csm-buffer-edge: diffColor=${diffColor} diffVis=${diffVis}`);
    expectEq(diffColor, 0, `CSM cascadeData buffer edge must match legacy CB bit-exact (color diffs=${diffColor})`);
    expectEq(diffVis, 0, `CSM cascadeData buffer edge must match legacy CB bit-exact (visibility diffs=${diffVis})`);
});

gpuTest("DeferredLighting.whiteFurnaceConservesEnergy", async ({ device }) => {
    // Five ground strips (x in [-2.5, 2.5], one per material), constant sky, no lights, no occluder. Albedo-1 surfaces
    // must return the sky radiance exactly: Principled's lobes are energy-preserving and layered (PrincipledEnergy.slangh).
    const sky = [0.4, 0.5, 0.6];
    const cases = [
        { label: "dielectric r0.2", metallic: 0, roughness: 0.2 },
        { label: "dielectric r0.5", metallic: 0, roughness: 0.5 },
        { label: "dielectric r1.0", metallic: 0, roughness: 1.0 },
        { label: "metal r0.3", metallic: 1, roughness: 0.3 },
        { label: "metal r1.0", metallic: 1, roughness: 1.0 },
    ];
    const meshes = cases.map((_, k) => ({ ...strip(-2 + k, 0.5, 3), materialID: k }));
    const materials = cases.map((c) => ({ basic: { baseColor: new float4(1, 1, 1, 1), specular: new float4(0, c.roughness, c.metallic, 0) } }));
    const scene = new Scene(device, meshes, materials, []);
    scene.setEnvMap(new EnvMap(device, { width: 1, height: 1, data: new Float32Array([sky[0]!, sky[1]!, sky[2]!, 1]) } as never));
    scene.camera.setPosition(new float3(0, 4.5, 6));
    scene.camera.setTarget(new float3(0, 0, 0));
    scene.camera.setAspectRatio(1.0);
    const r = await renderLighting(device, scene, { brdf: "LambertGGX", analyticLights: false, envSpecularOcclusion: "Off" }, ["color"], false, true);
    const color = r["color"]!, posW = r["posW"]!, mask = r["mask"]!;
    for (let k = 0; k < cases.length; k++) {
        let n = 0, maxRel = 0;
        for (let i = 0; i < size * size; i++) {
            if (mask[i] !== 1) continue;
            const x = posW[i * 4]!;
            if (Math.abs(x - (-2 + k)) > 0.4) continue; // strip k, away from its edges
            n++;
            for (let c = 0; c < 3; c++) maxRel = Math.max(maxRel, Math.abs(color[i * 4 + c]! / sky[c]! - 1));
        }
        console.error(`# furnace: ${cases[k]!.label} px=${n} maxRel=${maxRel.toExponential(2)}`);
        expectEq(n > 200, true, `${cases[k]!.label}: strip pixels ${n}`);
        expectEq(maxRel < 2e-3, true, `${cases[k]!.label}: white furnace returns the sky (max rel error ${maxRel})`);
    }
});

gpuTest("DeferredLighting.shadowMapModeShadowsLightsTheMapDoesNotCover", async ({ device }) => {
    // render-fix P9 (DEV scenes 17/20: point and spot lights inside lamp housings shone through them): in ShadowMap mode
    // the lights the cascaded shadow map does not cover are ray traced. Scene: the ground + occluder quads, one point
    // light above the occluder and no directional light, so no light is covered by the map: ShadowMap mode must equal
    // RayTraced mode bitwise, and the occluder must cast a shadow. Fails before P9 (the point light was unshadowed).
    const scene = new Scene(
        device,
        [
            { ...quad(0, 0, 0, 2), materialID: 0 },
            { ...quad(0.2, 0.6, 0.1, 0.4), materialID: 1 },
        ],
        [
            { basic: { baseColor: new float4(0.8, 0.8, 0.8, 1), specular: new float4(0, 0.5, 0, 0) } },
            { basic: { baseColor: new float4(0.7, 0.3, 0.2, 1), specular: new float4(0, 0.3, 0, 0) } },
        ],
        [{ type: LightType.Point, posW: new float3(0.25, 1.4, 0.15), intensity: new float3(4, 4, 4) }] as never,
    );
    scene.camera.setPosition(new float3(0.8, 2.2, 2.4));
    scene.camera.setTarget(new float3(0, 0, 0));
    scene.camera.setAspectRatio(1.0);
    const sm = await renderLighting(device, scene, { brdf: "LambertGGX", shadowMode: "ShadowMap", envLighting: false }, ["color", "diffuse"], false, true);
    const rt = await renderLighting(device, scene, { brdf: "LambertGGX", shadowMode: "RayTraced", envLighting: false }, ["color", "diffuse"]);
    let ground = 0, dark = 0;
    for (let i = 0; i < size * size; i++) {
        if (sm["mask"]![i] !== 1 || Math.abs(sm["posW"]![i * 4 + 1]!) > 1e-4) continue;
        ground++;
        if (sm["diffuse"]![i * 4 + 1]! === 0) dark++;
    }
    console.error(`# p9-point-shadow: ground=${ground} shadowed=${dark} colorDiff=${bitwiseDiff(sm["color"]!, rt["color"]!)}`);
    expectEq(ground > 1000 && dark > 200, true, `the occluder shadows the point light on the ground (${dark} of ${ground})`);
    expectEq(bitwiseDiff(sm["color"]!, rt["color"]!), 0, "ShadowMap mode == RayTraced mode for a light the map does not cover (bitwise)");
});
