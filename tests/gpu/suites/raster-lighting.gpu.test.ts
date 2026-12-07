/**
 * Raster deferred lighting + cascaded shadow map (web-only passes, packages/render-passes/src/RasterLighting).
 * Scene: a ground quad (y = 0) under a floating occluder quad, one directional light, optional constant sky.
 *  1. DeferredLighting (scene-material BRDF, ray-traced visibility, no sky) equals MinimalPathTracer
 *     maxBounces = 0 (one directional light => its direct term is deterministic) to fp32 precision.
 *  2. CascadedShadowMap visibility agrees with ray-traced visibility except along the penumbra.
 *  3. Constant sky: the SH9 diffuse irradiance gives albedo * L exactly on an unoccluded plane (Material model, whose
 *     env diffuse is the material's diffuse reflection albedo; LambertGGX layers it under the specular, see 7).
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

function makeScene(device: Device, sky: number[] | null, groundRoughness = 0.5, withBlocker = true, ground = { baseColor: [0.8, 0.8, 0.8], metallic: 0 }): Scene {
    const scene = new Scene(
        device,
        [
            { ...quad(0, 0, 0, 2), materialID: 0 },
            ...(withBlocker ? [{ ...quad(0.2, 0.6, 0.1, 0.4), materialID: 1 }] : []),
        ],
        [
            { basic: { baseColor: new float4(ground.baseColor[0]!, ground.baseColor[1]!, ground.baseColor[2]!, 1), specular: new float4(0, groundRoughness, ground.metallic, 0) } },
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

function addSkyVisibility(graph: RenderGraph, device: Device, lightingProps: Record<string, unknown>): void {
    graph.addPass(createPass(device, "SkyVisibility", {
        brdf: lightingProps["brdf"] ?? "Material",
        analyticLights: lightingProps["analyticLights"] ?? true,
    }), "Sky");
    graph.addEdge("GBuffer.vbuffer", "Sky.vbuffer");
    graph.addEdge("GBuffer.viewW", "Sky.viewW");
    graph.addEdge("Sky.skyIndirect", "Lighting.skyIndirect");
}

async function renderLighting(device: Device, scene: Scene, lightingProps: Record<string, unknown>, outputs: string[], withRef = false, withPosW = false, withSky = false, gbufferOutputs: string[] = []) {
    const graph = new RenderGraph(device, "RasterLightingTest");
    graph.onResize(size, size);
    graph.addPass(createPass(device, "GBufferRaster", { samplePattern: "Center" }), "GBuffer");
    graph.addPass(createPass(device, "CascadedShadowMap", { cascadeCount: 2, mapSize: 1024 }), "CSM");
    graph.addPass(createPass(device, "DeferredLighting", lightingProps), "Lighting");
    if (lightingProps["envLighting"] !== false) addSkyVisibility(graph, device, lightingProps);
    graph.addEdge("GBuffer.vbuffer", "Lighting.vbuffer");
    graph.addEdge("GBuffer.viewW", "Lighting.viewW");
    graph.addEdge("CSM.shadowMap", "Lighting.shadowMap");
    graph.addEdge("CSM.cascadeData", "Lighting.cascadeData");
    if (withRef) {
        graph.addPass(createPass(device, "MinimalPathTracer", { maxBounces: 0 }), "Ref");
        graph.addEdge("GBuffer.vbuffer", "Ref.vbuffer");
        graph.addEdge("GBuffer.viewW", "Ref.viewW");
        graph.markOutput("Ref.color");
    }
    for (const o of outputs) graph.markOutput(`Lighting.${o}`);
    graph.markOutput("GBuffer.mask");
    if (withSky) graph.markOutput("Sky.skyIndirect");
    if (withPosW) graph.markOutput("GBuffer.posW");
    for (const o of gbufferOutputs) graph.markOutput(`GBuffer.${o}`);
    graph.setScene(scene);
    await graph.init();
    const ctx = device.renderContext;
    graph.execute(ctx);
    const read = async (name: string) => new Float32Array((await ctx.readTextureSubresource(graph.getOutput(name)!)).buffer);
    const out: Record<string, Float32Array> = {};
    for (const o of outputs) out[o] = await read(`Lighting.${o}`);
    out["mask"] = await read("GBuffer.mask");
    if (withRef) out["ref"] = await read("Ref.color");
    if (withSky) out["sky"] = await read("Sky.skyIndirect");
    if (withPosW) out["posW"] = await read("GBuffer.posW");
    for (const o of gbufferOutputs) out[o] = await read(`GBuffer.${o}`);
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

// A211 (P0-4 phase 3): the raster production model (LambertGGX) takes its direct light from the material BSDF
// (StandardMaterialInstance.evalComponents), so one directional light's direct term matches MinimalPathTracer pixel for
// pixel on metals and dielectrics alike (phase 2 logged the dielectrics: Schlick direct Fresnel vs Cycles' real Fresnel).
gpuTest("DeferredLighting.lambertGgxMatchesPathTracerBsdf", async ({ device }) => {
    const cases = [
        { label: "dielectric r0.5", roughness: 0.5, strict: true, ground: { baseColor: [0.8, 0.8, 0.8], metallic: 0 } },
        { label: "dielectric r0.9", roughness: 0.9, strict: true, ground: { baseColor: [0.2, 0.5, 0.8], metallic: 0 } },
        { label: "metal r0.3", roughness: 0.3, strict: true, ground: { baseColor: [0.9, 0.6, 0.3], metallic: 1 } },
        { label: "metal r1.0", roughness: 1.0, strict: true, ground: { baseColor: [0.95, 0.95, 0.95], metallic: 1 } },
    ];
    for (const c of cases) {
        const scene = makeScene(device, null, c.roughness, true, c.ground);
        const r = await renderLighting(device, scene, { brdf: "LambertGGX", shadowMode: "RayTraced", envLighting: false }, ["color"], true, true);
        let maxRel = 0, n = 0;
        for (let i = 0; i < size * size; i++) {
            // The occluder quad (material 1) is a dielectric: compare the ground only, where the case's material is.
            if (r["mask"]![i] !== 1 || Math.abs(r["posW"]![i * 4 + 1]!) > 1e-3) continue;
            n++;
            for (let k = 0; k < 3; k++) {
                const ref = r["ref"]![i * 4 + k]!;
                maxRel = Math.max(maxRel, Math.abs(r["color"]![i * 4 + k]! - ref) / Math.max(ref, 1e-2));
            }
        }
        console.error(`# lambertggx-vs-pt ${c.label}: px=${n} maxRel=${maxRel.toExponential(2)}`);
        expectEq(n > 1000, true, `${c.label}: geometry pixels ${n}`);
        if (c.strict) expectEq(maxRel < 1e-3, true, `${c.label}: LambertGGX direct vs path-tracer BSDF max rel ${maxRel}`);
        scene.destroy();
    }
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
    const scene = makeScene(device, sky, 0.5, false);
    const r = await renderLighting(device, scene, { brdf: "Material", analyticLights: false, envBackground: true }, ["diffuse", "color"], false, false, false, ["diffuseOpacity"]);
    // Ground pixels: diffuse = the material's diffuse reflection albedo * L for an unobstructed constant sky. The albedo
    // is the BSDF's (A211: base colour under the dielectric specular layer, 0.8 (1 - E)), as GBuffer.diffuseOpacity reports.
    let n = 0, maxRel = 0;
    for (let i = 0; i < size * size; i++) {
        if (r["mask"]![i] !== 1) continue;
        const d = r["diffuse"]!;
        n++;
        for (let c = 0; c < 3; c++) maxRel = Math.max(maxRel, Math.abs(d[i * 4 + c]! / (r["diffuseOpacity"]![i * 4 + c]! * sky[c]!) - 1));
    }
    // Background pixel (top-left corner looks at the sky) = sky radiance.
    const bg = r["color"]!;
    console.error(`# sky: ground px=${n} maxRel=${maxRel.toExponential(2)} bg=${bg[0]!.toFixed(4)},${bg[1]!.toFixed(4)},${bg[2]!.toFixed(4)}`);
    expectEq(n > 1000, true, `ground pixels ${n}`);
    expectEq(maxRel < 2e-3, true, `constant-sky irradiance rel error ${maxRel}`);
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
    let ground: Record<string, Float32Array> | undefined;
    for (const mode of ["ShadowMap", "None", "RayTraced"]) {
        for (const eo of ["Auto", "On", "Off"]) {
            const measure = mode === "ShadowMap" && eo === "Auto";
            const r = await renderLighting(device, scene, { ...base, shadowMode: mode, envSpecularOcclusion: eo }, ["specular"], false, measure, measure);
            spec[`${mode}/${eo}`] = r["specular"]!;
            if (measure) ground = r;
        }
    }
    // Auto == On in every mode, and (no analytic lights) the env specular does not depend on the shadow mode.
    for (const mode of ["ShadowMap", "None", "RayTraced"]) {
        expectEq(bitwiseDiff(spec[`${mode}/Auto`]!, spec[`${mode}/On`]!), 0, `${mode}: Auto == On (bitwise)`);
        expectEq(bitwiseDiff(spec[`${mode}/Off`]!, spec["RayTraced/Off"]!), 0, `${mode}: Off independent of shadow mode`);
        expectEq(bitwiseDiff(spec[`${mode}/Auto`]!, spec["RayTraced/Auto"]!), 0, `${mode}: Auto independent of shadow mode`);
    }
    expectBroadLobeOcclusion(ground!, spec["ShadowMap/Off"]!, 0.5, "Auto");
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
    const on = await renderLighting(device, scene, { ...common, envSpecularOcclusion: "On" }, requested);
    const off = await renderLighting(device, scene, { ...common, envSpecularOcclusion: "Off" }, requested);
    const limited = await renderLighting(device, scene, {
        ...common, envSpecularOcclusion: "On", envSpecularOcclusionMaxRoughness: 0,
    }, requested);
    expectEq(bitwiseDiff(on["specular"]!, off["specular"]!) > 0, true);
    expectEq(bitwiseDiff(limited["specular"]!, off["specular"]!), 0);
});

function expectBroadLobeOcclusion(
    on: Record<string, Float32Array>, off: Float32Array, roughness: number, tag: string,
): void {
    const { specular, sky, posW, mask } = on;
    let ground = 0, attenuated = 0, maxError = 0;
    for (let i = 0; i < size * size; i++) {
        const offset = i * 4;
        if (mask![i] !== 1 || Math.abs(posW![offset + 1]!) > 1e-4) continue;
        ground++;
        const noV = 2.2 / Math.hypot(0.8 - posW![offset]!, 2.2, 2.4 - posW![offset + 2]!);
        const visibility = sky![offset + 3]!;
        const factor = Math.min(1, Math.max(0, (noV + visibility) ** (2 ** (-16 * roughness * roughness - 1)) - 1 + visibility));
        if (visibility < 0.95 && factor < 1 && specular![offset + 1]! > 0 && specular![offset + 1]! < off[offset + 1]!) attenuated++;
        for (let c = 0; c < 3; c++) {
            maxError = Math.max(maxError, Math.abs(specular![offset + c]! - off[offset + c]! * factor));
        }
    }
    expectEq(ground > 1000 && attenuated > 200, true, `${tag}: ground ${ground}, partially attenuated ${attenuated}`);
    expectEq(maxError < 1e-4, true, `${tag}: specular agrees with the CPU broad-lobe reference (max error ${maxError})`);
}

gpuTest("DeferredLighting.envSpecOcclusionDarkensRoughWalls", async ({ device }) => {
    for (const roughness of [0.9, 1.0]) {
        const scene = makeScene(device, [0.4, 0.5, 0.6], roughness);
        for (const mode of ["ShadowMap", "None", "RayTraced"]) {
            const common = { brdf: "LambertGGX", analyticLights: false, shadowMode: mode };
            const on = await renderLighting(device, scene, { ...common, envSpecularOcclusion: "Auto" }, ["specular"], false, true, true);
            const off = await renderLighting(device, scene, { ...common, envSpecularOcclusion: "Off" }, ["specular"]);
            expectBroadLobeOcclusion(on, off["specular"]!, roughness, `roughness ${roughness}, ${mode}`);
        }
    }
});

async function renderPrefilteredLighting(
    device: Device,
    scene: Scene,
    lightingProps: Record<string, unknown>,
    outputs: string[],
    withPosW = false,
    withSky = false,
) {
    const graph = new RenderGraph(device, "RasterPrefilteredLightingTest");
    graph.onResize(size, size);
    graph.addPass(createPass(device, "GBufferRaster", { samplePattern: "Center" }), "GBuffer");
    graph.addPass(createPass(device, "CascadedShadowMap", { cascadeCount: 2, mapSize: 1024 }), "CSM");
    graph.addPass(
        createPass(device, "EnvPrefilterPass", { resolution: 64, mipLevels: 6, sampleCount: 128, updatePolicy: "OnChange" }),
        "Env",
    );
    graph.addPass(createPass(device, "DeferredLighting", lightingProps), "Lighting");
    if (lightingProps["envLighting"] !== false) addSkyVisibility(graph, device, lightingProps);
    graph.addEdge("GBuffer.vbuffer", "Lighting.vbuffer");
    graph.addEdge("GBuffer.viewW", "Lighting.viewW");
    graph.addEdge("CSM.shadowMap", "Lighting.shadowMap");
    graph.addEdge("CSM.cascadeData", "Lighting.cascadeData");
    graph.addEdge("Env.envPrefiltered", "Lighting.envPrefiltered");
    graph.addEdge("Env.envIrradianceSH", "Lighting.envIrradianceSH");
    for (const o of outputs) graph.markOutput(`Lighting.${o}`);
    graph.markOutput("GBuffer.mask");
    if (withSky) graph.markOutput("Sky.skyIndirect");
    if (withPosW) graph.markOutput("GBuffer.posW");
    graph.setScene(scene);
    await graph.init();
    const ctx = device.renderContext;
    graph.execute(ctx);
    const read = async (name: string) => new Float32Array((await ctx.readTextureSubresource(graph.getOutput(name)!)).buffer);
    const out: Record<string, Float32Array> = {};
    for (const o of outputs) out[o] = await read(`Lighting.${o}`);
    out["mask"] = await read("GBuffer.mask");
    if (withSky) out["sky"] = await read("Sky.skyIndirect");
    if (withPosW) out["posW"] = await read("GBuffer.posW");
    return out;
}

gpuTest("DeferredLighting.envSpecOcclusionAutoWithPrefilteredEnv", async ({ device }) => {
    // (a) Active prefiltered environment (EnvPrefilterPass -> DeferredLighting): Auto == On bitwise, Off != On,
    // independent of shadow mode, and matching the broad-lobe attenuation reference.
    const activeScene = makeScene(device, [0.4, 0.5, 0.6]);
    const base = { brdf: "LambertGGX", analyticLights: false };
    const spec: Record<string, Float32Array> = {};
    let ground: Record<string, Float32Array> | undefined;
    for (const mode of ["ShadowMap", "None", "RayTraced"]) {
        for (const eo of ["Auto", "On", "Off"]) {
            const measure = mode === "ShadowMap" && eo === "Auto";
            const r = await renderPrefilteredLighting(
                device,
                activeScene,
                { ...base, shadowMode: mode, envSpecularOcclusion: eo },
                ["specular"],
                measure,
                measure,
            );
            spec[`${mode}/${eo}`] = r["specular"]!;
            if (measure) ground = r;
        }
    }
    for (const mode of ["ShadowMap", "None", "RayTraced"]) {
        expectEq(bitwiseDiff(spec[`${mode}/Auto`]!, spec[`${mode}/On`]!), 0, `prefiltered ${mode}: Auto == On (bitwise)`);
        expectEq(bitwiseDiff(spec[`${mode}/Off`]!, spec[`${mode}/On`]!) > 0, true, `prefiltered ${mode}: Off != On`);
        expectEq(bitwiseDiff(spec[`${mode}/Off`]!, spec["RayTraced/Off"]!), 0, `prefiltered ${mode}: Off independent of shadow mode`);
        expectEq(bitwiseDiff(spec[`${mode}/Auto`]!, spec["RayTraced/Auto"]!), 0, `prefiltered ${mode}: Auto independent of shadow mode`);
    }
    expectBroadLobeOcclusion(ground!, spec["ShadowMap/Off"]!, 0.5, "Prefiltered Auto");

    // (b) Inactive prefiltered environment (no scene EnvMap or zero-intensity EnvMap -> prefilterInfo.active === false):
    // Auto == Off and On == Off bitwise across color and specular in every shadow mode (analogue of WithoutEnvMapIsNoOp).
    const inactiveScenes: Array<[string, Scene]> = [
        ["no env map", makeScene(device, null)],
        [
            "zero-intensity env map",
            (() => {
                const s = makeScene(device, [0.4, 0.5, 0.6]);
                s.getEnvMap()!.intensity = 0;
                return s;
            })(),
        ],
    ];
    for (const [label, inactiveScene] of inactiveScenes) {
        for (const mode of ["ShadowMap", "None", "RayTraced"]) {
            const ref = await renderPrefilteredLighting(
                device,
                inactiveScene,
                { brdf: "LambertGGX", shadowMode: mode, envSpecularOcclusion: "Off" },
                ["color", "specular"],
            );
            for (const eo of ["Auto", "On"]) {
                const r = await renderPrefilteredLighting(
                    device,
                    inactiveScene,
                    { brdf: "LambertGGX", shadowMode: mode, envSpecularOcclusion: eo },
                    ["color", "specular"],
                );
                expectEq(
                    bitwiseDiff(r["color"]!, ref["color"]!) + bitwiseDiff(r["specular"]!, ref["specular"]!),
                    0,
                    `prefiltered inactive (${label}), ${mode}: ${eo} == Off (bitwise)`,
                );
            }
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
    addSkyVisibility(graph, device, props);
    graph.addEdge("GBuffer.vbuffer", "Lighting.vbuffer");
    graph.addEdge("GBuffer.viewW", "Lighting.viewW");
    graph.addEdge("CSM.shadowMap", "Lighting.shadowMap");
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
    // must return the sky radiance exactly: Principled's lobes are energy-preserving and layered (BsdfEnergyLut.slangh).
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

gpuTest("DeferredLighting.shadowMapSpotlightHonorsOcclusionAndKhrSpecular", async ({ device }) => {
    // A378 / A245 pin: in ShadowMap mode without a directional light, spotlights are ray-traced (RT_LIGHT_VISIBILITY,
    // P9) and KHR_materials_specular attenuates dielectric F0 on the spotlight lobe (516010c6). Reverting either
    // breaks direct Cycles parity (NEMO 9033206).
    const makeScene = (specularFactor: number | undefined) => {
        const groundMat = specularFactor !== undefined
            ? {
                basic: { baseColor: new float4(0.5, 0.5, 0.5, 1), specular: new float4(0, 0.2, 0, 0), ioR: 1.5 },
                extension: { specular: { factor: specularFactor, color: [1, 1, 1] as [number, number, number] } },
            }
            : { basic: { baseColor: new float4(0.5, 0.5, 0.5, 1), specular: new float4(0, 0.2, 0, 0), ioR: 1.5 } };
        const scene = new Scene(
            device,
            [
                { ...quad(0, 0, 0, 2), materialID: 0 },
                { ...quad(0.15, 0.55, 0.1, 0.35), materialID: 1 },
            ],
            [
                groundMat,
                { basic: { baseColor: new float4(0.7, 0.3, 0.2, 1), specular: new float4(0, 0.4, 0, 0) } },
            ],
            [{
                type: LightType.Point,
                posW: new float3(0.2, 1.5, 0.15),
                dirW: new float3(0, -1, 0),
                intensity: new float3(10, 10, 10),
                openingAngle: Math.PI / 3,
                penumbraAngle: Math.PI / 12,
            }] as never,
        );
        scene.camera.setPosition(new float3(0.2, 1.8, 2.2));
        scene.camera.setTarget(new float3(0.0, 0.0, 0.0));
        scene.camera.setAspectRatio(1.0);
        return scene;
    };

    const sceneKhr = makeScene(0.25);
    const sm = await renderLighting(device, sceneKhr, { brdf: "LambertGGX", shadowMode: "ShadowMap", envLighting: false }, ["color", "diffuse", "specular"], false, true);
    const rt = await renderLighting(device, sceneKhr, { brdf: "LambertGGX", shadowMode: "RayTraced", envLighting: false }, ["color", "diffuse", "specular"]);
    const unshadowed = await renderLighting(device, sceneKhr, { brdf: "LambertGGX", shadowMode: "None", envLighting: false }, ["color", "diffuse", "specular"]);
    const smDefaultSpec = await renderLighting(device, makeScene(undefined), { brdf: "LambertGGX", shadowMode: "ShadowMap", envLighting: false }, ["color", "diffuse", "specular"], false, true);

    let ground = 0, shadowed = 0, unshadowedLitOnShadowed = 0, openCount = 0;
    let openSpecKhr = 0, openSpecDefault = 0;
    for (let i = 0; i < size * size; i++) {
        if (sm["mask"]![i] !== 1 || Math.abs(sm["posW"]![i * 4 + 1]!) > 1e-4) continue;
        ground++;
        const diffSm = sm["diffuse"]![i * 4 + 1]!;
        const specSm = sm["specular"]![i * 4 + 1]!;
        const diffNone = unshadowed["diffuse"]![i * 4 + 1]!;
        if (diffSm === 0 && specSm === 0 && diffNone > 1e-3) {
            shadowed++;
            unshadowedLitOnShadowed++;
        } else if (diffSm > 1e-3) {
            openCount++;
            openSpecKhr += specSm;
            openSpecDefault += smDefaultSpec["specular"]![i * 4 + 1]!;
        }
    }
    const specRatio = openSpecDefault > 0 ? openSpecKhr / openSpecDefault : 0;
    console.error(`# a378-spot-pin: ground=${ground} shadowed=${shadowed} open=${openCount} specRatio=${specRatio.toFixed(4)} smVsRt=${bitwiseDiff(sm["color"]!, rt["color"]!)}`);
    expectEq(bitwiseDiff(sm["color"]!, rt["color"]!), 0, "ShadowMap spotlight equals RayTraced bitwise");
    expectEq(shadowed > 200 && unshadowedLitOnShadowed === shadowed, true, `occluder shadows spotlight (${shadowed} px blocked in ShadowMap, lit in None)`);
    expectEq(openCount > 500 && specRatio > 0.15 && specRatio < 0.45, true, `KHR_materials_specular factor 0.25 attenuates spotlight specular (ratio ${specRatio.toFixed(4)})`);
});
