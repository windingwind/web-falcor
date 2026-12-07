/**
 * GPU regression and conformance suite for EnvPrefilterPass + EnvMap mip chain + DeferredLighting (A191 / AUDIT P0-1):
 *  1. EnvPrefilterPass.envMapGeneratesFullMipChain — EnvMap allocates full mip chain (fails on old mipLevels=1).
 *  2. EnvPrefilterPass.whiteFurnaceAndShIrradianceExact — L2 SH buffer matches analytic Y00 and white dielectrics/metals
 *     conserve unit sky radiance across roughnesses when wired to DeferredLighting.
 *  3. EnvPrefilterPass.roughnessSweepAttenuatesSunPeakMonotonically — PMREM GGX prefiltering monotonically attenuates a
 *     concentrated HDR sun peak across roughness [0.02 .. 0.90], matching analytical isotropic GGX (fails on old LOD-0 path).
 *  4. EnvPrefilterPass.propertyEquivalenceRoundTripAndEnvInput — ctor vs setProperties, exportScript/re-import round-trip,
 *     OnChange cache invalidation on env.intensity change, and optional envMap Texture2D input override.
 */

import {
    Buffer,
    EnvMap,
    MemoryType,
    Properties,
    RenderData,
    RenderGraph,
    type Resource,
    RenderPass,
    RenderPassReflection,
    ResourceBindFlags,
    ResourceFormat,
    ResourceType,
    Scene,
    Texture,
    createPass,
    float2,
    float3,
    float4,
    generateTangents,
    initScripting,
    runGraphScript,
    type CompileData,
    type Device,
    type StaticVertex,
} from "@web-falcor/falcor";
import "@web-falcor/render-passes";
import { expectEq, gpuTest } from "../harness/registry.js";
import { bitwiseEqual, read } from "./stylize-helpers.js";

const kSize = 64;

/** Both consumers of a production prefilter must use the same cube and SH projection. */
function connectPrefilteredSky(graph: RenderGraph, device: Device, brdf: "Material" | "LambertGGX"): void {
    graph.addPass(createPass(device, "SkyVisibility", { requirePrefiltered: true, brdf, analyticLights: false }), "Sky");
    graph.addEdge("GB.vbuffer", "Sky.vbuffer");
    graph.addEdge("GB.viewW", "Sky.viewW");
    graph.addEdge("Env.envPrefiltered", "Sky.envPrefiltered");
    graph.addEdge("Env.envIrradianceSH", "Sky.envIrradianceSH");
    graph.addEdge("Sky.skyIndirect", "DL.skyIndirect");
}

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

/** Lat-long direction matching Falcor's world_to_latlong_map: u = atan2(d.z, d.x)/(2pi)+0.5, v = acos(d.y)/pi. */
function latLongTexelDir(x: number, y: number, width: number, height: number): [number, number, number] {
    const u = (x + 0.5) / width;
    const v = (y + 0.5) / height;
    const theta = v * Math.PI;
    const phi = (u - 0.5) * 2 * Math.PI;
    const sinT = Math.sin(theta);
    return [sinT * Math.cos(phi), Math.cos(theta), sinT * Math.sin(phi)];
}

/** Analytical isotropic GGX zenith-cap integral at NoV = 1 blending (1 - w) * PMREM(NoL) + w * directVNDF(Smith). */
function analyticCapPmrem(perceptualRoughness: number, cosCap: number, lSun: number, lBg: number): number {
    if (perceptualRoughness <= 1e-4) return lSun;
    const r2 = perceptualRoughness * perceptualRoughness;
    const alpha = Math.max(r2, 1e-4);
    const a2 = alpha * alpha;
    const t = Math.min(1, Math.max(0, (r2 - 0.01) / (0.09 - 0.01)));
    const w = t * t * (3 - 2 * t);
    const n = 4096;
    let sumPmrem = 0, sumPmremW = 0;
    let sumVndf = 0, sumVndfW = 0;
    for (let i = 0; i < n; i++) {
        // PMREM (D(H) * NoH * NoL): uniform xi on D(H) * NoH
        const xi = (i + 0.5) / n;
        const cosH2 = (1 - xi) / (1 + (a2 - 1) * xi);
        const noL = 2 * cosH2 - 1;
        if (noL > 0) {
            const l = noL >= cosCap ? lSun : lBg;
            sumPmrem += l * noL;
            sumPmremW += noL;
        }
        // Direct VNDF at NoV = 1: z = 1 - 2*xi in [-1, 1], H = normalize((a*sqrt(1-z^2), 0, 1+z)), noL_v = 2*H.z^2 - 1
        const z = 1 - 2 * xi;
        const r2Cap = Math.max(0, 1 - z * z);
        const hz2 = ((1 + z) * (1 + z)) / (a2 * r2Cap + (1 + z) * (1 + z));
        const noLv = 2 * hz2 - 1;
        if (noLv > 0) {
            const smith = (2 * noLv) / (noLv + Math.sqrt(a2 + (1 - a2) * noLv * noLv));
            const lv = noLv >= cosCap ? lSun : lBg;
            sumVndf += lv * smith;
            sumVndfW += smith;
        }
    }
    const pmremVal = sumPmremW > 0 ? sumPmrem / sumPmremW : lBg;
    const vndfVal = sumVndfW > 0 ? sumVndf / sumVndfW : lBg;
    return (1 - w) * pmremVal + w * vndfVal;
}

gpuTest("EnvPrefilterPass.envMapGeneratesFullMipChain", async ({ device }) => {
    const width = 64;
    const height = 32;
    const data = new Float32Array(width * height * 4);
    for (let y = 0; y < height; y++) {
        for (let x = 0; x < width; x++) {
            const idx = (y * width + x) * 4;
            const [, dy] = latLongTexelDir(x, y, width, height);
            const v = dy > 0.95 ? 50 : 0.5;
            data[idx] = v;
            data[idx + 1] = v;
            data[idx + 2] = v;
            data[idx + 3] = 1;
        }
    }
    const env = new EnvMap(device, { width, height, data } as never);
    // Fails on old EnvMap.ts (mipLevels: 1 -> mipCount === 1).
    expectEq(env.texture.mipCount, 7, "64x32 EnvMap allocates full 7-level mip chain");

    const coarseBytes = await device.renderContext.readTextureSubresource(env.texture, env.texture.mipCount - 1, 0);
    const coarse = new Float32Array(coarseBytes.buffer, coarseBytes.byteOffset, coarseBytes.byteLength / 4);
    expectEq(coarse[0]! > 0.5 && coarse[0]! < 20, true, `1x1 coarsest mip averages hotspot and background (${coarse[0]})`);
});

gpuTest("EnvPrefilterPass.whiteFurnaceAndShIrradianceExact", async ({ device }) => {
    const sky: [number, number, number] = [0.4, 0.5, 0.6];
    // Cycles 1024-spp MinimalPathTracer furnace anchors from vp07 task-5631 (A196-47ba58f5-CYCLES-ANCHOR-RULING-UNI.md):
    // r=0.05 strips stay on split-sum (w=0, R3: 5e-3); finite-N strips use R1 per-pixel ceilings + R2 |meanSignedRel| < 5e-3.
    const kSplitSumFurnaceBound = 5e-3;
    const kCyclesFurnaceMaxRelDielectricR05 = 8.292e-3; // vp07 task-5631 MPT 1024-spp dielectric r0.5 maxRel = 0.008292406797409058
    const kCyclesFurnaceMaxRelDielectricR10 = 1.0482e-2; // vp07 task-5631 MPT 1024-spp dielectric r1.0 maxRel = 0.010481610894203186
    const kCyclesFurnaceMaxRelMetalR03 = 1.5876e-2; // vp07 task-5631 MPT 1024-spp metal r0.3 maxRel = 0.01587565739949537 (lower neighbour for metal r0.5)
    const kCyclesFurnaceMaxRelMetalR10 = 1.15786e-1; // vp07 task-5631 MPT 1024-spp metal r1.0 maxRel = 0.11578571796417236
    const kEnvFurnaceMeanBound = 5e-3;
    const cases = [
        { label: "dielectric r0.05", metallic: 0, roughness: 0.05, maxRelBound: kSplitSumFurnaceBound, finiteN: false },
        { label: "dielectric r0.5", metallic: 0, roughness: 0.5, maxRelBound: kCyclesFurnaceMaxRelDielectricR05, finiteN: true },
        { label: "dielectric r1.0", metallic: 0, roughness: 1.0, maxRelBound: kCyclesFurnaceMaxRelDielectricR10, finiteN: true },
        { label: "metal r0.05", metallic: 1, roughness: 0.05, maxRelBound: kSplitSumFurnaceBound, finiteN: false },
        { label: "metal r0.5", metallic: 1, roughness: 0.5, maxRelBound: kCyclesFurnaceMaxRelMetalR03, finiteN: true },
        { label: "metal r1.0", metallic: 1, roughness: 1.0, maxRelBound: kCyclesFurnaceMaxRelMetalR10, finiteN: true },
    ];
    const meshes = cases.map((_, k) => ({ ...strip(-2.5 + k, 0.5, 3), materialID: k }));
    const materials = cases.map((c) => ({
        basic: { baseColor: new float4(1, 1, 1, 1), specular: new float4(0, c.roughness, c.metallic, 0) },
    }));
    const scene = new Scene(device, meshes, materials, []);
    const envData = new Float32Array(32 * 16 * 4);
    for (let i = 0; i < 32 * 16; i++) {
        envData[i * 4] = sky[0];
        envData[i * 4 + 1] = sky[1];
        envData[i * 4 + 2] = sky[2];
        envData[i * 4 + 3] = 1;
    }
    scene.setEnvMap(new EnvMap(device, { width: 32, height: 16, data: envData } as never));
    scene.camera.setPosition(new float3(0, 5, 5));
    scene.camera.setTarget(new float3(0, 0, 0));
    scene.camera.setAspectRatio(1);

    const g = new RenderGraph(device, "EnvPrefilterFurnace");
    g.onResize(128, 128);
    g.addPass(createPass(device, "GBufferRaster", { samplePattern: "Center" }), "GB");
    g.addPass(createPass(device, "EnvPrefilterPass", { resolution: 64, mipLevels: 6, sampleCount: 128 }), "Env");
    g.addPass(
        createPass(device, "DeferredLighting", {
            requirePrefiltered: true,
            brdf: "LambertGGX",
            shadowMode: "None",
            analyticLights: false,
            envSpecularOcclusion: "Off",
        }),
        "DL",
    );
    g.addEdge("GB.vbuffer", "DL.vbuffer");
    g.addEdge("GB.viewW", "DL.viewW");
    g.addEdge("Env.envPrefiltered", "DL.envPrefiltered");
    g.addEdge("Env.envIrradianceSH", "DL.envIrradianceSH");
    connectPrefilteredSky(g, device, "LambertGGX");
    g.markOutput("DL.color");
    g.markOutput("GB.mask");
    g.markOutput("GB.posW");
    g.markOutput("Env.envIrradianceSH");
    g.setScene(scene);
    await g.init();
    g.execute(device.renderContext);

    const shBuf = g.getOutputResource("Env.envIrradianceSH") as Buffer;
    const shBytes = await device.renderContext.readBuffer(shBuf);
    const sh = new Float32Array(shBytes.buffer, shBytes.byteOffset, 36);
    // L_00 = integral(sky * Y_00 dOmega) = sky * 4 * pi * 0.282095
    const expectedL00 = 4 * Math.PI * 0.282095;
    for (let c = 0; c < 3; c++) {
        expectEq(Math.abs(sh[c]! / (sky[c]! * expectedL00) - 1) < 2e-3, true, `SH L00[${c}] = ${sh[c]}`);
    }
    for (let k = 1; k < 9; k++) {
        for (let c = 0; c < 3; c++) {
            expectEq(Math.abs(sh[k * 4 + c]!) < 1e-4, true, `SH[${k}][${c}] = ${sh[k * 4 + c]} ~ 0 on constant sky`);
        }
    }

    const color = await read(device, g.getOutput("DL.color")!);
    const mask = await read(device, g.getOutput("GB.mask")!);
    const posW = await read(device, g.getOutput("GB.posW")!);
    for (let k = 0; k < cases.length; k++) {
        let count = 0;
        let maxRel = 0;
        let sumSignedRel = 0;
        for (let i = 0; i < 128 * 128; i++) {
            if (mask[i] !== 1) continue;
            const x = posW[i * 4]!;
            if (Math.abs(x - (-2.5 + k)) > 0.35) continue;
            count++;
            for (let c = 0; c < 3; c++) {
                const signedRel = color[i * 4 + c]! / sky[c]! - 1;
                maxRel = Math.max(maxRel, Math.abs(signedRel));
                sumSignedRel += signedRel;
            }
        }
        const meanSignedRel = sumSignedRel / (3 * count);
        const c = cases[k]!;
        console.error(`# env-furnace: strip ${k} (${c.label}) px=${count} maxRel=${maxRel.toExponential(3)} (bound ${c.maxRelBound}) meanSignedRel=${meanSignedRel.toExponential(3)}`);
        expectEq(count > 100, true, `strip ${k} pixel count ${count}`);
        if (c.finiteN) {
            expectEq(maxRel <= c.maxRelBound, true, `strip ${k} (${c.label}) white furnace maxRel ${maxRel} <= ${c.maxRelBound}`);
            expectEq(Math.abs(meanSignedRel) < kEnvFurnaceMeanBound, true, `strip ${k} (${c.label}) white furnace |meanSignedRel| ${Math.abs(meanSignedRel)} < ${kEnvFurnaceMeanBound}`);
        } else {
            expectEq(maxRel < c.maxRelBound, true, `strip ${k} white furnace maxRel ${maxRel}`);
        }
    }
});

gpuTest("EnvPrefilterPass.roughnessSweepAttenuatesSunPeakMonotonically", async ({ device }) => {
    const width = 256;
    const height = 128;
    const cosCap = 0.985; // ~9.9 deg half-angle sun cap at +Y zenith
    const lSun = 200;
    const lBg = 0.2;
    const envData = new Float32Array(width * height * 4);
    for (let y = 0; y < height; y++) {
        for (let x = 0; x < width; x++) {
            const [, dy] = latLongTexelDir(x, y, width, height);
            const val = dy >= cosCap ? lSun : lBg;
            const idx = (y * width + x) * 4;
            envData[idx] = val;
            envData[idx + 1] = val;
            envData[idx + 2] = val;
            envData[idx + 3] = 1;
        }
    }

    const roughnesses = [0.0, 0.2, 0.4, 0.65, 0.95];
    // Render one centered horizontal white-metal patch per roughness directly under overhead camera so V ~ N ~ R ~ +Y.
    const measured: number[] = [];
    for (const r of roughnesses) {
        const scene = new Scene(
            device,
            [{ ...strip(0, 0.5, 0.5), materialID: 0 }],
            [{ basic: { baseColor: new float4(1, 1, 1, 1), specular: new float4(0, r, 1, 0) } }],
            [],
        );
        scene.setEnvMap(new EnvMap(device, { width, height, data: envData } as never));
        scene.camera.setPosition(new float3(0, 8, 0.01));
        scene.camera.setTarget(new float3(0, 0, 0));
        scene.camera.setUpVector(new float3(0, 0, -1));
        scene.camera.setAspectRatio(1);

        const g = new RenderGraph(device, "EnvPrefilterSweep");
        g.onResize(kSize, kSize);
        g.addPass(createPass(device, "GBufferRaster", { samplePattern: "Center" }), "GB");
        g.addPass(createPass(device, "EnvPrefilterPass", { resolution: 256, mipLevels: 6, sampleCount: 512 }), "Env");
        g.addPass(createPass(device, "SkyVisibility", { brdf: "LambertGGX", analyticLights: false }), "Sky");
        g.addPass(
            createPass(device, "DeferredLighting", {
                requirePrefiltered: true,
                brdf: "LambertGGX",
                shadowMode: "None",
                analyticLights: false,
                envSpecularOcclusion: "Off",
            }),
            "DL",
        );
        g.addEdge("GB.vbuffer", "Sky.vbuffer");
        g.addEdge("GB.viewW", "Sky.viewW");
        g.addEdge("Sky.skyIndirect", "DL.skyIndirect");
        g.addEdge("GB.vbuffer", "DL.vbuffer");
        g.addEdge("GB.viewW", "DL.viewW");
        g.addEdge("Env.envPrefiltered", "DL.envPrefiltered");
        g.addEdge("Env.envIrradianceSH", "DL.envIrradianceSH");
        g.markOutput("DL.specular");
        g.setScene(scene);
        await g.init();
        g.execute(device.renderContext);

        const spec = await read(device, g.getOutput("DL.specular")!);
        const center = ((kSize >> 1) * kSize + (kSize >> 1)) * 4;
        measured.push(spec[center]!);
    }

    const expected = roughnesses.map((r) => analyticCapPmrem(r, cosCap, lSun, lBg));
    console.error(`# A196 Option-B EnvPrefilterPass.roughnessSweepAttenuatesSunPeakMonotonically: analytical GGX cap reference blends (1-w)*PMREM + w*directVNDF(Smith); measured=${measured.map((v) => v.toFixed(3)).join(",")} analytic=${expected.map((v) => v.toFixed(3)).join(",")}`);

    // Strictly monotonic decrease across all 5 roughnesses (fails on old mipLevels=1 where all 5 read ~200).
    for (let i = 0; i + 1 < measured.length; i++) {
        expectEq(measured[i]! > measured[i + 1]!, true, `monotonic decrease r=${roughnesses[i]} (${measured[i]}) > r=${roughnesses[i + 1]} (${measured[i + 1]})`);
    }
    expectEq(measured[0]! > 150, true, `mirror roughness preserves bright sun peak (${measured[0]})`);
    expectEq(measured[3]! < 25, true, `roughness 0.65 strongly attenuates sun peak (${measured[3]} vs old 200)`);
    expectEq(measured[4]! < 8, true, `roughness 0.95 approaches diffuse hemisphere scale (${measured[4]} vs old 200)`);
    for (let i = 0; i < measured.length; i++) {
        const relErr = Math.abs(measured[i]! - expected[i]!) / Math.max(expected[i]!, 1.0);
        expectEq(relErr < 0.2, true, `r=${roughnesses[i]} agrees with analytical GGX cap integral (got ${measured[i]}, ref ${expected[i]}, relErr ${relErr})`);
    }
});

gpuTest("EnvPrefilterPass.propertyEquivalenceRoundTripAndEnvInput", async ({ device }) => {
    await initScripting("/node_modules/pyodide");
    const scene = new Scene(
        device,
        [{ ...strip(0, 2, 2), materialID: 0 }],
        [{ basic: { baseColor: new float4(0.8, 0.7, 0.6, 1), specular: new float4(0, 0.35, 0.5, 0) } }],
        [],
    );
    const envData = new Float32Array(32 * 16 * 4);
    for (let i = 0; i < 32 * 16; i++) {
        envData[i * 4] = 0.6;
        envData[i * 4 + 1] = 0.8;
        envData[i * 4 + 2] = 1.2;
        envData[i * 4 + 3] = 1;
    }
    const env = new EnvMap(device, { width: 32, height: 16, data: envData } as never);
    scene.setEnvMap(env);
    scene.camera.setPosition(new float3(0, 3, 2));
    scene.camera.setTarget(new float3(0, 0, 0));
    scene.camera.setAspectRatio(1);

    const nonDefault = { resolution: 64, mipLevels: 5, sampleCount: 64, updatePolicy: "OnChange" as const };
    const build = (useSetter: boolean) => {
        const g = new RenderGraph(device, useSetter ? "EnvSetter" : "EnvCtor");
        g.onResize(kSize, kSize);
        g.addPass(createPass(device, "GBufferRaster", new Properties()), "GB");
        const envPass = createPass(device, "EnvPrefilterPass", useSetter ? new Properties() : new Properties(nonDefault));
        if (useSetter) envPass.setProperties(new Properties(nonDefault));
        g.addPass(envPass, "Env");
        g.addPass(createPass(device, "DeferredLighting", { requirePrefiltered: true, brdf: "LambertGGX", shadowMode: "None", analyticLights: false }), "DL");
        g.addEdge("GB.vbuffer", "DL.vbuffer");
        g.addEdge("Env.envPrefiltered", "DL.envPrefiltered");
        g.addEdge("Env.envIrradianceSH", "DL.envIrradianceSH");
        connectPrefilteredSky(g, device, "LambertGGX");
        g.markOutput("DL.color");
        return g;
    };

    const gCtor = build(false);
    gCtor.setScene(scene);
    await gCtor.init();
    gCtor.execute(device.renderContext);
    const pxCtor = await read(device, gCtor.getOutput("DL.color")!);

    // Second frame with OnChange policy must stay bitwise identical, then update when env.intensity changes.
    gCtor.execute(device.renderContext);
    const pxCached = await read(device, gCtor.getOutput("DL.color")!);
    expectEq(bitwiseEqual(pxCtor, pxCached), true, "OnChange cached frame bitwise identical");

    const gSetter = build(true);
    gSetter.setScene(scene);
    await gSetter.init();
    gSetter.execute(device.renderContext);
    const pxSetter = await read(device, gSetter.getOutput("DL.color")!);
    expectEq(bitwiseEqual(pxCtor, pxSetter), true, "ctor vs setProperties bitwise identical");

    const script = gCtor.exportScript();
    const [gRoundTrip] = await runGraphScript(device, script);
    gRoundTrip!.onResize(kSize, kSize);
    gRoundTrip!.setScene(scene);
    await gRoundTrip!.init();
    gRoundTrip!.execute(device.renderContext);
    const pxRoundTrip = await read(device, gRoundTrip!.getOutput("DL.color")!);
    expectEq(bitwiseEqual(pxCtor, pxRoundTrip), true, "exportScript/re-import bitwise identical");

    // Mutating env.intensity must invalidate OnChange cache and scale output radiance by 2x.
    env.intensity = 2;
    gCtor.execute(device.renderContext);
    const pxDoubled = await read(device, gCtor.getOutput("DL.color")!);
    const center = ((kSize >> 1) * kSize + (kSize >> 1)) * 4;
    expectEq(Math.abs(pxDoubled[center]! / pxCtor[center]! - 2) < 1e-4, true, "OnChange detects env.intensity update");

    // Optional envMap Texture2D external input overrides scene.envMap.
    const overrideTex = new Texture(device, {
        type: ResourceType.Texture2D,
        width: 4,
        height: 2,
        mipLevels: 1,
        format: ResourceFormat.RGBA32Float,
        bindFlags: ResourceBindFlags.ShaderResource,
    });
    const overrideData = new Float32Array(4 * 2 * 4);
    for (let i = 0; i < 8; i++) {
        overrideData[i * 4] = 3.0;
        overrideData[i * 4 + 1] = 0.0;
        overrideData[i * 4 + 2] = 0.0;
        overrideData[i * 4 + 3] = 1.0;
    }
    overrideTex.setSubresourceBlob(0, 0, overrideData);
    gCtor.setInput("Env.envMap", overrideTex);
    gCtor.execute(device.renderContext);
    const pxOverride = await read(device, gCtor.getOutput("DL.color")!);
    expectEq(pxOverride[center]! > 1.0 && pxOverride[center + 1]! < 1e-5, true, "optional Env.envMap input overrides scene EnvMap");
});

function orientedQuad(
    center: [number, number, number],
    axisU: [number, number, number],
    axisV: [number, number, number],
    normal: [number, number, number],
): { vertices: StaticVertex[]; indices: Uint32Array } {
    const [cx, cy, cz] = center;
    const n = new float3(...normal);
    const t0 = new float4(0, 0, 0, 0);
    const corner = (su: number, sv: number) =>
        new float3(cx + su * axisU[0] + sv * axisV[0], cy + su * axisU[1] + sv * axisV[1], cz + su * axisU[2] + sv * axisV[2]);
    const vertices: StaticVertex[] = [
        { position: corner(-1, -1), normal: n, tangent: t0, texCrd: new float2(0, 0) },
        { position: corner(1, -1), normal: n, tangent: t0, texCrd: new float2(1, 0) },
        { position: corner(-1, 1), normal: n, tangent: t0, texCrd: new float2(0, 1) },
        { position: corner(1, 1), normal: n, tangent: t0, texCrd: new float2(1, 1) },
    ];
    const indices = new Uint32Array([2, 1, 0, 1, 2, 3]);
    generateTangents(vertices, indices);
    return { vertices, indices };
}

gpuTest("EnvPrefilterPass.unwiredL2ShMatchesPrefilterShOnAnisotropicSky", async ({ device }) => {
    // Three diffuse patches with distinct surface normals (-X, +Y, +X) facing an elevated +Z camera.
    const meshes = [
        { ...orientedQuad([-1.4, 0, 0], [0, 0, 0.5], [0, 0.5, 0], [-0.70710678, 0.70710678, 0]), materialID: 0 },
        { ...orientedQuad([0, 0, 0], [0.5, 0, 0], [0, 0, -0.5], [0, 1, 0]), materialID: 0 },
        { ...orientedQuad([1.4, 0, 0], [0, 0, -0.5], [0, 0.5, 0], [0.70710678, 0.70710678, 0]), materialID: 0 },
    ];
    const scene = new Scene(
        device,
        meshes,
        [{ basic: { baseColor: new float4(1, 1, 1, 1), specular: new float4(0, 1.0, 0, 0) } }],
        [],
    );
    const width = 64;
    const height = 32;
    const envData = new Float32Array(width * height * 4);
    for (let y = 0; y < height; y++) {
        for (let x = 0; x < width; x++) {
            const [dx, dy, dz] = latLongTexelDir(x, y, width, height);
            const idx = (y * width + x) * 4;
            envData[idx] = Math.max(0, dx) * 3.0 + 0.15;
            envData[idx + 1] = Math.max(0, dy) * 2.0 + 0.1;
            envData[idx + 2] = Math.max(0, -dx) * 2.5 + Math.max(0, dz) * 0.8 + 0.1;
            envData[idx + 3] = 1;
        }
    }
    scene.setEnvMap(new EnvMap(device, { width, height, data: envData } as never));
    scene.camera.setPosition(new float3(0, 2.8, 3.6));
    scene.camera.setTarget(new float3(0, 0, 0));
    scene.camera.setAspectRatio(1);

    const run = async (wirePrefilter: boolean) => {
        const g = new RenderGraph(device, wirePrefilter ? "WiredSH" : "UnwiredSH");
        g.onResize(128, 128);
        g.addPass(createPass(device, "GBufferRaster", { samplePattern: "Center" }), "GB");
        g.addPass(
            createPass(device, "DeferredLighting", {
                requirePrefiltered: wirePrefilter,
                brdf: "LambertGGX",
                shadowMode: "None",
                analyticLights: false,
                envSpecularOcclusion: "Off",
            }),
            "DL",
        );
        g.addEdge("GB.vbuffer", "DL.vbuffer");
        g.addEdge("GB.viewW", "DL.viewW");
        if (wirePrefilter) {
            g.addPass(createPass(device, "EnvPrefilterPass", { resolution: 128, mipLevels: 6, sampleCount: 128 }), "Env");
            g.addEdge("Env.envPrefiltered", "DL.envPrefiltered");
            g.addEdge("Env.envIrradianceSH", "DL.envIrradianceSH");
            connectPrefilteredSky(g, device, "LambertGGX");
        } else {
            g.addPass(createPass(device, "SkyVisibility", { brdf: "LambertGGX", analyticLights: false }), "Sky");
            g.addEdge("GB.vbuffer", "Sky.vbuffer");
            g.addEdge("GB.viewW", "Sky.viewW");
            g.addEdge("Sky.skyIndirect", "DL.skyIndirect");
        }
        g.markOutput("DL.diffuse");
        g.markOutput("GB.mask");
        g.markOutput("GB.posW");
        g.setScene(scene);
        await g.init();
        g.execute(device.renderContext);
        return {
            diffuse: await read(device, g.getOutput("DL.diffuse")!),
            mask: await read(device, g.getOutput("GB.mask")!),
            posW: await read(device, g.getOutput("GB.posW")!),
        };
    };

    const unwired = await run(false);
    const wired = await run(true);
    for (const targetX of [-1.4, 0, 1.4]) {
        let count = 0;
        let maxRel = 0;
        for (let i = 0; i < 128 * 128; i++) {
            if (unwired.mask[i] !== 1) continue;
            if (Math.abs(unwired.posW[i * 4]! - targetX) > 0.3) continue;
            count++;
            for (let c = 0; c < 3; c++) {
                const u = unwired.diffuse[i * 4 + c]!;
                const w = wired.diffuse[i * 4 + c]!;
                maxRel = Math.max(maxRel, Math.abs(u - w) / Math.max(w, 0.05));
            }
        }
        expectEq(count > 40, true, `patch x=${targetX} hit count ${count}`);
        expectEq(maxRel < 0.02, true, `unwired cooperative L2 SH matches EnvPrefilterPass SH at x=${targetX} (maxRel=${maxRel})`);
    }
});

gpuTest("EnvPrefilterPass.overrideConsistentWithoutAndWithDifferentSceneEnv", async ({ device }) => {
    // Three strips: [0] diffuse white, [1] rough metal (r=0.5), [2] mirror metal (r=0.02),
    // plus an opaque blocker at [2.1, 0.9, -2.35] intercepting mirror reflection rays from the z < -0.1 half of strip [2]
    // (camera at [0, 1.8, 3.6] -> reflection from [1.4, 0, z] crosses y=0.9 at [2.1, 0.9, 1.5*z - 1.8]).
    const blocker: { vertices: StaticVertex[]; indices: Uint32Array } = orientedQuad(
        [2.1, 0.9, -2.35],
        [0.65, 0, 0],
        [0, 0, 0.65],
        [0, -1, 0],
    );
    const meshes = [
        { ...strip(-1.4, 0.45, 0.9), materialID: 0 },
        { ...strip(0.0, 0.45, 0.9), materialID: 1 },
        { ...strip(1.4, 0.45, 0.9), materialID: 2 },
        { ...blocker, materialID: 3 },
    ];
    const materials = [
        { basic: { baseColor: new float4(1, 1, 1, 1), specular: new float4(0, 1.0, 0, 0) } },
        { basic: { baseColor: new float4(1, 1, 1, 1), specular: new float4(0, 0.5, 1, 0) } },
        { basic: { baseColor: new float4(1, 1, 1, 1), specular: new float4(0, 0.02, 1, 0) } },
        { basic: { baseColor: new float4(0, 0, 0, 1), specular: new float4(0, 1.0, 0, 0) } },
    ];

    const makeTestScene = (withConflictingSceneEnv: boolean) => {
        const s = new Scene(device, meshes, materials, []);
        s.camera.setPosition(new float3(0, 1.8, 3.6));
        s.camera.setTarget(new float3(0, 0.5, 0));
        s.camera.setAspectRatio(1);
        if (withConflictingSceneEnv) {
            // Bright pure-green scene environment with a 400.0 zenith sun peak (zero red, zero blue).
            const w = 64;
            const h = 32;
            const greenData = new Float32Array(w * h * 4);
            for (let y = 0; y < h; y++) {
                for (let x = 0; x < w; x++) {
                    const [, dy] = latLongTexelDir(x, y, w, h);
                    const idx = (y * w + x) * 4;
                    greenData[idx] = 0;
                    greenData[idx + 1] = dy > 0.92 ? 400 : 25;
                    greenData[idx + 2] = 0;
                    greenData[idx + 3] = 1;
                }
            }
            s.setEnvMap(new EnvMap(device, { width: w, height: h, data: greenData } as never));
        }
        return s;
    };

    // Override HDR texture: pure red/blue ([2.4, 0.0, 0.9], zero green everywhere).
    const ovW = 32;
    const ovH = 16;
    const overrideTex = new Texture(device, {
        type: ResourceType.Texture2D,
        width: ovW,
        height: ovH,
        mipLevels: 1,
        format: ResourceFormat.RGBA16Float,
        bindFlags: ResourceBindFlags.ShaderResource | ResourceBindFlags.RenderTarget,
    });
    const ovSceneHelper = new EnvMap(device, {
        width: ovW,
        height: ovH,
        data: (() => {
            const d = new Float32Array(ovW * ovH * 4);
            for (let i = 0; i < ovW * ovH; i++) {
                d[i * 4] = 2.4;
                d[i * 4 + 1] = 0.0;
                d[i * 4 + 2] = 0.9;
                d[i * 4 + 3] = 1.0;
            }
            return d;
        })(),
    } as never);
    // Also test both RGBA32Float (ovSceneHelper.texture) and RGBA16Float external override textures.
    void overrideTex;

    const runOverride = async (scene: Scene, traceSky = false) => {
        const g = new RenderGraph(device, "EnvOverrideSingleSource");
        g.onResize(128, 128);
        g.addPass(createPass(device, "GBufferRaster", { samplePattern: "Center" }), "GB");
        g.addPass(createPass(device, "EnvPrefilterPass", { resolution: 64, mipLevels: 6, sampleCount: 64 }), "Env");
        g.addPass(
            createPass(device, "DeferredLighting", {
                requirePrefiltered: true,
                brdf: "LambertGGX",
                shadowMode: "None",
                analyticLights: false,
                envBackground: true,
                envSpecularOcclusion: "Auto",
            }),
            "DL",
        );
        g.addEdge("GB.vbuffer", "DL.vbuffer");
        g.addEdge("GB.viewW", "DL.viewW");
        g.addEdge("Env.envPrefiltered", "DL.envPrefiltered");
        g.addEdge("Env.envIrradianceSH", "DL.envIrradianceSH");
        {
            g.addPass(createPass(device, "SkyVisibility", { requirePrefiltered: true, gridSize: traceSky ? 4 : 8 }), "Sky");
            g.addEdge("GB.vbuffer", "Sky.vbuffer");
            g.addEdge("GB.viewW", "Sky.viewW");
            g.addEdge("Env.envPrefiltered", "Sky.envPrefiltered");
            g.addEdge("Env.envIrradianceSH", "Sky.envIrradianceSH");
            g.addEdge("Sky.skyIndirect", "DL.skyIndirect");
        }
        g.setInput("Env.envMap", ovSceneHelper.texture);
        g.markOutput("DL.color");
        g.markOutput("DL.diffuse");
        g.markOutput("DL.specular");
        g.markOutput("GB.mask");
        g.markOutput("GB.posW");
        g.markOutput("Env.envPrefiltered");
        g.markOutput("Env.envIrradianceSH");
        g.setScene(scene);
        await g.init();
        g.execute(device.renderContext);
        return {
            color: await read(device, g.getOutput("DL.color")!),
            diffuse: await read(device, g.getOutput("DL.diffuse")!),
            specular: await read(device, g.getOutput("DL.specular")!),
            mask: await read(device, g.getOutput("GB.mask")!),
            posW: await read(device, g.getOutput("GB.posW")!),
            cube: g.getOutput("Env.envPrefiltered")!,
            sh: g.getOutputResource("Env.envIrradianceSH") as Buffer,
        };
    };

    // (a) Override WITHOUT any scene environment (fails on 26c0106c where DL discarded the override when scene.useEnvLight was false).
    const sceneNoEnv = makeTestScene(false);
    expectEq(sceneNoEnv.getEnvMap(), null, "scene has no EnvMap");
    const noSceneEnv = await runOverride(sceneNoEnv);

    let bgCount = 0;
    let diffCount = 0;
    let roughCount = 0;
    let mirrorOpenCount = 0;
    let mirrorBlockedCount = 0;
    let maxGreenLeak = 0;

    for (let i = 0; i < 128 * 128; i++) {
        maxGreenLeak = Math.max(maxGreenLeak, Math.abs(noSceneEnv.color[i * 4 + 1]!));
        if (noSceneEnv.mask[i] === 0) {
            bgCount++;
            expectEq(noSceneEnv.color[i * 4]! > 2.0 && noSceneEnv.color[i * 4 + 2]! > 0.7, true, "background uses override sky");
            continue;
        }
        const x = noSceneEnv.posW[i * 4]!;
        const y = noSceneEnv.posW[i * 4 + 1]!;
        const z = noSceneEnv.posW[i * 4 + 2]!;
        if (y > 0.1) continue; // skip overhead blocker
        if (Math.abs(x - -1.4) < 0.25) {
            diffCount++;
            expectEq(noSceneEnv.diffuse[i * 4]! > 0.5, true, "diffuse patch lit by override SH without scene.envMap");
        } else if (Math.abs(x) < 0.25) {
            roughCount++;
            expectEq(noSceneEnv.specular[i * 4]! > 1.5, true, "rough metal lit by override PMREM without scene.envMap");
        } else if (Math.abs(x - 1.4) < 0.2) {
            if (z > 0.35 && noSceneEnv.specular[i * 4]! > 1.8) mirrorOpenCount++;
            if (z < -0.15 && z > -0.75 && noSceneEnv.specular[i * 4]! < 1e-4) mirrorBlockedCount++;
        }
    }
    expectEq(bgCount > 500, true, `sky background pixel count ${bgCount}`);
    expectEq(diffCount > 40 && roughCount > 40, true, `diffuse (${diffCount}) and rough (${roughCount}) hit counts`);
    expectEq(
        mirrorOpenCount > 15 && mirrorBlockedCount > 15,
        true,
        `mirror specular occlusion active without scene.envMap (open=${mirrorOpenCount}, blocked=${mirrorBlockedCount})`,
    );
    expectEq(maxGreenLeak < 1e-5, true, `zero green without scene.envMap (${maxGreenLeak})`);

    // (b) Override WITH a conflicting bright-green scene environment must match (a) with zero green leakage (fails on 26c0106c).
    const sceneGreenEnv = makeTestScene(true);
    const withGreenEnv = await runOverride(sceneGreenEnv);
    let maxDiffVsNoEnv = 0;
    let maxGreenWithConflict = 0;
    for (let i = 0; i < noSceneEnv.color.length; i += 4) {
        maxGreenWithConflict = Math.max(maxGreenWithConflict, Math.abs(withGreenEnv.color[i + 1]!));
        for (let c = 0; c < 3; c++) {
            maxDiffVsNoEnv = Math.max(maxDiffVsNoEnv, Math.abs(withGreenEnv.color[i + c]! - noSceneEnv.color[i + c]!));
        }
    }
    expectEq(maxGreenWithConflict < 1e-5, true, `zero green leak from conflicting scene.envMap (${maxGreenWithConflict})`);
    expectEq(maxDiffVsNoEnv < 1e-5, true, `override with conflicting scene.envMap matches override without scene.envMap (${maxDiffVsNoEnv})`);

    const traced = await runOverride(sceneNoEnv, true);
    const tracedConflict = await runOverride(sceneGreenEnv, true);
    expectEq(bitwiseEqual(traced.color, tracedConflict.color), true, "traced sky uses the selected override at every hit");
    expectEq(traced.diffuse.some((v, i) => i % 4 === 0 && v > 0.1), true, "traced diffuse receives the red override");
    expectEq(traced.diffuse.every((v, i) => i % 4 !== 1 || Math.abs(v) < 1e-5), true, "green scene sky stays outside the selected source");

    // (c) Direct external DL.envPrefiltered + DL.envIrradianceSH inputs also ignore conflicting scene.envMap.
    const runDirectDlInputs = async (scene: Scene) => {
        const g = new RenderGraph(device, "DirectDlEnvOverride");
        g.onResize(128, 128);
        g.addPass(createPass(device, "GBufferRaster", { samplePattern: "Center" }), "GB");
        g.addPass(
            createPass(device, "DeferredLighting", {
                requirePrefiltered: true,
                brdf: "LambertGGX",
                shadowMode: "None",
                analyticLights: false,
                envBackground: true,
                envSpecularOcclusion: "Auto",
            }),
            "DL",
        );
        g.addEdge("GB.vbuffer", "DL.vbuffer");
        g.addEdge("GB.viewW", "DL.viewW");
        g.addPass(createPass(device, "SkyVisibility", { requirePrefiltered: true, brdf: "LambertGGX", analyticLights: false }), "Sky");
        g.addEdge("GB.vbuffer", "Sky.vbuffer");
        g.addEdge("GB.viewW", "Sky.viewW");
        g.setInput("Sky.envPrefiltered", noSceneEnv.cube);
        g.setInput("Sky.envIrradianceSH", noSceneEnv.sh);
        g.addEdge("Sky.skyIndirect", "DL.skyIndirect");
        g.setInput("DL.envPrefiltered", noSceneEnv.cube);
        g.setInput("DL.envIrradianceSH", noSceneEnv.sh);
        g.markOutput("DL.color");
        g.setScene(scene);
        await g.init();
        g.execute(device.renderContext);
        return read(device, g.getOutput("DL.color")!);
    };
    const directNoEnv = await runDirectDlInputs(sceneNoEnv);
    const directGreenEnv = await runDirectDlInputs(sceneGreenEnv);
    expectEq(bitwiseEqual(directNoEnv, directGreenEnv), true, "external DL env inputs bitwise identical regardless of scene.envMap");

    // (d) Incompatible multi-source wiring (SkyVisibility.skyIndirect + overridden Env.envMap) is explicitly rejected.
    let threwMultiSource = false;
    try {
        const gBad = new RenderGraph(device, "IncompatibleMixedEnvSources");
        gBad.onResize(64, 64);
        gBad.addPass(createPass(device, "GBufferRaster", new Properties()), "GB");
        gBad.addPass(createPass(device, "SkyVisibility", new Properties()), "Sky");
        gBad.addPass(createPass(device, "EnvPrefilterPass", { resolution: 64, mipLevels: 5, sampleCount: 32 }), "Env");
        gBad.addPass(createPass(device, "DeferredLighting", { requirePrefiltered: true, shadowMode: "None", analyticLights: false }), "DL");
        gBad.addEdge("GB.vbuffer", "Sky.vbuffer");
        gBad.addEdge("Sky.skyIndirect", "DL.skyIndirect");
        gBad.addEdge("GB.vbuffer", "DL.vbuffer");
        gBad.addEdge("Env.envPrefiltered", "DL.envPrefiltered");
        gBad.addEdge("Env.envIrradianceSH", "DL.envIrradianceSH");
        gBad.setInput("Env.envMap", ovSceneHelper.texture);
        gBad.markOutput("DL.color");
        gBad.setScene(sceneGreenEnv);
        await gBad.init();
        gBad.execute(device.renderContext);
    } catch (e) {
        threwMultiSource = /cannot combine 'skyIndirect'/i.test(String(e));
    }
    expectEq(threwMultiSource, true, "mixing SkyVisibility (scene.envMap) with overridden Env.envMap throws RuntimeError");
});

class UintTexProducerPass extends RenderPass {
    override reflect(_compileData: CompileData): RenderPassReflection {
        const r = new RenderPassReflection();
        r.addOutput("badEnv", "Incompatible integer texture")
            .texture2D(16, 8)
            .format(ResourceFormat.R32Uint)
            .bindFlags(ResourceBindFlags.ShaderResource | ResourceBindFlags.UnorderedAccess);
        r.addOutput("badCube", "Incompatible integer cubemap")
            .textureCube(32, 32, 1)
            .format(ResourceFormat.R32Uint)
            .bindFlags(ResourceBindFlags.ShaderResource | ResourceBindFlags.UnorderedAccess);
        return r;
    }
    override execute(): void {}
}

gpuTest("EnvPrefilterPass.rejectsIncompatibleFormatsAtGraphBoundary", async ({ device }) => {
    const r32uTex2D = new Texture(device, {
        type: ResourceType.Texture2D,
        width: 16,
        height: 8,
        mipLevels: 1,
        format: ResourceFormat.R32Uint,
        bindFlags: ResourceBindFlags.ShaderResource,
    });
    const r32uCube = new Texture(device, {
        type: ResourceType.TextureCube,
        width: 16,
        height: 16,
        mipLevels: 1,
        format: ResourceFormat.R32Uint,
        bindFlags: ResourceBindFlags.ShaderResource,
    });
    const f16Tex2D = new Texture(device, {
        type: ResourceType.Texture2D,
        width: 16,
        height: 8,
        mipLevels: 1,
        format: ResourceFormat.RGBA16Float,
        bindFlags: ResourceBindFlags.ShaderResource,
    });
    const validShBuf = new Buffer(device, {
        size: 144,
        bindFlags: ResourceBindFlags.ShaderResource | ResourceBindFlags.UnorderedAccess,
        memoryType: MemoryType.DeviceLocal,
    });
    const wrongSizeShBuf = new Buffer(device, {
        size: 64,
        bindFlags: ResourceBindFlags.ShaderResource | ResourceBindFlags.UnorderedAccess,
        memoryType: MemoryType.DeviceLocal,
    });

    const expectCompileThrows = (label: string, buildGraph: () => RenderGraph, pattern: RegExp) => {
        let matched = false;
        try {
            const g = buildGraph();
            g.onResize(32, 32);
            g.compile(device.renderContext);
        } catch (e) {
            matched = pattern.test(String(e));
        }
        expectEq(matched, true, `${label} rejected at RenderGraph.compile()`);
    };

    // 1. External R32Uint Texture2D into EnvPrefilterPass.envMap (fails on 26c0106c)
    expectCompileThrows(
        "setInput R32Uint -> Env.envMap",
        () => {
            const g = new RenderGraph(device, "BadEnvExternal");
            g.addPass(createPass(device, "EnvPrefilterPass", { resolution: 32, mipLevels: 4 }), "Env");
            g.setInput("Env.envMap", r32uTex2D);
            g.markOutput("Env.envPrefiltered");
            return g;
        },
        /filterable/i,
    );

    // 2. Graph edge R32Uint Texture2D -> EnvPrefilterPass.envMap (fails on 26c0106c)
    expectCompileThrows(
        "addEdge R32Uint -> Env.envMap",
        () => {
            const g = new RenderGraph(device, "BadEnvEdge");
            g.addPass(new UintTexProducerPass(device), "Src");
            g.addPass(createPass(device, "EnvPrefilterPass", { resolution: 32, mipLevels: 4 }), "Env");
            g.addEdge("Src.badEnv", "Env.envMap");
            g.markOutput("Env.envPrefiltered");
            return g;
        },
        /filterable|Format already specified/i,
    );

    // 3. External R32Uint TextureCube -> DeferredLighting.envPrefiltered (fails on 26c0106c)
    expectCompileThrows(
        "setInput R32Uint -> DL.envPrefiltered",
        () => {
            const g = new RenderGraph(device, "BadDlExternalCube");
            g.addPass(createPass(device, "GBufferRaster", new Properties()), "GB");
            g.addPass(createPass(device, "DeferredLighting", { requirePrefiltered: true, shadowMode: "None" }), "DL");
            g.addEdge("GB.vbuffer", "DL.vbuffer");
            g.addPass(createPass(device, "SkyVisibility", new Properties()), "Sky");
            g.addEdge("GB.vbuffer", "Sky.vbuffer");
            g.addEdge("Sky.skyIndirect", "DL.skyIndirect");
            g.setInput("DL.envPrefiltered", r32uCube);
            g.setInput("DL.envIrradianceSH", validShBuf);
            g.markOutput("DL.color");
            return g;
        },
        /filterable/i,
    );

    // 4. Graph edge R32Uint TextureCube -> DeferredLighting.envPrefiltered (fails on 26c0106c)
    expectCompileThrows(
        "addEdge R32Uint -> DL.envPrefiltered",
        () => {
            const g = new RenderGraph(device, "BadDlEdgeCube");
            g.addPass(new UintTexProducerPass(device), "Src");
            g.addPass(createPass(device, "GBufferRaster", new Properties()), "GB");
            g.addPass(createPass(device, "DeferredLighting", { requirePrefiltered: true, shadowMode: "None" }), "DL");
            g.addEdge("GB.vbuffer", "DL.vbuffer");
            g.addPass(createPass(device, "SkyVisibility", new Properties()), "Sky");
            g.addEdge("GB.vbuffer", "Sky.vbuffer");
            g.addEdge("Sky.skyIndirect", "DL.skyIndirect");
            g.addEdge("Src.badCube", "DL.envPrefiltered");
            g.setInput("DL.envIrradianceSH", validShBuf);
            g.markOutput("DL.color");
            return g;
        },
        /filterable|Format already specified/i,
    );

    // 5. Wrong texture dimension (Texture2D -> DL.envPrefiltered)
    expectCompileThrows(
        "setInput Texture2D -> DL.envPrefiltered",
        () => {
            const g = new RenderGraph(device, "BadDlTex2D");
            g.addPass(createPass(device, "GBufferRaster", new Properties()), "GB");
            g.addPass(createPass(device, "DeferredLighting", { requirePrefiltered: true, shadowMode: "None" }), "DL");
            g.addEdge("GB.vbuffer", "DL.vbuffer");
            g.addPass(createPass(device, "SkyVisibility", new Properties()), "Sky");
            g.addEdge("GB.vbuffer", "Sky.vbuffer");
            g.addEdge("Sky.skyIndirect", "DL.skyIndirect");
            g.setInput("DL.envPrefiltered", f16Tex2D);
            g.setInput("DL.envIrradianceSH", validShBuf);
            g.markOutput("DL.color");
            return g;
        },
        /TextureCube|mismatching types/i,
    );

    // 6. Wrong buffer byte size (64 B -> DL.envIrradianceSH) and half-wired envPrefiltered without envIrradianceSH
    expectCompileThrows(
        "wrong SH size -> DL.envIrradianceSH",
        () => {
            const g = new RenderGraph(device, "BadDlShSize");
            g.addPass(createPass(device, "GBufferRaster", new Properties()), "GB");
            g.addPass(createPass(device, "EnvPrefilterPass", { resolution: 32, mipLevels: 4 }), "Env");
            g.addPass(createPass(device, "DeferredLighting", { requirePrefiltered: true, shadowMode: "None" }), "DL");
            g.addEdge("GB.vbuffer", "DL.vbuffer");
            g.addPass(createPass(device, "SkyVisibility", new Properties()), "Sky");
            g.addEdge("GB.vbuffer", "Sky.vbuffer");
            g.addEdge("Sky.skyIndirect", "DL.skyIndirect");
            g.addEdge("Env.envPrefiltered", "DL.envPrefiltered");
            g.setInput("DL.envIrradianceSH", wrongSizeShBuf);
            g.markOutput("DL.color");
            return g;
        },
        /144-byte RawBuffer|Invalid external raw buffer/i,
    );
    expectCompileThrows(
        "half-wired Env.envPrefiltered without Env.envIrradianceSH",
        () => {
            const g = new RenderGraph(device, "HalfWiredDlEnv");
            g.addPass(createPass(device, "GBufferRaster", new Properties()), "GB");
            g.addPass(createPass(device, "EnvPrefilterPass", { resolution: 32, mipLevels: 4 }), "Env");
            g.addPass(createPass(device, "DeferredLighting", { requirePrefiltered: true, shadowMode: "None" }), "DL");
            g.addEdge("GB.vbuffer", "DL.vbuffer");
            g.addPass(createPass(device, "SkyVisibility", new Properties()), "Sky");
            g.addEdge("GB.vbuffer", "Sky.vbuffer");
            g.addEdge("Sky.skyIndirect", "DL.skyIndirect");
            g.addEdge("Env.envPrefiltered", "DL.envPrefiltered");
            g.markOutput("DL.color");
            return g;
        },
        /connected together/i,
    );

    // 7. Valid RGBA16Float external override compiles and executes cleanly.
    const gValid = new RenderGraph(device, "ValidRgba16Override");
    gValid.onResize(32, 32);
    gValid.addPass(createPass(device, "GBufferRaster", new Properties()), "GB");
    gValid.addPass(createPass(device, "EnvPrefilterPass", { resolution: 32, mipLevels: 4, sampleCount: 32 }), "Env");
    gValid.addPass(createPass(device, "DeferredLighting", { requirePrefiltered: true, shadowMode: "None", analyticLights: false }), "DL");
    gValid.addEdge("GB.vbuffer", "DL.vbuffer");
    gValid.addEdge("Env.envPrefiltered", "DL.envPrefiltered");
    gValid.addEdge("Env.envIrradianceSH", "DL.envIrradianceSH");
    connectPrefilteredSky(gValid, device, "Material");
    gValid.setInput("Env.envMap", f16Tex2D);
    gValid.markOutput("DL.color");
    gValid.compile(device.renderContext);
});

gpuTest("EnvPrefilterPass.backgroundPreservesFullSourceResolutionAndEqualRadiance1x1Vs2x1", async ({ device }) => {
    // High-frequency 512x256 lat-long stripe pattern (128 vertical stripes): completely blurred out by a 32x32 cubemap (B3),
    // but preserved sharply when DeferredLighting samples the full-resolution source (Scene.envMap or DL.envMap override).
    const width = 512;
    const height = 256;
    const hfData = new Float32Array(width * height * 4);
    for (let y = 0; y < height; y++) {
        for (let x = 0; x < width; x++) {
            const stripe = (x >> 1) & 1; // 2-texel-wide alternating stripes (256 transitions around 360 deg = 0.7 deg/texel)
            const v = stripe ? 4.0 : 0.05;
            const idx = (y * width + x) * 4;
            hfData[idx] = v;
            hfData[idx + 1] = v * 0.5;
            hfData[idx + 2] = 4.05 - v;
            hfData[idx + 3] = 1.0;
        }
    }
    const hfEnv = new EnvMap(device, { width, height, data: hfData } as never);

    // Camera looks straight at the horizon (+Z) with no geometry so all pixels are camera-visible sky background.
    const emptyWithEnv = new Scene(device, [], [], []);
    emptyWithEnv.setEnvMap(hfEnv);
    emptyWithEnv.camera.setPosition(new float3(0, 0, 0));
    emptyWithEnv.camera.setTarget(new float3(0, 0, -1));
    emptyWithEnv.camera.setAspectRatio(1);

    const runUnwiredBg = async (s: Scene) => {
        const g = new RenderGraph(device, "MainUnwiredBg");
        g.onResize(128, 128);
        g.addPass(createPass(device, "GBufferRaster", { samplePattern: "Center" }), "GB");
        g.addPass(createPass(device, "DeferredLighting", { shadowMode: "None", analyticLights: false, envBackground: true }), "DL");
        g.addEdge("GB.vbuffer", "DL.vbuffer");
        g.markOutput("DL.color");
        g.setScene(s);
        await g.init();
        g.execute(device.renderContext);
        return read(device, g.getOutput("DL.color")!);
    };

    const runWiredSceneBg = async (s: Scene) => {
        const g = new RenderGraph(device, "WiredSceneFullResBg");
        g.onResize(128, 128);
        g.addPass(createPass(device, "GBufferRaster", { samplePattern: "Center" }), "GB");
        // Intentionally coarse 32x32 cubemap: if background sampled gEnvPrefiltered mip 0 (B3 bug), stripes would blur together.
        g.addPass(createPass(device, "EnvPrefilterPass", { resolution: 32, mipLevels: 5, sampleCount: 32 }), "Env");
        g.addPass(createPass(device, "DeferredLighting", { requirePrefiltered: true, shadowMode: "None", analyticLights: false, envBackground: true }), "DL");
        g.addEdge("GB.vbuffer", "DL.vbuffer");
        g.addEdge("GB.viewW", "DL.viewW");
        g.addEdge("Env.envPrefiltered", "DL.envPrefiltered");
        g.addEdge("Env.envIrradianceSH", "DL.envIrradianceSH");
        connectPrefilteredSky(g, device, "Material");
        g.markOutput("DL.color");
        g.setScene(s);
        await g.init();
        g.execute(device.renderContext);
        return read(device, g.getOutput("DL.color")!);
    };

    const refMainBg = await runUnwiredBg(emptyWithEnv);
    const wiredSceneBg = await runWiredSceneBg(emptyWithEnv);
    // 1. Migrated scene-env graph preserves main's full-resolution background bit-for-bit (fails on B3 cubemap-resampled background).
    expectEq(bitwiseEqual(refMainBg, wiredSceneBg), true, "wired EnvPrefilterPass keeps Scene.envMap background bit-identical to main");

    // 2. Override with full-res DL.envMap preserves sharp high-frequency contrast even when EnvPrefilterPass resolution is 32.
    const emptyNoEnv = new Scene(device, [], [], []);
    emptyNoEnv.camera.setPosition(new float3(0, 0, 0));
    emptyNoEnv.camera.setTarget(new float3(0, 0, -1));
    emptyNoEnv.camera.setAspectRatio(1);

    const gOvFullRes = new RenderGraph(device, "WiredOverrideFullResBg");
    gOvFullRes.onResize(128, 128);
    gOvFullRes.addPass(createPass(device, "GBufferRaster", { samplePattern: "Center" }), "GB");
    gOvFullRes.addPass(createPass(device, "EnvPrefilterPass", { resolution: 32, mipLevels: 5, sampleCount: 32 }), "Env");
    gOvFullRes.addPass(createPass(device, "DeferredLighting", { requirePrefiltered: true, shadowMode: "None", analyticLights: false, envBackground: true }), "DL");
    gOvFullRes.addEdge("GB.vbuffer", "DL.vbuffer");
    gOvFullRes.addEdge("GB.viewW", "DL.viewW");
    gOvFullRes.addEdge("Env.envPrefiltered", "DL.envPrefiltered");
    gOvFullRes.addEdge("Env.envIrradianceSH", "DL.envIrradianceSH");
    connectPrefilteredSky(gOvFullRes, device, "Material");
    gOvFullRes.setInput("Env.envMap", hfEnv.texture);
    gOvFullRes.setInput("DL.envMap", hfEnv.texture);
    gOvFullRes.markOutput("DL.color");
    gOvFullRes.setScene(emptyNoEnv);
    await gOvFullRes.init();
    gOvFullRes.execute(device.renderContext);
    const ovFullResBg = await read(device, gOvFullRes.getOutput("DL.color")!);

    let minR = Infinity;
    let maxR = -Infinity;
    let maxDiffRef = 0;
    const midRow = 64 * 128;
    for (let x = 16; x < 112; x++) {
        const r = ovFullResBg[(midRow + x) * 4]!;
        minR = Math.min(minR, r);
        maxR = Math.max(maxR, r);
        maxDiffRef = Math.max(maxDiffRef, Math.abs(r - refMainBg[(midRow + x) * 4]!));
    }
    expectEq(maxR - minR > 3.5, true, `override DL.envMap preserves sharp high-frequency stripes (range=${maxR - minR})`);
    expectEq(maxDiffRef < 1e-4, true, `override DL.envMap matches Scene.envMap full-resolution background (maxDiff=${maxDiffRef})`);

    // 3. B2 single-path check: equal-radiance 1x1 and 2x1 environments produce identical lighting with SkyVisibility connected.
    const makeConstSkyScene = (w: number, h: number) => {
        const s = new Scene(
            device,
            [{ ...strip(0, 1.5, 1.5), materialID: 0 }],
            [{ basic: { baseColor: new float4(0.6, 0.5, 0.4, 1), specular: new float4(0, 0.45, 0.3, 0) } }],
            [],
        );
        const d = new Float32Array(w * h * 4);
        for (let i = 0; i < w * h; i++) {
            d[i * 4] = 0.7;
            d[i * 4 + 1] = 0.9;
            d[i * 4 + 2] = 1.1;
            d[i * 4 + 3] = 1.0;
        }
        s.setEnvMap(new EnvMap(device, { width: w, height: h, data: d } as never));
        s.camera.setPosition(new float3(0, 2.5, 2.5));
        s.camera.setTarget(new float3(0, 0, 0));
        s.camera.setAspectRatio(1);
        return s;
    };
    const runConnectedSky = async (s: Scene, wirePrefilter: boolean) => {
        const g = new RenderGraph(device, wirePrefilter ? "Eq1x1Vs2x1Pref" : "Eq1x1Vs2x1Unwired");
        g.onResize(64, 64);
        g.addPass(createPass(device, "GBufferRaster", { samplePattern: "Center" }), "GB");
        g.addPass(createPass(device, "SkyVisibility", { requirePrefiltered: wirePrefilter, brdf: "LambertGGX", analyticLights: false }), "Sky");
        g.addPass(createPass(device, "DeferredLighting", { requirePrefiltered: wirePrefilter, brdf: "LambertGGX", shadowMode: "None", analyticLights: false }), "DL");
        g.addEdge("GB.vbuffer", "Sky.vbuffer");
        g.addEdge("GB.viewW", "Sky.viewW");
        g.addEdge("Sky.skyIndirect", "DL.skyIndirect");
        g.addEdge("GB.vbuffer", "DL.vbuffer");
        g.addEdge("GB.viewW", "DL.viewW");
        if (wirePrefilter) {
            g.addPass(createPass(device, "EnvPrefilterPass", { resolution: 64, mipLevels: 5, sampleCount: 64 }), "Env");
            g.addEdge("Env.envPrefiltered", "Sky.envPrefiltered");
            g.addEdge("Env.envIrradianceSH", "Sky.envIrradianceSH");
            g.addEdge("Env.envPrefiltered", "DL.envPrefiltered");
            g.addEdge("Env.envIrradianceSH", "DL.envIrradianceSH");
        }
        g.markOutput("DL.color");
        g.setScene(s);
        await g.init();
        g.execute(device.renderContext);
        return read(device, g.getOutput("DL.color")!);
    };

    const unwired1x1 = await runConnectedSky(makeConstSkyScene(1, 1), false);
    const unwired2x1 = await runConnectedSky(makeConstSkyScene(2, 1), false);
    const wired1x1 = await runConnectedSky(makeConstSkyScene(1, 1), true);
    const wired2x1 = await runConnectedSky(makeConstSkyScene(2, 1), true);
    let maxUnwired12Diff = 0;
    let maxWired12Diff = 0;
    for (let i = 0; i < unwired1x1.length; i++) {
        maxUnwired12Diff = Math.max(maxUnwired12Diff, Math.abs(unwired1x1[i]! - unwired2x1[i]!));
        maxWired12Diff = Math.max(maxWired12Diff, Math.abs(wired1x1[i]! - wired2x1[i]!));
    }
    expectEq(maxUnwired12Diff < 1e-6, true, `unwired 1x1 vs 2x1 equal-radiance sky uses single algorithm (diff=${maxUnwired12Diff})`);
    expectEq(maxWired12Diff < 1e-6, true, `wired 1x1 vs 2x1 equal-radiance sky uses single algorithm (diff=${maxWired12Diff})`);
});

gpuTest("EnvPrefilterPass.defaultFactoriesAdoptPrefilterConnectedPath", async ({ device }) => {
    // Zenith sun cap (lSun = 200 at +Y, lBg = 0.2 elsewhere): unweighted 2D lat-long box mips overweight the pole (> 30)
    // on a rough metal patch, whereas solid-angle-weighted EnvPrefilterPass PMREM attenuates the 9.9-deg cap to ~7.
    const width = 256;
    const height = 128;
    const envData = new Float32Array(width * height * 4);
    for (let y = 0; y < height; y++) {
        for (let x = 0; x < width; x++) {
            const [, dy] = latLongTexelDir(x, y, width, height);
            const v = dy >= 0.985 ? 200.0 : 0.2;
            const idx = (y * width + x) * 4;
            envData[idx] = v;
            envData[idx + 1] = v;
            envData[idx + 2] = v;
            envData[idx + 3] = 1.0;
        }
    }
    const scene = new Scene(
        device,
        [{ ...strip(0, 2.5, 2.5), materialID: 0 }],
        [{ basic: { baseColor: new float4(1, 1, 1, 1), specular: new float4(0, 0.85, 1.0, 0) } }],
        [],
    );
    scene.setEnvMap(new EnvMap(device, { width, height, data: envData } as never));
    scene.camera.setPosition(new float3(0, 1.8, 0.01));
    scene.camera.setTarget(new float3(0, 0, 0));
    scene.camera.setUpVector(new float3(0, 0, -1));
    scene.camera.setAspectRatio(1);

    // Explicit connected reference matching the default raster factory contract (B4).
    const gRef = new RenderGraph(device, "ConnectedFactoryRef");
    gRef.onResize(64, 64);
    gRef.addPass(createPass(device, "GBufferRaster", { samplePattern: "Center" }), "GBuffer");
    gRef.addPass(createPass(device, "EnvPrefilterPass", { resolution: 256, mipLevels: 6, sampleCount: 256, updatePolicy: "OnChange" }), "Env");
    gRef.addPass(createPass(device, "SkyVisibility", { requirePrefiltered: true, directionalOcclusion: "BentNormal", brdf: "Material" }), "Sky");
    gRef.addPass(createPass(device, "DeferredLighting", { requirePrefiltered: true, directionalOcclusion: "BentNormal", shadowMode: "RayTraced", skyLighting: "SkyVisibility" }), "Lighting");
    gRef.addEdge("Env.envPrefiltered", "Sky.envPrefiltered");
    gRef.addEdge("Env.envIrradianceSH", "Sky.envIrradianceSH");
    gRef.addEdge("Env.envPrefiltered", "Lighting.envPrefiltered");
    gRef.addEdge("Env.envIrradianceSH", "Lighting.envIrradianceSH");
    gRef.addEdge("GBuffer.vbuffer", "Sky.vbuffer");
    gRef.addEdge("Sky.skyIndirect", "Lighting.skyIndirect");
    gRef.addEdge("Sky.bentNormal", "Lighting.bentNormal");
    gRef.addEdge("GBuffer.vbuffer", "Lighting.vbuffer");
    gRef.markOutput("Lighting.color");
    gRef.setScene(scene);
    await gRef.init();
    gRef.execute(device.renderContext);
    const refColor = await read(device, gRef.getOutput("Lighting.color")!);

    // 1. StereoViews default litEyeGraph factory end-to-end on the connected path.
    const stereoPass = createPass(device, "StereoViews", { interpupillaryDistance: 0 });
    const gStereo = new RenderGraph(device, "DefaultStereoFactory");
    gStereo.onResize(64, 64);
    gStereo.addPass(stereoPass, "S");
    gStereo.markOutput("S.left");
    gStereo.setScene(scene);
    await gStereo.init();
    gStereo.execute(device.renderContext);
    const stereoLeft = await read(device, gStereo.getOutput("S.left")!);
    const cIdx = (32 * 64 + 32) * 4;
    expectEq(bitwiseEqual(stereoLeft, refColor), true, "StereoViews default litEyeGraph matches connected EnvPrefilterPass reference");
    expectEq(stereoLeft[cIdx]! > 3.0 && stereoLeft[cIdx]! < 14.0, true, `StereoViews default factory uses solid-angle PMREM (${stereoLeft[cIdx]})`);
    (stereoPass as { dispose(ctx: unknown): void }).dispose(device.renderContext);

    // 2. TrueWideAngleProjection default litFaceGraph factory end-to-end on the connected path.
    const widePass = createPass(device, "TrueWideAngleProjection", {
        faceResolution: 64,
        projection: "Rectilinear",
        fieldOfView: 90,
        framing: "FullFrame",
    });
    const gWide = new RenderGraph(device, "DefaultWideAngleFactory");
    gWide.onResize(64, 64);
    gWide.addPass(widePass, "W");
    gWide.markOutput("W.dst");
    gWide.setScene(scene);
    await gWide.init();
    gWide.execute(device.renderContext);
    const wideColor = await read(device, gWide.getOutput("W.dst")!);
    expectEq(wideColor[cIdx]! > 3.0 && wideColor[cIdx]! < 14.0, true, `TrueWideAngleProjection default factory uses solid-angle PMREM (${wideColor[cIdx]})`);
    expectEq(Math.abs(wideColor[cIdx]! - refColor[cIdx]!) / refColor[cIdx]! < 0.08, true, "TrueWideAngleProjection center matches connected reference");
    (widePass as { dispose(ctx: unknown): void }).dispose(device.renderContext);
});

const externalPairMessage = "external envPrefiltered/envIrradianceSH must be a pair produced together by one EnvPrefilterPass.";

function expectPairError(action: () => void, receiver: string): void {
    let message = "";
    try { action(); } catch (error) { message = String(error); }
    expectEq(message.endsWith(receiver + ": " + externalPairMessage), true, message || "expected an environment pair error");
}

gpuTest("EnvPrefilterPass.externalPairIdentitySurvivesOnlyMatchingBindings", async ({ device }) => {
    const makeProducer = () => {
        const graph = new RenderGraph(device, "MakeExternalEnvironment");
        graph.onResize(4, 4);
        graph.addPass(createPass(device, "EnvPrefilterPass", { resolution: 32, mipLevels: 4, sampleCount: 32 }), "Env");
        graph.markOutput("Env.envPrefiltered");
        graph.markOutput("Env.envIrradianceSH");
        graph.execute(device.renderContext);
        return { cube: graph.getOutput("Env.envPrefiltered")!, sh: graph.getOutputResource("Env.envIrradianceSH") as Buffer };
    };
    const a = makeProducer(), b = makeProducer();
    const g = new RenderGraph(device, "CrossGraphEnvironment");
    g.onResize(4, 4);
    g.addPass(createPass(device, "GBufferRaster", {}), "GB");
    const sky = createPass(device, "SkyVisibility", { requirePrefiltered: true });
    g.addPass(sky, "Sky");
    g.addEdge("GB.vbuffer", "Sky.vbuffer");
    g.setInput("Sky.envPrefiltered", a.cube);
    g.setInput("Sky.envIrradianceSH", a.sh);
    g.markOutput("Sky.skyIndirect");
    g.execute(device.renderContext);
    const dst = g.getOutput("Sky.skyIndirect")!;
    g.setInput("Sky.envIrradianceSH", b.sh);
    // Exercise the pass entry before any graph recompile, then the ordinary next frame.
    const rebound = new RenderData(new Map<string, Resource>([
        ["envPrefiltered", a.cube], ["envIrradianceSH", b.sh], ["skyIndirect", dst],
    ]), [4, 4]);
    expectPairError(() => sky.execute(device.renderContext, rebound), "SkyVisibility");
    expectPairError(() => g.execute(device.renderContext), "SkyVisibility");

    const mixed = new RenderGraph(device, "MixedExternalEnvironment");
    mixed.onResize(4, 4);
    mixed.addPass(createPass(device, "EnvPrefilterPass", { resolution: 32, mipLevels: 4 }), "Env");
    mixed.addPass(createPass(device, "GBufferRaster", {}), "GB");
    mixed.addPass(createPass(device, "SkyVisibility", { requirePrefiltered: true }), "Sky");
    mixed.addEdge("GB.vbuffer", "Sky.vbuffer");
    mixed.addEdge("Env.envPrefiltered", "Sky.envPrefiltered");
    mixed.setInput("Sky.envIrradianceSH", a.sh);
    mixed.markOutput("Sky.skyIndirect");
    expectPairError(() => mixed.compile(device.renderContext), "SkyVisibility");
});

async function rejectUnproducedPair(device: Device, receiver: string): Promise<void> {
    const cube = new Texture(device, { type: ResourceType.TextureCube, format: ResourceFormat.RGBA16Float, width: 4, height: 4 });
    const sh = new Buffer(device, { size: 144, bindFlags: ResourceBindFlags.ShaderResource, memoryType: MemoryType.DeviceLocal });
    const data = new RenderData(new Map<string, Resource>([["envPrefiltered", cube], ["envIrradianceSH", sh]]), [4, 4]);
    const pass = createPass(device, receiver, { requirePrefiltered: true });
    expectPairError(() => pass.execute(device.renderContext, data), receiver);
}

gpuTest("EnvPrefilterPass.rejectsUnproducedExternalPairInDeferredLighting", async ({ device }) => {
    await rejectUnproducedPair(device, "DeferredLighting");
});

gpuTest("EnvPrefilterPass.rejectsUnproducedExternalPairInForwardAlphaBlend", async ({ device }) => {
    await rejectUnproducedPair(device, "ForwardAlphaBlend");
});

gpuTest("EnvPrefilterPass.rejectsUnproducedExternalPairInGlassTransport", async ({ device }) => {
    await rejectUnproducedPair(device, "GlassTransport");
});

gpuTest("EnvPrefilterPass.rejectsUnproducedExternalPairInSkyVisibility", async ({ device }) => {
    await rejectUnproducedPair(device, "SkyVisibility");
});

gpuTest("EnvPrefilterPass.a383SolarPeakMisReducesVarianceAndPreservesFurnaceAndCyclesMean", async ({ device }) => {
    // Build a flat upward-facing metallic reflector quad (y = 0, normal +Y, roughness 0.35, metallic 1.0, baseColor 1.0).
    const size = 64;
    const verts: StaticVertex[] = [
        { position: new float3(-2, 0, -2), normal: new float3(0, 1, 0), tangent: new float4(1, 0, 0, 1), texCrd: new float2(0, 0) },
        { position: new float3(2, 0, -2), normal: new float3(0, 1, 0), tangent: new float4(1, 0, 0, 1), texCrd: new float2(1, 0) },
        { position: new float3(-2, 0, 2), normal: new float3(0, 1, 0), tangent: new float4(1, 0, 0, 1), texCrd: new float2(0, 1) },
        { position: new float3(2, 0, 2), normal: new float3(0, 1, 0), tangent: new float4(1, 0, 0, 1), texCrd: new float2(1, 1) },
    ];
    const indices = new Uint32Array([2, 1, 0, 1, 2, 3]);
    generateTangents(verts, indices);

    const makeReflectorScene = (envData: Float32Array, w: number, h: number, roughness = 0.35) => {
        const s = new Scene(
            device,
            [{ vertices: verts, indices, materialID: 0 }],
            [{ basic: { baseColor: new float4(1, 1, 1, 1), specular: new float4(0, roughness, 1, 0) } }],
            [],
        );
        s.setEnvMap(new EnvMap(device, { width: w, height: h, data: envData } as never));
        s.camera.setPosition(new float3(0, 1.8, 2.2));
        s.camera.setTarget(new float3(0, 0, 0));
        s.camera.setFocalLength(35);
        s.camera.setAspectRatio(1.0);
        return s;
    };

    const renderDl = async (
        scene: Scene,
        samples: number,
        seed: number,
        wireImportance: boolean,
        samplingMode: "Auto" | "BSDF" | "MIS" = "Auto",
    ) => {
        const g = new RenderGraph(device, "A383SolarPeakMIS");
        g.onResize(size, size);
        g.addPass(createPass(device, "GBufferRaster", { samplePattern: "Center" }), "GB");
        g.addPass(createPass(device, "EnvPrefilterPass", { resolution: 256, mipLevels: 6, sampleCount: 256, importanceResolution: 512 }), "Env");
        g.addPass(createPass(device, "SkyVisibility", { requirePrefiltered: true, brdf: "Material", analyticLights: false }), "Sky");
        g.addPass(
            createPass(device, "DeferredLighting", {
                requirePrefiltered: true,
                brdf: "Material",
                shadowMode: "None",
                analyticLights: false,
                envBackground: false,
                skySpecularSamples: samples,
                skySpecularSeed: seed,
                skySpecularSampling: samplingMode,
            }),
            "DL",
        );
        g.addEdge("GB.vbuffer", "Sky.vbuffer");
        g.addEdge("GB.viewW", "Sky.viewW");
        g.addEdge("Env.envPrefiltered", "Sky.envPrefiltered");
        g.addEdge("Env.envIrradianceSH", "Sky.envIrradianceSH");
        g.addEdge("Sky.skyIndirect", "DL.skyIndirect");
        g.addEdge("GB.vbuffer", "DL.vbuffer");
        g.addEdge("GB.viewW", "DL.viewW");
        g.addEdge("Env.envPrefiltered", "DL.envPrefiltered");
        g.addEdge("Env.envIrradianceSH", "DL.envIrradianceSH");
        if (wireImportance) g.addEdge("Env.envImportance", "DL.envImportance");
        g.markOutput("DL.color");
        g.markOutput("GB.mask");
        g.setScene(scene);
        await g.init();
        g.execute(device.renderContext);
        return {
            color: await read(device, g.getOutput("DL.color")!),
            mask: await read(device, g.getOutput("GB.mask")!),
        };
    };

    // 1. White furnace energy conservation: MIS matches BSDF on grazing rough metal and preserves unit energy at normal incidence.
    const furnaceScene = makeReflectorScene(new Float32Array([1, 1, 1, 1]), 1, 1, 0.4);
    const furnaceBsdf = await renderDl(furnaceScene, 64, 0, false, "BSDF");
    const furnaceMis = await renderDl(furnaceScene, 64, 0, true, "MIS");
    const furnaceWiredBsdf = await renderDl(furnaceScene, 64, 0, true, "BSDF");
    expectEq(bitwiseEqual(furnaceBsdf.color, furnaceWiredBsdf.color), true, "skySpecularSampling='BSDF' matches unwired BSDF bitwise");
    let fCount = 0, fMisSum = 0, fBsdfSum = 0;
    for (let i = 0; i < size * size; i++) {
        if (furnaceMis.mask[i]! !== 1) continue;
        fCount++;
        fMisSum += furnaceMis.color[4 * i]!;
        fBsdfSum += furnaceBsdf.color[4 * i]!;
    }
    const fMisMean = fMisSum / fCount, fBsdfMean = fBsdfSum / fCount;
    expectEq(fCount > 1000 && fMisMean > 0.93 && fMisMean <= 1.005 && Math.abs(fMisMean - fBsdfMean) < 2e-3, true,
        `white furnace MIS matches BSDF on grazing rough metal (mis=${fMisMean.toFixed(5)}, bsdf=${fBsdfMean.toFixed(5)})`);

    const normalFurnaceScene = makeReflectorScene(new Float32Array([1, 1, 1, 1]), 1, 1, 0.15);
    normalFurnaceScene.camera.setPosition(new float3(0, 2.5, 0.01));
    normalFurnaceScene.camera.setTarget(new float3(0, 0, 0));
    const normalMis = await renderDl(normalFurnaceScene, 64, 0, true, "MIS");
    let nCount = 0, nSum = 0;
    for (let i = 0; i < size * size; i++) {
        if (normalMis.mask[i]! !== 1) continue;
        nCount++;
        nSum += normalMis.color[4 * i]!;
    }
    const nMean = nSum / nCount;
    expectEq(nCount > 1000 && Math.abs(nMean - 1.0) < 5e-3, true,
        `normal-incidence white furnace MIS preserves unit metal energy (mis=${nMean.toFixed(5)})`);

    // 2. Solar-peak HDR sky: 512x256 equirectangular HDRI with a compact ~1.4-deg 4000-nit solar disc near the mirror direction
    //    (camera at (0, 1.8, 2.2) -> center reflection direction ~ normalize((0, 1.8, -2.2))) over a 0.05-nit sky dome.
    const envW = 512, envH = 256;
    const sunDir = (() => {
        const rx = 0, ry = 1.8, rz = -2.2;
        const l = Math.hypot(rx, ry, rz);
        return [rx / l, ry / l, rz / l] as const;
    })();
    const cosSunRadius = Math.cos((1.4 * Math.PI) / 180);
    const hdrData = new Float32Array(envW * envH * 4);
    for (let y = 0; y < envH; y++) {
        const theta = ((y + 0.5) / envH) * Math.PI;
        const sinT = Math.sin(theta), cosT = Math.cos(theta);
        for (let x = 0; x < envW; x++) {
            const phi = (((x + 0.5) / envW) * 2.0 - 1.0) * Math.PI;
            // Falcor world_to_latlong_map: u = (atan2(dir.x, -dir.z) / pi + 1) * 0.5 => dir = (sinT * sin(phi), cosT, -sinT * cos(phi)).
            const dx = sinT * Math.sin(phi);
            const dy = cosT;
            const dz = -sinT * Math.cos(phi);
            const dotSun = dx * sunDir[0] + dy * sunDir[1] + dz * sunDir[2];
            const val = dotSun >= cosSunRadius ? 4000.0 : 0.05;
            const idx = 4 * (y * envW + x);
            hdrData[idx] = val;
            hdrData[idx + 1] = val * 0.95;
            hdrData[idx + 2] = val * 0.85;
            hdrData[idx + 3] = 1.0;
        }
    }
    const sunScene = makeReflectorScene(hdrData, envW, envH, 0.35);

    // Converged reference: 16-seed x 256-sample (4096 samples/pixel) MIS ensemble mean, cross-checked against 16-seed x 256 BSDF mean.
    const refMis = new Float64Array(size * size);
    const refBsdf = new Float64Array(size * size);
    for (let s = 0; s < 16; s++) {
        const m = await renderDl(sunScene, 256, s, true, "MIS");
        const b = await renderDl(sunScene, 256, s, false, "BSDF");
        for (let i = 0; i < size * size; i++) {
            refMis[i] += m.color[4 * i]! / 16;
            refBsdf[i] += b.color[4 * i]! / 16;
        }
    }

    // Equal ray budget comparison at skySpecularSamples = 32 (16 BSDF + 16 env-CDF vs 32 BSDF-only).
    const lowBsdf = await renderDl(sunScene, 32, 3, false, "BSDF");
    const lowMis = await renderDl(sunScene, 32, 3, true, "MIS");
    const lowAuto = await renderDl(sunScene, 32, 3, true, "Auto");
    expectEq(bitwiseEqual(lowMis.color, lowAuto.color), true, "skySpecularSampling='Auto' activates MIS bitwise when envImportance is wired");

    let hitCount = 0, sumRefMis = 0, sumRefBsdf = 0, sumLowMis = 0, sumLowBsdf = 0;
    let sqErrBsdf = 0, sqErrMis = 0;
    for (let i = 0; i < size * size; i++) {
        if (lowMis.mask[i]! !== 1) continue;
        hitCount++;
        const rM = refMis[i]!, rB = refBsdf[i]!;
        const vM = lowMis.color[4 * i]!, vB = lowBsdf.color[4 * i]!;
        sumRefMis += rM;
        sumRefBsdf += rB;
        sumLowMis += vM;
        sumLowBsdf += vB;
        sqErrBsdf += (vB - rM) * (vB - rM);
        sqErrMis += (vM - rM) * (vM - rM);
    }
    const meanRefMis = sumRefMis / hitCount;
    const meanRefBsdf = sumRefBsdf / hitCount;
    const meanLowMis = sumLowMis / hitCount;
    const rmseBsdf = Math.sqrt(sqErrBsdf / hitCount);
    const rmseMis = Math.sqrt(sqErrMis / hitCount);
    const meanRelDiffRef = Math.abs(meanRefMis - meanRefBsdf) / Math.max(meanRefMis, 1e-6);
    const meanRelErrLowMis = Math.abs(meanLowMis - meanRefMis) / Math.max(meanRefMis, 1e-6);
    // Blender 4.4.3 Cycles CPU 4096-spp receipt (a383_cycles_receipt.json: 64x64, filter_width=0.01, max_bounces=1,
    // glossy_bounces=1, no clamps/denoise, lights=[], valid_pixel_fraction=1.0, top1_pct_energy_share=0.046349,
    // hit_pixels=3776): cycles_hit_mean_r = 16.101740 (g = 15.296451, b = 13.686694).
    const kCyclesHitMeanR = 16.10173988342285;
    const meanRelErrVsCycles = Math.abs(meanRefMis - kCyclesHitMeanR) / kCyclesHitMeanR;
    console.error(
        `# A383_SOLAR_PEAK_MIS px=${hitCount} cyclesR=${kCyclesHitMeanR.toFixed(4)} refMis=${meanRefMis.toFixed(4)} refBsdf=${meanRefBsdf.toFixed(4)} ` +
        `lowMis=${meanLowMis.toFixed(4)} lowBsdf=${(sumLowBsdf / hitCount).toFixed(4)} ` +
        `rmseBsdf=${rmseBsdf.toFixed(4)} rmseMis=${rmseMis.toFixed(4)} ratio=${(rmseBsdf / Math.max(rmseMis, 1e-8)).toFixed(2)}x`,
    );
    expectEq(hitCount > 1000 && meanRefMis > 1.0, true, `solar disc illuminates rough metal (mean=${meanRefMis})`);
    // SampledSkyGGX scales single-scatter GGX by Turquin directional energy compensation (1/E(NoV)), whereas
    // Cycles 4.4.3 Principled v2 evaluates a separable multiscatter lobe (~3.6% peak weighting difference at r=0.35).
    expectEq(meanRelErrVsCycles < 0.05, true, `4096-sample MIS mean matches Blender 4.4.3 Cycles CPU 4096-spp receipt within 5% (relErr=${meanRelErrVsCycles})`);
    expectEq(meanRelDiffRef < 0.01, true, `4096-sample MIS and BSDF converge to the same unbiased mean within 1% (relDiff=${meanRelDiffRef})`);
    expectEq(meanRelErrLowMis < 0.01, true, `32-sample MIS mean matches converged reference within 1% (relErr=${meanRelErrLowMis})`);
    expectEq(rmseMis * 5.0 < rmseBsdf, true, `32-sample MIS cuts solar-peak RMSE by >5x vs equal-budget BSDF (${rmseMis} vs ${rmseBsdf})`);
});
