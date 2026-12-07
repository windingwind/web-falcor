/**
 * A405 (G71): GPU tests for the pre-lighting SurfaceWetness node shared by both DeferredLighting (raster)
 * and PathTracer (PT).
 */
import { EnvMap, LightType, RenderGraph, Scene, createPass, float2, float3, float4, generateTangents, type Device, type StaticVertex } from "@web-falcor/falcor";
import "@web-falcor/render-passes";
import { gpuTest, expectEq } from "../harness/registry.js";

const size = 64;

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

function makeFloorScene(device: Device, withRoof = false): Scene {
    const meshes: { vertices: StaticVertex[]; indices: Uint32Array; materialID: number }[] = [
        { ...quad(0, 0, 0, 3.0), materialID: 0 },
    ];
    const mats = [
        { basic: { baseColor: new float4(0.6, 0.55, 0.5, 1), specular: new float4(0, 0.7, 0, 0) } },
    ];
    if (withRoof) {
        meshes.push({ ...quad(-0.8, 1.2, 0, 0.8), materialID: 1 });
        mats.push({ basic: { baseColor: new float4(0.2, 0.2, 0.2, 1), specular: new float4(0, 0.9, 0, 0) } });
    }
    const scene = new Scene(device, meshes, mats, [
        { type: LightType.Directional, dirW: new float3(0.0, -0.7071, 0.7071), intensity: new float3(4, 4, 4) },
    ]);
    scene.setEnvMap(new EnvMap(device, { width: 1, height: 1, data: new Float32Array([0.3, 0.35, 0.45, 1]) }));
    scene.camera.setPosition(new float3(0, 1.5, 2.2));
    scene.camera.setTarget(new float3(0, 0, -0.5));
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

async function renderRaster(device: Device, scene: Scene, wetProps: Record<string, unknown> | null): Promise<{ color: Float32Array; diffuse: Float32Array; specular: Float32Array }> {
    const g = new RenderGraph(device, "SurfaceWetnessRaster");
    g.onResize(size, size);
    g.addPass(createPass(device, "GBufferRaster", { samplePattern: "Center" }), "GB");
    if (wetProps !== null) {
        g.addPass(createPass(device, "SurfaceWetness", wetProps), "Wet");
        g.addEdge("GB.vbuffer", "Wet.vbuffer");
        g.addEdge("GB.viewW", "Wet.viewW");
    }
    g.addPass(createPass(device, "DeferredLighting", { brdf: "LambertGGX", shadowMode: "RayTraced" }), "L");
    g.addEdge("GB.vbuffer", "L.vbuffer");
    g.addEdge("GB.viewW", "L.viewW");
    if (wetProps !== null) {
        g.addEdge("Wet.wetnessMap", "L.wetnessMap");
        g.addEdge("Wet.wetNormal", "L.wetNormal");
    }
    g.markOutput("L.color");
    g.markOutput("L.diffuse");
    g.markOutput("L.specular");
    g.setScene(scene);
    await g.init();
    g.compile(device.renderContext);
    g.execute(device.renderContext);
    const read = async (name: string) => new Float32Array((await device.renderContext.readTextureSubresource(g.getOutput(name)!)).buffer);
    return { color: await read("L.color"), diffuse: await read("L.diffuse"), specular: await read("L.specular") };
}

async function renderPT(device: Device, scene: Scene, wetProps: Record<string, unknown> | null): Promise<Float32Array> {
    const g = new RenderGraph(device, "SurfaceWetnessPT");
    g.onResize(size, size);
    g.addPass(createPass(device, "VBufferRT", { samplePattern: "Center" }), "V");
    if (wetProps !== null) {
        g.addPass(createPass(device, "SurfaceWetness", wetProps), "Wet");
        g.addEdge("V.vbuffer", "Wet.vbuffer");
    }
    g.addPass(createPass(device, "PathTracer", { samplesPerPixel: 4, maxSurfaceBounces: 2, fixedSeed: 1 }), "PT");
    g.addEdge("V.vbuffer", "PT.vbuffer");
    if (wetProps !== null) {
        g.addEdge("Wet.wetnessMap", "PT.wetnessMap");
        g.addEdge("Wet.wetNormal", "PT.wetNormal");
    }
    g.markOutput("PT.color");
    g.setScene(scene);
    await g.init();
    g.compile(device.renderContext);
    g.execute(device.renderContext);
    return new Float32Array((await device.renderContext.readTextureSubresource(g.getOutput("PT.color")!)).buffer);
}

gpuTest("SurfaceWetness.dryIsBitwiseIdentityOnRasterAndPathTracer", async ({ device }) => {
    const scene = makeFloorScene(device);
    const dryProps = { wetness: 0, puddleCoverage: 0 };
    const rUnwired = await renderRaster(device, scene, null);
    const rDry = await renderRaster(device, scene, dryProps);
    expectEq(bitwiseDiff(rUnwired.color, rDry.color), 0, "raster: dry SurfaceWetness matches unwired bitwise");

    const ptUnwired = await renderPT(device, scene, null);
    const ptDry = await renderPT(device, scene, dryProps);
    expectEq(bitwiseDiff(ptUnwired, ptDry), 0, "PathTracer: dry SurfaceWetness matches unwired bitwise");
});

gpuTest("SurfaceWetness.darkensDiffuseAndSharpensHighlightInRasterAndPT", async ({ device }) => {
    const scene = makeFloorScene(device);
    const wetProps = { wetness: 1.0, darkening: 0.5, gloss: 0.85, puddleCoverage: 0 };
    const rDry = await renderRaster(device, scene, null);
    const rWet = await renderRaster(device, scene, wetProps);
    const ptDry = await renderPT(device, scene, null);
    const ptWet = await renderPT(device, scene, wetProps);

    // Raster: diffuse darkens by ~50%, direct specular peak sharpens.
    // PathTracer: off-highlight floor darkens by ~50%, on-highlight peak sharpens.
    let diffDry = 0, diffWet = 0, maxSpecDry = 0, maxSpecWet = 0;
    let ptOffDry = 0, ptOffWet = 0, ptMaxDry = 0, ptMaxWet = 0;
    for (let y = size / 2; y < size - 8; y++) {
        for (let x = 16; x < size - 16; x++) {
            const j = (y * size + x) * 4;
            diffDry += rDry.diffuse[j]!;
            diffWet += rWet.diffuse[j]!;
            maxSpecDry = Math.max(maxSpecDry, rDry.specular[j]!);
            maxSpecWet = Math.max(maxSpecWet, rWet.specular[j]!);
            ptMaxDry = Math.max(ptMaxDry, ptDry[j]!);
            ptMaxWet = Math.max(ptMaxWet, ptWet[j]!);
        }
        for (let x = 4; x < 14; x++) {
            const j = (y * size + x) * 4;
            ptOffDry += ptDry[j]!;
            ptOffWet += ptWet[j]!;
        }
    }
    const diffRatio = diffWet / Math.max(diffDry, 1e-6);
    const ptOffRatio = ptOffWet / Math.max(ptOffDry, 1e-6);
    console.error(`# a405-wet: diffRatio=${diffRatio.toFixed(3)} maxSpec=${maxSpecDry.toFixed(3)}->${maxSpecWet.toFixed(3)} ptOffRatio=${ptOffRatio.toFixed(3)} ptMax=${ptMaxDry.toFixed(3)}->${ptMaxWet.toFixed(3)}`);
    expectEq(diffRatio > 0.45 && diffRatio < 0.55, true, `raster diffuse darkened by ~50% (${diffRatio})`);
    expectEq(maxSpecWet > maxSpecDry * 1.5, true, `raster direct highlight sharpened (${maxSpecWet} > ${maxSpecDry * 1.5})`);
    expectEq(ptOffRatio > 0.4 && ptOffRatio < 0.7, true, `PathTracer off-highlight floor darkened (${ptOffRatio})`);
    expectEq(ptMaxWet > ptMaxDry * 1.5, true, `PathTracer direct highlight sharpened (${ptMaxWet} > ${ptMaxDry * 1.5})`);
});

gpuTest("SurfaceWetness.puddlesAndRipplesAnimateInRasterAndPT", async ({ device }) => {
    const scene = makeFloorScene(device);
    const p0 = { wetness: 1.0, puddleCoverage: 1.0, puddleRoughness: 0.02, rippleStrength: 2.0, time: 0.0, seed: 3 };
    const p1 = { ...p0, time: 0.35 };
    const r0 = await renderRaster(device, scene, p0);
    const r1 = await renderRaster(device, scene, p1);
    const pt0 = await renderPT(device, scene, p0);
    const pt1 = await renderPT(device, scene, p1);
    expectEq(r0.color.every(Number.isFinite) && r1.color.every(Number.isFinite), true, "raster puddle outputs finite");
    expectEq(pt0.every(Number.isFinite) && pt1.every(Number.isFinite), true, "PT puddle outputs finite");
    expectEq(bitwiseDiff(r0.color, r1.color) > 100, true, "raster puddles respond to ripple time");
    expectEq(bitwiseDiff(pt0, pt1) > 100, true, "PathTracer puddles respond to ripple time");
});
