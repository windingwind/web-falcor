/**
 * A435 (G71 / RAIN-c): GPU tests for scene-lit RainLayer streaks (direct analytic lights with Henyey-Greenstein
 * Mie forward scattering + EnvPrefilterPass.envIrradianceSH sky ambient) and FrameClock-synchronized
 * pre-lighting SurfaceWetness + RainLayer end-to-end.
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
    type AnalyticLight,
    type Device,
    type StaticVertex,
} from "@web-falcor/falcor";
import "@web-falcor/render-passes";
import { gpuTest, expectEq } from "../harness/registry.js";

const kSize = 64;

function floorQuad(): { vertices: StaticVertex[]; indices: Uint32Array } {
    const n = new float3(0, 1, 0);
    const t0 = new float4(0, 0, 0, 0);
    const h = 6;
    const vertices: StaticVertex[] = [
        { position: new float3(-h, 0, -h), normal: n, tangent: t0, texCrd: new float2(0, 0) },
        { position: new float3(h, 0, -h), normal: n, tangent: t0, texCrd: new float2(1, 0) },
        { position: new float3(-h, 0, h), normal: n, tangent: t0, texCrd: new float2(0, 1) },
        { position: new float3(h, 0, h), normal: n, tangent: t0, texCrd: new float2(1, 1) },
    ];
    const indices = new Uint32Array([0, 2, 1, 1, 2, 3]);
    generateTangents(vertices, indices);
    return { vertices, indices };
}

function makeScene(device: Device, lights: AnalyticLight[], envRgb?: [number, number, number]): Scene {
    const meshes = [{ ...floorQuad(), materialID: 0 }];
    const mats = [{ basic: { baseColor: new float4(0.5, 0.5, 0.5, 1), specular: new float4(0, 0.65, 0, 0) } }];
    const scene = new Scene(device, meshes, mats, lights);
    if (envRgb) {
        scene.setEnvMap(new EnvMap(device, { width: 1, height: 1, data: new Float32Array([envRgb[0], envRgb[1], envRgb[2], 1]) }));
    }
    scene.camera.setPosition(new float3(0, 1.5, 4.0));
    scene.camera.setTarget(new float3(0, 1.2, 0.0));
    scene.camera.setAspectRatio(1);
    return scene;
}

function channelMeans(rgba: Float32Array): { r: number; g: number; b: number; a: number; litPx: number } {
    let r = 0, g = 0, b = 0, a = 0, litPx = 0;
    const n = rgba.length / 4;
    for (let i = 0; i < n; i++) {
        const cr = rgba[4 * i]!, cg = rgba[4 * i + 1]!, cb = rgba[4 * i + 2]!, ca = rgba[4 * i + 3]!;
        r += cr;
        g += cg;
        b += cb;
        a += ca;
        if (ca > 1e-4) litPx++;
    }
    return { r: r / n, g: g / n, b: b / n, a: a / n, litPx };
}

async function runRainOnly(
    device: Device,
    scene: Scene,
    rainProps: Record<string, unknown>,
    wireEnvSH = false,
): Promise<Float32Array> {
    const g = new RenderGraph(device, "A435RainOnly");
    g.onResize(kSize, kSize);
    if (wireEnvSH) {
        g.addPass(createPass(device, "EnvPrefilterPass", {}), "Env");
    }
    g.addPass(createPass(device, "RainLayer", rainProps), "Rain");
    if (wireEnvSH) {
        g.addEdge("Env.envIrradianceSH", "Rain.envIrradianceSH");
    }
    g.markOutput("Rain.color");
    g.setScene(scene);
    await g.init();
    g.compile(device.renderContext);
    g.execute(device.renderContext);
    return new Float32Array((await device.renderContext.readTextureSubresource(g.getOutput("Rain.color")!)).buffer);
}

const kSceneRainBase = {
    lightingMode: "Scene",
    count: 14000,
    seed: 7,
    box: 6,
    speed: 8,
    exposure: 0.025,
    width: 1.5,
    colour: [1, 1, 1],
    intensity: 1,
    opacity: 0.6,
    scatterAnisotropy: 0.72,
    ambientScale: 1.0,
    directScale: 1.0,
    time: 0.25,
};

gpuTest("RainLayer.sceneLightingRespondsToLightsPhaseAndEnvSH", async ({ device }) => {
    // 1. Dark scene (no lights, no envSH): streaks have alpha coverage but zero RGB (no glow in the dark).
    const darkScene = makeScene(device, []);
    const darkStats = channelMeans(await runRainOnly(device, darkScene, kSceneRainBase, false));
    expectEq(darkStats.litPx > 50, true, `dark scene still draws rain coverage (got ${darkStats.litPx} px)`);
    expectEq(darkStats.r < 1e-5 && darkStats.g < 1e-5 && darkStats.b < 1e-5, true, `dark scene rain RGB must be black (got ${darkStats.r}, ${darkStats.g}, ${darkStats.b})`);

    // 2. Red point light behind rain (backlit: forward Mie scattering) vs behind camera (frontlit: backscattering).
    const backlitScene = makeScene(device, [
        { type: LightType.Point, posW: new float3(0, 1.5, -1.0), intensity: new float3(80, 0, 0) },
    ]);
    const backStats = channelMeans(await runRainOnly(device, backlitScene, kSceneRainBase, false));
    expectEq(backStats.r > 0.02, true, `backlit red light lights streaks red (got r=${backStats.r})`);
    expectEq(backStats.g < 1e-4 && backStats.b < 1e-4, true, `backlit red light keeps g/b zero (got g=${backStats.g}, b=${backStats.b})`);

    const frontlitScene = makeScene(device, [
        { type: LightType.Point, posW: new float3(0, 1.5, 6.5), intensity: new float3(80, 0, 0) },
    ]);
    const frontStats = channelMeans(await runRainOnly(device, frontlitScene, kSceneRainBase, false));
    expectEq(frontStats.r > 1e-4, true, `frontlit red light produces non-zero backscatter (got r=${frontStats.r})`);
    expectEq(
        backStats.r > frontStats.r * 2.0,
        true,
        `Henyey-Greenstein forward scattering makes backlit streaks brighter than frontlit (back=${backStats.r}, front=${frontStats.r})`,
    );

    // 3. Blue uniform sky via EnvPrefilterPass.envIrradianceSH (no direct lights): streaks tint blue.
    const skyScene = makeScene(device, [], [0, 0, 2.0]);
    const skyStats = channelMeans(await runRainOnly(device, skyScene, kSceneRainBase, true));
    expectEq(skyStats.b > 0.02, true, `envIrradianceSH blue sky lights streaks blue (got b=${skyStats.b})`);
    expectEq(skyStats.r < 1e-4 && skyStats.g < 1e-4, true, `envIrradianceSH blue sky keeps r/g zero (got r=${skyStats.r}, g=${skyStats.g})`);
});

gpuTest("SurfaceWetness.frameClockDrivesWetRipplesAndSceneLitRainInSync", async ({ device }) => {
    const scene = makeScene(
        device,
        [{ type: LightType.Directional, dirW: new float3(0, -0.7, -0.7), intensity: new float3(3.5, 3.2, 3.0) }],
        [0.2, 0.25, 0.35],
    );
    scene.camera.setPosition(new float3(0, 1.5, 2.5));
    scene.camera.setTarget(new float3(0, 0.0, -0.5));

    const runAtFrame = async (frameIndex: number) => {
        const g = new RenderGraph(device, `A435G71Sync_${frameIndex}`);
        g.onResize(kSize, kSize);
        g.addPass(createPass(device, "FrameClock", { frameIndex, frameRate: 20 }), "Clock");
        g.addPass(createPass(device, "EnvPrefilterPass", {}), "Env");
        g.addPass(createPass(device, "GBufferRaster", { samplePattern: "Center" }), "GB");
        g.addPass(
            createPass(device, "SurfaceWetness", {
                wetness: 0.9,
                puddleCoverage: 0.85,
                rippleStrength: 1.5,
                rippleRate: 1.2,
                time: 0,
            }),
            "Wet",
        );
        g.addPass(createPass(device, "DeferredLighting", { brdf: "LambertGGX", shadowMode: "RayTraced" }), "Lit");
        g.addPass(createPass(device, "RainLayer", { ...kSceneRainBase, time: 0 }), "Rain");
        g.addPass(createPass(device, "DepthComposite", {}), "Comp");

        g.addEdge("Clock.clock", "Wet.clock");
        g.addEdge("Clock.clock", "Rain.clock");
        g.addEdge("GB.vbuffer", "Wet.vbuffer");
        g.addEdge("GB.viewW", "Wet.viewW");
        g.addEdge("GB.vbuffer", "Lit.vbuffer");
        g.addEdge("GB.viewW", "Lit.viewW");
        g.addEdge("Wet.wetnessMap", "Lit.wetnessMap");
        g.addEdge("Wet.wetNormal", "Lit.wetNormal");
        g.addEdge("Env.envPrefiltered", "Lit.envPrefiltered");
        g.addEdge("Env.envIrradianceSH", "Lit.envIrradianceSH");
        g.addEdge("GB.posW", "Rain.posW");
        g.addEdge("Env.envIrradianceSH", "Rain.envIrradianceSH");
        g.addEdge("Lit.color", "Comp.src");
        g.addEdge("GB.posW", "Comp.posW");
        g.addEdge("Rain.color", "Comp.layer");
        g.addEdge("Rain.depth", "Comp.layerDepth");
        g.markOutput("Wet.wetNormal");
        g.markOutput("Rain.color");
        g.markOutput("Comp.dst");

        g.setScene(scene);
        await g.init();
        g.compile(device.renderContext);
        g.execute(device.renderContext);
        const read = async (out: string) => new Float32Array((await device.renderContext.readTextureSubresource(g.getOutput(out)!)).buffer);
        return { wetNormal: await read("Wet.wetNormal"), rain: await read("Rain.color"), comp: await read("Comp.dst") };
    };

    const f0 = await runAtFrame(0);
    const f1 = await runAtFrame(10);

    let wetDiff = 0;
    for (let i = 0; i < f0.wetNormal.length; i++) {
        if (Math.abs(f0.wetNormal[i]! - f1.wetNormal[i]!) > 1e-4) wetDiff++;
    }
    let rainDiff = 0;
    for (let i = 0; i < f0.rain.length; i++) {
        if (Math.abs(f0.rain[i]! - f1.rain[i]!) > 1e-4) rainDiff++;
    }
    const rainStats = channelMeans(f0.rain);
    expectEq(wetDiff > 50, true, `FrameClock advances SurfaceWetness ripples (changed channels: ${wetDiff})`);
    expectEq(rainDiff > 50, true, `FrameClock advances RainLayer streaks (changed channels: ${rainDiff})`);
    expectEq(rainStats.r > 0.005 && rainStats.b > 0.005, true, `combined scene lights rain streaks (r=${rainStats.r}, b=${rainStats.b})`);
    for (let i = 0; i < f0.comp.length; i++) {
        expectEq(Number.isFinite(f0.comp[i]!), true, "composite output is finite");
    }
});
