/**
 * GPU verification for A369 (NightSky + HDRI/environment graph nodes):
 *  1. ProceduralNightSky.env -> EnvPrefilterPass.envMap + DeferredLighting.envMap drives both
 *     background and L2 SH diffuse IBL without mutating Scene.envMap.
 *  2. EnvMapPass applies graph-driven rotation/intensity/tint to Scene.envMap into both `dst`
 *     camera background and `env` lat-long output, and composes cleanly into
 *     ProceduralNightSky(composite="add").envIn -> EnvPrefilterPass.envMap -> DeferredLighting.
 */

import {
    EnvMap,
    RenderGraph,
    Scene,
    TextureManager,
    createPass,
    float2,
    float3,
    float4,
    type Device,
    type SceneMaterialDesc,
} from "@web-falcor/falcor";
import "@web-falcor/render-passes";
import { gpuTest, expectEq } from "../harness/registry.js";
import { readOut } from "./stylize-helpers.js";

const W = 64;
const H = 64;

function makeMatteQuadScene(device: Device): Scene {
    const quad = {
        materialID: 0,
        vertices: [
            new float3(-0.6, -0.6, 0),
            new float3(0.6, -0.6, 0),
            new float3(0.6, 0.6, 0),
            new float3(-0.6, 0.6, 0),
        ].map((position, i) => ({
            position,
            normal: new float3(0, 0, 1),
            tangent: new float4(1, 0, 0, 1),
            texCrd: new float2(i === 1 || i === 2 ? 1 : 0, i >= 2 ? 1 : 0),
        })),
        indices: new Uint32Array([0, 1, 2, 0, 2, 3]),
    };
    const mat: SceneMaterialDesc = {
        name: "matte",
        header: { doubleSided: true },
        basic: { baseColor: new float4(0.8, 0.8, 0.8, 1), specular: new float4(0, 1.0, 0.0, 0) },
    };
    const scene = new Scene(device, [quad], [mat], [], new TextureManager());
    scene.camera.setPosition(new float3(0, 0, 2.5));
    scene.camera.setTarget(new float3(0, 0, 0));
    scene.camera.setAspectRatio(W / H);
    return scene;
}

/** Lat-long EnvMap: red on +z hemisphere (facing the quad normal), green on -z hemisphere. */
function makeDirectionalEnvMap(device: Device): EnvMap {
    const ew = 64;
    const eh = 32;
    const data = new Float32Array(ew * eh * 4);
    for (let j = 0; j < eh; j++) {
        const theta = (Math.PI * (j + 0.5)) / eh;
        for (let i = 0; i < ew; i++) {
            const phi = Math.PI * (2 * ((i + 0.5) / ew) - 1);
            // Falcor latlong_map_to_world: z = -sin(theta) * cos(phi)
            const z = -Math.sin(theta) * Math.cos(phi);
            const o = (j * ew + i) * 4;
            if (z >= 0) {
                data[o] = 1.0; data[o + 1] = 0.05; data[o + 2] = 0.05; data[o + 3] = 1.0;
            } else {
                data[o] = 0.05; data[o + 1] = 1.0; data[o + 2] = 0.05; data[o + 3] = 1.0;
            }
        }
    }
    return new EnvMap(device, { width: ew, height: eh, data } as ConstructorParameters<typeof EnvMap>[1]);
}

function samplePixel(buf: Float32Array, x: number, y: number): [number, number, number] {
    const i = (y * W + x) * 4;
    return [buf[i]!, buf[i + 1]!, buf[i + 2]!];
}

gpuTest("NightSkyEnv.a369ProceduralNightSkyEnvAndEnvMapPass", async ({ device }) => {
    // 1. ProceduralNightSky.env -> EnvPrefilterPass.envMap + DeferredLighting.envMap (no Scene.envMap set).
    const renderNightSkyLit = async (zenithColour: number[], horizonColour: number[]) => {
        const scene = makeMatteQuadScene(device);
        const g = new RenderGraph(device, "A369NightSky");
        g.onResize(W, H);
        g.addPass(createPass(device, "GBufferRaster", {}), "GB");
        g.addPass(
            createPass(device, "ProceduralNightSky", {
                mode: "stars+nebula",
                skyScale: 1.0,
                zenithColour,
                horizonColour,
                groundColour: horizonColour,
                envWidth: 128,
            }),
            "Night",
        );
        g.addPass(createPass(device, "EnvPrefilterPass", { resolution: 32, mipLevels: 4, sampleCount: 32 }), "Prefilter");
        g.addPass(createPass(device, "DeferredLighting", { shadowMode: "None" }), "Light");
        g.addEdge("Night.env", "Prefilter.envMap");
        g.addEdge("GB.vbuffer", "Light.vbuffer");
        g.addEdge("GB.viewW", "Light.viewW");
        g.addEdge("Prefilter.envPrefiltered", "Light.envPrefiltered");
        g.addEdge("Prefilter.envIrradianceSH", "Light.envIrradianceSH");
        g.addEdge("Night.env", "Light.envMap");
        g.markOutput("Light.color");
        g.setScene(scene);
        g.execute(device.renderContext);
        const out = await readOut(device, g, "Light.color");
        return { center: samplePixel(out, W >> 1, H >> 1), corner: samplePixel(out, 2, 2) };
    };

    const blueNight = await renderNightSkyLit([0.1, 0.2, 0.9], [0.1, 0.2, 0.7]);
    const warmNight = await renderNightSkyLit([0.9, 0.15, 0.05], [0.7, 0.15, 0.05]);
    expectEq(blueNight.center[2] > blueNight.center[0] * 2, true, `blue night sky illuminates quad blue (${blueNight.center})`);
    expectEq(blueNight.corner[2] > 0.1, true, `blue night sky fills background (${blueNight.corner})`);
    expectEq(warmNight.center[0] > warmNight.center[2] * 2, true, `warm night sky illuminates quad red (${warmNight.center})`);

    // 2. EnvMapPass rotation + intensity/tint + ProceduralNightSky(composite="add").envIn overlay.
    const renderHdri = async (rotationY: number, intensity: number, tint: [number, number, number], addAurora: boolean) => {
        const scene = makeMatteQuadScene(device);
        scene.setEnvMap(makeDirectionalEnvMap(device));
        const g = new RenderGraph(device, "A369EnvMapPass");
        g.onResize(W, H);
        g.addPass(createPass(device, "GBufferRaster", {}), "GB");
        g.addPass(createPass(device, "EnvMapPass", { intensity, tint, rotation: [0, rotationY, 0], envWidth: 128 }), "Env");
        g.addPass(createPass(device, "EnvPrefilterPass", { resolution: 32, mipLevels: 4, sampleCount: 32 }), "Prefilter");
        g.addPass(createPass(device, "DeferredLighting", { shadowMode: "None" }), "Light");
        if (addAurora) {
            g.addPass(
                createPass(device, "ProceduralNightSky", {
                    mode: "nebula+aurora",
                    composite: "add",
                    nebulaIntensity: 1.2,
                    nebulaThreshold: 0.1,
                    nebulaColourA: [0.0, 0.2, 1.0],
                    nebulaColourB: [0.0, 0.2, 1.0],
                    auroraIntensity: 1.5,
                    auroraAzimuth: 180,
                    auroraColourLow: [0.0, 0.2, 1.0],
                    auroraColourHigh: [0.0, 0.2, 1.0],
                    envWidth: 128,
                }),
                "Night",
            );
            g.addEdge("Env.env", "Night.envIn");
            g.addEdge("Night.env", "Prefilter.envMap");
            g.addEdge("Night.env", "Light.envMap");
        } else {
            g.addEdge("Env.env", "Prefilter.envMap");
            g.addEdge("Env.env", "Light.envMap");
        }
        g.addEdge("GB.vbuffer", "Light.vbuffer");
        g.addEdge("GB.viewW", "Light.viewW");
        g.addEdge("Prefilter.envPrefiltered", "Light.envPrefiltered");
        g.addEdge("Prefilter.envIrradianceSH", "Light.envIrradianceSH");
        g.markOutput("Light.color");
        g.setScene(scene);
        g.execute(device.renderContext);
        const out = await readOut(device, g, "Light.color");
        return { center: samplePixel(out, W >> 1, H >> 1), corner: samplePixel(out, 2, 2) };
    };

    const rot0 = await renderHdri(0, 1.0, [1, 1, 1], false);
    const rot180 = await renderHdri(180, 1.0, [1, 1, 1], false);
    const scaled = await renderHdri(0, 2.0, [1, 0.5, 1], false);
    const withAurora = await renderHdri(0, 1.0, [1, 1, 1], true);

    // Quad normal is +z: at rot=0 +z is red (quad red, -z background green); at rot=180 +z is green (quad green, -z background red).
    expectEq(rot0.center[0] > rot0.center[1] * 3, true, `rot=0 lights +z quad red (${rot0.center})`);
    expectEq(rot0.corner[1] > rot0.corner[0] * 3, true, `rot=0 shows -z green background (${rot0.corner})`);
    expectEq(rot180.center[1] > rot180.center[0] * 3, true, `rot=180 rotates green lobe onto +z quad (${rot180.center})`);
    expectEq(rot180.corner[0] > rot180.corner[1] * 3, true, `rot=180 rotates red lobe onto -z background (${rot180.corner})`);

    // intensity=2, tint=[1, 0.5, 1]: red scales 2x, green scales 1x.
    expectEq(Math.abs(scaled.center[0] / rot0.center[0] - 2.0) < 0.05, true, `intensity=2 doubles red (${scaled.center[0]} vs ${rot0.center[0]})`);
    expectEq(Math.abs(scaled.center[1] / rot0.center[1] - 1.0) < 0.05, true, `intensity=2 * tint.g=0.5 keeps green 1x (${scaled.center[1]} vs ${rot0.center[1]})`);

    // ProceduralNightSky(composite="add") adds blue aurora on top of the HDRI without losing the red HDRI lobe.
    expectEq(withAurora.center[0] >= rot0.center[0] * 0.95, true, `aurora add preserves HDRI red (${withAurora.center[0]} vs ${rot0.center[0]})`);
    expectEq(withAurora.center[2] > rot0.center[2] + 0.01, true, `aurora add increases blue irradiance (${withAurora.center[2]} vs ${rot0.center[2]})`);

    // 3. Layer-only / layerDepth-only graph (no dst, no env): screen path must still dispatch and write layer + layerDepth.
    {
        const scene = makeMatteQuadScene(device);
        const g = new RenderGraph(device, "A369LayerOnly");
        g.onResize(W, H);
        g.addPass(createPass(device, "GBufferRaster", {}), "GB");
        g.addPass(
            createPass(device, "ProceduralNightSky", {
                mode: "none",
                composite: "replace",
                skyScale: 1.0,
                zenithColour: [0.1, 0.2, 0.8],
                horizonColour: [0.1, 0.2, 0.8],
                groundColour: [0.1, 0.2, 0.8],
            }),
            "Night",
        );
        g.addEdge("GB.posW", "Night.posW");
        g.markOutput("Night.layer");
        g.markOutput("Night.layerDepth");
        g.setScene(scene);
        g.execute(device.renderContext);
        const lay = await readOut(device, g, "Night.layer");
        const dep = await readOut(device, g, "Night.layerDepth");
        const bgLay = samplePixel(lay, 2, 2);
        const fgLay = samplePixel(lay, W >> 1, H >> 1);
        const bgDep = samplePixel(dep, 2, 2)[0];
        expectEq(bgLay[2] > 0.7 && bgLay[0] < 0.2, true, `layer-only graph writes blue sky to background (${bgLay})`);
        expectEq(fgLay[0] === 0 && fgLay[1] === 0 && fgLay[2] === 0, true, `layer-only graph zeros foreground (${fgLay})`);
        expectEq(bgDep > 1e38, true, `layer-only graph writes kSkyDepth to layerDepth (${bgDep})`);
    }

    // 4. Simultaneous dst + env with a directional HDRI wired to ProceduralNightSky(composite="add").envIn:
    //    background in dst samples the wired HDRI (+ layers), while foreground preserves Light.color lit by Night.env.
    const renderSimultaneous = async (rotationY: number) => {
        const scene = makeMatteQuadScene(device);
        scene.setEnvMap(makeDirectionalEnvMap(device));
        const g = new RenderGraph(device, "A369SimultaneousDstEnv");
        g.onResize(W, H);
        g.addPass(createPass(device, "GBufferRaster", {}), "GB");
        g.addPass(createPass(device, "EnvMapPass", { intensity: 1.0, rotation: [0, rotationY, 0], envWidth: 128 }), "Env");
        g.addPass(
            createPass(device, "ProceduralNightSky", {
                mode: "nebula+aurora",
                composite: "add",
                nebulaIntensity: 0.4,
                nebulaThreshold: 0.1,
                nebulaColourA: [0.0, 0.1, 0.8],
                nebulaColourB: [0.0, 0.1, 0.8],
                envWidth: 128,
            }),
            "Night",
        );
        g.addPass(createPass(device, "EnvPrefilterPass", { resolution: 32, mipLevels: 4, sampleCount: 32 }), "Prefilter");
        g.addPass(createPass(device, "DeferredLighting", { shadowMode: "None" }), "Light");
        g.addEdge("Env.env", "Night.envIn");
        g.addEdge("GB.posW", "Night.posW");
        g.addEdge("GB.diffuseOpacity", "Night.color");
        g.addEdge("GB.vbuffer", "Light.vbuffer");
        g.addEdge("GB.viewW", "Light.viewW");
        g.addEdge("Night.env", "Prefilter.envMap");
        g.addEdge("Prefilter.envPrefiltered", "Light.envPrefiltered");
        g.addEdge("Prefilter.envIrradianceSH", "Light.envIrradianceSH");
        g.markOutput("Night.dst");
        g.markOutput("Light.color");
        g.setScene(scene);
        g.execute(device.renderContext);
        const dstBuf = await readOut(device, g, "Night.dst");
        const lightBuf = await readOut(device, g, "Light.color");
        return {
            dstFg: samplePixel(dstBuf, W >> 1, H >> 1),
            lightFg: samplePixel(lightBuf, W >> 1, H >> 1),
            dstBg: samplePixel(dstBuf, 2, 2),
        };
    };

    const sim0 = await renderSimultaneous(0);
    const sim180 = await renderSimultaneous(180);
    // Foreground in Night.dst preserves GB.diffuseOpacity (0.8 grey matte albedo) untouched.
    for (let c = 0; c < 3; c++) {
        expectEq(Math.abs(sim0.dstFg[c]! - 0.8) < 0.02, true, `simultaneous dst preserves foreground channel ${c} (${sim0.dstFg})`);
    }
    // Background in Night.dst matches the directional HDRI (green at rot=0, red at rot=180) while Light.color fg (lit by Night.env) swaps red -> green.
    expectEq(sim0.dstBg[1] > sim0.dstBg[0] * 3, true, `simultaneous dst bg samples -z green HDRI at rot=0 (${sim0.dstBg})`);
    expectEq(sim0.lightFg[0] > sim0.lightFg[1] * 3, true, `simultaneous Light fg lit by +z red HDRI via Night.env at rot=0 (${sim0.lightFg})`);
    expectEq(sim180.dstBg[0] > sim180.dstBg[1] * 3, true, `simultaneous dst bg swaps to red HDRI at rot=180 (${sim180.dstBg})`);
    expectEq(sim180.lightFg[1] > sim180.lightFg[0] * 3, true, `simultaneous Light fg swaps to green HDRI via Night.env at rot=180 (${sim180.lightFg})`);
});

gpuTest("NightSkyEnv.a434SimultaneousEnvMapDstEnvClockAndCameraEdges", async ({ device }) => {
    // 1. EnvMapPass simultaneous dst + env with CameraEdit -> EnvMapPass.cameraState:
    //    Camera looking toward -z sees green bg while +z quad is lit red; rotating camera to look toward +z sees red bg.
    const renderEnvBoth = async (camOrigin: [number, number, number], camTarget: [number, number, number]) => {
        const scene = makeMatteQuadScene(device);
        scene.setEnvMap(makeDirectionalEnvMap(device));
        const g = new RenderGraph(device, "A434EnvBoth");
        g.onResize(W, H);
        g.addPass(createPass(device, "CameraEdit", { origin: camOrigin, target: camTarget, up: [0, 1, 0] }), "Cam");
        g.addPass(createPass(device, "GBufferRaster", {}), "GB");
        g.addPass(createPass(device, "EnvMapPass", { intensity: 1.0, envWidth: 128 }), "Env");
        g.addPass(createPass(device, "EnvPrefilterPass", { resolution: 32, mipLevels: 4, sampleCount: 32 }), "Prefilter");
        g.addPass(createPass(device, "DeferredLighting", { shadowMode: "None" }), "Light");
        g.addEdge("Cam.cameraState", "GB.cameraState");
        g.addEdge("Cam.cameraState", "Env.cameraState");
        g.addEdge("GB.posW", "Env.posW");
        g.addEdge("GB.diffuseOpacity", "Env.color");
        g.addEdge("Env.env", "Prefilter.envMap");
        g.addEdge("GB.vbuffer", "Light.vbuffer");
        g.addEdge("GB.viewW", "Light.viewW");
        g.addEdge("Prefilter.envPrefiltered", "Light.envPrefiltered");
        g.addEdge("Prefilter.envIrradianceSH", "Light.envIrradianceSH");
        g.markOutput("Env.dst");
        g.markOutput("Light.color");
        g.setScene(scene);
        g.execute(device.renderContext);
        const dstBuf = await readOut(device, g, "Env.dst");
        const lightBuf = await readOut(device, g, "Light.color");
        return { dstBg: samplePixel(dstBuf, 2, 2), lightFg: samplePixel(lightBuf, W >> 1, H >> 1) };
    };

    const lookNegZ = await renderEnvBoth([0, 0, 2.5], [0, 0, 0]);
    const lookPosZ = await renderEnvBoth([0, 0, -2.5], [0, 0, 0]);
    expectEq(lookNegZ.dstBg[1] > lookNegZ.dstBg[0] * 3, true, `EnvMapPass simultaneous dst shows -z green bg (${lookNegZ.dstBg})`);
    expectEq(lookNegZ.lightFg[0] > lookNegZ.lightFg[1] * 3, true, `EnvMapPass simultaneous env lights +z quad red (${lookNegZ.lightFg})`);
    expectEq(lookPosZ.dstBg[0] > lookPosZ.dstBg[1] * 3, true, `CameraEdit -> EnvMapPass.cameraState flips dst bg to +z red (${lookPosZ.dstBg})`);

    // 2. FrameClock -> ProceduralNightSky.clock drives time animation and replays bit-identically on return to frame 0.
    const scene = makeMatteQuadScene(device);
    const g = new RenderGraph(device, "A434NightClock");
    g.onResize(W, H);
    g.addPass(createPass(device, "FrameClock", { frameIndex: 0, frameRate: 24 }), "Clock");
    g.addPass(
        createPass(device, "ProceduralNightSky", {
            mode: "aurora",
            composite: "replace",
            auroraIntensity: 1.5,
            auroraSpeed: 2.0,
            zenithColour: [0.02, 0.04, 0.08],
            horizonColour: [0.02, 0.04, 0.08],
            envWidth: 128,
        }),
        "Night",
    );
    g.addEdge("Clock.clock", "Night.clock");
    g.markOutput("Night.dst");
    g.markOutput("Night.env");
    g.setScene(scene);

    const captureFrame = async (frameIndex: number) => {
        g.getPass("Clock")!.setProperties(new (await import("@web-falcor/falcor")).Properties({ frameIndex, frameRate: 24 }));
        g.execute(device.renderContext);
        return readOut(device, g, "Night.dst");
    };
    const f0 = await captureFrame(0);
    const f48 = await captureFrame(48);
    const f0Again = await captureFrame(0);

    let diff48 = 0;
    let diffReplay = 0;
    for (let i = 0; i < f0.length; i++) {
        diff48 = Math.max(diff48, Math.abs(f0[i]! - f48[i]!));
        diffReplay = Math.max(diffReplay, Math.abs(f0[i]! - f0Again[i]!));
    }
    expectEq(diff48 > 1e-3, true, `FrameClock advances ProceduralNightSky animation (maxDiff=${diff48})`);
    expectEq(diffReplay, 0, `ProceduralNightSky replays frame 0 bit-identically after frame 48 (maxDiff=${diffReplay})`);
});

gpuTest("NightSkyEnv.a450EnvMapPassInitAsyncAndPathTracerEnvMapEdge", async ({ device }) => {
    // 1. EnvMapPass(envFile) loaded strictly via graph.init() -> PathTracer.envMap (no Scene.envMap set).
    const renderPtFromEnvFile = async (rotationY: number, tint: [number, number, number]) => {
        const scene = makeMatteQuadScene(device);
        const g = new RenderGraph(device, "A450EnvFilePT");
        g.onResize(W, H);
        g.addPass(createPass(device, "VBufferRT", {}), "VBuf");
        g.addPass(
            createPass(device, "EnvMapPass", {
                envFile: "/tests/oracle/assets/gradient.hdr",
                intensity: 1.0,
                tint,
                rotation: [0, rotationY, 0],
                envWidth: 128,
            }),
            "Env",
        );
        g.addPass(createPass(device, "PathTracer", { samplesPerPixel: 4, fixedSeed: 7 }), "PT");
        g.addEdge("VBuf.vbuffer", "PT.vbuffer");
        g.addEdge("Env.env", "PT.envMap");
        g.markOutput("PT.color");
        g.setScene(scene);
        await g.init();
        g.execute(device.renderContext);
        expectEq(scene.getEnvMap(), null, "EnvMapPass.env -> PathTracer.envMap does not mutate Scene.envMap");
        const buf = await readOut(device, g, "PT.color");
        return { fg: samplePixel(buf, W >> 1, H >> 1), bg: samplePixel(buf, 2, 2) };
    };

    const redTint = await renderPtFromEnvFile(0, [2.0, 0.2, 0.2]);
    const blueTint = await renderPtFromEnvFile(180, [0.2, 0.2, 2.0]);
    expectEq(redTint.bg[0] > 0.05 && redTint.bg[0] > redTint.bg[2] * 3, true, `EnvMapPass envFile via graph.init() drives PT background red (${redTint.bg})`);
    expectEq(redTint.fg[0] > 0.02 && redTint.fg[0] > redTint.fg[2] * 3, true, `EnvMapPass envFile via graph.init() illuminates PT quad red (${redTint.fg})`);
    expectEq(blueTint.bg[2] > 0.05 && blueTint.bg[2] > blueTint.bg[0] * 3, true, `EnvMapPass tint+rotation flips PT background blue (${blueTint.bg})`);
    expectEq(blueTint.fg[2] > 0.02 && blueTint.fg[2] > blueTint.fg[0] * 3, true, `EnvMapPass tint+rotation illuminates PT quad blue (${blueTint.fg})`);

    // 2. ProceduralNightSky.env -> PathTracer.envMap (no Scene.envMap set) drives Cycles-parity path-traced bg + NEE lighting.
    const renderPtFromNightSky = async (zenithColour: number[], horizonColour: number[]) => {
        const scene = makeMatteQuadScene(device);
        const g = new RenderGraph(device, "A450NightPT");
        g.onResize(W, H);
        g.addPass(createPass(device, "VBufferRT", {}), "VBuf");
        g.addPass(
            createPass(device, "ProceduralNightSky", {
                mode: "stars+nebula",
                skyScale: 1.0,
                starIntensity: 0.1,
                zenithColour,
                horizonColour,
                groundColour: horizonColour,
                envWidth: 128,
            }),
            "Night",
        );
        g.addPass(createPass(device, "PathTracer", { samplesPerPixel: 4, fixedSeed: 11 }), "PT");
        g.addEdge("VBuf.vbuffer", "PT.vbuffer");
        g.addEdge("Night.env", "PT.envMap");
        g.markOutput("PT.color");
        g.setScene(scene);
        await g.init();
        g.execute(device.renderContext);
        expectEq(scene.getEnvMap(), null, "ProceduralNightSky.env -> PathTracer.envMap does not mutate Scene.envMap");
        const buf = await readOut(device, g, "PT.color");
        // Average a 4x4 background patch so a single star cannot dominate a 1-pixel probe.
        const bg: [number, number, number] = [0, 0, 0];
        for (let py = 2; py < 6; py++) {
            for (let px = 2; px < 6; px++) {
                const p = samplePixel(buf, px, py);
                bg[0] += p[0] / 16; bg[1] += p[1] / 16; bg[2] += p[2] / 16;
            }
        }
        return { fg: samplePixel(buf, W >> 1, H >> 1), bg };
    };

    const ptBlue = await renderPtFromNightSky([0.1, 0.2, 0.9], [0.1, 0.2, 0.7]);
    const ptWarm = await renderPtFromNightSky([0.9, 0.15, 0.05], [0.7, 0.15, 0.05]);
    expectEq(ptBlue.bg[2] > ptBlue.bg[0] * 2, true, `ProceduralNightSky.env drives PT blue background (${ptBlue.bg})`);
    expectEq(ptBlue.fg[2] > ptBlue.fg[0] * 2, true, `ProceduralNightSky.env illuminates PT quad blue (${ptBlue.fg})`);
    expectEq(ptWarm.fg[0] > ptWarm.fg[2] * 2, true, `ProceduralNightSky.env illuminates PT quad warm (${ptWarm.fg})`);
});
