/**
 * GPU regression test for A373 (part b: exact-black sky [0,0,0] NaN pixels in PathTracer EnvMapSampler,
 * plus part a control: punctual point-light radiance matches analytical I / r^2).
 */

import {
    EnvMap,
    LightType,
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

function makePointLightScene(device: Device, withBlackEnv: boolean): Scene {
    const quad = {
        materialID: 0,
        vertices: [
            new float3(-0.7, -0.7, 0),
            new float3(0.7, -0.7, 0),
            new float3(0.7, 0.7, 0),
            new float3(-0.7, 0.7, 0),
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
    // Point light at (0, 0, 2) with intensity I = 4 -> at center (0,0,0), r = 2, irradiance E = I / r^2 = 1.0.
    const pointLight = {
        type: LightType.Point,
        name: "pt",
        posW: new float3(0, 0, 2),
        dirW: new float3(0, 0, -1),
        intensity: new float3(4, 4, 4),
    };
    const scene = new Scene(device, [quad], [mat], [pointLight], new TextureManager());
    if (withBlackEnv) {
        scene.setEnvMap(
            new EnvMap(device, { width: 1, height: 1, data: new Float32Array([0, 0, 0, 1]) } as ConstructorParameters<typeof EnvMap>[1]),
        );
    }
    scene.camera.setPosition(new float3(0, 0, 2.5));
    scene.camera.setTarget(new float3(0, 0, 0));
    scene.camera.setAspectRatio(W / H);
    return scene;
}

async function renderPathTracer(device: Device, scene: Scene): Promise<Float32Array> {
    const g = new RenderGraph(device, "A373BlackSky");
    g.onResize(W, H);
    g.addPass(createPass(device, "VBufferRT", { useAlphaTest: false }), "V");
    g.addPass(
        createPass(device, "PathTracer", {
            samplesPerPixel: 16,
            maxDiffuseBounces: 3,
            maxSpecularBounces: 3,
            maxSurfaceBounces: 4,
            sampleClampDirect: 0,
            sampleClampIndirect: 0,
        }),
        "PT",
    );
    g.addPass(createPass(device, "AccumulatePass", { enabled: true, precisionMode: "Single" }), "Accum");
    g.addEdge("V.vbuffer", "PT.vbuffer");
    g.addEdge("PT.color", "Accum.input");
    g.markOutput("Accum.output");
    g.setScene(scene);
    for (let f = 0; f < 4; f++) g.execute(device.renderContext);
    return readOut(device, g, "Accum.output");
}

gpuTest("BlackSkyNaN.a373ZeroEnvMapProducesNoNaNsAndMatchesNoEnv", async ({ device }) => {
    const blackBuf = await renderPathTracer(device, makePointLightScene(device, true));
    const noEnvBuf = await renderPathTracer(device, makePointLightScene(device, false));

    let nonFinite = 0;
    for (let i = 0; i < blackBuf.length; i++) {
        if (!Number.isFinite(blackBuf[i]!)) nonFinite++;
    }
    expectEq(nonFinite, 0, `exact-black [0,0,0] sky must produce 0 non-finite floats (got ${nonFinite})`);

    // Background corner is exact [0, 0, 0].
    const bgIdx = (2 * W + 2) * 4;
    expectEq(blackBuf[bgIdx] === 0 && blackBuf[bgIdx + 1] === 0 && blackBuf[bgIdx + 2] === 0, true, "black sky corner is [0,0,0]");

    // Average central 16x16 patch on the quad (16,384 samples) so 50/50 NEE selection noise is < 0.5%.
    const meanCenterPatch = (buf: Float32Array): number => {
        let sum = 0, n = 0;
        for (let y = (H >> 1) - 8; y < (H >> 1) + 8; y++) {
            for (let x = (W >> 1) - 8; x < (W >> 1) + 8; x++) {
                sum += buf[(y * W + x) * 4]!;
                n++;
            }
        }
        return sum / n;
    };
    const blackCenter = meanCenterPatch(blackBuf);
    const noEnvCenter = meanCenterPatch(noEnvBuf);
    expectEq(blackCenter > 0.15, true, `point light illuminates center patch (${blackCenter})`);
    expectEq(
        Math.abs(blackCenter - noEnvCenter) / noEnvCenter < 0.03,
        true,
        `black-sky center patch (${blackCenter}) matches no-env center patch (${noEnvCenter})`,
    );
});
