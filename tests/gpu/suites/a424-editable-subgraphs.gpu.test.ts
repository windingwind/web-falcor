import {
    AlphaMode,
    EnvMap,
    MaterialType,
    Properties,
    RenderGraph,
    Scene,
    TextureManager,
    createPass,
    float2,
    float3,
    float4,
    type Device,
    type PropertyValue,
    type SceneMaterialDesc,
    type SceneMeshDesc,
    type SubgraphSpec,
} from "@web-falcor/falcor";
import { StereoViews, TrueWideAngleProjection } from "@web-falcor/render-passes";
import { gpuTest } from "../harness/registry.js";
import { readOutput } from "./gltf-finite-read.js";

function makeTestScene(device: Device): Scene {
    const quad: SceneMeshDesc = {
        materialID: 0,
        vertices: [
            new float3(-1.5, -1.5, 0),
            new float3(1.5, -1.5, 0),
            new float3(1.5, 1.5, 0),
            new float3(-1.5, 1.5, 0),
        ].map((position, i) => ({
            position,
            normal: new float3(0, 0, 1),
            tangent: new float4(1, 0, 0, 1),
            texCrd: new float2(i === 1 || i === 2 ? 1 : 0, i >= 2 ? 1 : 0),
        })),
        indices: new Uint32Array([0, 1, 2, 0, 2, 3]),
    };
    const mat: SceneMaterialDesc = {
        name: "Wall",
        header: { materialType: MaterialType.Standard, alphaMode: AlphaMode.Opaque, emissive: true, twoSidedEmission: true },
        basic: { baseColor: new float4(0.5, 0.5, 0.5, 1), emissive: new float3(0.4, 0.6, 0.8), emissiveFactor: 1 },
    };
    const scene = new Scene(device, [quad], [mat], [], new TextureManager());
    scene.setEnvMap(new EnvMap(device, { width: 1, height: 1, data: new Float32Array([0.1, 0.1, 0.1, 1]) } as never));
    scene.camera.setPosition(new float3(0, 0, 3));
    scene.camera.setTarget(new float3(0, 0, 0));
    scene.camera.setAspectRatio(1);
    return scene;
}

function meanLuma(buf: Float32Array): number {
    let s = 0;
    for (let i = 0; i < buf.length; i += 4) {
        s += 0.2126 * buf[i]! + 0.7152 * buf[i + 1]! + 0.0722 * buf[i + 2]!;
    }
    return s / Math.max(1, buf.length / 4);
}

gpuTest("A424.stereoViewsEditableSubgraphRendersEditedPipeline", async ({ device }) => {
    const size = 32;
    const scene = makeTestScene(device);
    const makeSpec = (exposureCompensation: number): SubgraphSpec => ({
        passes: [
            { name: "G", type: "GBufferRaster", properties: { samplePattern: "Center" } },
            { name: "L", type: "DeferredLighting", properties: { shadowMode: "None", envLighting: true } },
            { name: "TM", type: "ToneMapper", properties: { operator: "Linear", outputFormat: "RGBA32Float", exposureCompensation, clamp: false } },
        ],
        edges: [
            ["G.vbuffer", "L.vbuffer"],
            ["L.color", "TM.src"],
        ],
        outputs: { color: "TM.dst" },
    });

    const g = new RenderGraph(device, "A424-stereo-gpu");
    g.onResize(size, size);
    const stereo = createPass(device, "StereoViews", {
        viewGraph: makeSpec(0) as unknown as PropertyValue,
    }) as StereoViews;
    g.addPass(stereo, "Stereo");
    g.markOutput("Stereo.sideBySide");
    g.setScene(scene);

    g.execute(device.getRenderContext());
    const baseBuf = await readOutput(device, g, "Stereo.sideBySide", size * 2, size);

    stereo.setProperties(new Properties({ viewGraph: makeSpec(2.0) as unknown as PropertyValue }));
    g.execute(device.getRenderContext());
    const brightBuf = await readOutput(device, g, "Stereo.sideBySide", size * 2, size);

    const baseMean = meanLuma(baseBuf);
    const brightMean = meanLuma(brightBuf);
    if (!(baseMean > 0.05 && brightMean > baseMean * 2.5)) {
        throw new Error(`Expected edited StereoViews viewGraph (+2 EV) to brighten eyes (base=${baseMean.toFixed(4)}, bright=${brightMean.toFixed(4)})`);
    }
    stereo.dispose(device.getRenderContext());
});

gpuTest("A424.trueWideAngleEditableSubgraphRendersEditedPipeline", async ({ device }) => {
    const size = 32;
    const scene = makeTestScene(device);
    const makeSpec = (exposureCompensation: number): SubgraphSpec => ({
        passes: [
            { name: "G", type: "GBufferRaster", properties: { samplePattern: "Center" } },
            { name: "L", type: "DeferredLighting", properties: { shadowMode: "None", envLighting: true } },
            { name: "TM", type: "ToneMapper", properties: { operator: "Linear", outputFormat: "RGBA32Float", exposureCompensation, clamp: false } },
        ],
        edges: [
            ["G.vbuffer", "L.vbuffer"],
            ["L.color", "TM.src"],
        ],
        outputs: { color: "TM.dst", position: "G.posW" },
    });

    const g = new RenderGraph(device, "A424-wide-gpu");
    g.onResize(size, size);
    const wide = createPass(device, "TrueWideAngleProjection", {
        faceResolution: 32,
        viewGraph: makeSpec(0) as unknown as PropertyValue,
    }) as TrueWideAngleProjection;
    g.addPass(wide, "Wide");
    g.markOutput("Wide.dst");
    g.setScene(scene);

    g.execute(device.getRenderContext());
    const baseBuf = await readOutput(device, g, "Wide.dst", size, size);

    wide.setProperties(new Properties({ viewGraph: makeSpec(2.0) as unknown as PropertyValue }));
    g.execute(device.getRenderContext());
    const brightBuf = await readOutput(device, g, "Wide.dst", size, size);

    const baseMean = meanLuma(baseBuf);
    const brightMean = meanLuma(brightBuf);
    if (!(baseMean > 0.05 && brightMean > baseMean * 2.5)) {
        throw new Error(`Expected edited TrueWideAngleProjection viewGraph (+2 EV) to brighten fisheye output (base=${baseMean.toFixed(4)}, bright=${brightMean.toFixed(4)})`);
    }
    wide.dispose(device.getRenderContext());
});

gpuTest("A424.glassRefractionDetachedSubgraphRendersEditedPipeline", async ({ device }) => {
    const size = 32;
    const scene = makeTestScene(device);
    const g = new RenderGraph(device, "A424-glass-detach-gpu");
    g.onResize(size, size);
    g.addPass(createPass(device, "GBufferRaster", {}), "G");
    g.addPass(createPass(device, "DeferredLighting", { shadowMode: "None", envLighting: true }), "L");
    g.addPass(createPass(device, "GlassRefraction", { backgroundSource: "RayTraced" }), "Glass");
    g.addEdge("G.vbuffer", "L.vbuffer");
    g.addEdge("G.vbuffer", "Glass.vbuffer");
    g.addEdge("L.color", "Glass.color");
    g.markOutput("Glass.dst");

    g.detachPassGroup("Glass");
    g.getPass("Glass__SurfaceSetup")!.setProperties(new Properties({ strength: 0.75 }));
    g.addPass(createPass(device, "ToneMapper", { operator: "Linear", outputFormat: "RGBA32Float", exposureCompensation: 1.0, clamp: false }), "TM");
    g.addEdge("Glass__RoughBlur.dst", "TM.src");
    g.unmarkOutput("Glass__RoughBlur.dst");
    g.markOutput("TM.dst");
    g.setScene(scene);

    g.execute(device.getRenderContext());
    const buf = await readOutput(device, g, "TM.dst", size, size);
    const luma = meanLuma(buf);
    if (!(luma > 0.05)) {
        throw new Error(`Expected detached & edited GlassRefraction subgraph to render finite lit image (luma=${luma.toFixed(4)})`);
    }
});
