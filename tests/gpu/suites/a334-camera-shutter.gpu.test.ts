import {
    MaterialType, RenderGraph, ResourceBindFlags, ResourceFormat, ResourceType,
    Scene, Texture, createPass, float2, float3, float4,
    type Device, type SceneMaterialDesc, type SceneMeshDesc,
} from "@web-falcor/falcor";
import "@web-falcor/render-passes";
import { expectClose, gpuTest } from "../harness/registry.js";
import { readOutput } from "./gltf-finite-read.js";

const extent = 17;

function quad(left: number, z: number, materialID: number, front: boolean): SceneMeshDesc {
    return {
        materialID,
        vertices: [
            new float3(left, -5, z), new float3(5, -5, z),
            new float3(5, 5, z), new float3(left, 5, z),
        ].map((position) => ({
            position, normal: new float3(0, 0, front ? 1 : -1),
            tangent: new float4(1, 0, 0, 1), texCrd: new float2(0, 0),
        })),
        indices: new Uint32Array(front ? [0, 1, 2, 0, 2, 3] : [0, 2, 1, 0, 3, 2]),
    };
}

function pathGraph(device: Device, scene: Scene, cameraShutter: boolean): RenderGraph {
    const graph = new RenderGraph(device, "A334 camera shutter");
    graph.onResize(extent, extent);
    graph.addPass(createPass(device, "PathTracer", {
        ...(cameraShutter ? { cameraShutter: true } : {}),
        samplesPerPixel: 16, fixedSeed: 137, colorFormat: "RGBA32F",
        maxSurfaceBounces: 1, maxSpecularBounces: 1, useNEE: false, useRussianRoulette: false,
    }), "PT");
    if (!cameraShutter) {
        graph.addPass(createPass(device, "VBufferRT", {}), "VB");
        graph.addEdge("VB.vbuffer", "PT.vbuffer");
    }
    graph.setScene(scene);
    graph.markOutput("PT.color");
    return graph;
}

async function center(device: Device, graph: RenderGraph): Promise<number> {
    graph.execute(device.renderContext);
    const data = await readOutput(device, graph, "PT.color");
    return data[(Math.floor(extent / 2) * (extent + 1)) * 4]!;
}

const emitter: SceneMaterialDesc = {
    header: { materialType: MaterialType.Standard, emissive: true },
    basic: { emissive: new float3(1, 1, 1) },
};

gpuTest("A334.CameraShutter.integratesVisibilityAndReflections", async ({ device }) => {
    const direct = new Scene(device, [quad(0, 0, 0, true)], [emitter], []);
    const camera = direct.camera;
    camera.setOrthographic(1, 1);
    const shutter = pathGraph(device, direct, true);
    function translate(x: number): void {
        camera.setPosition(new float3(x, 0, 4));
        camera.setTarget(new float3(x, 0, 0));
    }
    async function move(open: number, close: number): Promise<number> {
        camera.setShutterInterval(open, close);
        translate(-1);
        shutter.execute(device.renderContext);
        translate(1);
        return center(device, shutter);
    }
    const full = await move(0, 1);
    const early = await move(0, 0.5);
    const closed = await move(0, 0);
    const sharp = await center(device, pathGraph(device, direct, false));
    camera.setShutterInterval(0, 1);
    translate(-1);
    camera.resetHistory();
    const cut = await center(device, shutter);

    const adaptive = pathGraph(device, direct, true);
    const sampleCount = new Texture(device, {
        type: ResourceType.Texture2D, width: extent, height: extent, format: ResourceFormat.R8Uint,
        bindFlags: ResourceBindFlags.ShaderResource,
    });
    sampleCount.setSubresourceBlob(0, 0, new Uint8Array(extent * extent).fill(255));
    adaptive.setInput("PT.sampleCount", sampleCount);
    adaptive.execute(device.renderContext); // Publish the opening pose at x = -1.
    translate(1);
    const variable = await center(device, adaptive);

    const reflected = new Scene(device, [quad(-5, 0, 0, true), quad(0, 6, 1, false)], [
        { header: { materialType: MaterialType.Standard }, basic: {
            baseColor: new float4(1, 1, 1, 1), specular: new float4(1, 0, 1, 0),
        } },
        emitter,
    ], []);
    const mirror = pathGraph(device, reflected, true);
    reflected.camera.setAspectRatio(1);
    reflected.camera.setPosition(new float3(0, 0, 4));
    reflected.camera.setTarget(new float3(1, 0, 0));
    const brightReflection = await center(device, mirror);
    reflected.camera.setTarget(new float3(-1, 0, 0));
    const darkReflection = await center(device, mirror);
    reflected.camera.setShutterInterval(0, 1);
    reflected.camera.setTarget(new float3(1, 0, 0));
    const blurredReflection = await center(device, mirror);

    console.log(`# A334 direct=${full},${early},${closed},${sharp},${cut},${variable} mirror=${brightReflection},${darkReflection},${blurredReflection}`);
    expectClose(full, 0.5, 0.001, "half the shutter hits the emitter");
    expectClose(early, 0, 0.001, "early half of the shutter sees the background");
    expectClose(closed, 1, 0.001, "closed shutter uses the current pose");
    expectClose(sharp, closed, 0, "stationary center equals the default V-buffer path");
    expectClose(cut, 0, 0.001, "camera cut starts fresh at the current pose");
    expectClose(variable, full, 0.001, "adaptive shutter clamps excess samples and stays in the pixel's sample range");
    expectClose(brightReflection, 1, 0.01, "mirror reflects the emitter at the close pose");
    expectClose(darkReflection, 0, 0.001, "mirror reflects the background at the open pose");
    expectClose(blurredReflection, brightReflection * 0.5, 0.01, "yaw exposes the reflected emitter for half the shutter");
});
