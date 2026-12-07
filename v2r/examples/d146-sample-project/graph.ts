/**
 * D146 sample project render graph.
 *
 * Every concern — time (`FrameClock`), camera (`CameraEdit`), lights (`LightEdit`),
 * materials (`MaterialEdit`), shading (`GBufferRaster` -> `DeferredLighting`),
 * tone mapping (`ToneMapper`), and grading (`ColorBalance`) — is an explicit,
 * visible node in this single graph. Zero hidden harness passes or side arrays.
 */
import { RenderGraph, createPass, type Device, type Scene } from "@web-falcor/falcor";
import "@web-falcor/render-passes";

export interface GraphContext {
    readonly device: Device;
    readonly scene: Scene;
    readonly width: number;
    readonly height: number;
    readonly frameIndex: number;
    readonly frameRate: number;
}

export function buildGraph(ctx: GraphContext): RenderGraph {
    const g = new RenderGraph(ctx.device, "D146SampleStudio");
    g.onResize(ctx.width, ctx.height);

    // Explicit time, camera, light, and material nodes (no hidden side channels).
    g.addPass(createPass(ctx.device, "FrameClock", {
        frameIndex: ctx.frameIndex,
        frameRate: ctx.frameRate,
    }), "Clock");

    g.addPass(createPass(ctx.device, "CameraEdit", {
        origin: [0, 0.6, 3.6],
        target: [0, -0.15, 0],
        up: [0, 1, 0],
        fovY: 42,
    }), "Cam");

    g.addPass(createPass(ctx.device, "LightEdit", {
        lightId: "scene:0",
        action: "Set",
        intensity: 14,
        colorTemperatureK: 5500,
    }), "KeyLight");

    g.addPass(createPass(ctx.device, "MaterialEdit", {
        targetMode: "Name",
        materialName: "HeroSphere",
        baseColor: [0.75, 0.45, 0.3],
        roughness: 0.35,
        metallic: 0.15,
    }), "HeroMat");

    // Visible rendering and post-processing pipeline.
    g.addPass(createPass(ctx.device, "GBufferRaster", { samplePattern: "Center" }), "G");
    g.addPass(createPass(ctx.device, "DeferredLighting", { shadowMode: "None", envLighting: true }), "L");
    g.addPass(createPass(ctx.device, "ToneMapper", { operator: "Aces", exposureCompensation: 0.0 }), "TM");
    g.addPass(createPass(ctx.device, "ColorBalance", { saturation: 1.0, temperature: 0.0, tint: 0.0 }), "Grade");

    g.addEdge("Cam.cameraState", "G.cameraState");
    g.addEdge("KeyLight.state", "L.lightingState");
    g.addEdge("HeroMat.state", "L.materialState");
    g.addEdge("G.vbuffer", "L.vbuffer");
    g.addEdge("L.color", "TM.src");
    g.addEdge("TM.dst", "Grade.src");

    g.markOutput("Grade.dst");
    return g;
}

export default buildGraph;
