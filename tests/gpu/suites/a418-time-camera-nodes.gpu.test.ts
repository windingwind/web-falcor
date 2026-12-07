import {
    AlphaMode, EnvMap, LightType, MaterialType, Properties, RenderGraph, Scene,
    createPass, float2, float3, float4,
    type AnalyticLight, type Device, type SceneMaterialDesc, type SceneMeshDesc,
} from "@web-falcor/falcor";
import { WorldBend } from "@web-falcor/render-passes";
import { gpuTest } from "../harness/registry.js";
import { readOutput } from "./gltf-finite-read.js";

function subdivideQuad(z: number, materialID: number, nx = 8, ny = 8): SceneMeshDesc {
    const vertices: SceneMeshDesc["vertices"] = [];
    const indices: number[] = [];
    for (let iy = 0; iy <= ny; iy++) {
        for (let ix = 0; ix <= nx; ix++) {
            const u = ix / nx;
            const v = iy / ny;
            vertices.push({
                position: new float3(-2 + 4 * u, -2 + 4 * v, z),
                normal: new float3(0, 0, 1),
                tangent: new float4(1, 0, 0, 1),
                texCrd: new float2(u, v),
            });
        }
    }
    const stride = nx + 1;
    for (let iy = 0; iy < ny; iy++) {
        for (let ix = 0; ix < nx; ix++) {
            const a = iy * stride + ix;
            const b = a + 1;
            const c = a + stride;
            const d = c + 1;
            indices.push(a, b, d, a, d, c);
        }
    }
    return { materialID, vertices, indices: new Uint32Array(indices) };
}

function makeTestScene(device: Device): Scene {
    const mat0: SceneMaterialDesc = {
        name: "Wall",
        header: { materialType: MaterialType.Standard, alphaMode: AlphaMode.Opaque },
        basic: {
            baseColor: new float4(0.25, 0.55, 0.85, 1),
            specular: new float4(0, 0.5, 0, 0),
        },
    };
    const keyLight: AnalyticLight = {
        type: LightType.Directional,
        name: "Key",
        dirW: new float3(0.2, -0.3, -1),
        intensity: new float3(2.5, 2.4, 2.2),
        active: true,
        castShadow: false,
    };
    const scene = new Scene(device, [subdivideQuad(0, 0)], [mat0], [keyLight]);
    scene.setEnvMap(new EnvMap(device, { width: 1, height: 1, data: new Float32Array([0.15, 0.15, 0.15, 1]) } as never));
    scene.camera.setPosition(new float3(0, 0, 4));
    scene.camera.setTarget(new float3(0, 0, 0));
    scene.camera.setAspectRatio(1);
    return scene;
}

function maxDiff(a: Float32Array, b: Float32Array): number {
    let m = 0;
    for (let i = 0; i < a.length; i++) {
        const d = Math.abs(a[i]! - b[i]!);
        if (d > m) m = d;
    }
    return m;
}

function meanLuma(data: Float32Array): number {
    let s = 0;
    const n = data.length / 4;
    for (let i = 0; i < data.length; i += 4) {
        s += 0.2126 * data[i]! + 0.7152 * data[i + 1]! + 0.0722 * data[i + 2]!;
    }
    return s / Math.max(1, n);
}

gpuTest("A418.frameClockDrivesImpactFrames", async ({ device, renderContext }) => {
    const scene = makeTestScene(device);
    const graph = new RenderGraph(device, "A418-clock");
    graph.setScene(scene);

    const clock = createPass(device, "FrameClock", { frameRate: 24, frameIndex: 0 });
    const gbuf = createPass(device, "GBufferRaster");
    const light = createPass(device, "DeferredLighting");
    // ImpactFrames has frameIndex=0 in its own properties, but is wired to FrameClock.clock!
    const impact = createPass(device, "ImpactFrames", {
        frameIndex: 0,
        eventFrame: 2,
        durationFrames: 1,
        mode: "WhiteFlash",
        intensity: 1.0,
    });

    graph.addPass(clock, "Clock");
    graph.addPass(gbuf, "GBuffer");
    graph.addPass(light, "Light");
    graph.addPass(impact, "Impact");
    graph.addEdge("GBuffer.posW", "Light.posW");
    graph.addEdge("GBuffer.normW", "Light.normW");
    graph.addEdge("GBuffer.diffuseOpacity", "Light.diffuseOpacity");
    graph.addEdge("GBuffer.specRough", "Light.specRough");
    graph.addEdge("GBuffer.emissive", "Light.emissive");
    graph.addEdge("GBuffer.matlExtra", "Light.matlExtra");
    graph.addEdge("Light.color", "Impact.src");
    graph.addEdge("Clock.clock", "Impact.clock");
    graph.markOutput("Impact.dst");

    const f0 = await readOutput(renderContext, graph, "Impact.dst", 32, 32);

    // Advance ONLY FrameClock.frameIndex to 2 (ImpactFrames.frameIndex stays 0!).
    clock.setProperties(new Properties({ frameIndex: 2 }));
    const f2 = await readOutput(renderContext, graph, "Impact.dst", 32, 32);

    if (impact.getProperties().get("frameIndex") !== 0) {
        throw new Error("ImpactFrames.frameIndex property should not have been overwritten");
    }
    if (!(meanLuma(f2) > meanLuma(f0) + 0.3)) {
        throw new Error(`Expected FrameClock.clock to trigger ImpactFrames flash (f0=${meanLuma(f0)}, f2=${meanLuma(f2)})`);
    }
});

gpuTest("A418.cameraEditShakeDollyZoomChainAndIsolation", async ({ device, renderContext }) => {
    const scene = makeTestScene(device);

    // Establish an unrelated live/API camera edit BEFORE running any camera-edit graph.
    scene.camera.setPosition(new float3(0.35, 0.1, 4.0));

    // Plain unedited graph baseline (with the live API camera edit).
    const plainGraph = new RenderGraph(device, "A418-plain-cam");
    plainGraph.setScene(scene);
    plainGraph.addPass(createPass(device, "GBufferRaster"), "GBuffer");
    plainGraph.addPass(createPass(device, "DeferredLighting"), "Light");
    plainGraph.addEdge("GBuffer.posW", "Light.posW");
    plainGraph.addEdge("GBuffer.normW", "Light.normW");
    plainGraph.addEdge("GBuffer.diffuseOpacity", "Light.diffuseOpacity");
    plainGraph.addEdge("GBuffer.specRough", "Light.specRough");
    plainGraph.addEdge("GBuffer.emissive", "Light.emissive");
    plainGraph.addEdge("GBuffer.matlExtra", "Light.matlExtra");
    plainGraph.markOutput("Light.color");
    const baselineImg = await readOutput(renderContext, plainGraph, "Light.color", 32, 32);

    // Edited graph: deliberately add GBuffer/Light BEFORE CameraEdit -> CameraShake to prove
    // ordering comes from cameraState edges, NOT pass insertion order!
    const editGraph = new RenderGraph(device, "A418-edit-cam");
    editGraph.setScene(scene);
    editGraph.addPass(createPass(device, "GBufferRaster"), "GBuffer");
    editGraph.addPass(createPass(device, "DeferredLighting"), "Light");
    editGraph.addPass(
        createPass(device, "FrameClock", { frameRate: 24, frameIndex: 6 }),
        "Clock",
    );
    editGraph.addPass(
        createPass(device, "CameraEdit", { origin: [0.0, 0.0, 2.2], target: [0, 0, 0], fovY: 55 }),
        "CamEdit",
    );
    editGraph.addPass(
        createPass(device, "CameraShake", {
            seed: 7,
            maxima: { right: 0.4, up: 0.4, forward: 0.1, yaw: 0.2, pitch: 0.2, roll: 0.2 },
            events: [{ time: 0.2, strength: 1.0, decaySeconds: 0.5 }],
        }),
        "CamShake",
    );
    editGraph.addEdge("CamEdit.cameraState", "CamShake.inCameraState");
    editGraph.addEdge("Clock.clock", "CamShake.clock");
    editGraph.addEdge("CamShake.cameraState", "GBuffer.cameraState");
    editGraph.addEdge("CamShake.cameraState", "Light.cameraState");
    editGraph.addEdge("GBuffer.posW", "Light.posW");
    editGraph.addEdge("GBuffer.normW", "Light.normW");
    editGraph.addEdge("GBuffer.diffuseOpacity", "Light.diffuseOpacity");
    editGraph.addEdge("GBuffer.specRough", "Light.specRough");
    editGraph.addEdge("GBuffer.emissive", "Light.emissive");
    editGraph.addEdge("GBuffer.matlExtra", "Light.matlExtra");
    editGraph.markOutput("Light.color");

    const editedImg = await readOutput(renderContext, editGraph, "Light.color", 32, 32);
    if (!(maxDiff(editedImg, baselineImg) > 0.05)) {
        throw new Error(`Expected CameraEdit+CameraShake chain to change render (maxDiff=${maxDiff(editedImg, baselineImg)})`);
    }

    // Running plainGraph on the same Scene must restore the exact pre-edit camera (including the API edit x=0.35!).
    const afterPlainImg = await readOutput(renderContext, plainGraph, "Light.color", 32, 32);
    if (maxDiff(afterPlainImg, baselineImg) !== 0) {
        throw new Error(`Expected unedited graph isolation to restore pre-edit camera exactly (maxDiff=${maxDiff(afterPlainImg, baselineImg)})`);
    }
    if (Math.abs(scene.camera.getPosition().x - 0.35) > 1e-6) {
        throw new Error(`Expected unrelated API camera position x=0.35 to be preserved, got ${scene.camera.getPosition().x}`);
    }

    // Also test same-scene removePass on editGraph.
    await readOutput(renderContext, editGraph, "Light.color", 32, 32);
    editGraph.removePass("CamShake");
    editGraph.removePass("CamEdit");
    const afterRemoveImg = await readOutput(renderContext, editGraph, "Light.color", 32, 32);
    if (maxDiff(afterRemoveImg, baselineImg) !== 0) {
        throw new Error(`Expected removePass on camera nodes to restore pre-edit camera (maxDiff=${maxDiff(afterRemoveImg, baselineImg)})`);
    }
});

gpuTest("A418.worldBendNodeEdgeOrderingAndRestore", async ({ device, renderContext }) => {
    const scene = makeTestScene(device);

    const plainGraph = new RenderGraph(device, "A418-plain-bend");
    plainGraph.setScene(scene);
    plainGraph.addPass(createPass(device, "GBufferRaster"), "GBuffer");
    plainGraph.addPass(createPass(device, "DeferredLighting"), "Light");
    plainGraph.addEdge("GBuffer.posW", "Light.posW");
    plainGraph.addEdge("GBuffer.normW", "Light.normW");
    plainGraph.addEdge("GBuffer.diffuseOpacity", "Light.diffuseOpacity");
    plainGraph.addEdge("GBuffer.specRough", "Light.specRough");
    plainGraph.addEdge("GBuffer.emissive", "Light.emissive");
    plainGraph.addEdge("GBuffer.matlExtra", "Light.matlExtra");
    plainGraph.markOutput("Light.color");
    const unbentImg = await readOutput(renderContext, plainGraph, "Light.color", 32, 32);

    // Reference render using the v1 WorldBend preset directly.
    const refScene = makeTestScene(device);
    const preset = new WorldBend(
        new Properties({
            pivot: [0, -1, 0],
            direction: [0, 1, 0],
            up: [0, 0, 1],
            bendLength: 3,
            angleDeg: 85,
        }),
    );
    preset.applyTo(refScene, 0, 0);
    refScene.animate(0);
    const refGraph = new RenderGraph(device, "A418-ref-bend");
    refGraph.setScene(refScene);
    refGraph.addPass(createPass(device, "GBufferRaster"), "GBuffer");
    refGraph.addPass(createPass(device, "DeferredLighting"), "Light");
    refGraph.addEdge("GBuffer.posW", "Light.posW");
    refGraph.addEdge("GBuffer.normW", "Light.normW");
    refGraph.addEdge("GBuffer.diffuseOpacity", "Light.diffuseOpacity");
    refGraph.addEdge("GBuffer.specRough", "Light.specRough");
    refGraph.addEdge("GBuffer.emissive", "Light.emissive");
    refGraph.addEdge("GBuffer.matlExtra", "Light.matlExtra");
    refGraph.markOutput("Light.color");
    const refBentImg = await readOutput(renderContext, refGraph, "Light.color", 32, 32);

    // Node graph: add GBuffer BEFORE WorldBend to verify ordering via deformState edge!
    const bendGraph = new RenderGraph(device, "A418-node-bend");
    bendGraph.setScene(scene);
    bendGraph.addPass(createPass(device, "GBufferRaster"), "GBuffer");
    bendGraph.addPass(createPass(device, "DeferredLighting"), "Light");
    bendGraph.addPass(createPass(device, "FrameClock", { frameRate: 24, frameIndex: 0 }), "Clock");
    bendGraph.addPass(
        createPass(device, "WorldBend", {
            pivot: [0, -1, 0],
            direction: [0, 1, 0],
            up: [0, 0, 1],
            bendLength: 3,
            angleDeg: 85,
        }),
        "Bend",
    );
    bendGraph.addEdge("Clock.clock", "Bend.clock");
    bendGraph.addEdge("Bend.deformState", "GBuffer.deformState");
    bendGraph.addEdge("GBuffer.posW", "Light.posW");
    bendGraph.addEdge("GBuffer.normW", "Light.normW");
    bendGraph.addEdge("GBuffer.diffuseOpacity", "Light.diffuseOpacity");
    bendGraph.addEdge("GBuffer.specRough", "Light.specRough");
    bendGraph.addEdge("GBuffer.emissive", "Light.emissive");
    bendGraph.addEdge("GBuffer.matlExtra", "Light.matlExtra");
    bendGraph.markOutput("Light.color");

    const nodeBentImg = await readOutput(renderContext, bendGraph, "Light.color", 32, 32);
    if (!(maxDiff(nodeBentImg, unbentImg) > 0.05)) {
        throw new Error(`Expected WorldBend node to visibly deform scene (maxDiff=${maxDiff(nodeBentImg, unbentImg)})`);
    }
    if (!(maxDiff(nodeBentImg, refBentImg) <= 1e-4)) {
        throw new Error(`Expected WorldBend node to match WorldBend preset (maxDiff=${maxDiff(nodeBentImg, refBentImg)})`);
    }

    // Running plainGraph on the same Scene must restore the undeformed scene cleanly.
    const restoredImg = await readOutput(renderContext, plainGraph, "Light.color", 32, 32);
    if (!(maxDiff(restoredImg, unbentImg) <= 1e-5)) {
        throw new Error(`Expected unedited graph on same Scene to restore undeformed geometry (maxDiff=${maxDiff(restoredImg, unbentImg)})`);
    }
});
