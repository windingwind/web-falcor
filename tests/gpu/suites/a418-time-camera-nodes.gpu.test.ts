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

async function execAndRead(device: Device, graph: RenderGraph, output: string, size = 32): Promise<Float32Array> {
    graph.execute(device.getRenderContext());
    return readOutput(device, graph, output, size, size);
}

gpuTest("A418.frameClockDrivesImpactFrames", async ({ device }) => {
    const size = 32;
    const scene = makeTestScene(device);
    const graph = new RenderGraph(device, "A418-clock");
    graph.onResize(size, size);

    const clock = createPass(device, "FrameClock", { frameRate: 24, frameIndex: 0 });
    const gbuf = createPass(device, "GBufferRaster", {});
    const light = createPass(device, "DeferredLighting", { envLighting: true, shadowMode: "None" });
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
    graph.addEdge("GBuffer.vbuffer", "Light.vbuffer");
    graph.addEdge("Light.color", "Impact.src");
    graph.addEdge("Clock.clock", "Impact.clock");
    graph.markOutput("Impact.dst");
    graph.setScene(scene);

    const f0 = await execAndRead(device, graph, "Impact.dst", size);

    // Advance ONLY FrameClock.frameIndex to 2 (ImpactFrames.frameIndex stays 0!).
    clock.setProperties(new Properties({ frameIndex: 2 }));
    const f2 = await execAndRead(device, graph, "Impact.dst", size);

    if (impact.getProperties().get("frameIndex") !== 0) {
        throw new Error("ImpactFrames.frameIndex property should not have been overwritten");
    }
    if (!(meanLuma(f2) > meanLuma(f0) + 0.3)) {
        throw new Error(`Expected FrameClock.clock to trigger ImpactFrames flash (f0=${meanLuma(f0)}, f2=${meanLuma(f2)})`);
    }
});

gpuTest("A418.cameraEditShakeDollyZoomChainAndIsolation", async ({ device }) => {
    const size = 32;
    const scene = makeTestScene(device);

    // Establish an unrelated live/API camera edit BEFORE running any camera-edit graph.
    scene.camera.setPosition(new float3(0.35, 0.1, 4.0));

    // Plain unedited graph baseline (with the live API camera edit).
    const plainGraph = new RenderGraph(device, "A418-plain-cam");
    plainGraph.onResize(size, size);
    plainGraph.addPass(createPass(device, "GBufferRaster", {}), "GBuffer");
    plainGraph.addPass(createPass(device, "DeferredLighting", { envLighting: true, shadowMode: "None" }), "Light");
    plainGraph.addEdge("GBuffer.vbuffer", "Light.vbuffer");
    plainGraph.markOutput("Light.color");
    plainGraph.setScene(scene);
    const baselineImg = await execAndRead(device, plainGraph, "Light.color", size);

    // Edited graph: deliberately add GBuffer/Light BEFORE CameraEdit -> CameraShake to prove
    // ordering comes from cameraState edges, NOT pass insertion order!
    const editGraph = new RenderGraph(device, "A418-edit-cam");
    editGraph.onResize(size, size);
    editGraph.addPass(createPass(device, "GBufferRaster", {}), "GBuffer");
    editGraph.addPass(createPass(device, "DeferredLighting", { envLighting: true, shadowMode: "None" }), "Light");
    editGraph.addPass(createPass(device, "FrameClock", { frameRate: 24, frameIndex: 6 }), "Clock");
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
    editGraph.addEdge("GBuffer.vbuffer", "Light.vbuffer");
    editGraph.markOutput("Light.color");
    editGraph.setScene(scene);

    const editedImg = await execAndRead(device, editGraph, "Light.color", size);
    if (!(maxDiff(editedImg, baselineImg) > 0.05)) {
        throw new Error(`Expected CameraEdit+CameraShake chain to change render (maxDiff=${maxDiff(editedImg, baselineImg)})`);
    }

    // Running plainGraph on the same Scene must restore the exact pre-edit camera (including the API edit x=0.35!).
    const afterPlainImg = await execAndRead(device, plainGraph, "Light.color", size);
    if (maxDiff(afterPlainImg, baselineImg) !== 0) {
        throw new Error(`Expected unedited graph isolation to restore pre-edit camera exactly (maxDiff=${maxDiff(afterPlainImg, baselineImg)})`);
    }
    if (Math.abs(scene.camera.getPosition().x - 0.35) > 1e-6) {
        throw new Error(`Expected unrelated API camera position x=0.35 to be preserved, got ${scene.camera.getPosition().x}`);
    }

    // Also test same-scene removePass on editGraph.
    await execAndRead(device, editGraph, "Light.color", size);
    editGraph.removePass("CamShake");
    editGraph.removePass("CamEdit");
    const afterRemoveImg = await execAndRead(device, editGraph, "Light.color", size);
    if (maxDiff(afterRemoveImg, baselineImg) !== 0) {
        throw new Error(`Expected removePass on camera nodes to restore pre-edit camera (maxDiff=${maxDiff(afterRemoveImg, baselineImg)})`);
    }
});

gpuTest("A418.worldBendNodeEdgeOrderingAndRestore", async ({ device }) => {
    const size = 32;
    const scene = makeTestScene(device);

    const plainGraph = new RenderGraph(device, "A418-plain-bend");
    plainGraph.onResize(size, size);
    plainGraph.addPass(createPass(device, "GBufferRaster", {}), "GBuffer");
    plainGraph.addPass(createPass(device, "DeferredLighting", { envLighting: true, shadowMode: "None" }), "Light");
    plainGraph.addEdge("GBuffer.vbuffer", "Light.vbuffer");
    plainGraph.markOutput("Light.color");
    plainGraph.setScene(scene);
    const unbentImg = await execAndRead(device, plainGraph, "Light.color", size);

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
    refGraph.onResize(size, size);
    refGraph.addPass(createPass(device, "GBufferRaster", {}), "GBuffer");
    refGraph.addPass(createPass(device, "DeferredLighting", { envLighting: true, shadowMode: "None" }), "Light");
    refGraph.addEdge("GBuffer.vbuffer", "Light.vbuffer");
    refGraph.markOutput("Light.color");
    refGraph.setScene(refScene);
    const refBentImg = await execAndRead(device, refGraph, "Light.color", size);

    // Node graph: add GBuffer BEFORE WorldBend to verify ordering via deformState edge!
    const bendGraph = new RenderGraph(device, "A418-node-bend");
    bendGraph.onResize(size, size);
    bendGraph.addPass(createPass(device, "GBufferRaster", {}), "GBuffer");
    bendGraph.addPass(createPass(device, "DeferredLighting", { envLighting: true, shadowMode: "None" }), "Light");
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
    bendGraph.addEdge("GBuffer.vbuffer", "Light.vbuffer");
    bendGraph.markOutput("Light.color");
    bendGraph.setScene(scene);

    const nodeBentImg = await execAndRead(device, bendGraph, "Light.color", size);
    if (!(maxDiff(nodeBentImg, unbentImg) > 0.05)) {
        throw new Error(`Expected WorldBend node to visibly deform scene (maxDiff=${maxDiff(nodeBentImg, unbentImg)})`);
    }
    if (!(maxDiff(nodeBentImg, refBentImg) <= 1e-4)) {
        throw new Error(`Expected WorldBend node to match WorldBend preset (maxDiff=${maxDiff(nodeBentImg, refBentImg)})`);
    }

    // Running plainGraph on the same Scene must restore the undeformed scene cleanly.
    const restoredImg = await execAndRead(device, plainGraph, "Light.color", size);
    if (!(maxDiff(restoredImg, unbentImg) <= 1e-5)) {
        throw new Error(`Expected unedited graph on same Scene to restore undeformed geometry (maxDiff=${maxDiff(restoredImg, unbentImg)})`);
    }
});

gpuTest("A418.cameraEditTemporalHistoryAndMotionVectors", async ({ device }) => {
    const size = 32;
    const scene = makeTestScene(device); // base camera at [0, 0, 4]
    let jitterTicks = 0;
    scene.camera.setPatternGenerator(
        {
            next: () => {
                jitterTicks++;
                return new float2(0.0, 0.0);
            },
            reset: () => {},
            getSampleCount: () => 1,
        } as never,
        new float2(1 / size, 1 / size),
    );

    const editGraph = new RenderGraph(device, "A418-cam-history");
    editGraph.onResize(size, size);
    const camEdit = createPass(device, "CameraEdit", { origin: [0.8, 0.2, 3.0], target: [0, 0, 0] });
    editGraph.addPass(createPass(device, "GBufferRaster", {}), "GBuffer");
    editGraph.addPass(camEdit, "CamEdit");
    editGraph.addEdge("CamEdit.cameraState", "GBuffer.cameraState");
    editGraph.markOutput("GBuffer.mvec");
    editGraph.setScene(scene);

    // 1. Fixed-edit two-frame zero-motion control (far from base [0, 0, 4]).
    const mvecF1 = await execAndRead(device, editGraph, "GBuffer.mvec", size);
    const mvecF2 = await execAndRead(device, editGraph, "GBuffer.mvec", size);
    if (jitterTicks !== 2) {
        throw new Error(`Expected jitter pattern to advance once per frame (2 total), got ${jitterTicks}`);
    }
    const maxAbs = (buf: Float32Array) => {
        let m = 0;
        for (let i = 0; i < buf.length; i += 4) {
            m = Math.max(m, Math.abs(buf[i]!), Math.abs(buf[i + 1]!));
        }
        return m;
    };
    if (maxAbs(mvecF1) > 1e-5) {
        throw new Error(`Expected zero motion on first frame of CameraEdit, got maxAbs=${maxAbs(mvecF1)}`);
    }
    if (maxAbs(mvecF2) > 1e-5) {
        throw new Error(`Expected zero motion on second frame of constant CameraEdit, got maxAbs=${maxAbs(mvecF2)}`);
    }

    // 2. Changing edit on Frame 3: [0.8, 0.2, 3.0] -> [1.4, 0.2, 3.0].
    // Must match a plain camera moving directly from [0.8, 0.2, 3.0] to [1.4, 0.2, 3.0] (not from base [0, 0, 4]!).
    camEdit.setProperties(new Properties({ origin: [1.4, 0.2, 3.0], target: [0, 0, 0] }));
    const mvecF3 = await execAndRead(device, editGraph, "GBuffer.mvec", size);
    if (jitterTicks !== 3) {
        throw new Error(`Expected jitter pattern to advance once on Frame 3 (3 total), got ${jitterTicks}`);
    }
    if (maxAbs(mvecF3) < 1e-3) {
        throw new Error(`Expected nonzero motion on changing CameraEdit frame 3, got maxAbs=${maxAbs(mvecF3)}`);
    }

    // Verify PathTracer shutter prior-pose accessor sees Frame 2's edited pose [0.8, 0.2, 3.0], not base [0, 0, 4].
    // With current [1.4, 0.2, 3.0], previousOffset = prev - cur = [-0.6, 0, 0].
    scene.camera.setShutterInterval(0, 1);
    const shutter = scene.camera.getShutterMotion();
    if (
        !shutter ||
        Math.abs(shutter.previousOffset.x - -0.6) > 1e-5 ||
        Math.abs(shutter.previousOffset.y) > 1e-5 ||
        Math.abs(shutter.previousOffset.z) > 1e-5
    ) {
        throw new Error(`Expected camera shutter previousOffset [-0.6, 0, 0], got ${JSON.stringify(shutter?.previousOffset)}`);
    }

    // Build exact reference mvec with plain camera moving [0.8, 0.2, 3.0] -> [1.4, 0.2, 3.0].
    const refScene = makeTestScene(device);
    const refGraph = new RenderGraph(device, "A418-cam-history-ref");
    refGraph.onResize(size, size);
    refGraph.addPass(createPass(device, "GBufferRaster", {}), "GBuffer");
    refGraph.markOutput("GBuffer.mvec");
    refGraph.setScene(refScene);
    refScene.camera.setPosition(new float3(0.8, 0.2, 3.0));
    refScene.camera.setTarget(new float3(0, 0, 0));
    await execAndRead(device, refGraph, "GBuffer.mvec", size);
    refScene.camera.setPosition(new float3(1.4, 0.2, 3.0));
    const refMvec = await execAndRead(device, refGraph, "GBuffer.mvec", size);

    if (maxDiff(mvecF3, refMvec) > 1e-5) {
        throw new Error(`Expected changing CameraEdit mvec to match direct pose transition (maxDiff=${maxDiff(mvecF3, refMvec)})`);
    }
});
