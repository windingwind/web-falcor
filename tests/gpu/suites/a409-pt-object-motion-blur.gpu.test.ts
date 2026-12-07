import {
    AlphaMode, EnvMap, MaterialType, Properties, RenderGraph, Scene, TextureManager,
    createPass, float2, float3, float4, quatf,
    type AnalyticLight, type AnimationChannel, type Device, type SceneMaterialDesc, type SceneMeshDesc, type SceneNode,
} from "@web-falcor/falcor";
import { gpuTest } from "../harness/registry.js";
import { readOutput } from "./gltf-finite-read.js";

function makeQuadMesh(
    x0: number, x1: number, y0: number, y1: number, z: number,
    materialID: number, nodeID?: number,
): SceneMeshDesc {
    return {
        materialID,
        ...(nodeID !== undefined ? { nodeID } : {}),
        vertices: [
            new float3(x0, y0, z), new float3(x1, y0, z),
            new float3(x1, y1, z), new float3(x0, y1, z),
        ].map((position, i) => ({
            position,
            normal: new float3(0, 0, 1),
            tangent: new float4(1, 0, 0, 1),
            texCrd: new float2(i === 1 || i === 2 ? 1 : 0, i >= 2 ? 1 : 0),
        })),
        indices: new Uint32Array([0, 1, 2, 0, 2, 3]),
    };
}

function makeFloorMesh(y: number, size: number, materialID: number): SceneMeshDesc {
    return {
        materialID,
        vertices: [
            new float3(-size, y, size), new float3(size, y, size),
            new float3(size, y, -size), new float3(-size, y, -size),
        ].map((position, i) => ({
            position,
            normal: new float3(0, 1, 0),
            tangent: new float4(1, 0, 0, 1),
            texCrd: new float2(i === 1 || i === 2 ? 1 : 0, i >= 2 ? 1 : 0),
        })),
        indices: new Uint32Array([0, 1, 2, 0, 2, 3]),
    };
}

function makeNode(name: string): SceneNode {
    return { parent: -1, name, t: new float3(0, 0, 0), r: quatf.identity(), s: new float3(1, 1, 1) };
}

function makeAnimatedScene(
    device: Device,
    meshes: SceneMeshDesc[],
    materials: SceneMaterialDesc[],
    lights: AnalyticLight[],
    nodes: SceneNode[],
    channels: AnimationChannel[],
    envVal = 0.0,
): Scene {
    const scene = new Scene(device, meshes, materials, lights, new TextureManager(), [], nodes, channels);
    scene.setEnvMap(new EnvMap(device, { width: 1, height: 1, data: new Float32Array([envVal, envVal, envVal, 1]) } as never));
    scene.camera.setPosition(new float3(0, 0, 4));
    scene.camera.setTarget(new float3(0, 0, 0));
    scene.camera.setAspectRatio(1);
    return scene;
}

function pixelLuma(buf: Float32Array, width: number, x: number, y: number): number {
    const i = (y * width + x) * 4;
    return 0.2126 * buf[i]! + 0.7152 * buf[i + 1]! + 0.0722 * buf[i + 2]!;
}

function meanLuma(buf: Float32Array): number {
    let s = 0;
    const n = buf.length / 4;
    for (let i = 0; i < buf.length; i += 4) {
        s += 0.2126 * buf[i]! + 0.7152 * buf[i + 1]! + 0.0722 * buf[i + 2]!;
    }
    return s / Math.max(1, n);
}

async function execAndRead(device: Device, graph: RenderGraph, output: string, w: number, h: number, frames = 1): Promise<Float32Array> {
    let acc: Float32Array | null = null;
    for (let f = 0; f < frames; f++) {
        graph.execute(device.getRenderContext());
        const buf = await readOutput(device, graph, output, w, h);
        if (!acc) acc = new Float32Array(buf);
        else for (let i = 0; i < acc.length; i++) acc[i] = acc[i]! + buf[i]!;
    }
    if (acc && frames > 1) {
        const inv = 1 / frames;
        for (let i = 0; i < acc.length; i++) acc[i] = acc[i]! * inv;
    }
    return acc!;
}

gpuTest("A409.translatingQuadAnalyticCoverage", async ({ device }) => {
    const size = 64;
    const whiteMat: SceneMaterialDesc = {
        name: "White",
        header: { materialType: MaterialType.Standard, alphaMode: AlphaMode.Opaque, emissive: true, twoSidedEmission: true },
        basic: { baseColor: new float4(0, 0, 0, 1), emissive: new float3(1, 1, 1), emissiveFactor: 1 },
    };
    // Quad width = 0.6 centered at x=0, translating from x = -1.0 at t=0 to x = +1.0 at t=1 (speed = 2.0 u/s).
    // At t = 0.5 with frameRate = 1, shutterTime = 0.5, position = "Center" -> open = 0.25 (x=-0.5), close = 0.75 (x=+0.5).
    const channels: AnimationChannel[] = [
        {
            nodeID: 0,
            path: "translation",
            times: new Float32Array([0, 1]),
            values: new Float32Array([-1, 0, 0, 1, 0, 0]),
            interp: "LINEAR",
        },
    ];
    const scene = makeAnimatedScene(device, [makeQuadMesh(-0.3, 0.3, -0.3, 0.3, 0, 0, 0)], [whiteMat], [], [makeNode("QuadNode")], channels, 0);
    scene.animate(0.5);

    // 1. Motion-blurred render via FrameClock -> PathTracer(objectMotionBlur: true).
    const blurGraph = new RenderGraph(device, "A409-trans-blur");
    blurGraph.onResize(size, size);
    const clock = createPass(device, "FrameClock", { frameRate: 1, frameIndex: 0, sourceTime: 0.5, presentationTime: 0.5 });
    const pt = createPass(device, "PathTracer", {
        objectMotionBlur: true,
        shutterTime: 0.5,
        shutterPosition: "Center",
        motionSteps: 3,
        samplesPerPixel: 16,
        maxSurfaceBounces: 0,
        useNEE: false,
    });
    blurGraph.addPass(clock, "Clock");
    blurGraph.addPass(pt, "PT");
    blurGraph.addEdge("Clock.clock", "PT.clock");
    blurGraph.markOutput("PT.color");
    blurGraph.setScene(scene);

    const blurBuf = await execAndRead(device, blurGraph, "PT.color", size, size, 4);

    // 2. Sharp reference (shutterTime = 0).
    pt.setProperties(new Properties({ shutterTime: 0 }));
    const sharpBuf = await execAndRead(device, blurGraph, "PT.color", size, size);

    const midY = size >> 1;
    // Center pixel: quad (width 0.6) sweeps [-0.5, +0.5] (span 1.0), so center is covered ~0.6/1.0 = 0.6 of shutter!
    const centerBlur = pixelLuma(blurBuf, size, size >> 1, midY);
    const centerSharp = pixelLuma(sharpBuf, size, size >> 1, midY);
    let maxBlur = 0, maxSharp = 0;
    for (let x = 0; x < size; x++) {
        maxBlur = Math.max(maxBlur, pixelLuma(blurBuf, size, x, midY));
        maxSharp = Math.max(maxSharp, pixelLuma(sharpBuf, size, x, midY));
    }
    if (!(centerSharp > 0.95)) throw new Error(`Expected sharp center ~1.0, got ${centerSharp} (maxSharp=${maxSharp}, centerBlur=${centerBlur}, maxBlur=${maxBlur})`);
    if (!(Math.abs(centerBlur - 0.6) < 0.12)) {
        throw new Error(`Expected motion-blurred center coverage ~0.60, got ${centerBlur}`);
    }
    // Check that horizontal integral (total energy) is conserved between sharp and blurred renders!
    let sumSharp = 0, sumBlur = 0;
    for (let x = 0; x < size; x++) {
        sumSharp += pixelLuma(sharpBuf, size, x, midY);
        sumBlur += pixelLuma(blurBuf, size, x, midY);
    }
    if (Math.abs(sumBlur - sumSharp) / Math.max(1, sumSharp) > 0.08) {
        throw new Error(`Expected energy conservation along scanline (sharp=${sumSharp.toFixed(2)}, blur=${sumBlur.toFixed(2)})`);
    }
});

gpuTest("A409.rotatingBarShowsArcNotChord", async ({ device }) => {
    const size = 64;
    const whiteMat: SceneMaterialDesc = {
        name: "Bar",
        header: { materialType: MaterialType.Standard, alphaMode: AlphaMode.Opaque, emissive: true, twoSidedEmission: true },
        basic: { baseColor: new float4(0, 0, 0, 1), emissive: new float3(1, 1, 1), emissiveFactor: 1 },
    };
    // Bar along +X from x=0.2 to x=1.5, thin in Y [-0.08, +0.08], rotating 90 deg around Z over [0, 1].
    // With frameRate=1, sourceTime=0.5, shutterTime=1.0, position="Center" -> shutter covers [0, 1] (full 0..90 deg!).
    const s45 = Math.sin(Math.PI / 4);
    const c45 = Math.cos(Math.PI / 4);
    const channels: AnimationChannel[] = [
        {
            nodeID: 0,
            path: "rotation",
            times: new Float32Array([0, 1]),
            values: new Float32Array([0, 0, 0, 1, 0, 0, s45, c45]),
            interp: "LINEAR",
        },
    ];
    const scene = makeAnimatedScene(device, [makeQuadMesh(0.2, 1.5, -0.08, 0.08, 0, 0, 0)], [whiteMat], [], [makeNode("BarNode")], channels, 0);
    scene.animate(0.5);

    const graph = new RenderGraph(device, "A409-rot-arc");
    graph.onResize(size, size);
    const clock = createPass(device, "FrameClock", { frameRate: 1, frameIndex: 0, sourceTime: 0.5, presentationTime: 0.5 });
    const pt = createPass(device, "PathTracer", {
        objectMotionBlur: true,
        shutterTime: 1.0,
        shutterPosition: "Center",
        motionSteps: 3,
        samplesPerPixel: 16,
        maxSurfaceBounces: 0,
        useNEE: false,
    });
    graph.addPass(clock, "Clock");
    graph.addPass(pt, "PT");
    graph.addEdge("Clock.clock", "PT.clock");
    graph.markOutput("PT.color");
    graph.setScene(scene);

    const buf = await execAndRead(device, graph, "PT.color", size, size, 4);

    // Project world point (1.35 * cos45, 1.35 * sin45, 0) = (0.955, 0.955, 0) — strictly OUTSIDE the chord
    // between (1.5, 0) and (0, 1.5) (which passes through (0.75, 0.75))!
    // Check a small 3x3 window around the projected arc pixel to verify nonzero arc radiance.
    const cam = scene.camera;
    const tanHalfFov = Math.tan(0.5 * cam.getFovY());
    const worldSpan = 4.0 * tanHalfFov;
    const arcPx = Math.round(((0.955 / worldSpan) * 0.5 + 0.5) * size);
    const arcPy = Math.round((0.5 - (0.955 / worldSpan) * 0.5) * size);
    let maxArc = 0;
    for (let dy = -2; dy <= 2; dy++) {
        for (let dx = -2; dx <= 2; dx++) {
            const px = Math.min(size - 1, Math.max(0, arcPx + dx));
            const py = Math.min(size - 1, Math.max(0, arcPy + dy));
            maxArc = Math.max(maxArc, pixelLuma(buf, size, px, py));
        }
    }
    if (!(maxArc > 0.03)) {
        throw new Error(`Expected rotating bar to illuminate circular arc outside chord at (${arcPx},${arcPy}), got maxArc=${maxArc}`);
    }
});

gpuTest("A409.coMovingCameraAndObjectStaySharp", async ({ device }) => {
    const size = 64;
    const whiteMat: SceneMaterialDesc = {
        name: "Quad",
        header: { materialType: MaterialType.Standard, alphaMode: AlphaMode.Opaque, emissive: true, twoSidedEmission: true },
        basic: { baseColor: new float4(0, 0, 0, 1), emissive: new float3(1, 1, 1), emissiveFactor: 1 },
    };
    // Object translates from x=0 at t=0 to x=1 at t=1.
    const channels: AnimationChannel[] = [
        {
            nodeID: 0,
            path: "translation",
            times: new Float32Array([0, 1]),
            values: new Float32Array([0, 0, 0, 1, 0, 0]),
            interp: "LINEAR",
        },
    ];
    const scene = makeAnimatedScene(device, [makeQuadMesh(-0.4, 0.4, -0.4, 0.4, 0, 0, 0)], [whiteMat], [], [makeNode("QuadNode")], channels, 0);
    scene.camera.setShutterInterval(0, 1);

    const graph = new RenderGraph(device, "A409-comoving");
    graph.onResize(size, size);
    const clock = createPass(device, "FrameClock", { frameRate: 1, frameIndex: 0, sourceTime: 1.0, presentationTime: 1.0 });
    const pt = createPass(device, "PathTracer", {
        cameraShutter: true,
        objectMotionBlur: true,
        shutterTime: 1.0,
        shutterPosition: "End",
        motionSteps: 3,
        samplesPerPixel: 16,
        maxSurfaceBounces: 0,
        useNEE: false,
        fixedSeed: 1,
    });
    graph.addPass(clock, "Clock");
    graph.addPass(pt, "PT");
    graph.addEdge("Clock.clock", "PT.clock");
    graph.markOutput("PT.color");
    graph.setScene(scene);

    // Frame 1 at x=0 (establishes previous camera pose at x=0).
    scene.camera.setPosition(new float3(0, 0, 4));
    scene.camera.setTarget(new float3(0, 0, 0));
    scene.animate(0);
    clock.setProperties(new Properties({ sourceTime: 0, presentationTime: 0, resetMotion: true }));
    const sharpRef = await execAndRead(device, graph, "PT.color", size, size);

    // Frame 2: camera AND object both move from x=0 to x=1 across [0, 1]!
    scene.camera.setPosition(new float3(1, 0, 4));
    scene.camera.setTarget(new float3(1, 0, 0));
    scene.animate(1);
    clock.setProperties(new Properties({ sourceTime: 1, presentationTime: 1, resetMotion: false }));
    const coMoving = await execAndRead(device, graph, "PT.color", size, size);

    const midY = size >> 1;
    let maxRowDiff = 0;
    for (let x = 0; x < size; x++) {
        maxRowDiff = Math.max(maxRowDiff, Math.abs(pixelLuma(coMoving, size, x, midY) - pixelLuma(sharpRef, size, x, midY)));
    }
    if (!(maxRowDiff < 0.08)) {
        throw new Error(`Expected co-moving camera + object to stay sharp (maxRowDiff=${maxRowDiff})`);
    }
});

gpuTest("A409.movingEmitterNeeBsdfConsistency", async ({ device }) => {
    const size = 32;
    const emitterMat: SceneMaterialDesc = {
        name: "Emitter",
        header: { materialType: MaterialType.Standard, alphaMode: AlphaMode.Opaque, emissive: true, twoSidedEmission: true },
        basic: { baseColor: new float4(0, 0, 0, 1), emissive: new float3(6, 6, 6), emissiveFactor: 1 },
    };
    const floorMat: SceneMaterialDesc = {
        name: "Floor",
        header: { materialType: MaterialType.Standard, alphaMode: AlphaMode.Opaque },
        basic: { baseColor: new float4(0.8, 0.8, 0.8, 1), specular: new float4(0, 0.9, 0, 0) },
    };
    const channels: AnimationChannel[] = [
        {
            nodeID: 0,
            path: "translation",
            times: new Float32Array([0, 1]),
            values: new Float32Array([-1.2, 0, 0, 1.2, 0, 0]),
            interp: "LINEAR",
        },
    ];
    // Overhead moving emissive panel at y=+1.2 illuminating a static diffuse floor at y=-0.6.
    const emitterMesh: SceneMeshDesc = {
        materialID: 0,
        nodeID: 0,
        vertices: [
            new float3(-0.5, 1.2, 0.5), new float3(0.5, 1.2, 0.5),
            new float3(0.5, 1.2, -0.5), new float3(-0.5, 1.2, -0.5),
        ].map((position, i) => ({
            position,
            normal: new float3(0, -1, 0),
            tangent: new float4(1, 0, 0, 1),
            texCrd: new float2(i === 1 || i === 2 ? 1 : 0, i >= 2 ? 1 : 0),
        })),
        indices: new Uint32Array([0, 2, 1, 0, 3, 2]),
    };
    const floorMesh = makeFloorMesh(-0.6, 3.0, 1);
    const scene = makeAnimatedScene(device, [emitterMesh, floorMesh], [emitterMat, floorMat], [], [makeNode("EmitterNode")], channels, 0);
    scene.camera.setPosition(new float3(0, 0.8, 3.2));
    scene.camera.setTarget(new float3(0, -0.6, 0));
    scene.animate(0.5);

    const makeGraph = (useNEE: boolean) => {
        const g = new RenderGraph(device, useNEE ? "A409-emit-nee" : "A409-emit-bsdf");
        g.onResize(size, size);
        const clock = createPass(device, "FrameClock", { frameRate: 1, frameIndex: 0, sourceTime: 0.5, presentationTime: 0.5 });
        const pt = createPass(device, "PathTracer", {
            objectMotionBlur: true,
            shutterTime: 0.8,
            shutterPosition: "Center",
            motionSteps: 3,
            samplesPerPixel: 16,
            maxSurfaceBounces: 1,
            useNEE,
            useBSDFSampling: true,
            useMIS: true,
            emissiveSampler: "Power",
        });
        g.addPass(clock, "Clock");
        g.addPass(pt, "PT");
        g.addEdge("Clock.clock", "PT.clock");
        g.markOutput("PT.color");
        g.setScene(scene);
        return g;
    };

    const neeBuf = await execAndRead(device, makeGraph(true), "PT.color", size, size, 4);
    const bsdfBuf = await execAndRead(device, makeGraph(false), "PT.color", size, size, 4);
    const neeMean = meanLuma(neeBuf);
    const bsdfMean = meanLuma(bsdfBuf);
    if (!(neeMean > 0.05 && bsdfMean > 0.05)) {
        throw new Error(`Expected moving emitter to illuminate floor (nee=${neeMean}, bsdf=${bsdfMean})`);
    }
    const relDiff = Math.abs(neeMean - bsdfMean) / Math.max(neeMean, bsdfMean);
    if (!(relDiff < 0.12)) {
        throw new Error(`Expected NEE and BSDF sampling to agree on moving emitter (nee=${neeMean.toFixed(4)}, bsdf=${bsdfMean.toFixed(4)}, relDiff=${relDiff.toFixed(3)})`);
    }
});

gpuTest("A409.refusesEvenMotionStepsAndConnectedVbuffer", async ({ device }) => {
    let threwEven = false;
    try {
        createPass(device, "PathTracer", { objectMotionBlur: true, motionSteps: 4 });
    } catch {
        threwEven = true;
    }
    if (!threwEven) throw new Error("Expected PathTracer to reject even motionSteps=4 (A1)");

    const scene = makeAnimatedScene(
        device,
        [makeQuadMesh(-1, 1, -1, 1, 0, 0)],
        [{ name: "M", header: { materialType: MaterialType.Standard, alphaMode: AlphaMode.Opaque }, basic: { baseColor: new float4(0.5, 0.5, 0.5, 1) } }],
        [],
        [],
        [],
        0.1,
    );
    const g = new RenderGraph(device, "A409-refuse-vbuf");
    g.onResize(16, 16);
    g.addPass(createPass(device, "GBufferRaster", {}), "G");
    g.addPass(createPass(device, "PathTracer", { objectMotionBlur: true }), "PT");
    g.addEdge("G.vbuffer", "PT.vbuffer");
    g.markOutput("PT.color");
    g.setScene(scene);

    let threwVbuf = false;
    try {
        g.compile(device.getRenderContext());
    } catch {
        threwVbuf = true;
    }
    if (!threwVbuf) throw new Error("Expected PathTracer(objectMotionBlur=true) to refuse connected vbuffer (A5)");
});

gpuTest("A409.hitStopClockMultiClockShutterStaysStatic", async ({ device }) => {
    const size = 64;
    const whiteMat: SceneMaterialDesc = {
        name: "White",
        header: { materialType: MaterialType.Standard, alphaMode: AlphaMode.Opaque, emissive: true, twoSidedEmission: true },
        basic: { baseColor: new float4(0, 0, 0, 1), emissive: new float3(1, 1, 1), emissiveFactor: 1 },
    };
    const channels: AnimationChannel[] = [
        {
            nodeID: 0,
            path: "translation",
            times: new Float32Array([0, 1]),
            values: new Float32Array([-1, 0, 0, 1, 0, 0]),
            interp: "LINEAR",
        },
    ];
    const scene = makeAnimatedScene(device, [makeQuadMesh(-0.3, 0.3, -0.3, 0.3, 0, 0, 0)], [whiteMat], [], [makeNode("QuadNode")], channels, 0);
    // Hold at frame 2 for 3 frames at 4 fps -> frame 3 is inside the hold (sourceTime = 0.5, previousSourceTime = 0.5).
    scene.animate(0.5);

    const g = new RenderGraph(device, "A409-hitstop-shutter");
    g.onResize(size, size);
    const fc = createPass(device, "FrameClock", {
        frameRate: 4,
        frameIndex: 3,
        presentationTime: 3 / 4,
        previousPresentationTime: 2 / 4,
        sourceTime: 3 / 4,
        previousSourceTime: 2 / 4,
    });
    const hs = createPass(device, "HitStopClock", {
        frameRate: 4,
        frameCount: 16,
        events: [{ frame: 2, holdFrames: 3 }],
    });
    const mcs = createPass(device, "MultiClockShutter", {
        frameRate: 4,
        shutterAngleDegrees: 180,
        subSampleCount: 4,
        subSampleIndex: 1,
    });
    const pt = createPass(device, "PathTracer", {
        objectMotionBlur: true,
        shutterTime: 0.5,
        shutterPosition: "Center",
        motionSteps: 3,
        samplesPerPixel: 16,
        maxSurfaceBounces: 0,
        useNEE: false,
        fixedSeed: 1,
    });
    g.addPass(fc, "FC");
    g.addPass(hs, "HS");
    g.addPass(mcs, "MCS");
    g.addPass(pt, "PT");
    g.addEdge("FC.clock", "HS.inClock");
    g.addEdge("HS.clock", "MCS.inClock");
    g.addEdge("MCS.clock", "PT.clock");
    g.markOutput("PT.color");
    g.setScene(scene);

    const heldBuf = await execAndRead(device, g, "PT.color", size, size);
    if (scene.isMotionBlurActive()) {
        throw new Error("Expected HitStop hold through MultiClockShutter to collapse shutter span and deactivate motion blur");
    }

    // Static control: shutterTime = 0 at exact same sourceTime = 0.5.
    const ctrl = new RenderGraph(device, "A409-hitstop-ctrl");
    ctrl.onResize(size, size);
    const ctrlClock = createPass(device, "FrameClock", { frameRate: 4, frameIndex: 0, sourceTime: 0.5, presentationTime: 0.5 });
    const ctrlPt = createPass(device, "PathTracer", {
        objectMotionBlur: true,
        shutterTime: 0,
        motionSteps: 3,
        samplesPerPixel: 16,
        maxSurfaceBounces: 0,
        useNEE: false,
        fixedSeed: 1,
    });
    ctrl.addPass(ctrlClock, "Clock");
    ctrl.addPass(ctrlPt, "PT");
    ctrl.addEdge("Clock.clock", "PT.clock");
    ctrl.markOutput("PT.color");
    ctrl.setScene(scene);
    const ctrlBuf = await execAndRead(device, ctrl, "PT.color", size, size);

    let maxDiff = 0;
    for (let i = 0; i < heldBuf.length; i++) maxDiff = Math.max(maxDiff, Math.abs(heldBuf[i]! - ctrlBuf[i]!));
    if (!(maxDiff < 1e-4)) {
        throw new Error(`Expected FrameClock->HitStopClock->MultiClockShutter->PT during hold to match static control (maxDiff=${maxDiff})`);
    }
});

gpuTest("A409.rotatingEmitterNeeBsdfConsistency", async ({ device }) => {
    const size = 32;
    const emitterMat: SceneMaterialDesc = {
        name: "RotEmitter",
        header: { materialType: MaterialType.Standard, alphaMode: AlphaMode.Opaque, emissive: true, twoSidedEmission: true },
        basic: { baseColor: new float4(0, 0, 0, 1), emissive: new float3(8, 8, 8), emissiveFactor: 1 },
    };
    const floorMat: SceneMaterialDesc = {
        name: "Floor",
        header: { materialType: MaterialType.Standard, alphaMode: AlphaMode.Opaque },
        basic: { baseColor: new float4(0.8, 0.8, 0.8, 1), specular: new float4(0, 0.9, 0, 0) },
    };
    // Rotating emissive panel tilted +/- 40 degrees around Z over [0, 1], changing both position and normal!
    const a0 = (-40 * Math.PI) / 180;
    const a1 = (40 * Math.PI) / 180;
    const channels: AnimationChannel[] = [
        {
            nodeID: 0,
            path: "rotation",
            times: new Float32Array([0, 1]),
            values: new Float32Array([
                0, 0, Math.sin(a0 / 2), Math.cos(a0 / 2),
                0, 0, Math.sin(a1 / 2), Math.cos(a1 / 2),
            ]),
            interp: "LINEAR",
        },
    ];
    const pivot = makeNode("RotEmitterNode");
    pivot.t = new float3(0, 1.2, 0);
    const emitterMesh: SceneMeshDesc = {
        materialID: 0,
        nodeID: 0,
        vertices: [
            new float3(-0.6, 0, 0.6), new float3(0.6, 0, 0.6),
            new float3(0.6, 0, -0.6), new float3(-0.6, 0, -0.6),
        ].map((position, i) => ({
            position,
            normal: new float3(0, -1, 0),
            tangent: new float4(1, 0, 0, 1),
            texCrd: new float2(i === 1 || i === 2 ? 1 : 0, i >= 2 ? 1 : 0),
        })),
        indices: new Uint32Array([0, 2, 1, 0, 3, 2]),
    };
    const floorMesh = makeFloorMesh(-0.6, 3.0, 1);
    const scene = makeAnimatedScene(device, [emitterMesh, floorMesh], [emitterMat, floorMat], [], [pivot], channels, 0);
    scene.camera.setPosition(new float3(0, 0.8, 3.2));
    scene.camera.setTarget(new float3(0, -0.6, 0));
    scene.animate(0.5);

    const makeGraph = (useNEE: boolean) => {
        const g = new RenderGraph(device, useNEE ? "A409-rotemit-nee" : "A409-rotemit-bsdf");
        g.onResize(size, size);
        const clock = createPass(device, "FrameClock", { frameRate: 1, frameIndex: 0, sourceTime: 0.5, presentationTime: 0.5 });
        const pt = createPass(device, "PathTracer", {
            objectMotionBlur: true,
            shutterTime: 0.8,
            shutterPosition: "Center",
            motionSteps: 5,
            samplesPerPixel: 16,
            maxSurfaceBounces: 1,
            useNEE,
            useBSDFSampling: true,
            useMIS: true,
            emissiveSampler: "Power",
        });
        g.addPass(clock, "Clock");
        g.addPass(pt, "PT");
        g.addEdge("Clock.clock", "PT.clock");
        g.markOutput("PT.color");
        g.setScene(scene);
        return g;
    };

    const neeBuf = await execAndRead(device, makeGraph(true), "PT.color", size, size, 4);
    const bsdfBuf = await execAndRead(device, makeGraph(false), "PT.color", size, size, 4);
    const neeMean = meanLuma(neeBuf);
    const bsdfMean = meanLuma(bsdfBuf);
    if (!(neeMean > 0.05 && bsdfMean > 0.05)) {
        throw new Error(`Expected rotating emitter to illuminate floor (nee=${neeMean}, bsdf=${bsdfMean})`);
    }
    const relDiff = Math.abs(neeMean - bsdfMean) / Math.max(neeMean, bsdfMean);
    if (!(relDiff < 0.14)) {
        throw new Error(`Expected NEE and BSDF sampling to agree on rotating emitter (nee=${neeMean.toFixed(4)}, bsdf=${bsdfMean.toFixed(4)}, relDiff=${relDiff.toFixed(3)})`);
    }
});

gpuTest("A409.volumeNeeWithMovingOccluder", async ({ device }) => {
    const size = 32;
    const emitterMat: SceneMaterialDesc = {
        name: "Light",
        header: { materialType: MaterialType.Standard, alphaMode: AlphaMode.Opaque, emissive: true, twoSidedEmission: true },
        basic: { baseColor: new float4(0, 0, 0, 1), emissive: new float3(12, 12, 12), emissiveFactor: 1 },
    };
    const blockerMat: SceneMaterialDesc = {
        name: "Blocker",
        header: { materialType: MaterialType.Standard, alphaMode: AlphaMode.Opaque },
        basic: { baseColor: new float4(0.02, 0.02, 0.02, 1), specular: new float4(0, 1, 0, 0) },
    };
    // Overhead blocker sweeps from x=-2 to x=+2 across the overhead emitter at y=1.5;
    // at t=0.5 (frame time) it sits directly over x=0 blocking the light, while across shutterTime=1.0 it clears the light!
    const channels: AnimationChannel[] = [
        {
            nodeID: 0,
            path: "translation",
            times: new Float32Array([0, 1]),
            values: new Float32Array([-2.5, 0, 0, 2.5, 0, 0]),
            interp: "LINEAR",
        },
    ];
    const lightMesh: SceneMeshDesc = {
        materialID: 0,
        vertices: [
            new float3(-0.6, 2.0, 0.6), new float3(0.6, 2.0, 0.6),
            new float3(0.6, 2.0, -0.6), new float3(-0.6, 2.0, -0.6),
        ].map((position, i) => ({
            position,
            normal: new float3(0, -1, 0),
            tangent: new float4(1, 0, 0, 1),
            texCrd: new float2(i === 1 || i === 2 ? 1 : 0, i >= 2 ? 1 : 0),
        })),
        indices: new Uint32Array([0, 2, 1, 0, 3, 2]),
    };
    const blockerMesh: SceneMeshDesc = {
        materialID: 1,
        nodeID: 0,
        vertices: [
            new float3(-0.7, 1.5, 0.7), new float3(0.7, 1.5, 0.7),
            new float3(0.7, 1.5, -0.7), new float3(-0.7, 1.5, -0.7),
        ].map((position, i) => ({
            position,
            normal: new float3(0, -1, 0),
            tangent: new float4(1, 0, 0, 1),
            texCrd: new float2(i === 1 || i === 2 ? 1 : 0, i >= 2 ? 1 : 0),
        })),
        indices: new Uint32Array([0, 2, 1, 0, 3, 2]),
    };
    const scene = makeAnimatedScene(device, [blockerMesh, lightMesh], [emitterMat, blockerMat], [], [makeNode("BlockerNode")], channels, 0);
    scene.camera.setPosition(new float3(0, 0, 3.5));
    scene.camera.setTarget(new float3(0, 0, 0));
    scene.animate(0.5);

    const makeGraph = (shutterTime: number) => {
        const g = new RenderGraph(device, `A409-vol-${shutterTime}`);
        g.onResize(size, size);
        const clock = createPass(device, "FrameClock", { frameRate: 1, frameIndex: 0, sourceTime: 0.5, presentationTime: 0.5 });
        const pt = createPass(device, "PathTracer", {
            objectMotionBlur: true,
            shutterTime,
            shutterPosition: "Center",
            motionSteps: 3,
            samplesPerPixel: 16,
            maxSurfaceBounces: 1,
            useNEE: true,
            useBSDFSampling: false,
            useMIS: false,
            useGridVolumes: true,
            fogDensity: 0.35,
            fogHeightFalloff: 0,
            fogHeightBase: 0,
            fogAlbedo: [0.9, 0.9, 0.9],
            fogAnisotropy: 0,
            fogMaxDistance: 6,
        });
        g.addPass(clock, "Clock");
        g.addPass(pt, "PT");
        g.addEdge("Clock.clock", "PT.clock");
        g.markOutput("PT.color");
        g.setScene(scene);
        return g;
    };

    const staticFog = await execAndRead(device, makeGraph(0), "PT.color", size, size, 4);
    const movingFog = await execAndRead(device, makeGraph(1.0), "PT.color", size, size, 4);
    const staticMean = meanLuma(staticFog);
    const movingMean = meanLuma(movingFog);
    // At frame time (shutterTime=0), blocker sits directly under light, shadowing the medium below;
    // with shutterTime=1.0, blocker sweeps away for most of the shutter, so volume NEE must see significantly more light!
    if (!(movingMean > staticMean * 1.4 && movingMean > 0.02)) {
        throw new Error(`Expected B1 volume NEE shadow rays to respect rayTime (staticMean=${staticMean.toFixed(4)}, movingMean=${movingMean.toFixed(4)})`);
    }
});

gpuTest("A409.shearedParentInstancePreservesShear", async ({ device }) => {
    const size = 64;
    const whiteMat: SceneMaterialDesc = {
        name: "Sheared",
        header: { materialType: MaterialType.Standard, alphaMode: AlphaMode.Opaque, emissive: true, twoSidedEmission: true },
        basic: { baseColor: new float4(0, 0, 0, 1), emissive: new float3(1, 1, 1), emissiveFactor: 1 },
    };
    // Parent with non-uniform scale (2.0, 0.5, 1.0) -> child rotates 45 deg around Z -> sheared world matrix!
    const parent = makeNode("ParentScale");
    parent.s = new float3(2.0, 0.5, 1.0);
    const child: SceneNode = { parent: 0, name: "ChildRot", t: new float3(0, 0, 0), r: quatf.identity(), s: new float3(1, 1, 1) };
    const a0 = (44 * Math.PI) / 180;
    const a1 = (46 * Math.PI) / 180;
    const channels: AnimationChannel[] = [
        {
            nodeID: 1,
            path: "rotation",
            times: new Float32Array([0, 1]),
            values: new Float32Array([
                0, 0, Math.sin(a0 / 2), Math.cos(a0 / 2),
                0, 0, Math.sin(a1 / 2), Math.cos(a1 / 2),
            ]),
            interp: "LINEAR",
        },
    ];
    const scene = makeAnimatedScene(device, [makeQuadMesh(-0.5, 0.5, -0.5, 0.5, 0, 0, 1)], [whiteMat], [], [parent, child], channels, 0);
    scene.animate(0.5);

    // Render with objectMotionBlur=true (very tiny motion 44..46 deg so shear accuracy is directly compared to static raster).
    const gBlur = new RenderGraph(device, "A409-shear-blur");
    gBlur.onResize(size, size);
    const clock = createPass(device, "FrameClock", { frameRate: 1, frameIndex: 0, sourceTime: 0.5, presentationTime: 0.5 });
    const ptBlur = createPass(device, "PathTracer", {
        objectMotionBlur: true,
        shutterTime: 0.02,
        shutterPosition: "Center",
        motionSteps: 3,
        samplesPerPixel: 16,
        maxSurfaceBounces: 0,
        useNEE: false,
        fixedSeed: 3,
    });
    gBlur.addPass(clock, "Clock");
    gBlur.addPass(ptBlur, "PT");
    gBlur.addEdge("Clock.clock", "PT.clock");
    gBlur.markOutput("PT.color");
    gBlur.setScene(scene);
    const motionBuf = await execAndRead(device, gBlur, "PT.color", size, size);
    if (!scene.isMotionBlurActive()) throw new Error("Expected sheared moving instance to activate motion blur");

    // Reference with objectMotionBlur=false (exact static world matrix with shear).
    const gRef = new RenderGraph(device, "A409-shear-ref");
    gRef.onResize(size, size);
    const vb = createPass(device, "VBufferRaster", {});
    const ptRef = createPass(device, "PathTracer", {
        objectMotionBlur: false,
        samplesPerPixel: 16,
        maxSurfaceBounces: 0,
        useNEE: false,
        fixedSeed: 3,
    });
    gRef.addPass(vb, "VB");
    gRef.addPass(ptRef, "PT");
    gRef.addEdge("VB.vbuffer", "PT.vbuffer");
    gRef.markOutput("PT.color");
    gRef.setScene(scene);
    const refBuf = await execAndRead(device, gRef, "PT.color", size, size);

    // Mean absolute difference must be tiny (< 0.02); dropping shear shifts corners by > 0.25 and gives MAE > 0.08!
    let sumAbs = 0;
    const nPix = size * size;
    for (let y = 0; y < size; y++) {
        for (let x = 0; x < size; x++) {
            sumAbs += Math.abs(pixelLuma(motionBuf, size, x, y) - pixelLuma(refBuf, size, x, y));
        }
    }
    const mae = sumAbs / nPix;
    if (!(mae < 0.025)) {
        throw new Error(`Expected B2 sheared parent instance to match exact static sheared silhouette (mae=${mae.toFixed(4)})`);
    }
});

gpuTest("A409.poseDeformCenterShutterMatchesCurrentPose", async ({ device }) => {
    const size = 64;
    const whiteMat: SceneMaterialDesc = {
        name: "Pose",
        header: { materialType: MaterialType.Standard, alphaMode: AlphaMode.Opaque, emissive: true, twoSidedEmission: true },
        basic: { baseColor: new float4(0, 0, 0, 1), emissive: new float3(1, 1, 1), emissiveFactor: 1 },
    };
    const scene = makeAnimatedScene(device, [makeQuadMesh(-0.3, 0.3, -0.3, 0.3, 0, 0)], [whiteMat], [], [], [], 0);
    // Previous pose at x = -1.0, current pose at x = +0.5 (1.5 units displacement in 1 frame).
    const prevPos = new Float32Array([-1.3, -0.3, 0, -0.7, -0.3, 0, -0.7, 0.3, 0, -1.3, 0.3, 0]);
    const curPos = new Float32Array([0.2, -0.3, 0, 0.8, -0.3, 0, 0.8, 0.3, 0, 0.2, 0.3, 0]);
    scene.setVertexPoses([{ mesh: 0, previous: prevPos, current: curPos }]);
    scene.animate(1 / 24);

    // Tiny shutterTime=0.02 at Center must center the quad at curPos (x = +0.5), NOT midpoint (x = -0.25)!
    const g = new RenderGraph(device, "A409-pose-center");
    g.onResize(size, size);
    const clock = createPass(device, "FrameClock", {
        frameRate: 24,
        frameIndex: 1,
        presentationTime: 1 / 24,
        previousPresentationTime: 0,
        sourceTime: 1 / 24,
        previousSourceTime: 0,
    });
    const pt = createPass(device, "PathTracer", {
        objectMotionBlur: true,
        shutterTime: 0.02,
        shutterPosition: "Center",
        motionSteps: 3,
        samplesPerPixel: 16,
        maxSurfaceBounces: 0,
        useNEE: false,
    });
    g.addPass(clock, "Clock");
    g.addPass(pt, "PT");
    g.addEdge("Clock.clock", "PT.clock");
    g.markOutput("PT.color");
    g.setScene(scene);

    const buf = await execAndRead(device, g, "PT.color", size, size);
    const midY = size >> 1;
    // Compute horizontal center of mass of lit pixels.
    let sumW = 0, sumX = 0;
    for (let x = 0; x < size; x++) {
        const w = pixelLuma(buf, size, x, midY);
        sumW += w;
        sumX += w * x;
    }
    if (!(sumW > 1)) throw new Error("Expected pose-deformed quad to be visible");
    const comX = sumX / sumW;
    // curPos is at +0.5 (right of center > size/2); midpoint would be at -0.25 (left of center < size/2)!
    if (!(comX > size * 0.55)) {
        throw new Error(`Expected B4 pose-deform Center shutter to anchor at current pose x=+0.5 (comX=${comX.toFixed(2)}, expected > ${(size * 0.55).toFixed(1)})`);
    }
});

gpuTest("A409.offPathByteIdenticalToDefault", async ({ device }) => {
    const size = 32;
    const mat: SceneMaterialDesc = {
        name: "Quad",
        header: { materialType: MaterialType.Standard, alphaMode: AlphaMode.Opaque, emissive: true, twoSidedEmission: true },
        basic: { baseColor: new float4(0, 0, 0, 1), emissive: new float3(0.8, 0.4, 0.2), emissiveFactor: 1 },
    };
    const channels: AnimationChannel[] = [
        {
            nodeID: 0,
            path: "translation",
            times: new Float32Array([0, 1]),
            values: new Float32Array([-0.5, 0, 0, 0.5, 0, 0]),
            interp: "LINEAR",
        },
    ];
    const scene = makeAnimatedScene(device, [makeQuadMesh(-0.4, 0.4, -0.4, 0.4, 0, 0, 0)], [mat], [], [makeNode("N")], channels, 0.1);
    scene.animate(0.5);

    const runOff = async (explicitFalse: boolean) => {
        const g = new RenderGraph(device, explicitFalse ? "A409-off-explicit" : "A409-off-default");
        g.onResize(size, size);
        const vb = createPass(device, "VBufferRaster", {});
        const pt = createPass(device, "PathTracer", {
            ...(explicitFalse ? { objectMotionBlur: false } : {}),
            samplesPerPixel: 4,
            maxSurfaceBounces: 1,
            fixedSeed: 7,
        });
        g.addPass(vb, "VB");
        g.addPass(pt, "PT");
        g.addEdge("VB.vbuffer", "PT.vbuffer");
        g.markOutput("PT.color");
        g.setScene(scene);
        const buf = await execAndRead(device, g, "PT.color", size, size);
        return { buf, active: scene.isMotionBlurActive(), define: scene.getSceneDefines().get("SCENE_HAS_MOTION_BLUR") };
    };

    const a = await runOff(false);
    const b = await runOff(true);
    if (a.active || b.active) throw new Error("Expected motionBlurActive=false on off path");
    if (a.define !== undefined || b.define !== undefined) throw new Error(`Expected SCENE_HAS_MOTION_BLUR omitted on off path, got ${a.define} / ${b.define}`);
    const bytesA = new Uint8Array(a.buf.buffer, a.buf.byteOffset, a.buf.byteLength);
    const bytesB = new Uint8Array(b.buf.buffer, b.buf.byteOffset, b.buf.byteLength);
    for (let i = 0; i < bytesA.length; i++) {
        if (bytesA[i] !== bytesB[i]) {
            throw new Error(`Off-path byte mismatch at byte ${i}: ${bytesA[i]} !== ${bytesB[i]}`);
        }
    }
});

gpuTest("A409.nonAffineTurnaroundSourceCurvePreservesBlur", async ({ device }) => {
    const size = 64;
    const whiteMat: SceneMaterialDesc = {
        name: "TurnQuad",
        header: { materialType: MaterialType.Standard, alphaMode: AlphaMode.Opaque, emissive: true, twoSidedEmission: true },
        basic: { baseColor: new float4(0, 0, 0, 1), emissive: new float3(1, 1, 1), emissiveFactor: 1 },
    };
    // Quad translates from x = -0.8 at t=0 to x = +0.8 at t=1.
    const channels: AnimationChannel[] = [
        {
            nodeID: 0,
            path: "translation",
            times: new Float32Array([0, 1]),
            values: new Float32Array([-0.8, 0, 0, 0.8, 0, 0]),
            interp: "LINEAR",
        },
    ];
    const scene = makeAnimatedScene(device, [makeQuadMesh(-0.25, 0.25, -0.25, 0.25, 0, 0, 0)], [whiteMat], [], [makeNode("TurnNode")], channels, 0);
    scene.animate(0);

    // MultiClockShutter with turnaround sourceTimeKeys 0 -> 1 -> 0 across shutter [0.5, 1.5]:
    // endpoints are both source=0 (x=-0.8), while midpoint is source=1 (x=+0.8)!
    const g = new RenderGraph(device, "A409-turnaround");
    g.onResize(size, size);
    const mcs = createPass(device, "MultiClockShutter", {
        frameRate: 1,
        frameIndex: 1,
        shutterAngleDegrees: 360,
        subSampleCount: 1,
        subSampleIndex: 0,
        sourceTimeKeys: [
            { presentation: 0.5, source: 0 },
            { presentation: 1.0, source: 1 },
            { presentation: 1.5, source: 0 },
        ],
    });
    const pt = createPass(device, "PathTracer", {
        objectMotionBlur: true,
        shutterTime: 1.0,
        shutterPosition: "Center",
        motionSteps: 5,
        samplesPerPixel: 16,
        maxSurfaceBounces: 0,
        useNEE: false,
    });
    g.addPass(mcs, "MCS");
    g.addPass(pt, "PT");
    g.addEdge("MCS.clock", "PT.clock");
    g.markOutput("PT.color");
    g.setScene(scene);

    const buf = await execAndRead(device, g, "PT.color", size, size, 4);
    if (!scene.isMotionBlurActive()) {
        throw new Error("Expected turnaround 0->1->0 sourceTimeKeys to keep motionBlurActive=true despite equal endpoints");
    }
    const midY = size >> 1;
    // Center pixel (x=0) is never touched at static t=0 (x=-0.8), ONLY when the quad sweeps across x=0 toward t=1!
    const centerLuma = pixelLuma(buf, size, size >> 1, midY);
    if (!(centerLuma > 0.15)) {
        throw new Error(`Expected turnaround 0->1->0 curve to blur across center pixel (centerLuma=${centerLuma.toFixed(4)})`);
    }
});
