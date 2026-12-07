import {
    AlphaMode, EnvMap, LightType, MaterialType, Properties, RenderGraph, Scene,
    createPass, float2, float3, float4, float4x4,
    type AnalyticLight, type Device, type SceneAnimationData, type SceneMaterialDesc, type SceneMeshDesc,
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

function makeAnimatedScene(
    device: Device,
    meshes: SceneMeshDesc[],
    materials: SceneMaterialDesc[],
    lights: AnalyticLight[],
    animData: SceneAnimationData,
    envVal = 0.0,
): Scene {
    const scene = new Scene(device, meshes, materials, lights, undefined, animData);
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

async function execAndRead(device: Device, graph: RenderGraph, output: string, w: number, h: number): Promise<Float32Array> {
    graph.execute(device.getRenderContext());
    return readOutput(device, graph, output, w, h);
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
    const animData: SceneAnimationData = {
        nodes: [{ name: "QuadNode", parent: -1, transform: float4x4.identity() }],
        channels: [
            {
                nodeID: 0,
                target: "translation",
                times: new Float32Array([0, 1]),
                values: new Float32Array([-1, 0, 0, 1, 0, 0]),
                interpolation: "LINEAR",
            },
        ],
        start: 0,
        duration: 1,
        weightTracks: [],
    };
    const scene = makeAnimatedScene(device, [makeQuadMesh(-0.3, 0.3, -0.3, 0.3, 0, 0, 0)], [whiteMat], [], animData, 0);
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
        samplesPerPixel: 64,
        maxSurfaceBounces: 0,
        useNEE: false,
        useFixedSeed: true,
    });
    blurGraph.addPass(clock, "Clock");
    blurGraph.addPass(pt, "PT");
    blurGraph.addEdge("Clock.clock", "PT.clock");
    blurGraph.markOutput("PT.color");
    blurGraph.setScene(scene);

    const blurBuf = await execAndRead(device, blurGraph, "PT.color", size, size);

    // 2. Sharp reference (shutterTime = 0).
    pt.setProperties(new Properties({ shutterTime: 0 }));
    const sharpBuf = await execAndRead(device, blurGraph, "PT.color", size, size);

    const midY = size >> 1;
    // Center pixel: quad (width 0.6) sweeps [-0.5, +0.5] (span 1.0), so center is covered ~0.6/1.0 = 0.6 of shutter!
    const centerBlur = pixelLuma(blurBuf, size, size >> 1, midY);
    const centerSharp = pixelLuma(sharpBuf, size, size >> 1, midY);
    // Analytic coverage at center: quad covers x=0 while center in [-0.3, +0.3] out of [-0.5, +0.5] => 0.60!
    if (!(centerSharp > 0.95)) throw new Error(`Expected sharp center ~1.0, got ${centerSharp}`);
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
    const animData: SceneAnimationData = {
        nodes: [{ name: "BarNode", parent: -1, transform: float4x4.identity() }],
        channels: [
            {
                nodeID: 0,
                target: "rotation",
                times: new Float32Array([0, 1]),
                values: new Float32Array([0, 0, 0, 1, 0, 0, s45, c45]),
                interpolation: "LINEAR",
            },
        ],
        start: 0,
        duration: 1,
        weightTracks: [],
    };
    const scene = makeAnimatedScene(device, [makeQuadMesh(0.2, 1.5, -0.08, 0.08, 0, 0, 0)], [whiteMat], [], animData, 0);
    scene.animate(0.5);

    const graph = new RenderGraph(device, "A409-rot-arc");
    graph.onResize(size, size);
    const clock = createPass(device, "FrameClock", { frameRate: 1, frameIndex: 0, sourceTime: 0.5, presentationTime: 0.5 });
    const pt = createPass(device, "PathTracer", {
        objectMotionBlur: true,
        shutterTime: 1.0,
        shutterPosition: "Center",
        motionSteps: 3,
        samplesPerPixel: 64,
        maxSurfaceBounces: 0,
        useNEE: false,
        useFixedSeed: true,
    });
    graph.addPass(clock, "Clock");
    graph.addPass(pt, "PT");
    graph.addEdge("Clock.clock", "PT.clock");
    graph.markOutput("PT.color");
    graph.setScene(scene);

    const buf = await execAndRead(device, graph, "PT.color", size, size);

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
    const animData: SceneAnimationData = {
        nodes: [{ name: "QuadNode", parent: -1, transform: float4x4.identity() }],
        channels: [
            {
                nodeID: 0,
                target: "translation",
                times: new Float32Array([0, 1]),
                values: new Float32Array([0, 0, 0, 1, 0, 0]),
                interpolation: "LINEAR",
            },
        ],
        start: 0,
        duration: 1,
        weightTracks: [],
    };
    const scene = makeAnimatedScene(device, [makeQuadMesh(-0.4, 0.4, -0.4, 0.4, 0, 0, 0)], [whiteMat], [], animData, 0);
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
        samplesPerPixel: 32,
        maxSurfaceBounces: 0,
        useNEE: false,
        useFixedSeed: true,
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
    const animData: SceneAnimationData = {
        nodes: [{ name: "EmitterNode", parent: -1, transform: float4x4.identity() }],
        channels: [
            {
                nodeID: 0,
                target: "translation",
                times: new Float32Array([0, 1]),
                values: new Float32Array([-1.2, 0, 0, 1.2, 0, 0]),
                interpolation: "LINEAR",
            },
        ],
        start: 0,
        duration: 1,
        weightTracks: [],
    };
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
    const scene = makeAnimatedScene(device, [emitterMesh, floorMesh], [emitterMat, floorMat], [], animData, 0);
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
            samplesPerPixel: 64,
            maxSurfaceBounces: 1,
            useNEE,
            useBSDFSampling: true,
            useMIS: true,
            emissiveSampler: "Power",
            useFixedSeed: true,
        });
        g.addPass(clock, "Clock");
        g.addPass(pt, "PT");
        g.addEdge("Clock.clock", "PT.clock");
        g.markOutput("PT.color");
        g.setScene(scene);
        return g;
    };

    const neeBuf = await execAndRead(device, makeGraph(true), "PT.color", size, size);
    const bsdfBuf = await execAndRead(device, makeGraph(false), "PT.color", size, size);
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
        { nodes: [], channels: [], start: 0, duration: 0, weightTracks: [] },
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
