import {
    LightType, MaterialType, RenderGraph, SAMPLE_GENERATOR_TINY_UNIFORM, Scene,
    createPass, float2, float3, float4, initScripting, runSceneScript,
    matrixFromRotationAxisAngle, matrixFromScaling, matrixFromTranslation, mulMat,
    type AnalyticLight, type Device, type float4x4,
} from "@web-falcor/falcor";
import { AccumulatePass, PathTracer } from "@web-falcor/render-passes";
import { expectEq, gpuTest } from "../harness/registry.js";
import { readOutput } from "./gltf-finite-read.js";

const kSide = 4;
const kSppPerFrame = 16;
const kBatches = 8;
const kFramesPerBatch = 16;

function makePlaneMesh(y: number, halfSize: number, materialID: number) {
    // Single oversized triangle keeps (0, y, 0) clear of any triangulation seam.
    const positions = [
        new float3(-2 * halfSize, y, -1.5 * halfSize),
        new float3(0, y, 2.5 * halfSize),
        new float3(2 * halfSize, y, -1.5 * halfSize),
    ];
    return {
        materialID,
        vertices: positions.map(position => ({
            position,
            normal: new float3(0, 1, 0),
            tangent: new float4(1, 0, 0, 1),
            texCrd: new float2(0, 0),
        })),
        indices: new Uint32Array([0, 1, 2]),
    };
}

function makeScene(
    device: Device,
    lights: AnalyticLight[],
    options: { mirror?: boolean; blockerY?: number } = {},
): Scene {
    const meshes = [makePlaneMesh(0, 10, 0)];
    const materials = options.mirror
        ? [{
            header: { materialType: MaterialType.Standard },
            basic: {
                baseColor: new float4(1, 1, 1, 1),
                specular: new float4(0, 0, 1, 0), // roughness=0, metallic=1
            },
        }]
        : [{
            header: { materialType: MaterialType.PBRTDiffuse },
            basic: { baseColor: new float4(0.8, 0.8, 0.8, 1) },
        }];
    if (options.blockerY !== undefined) {
        meshes.push(makePlaneMesh(options.blockerY, 10, 1));
        materials.push({
            header: { materialType: MaterialType.PBRTDiffuse },
            basic: { baseColor: new float4(0, 0, 0, 1) },
        });
    }
    const scene = new Scene(device, meshes, materials, lights);
    scene.camera.setPosition(new float3(0, 0.25, 0));
    scene.camera.setTarget(new float3(0, 0, 0));
    scene.camera.setUpVector(new float3(0, 0, -1));
    scene.camera.setAspectRatio(1);
    scene.camera.setFrameHeight(24);
    scene.camera.setFocalLength(10000);
    return scene;
}

function makeAreaTransform(pos: float3, scale: float3, rotAngle: number, rotAxis: float3): float4x4 {
    return mulMat(
        matrixFromTranslation(pos),
        mulMat(matrixFromRotationAxisAngle(rotAngle, rotAxis), matrixFromScaling(scale)),
    );
}

interface MeasureOptions {
    useNEE: boolean;
    useMIS: boolean;
    useLightTree?: boolean;
    maxSurfaceBounces?: number;
    maxSpecularBounces?: number;
    batches?: number;
    framesPerBatch?: number;
}

async function measureRadiance(device: Device, scene: Scene, opts: MeasureOptions) {
    const batches = opts.batches ?? kBatches;
    const framesPerBatch = opts.framesPerBatch ?? kFramesPerBatch;
    const graph = new RenderGraph(device, "A302 AreaLightMIS");
    const tracer = createPass(device, "PathTracer", {
        sampleGenerator: SAMPLE_GENERATOR_TINY_UNIFORM,
        samplesPerPixel: kSppPerFrame,
        fixedSeed: 0,
        useRussianRoulette: false,
        sampleClampDirect: 0,
        sampleClampIndirect: 0,
        maxSurfaceBounces: opts.maxSurfaceBounces ?? 0,
        maxSpecularBounces: opts.maxSpecularBounces ?? 0,
        useNEE: opts.useNEE,
        useMIS: opts.useMIS,
        colorFormat: "RGBA32F",
    }) as PathTracer;
    const accumulation = createPass(device, "AccumulatePass", { precisionMode: "SingleCompensated" }) as AccumulatePass;
    graph.addPass(createPass(device, "VBufferRT", { samplePattern: "Center" }), "V");
    graph.addPass(tracer, "Trace");
    graph.addPass(accumulation, "Accum");
    graph.addEdge("V.vbuffer", "Trace.vbuffer");
    if (opts.useLightTree) {
        const sampler = createPass(device, "PathLightSampler", { mode: "Tree", environmentResolution: 16 });
        graph.addPass(sampler, "Lights");
        graph.addEdge("Lights.distribution", "Trace.lightDistribution");
        graph.addEdge("Lights.environmentImportance", "Trace.environmentImportance");
    }
    graph.addEdge("Trace.color", "Accum.input");
    graph.markOutput("Accum.output");
    graph.onResize(kSide, kSide);
    graph.setScene(scene);

    const batchMeans: number[] = [];
    for (let b = 0; b < batches; b++) {
        accumulation.reset();
        const seedBase = b * framesPerBatch;
        for (let f = 0; f < framesPerBatch; f++) {
            tracer.fixedSeed = seedBase + f;
            graph.execute(device.renderContext);
        }
        const image = await readOutput(device, graph, "Accum.output");
        let sum = 0;
        for (let p = 0; p < kSide * kSide; p++) sum += image[p * 4]!;
        batchMeans.push(sum / (kSide * kSide));
    }

    const mean = batchMeans.reduce((a, b) => a + b, 0) / batches;
    const variance = batches > 1
        ? batchMeans.reduce((a, b) => a + (b - mean) ** 2, 0) / (batches - 1)
        : 0;
    const se = Math.sqrt(variance / batches);
    return { mean, se };
}

gpuTest("A302.AreaLightMIS.rectClosedFormMatchesNeeBsdfAndMis", async ({ device }) => {
    const albedo = 0.8;
    const Le = 10;
    // 2x2 Rect light at y=1 facing downward (-Y): local +Z rotated +pi/2 around X -> (0, -1, 0).
    const rectLight: AnalyticLight = {
        type: LightType.Rect,
        intensity: new float3(Le, Le, Le),
        transMat: makeAreaTransform(new float3(0, 1, 0), new float3(1, 1, 1), Math.PI / 2, new float3(1, 0, 0)),
    };
    const scene = makeScene(device, [rectLight]);
    // Exact Lambertian radiance at (0,0,0) under centered [-a,a]^2 rect at height h (a=1, h=1):
    // L_o = (albedo / pi) * Le * (4 / sqrt(2)) * atan(1 / sqrt(2)).
    const expected = (4 * albedo * Le / (Math.PI * Math.SQRT2)) * Math.atan(Math.SQRT1_2);

    const nee = await measureRadiance(device, scene, { useNEE: true, useMIS: false });
    const bsdf = await measureRadiance(device, scene, { useNEE: false, useMIS: false });
    const mis = await measureRadiance(device, scene, { useNEE: true, useMIS: true });
    const misTree = await measureRadiance(device, scene, { useNEE: true, useMIS: true, useLightTree: true });

    console.log(
        `# A302 Rect expected=${expected.toFixed(6)} ` +
        `NEE=${nee.mean.toFixed(6)}±${nee.se.toFixed(6)} ` +
        `BSDF=${bsdf.mean.toFixed(6)}±${bsdf.se.toFixed(6)} ` +
        `MIS=${mis.mean.toFixed(6)}±${mis.se.toFixed(6)} ` +
        `MIS+Tree=${misTree.mean.toFixed(6)}±${misTree.se.toFixed(6)}`,
    );

    for (const [label, res] of [["NEE", nee], ["BSDF", bsdf], ["MIS", mis], ["MIS+Tree", misTree]] as const) {
        const diff = Math.abs(res.mean - expected);
        const relErr = diff / expected;
        expectEq(relErr < 0.01, true, `${label} relative error ${relErr} < 1%`);
        expectEq(diff <= Math.max(4 * res.se, 0.005 * expected), true, `${label} within 4 SE of closed form`);
    }
    scene.destroy();
});

gpuTest("A302.AreaLightMIS.discEllipsoidBackfaceShadowDisabledAndDeltaMirror", async ({ device }) => {
    const albedo = 0.8;

    // 1. Disc light: radius R=1.2 at height h=1.5 facing downward (-Y), L_e=8.
    // Exact Lambertian radiance at (0,0,0): L_o = albedo * L_e * R^2 / (R^2 + h^2).
    {
        const R = 1.2;
        const h = 1.5;
        const Le = 8;
        const expected = albedo * Le * (R * R) / (R * R + h * h);
        const discLight: AnalyticLight = {
            type: LightType.Disc,
            intensity: new float3(Le, Le, Le),
            transMat: makeAreaTransform(new float3(0, h, 0), new float3(R, R, 1), Math.PI / 2, new float3(1, 0, 0)),
        };
        const scene = makeScene(device, [discLight]);
        const nee = await measureRadiance(device, scene, { useNEE: true, useMIS: false });
        const bsdf = await measureRadiance(device, scene, { useNEE: false, useMIS: false });
        const mis = await measureRadiance(device, scene, { useNEE: true, useMIS: true });
        console.log(
            `# A302 Disc expected=${expected.toFixed(6)} ` +
            `NEE=${nee.mean.toFixed(6)}±${nee.se.toFixed(6)} ` +
            `BSDF=${bsdf.mean.toFixed(6)}±${bsdf.se.toFixed(6)} ` +
            `MIS=${mis.mean.toFixed(6)}±${mis.se.toFixed(6)}`,
        );
        for (const [label, res] of [["Disc NEE", nee], ["Disc BSDF", bsdf], ["Disc MIS", mis]] as const) {
            const diff = Math.abs(res.mean - expected);
            expectEq(diff / expected < 0.01, true, `${label} relative error < 1%`);
            expectEq(diff <= Math.max(4 * res.se, 0.005 * expected), true, `${label} within 4 SE`);
        }
        scene.destroy();
    }

    // 2. Non-uniform Ellipsoid (Sphere light with non-uniform scale + rotation):
    // NEE-only, BSDF-only, and MIS must agree (validating exact Jacobian analyticSphereEffectiveArea).
    {
        const ellipsoidLight: AnalyticLight = {
            type: LightType.Sphere,
            intensity: new float3(12, 12, 12),
            transMat: makeAreaTransform(new float3(0.3, 1.8, -0.2), new float3(1.4, 0.6, 0.9), 0.4, new float3(0, 1, 0)),
        };
        const scene = makeScene(device, [ellipsoidLight]);
        const nee = await measureRadiance(device, scene, { useNEE: true, useMIS: false });
        const bsdf = await measureRadiance(device, scene, { useNEE: false, useMIS: false });
        const mis = await measureRadiance(device, scene, { useNEE: true, useMIS: true });
        console.log(
            `# A302 Ellipsoid NEE=${nee.mean.toFixed(6)}±${nee.se.toFixed(6)} ` +
            `BSDF=${bsdf.mean.toFixed(6)}±${bsdf.se.toFixed(6)} ` +
            `MIS=${mis.mean.toFixed(6)}±${mis.se.toFixed(6)}`,
        );
        expectEq(nee.mean > 1, true, "Ellipsoid illuminates receiver");
        const diffNeeBsdf = Math.abs(nee.mean - bsdf.mean);
        const seNeeBsdf = Math.hypot(nee.se, bsdf.se);
        expectEq(diffNeeBsdf <= Math.max(4 * seNeeBsdf, 0.015 * nee.mean), true, `Ellipsoid NEE vs BSDF diff ${diffNeeBsdf}`);
        const diffNeeMis = Math.abs(nee.mean - mis.mean);
        const seNeeMis = Math.hypot(nee.se, mis.se);
        expectEq(diffNeeMis <= Math.max(4 * seNeeMis, 0.015 * nee.mean), true, `Ellipsoid NEE vs MIS diff ${diffNeeMis}`);
        scene.destroy();
    }

    // 3. Back-facing Rect light (facing +Y, away from receiver): zero in NEE, BSDF, and MIS.
    {
        const backRect: AnalyticLight = {
            type: LightType.Rect,
            intensity: new float3(10, 10, 10),
            transMat: makeAreaTransform(new float3(0, 1, 0), new float3(1, 1, 1), -Math.PI / 2, new float3(1, 0, 0)),
        };
        const scene = makeScene(device, [backRect]);
        for (const [label, opts] of [
            ["Backface NEE", { useNEE: true, useMIS: false, batches: 2, framesPerBatch: 4 }],
            ["Backface BSDF", { useNEE: false, useMIS: false, batches: 2, framesPerBatch: 4 }],
            ["Backface MIS", { useNEE: true, useMIS: true, batches: 2, framesPerBatch: 4 }],
        ] as const) {
            const res = await measureRadiance(device, scene, opts);
            expectEq(res.mean, 0, `${label} yields exact zero`);
        }
        scene.destroy();
    }

    // 4. shadowDisabled (castShadow: false) occluded Rect light: stays NEE-only under MIS (no double-counting, no energy loss).
    {
        const Le = 10;
        const expected = (4 * albedo * Le / (Math.PI * Math.SQRT2)) * Math.atan(Math.SQRT1_2);
        const noShadowRect: AnalyticLight = {
            type: LightType.Rect,
            intensity: new float3(Le, Le, Le),
            castShadow: false,
            transMat: makeAreaTransform(new float3(0, 1, 0), new float3(1, 1, 1), Math.PI / 2, new float3(1, 0, 0)),
        };
        const scene = makeScene(device, [noShadowRect], { blockerY: 0.5 });
        const nee = await measureRadiance(device, scene, { useNEE: true, useMIS: false });
        const mis = await measureRadiance(device, scene, { useNEE: true, useMIS: true });
        const bsdf = await measureRadiance(device, scene, { useNEE: false, useMIS: false, batches: 2, framesPerBatch: 4 });
        console.log(
            `# A302 shadowDisabled expected=${expected.toFixed(6)} ` +
            `NEE=${nee.mean.toFixed(6)} MIS=${mis.mean.toFixed(6)} BSDF=${bsdf.mean.toFixed(6)}`,
        );
        expectEq(Math.abs(nee.mean - expected) / expected < 0.01, true, "shadowDisabled NEE matches unoccluded closed form");
        expectEq(Math.abs(mis.mean - expected) / expected < 0.01, true, "shadowDisabled MIS matches unoccluded closed form");
        expectEq(bsdf.mean, 0, "shadowDisabled BSDF-only is zero");
        scene.destroy();
    }

    // 5. Delta mirror (metallic=1, roughness=0) looking straight up at Rect light: reflects exact L_e with misWeight=1.
    {
        const Le = 10;
        const rectLight: AnalyticLight = {
            type: LightType.Rect,
            intensity: new float3(Le, Le, Le),
            transMat: makeAreaTransform(new float3(0, 1, 0), new float3(1, 1, 1), Math.PI / 2, new float3(1, 0, 0)),
        };
        const scene = makeScene(device, [rectLight], { mirror: true });
        const mis = await measureRadiance(device, scene, {
            useNEE: true, useMIS: true, maxSurfaceBounces: 1, maxSpecularBounces: 1, batches: 2, framesPerBatch: 4,
        });
        const neeOnly = await measureRadiance(device, scene, {
            useNEE: true, useMIS: false, maxSurfaceBounces: 1, maxSpecularBounces: 1, batches: 2, framesPerBatch: 4,
        });
        console.log(`# A302 DeltaMirror expected=${Le} MIS=${mis.mean.toFixed(6)} NEE=${neeOnly.mean.toFixed(6)}`);
        expectEq(Math.abs(mis.mean - Le) / Le < 0.01, true, `Delta mirror MIS ${mis.mean} matches ${Le}`);
        expectEq(Math.abs(neeOnly.mean - Le) / Le < 0.01, true, `Delta mirror NEE-only ${neeOnly.mean} matches ${Le}`);
        scene.destroy();
    }
});

gpuTest("A302.AreaLightMIS.gridVolumeCollisionBehindLampPreservesArrival", async ({ device }) => {
    await initScripting("/node_modules/pyodide");
    const albedo = 0.8;
    const Le = 10;
    // Dense absorbing GridVolume at y in [1.75, 3.25] (strictly behind the Rect light at y=1).
    // Optical depth = 6 * 1.5 = 9 -> exp(-9) ~= 1.2e-4, so ~99.99% of scatter rays passing through
    // the lamp undergo a real grid-volume collision behind it. Analytic area-light arrivals
    // up to the medium collision distance must be accumulated before handleVolumeScatter runs.
    const source = [
        "v = GridVolume('medium')",
        "v.densityGrid = Grid.createBox(6, 1.5, 6, 0.25)",
        "v.densityScale = 6.0",
        "v.albedo = float3(0, 0, 0)",
        "sceneBuilder.addGridVolume(v, sceneBuilder.addNode('MediumNode', Transform(translation=float3(0, 2.5, 0))))",
        "m = PBRTDiffuseMaterial('Floor')",
        "m.baseColor = float4(0.8, 0.8, 0.8, 1)",
        // Offset quad by x=1.5 so its diagonal seam stays clear of (0, 0, 0).
        "sceneBuilder.addMeshInstance(sceneBuilder.addNode('FloorNode', Transform(translation=float3(1.5, 0, 0))), sceneBuilder.addTriangleMesh(TriangleMesh.createQuad(float2(20, 20)), m))",
        "light = RectLight('Key')",
        "light.position = float3(0, 1, 0)",
        "light.scaling = float3(1, 1, 1)",
        `light.rotation = float3(${Math.PI / 2}, 0, 0)`,
        "light.intensity = float3(10, 10, 10)",
        "sceneBuilder.addLight(light)",
    ].join("\n");
    const scene = await runSceneScript(device, source, "");
    scene.camera.setPosition(new float3(0, 0.25, 0));
    scene.camera.setTarget(new float3(0, 0, 0));
    scene.camera.setUpVector(new float3(0, 0, -1));
    scene.camera.setAspectRatio(1);
    scene.camera.setFrameHeight(24);
    scene.camera.setFocalLength(10000);

    const expected = (4 * albedo * Le / (Math.PI * Math.SQRT2)) * Math.atan(Math.SQRT1_2);
    const nee = await measureRadiance(device, scene, { useNEE: true, useMIS: false });
    const bsdf = await measureRadiance(device, scene, { useNEE: false, useMIS: false });
    const mis = await measureRadiance(device, scene, { useNEE: true, useMIS: true });
    console.log(
        `# A302 GridVolumeBehindLamp expected=${expected.toFixed(6)} ` +
        `NEE=${nee.mean.toFixed(6)}±${nee.se.toFixed(6)} ` +
        `BSDF=${bsdf.mean.toFixed(6)}±${bsdf.se.toFixed(6)} ` +
        `MIS=${mis.mean.toFixed(6)}±${mis.se.toFixed(6)}`,
    );
    for (const [label, res] of [["VolumeBehind NEE", nee], ["VolumeBehind BSDF", bsdf], ["VolumeBehind MIS", mis]] as const) {
        const diff = Math.abs(res.mean - expected);
        expectEq(diff / expected < 0.01, true, `${label} relative error ${diff / expected} < 1%`);
        expectEq(diff <= Math.max(4 * res.se, 0.005 * expected), true, `${label} within 4 SE`);
    }
    scene.destroy();
});
