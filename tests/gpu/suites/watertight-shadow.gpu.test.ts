import { ComputePass, EnvMap, Properties, RenderGraph, ResourceBindFlags, Scene, float2, float3, float4, float4x4, type Device } from "@web-falcor/falcor";
import { MinimalPathTracer, PathTracer, VBufferRT } from "@web-falcor/render-passes";
import { expectClose, expectEq, gpuTest } from "../harness/registry.js";

type Point2 = readonly [number, number];
const fan: readonly Point2[] = [[0.5, 0.5], [0, 0], [1, 0], [1, 1], [0, 1]];
const triangles = [[0, 1, 2], [0, 2, 3], [0, 3, 4], [0, 4, 1]] as const;

/** Independent FP64 plane/edge oracle. Shared edges and vertices may have multiple owners. */
function triangleOwners(x: number, y: number): number[] {
    const edge = (a: Point2, b: Point2) => (b[0] - a[0]) * (y - a[1]) - (b[1] - a[1]) * (x - a[0]);
    return triangles.flatMap(([a, b, c], i) =>
        edge(fan[a]!, fan[b]!) >= 0 && edge(fan[b]!, fan[c]!) >= 0 && edge(fan[c]!, fan[a]!) >= 0 ? [i] : []);
}

async function checkFan(device: Device, focus?: { scale: number; mirror: number; ray: number }) {
    const cases = [
        ...fan.map(([x, y]) => ({ x, y, near: 0, far: 2 })),
        ...fan.slice(1).map(([x, y]) => ({ x: (x + 0.5) / 2, y: (y + 0.5) / 2, near: 0, far: 2 })),
        { x: 0.25, y: 0.25 - 2 ** -14, near: 0, far: 2 },
        { x: 0.25, y: 0.25 + 2 ** -14, near: 0, far: 2 },
        { x: 0.5, y: 0.5, near: 0, far: 0.5 },
        { x: 0.5, y: 0.5, near: 1.5, far: 2 },
        { x: -0.125, y: 0.5, near: 0, far: 2 },
    ];
    // Deterministic direction variation on the oblique and grazing paths. Dyadic
    // coordinates keep world-space hits exactly on the intended edge in float32.
    let seed = 0x17a209;
    const directions = Array.from({ length: 16 }, (_, i) => {
        seed = (Math.imul(seed, 1664525) + 1013904223) >>> 0;
        const dz = i % 2 === 0 ? -1 : -1 / 1024;
        return [((seed & 31) - 16) / 16, (((seed >>> 8) & 31) - 16) / 16, dz] as const;
    });
    for (const scale of [2 ** -10, 1, 2 ** 15]) {
        for (const mirror of [1, -1]) {
            if (focus && (focus.scale !== scale || focus.mirror !== mirror)) continue;
            const xScale = mirror * 2 * scale;
            const yScale = scale / 2;
            const offset = [4 * scale, -8 * scale, 16 * scale] as const;
            const transform = float4x4.fromRows([
                [xScale, 0, 0, offset[0]],
                [0, yScale, 0, offset[1]],
                [0, 0, scale, offset[2]],
                [0, 0, 0, 1],
            ]);
            const vertices = fan.map(([x, y]) => ({
                position: new float3(x, y, 0),
                normal: new float3(0, 0, 1),
                tangent: new float4(1, 0, 0, 1),
                texCrd: new float2(0, 0),
            }));
            const scene = new Scene(device, [{ vertices, materialID: 0, transform,
                indices: new Uint32Array(triangles.flat()) }],
                [{ basic: { baseColor: new float4(1, 1, 1, 1) } }]);
            const pass = ComputePass.create(device, { path: "WebFalcor/WatertightShadowTest.cs.slang", defines: scene.getSceneDefines() });
            const packed = new Float32Array(directions.length * cases.length * 8);
            for (const [directionIndex, [dx, dy, dz]] of directions.entries()) {
                for (const [caseIndex, { x, y, near, far }] of cases.entries()) {
                    packed.set([
                        offset[0] + x * xScale - dx * scale,
                        offset[1] + y * yScale - dy * scale,
                        offset[2] - dz * scale,
                        near * scale, dx, dy, dz, far * scale,
                    ], (directionIndex * cases.length + caseIndex) * 8);
                }
            }
            const count = packed.length / 8;
            const rays = device.createStructuredBuffer(16, count * 2, ResourceBindFlags.ShaderResource);
            const results = device.createStructuredBuffer(16, count, ResourceBindFlags.ShaderResource | ResourceBindFlags.UnorderedAccess);
            try {
                rays.setBlob(packed);
                const root = pass.getRootVar();
                scene.bindShaderData(root);
                root["CB"]["gRayCount"] = count;
                root["CB"]["gShadowSegments"] = 0;
                root["gRays"] = rays;
                root["gResults"] = results;
                pass.execute(device.renderContext, count);
                const measured = new Float32Array((await device.renderContext.readBuffer(results)).buffer);
                for (let i = 0; i < count; ++i) {
                    if (focus && i !== focus.ray) continue;
                    const start = i * 8;
                    if (focus) {
                        expectEq(Object.is(packed[start + 4], 0), true, "focused ray has positive-zero x direction");
                        expectEq(packed[start]!, offset[0], "focused ray is on the x slab face");
                    }
                    const distance = (offset[2] - packed[start + 2]!) / packed[start + 6]!;
                    const x = (packed[start]! + distance * packed[start + 4]! - offset[0]) / xScale;
                    const y = (packed[start + 1]! + distance * packed[start + 5]! - offset[1]) / yScale;
                    const owners = distance >= packed[start + 3]! && distance <= packed[start + 7]! ? triangleOwners(x, y) : [];
                    const label = `scale ${scale}, mirror ${mirror}, ray ${i}`;
                    expectEq(measured[i * 4 + 2], owners.length ? 1 : 0, `any-hit at ${label}`);
                    if (owners.length) {
                        expectClose(measured[i * 4]! / scale, distance / scale, 1e-5, `closest distance at ${label}`);
                        expectEq(owners.includes(measured[i * 4 + 1]!), true, `triangle owner at ${label}`);
                    } else {
                        expectEq(measured[i * 4], -1, `closest miss at ${label}`);
                    }
                }
            } finally {
                rays.destroy();
                results.destroy();
            }
        }
    }
}

gpuTest("WatertightShadow.sharedEdgesVerticesAndSegmentBounds", async ({ device }) => {
    await checkFan(device);
});

gpuTest("WatertightShadow.parallelFaceRay169", async ({ device }) => {
    // At the open fan corner, direction.x is +0 and the ray lies on the x slab.
    await checkFan(device, { scale: 2 ** -10, mirror: 1, ray: 169 });
});

gpuTest("WatertightShadow.terminatorGeometryLift", async ({ device }) => {
    const scene = new Scene(device, [], []);
    const pass = ComputePass.create(device, { path: "WebFalcor/WatertightShadowTest.cs.slang", defines: scene.getSceneDefines() });
    const count = 7;
    const rays = device.createStructuredBuffer(16, count * 2, ResourceBindFlags.ShaderResource);
    const results = device.createStructuredBuffer(16, count, ResourceBindFlags.ShaderResource | ResourceBindFlags.UnorderedAccess);
    try {
        rays.setBlob(new Float32Array([
            1, 0.05, 0.1, 0, 0, 0, 1, 1,
            0.05, 0.02, 0.1, 0, 0, 0, 1, 1,
            1, 0.05, 0.1, 0, 0, 0, 1, 1,
            0.05, 0.02, 0, 0, 0, 0, 1, 1,
            0.5, 0, 0, 0, 0, 0, 1, 1,
            0.5, 0.5, 0, 0, 0, 0, 1, 1,
            Math.SQRT1_2, 0.25, 0, 0, 0, 0, 1, 1,
        ]));
        const root = pass.getRootVar();
        scene.bindShaderData(root);
        root["CB"]["gRayCount"] = count;
        root["CB"]["gShadowSegments"] = 3;
        root["gRays"] = rays;
        root["gResults"] = results;
        pass.execute(device.renderContext, count);
        const lift = new Float32Array((await device.renderContext.readBuffer(results)).buffer);
        for (let channel = 0; channel < 3; channel++) expectEq(lift[channel], 0, "flat triangle lift");
        expectClose(lift[4]!, 0.0225, 1e-6, "smooth lift x");
        expectEq(lift[5], 0, "smooth lift y");
        expectClose(lift[6]!, 0.15, 1e-6, "smooth lift z");
        expectEq(lift[7], 1, "two grazing cosines");
        expectClose(lift[11]!, 0.5, 1e-6, "grazing geometric cosine only");
        expectEq(lift[15], 0, "zero cutoff disables lift");
        expectEq(lift[16], 1, "zero shading offset is neutral");
        expectEq(lift[20], 0, "shifted cosine terminates past 90 degrees");
        expectClose(lift[24]!, Math.SQRT1_2, 1e-6, "diffuse shading weight at 45 degrees");
    } finally {
        rays.destroy();
        results.destroy();
        scene.destroy();
    }
});

gpuTest("WatertightShadow.boundedReceiverAndFiniteLightEndpoint", async ({ device }) => {
    const worldZ = 2 ** 15;
    const quad = (x: number, y: number, z: number, radiusX: number, radiusY: number) => ({
        materialID: 0,
        vertices: [[-1, -1], [1, -1], [1, 1], [-1, 1]].map(([u, v]) => ({
            position: new float3(u! * radiusX, v! * radiusY, 0),
            normal: new float3(0, 0, 1),
            tangent: new float4(1, 0, 0, 1),
            texCrd: new float2(0, 0),
        })),
        transform: float4x4.fromRows([[1, 0, 0, x], [0, 1, 0, y], [0, 0, 1, z], [0, 0, 0, 1]]),
        indices: new Uint32Array([0, 1, 2, 0, 2, 3]),
    });
    const scene = new Scene(device, [
        quad(0, 3, worldZ, 20, 6),                // Receiver extends beneath each grazing path.
        quad(4, 2, worldZ + 0.125, 1, 0.5),      // Opaque blocker before the analytic light.
        quad(12, 4, worldZ + 0.375, 3, 0.5),     // Opaque blocker beyond the analytic light.
        quad(8, 6, worldZ + 0.25, 1, 0.5),       // Area light surface at the selected point.
    ], [{ basic: { baseColor: new float4(1, 1, 1, 1) } }]);
    const pass = ComputePass.create(device, { path: "WebFalcor/WatertightShadowTest.cs.slang", defines: scene.getSceneDefines() });
    const rays = device.createStructuredBuffer(16, 8, ResourceBindFlags.ShaderResource);
    const results = device.createStructuredBuffer(16, 4, ResourceBindFlags.ShaderResource | ResourceBindFlags.UnorderedAccess);
    try {
        rays.setBlob(new Float32Array([0, 2, 4, 6].flatMap(y => [0, y, worldZ - 0.125, 0, 0, 0, 1, 0.1875])));
        const root = pass.getRootVar();
        scene.bindShaderData(root);
        root["CB"]["gRayCount"] = 4;
        root["CB"]["gShadowSegments"] = 1;
        root["gRays"] = rays;
        root["gResults"] = results;
        pass.execute(device.renderContext, 4);
        const measured = new Float32Array((await device.renderContext.readBuffer(results)).buffer);
        const expected = [0, 1, 0, 0];
        for (const [i, blocked] of expected.entries()) {
            const offset = i * 4;
            expectEq(measured[offset], blocked, `segment ${i} occlusion`);
            expectEq(measured[offset + 1]! > 0 && measured[offset + 1]! < 0.125, true, `segment ${i} receiver advance`);
            expectClose(measured[offset + 2]!, 0, 1e-4, `segment ${i} reaches its endpoint`);
        }
        expectEq(measured[15]! < 0 && measured[15]! > -0.125, true, "emissive endpoint remains on the receiver-facing side");
    } finally {
        rays.destroy();
        results.destroy();
    }
});

async function testEmissiveVisibility(device: Device, rtxdi: boolean) {
    const makeVertex = (x: number, y: number) => ({
        position: new float3(x, y, 0), normal: new float3(0, 0, 1),
        tangent: new float4(1, 0, 0, 1), texCrd: new float2(x, y),
    });
    const plate = {
        materialID: 0,
        vertices: [makeVertex(0, 0), makeVertex(1, 0), makeVertex(1, 1), makeVertex(0, 1)],
        indices: new Uint32Array([0, 1, 2, 0, 2, 3]),
    };
    const mirror = float4x4.fromRows([[-1, 0, 0, 3], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]]);
    const blocker = float4x4.fromRows([[0.5, 0, 0, 0.5], [0, 0.125, 0, 0], [0, 0, 1, 0.5], [0, 0, 0, 1]]);
    const strip = {
        materialID: 0,
        vertices: [
            makeVertex(-1.25, -20.100000381469727),
            makeVertex(26.25, -19.899999618530273),
            makeVertex(-1.25, -19.899999618530273),
            makeVertex(26.25, -20.100000381469727),
        ],
        indices: new Uint32Array([0, 1, 2, 1, 0, 3]),
        transform: float4x4.fromRows([[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, -0.5], [0, 0, 0, 1]]),
    };
    const scene = new Scene(device, [
        plate,
        { ...plate, transform: mirror },
        { ...plate, materialID: 1, transform: blocker },
        strip,
    ], [
        { header: { emissive: true }, basic: { baseColor: new float4(1, 1, 1, 1), emissive: new float3(1, 1, 1) } },
        { basic: { baseColor: new float4(1, 1, 1, 1) } },
    ]);
    const segment = (x: number, y: number) => [x, y, 1, 0, 0, 0, -1, 1];
    const cases: { ray: number[]; target: number; visible: boolean; label: string; lightType?: number }[] = [
        { ray: segment(0.75, 0.25), target: 0, visible: true, label: "sampled triangle" },
        { ray: segment(0.25, 0.75), target: 0, visible: false, label: "different primitive in the same instance" },
        { ray: segment(2.25, 0.25), target: 0, visible: false, label: "same primitive in a mirrored instance" },
        { ray: segment(2.25, 0.25), target: 2, visible: true, label: "mirrored instance is the sampled target" },
        { ray: segment(0.75, 0.0625), target: 0, visible: false, label: "unrelated occluder before the target" },
        // Exact represented FP32 rays from the three Materials regressions.
        { ray: [12.47243881225586, -20.008163452148438, 4.85772755354219e-10, 0, -0.9216856360435486, 0.0701872929930687, -0.38153553009033203, 1.3104933500289917], target: 4, visible: true, label: "Materials (127, 227) frame 2" },
        { ray: [12.530887603759766, -18.498117446899414, -0.0229131318628788, 0, 0.8326692581176758, -0.5274267196655273, -0.16876894235610962, 2.8268628120422363], target: 5, visible: true, label: "Materials (174, 223) frame 0" },
        { ray: [18.460681915283203, -20.45417022705078, 2.7069756214359586e-08, 0, -0.9264844059944153, 0.24325910210609436, -0.2871437668800354, 1.7412872314453125], target: 5, visible: true, label: "Materials (187, 232) frame 1" },
    ];
    const defines = scene.getSceneDefines();
    if (rtxdi) {
        defines.add("A366_RTXDI_ENDPOINT", 1).add("RTXDI_INSTALLED", 1);
        cases.push(
            { ray: segment(0.75, 0.25), target: 0, visible: false, lightType: 1, label: "analytic light uses sentinel" },
            { ray: segment(0.75, 0.25), target: 0, visible: false, lightType: 2, label: "environment uses sentinel" },
        );
    }
    const pass = ComputePass.create(device, { path: "WebFalcor/WatertightShadowTest.cs.slang", defines });
    const rays = device.createStructuredBuffer(16, cases.length * 3, ResourceBindFlags.ShaderResource);
    const results = device.createStructuredBuffer(16, cases.length, ResourceBindFlags.ShaderResource | ResourceBindFlags.UnorderedAccess);
    try {
        rays.setBlob(new Float32Array([
            ...cases.flatMap(({ ray }) => ray),
            ...cases.flatMap(({ target, lightType }) => [target, lightType ?? 0, 0, 0]),
        ]));
        const root = pass.getRootVar();
        scene.bindShaderData(root);
        root["CB"]["gRayCount"] = cases.length;
        root["CB"]["gShadowSegments"] = 2;
        root["gRays"] = rays;
        root["gResults"] = results;
        pass.execute(device.renderContext, cases.length);
        const measured = new Float32Array((await device.renderContext.readBuffer(results)).buffer);
        for (const [i, { target, visible, label, lightType }] of cases.entries()) {
            expectEq(measured[i * 4], 0, `missing identity preserves visibility behavior: ${label}`);
            expectEq(measured[i * 4 + 1], Number(visible), label);
            const noEndpoint = Math.fround(0xffffffff);
            expectEq(measured[i * 4 + 2], lightType ? noEndpoint : target < 4 ? target / 2 : 3, `instance ID: ${label}`);
            expectEq(measured[i * 4 + 3], lightType ? noEndpoint : target % 2, `primitive ID: ${label}`);
        }
    } finally {
        rays.destroy();
        results.destroy();
        scene.destroy();
    }
}

gpuTest("WatertightShadow.emissiveVisibilitySkipsOnlyTargetTriangle", async ({ device }) => {
    await testEmissiveVisibility(device, false);
});

gpuTest("RTXDI.emissiveVisibilitySkipsOnlyTargetTriangle", async ({ device }) => {
    await testEmissiveVisibility(device, true);
});

gpuTest("WatertightShadow.fusedFmaProductTail", async ({ device }) => {
    const pairs = [[1 + 2 ** -13, 1 - 2 ** -13], [1 + 2 ** -23, 1 + 2 ** -23]];
    for (const exponent of [-20, -8, 0, 8, 20]) {
        for (const signA of [1, -1]) {
            for (const signB of [1, -1]) {
                pairs.push([signA * (1 + 23 * 2 ** -23) * 2 ** exponent, signB * (1 + 19 * 2 ** -23)]);
                pairs.push([signA * (1 + 3 * 2 ** -23), signB * (1 - 13 * 2 ** -24) * 2 ** exponent]);
            }
        }
    }
    const scene = new Scene(device, [], [], []);
    const rays = device.createStructuredBuffer(16, pairs.length, ResourceBindFlags.ShaderResource);
    const results = device.createStructuredBuffer(16, pairs.length, ResourceBindFlags.UnorderedAccess);
    try {
        rays.setBlob(new Float32Array(pairs.flatMap(([a, b]) => [a!, b!, 0, 0])));
        const pass = ComputePass.create(device, {
            path: "WebFalcor/WatertightShadowTest.cs.slang",
            defines: scene.getSceneDefines().addAll({ A209_FMA_WITNESS: 1 }),
        });
        const root = pass.getRootVar();
        root["CB"]["gRayCount"] = pairs.length;
        root["gRays"] = rays;
        root["gResults"] = results;
        pass.execute(device.renderContext, pairs.length);
        const output = new Float32Array((await device.renderContext.readBuffer(results)).buffer);
        for (const [i, pair] of pairs.entries()) {
            // A binary32 product has at most 48 significant bits, so binary64
            // also preserves the residual against the rounded binary32 product.
            const exact = Math.fround(pair[0]!) * Math.fround(pair[1]!);
            const rounded = Math.fround(exact);
            const tail = Math.fround(exact - rounded);
            expectEq(tail !== 0, true, `nonzero witness tail ${i}`);
            expectEq(output[4 * i], rounded, `rounded binary32 product ${i}`);
            expectEq(output[4 * i + 1], tail, `fused product tail ${i}`);
            expectEq(output[4 * i + 2], -tail, `negative fused product tail ${i}`);
        }
        console.error(`# A209_FILTER_FMA_TAIL ${JSON.stringify({ cases: pairs.length, exact: pairs.length })}`);
    } finally {
        rays.destroy();
        results.destroy();
        scene.destroy();
    }
});

gpuTest("WatertightShadow.boundedScatterReflectionOriginCavity", async ({ device }) => {
    // A455: at y = 128, legacy sd.computeRayOrigin() steps 256 ULPs (~3.9e-3), jumping past
    // a 0.001-tall cavity ceiling straight into the unit white sky (mean ~1.0). Bounded
    // triangle position error stays inside the cavity (mean << 0.02, matching Cycles).
    const baseY = 128;
    const ceilingGap = 0.001;
    const halfSize = 1;
    const makePlane = (y: number, ny: number, materialID: number) => ({
        materialID,
        vertices: [
            [-halfSize, -halfSize],
            [halfSize, -halfSize],
            [halfSize, halfSize],
            [-halfSize, halfSize],
        ].map(([x, z]) => ({
            position: new float3(x!, y, z!),
            normal: new float3(0, ny, 0),
            tangent: new float4(1, 0, 0, 1),
            texCrd: new float2(0, 0),
        })),
        indices: ny > 0 ? new Uint32Array([0, 2, 1, 0, 3, 2]) : new Uint32Array([0, 1, 2, 0, 2, 3]),
    });

    const scene = new Scene(
        device,
        [
            makePlane(baseY, 1, 0),                   // White diffuse floor
            makePlane(baseY + ceilingGap, -1, 1),     // Black opaque lid 0.001 above floor
        ],
        [
            { basic: { baseColor: new float4(1, 1, 1, 1), specular: new float4(0, 1, 0, 0) } },
            { basic: { baseColor: new float4(0, 0, 0, 1), specular: new float4(0, 1, 0, 0) } },
        ],
    );
    scene.setEnvMap(
        EnvMap.createFromDecoded(device, {
            image: { width: 1, height: 1, data: new Float32Array([1, 1, 1, 1]) },
            bytes: new Uint8Array(),
            isExr: false,
            path: "a455-unit-sky",
        }),
    );
    scene.camera.setPosition(new float3(0, baseY + 0.0005, 0));
    scene.camera.setTarget(new float3(0, baseY, 0));
    scene.camera.setUpVector(new float3(0, 0, -1));
    scene.camera.nearPlane = 1e-5;
    scene.camera.farPlane = 0.2;

    const W = 32;
    const H = 32;
    const renderMean = async (tracer: "PathTracer" | "MinimalPathTracer") => {
        const g = new RenderGraph(device, `A455Cavity_${tracer}`);
        g.setScene(scene);
        g.addPass(new VBufferRT(device, new Properties({ samplePattern: "Center" })), "V");
        if (tracer === "PathTracer") {
            g.addPass(
                new PathTracer(
                    device,
                    new Properties({
                        maxSurfaceBounces: 1,
                        maxDiffuseBounces: 1,
                        maxSpecularBounces: 1,
                        maxTransmissionBounces: 1,
                        samplesPerPixel: 8,
                        useNEE: false,
                        useRussianRoulette: false,
                    }),
                ),
                "PT",
            );
            g.addEdge("V.vbuffer", "PT.vbuffer");
            g.markOutput("PT.color");
        } else {
            g.addPass(
                new MinimalPathTracer(
                    device,
                    new Properties({ maxBounces: 1, computeDirect: false }),
                ),
                "PT",
            );
            g.addEdge("V.vbuffer", "PT.vbuffer");
            g.markOutput("PT.color");
        }
        g.compile(W, H);
        const rc = device.renderContext;
        g.execute(rc);
        const rgba = new Float32Array((await rc.readTextureSubresource(g.getOutput("PT.color")!)).buffer);
        let sum = 0;
        for (let i = 0; i < W * H; i++) sum += rgba[i * 4]!;
        return sum / (W * H);
    };

    try {
        const ptMean = await renderMean("PathTracer");
        const mptMean = await renderMean("MinimalPathTracer");
        console.error(`# A455_CAVITY ptMean=${ptMean.toFixed(6)} mptMean=${mptMean.toFixed(6)}`);
        expectEq(ptMean < 0.02, true, `PathTracer cavity reflection does not leak sky (got ${ptMean})`);
        expectEq(mptMean < 0.02, true, `MinimalPathTracer cavity reflection does not leak sky (got ${mptMean})`);
    } finally {
        scene.destroy();
    }
});
