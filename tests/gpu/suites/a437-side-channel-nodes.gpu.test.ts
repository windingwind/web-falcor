/**
 * A437: Hardware WebGPU tests for the last 2 side-channel-to-node conversions:
 *  1. LightAnimation (gltf-animated-lights): FrameClock -> LightAnimation.clock -> DeferredLighting.lightingState
 *     evaluates KHR_animation_pointer light tracks without loadScene({ lightAnimation }) or scene.animate().
 *  2. PhysicsMeshWriteback + solver clock/actions (physics-actions): FrameClock -> RigidBodies (with authored
 *     actions property) -> PhysicsMeshWriteback -> GBufferRaster/DeferredLighting + PathTracer (GPU BVH refit)
 *     with zero driver PhysicsGeometry side channel.
 */
import {
    AnimatedLightProperty,
    LightType,
    RenderGraph,
    Scene,
    createPass,
    float2,
    float3,
    float4,
    generateTangents,
    type Device,
    type StaticVertex,
} from "@web-falcor/falcor";
import "@web-falcor/render-passes";
import { gpuTest, expectEq } from "../harness/registry.js";

const kSize = 64;

function makeQuad(cx: number, y: number, cz: number, half: number): { vertices: StaticVertex[]; indices: Uint32Array } {
    const n = new float3(0, 1, 0);
    const t0 = new float4(0, 0, 0, 0);
    const vertices: StaticVertex[] = [
        { position: new float3(cx - half, y, cz - half), normal: n, tangent: t0, texCrd: new float2(0, 0) },
        { position: new float3(cx + half, y, cz - half), normal: n, tangent: t0, texCrd: new float2(1, 0) },
        { position: new float3(cx - half, y, cz + half), normal: n, tangent: t0, texCrd: new float2(0, 1) },
        { position: new float3(cx + half, y, cz + half), normal: n, tangent: t0, texCrd: new float2(1, 1) },
    ];
    const indices = new Uint32Array([0, 2, 1, 1, 2, 3]);
    generateTangents(vertices, indices);
    return { vertices, indices };
}

function makeCube(half: number): { vertices: StaticVertex[]; indices: Uint32Array } {
    const faces: { n: [number, number, number]; v: [number, number, number][] }[] = [
        { n: [0, 0, 1], v: [[-1, -1, 1], [1, -1, 1], [1, 1, 1], [-1, 1, 1]] },
        { n: [0, 0, -1], v: [[1, -1, -1], [-1, -1, -1], [-1, 1, -1], [1, 1, -1]] },
        { n: [1, 0, 0], v: [[1, -1, 1], [1, -1, -1], [1, 1, -1], [1, 1, 1]] },
        { n: [-1, 0, 0], v: [[-1, -1, -1], [-1, -1, 1], [-1, 1, 1], [-1, 1, -1]] },
        { n: [0, 1, 0], v: [[-1, 1, 1], [1, 1, 1], [1, 1, -1], [-1, 1, -1]] },
        { n: [0, -1, 0], v: [[-1, -1, -1], [1, -1, -1], [1, -1, 1], [-1, -1, 1]] },
    ];
    const vertices: StaticVertex[] = [];
    const idx: number[] = [];
    const t0 = new float4(0, 0, 0, 0);
    for (const f of faces) {
        const base = vertices.length;
        const n = new float3(f.n[0], f.n[1], f.n[2]);
        const uvs: [number, number][] = [[0, 0], [1, 0], [1, 1], [0, 1]];
        for (let i = 0; i < 4; i++) {
            const p = f.v[i]!;
            vertices.push({
                position: new float3(p[0] * half, p[1] * half, p[2] * half),
                normal: n,
                tangent: t0,
                texCrd: new float2(uvs[i]![0], uvs[i]![1]),
            });
        }
        idx.push(base, base + 1, base + 2, base, base + 2, base + 3);
    }
    const indices = new Uint32Array(idx);
    generateTangents(vertices, indices);
    return { vertices, indices };
}

function rgbMeans(rgba: Float32Array): { r: number; g: number; b: number } {
    let r = 0, g = 0, b = 0;
    const n = rgba.length / 4;
    for (let i = 0; i < n; i++) {
        r += rgba[4 * i]!;
        g += rgba[4 * i + 1]!;
        b += rgba[4 * i + 2]!;
    }
    return { r: r / n, g: g / n, b: b / n };
}

function meanAbsDiff(a: Float32Array, b: Float32Array): number {
    let sum = 0;
    for (let i = 0; i < a.length; i++) sum += Math.abs(a[i]! - b[i]!);
    return sum / a.length;
}

gpuTest("LightAnimation.drivesKhrAnimationPointerFromClockEdge", async ({ device }) => {
    const meshes = [{ ...makeQuad(0, 0, 0, 4), materialID: 0 }];
    const mats = [{ basic: { baseColor: new float4(0.8, 0.8, 0.8, 1), specular: new float4(0, 0.9, 0, 0) } }];
    const scene = new Scene(device, meshes, mats, [
        {
            type: LightType.Point,
            active: true,
            animated: false, // Simulates default LoadPose policy: LightAnimation node must still drive it!
            posW: new float3(0, 2.0, 0),
            intensity: new float3(25, 0, 0),
            propertyAnimation: {
                color: [1, 0, 0],
                intensity: 25,
                tracks: [
                    {
                        property: AnimatedLightProperty.Color,
                        times: new Float32Array([0, 1]),
                        values: new Float32Array([1, 0, 0, 0, 0, 1]),
                        interp: "LINEAR",
                    },
                ],
            },
        },
    ]);
    scene.camera.setPosition(new float3(0, 3.0, 3.5));
    scene.camera.setTarget(new float3(0, 0, 0));
    scene.camera.setAspectRatio(1);

    const renderWithNode = async (frameIndex: number, mode: "ExplicitTime" | "LoadPose", loop = false) => {
        const g = new RenderGraph(device, `A437LightAnim_${mode}_${loop}_${frameIndex}`);
        g.onResize(kSize, kSize);
        g.addPass(createPass(device, "FrameClock", { frameIndex, frameRate: 24 }), "Clock");
        g.addPass(createPass(device, "LightAnimation", { mode, loop }), "LightAnim");
        g.addPass(createPass(device, "GBufferRaster", { samplePattern: "Center" }), "GB");
        g.addPass(createPass(device, "DeferredLighting", { brdf: "LambertGGX", shadowMode: "None" }), "Lit");
        g.addEdge("Clock.clock", "LightAnim.clock");
        g.addEdge("LightAnim.state", "Lit.lightingState");
        g.addEdge("GB.vbuffer", "Lit.vbuffer");
        g.addEdge("GB.viewW", "Lit.viewW");
        g.markOutput("Lit.color");
        g.setScene(scene);
        await g.init();
        g.compile(device.renderContext);
        g.execute(device.renderContext);
        return new Float32Array((await device.renderContext.readTextureSubresource(g.getOutput("Lit.color")!)).buffer);
    };

    const m0 = rgbMeans(await renderWithNode(0, "ExplicitTime"));
    const m1 = rgbMeans(await renderWithNode(24, "ExplicitTime"));
    const mLoad = rgbMeans(await renderWithNode(24, "LoadPose"));

    expectEq(m0.r > 0.05 && m0.b < 1e-3, true, `t=0 ExplicitTime lights floor red (r=${m0.r}, b=${m0.b})`);
    expectEq(m1.b > 0.05 && m1.r < 1e-3, true, `t=1 ExplicitTime lights floor blue via clock edge (r=${m1.r}, b=${m1.b})`);
    expectEq(mLoad.r > 0.05 && mLoad.b < 1e-3, true, `t=1 LoadPose holds light at red t=0 pose (r=${mLoad.r}, b=${mLoad.b})`);

    // Plain graph without LightAnimation must see the restored red baseline (automatic outermost restore).
    const gPlain = new RenderGraph(device, "A437LightAnimRestore");
    gPlain.onResize(kSize, kSize);
    gPlain.addPass(createPass(device, "GBufferRaster", { samplePattern: "Center" }), "GB");
    gPlain.addPass(createPass(device, "DeferredLighting", { brdf: "LambertGGX", shadowMode: "None" }), "Lit");
    gPlain.addEdge("GB.vbuffer", "Lit.vbuffer");
    gPlain.addEdge("GB.viewW", "Lit.viewW");
    gPlain.markOutput("Lit.color");
    gPlain.setScene(scene);
    await gPlain.init();
    gPlain.compile(device.renderContext);
    gPlain.execute(device.renderContext);
    const mRestored = rgbMeans(
        new Float32Array((await device.renderContext.readTextureSubresource(gPlain.getOutput("Lit.color")!)).buffer),
    );
    expectEq(mRestored.r > 0.05 && mRestored.b < 1e-3, true, `outermost restore resets light to red (r=${mRestored.r}, b=${mRestored.b})`);
});

gpuTest("PhysicsMeshWriteback.drivesRigidBodyMotionAndActionsFromGraphNodes", async ({ device }) => {
    const meshes = [
        { ...makeQuad(0, 0, 0, 5), materialID: 0 },
        { ...makeCube(0.45), materialID: 1 },
    ];
    const mats = [
        { basic: { baseColor: new float4(0.25, 0.25, 0.28, 1), specular: new float4(0, 0.85, 0, 0) } },
        { basic: { baseColor: new float4(0.9, 0.2, 0.15, 1), specular: new float4(0, 0.4, 0, 0) } },
    ];
    const scene = new Scene(device, meshes, mats, [
        { type: LightType.Directional, dirW: new float3(-0.3, -0.8, -0.5), intensity: new float3(3.5, 3.5, 3.5) },
    ]);
    scene.camera.setPosition(new float3(0, 1.8, 5.2));
    scene.camera.setTarget(new float3(0.4, 1.0, 0));
    scene.camera.setAspectRatio(1);

    const runGraph = async (frameIndex: number, actions: { step: number; value: Record<string, unknown> }[]) => {
        const g = new RenderGraph(device, `A437Physics_${frameIndex}_${actions.length}`);
        g.onResize(kSize, kSize);
        g.addPass(createPass(device, "FrameClock", { frameIndex, frameRate: 60 }), "Clock");
        g.addPass(
            createPass(device, "RigidBodies", {
                bodies: [{ shape: "sphere", extent: [0.45, 0.45, 0.45], center: [-0.8, 2.0, 0], velocity: [0, 0, 0], mass: 1 }],
                stepSeconds: 1 / 60,
                substeps: 2,
                iterations: 6,
                floor: 0,
                actions,
            }),
            "Bodies",
        );
        g.addPass(
            createPass(device, "PhysicsMeshWriteback", {
                bindings: [{ mesh: 1, stride: 12, previous: 4, body: 0 }],
            }),
            "Writeback",
        );
        g.addPass(createPass(device, "GBufferRaster", { samplePattern: "Center" }), "GB");
        g.addPass(createPass(device, "DeferredLighting", { brdf: "LambertGGX", shadowMode: "RayTraced" }), "Lit");
        g.addEdge("Clock.clock", "Bodies.clock");
        g.addEdge("Clock.clock", "Writeback.clock");
        g.addEdge("Bodies.bodies", "Writeback.buffer");
        g.addEdge("Writeback.deformState", "GB.deformState");
        g.addEdge("GB.vbuffer", "Lit.vbuffer");
        g.addEdge("GB.viewW", "Lit.viewW");
        g.markOutput("Lit.color");
        g.setScene(scene);
        await g.init();
        g.compile(device.renderContext);
        g.execute(device.renderContext);
        return new Float32Array((await device.renderContext.readTextureSubresource(g.getOutput("Lit.color")!)).buffer);
    };

    const imgStep0 = await runGraph(0, []);
    const imgStep20NoAction = await runGraph(20, []);
    const imgStep20Impulse = await runGraph(20, [
        { step: 1, value: { kind: "impulse", body: 0, momentum: [8.0, 0, 0] } },
    ]);

    const diffFall = meanAbsDiff(imgStep0, imgStep20NoAction);
    const diffImpulse = meanAbsDiff(imgStep20NoAction, imgStep20Impulse);
    expectEq(diffFall > 0.005, true, `FrameClock + PhysicsMeshWriteback moves cube under gravity (diff=${diffFall})`);
    expectEq(diffImpulse > 0.005, true, `RigidBodies.actions impulse property shifts cube trajectory (diff=${diffImpulse})`);
});
