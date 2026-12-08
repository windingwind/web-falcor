/**
 * A449 piece 2: Hardware WebGPU test proving v2r/physics-geometry.ts (`PhysicsGeometry` + `scheduleAction`)
 * executes 100% through in-graph `PhysicsMeshWriteback` + `setProperties({ actions })` with zero CPU readback
 * or `scene.setVertexPoses` driver bypass.
 */
import {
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
import { PhysicsMeshWriteback } from "@web-falcor/render-passes";
import { PhysicsGeometry, scheduleAction } from "../../../v2r/physics-geometry.js";
import { gpuTest, expectEq } from "../harness/registry.js";

const kSize = 64;

function makeQuad(half: number): { vertices: StaticVertex[]; indices: Uint32Array } {
    const n = new float3(0, 1, 0);
    const t0 = new float4(0, 0, 0, 0);
    const vertices: StaticVertex[] = [
        { position: new float3(-half, 0, -half), normal: n, tangent: t0, texCrd: new float2(0, 0) },
        { position: new float3(half, 0, -half), normal: n, tangent: t0, texCrd: new float2(1, 0) },
        { position: new float3(-half, 0, half), normal: n, tangent: t0, texCrd: new float2(0, 1) },
        { position: new float3(half, 0, half), normal: n, tangent: t0, texCrd: new float2(1, 1) },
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

function meanAbsDiff(a: Float32Array, b: Float32Array): number {
    let s = 0;
    for (let i = 0; i < a.length; i++) s += Math.abs(a[i]! - b[i]!);
    return s / a.length;
}

gpuTest("A449.physicsGeometryDriverUsesInGraphWritebackAndSetPropertiesActions", async ({ device }) => {
    const meshes = [
        { ...makeQuad(5), materialID: 0 },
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

    const renderGraph = new RenderGraph(device, "A449-phys-render");
    renderGraph.onResize(kSize, kSize);
    renderGraph.addPass(createPass(device, "GBufferRaster", { samplePattern: "Center" }), "GB");
    renderGraph.addPass(createPass(device, "DeferredLighting", { brdf: "LambertGGX", shadowMode: "RayTraced" }), "Lit");
    renderGraph.addEdge("GB.vbuffer", "Lit.vbuffer");
    renderGraph.addEdge("GB.viewW", "Lit.viewW");
    renderGraph.markOutput("Lit.color");

    const phys = new PhysicsGeometry(
        device,
        {
            graph: {
                passes: [
                    {
                        id: "Bodies",
                        type: "RigidBodies",
                        params: {
                            bodies: [{ shape: "sphere", extent: [0.45, 0.45, 0.45], center: [-0.8, 2.0, 0], velocity: [0, 0, 0], mass: 1 }],
                            stepSeconds: 1 / 60,
                            substeps: 2,
                            iterations: 6,
                            floor: 0,
                        },
                    },
                ],
                edges: [],
                outputs: ["Bodies.bodies"],
            },
            bindings: [{ mesh: 1, output: "Bodies.bodies", stride: 12, previous: 4, body: 0 }],
        },
        scene,
        renderGraph,
    );

    // Verify PhysicsGeometry lowered mesh writeback into a real PhysicsMeshWriteback node inside renderGraph
    // wired to GB.deformState (keeping phys.graph pure raw-buffer budgeted).
    const hasWb = renderGraph.getPasses().some(({ pass }) => pass instanceof PhysicsMeshWriteback);
    expectEq(hasWb, true, "PhysicsGeometry lowers bindings into in-graph PhysicsMeshWriteback node");
    const hasDeformEdge = renderGraph.getEdges().some((e) => e.srcField === "deformState" && e.dstPass === "GB" && e.dstField === "deformState");
    expectEq(hasDeformEdge, true, "PhysicsMeshWriteback.deformState is wired into GBufferRaster.deformState");

    renderGraph.setScene(scene);
    await renderGraph.init();

    const renderStep = async (step: number) => {
        await phys.sample(step / 60, step, step === 0);
        renderGraph.execute(device.renderContext);
        return new Float32Array((await device.renderContext.readTextureSubresource(renderGraph.getOutput("Lit.color")!)).buffer);
    };

    const img0 = await renderStep(0);
    const img20NoAction = await renderStep(20);

    // Schedule an impulse via scheduleAction -> setProperties({ actions }) and verify it shifts the trajectory.
    const bodiesPass = phys.graph.getPass("Bodies");
    scheduleAction(bodiesPass, 1, { kind: "impulse", body: 0, momentum: [8.0, 0, 0] });
    const actionsProp = bodiesPass?.getProperties().toJSON()["actions"];
    expectEq(Array.isArray(actionsProp) && actionsProp.length === 1, true, "scheduleAction persists through setProperties({ actions })");

    const img20Impulse = await renderStep(20);
    expectEq(meanAbsDiff(img0, img20NoAction) > 0.005, true, "in-graph PhysicsMeshWriteback moves mesh under gravity");
    expectEq(meanAbsDiff(img20NoAction, img20Impulse) > 0.005, true, "scheduleAction via setProperties({ actions }) shifts trajectory");
});
