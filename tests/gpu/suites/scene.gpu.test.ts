/**
 * M5 Scene GPU smoke test: the host Scene class drives the unmodified upstream
 * Scene.slang module (camera, vertices, instances, materials) end-to-end.
 */

import {
    CameraControllerType,
    ComputePass,
    KeyboardEventType,
    ModifierFlags,
    MouseButton,
    MouseEventType,
    Properties,
    RenderGraph,
    ResourceBindFlags,
    Scene,
    createPass,
    float2,
    float3,
    float4,
} from "@web-falcor/falcor";
import "@web-falcor/render-passes";
import { gpuTest, expectEq, expectClose, expectArrayClose } from "../harness/registry.js";

function makeTriangleScene(device: any): Scene {
    const vertices = [
        { position: new float3(0, 0, 0), normal: new float3(0, 0, 1), tangent: new float4(1, 0, 0, 1), texCrd: new float2(0, 0) },
        { position: new float3(1, 0, 0), normal: new float3(0, 1, 0), tangent: new float4(1, 0, 0, 1), texCrd: new float2(1, 0) },
        { position: new float3(0, 1, 0), normal: new float3(0, 0, 1), tangent: new float4(1, 0, 0, 1), texCrd: new float2(0, 1) },
    ];
    return new Scene(
        device,
        [{ vertices, indices: new Uint32Array([0, 1, 2]), materialID: 0 }],
        [{ basic: { baseColor: new float4(0.25, 0.5, 0.75, 1.0) } }],
    );
}

gpuTest("Scene.gSceneSmoke", async ({ device }) => {
    const scene = makeTriangleScene(device);
    scene.camera.setPosition(new float3(0, 0, 5));
    scene.camera.setTarget(new float3(0, 0, 0));
    scene.camera.setAspectRatio(1);

    const pass = ComputePass.create(device, { path: "SceneSmoke.cs.slang", defines: scene.getSceneDefines() });
    const out = device.createStructuredBuffer(16, 8, ResourceBindFlags.UnorderedAccess | ResourceBindFlags.ShaderResource);

    const root = pass.getRootVar();
    scene.bindShaderData(root);
    root["gOut"] = out;
    pass.execute(device.renderContext, 8);

    const r = new Float32Array((await out.getBlob()).buffer);

    // 0: camera viewProj row 0 == CPU matrix row 0.
    const m = scene.camera.getViewProjMatrix();
    expectArrayClose(r.subarray(0, 4), [m.get(0, 0), m.get(0, 1), m.get(0, 2), m.get(0, 3)], 1e-5, "viewProj row0");

    // 1: vertex 0 position.
    expectArrayClose(r.subarray(4, 8), [0, 0, 0, 1], 1e-6, "vertex0 position");

    // 2: vertex 1 normal (f16 packed round-trip).
    expectArrayClose(r.subarray(8, 12), [0, 1, 0, 0], 1e-2, "vertex1 normal");

    // 3: instance data (materialID=0, vbOffset=0, ibOffset=0, instanceCount=1).
    expectArrayClose(r.subarray(12, 16), [0, 0, 0, 1], 1e-6, "instance data");

    // 4: indices of triangle 0.
    expectArrayClose(r.subarray(16, 20), [0, 1, 2, 0], 1e-6, "triangle indices");

    // 5: material base color (f16 quantized).
    expectArrayClose(r.subarray(20, 24), [0.25, 0.5, 0.75, 1.0], 1e-2, "material baseColor");

    // 6: material header: type Standard(1), IoR 1.5, isBasic 1.
    expectClose(r[24]!, 1, 1e-6, "material type");
    expectClose(r[25]!, 1.5, 1e-2, "IoR");
    expectClose(r[26]!, 1, 1e-6, "isBasicMaterial");

    // 7: world transform (identity) of vertex 0.
    expectArrayClose(r.subarray(28, 32), [0, 0, 0, 1], 1e-6, "world-space vertex");
    out.destroy();
});

gpuTest("Scene.cameraControllerInput", async ({ device }) => {
    // Scene owns the controller (Scene::onKeyEvent/onMouseEvent/onGamepadState + updateSelectedCamera).
    const scene = makeTriangleScene(device);
    const cam = scene.camera;
    cam.setPosition(new float3(0, 0, 5));
    cam.setTarget(new float3(0, 0, 4));
    const key = (k: string, type = KeyboardEventType.KeyPressed, mods = ModifierFlags.None) => scene.onKeyEvent({ type, key: k, mods, codepoint: 0 });
    scene.cameraSpeed = 2;
    scene.updateCamera(0);
    expectEq(key("W"), true, "W handled");
    scene.updateCamera(0.05);
    expectClose(cam.getPosition().z, 5 - 0.1, 1e-5, "moved speed * dt forward");
    key("W", KeyboardEventType.KeyReleased);

    // A handled event stops the camera's animation; C with a modifier restarts it.
    cam.animated = true;
    scene.onMouseEvent({ type: MouseEventType.ButtonDown, pos: [0.5, 0.5], screenPos: [0, 0], wheelDelta: [0, 0], mods: ModifierFlags.None, button: MouseButton.Left });
    expectEq(cam.animated, false, "click stops animation");
    expectEq(key("C", KeyboardEventType.KeyPressed, ModifierFlags.Ctrl), true, "Ctrl+C handled");
    expectEq(cam.animated, true, "Ctrl+C restarts animation");

    // Disabled controls: events are ignored and held keys released.
    key("S");
    scene.setCameraControlsEnabled(false);
    expectEq(key("S"), false, "ignored while disabled");
    expectEq(scene.updateCamera(0.1), false, "held key reset on disable");
    scene.setCameraControlsEnabled(true);

    // F3 adds a viewpoint; the gamepad left stick moves forward.
    const vps = scene.getViewpointCount();
    key("F3");
    expectEq(scene.getViewpointCount(), vps + 1, "F3 adds a viewpoint");
    const z = cam.getPosition().z;
    scene.onGamepadState({ leftX: 0, leftY: -1, rightX: 0, rightY: 0, leftTrigger: -1, rightTrigger: -1, buttons: [] });
    scene.updateCamera(0.15);
    expectClose(cam.getPosition().z, z - 0.1, 1e-5, "gamepad moves speed * dt forward");

    // Orbiter orbits the scene bounds (center, 3.5 radii away), as native setModelParams does.
    scene.setCameraController(CameraControllerType.Orbiter);
    expectEq(scene.getCameraControllerType(), CameraControllerType.Orbiter, "controller type");
    scene.updateCamera(0.2);
    const bb = scene.bounds;
    const p = cam.getPosition(), c = bb.center;
    expectClose(Math.hypot(p.x - c.x, p.y - c.y, p.z - c.z), 3.5 * bb.radius, 1e-4, "orbit distance");
});

gpuTest("VBufferRT.forceCullModeRayFlags", async ({ device }) => {
    // The triangle winds counter-clockwise seen from +z: front-facing for DXR (Falcor's convention).
    const count = async (props: Record<string, unknown>) => {
        const scene = makeTriangleScene(device);
        scene.camera.setPosition(new float3(0.3, 0.3, 3));
        scene.camera.setTarget(new float3(0.3, 0.3, 0));
        const graph = new RenderGraph(device, "V");
        graph.addPass(createPass(device, "VBufferRT", new Properties(props as never)), "V");
        graph.markOutput("V.vbuffer");
        await graph.init();
        graph.onResize(32, 32);
        graph.setScene(scene);
        graph.execute(device.renderContext);
        const vb = new Uint32Array((await device.renderContext.readTextureSubresource(graph.getOutput("V.vbuffer")!)).buffer);
        let hits = 0;
        for (let i = 0; i < vb.length; i += 4) if (vb[i + 3] !== 0 || vb[i] !== 0) hits++;
        return hits;
    };
    const none = await count({});
    expectEq(none > 20, true, `triangle visible without culling (${none} px)`);
    expectEq(await count({ forceCullMode: true, cull: "Back" }), none, "cull Back keeps the front face");
    expectEq(await count({ forceCullMode: true, cull: "Front" }), 0, "cull Front removes it");
});

gpuTest("Scene.rayQueryUsesInstanceMaskAndDoubleSidedness", async ({ device }) => {
    const triangle = (z: number, materialID: number, instanceMask: number, reverse = false) => ({
        vertices: [
            new float3(0, 0, z), new float3(1, 0, z), new float3(0, 1, z),
        ].map(position => ({
            position, normal: new float3(0, 0, 1),
            tangent: new float4(1, 0, 0, 1), texCrd: new float2(0, 0),
        })),
        indices: new Uint32Array(reverse ? [0, 2, 1] : [0, 1, 2]),
        materialID, instanceMask,
    });
    const scene = new Scene(device, [
        triangle(2, 0, 0),
        triangle(1, 1, 1, true),
        triangle(0, 0, 2),
    ], [
        { basic: {} },
        { header: { doubleSided: true }, basic: {} },
    ]);
    const pass = ComputePass.create(device, {
        path: "RayQueryTest.cs.slang", csEntry: "instanceFlags", defines: scene.getSceneDefines(),
    });
    const out = device.createStructuredBuffer(16, 8, ResourceBindFlags.UnorderedAccess | ResourceBindFlags.ShaderResource);
    try {
        const root = pass.getRootVar();
        scene.bindShaderData(root);
        root["gVisibility"] = out;
        pass.execute(device.renderContext, 8);
        const actual = new Float32Array((await out.getBlob()).buffer);
        const expected = [2, 3, 2, -1, -1, -1, 2, 2];
        for (const [i, t] of expected.entries()) {
            expectEq(actual[4 * i], t, `closest hit, query ${i}`);
            expectEq(actual[4 * i + 1], t === -1 ? 1 : 0, `visibility, query ${i}`);
        }
        scene.getMaterial(1).doubleSided = false;
        scene.updateMaterial(1);
        pass.execute(device.renderContext, 8);
        const edited = new Float32Array((await out.getBlob()).buffer);
        expectEq(edited[8], -1, "back-facing hit is culled after a one-sided material edit");
        expectEq(edited[9], 1, "any-hit follows the edited material");
    } finally {
        out.destroy();
        scene.destroy();
    }
});

gpuTest("GBuffer.forcedCullPreservesDoubleSidedRasterAndRayCoverage", async ({ device }) => {
    const triangle = (x: number, materialID: number) => ({
        vertices: [
            new float3(x - 0.6, -0.55, 0), new float3(x + 0.6, -0.55, 0), new float3(x, 0.55, 0),
        ].map(position => ({
            position, normal: new float3(0, 0, 1),
            tangent: new float4(1, 0, 0, 1), texCrd: new float2(0, 0),
        })),
        indices: new Uint32Array([0, 1, 2]),
        materialID,
    });
    const scene = new Scene(device, [triangle(-0.75, 0), triangle(0.75, 1)], [
        { basic: {} },
        { header: { doubleSided: true }, basic: {} },
    ]);
    scene.camera.setPosition(new float3(0, 0, 3));
    scene.camera.setTarget(new float3(0, 0, 0));
    const width = 64, height = 32;
    scene.camera.setAspectRatio(width / height);

    try {
        for (const [type, output] of [
            ["GBufferRaster", "mask"], ["GBufferRaster", "vbuffer"], ["GBufferRT", "mask"],
            ["VBufferRaster", "vbuffer"], ["VBufferRT", "vbuffer"],
        ] as const) {
            const pass = createPass(device, type);
            const graph = new RenderGraph(device, type);
            graph.addPass(pass, "Buffer");
            graph.markOutput(`Buffer.${output}`);
            await graph.init();
            graph.onResize(width, height);
            graph.setScene(scene);

            const count = async (cull: "None" | "Front" | "Back") => {
                pass.setProperties(new Properties({ forceCullMode: cull !== "None", cull }));
                graph.execute(device.renderContext);
                const raw = await device.renderContext.readTextureSubresource(graph.getOutput(`Buffer.${output}`)!);
                const pixels = new Uint32Array(raw.buffer);
                const hits = [0, 0];
                const stride = output === "mask" ? 1 : 4;
                for (let i = 0; i < width * height; i++) {
                    if (pixels.subarray(i * stride, (i + 1) * stride).some(word => word !== 0))
                        hits[i % width < width / 2 ? 0 : 1]!++;
                }
                return hits;
            };

            const label = `${type}.${output}`;
            const both = await count("None");
            expectEq(both.every(n => n > 20), true, `${label}: both sides of the image have coverage`);
            expectArrayClose(await count("Front"), [0, both[1]!], 0, `${label}: only double-sided survives front cull`);
            expectArrayClose(await count("Back"), both, 0, `${label}: all front faces survive back cull`);
            scene.getMaterial(1).doubleSided = false;
            scene.updateMaterial(1);
            expectArrayClose(await count("Front"), [0, 0], 0, `${label}: a material edit enables culling`);
            scene.getMaterial(1).doubleSided = true;
            scene.updateMaterial(1);
        }
    } finally {
        scene.destroy();
    }
});
