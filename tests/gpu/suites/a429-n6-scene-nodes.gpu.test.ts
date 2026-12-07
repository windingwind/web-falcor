import {
    AlphaMode, EnvMap, LightType, MaterialType, Properties, RenderGraph, Scene, TextureHandleMode,
    TextureManager, buildPrimitiveMesh, createPass, float2, float3, float4, packTextureHandle,
    type AnalyticLight, type Device, type SceneMaterialDesc, type SceneMeshDesc,
} from "@web-falcor/falcor";
import { gpuTest } from "../harness/registry.js";
import { readOutput } from "./gltf-finite-read.js";

function assert(cond: boolean, msg: string): void {
    if (!cond) throw new Error(msg);
}

function makeQuad(z: number, materialID: number, x0 = -1, x1 = 1, y0 = -1, y1 = 1): SceneMeshDesc {
    return {
        materialID,
        vertices: [
            new float3(x0, y0, z), new float3(x1, y0, z),
            new float3(x1, y1, z), new float3(x0, y1, z),
        ].map((position, index) => ({
            position,
            normal: new float3(0, 0, 1),
            tangent: new float4(1, 0, 0, 1),
            texCrd: new float2(index === 1 || index === 2 ? 1 : 0, index >= 2 ? 1 : 0),
        })),
        indices: new Uint32Array([0, 1, 2, 0, 2, 3]),
    };
}

function makeDirectionalLight(): AnalyticLight {
    return {
        type: LightType.Directional,
        name: "Key",
        dirW: new float3(0, 0, -1),
        intensity: new float3(2, 2, 2),
        active: true,
        castShadow: false,
    };
}

function regionMeanRgb(
    rgba: Float32Array,
    w: number,
    x0: number,
    x1: number,
    y0: number,
    y1: number,
): [number, number, number] {
    let r = 0, g = 0, b = 0, n = 0;
    for (let y = y0; y < y1; y++) {
        for (let x = x0; x < x1; x++) {
            const o = (y * w + x) * 4;
            r += rgba[o]!;
            g += rgba[o + 1]!;
            b += rgba[o + 2]!;
            n++;
        }
    }
    return n > 0 ? [r / n, g / n, b / n] : [0, 0, 0];
}

function buildRasterGraph(device: Device, scene: Scene, w: number, h: number): RenderGraph {
    const g = new RenderGraph(device, "RasterBase");
    g.onResize(w, h);
    g.addPass(createPass(device, "GBufferRaster", {}), "GBuf");
    g.addPass(createPass(device, "DeferredLighting", { brdf: "LambertGGX", envLighting: false, shadowMode: "None" }), "Light");
    g.addEdge("GBuf.vbuffer", "Light.vbuffer");
    g.markOutput("Light.color");
    g.setScene(scene);
    return g;
}

gpuTest("A429N6.clayOverridePreservesCutoutAndRestores", async ({ device }) => {
    const W = 64, H = 64;
    const manager = new TextureManager();
    // 2x1 texture: left texel opaque red (alpha=255), right texel transparent cutout (alpha=0).
    const cutoutBmp = await createImageBitmap(
        new ImageData(new Uint8ClampedArray([255, 20, 20, 255, 255, 20, 20, 0]), 2, 1),
    );
    const texHandle = packTextureHandle(TextureHandleMode.Texture, manager.addTexture({ bitmap: cutoutBmp, srgb: true }));

    const frontMat: SceneMaterialDesc = {
        name: "CutoutFront",
        header: { materialType: MaterialType.Standard, alphaMode: AlphaMode.Mask, alphaThreshold: 0.5 },
        basic: {
            baseColor: new float4(1, 1, 1, 1),
            texBaseColor: texHandle,
            unfactoredBaseColor: texHandle,
            applyBaseColorFactor: true,
            specular: new float4(0, 0.3, 0, 0),
        },
    };
    const backMat: SceneMaterialDesc = {
        name: "BackBlue",
        header: { materialType: MaterialType.Standard, alphaMode: AlphaMode.Opaque },
        basic: {
            baseColor: new float4(0.1, 0.2, 0.9, 1),
            specular: new float4(0, 0.5, 0, 0),
        },
    };
    const scene = new Scene(
        device,
        [makeQuad(0.5, 0, -2, 2, -2, 2), makeQuad(-0.5, 1, -2, 2, -2, 2)],
        [frontMat, backMat],
        [makeDirectionalLight()],
        manager,
    );
    scene.setEnvMap(new EnvMap(device, { width: 1, height: 1, data: new Float32Array([0, 0, 0, 1]) } as never));
    scene.camera.setPosition(new float3(0, 0, 3));
    scene.camera.setTarget(new float3(0, 0, 0));
    scene.camera.setAspectRatio(1);

    // 1. ClayOverride with preserveCutouts: true and excludeMaterials: ["BackBlue"]
    // Left half hits frontMat (clay grey), right half passes through cutout to BackBlue (blue)!
    const gClay = buildRasterGraph(device, scene, W, H);
    gClay.addPass(createPass(device, "ClayOverride", {
        albedo: [0.65, 0.65, 0.65],
        roughness: 0.9,
        preserveCutouts: true,
        excludeMaterials: ["BackBlue"],
    }), "Clay");
    gClay.addEdge("Clay.state", "GBuf.materialState");
    gClay.addEdge("Clay.state", "Light.materialState");
    gClay.execute(device.getRenderContext());
    const clayImg = await readOutput(device, gClay, "Light.color", W, H);
    const leftClay = regionMeanRgb(clayImg, W, 8, 24, 20, 44);
    const rightCutout = regionMeanRgb(clayImg, W, 40, 56, 20, 44);

    assert(leftClay[0] > 0.15, `expected lit clay on left, got ${leftClay}`);
    assert(Math.abs(leftClay[0] - leftClay[2]) < 0.05, `expected neutral clay (R~=B), got ${leftClay}`);
    assert(rightCutout[2] > rightCutout[0] * 3, `expected cutout to reveal BackBlue on right, got ${rightCutout}`);

    // 2. Unedited graph restores original red front material.
    const gOrig = buildRasterGraph(device, scene, W, H);
    gOrig.execute(device.getRenderContext());
    const origImg = await readOutput(device, gOrig, "Light.color", W, H);
    const leftOrig = regionMeanRgb(origImg, W, 8, 24, 20, 44);
    assert(leftOrig[0] > leftOrig[2] * 3, `expected restored red texture on left, got ${leftOrig}`);
});

gpuTest("A429N6.keyframeAnimationMovesStaticMeshAcrossClock", async ({ device }) => {
    const W = 64, H = 64;
    const mat: SceneMaterialDesc = {
        name: "White",
        header: { materialType: MaterialType.Standard, alphaMode: AlphaMode.Opaque },
        basic: { baseColor: new float4(0.8, 0.8, 0.8, 1), specular: new float4(0, 0.7, 0, 0) },
    };
    // Small quad on left side: x in [-1.4, -0.4]
    const scene = new Scene(device, [makeQuad(0, 0, -1.4, -0.4, -0.5, 0.5)], [mat], [makeDirectionalLight()]);
    scene.setEnvMap(new EnvMap(device, { width: 1, height: 1, data: new Float32Array([0, 0, 0, 1]) } as never));
    scene.camera.setPosition(new float3(0, 0, 4));
    scene.camera.setTarget(new float3(0, 0, 0));
    scene.camera.setAspectRatio(1);

    const g = buildRasterGraph(device, scene, W, H);
    const clockPass = createPass(device, "FrameClock", { frameIndex: 0, frameRate: 24 });
    g.addPass(clockPass, "Clock");
    g.addPass(createPass(device, "KeyframeAnimation", {
        tracks: [{
            target: "scene:0",
            mode: "Additive",
            interpolation: "Linear",
            keyframes: [
                { time: 0, translation: [0, 0, 0] },
                { time: 1, translation: [1.8, 0, 0] },
            ],
        }],
    }), "Anim");
    g.addEdge("Clock.clock", "Anim.clock");
    g.addEdge("Anim.state", "GBuf.sceneState");

    // t = 0: quad is on the left.
    g.execute(device.getRenderContext());
    const img0 = await readOutput(device, g, "Light.color", W, H);
    const left0 = regionMeanRgb(img0, W, 10, 22, 26, 38);
    const right0 = regionMeanRgb(img0, W, 42, 54, 26, 38);
    assert(left0[0] > 0.1 && right0[0] < 0.02, `expected quad on left at t=0, got left=${left0[0]} right=${right0[0]}`);

    // t = 1.0 (frame 24 @ 24fps): quad moved to the right!
    clockPass.setProperties(new Properties({ frameIndex: 24, frameRate: 24 }));
    g.execute(device.getRenderContext());
    const img1 = await readOutput(device, g, "Light.color", W, H);
    const left1 = regionMeanRgb(img1, W, 10, 22, 26, 38);
    const right1 = regionMeanRgb(img1, W, 42, 54, 26, 38);
    assert(right1[0] > 0.1 && left1[0] < 0.02, `expected quad on right at t=1, got left=${left1[0]} right=${right1[0]}`);

    // Unedited graph restores quad to the left.
    const gBase = buildRasterGraph(device, scene, W, H);
    gBase.execute(device.getRenderContext());
    const imgBase = await readOutput(device, gBase, "Light.color", W, H);
    const leftBase = regionMeanRgb(imgBase, W, 10, 22, 26, 38);
    assert(leftBase[0] > 0.1, `expected restored quad on left, got ${leftBase[0]}`);
});

gpuTest("A429N6.objectEditAddHideTransformAndRestore", async ({ device }) => {
    const W = 64, H = 64;
    const redMat: SceneMaterialDesc = {
        name: "Red",
        header: { materialType: MaterialType.Standard, alphaMode: AlphaMode.Opaque },
        basic: { baseColor: new float4(0.9, 0.1, 0.1, 1), specular: new float4(0, 0.7, 0, 0) },
    };
    const greenMat: SceneMaterialDesc = {
        name: "Green",
        header: { materialType: MaterialType.Standard, alphaMode: AlphaMode.Opaque },
        basic: { baseColor: new float4(0.1, 0.9, 0.1, 1), specular: new float4(0, 0.7, 0, 0) },
    };
    const scene = new Scene(device, [makeQuad(0, 0, -2, 2, -2, 2)], [redMat, greenMat], [makeDirectionalLight()]);
    scene.setEnvMap(new EnvMap(device, { width: 1, height: 1, data: new Float32Array([0, 0, 0, 1]) } as never));
    scene.camera.setPosition(new float3(0, 0, 4));
    scene.camera.setTarget(new float3(0, 0, 0));
    scene.camera.setAspectRatio(1);

    // Hide red scene:0 and add a green Box at origin.
    const g = buildRasterGraph(device, scene, W, H);
    g.addPass(createPass(device, "ObjectEdit", {
        operations: [
            { op: "set_visible", id: "scene:0", visible: false },
            { op: "add_primitive", id: "user:greenBox", primitive: "Box", size: [1.2, 1.2, 1.2], materialIndex: 1 },
        ],
    }), "Obj");
    g.addEdge("Obj.state", "GBuf.sceneState");
    g.execute(device.getRenderContext());
    const imgEdit = await readOutput(device, g, "Light.color", W, H);
    const centerEdit = regionMeanRgb(imgEdit, W, 26, 38, 26, 38);
    const cornerEdit = regionMeanRgb(imgEdit, W, 2, 8, 2, 8);
    assert(centerEdit[1] > centerEdit[0] * 3, `expected green box in center, got ${centerEdit}`);
    assert(cornerEdit[0] < 0.02 && cornerEdit[1] < 0.02, `expected hidden red quad in corner, got ${cornerEdit}`);

    // Unedited graph restores red quad and removes user:greenBox.
    const gBase = buildRasterGraph(device, scene, W, H);
    gBase.execute(device.getRenderContext());
    const imgBase = await readOutput(device, gBase, "Light.color", W, H);
    const centerBase = regionMeanRgb(imgBase, W, 26, 38, 26, 38);
    assert(centerBase[0] > centerBase[1] * 3, `expected restored red quad in center, got ${centerBase}`);
});

gpuTest("A429N6.sculptInflateDeformsMeshAndRestores", async ({ device }) => {
    const W = 64, H = 64;
    const plane = buildPrimitiveMesh("Plane", [4, 1, 4], 16);
    const mat: SceneMaterialDesc = {
        name: "Clay",
        header: { materialType: MaterialType.Standard, alphaMode: AlphaMode.Opaque },
        basic: { baseColor: new float4(0.7, 0.7, 0.7, 1), specular: new float4(0, 0.8, 0, 0) },
    };
    const scene = new Scene(
        device,
        [{ vertices: plane.vertices, indices: new Uint32Array(plane.indices), materialID: 0 }],
        [mat],
        [{
            type: LightType.Directional,
            name: "SideKey",
            dirW: new float3(-0.7, -0.7, 0),
            intensity: new float3(3, 3, 3),
            active: true,
            castShadow: false,
        }],
    );
    scene.setEnvMap(new EnvMap(device, { width: 1, height: 1, data: new Float32Array([0, 0, 0, 1]) } as never));
    scene.camera.setPosition(new float3(0, 3.5, 0.01));
    scene.camera.setTarget(new float3(0, 0, 0));
    scene.camera.setUpVector(new float3(0, 0, -1));
    scene.camera.setAspectRatio(1);

    // Baseline flat plane: left and right slopes of center have identical shading.
    const gFlat = buildRasterGraph(device, scene, W, H);
    gFlat.execute(device.getRenderContext());
    const flatImg = await readOutput(device, gFlat, "Light.color", W, H);
    const flatLeft = regionMeanRgb(flatImg, W, 20, 28, 28, 36);
    const flatRight = regionMeanRgb(flatImg, W, 36, 44, 28, 36);
    assert(Math.abs(flatLeft[0] - flatRight[0]) < 0.02, `expected uniform flat shading, got L=${flatLeft[0]} R=${flatRight[0]}`);

    // Sculpt Inflate at origin creates a bump: side facing light (+X) gets brighter than opposite (-X)!
    const gSculpt = buildRasterGraph(device, scene, W, H);
    gSculpt.addPass(createPass(device, "Sculpt", {
        target: "scene:0",
        recomputeNormals: true,
        strokes: [{ brush: "Inflate", center: [0, 0, 0], radius: 1.4, strength: 0.7, falloff: "Smooth" }],
    }), "Sculpt");
    gSculpt.addEdge("Sculpt.deformState", "GBuf.deformState");
    gSculpt.execute(device.getRenderContext());
    const sculptImg = await readOutput(device, gSculpt, "Light.color", W, H);
    const sculptLeft = regionMeanRgb(sculptImg, W, 20, 28, 28, 36);
    const sculptRight = regionMeanRgb(sculptImg, W, 36, 44, 28, 36);
    assert(
        Math.abs(sculptRight[0] - sculptLeft[0]) > 0.15,
        `expected sculpted bump shading contrast across slopes, got L=${sculptLeft[0]} R=${sculptRight[0]}`,
    );

    // Unedited graph restores flat plane.
    gFlat.execute(device.getRenderContext());
    const restoredImg = await readOutput(device, gFlat, "Light.color", W, H);
    const restLeft = regionMeanRgb(restoredImg, W, 20, 28, 28, 36);
    const restRight = regionMeanRgb(restoredImg, W, 36, 44, 28, 36);
    assert(Math.abs(restLeft[0] - restRight[0]) < 0.02, `expected restored flat shading, got L=${restLeft[0]} R=${restRight[0]}`);
});
