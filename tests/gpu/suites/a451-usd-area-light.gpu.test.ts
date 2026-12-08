/**
 * A451: Hardware WebGPU test verifying UsdLuxLightAPI inputs:normalize = 1 on RectLight
 * (Blender 4.4 official USD export of AREA lights) and treatAsPoint = 1 on SphereLight
 * match Cycles radiance/intensity in PathTracer.
 */
import {
    RenderGraph,
    Scene,
    TextureManager,
    createPass,
    extractUsdCamerasAndLights,
    float2,
    float3,
    float4,
    type AnalyticLight,
    type Device,
    type SceneMaterialDesc,
} from "@web-falcor/falcor";
import "@web-falcor/render-passes";
import { gpuTest, expectEq } from "../harness/registry.js";
import { readOut } from "./stylize-helpers.js";

const W = 64;
const H = 64;

function makeFloorScene(device: Device, lights: AnalyticLight[]): Scene {
    const floor = {
        materialID: 0,
        vertices: [
            new float3(-3, 0, -3),
            new float3(3, 0, -3),
            new float3(3, 0, 3),
            new float3(-3, 0, 3),
        ].map((position, i) => ({
            position,
            normal: new float3(0, 1, 0),
            tangent: new float4(1, 0, 0, 1),
            texCrd: new float2(i === 1 || i === 2 ? 1 : 0, i >= 2 ? 1 : 0),
        })),
        indices: new Uint32Array([0, 2, 1, 0, 3, 2]),
    };
    const mat: SceneMaterialDesc = {
        name: "matte",
        header: { doubleSided: true },
        basic: { baseColor: new float4(0.8, 0.8, 0.8, 1), specular: new float4(0, 1.0, 0.0, 0) },
    };
    const scene = new Scene(device, [floor], [mat], lights, new TextureManager());
    scene.camera.setPosition(new float3(0, 2.5, 2.5));
    scene.camera.setTarget(new float3(0, 0, 0));
    scene.camera.setAspectRatio(1);
    return scene;
}

async function meanCenter(device: Device, lights: AnalyticLight[]): Promise<number> {
    const scene = makeFloorScene(device, lights);
    const g = new RenderGraph(device, "A451UsdLightPT");
    g.onResize(W, H);
    g.addPass(createPass(device, "VBufferRT", {}), "VBuf");
    g.addPass(createPass(device, "PathTracer", { samplesPerPixel: 16, fixedSeed: 42 }), "PT");
    g.addEdge("VBuf.vbuffer", "PT.vbuffer");
    g.markOutput("PT.color");
    g.setScene(scene);
    g.execute(device.renderContext);
    const buf = await readOut(device, g, "PT.color");
    let sum = 0;
    let count = 0;
    for (let y = 24; y < 40; y++) {
        for (let x = 24; x < 40; x++) {
            const o = (y * W + x) * 4;
            sum += buf[o]!;
            count++;
        }
    }
    return sum / count;
}

gpuTest("A451.usdNormalizedRectAndTreatAsPointMatchCycles", async ({ device }) => {
    const power = 100;
    const baseI = power / Math.PI;
    const expectedRadiance = power / (Math.PI * 6); // 2m x 3m = 6 m^2

    // 1. Blender-style normalized RectLight (inputs:normalize = 1, intensity = 100/pi) must match explicit radiance 100/(6*pi).
    const normUsda = `#usda 1.0
(
    metersPerUnit = 1
    upAxis = "Y"
)
def Xform "L" {
    double3 xformOp:translate = (0, 2.5, 0)
    float xformOp:rotateX = -90
    uniform token[] xformOpOrder = ["xformOp:translate", "xformOp:rotateX"]
    def RectLight "Area" {
        float inputs:width = 2
        float inputs:height = 3
        float inputs:intensity = ${baseI}
        bool inputs:normalize = 1
    }
}`;
    const rawUsda = `#usda 1.0
(
    metersPerUnit = 1
    upAxis = "Y"
)
def Xform "L" {
    double3 xformOp:translate = (0, 2.5, 0)
    float xformOp:rotateX = -90
    uniform token[] xformOpOrder = ["xformOp:translate", "xformOp:rotateX"]
    def RectLight "Area" {
        float inputs:width = 2
        float inputs:height = 3
        float inputs:intensity = ${expectedRadiance}
    }
}`;
    const mNorm = await meanCenter(device, extractUsdCamerasAndLights(normUsda).lights);
    const mRaw = await meanCenter(device, extractUsdCamerasAndLights(rawUsda).lights);
    expectEq(mNorm > 0.1, true, `normalized USD RectLight illuminates floor (${mNorm})`);
    const ratio = mNorm / mRaw;
    expectEq(Math.abs(ratio - 1.0) < 0.02, true, `normalized USD RectLight matches Cycles radiance (ratio=${ratio.toFixed(4)})`);

    // 2. Blender-style treatAsPoint SphereLight (radius=0, treatAsPoint=1, normalize=1) illuminates floor instead of 0-area black.
    const pointUsda = `#usda 1.0
(
    metersPerUnit = 1
    upAxis = "Y"
)
def Xform "P" {
    double3 xformOp:translate = (0, 2.0, 0)
    uniform token[] xformOpOrder = ["xformOp:translate"]
    def SphereLight "Pt" {
        float inputs:radius = 0
        bool treatAsPoint = 1
        float inputs:intensity = ${baseI}
        bool inputs:normalize = 1
    }
}`;
    const mPt = await meanCenter(device, extractUsdCamerasAndLights(pointUsda).lights);
    expectEq(mPt > 0.1, true, `USD treatAsPoint SphereLight illuminates floor (${mPt})`);
});
