/**
 * End-to-end GPU verification for pbrt-v4 participating media import (A362 / D139 I5) onto the A355 PathTracer
 * multi-GridVolume path: loads pbrt-v4 scenes with MakeNamedMedium (homogeneous + uniformgrid) and MediumInterface
 * through runPbrtScene and checks Beer-Lambert transmittance against the analytical value.
 */

import { RenderGraph, createPass, runPbrtScene, type Device, type Scene } from "@web-falcor/falcor";
import "@web-falcor/render-passes";
import { gpuTest, expectEq } from "../harness/registry.js";
import { readOut } from "./stylize-helpers.js";

const W = 64;
const H = 64;
const FRAMES = 64;

async function renderLinearMeanCenter(device: Device, scene: Scene): Promise<[number, number, number]> {
    scene.camera.setAspectRatio(W / H);
    const graph = new RenderGraph(device, "PbrtMedia");
    graph.onResize(W, H);
    graph.addPass(createPass(device, "VBufferRT", { useAlphaTest: false }), "VBufferRT");
    graph.addPass(
        createPass(device, "PathTracer", {
            samplesPerPixel: 1,
            maxSurfaceBounces: 0,
            emissiveSampler: "Uniform",
            useGridVolumes: true,
        }),
        "PathTracer",
    );
    graph.addPass(createPass(device, "AccumulatePass", { enabled: true, precisionMode: "Single" }), "Accumulate");
    graph.addEdge("VBufferRT.vbuffer", "PathTracer.vbuffer");
    graph.addEdge("PathTracer.color", "Accumulate.input");
    graph.markOutput("Accumulate.output");
    graph.setScene(scene);
    for (let f = 0; f < FRAMES; f++) graph.execute(device.renderContext);

    const data = await readOut(device, graph, "Accumulate.output");
    // Average the central 16x16 patch (rays within ~5 deg of optical axis, cos(theta) > 0.996).
    const x0 = Math.floor(W * 0.375);
    const x1 = Math.floor(W * 0.625);
    const y0 = Math.floor(H * 0.375);
    const y1 = Math.floor(H * 0.625);
    let r = 0, g = 0, b = 0, n = 0;
    for (let y = y0; y < y1; y++) {
        for (let x = x0; x < x1; x++) {
            const idx = (y * W + x) * 4;
            r += data[idx]!;
            g += data[idx + 1]!;
            b += data[idx + 2]!;
            n++;
        }
    }
    return [r / n, g / n, b / n];
}

const CAMERA_AND_BACKDROP = `
    LookAt 0 0 -4  0 0 0  0 1 0
    Camera "perspective" "float fov" [ 30 ]
    WorldBegin
    AttributeBegin
        AreaLightSource "diffuse" "rgb L" [ 1 1 1 ]
        Material "diffuse" "rgb reflectance" [ 0 0 0 ]
        Shape "trianglemesh"
            "integer indices" [ 0 2 1 0 3 2 ]
            "point3 P" [ -4 -4 2  4 -4 2  4 4 2  -4 4 2 ]
    AttributeEnd
`;

gpuTest("PbrtMedia.a362HomogeneousAndUniformGridTransmittance", async ({ device }) => {
    // 1. Control scene without media: emissive backdrop radiance = 1.0.
    const controlScene = await runPbrtScene(device, CAMERA_AND_BACKDROP, "http://localhost/");
    expectEq(controlScene.gridVolumes.length, 0, "control scene has no GridVolumes");
    const ctrl = await renderLinearMeanCenter(device, controlScene);
    for (let c = 0; c < 3; c++) {
        if (Math.abs(ctrl[c]! - 1.0) > 0.02) {
            throw new Error(`control channel ${c}: expected ~1.0, got ${ctrl[c]!.toFixed(4)}`);
        }
    }

    // 2. Two-medium pbrt-v4 scene:
    //    - homogeneous slab z in [-1, 0], L=1.0, sigma_a=0.6, sigma_s=0 -> tau_A = 0.6
    //    - uniformgrid slab z in [0.2, 1.2], L=1.0, density=0.5, sigma_a=0.8, sigma_s=0 -> tau_B = 0.4
    //    Total optical depth tau = 1.0 -> analytical Beer-Lambert transmittance T = exp(-1.0) = 0.36788.
    const mediaSrc = `
        ${CAMERA_AND_BACKDROP}
        MakeNamedMedium "slabA"
            "string type" [ "homogeneous" ]
            "rgb sigma_a" [ 0.6 0.6 0.6 ]
            "rgb sigma_s" [ 0 0 0 ]
            "float scale" [ 1.0 ]
        MakeNamedMedium "slabB"
            "string type" [ "uniformgrid" ]
            "integer nx" [ 2 ] "integer ny" [ 2 ] "integer nz" [ 2 ]
            "float density" [ 0.5 0.5 0.5 0.5 0.5 0.5 0.5 0.5 ]
            "point3 p0" [ -3 -3 0.2 ]
            "point3 p1" [ 3 3 1.2 ]
            "rgb sigma_a" [ 0.8 0.8 0.8 ]
            "rgb sigma_s" [ 0 0 0 ]
            "float scale" [ 1.0 ]
        AttributeBegin
            Material "interface"
            MediumInterface "slabA" ""
            Shape "trianglemesh"
                "integer indices" [ 0 1 2 0 2 3 4 6 5 4 7 6 ]
                "point3 P" [ -3 -3 -1  3 -3 -1  3 3 -1  -3 3 -1  -3 -3 0  3 -3 0  3 3 0  -3 3 0 ]
        AttributeEnd
        AttributeBegin
            Material "none"
            MediumInterface "slabB" ""
            Shape "trianglemesh"
                "integer indices" [ 0 1 2 0 2 3 4 6 5 4 7 6 ]
                "point3 P" [ -3 -3 0.2  3 -3 0.2  3 3 0.2  -3 3 0.2  -3 -3 1.2  3 -3 1.2  3 3 1.2  -3 3 1.2 ]
        AttributeEnd
    `;
    const mediaScene = await runPbrtScene(device, mediaSrc, "http://localhost/");
    expectEq(mediaScene.gridVolumes.length, 2, "pbrt-v4 media scene emits 2 GridVolumes");
    const meas = await renderLinearMeanCenter(device, mediaScene);
    const expected = Math.exp(-1.0);
    for (let c = 0; c < 3; c++) {
        if (Math.abs(meas[c]! - expected) > 0.025) {
            throw new Error(`media channel ${c}: expected ${expected.toFixed(4)} ± 0.025, got ${meas[c]!.toFixed(4)}`);
        }
    }
});
