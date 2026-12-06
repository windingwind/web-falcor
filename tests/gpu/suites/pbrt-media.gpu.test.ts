/**
 * End-to-end GPU verification for pbrt-v4 participating media import (A362 / D139 I5) onto the A355 PathTracer
 * multi-GridVolume path: loads pbrt-v4 scenes with MakeNamedMedium (homogeneous + uniformgrid) and MediumInterface
 * through runPbrtScene, checks Beer-Lambert transmittance against the analytical value, and verifies explicit
 * fail-closed rejections for non-box boundaries, non-vacuum outside media, and chromatic sigma_t / Le.
 */

import { RenderGraph, createPass, runPbrtScene, type Device, type Scene } from "@web-falcor/falcor";
import "@web-falcor/render-passes";
import { gpuTest, expectEq } from "../harness/registry.js";
import { readOut } from "./stylize-helpers.js";

const W = 64;
const H = 64;
const FRAMES = 64;

function boxMesh(x0: number, y0: number, z0: number, x1: number, y1: number, z1: number): string {
    return `
        Shape "trianglemesh"
            "integer indices" [
                0 1 2  0 2 3
                4 6 5  4 7 6
                0 4 5  0 5 1
                2 6 7  2 7 3
                0 3 7  0 7 4
                1 5 6  1 6 2
            ]
            "point3 P" [
                ${x0} ${y0} ${z0}  ${x1} ${y0} ${z0}  ${x1} ${y1} ${z0}  ${x0} ${y1} ${z0}
                ${x0} ${y0} ${z1}  ${x1} ${y0} ${z1}  ${x1} ${y1} ${z1}  ${x0} ${y1} ${z1}
            ]
    `;
}

async function expectRejects(fn: () => Promise<unknown>, pattern: RegExp, label: string): Promise<void> {
    let threw = false;
    try {
        await fn();
    } catch (err) {
        threw = true;
        const msg = err instanceof Error ? err.message : String(err);
        if (!pattern.test(msg)) {
            throw new Error(`${label}: expected error matching ${pattern}, got: ${msg}`);
        }
    }
    if (!threw) throw new Error(`${label}: expected rejection matching ${pattern}, but succeeded`);
}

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
    //    - homogeneous slab z in [-1.5, -0.5], L=1.0, sigma_a=0.6, sigma_s=0 -> tau_A = 0.6
    //    - uniformgrid slab z in [0.2, 1.2], 4x4x4 density=0.5, sigma_a=0.8, sigma_s=0 -> tau_B = 0.4
    //      (voxel size [1, 1, 0.25], 1-voxel halo [-3,-3,-0.05]..[3,3,1.45] strictly contained in bounding box)
    //    Total optical depth tau = 1.0 -> analytical Beer-Lambert transmittance T = exp(-1.0) = 0.36788.
    const density4x4x4 = new Array(64).fill("0.5").join(" ");
    const mediaSrc = `
        ${CAMERA_AND_BACKDROP}
        MakeNamedMedium "slabA"
            "string type" [ "homogeneous" ]
            "rgb sigma_a" [ 0.6 0.6 0.6 ]
            "rgb sigma_s" [ 0 0 0 ]
            "float scale" [ 1.0 ]
        MakeNamedMedium "slabB"
            "string type" [ "uniformgrid" ]
            "integer nx" [ 4 ] "integer ny" [ 4 ] "integer nz" [ 4 ]
            "float density" [ ${density4x4x4} ]
            "point3 p0" [ -2 -2 0.2 ]
            "point3 p1" [ 2 2 1.2 ]
            "rgb sigma_a" [ 0.8 0.8 0.8 ]
            "rgb sigma_s" [ 0 0 0 ]
            "float scale" [ 1.0 ]
        AttributeBegin
            Material "interface"
            MediumInterface "slabA" ""
            ${boxMesh(-3, -3, -1.5, 3, 3, -0.5)}
        AttributeEnd
        AttributeBegin
            Material "none"
            MediumInterface "slabB" ""
            ${boxMesh(-3, -3, -0.05, 3, 3, 1.45)}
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

    // 3. Negative controls: sphere, cube-with-hole+duplicate, out-of-bound uniformgrid, non-vacuum outside, chromatic.
    await expectRejects(
        () =>
            runPbrtScene(
                device,
                `${CAMERA_AND_BACKDROP}
                 MakeNamedMedium "fog" "string type" [ "homogeneous" ] "rgb sigma_a" [ 0.5 0.5 0.5 ] "rgb sigma_s" [ 0 0 0 ]
                 Material "interface"
                 MediumInterface "fog" ""
                 Shape "sphere" "float radius" [ 1 ]`,
                "http://localhost/",
            ),
        /non-box shape 'sphere'/,
        "sphere boundary rejection",
    );
    await expectRejects(
        () =>
            runPbrtScene(
                device,
                `${CAMERA_AND_BACKDROP}
                 MakeNamedMedium "fog" "string type" [ "homogeneous" ] "rgb sigma_a" [ 0.5 0.5 0.5 ] "rgb sigma_s" [ 0 0 0 ]
                 Material "interface"
                 MediumInterface "fog" ""
                 Shape "trianglemesh"
                     "integer indices" [
                         0 1 2  0 2 3
                         4 6 5  4 6 5
                         0 4 5  0 5 1
                         2 6 7  2 7 3
                         0 3 7  0 7 4
                         1 5 6  1 6 2
                     ]
                     "point3 P" [ -1 -1 -1  1 -1 -1  1 1 -1  -1 1 -1  -1 -1 1  1 -1 1  1 1 1  -1 1 1 ]`,
                "http://localhost/",
            ),
        /non-box shape/,
        "holed/duplicated box rejection",
    );
    await expectRejects(
        () =>
            runPbrtScene(
                device,
                `${CAMERA_AND_BACKDROP}
                 MakeNamedMedium "g" "string type" [ "uniformgrid" ]
                     "integer nx" [ 2 ] "integer ny" [ 2 ] "integer nz" [ 2 ]
                     "float density" [ 1 1 1 1 1 1 1 1 ]
                     "point3 p0" [ -2 -2 -2 ] "point3 p1" [ 2 2 2 ]
                     "rgb sigma_a" [ 0.5 0.5 0.5 ] "rgb sigma_s" [ 0 0 0 ]
                 Material "interface"
                 MediumInterface "g" ""
                 ${boxMesh(-1, -1, -1, 1, 1, 1)}`,
                "http://localhost/",
            ),
        /extends outside bounding box/,
        "out-of-bound uniformgrid rejection",
    );
    await expectRejects(
        () =>
            runPbrtScene(
                device,
                `${CAMERA_AND_BACKDROP}
                 MakeNamedMedium "inner" "string type" [ "homogeneous" ] "rgb sigma_a" [ 0.5 0.5 0.5 ] "rgb sigma_s" [ 0 0 0 ]
                 MakeNamedMedium "outer" "string type" [ "homogeneous" ] "rgb sigma_a" [ 0.2 0.2 0.2 ] "rgb sigma_s" [ 0 0 0 ]
                 MediumInterface "inner" "outer"`,
                "http://localhost/",
            ),
        /non-vacuum outside medium/,
        "non-vacuum outside transition rejection",
    );
    await expectRejects(
        () =>
            runPbrtScene(
                device,
                `${CAMERA_AND_BACKDROP}
                 MakeNamedMedium "redAbs" "string type" [ "homogeneous" ] "rgb sigma_a" [ 1.0 0.2 0.1 ] "rgb sigma_s" [ 0 0 0 ]`,
                "http://localhost/",
            ),
        /chromatic extinction/,
        "chromatic absorption rejection",
    );
    await expectRejects(
        () =>
            runPbrtScene(
                device,
                `${CAMERA_AND_BACKDROP}
                 MakeNamedMedium "orangeEmit" "string type" [ "homogeneous" ] "rgb sigma_a" [ 0.5 0.5 0.5 ] "rgb sigma_s" [ 0 0 0 ] "rgb Le" [ 1.0 0.3 0.1 ]`,
                "http://localhost/",
            ),
        /chromatic emission/,
        "chromatic emission rejection",
    );
});
