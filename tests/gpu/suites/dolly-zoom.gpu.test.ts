/** A planar subject retains pixel height while a rear marker changes perspective. */
import { DollyZoom, Scene, Vector3Curve, float2, float3, float4, type Device } from "@web-falcor/falcor";
import { gpuTest, expectEq } from "../harness/registry.js";
import { buildGraph } from "./fx-helpers.js";
import { read } from "./stylize-helpers.js";

/** Original two-plane fixture, deliberately independent of imported scene assets. */
export function makeDollyZoomScene(device: Device): Scene {
    const meshes = [
        { z: 0, x: 0, width: 0.6, height: 1.6, materialID: 0 },
        { z: -6, x: 2.5, width: 1, height: 3.5, materialID: 1 },
    ].map(({ z, x, width, height, materialID }) => ({
        vertices: [
            new float3(x - width / 2, 1 - height / 2, z),
            new float3(x + width / 2, 1 - height / 2, z),
            new float3(x + width / 2, 1 + height / 2, z),
            new float3(x - width / 2, 1 + height / 2, z),
        ].map((position) => ({
            position,
            normal: new float3(0, 0, 1),
            tangent: new float4(1, 0, 0, 1),
            texCrd: new float2(0, 0),
        })),
        indices: new Uint32Array([0, 1, 2, 0, 2, 3]),
        materialID,
    }));
    const scene = new Scene(device, meshes, [
        { basic: { baseColor: new float4(0.9, 0.1, 0.1, 1) } },
        { basic: { baseColor: new float4(0.1, 0.2, 0.9, 1) } },
    ]);
    scene.camera.setAspectRatio(1);
    return scene;
}

/** Color classification measures actual raster coverage, not the controller formula. */
function coverageHeight(image: Float32Array, width: number, red: boolean): number {
    let low = Infinity,
        high = -Infinity;
    for (let pixel = 0; pixel < image.length / 4; pixel++) {
        const matches = red ? image[pixel * 4]! > 0.8 && image[pixel * 4 + 2]! < 0.2 : image[pixel * 4 + 2]! > 0.8;
        if (matches) {
            low = Math.min(low, Math.floor(pixel / width));
            high = Math.max(high, Math.floor(pixel / width));
        }
    }
    return Number.isFinite(low) ? high - low + 1 : 0;
}

gpuTest("DollyZoom.subjectScaleAndBackgroundPerspective", async ({ device }) => {
    const scene = makeDollyZoomScene(device);
    const zoom = new DollyZoom({
        position: new Vector3Curve([
            { time: 0, value: new float3(0, 1, 8) },
            { time: 1, value: new float3(0, 1, 4) },
        ]),
        target: new Vector3Curve([{ time: 0, value: new float3(0, 1, 0) }]),
        referenceFocalLength: 40,
    });
    const graph = buildGraph(device, scene, [], [], ["G.diffuseOpacity"], 192, 192);
    const subjectHeights: number[] = [],
        backgroundHeights: number[] = [];
    for (const time of [0, 0.5, 1]) {
        zoom.apply(scene.camera, time);
        graph.execute(device.renderContext);
        const image = await read(device, graph.getOutput("G.diffuseOpacity")!);
        subjectHeights.push(coverageHeight(image, 192, true));
        backgroundHeights.push(coverageHeight(image, 192, false));
    }
    expectEq(
        subjectHeights.every((height) => height > 20 && Math.abs(height - subjectHeights[0]!) <= 1),
        true,
        "real subject pixels keep their size",
    );
    expectEq(Math.abs(backgroundHeights[0]! - backgroundHeights[2]!) > 10, true, "background projection changes with camera distance");
    scene.camera.setFocalLength(40);
    graph.execute(device.renderContext);
    const uncorrected = coverageHeight(await read(device, graph.getOutput("G.diffuseOpacity")!), 192, true);
    expectEq(uncorrected > subjectHeights[0]! * 1.8, true, "the same dolly without lens compensation enlarges the subject");
});
