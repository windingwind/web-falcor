/**
 * Scene::Metadata from Omniverse render settings (usd-metadata.usda's
 * customLayerData.renderSettings), applied by the ToneMapper on setScene when the
 * graph opts in with useSceneMetadata (native: on by default, a silent override; A188).
 * The expected property keys are native's (probed with Mogwai after loading the same file) plus
 * Web-Falcor's trailing exposureFormula. Native writes the scene's values into the properties;
 * Web-Falcor keeps the authored ones there and applies the scene's as overrides (the python
 * getters and the exposure scale read them).
 */

import { RenderGraph, createPass, initScripting, runSceneScript } from "@web-falcor/falcor";
import "@web-falcor/render-passes";
import { gpuTest, expectEq, expectClose } from "../harness/registry.js";

gpuTest("UsdMetadata.toneMapperTakesSceneMetadata", async ({ device }) => {
    await initScripting("/node_modules/pyodide");
    const scene = await runSceneScript(device, "sceneBuilder.importScene('usd-metadata.usda')", "/tests/oracle/assets");
    const m = scene.metadata;
    expectEq(JSON.stringify([m.fNumber, m.filmISO, m.shutterSpeed, m.samplesPerPixel]), JSON.stringify([2.8, 400, 100, 4]), "render settings");
    // Create's bounces minus 2 (primary visibility and NEE), specular at least diffuse.
    expectEq(JSON.stringify([m.maxDiffuseBounces, m.maxSpecularBounces, m.maxTransmissionBounces, m.maxVolumeBounces]), JSON.stringify([5, 5, 5, 5]), "bounce mapping");

    const graph = new RenderGraph(device, "TM");
    graph.addPass(createPass(device, "GBufferRT", { useTraceRayInline: true }), "GBufferRT");
    const tm = createPass(device, "ToneMapper", { autoExposure: false, useSceneMetadata: true });
    graph.addPass(tm, "ToneMapper");
    graph.addEdge("GBufferRT.diffuseOpacity", "ToneMapper.src");
    graph.markOutput("ToneMapper.dst");
    graph.onResize(64, 64);
    graph.setScene(scene);
    await graph.init();
    graph.execute(device.renderContext);
    const props = tm.getProperties().toJSON();
    const expected = { outputSize: "Default", useSceneMetadata: true, exposureCompensation: 0, autoExposure: false, filmSpeed: 100, whiteBalance: false, whitePoint: 6500, operator: "Aces", clamp: true, whiteMaxLuminance: 1, whiteScale: 11.2, fNumber: 1, shutter: 1, exposureMode: "AperturePriority", exposureFormula: "FalcorLegacy" };
    expectEq(Object.keys(props).join(","), Object.keys(expected).join(","), "native's property keys and order");
    for (const [k, v] of Object.entries(expected)) {
        if (typeof v === "number") expectClose(props[k] as number, v, 1e-5, k);
        else expectEq(props[k], v, k);
    }

    // The values in effect are the scene's (native's 400 / 2.8 / 100).
    const live = tm as unknown as { filmSpeed: number; fNumber: number; shutter: number };
    expectClose(live.filmSpeed, 400, 1e-5, "effective filmSpeed");
    expectClose(live.fNumber, 2.8, 1e-5, "effective fNumber");
    expectClose(live.shutter, 100, 1e-5, "effective shutter");

    // useSceneMetadata = false keeps the pass's own settings.
    const own = createPass(device, "ToneMapper", { useSceneMetadata: false, fNumber: 1.4 });
    own.setScene(scene);
    expectClose((own as unknown as { fNumber: number }).fNumber, 1.4, 1e-6, "metadata ignored when disabled");
});
