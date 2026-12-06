/**
 * Cascade blending (CascadedShadowMap.blendFraction, A335) through the VisibilityQuery pass on the stylize test scene.
 *  - blendFraction 0 is the hard-seam path; any other value changes the visibility only inside the blend band
 *    [split*(1-f), split] of the first cascade and leaves every other pixel bit-identical;
 *  - blended values stay inside [0, 1] and the band is actually used (at least one pixel changes);
 *  - DeferredLighting (its own copy of the lookup) reproduces the VisibilityQuery visibility bit for bit with blending on;
 *  - repeated execution is bitwise equal.
 */

import { RenderGraph, createPass, type Device, type Scene } from "@web-falcor/falcor";
import "@web-falcor/render-passes";
import type { CascadedShadowMap } from "@web-falcor/render-passes";
import { gpuTest, expectEq } from "../harness/registry.js";
import { kL, kSize, makeScene, read, log, bitwiseEqual } from "./stylize-helpers.js";

let graphCount = 0;
const kBlend = 0.5;

async function render(device: Device, scene: Scene, blendFraction: number | undefined) {
    const g = new RenderGraph(device, `CsmBlend${++graphCount}`);
    g.onResize(kSize, kSize);
    g.addPass(createPass(device, "GBufferRaster", { samplePattern: "Center" }), "G");
    const csm = createPass(device, "CascadedShadowMap", { cascadeCount: 2, mapSize: 512, splitLambda: 0, ...(blendFraction === undefined ? {} : { blendFraction }) }) as CascadedShadowMap;
    g.addPass(csm, "CSM");
    g.addPass(createPass(device, "VisibilityQuery", { mode: "ShadowMap" }), "V");
    g.addEdge("G.vbuffer", "V.vbuffer");
    g.addEdge("CSM.shadowMap", "V.shadowMap");
    g.addEdge("CSM.cascadeData", "V.cascadeData");
    g.addPass(createPass(device, "DeferredLighting", { brdf: "Material", shadowMode: "ShadowMap", envLighting: false }), "DL");
    g.addEdge("G.vbuffer", "DL.vbuffer");
    g.addEdge("CSM.shadowMap", "DL.shadowMap");
    g.addEdge("CSM.cascadeData", "DL.cascadeData");
    g.markOutput("V.visibility");
    g.markOutput("DL.visibility");
    g.markOutput("G.posW");
    g.setScene(scene);
    g.execute(device.renderContext);
    g.execute(device.renderContext);
    const vis = await read(device, g.getOutput("V.visibility")!);
    const pos = await read(device, g.getOutput("G.posW")!);
    const dl = await read(device, g.getOutput("DL.visibility")!);
    g.execute(device.renderContext);
    const again = await read(device, g.getOutput("V.visibility")!);
    const splits = csm.computeCascades(kL).splits;
    return { vis, pos, again, splits, dl };
}

gpuTest("CascadedShadowMap.blendFractionChangesOnlyTheBlendBand", async ({ device }) => {
    const scene = makeScene(device, [0.02, 0.02, 0.02]);
    const hard = await render(device, scene, 0);
    const soft = await render(device, scene, kBlend);
    // The pass default is a 0.1 band: omitting the property equals asking for 0.1 explicitly, bit for bit.
    const byDefault = await render(device, scene, undefined);
    const explicit = await render(device, scene, 0.1);
    expectEq(bitwiseEqual(byDefault.vis, explicit.vis), true, "the default blendFraction is 0.1");
    const cam = scene.camera;
    const p = cam.getPosition(), t = cam.getTarget();
    const f = [t.x - p.x, t.y - p.y, t.z - p.z];
    const fl = Math.hypot(f[0]!, f[1]!, f[2]!);
    const split0 = hard.splits[0]!;
    const lo = split0 * (1 - kBlend), hi = split0;
    let changed = 0, outsideChanged = 0, inBand = 0, outOfRange = 0;
    for (let i = 0; i < kSize * kSize; i++) {
        if (hard.pos[i * 4 + 3] === 0) continue;
        const viewZ = ((hard.pos[i * 4]! - p.x) * f[0]! + (hard.pos[i * 4 + 1]! - p.y) * f[1]! + (hard.pos[i * 4 + 2]! - p.z) * f[2]!) / fl;
        const band = viewZ > lo && viewZ <= hi;
        if (band) inBand++;
        const a = hard.vis[i * 4]!, b = soft.vis[i * 4]!;
        if (!(b >= 0 && b <= 1)) outOfRange++;
        if (a !== b) {
            changed++;
            if (!band) outsideChanged++;
        }
    }
    log(`CSM blend: split0 ${split0.toFixed(3)}, band (${lo.toFixed(3)}, ${hi.toFixed(3)}], ${inBand} px in band, ${changed} changed, ${outsideChanged} changed outside the band, ${outOfRange} out of [0,1]`);
    expectEq(inBand > 0, true, "the first split lies inside the visible geometry");
    expectEq(outsideChanged, 0, "pixels outside the blend band are bit-identical to the hard-seam result");
    expectEq(outOfRange, 0, "blended visibility stays in [0, 1]");
    expectEq(changed > 0, true, "blending changes at least one pixel inside the band");
    let dlBad = 0;
    for (let i = 0; i < kSize * kSize; i++) {
        if (soft.vis[i * 4 + 3] === 0 || !(soft.vis[i * 4 + 1]! > 1e-6)) continue; // DeferredLighting reports 1 for back-facing light
        if (soft.vis[i * 4] !== soft.dl[i]) dlBad++;
    }
    expectEq(dlBad, 0, "DeferredLighting blends exactly like the shared visibility code");
    expectEq(bitwiseEqual(soft.vis, soft.again), true, "repeated execution is bitwise equal");
    expectEq(bitwiseEqual(hard.vis, hard.again), true, "hard-seam repeat is bitwise equal");
});
