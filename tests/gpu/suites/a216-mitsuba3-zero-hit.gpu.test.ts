/**
 * A216 Mitsuba 3 L1 zero-hit verification:
 *   - Imported opacity-0 `mask` BSDF produces 0 hits in both GBufferRaster and VBufferRT.
 *   - Imported `null` BSDF produces 0 hits in both GBufferRaster and VBufferRT.
 *   - Opaque diffuse control produces 100% hits in both GBufferRaster and VBufferRT.
 */

import { RenderGraph, createPass, runMitsubaScene, type Device, type Scene } from "@web-falcor/falcor";
import "@web-falcor/render-passes";
import { expectEq, gpuTest } from "../harness/registry.js";
import { readOutput } from "./gltf-finite-read.js";

const kSize = 32;

function mitsubaRectXml(bsdfXml: string): string {
    return `
<scene version="3.0.0">
  <sensor type="perspective">
    <float name="fov" value="45"/>
    <transform name="to_world">
      <lookat origin="0, 0, 3" target="0, 0, 0" up="0, 1, 0"/>
    </transform>
  </sensor>
  <shape type="rectangle">
    <transform name="to_world">
      <scale value="4"/>
    </transform>
    ${bsdfXml}
  </shape>
</scene>`;
}

async function countHits(device: Device, scene: Scene): Promise<{ rasterHits: number; rtHits: number }> {
    const g = new RenderGraph(device, "A216Mitsuba3ZeroHit");
    g.onResize(kSize, kSize);
    g.addPass(createPass(device, "GBufferRaster", { samplePattern: "Center" }), "GR");
    g.addPass(createPass(device, "GBufferRT", { samplePattern: "Center" }), "RT");
    g.markOutput("GR.mask");
    g.markOutput("RT.posW");
    g.setScene(scene);
    const ctx = device.renderContext;
    try {
        await g.init();
        g.execute(ctx);
        const rasterMask = await readOutput(device, g, "GR.mask");
        const rtPosW = await readOutput(device, g, "RT.posW");
        let rasterHits = 0;
        let rtHits = 0;
        const maskStride = Math.max(1, Math.round(rasterMask.length / (kSize * kSize)));
        for (let i = 0; i < kSize * kSize; i++) {
            if (rasterMask[i * maskStride]! > 0.5) rasterHits++;
            if (rtPosW[i * 4 + 3]! > 0.5) rtHits++;
        }
        return { rasterHits, rtHits };
    } finally {
        g.releaseResources(ctx);
    }
}

gpuTest("A216.Mitsuba3.maskZeroAndNullBsdfZeroHits", async ({ device }) => {
    const cases = [
        {
            label: "opaque-control",
            bsdf: `<bsdf type="diffuse"><rgb name="reflectance" value="0.7, 0.7, 0.7"/></bsdf>`,
            expectedHits: kSize * kSize,
        },
        {
            label: "mask-opacity-0",
            bsdf: `<bsdf type="mask"><float name="opacity" value="0.0"/><bsdf type="diffuse"><rgb name="reflectance" value="0.8, 0.2, 0.2"/></bsdf></bsdf>`,
            expectedHits: 0,
        },
        {
            label: "null-bsdf",
            bsdf: `<bsdf type="null"/>`,
            expectedHits: 0,
        },
    ];

    for (const { label, bsdf, expectedHits } of cases) {
        const scene = await runMitsubaScene(device, mitsubaRectXml(bsdf), "http://localhost/");
        try {
            const { rasterHits, rtHits } = await countHits(device, scene);
            console.log(`# A216 Mitsuba3 L1 [${label}]: rasterHits=${rasterHits}/${kSize * kSize} rtHits=${rtHits}/${kSize * kSize}`);
            expectEq(rasterHits, expectedHits, `${label}: GBufferRaster hits`);
            expectEq(rtHits, expectedHits, `${label}: GBufferRT hits`);
        } finally {
            scene.destroy();
        }
    }
});
