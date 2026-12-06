import {
    ComputePass, ResourceBindFlags, ResourceFormat, ResourceType, Sampler, Scene, Texture,
    TextureAddressingMode, TextureFilteringMode, float2, float3, float4, type Device,
} from "@web-falcor/falcor";
import { expectEq, gpuTest } from "../harness/registry.js";

function sharedDiagonalRoof(device: Device, coverage: "open" | "half" | "closed"): Scene {
    const extent = 65536;
    const xMax = coverage === "half" ? 0 : extent;
    const z = coverage === "open" ? -1 : 1;
    const vertices = [[-extent,-extent],[xMax,-extent],[-extent,extent],[xMax,extent]].map(([x,y]) => ({
        position: new float3(x!,y!,z), normal: new float3(0,0,-1),
        tangent: new float4(1,0,0,1), texCrd: new float2(0,0),
    }));
    return new Scene(device,[{vertices,indices:new Uint32Array([0,2,1,1,2,3]),materialID:0}],
        [{basic:{baseColor:new float4(1,1,1,1)}}]);
}

// A196 furnace ruling K1: identical perimeter, winding, coverage, seeds and oracle.
function tessellatedRoof(device: Device, coverage: "open" | "half" | "closed"): Scene {
    const extent = 65536;
    // Preserve the outer rectangle and the half-plane boundary while bounding cell aspect
    // ratios so A317's conservative t > tError filter keeps grazing outer-annulus hits.
    const ys = [-extent, -8192, -1024, -128, -16, 0, 16, 128, 1024, 8192, extent];
    const xs = coverage === "half" ? ys.slice(0, 6) : ys;
    const z = coverage === "open" ? -1 : 1;
    const vertices = ys.flatMap(y => xs.map(x => ({
        position: new float3(x, y, z), normal: new float3(0, 0, -1),
        tangent: new float4(1, 0, 0, 1), texCrd: new float2(0, 0),
    })));
    const indices: number[] = [];
    for (let row = 0; row < ys.length - 1; row++) {
        for (let col = 0; col < xs.length - 1; col++) {
            const a = row * xs.length + col, b = a + xs.length;
            indices.push(a, b, a + 1, a + 1, b, b + 1);
        }
    }
    return new Scene(device, [{ vertices, indices: new Uint32Array(indices), materialID: 0 }],
        [{ basic: { baseColor: new float4(1, 1, 1, 1) } }]);
}

async function checkFurnace(device: Device, roof: typeof sharedDiagonalRoof): Promise<void> {
    const cube = new Texture(device,{type:ResourceType.TextureCube,format:ResourceFormat.RGBA16Float,width:16,height:16});
    for (let face = 0; face < 6; face++) {
        const texels = new Uint16Array(16*16*4);
        for (let i=0; i<256; i++) texels.set([0x3c00,0x3c00,0,0x3c00],4*i);
        if (face === 4) texels[4*(6*16+11)+1] = 0x5c04; // 257 in binary16.
        cube.setSubresourceBlob(0,face,texels);
    }
    const sampler = new Sampler(device, {
        minFilter:TextureFilteringMode.Linear, magFilter:TextureFilteringMode.Linear,
        addressModeU:TextureAddressingMode.Clamp,addressModeV:TextureAddressingMode.Clamp,addressModeW:TextureAddressingMode.Clamp,
    });
    for (const coverage of ["open","half","closed"] as const) {
        const scene = roof(device,coverage);
        const defines = scene.getSceneDefines().addAll({ENV_PREFILTERED_INPUT:1,BRDF_MODEL:0});
        const pass = ComputePass.create(device,{path:"WebFalcor/SampledSkyGGXTest.cs.slang",defines});
        const buffer = device.createStructuredBuffer(16, 2*4096, ResourceBindFlags.UnorderedAccess | ResourceBindFlags.ShaderResource);
        const root = pass.getRootVar();
        scene.bindShaderData(root);
        root["gMeasures"] = buffer;
        root["gEnvPrefiltered"] = cube;
        root["gEnvPrefilteredSampler"] = sampler;
        root["CB"]["gSkySpecularSamples"] = 64;
        root["CB"]["gSkySpecularSeed"] = 0;
        const run = async (count: number) => {
            root["CB"]["gBatchCount"] = count;
            pass.execute(device.renderContext,count || 512);
            return new Float32Array((await buffer.getBlob()).buffer).slice(0,8*(count || 512));
        };
        const measures = await run(0), repeat = await run(0);
        expectEq(measures.every((v,i)=>v===repeat[i]),true,"fixed-seed replay");
        for (let i=0;i<512;i++) {
            const j=i*8;
            expectEq(measures[j+3],0,"clamp count");
            expectEq(measures[j+6],1,"exactly one black channel");
            expectEq(measures[j+7],0,"nonfinite count");
            expectEq(measures[j+2],0,"black-channel response");
            // Independent solid-angle quadrature in tests/oracle/sampled-sky-ggx/tilted.py.
            // Reflection across x=0 bisects the visible part of each aligned lobe.
            const tiltedOpen = [0.999035985, 0.997631226, 0.995294125, 0.991687313,
                                0.999900063, 0.999720151, 0.999356914, 0.998650543];
            const open = i < 256 ? 1 : tiltedOpen[Math.floor((i-256)/32)]!;
            const exact = coverage === "closed" ? 0 : coverage === "open" ? open : open/2;
            const tolerance = coverage === "closed" || (i < 256 && coverage === "open") ? 1e-6 : .04;
            expectEq(Math.abs(measures[j]!-exact)<=tolerance,true,`${coverage} case ${i} red=${measures[j]} reference=${exact}`);

        }
        if (coverage==="half") {
            const samples = await run(4096);
            const residuals: number[] = [];
            // Boundary-split integral of the bilinearly filtered 16x16 +Z texel.
            const reference = 0.6964550103066919;
            for (let b=0;b<32;b++) {
                let residual=0;
                for(let j=0;j<128;j++) {
                    const at=(128*b+j)*8;
                    residual += samples[at+4]! - reference*samples[at+5]!;
                    expectEq(samples[at+3]!+samples[at+7]!,0,"cap clamp and nonfinite counts");
                }
                residuals.push(residual/128);
            }
            const mean=residuals.reduce((a,b)=>a+b)/32;
            const se=Math.sqrt(residuals.reduce((a,b)=>a+(b-mean)**2,0)/(31*32));
            // Independent normal batch means give P(|t31| > 4) ≈ 3.65e-4 for this single bright-cap test.
            expectEq(Math.abs(mean/se)<=4,true,`bright-cap residual t=${mean/se}`);
        }
        buffer.destroy();
    }
    cube.destroy();
}

gpuTest("SkyVisibility.sampledGGXFurnace", async ({ device }) => {
    await checkFurnace(device, tessellatedRoof);
});

gpuTest("SkyVisibility.sampledGGXFurnaceSharedDiagonal", async ({ device }) => {
    await checkFurnace(device, sharedDiagonalRoof);
});
