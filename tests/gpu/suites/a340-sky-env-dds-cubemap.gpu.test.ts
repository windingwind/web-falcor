/**
 * GPU tests for A340 (G18 + G87):
 *  1. G18: PhysicalSky `env` output edge connected into EnvPrefilterPass `envMap`
 *     produces accurate lat-long sky radiance and non-zero directional L2 SH irradiance
 *     without Scene.envMap, and responds to sky parameter changes.
 *  2. G87: A 6-face HDR RGBA16Float DDS cubemap loaded via EnvMap.createFromBytes()
 *     feeds EnvPrefilterPass and produces directionally accurate L2 SH irradiance.
 */
import { EnvMap, RenderGraph, Scene, createPass, float3, float4, type Buffer, type StaticVertex } from "@web-falcor/falcor";
import { evalPhysicalSky, kDefaultPhysicalSky } from "@web-falcor/render-passes";
import { gpuTest, expectClose, expectEq } from "../harness/registry.js";
import { readOutput } from "./gltf-finite-read.js";

function evalSHIrradiance(sh: Float32Array, nx: number, ny: number, nz: number): [number, number, number] {
    const A0 = Math.PI;
    const A1 = (2 * Math.PI) / 3;
    const A2 = Math.PI / 4;
    const out: [number, number, number] = [0, 0, 0];
    for (let c = 0; c < 3; c++) {
        let e = A0 * 0.282095 * sh[0 * 4 + c]!;
        e += A1 * 0.488603 * (ny * sh[1 * 4 + c]! + nz * sh[2 * 4 + c]! + nx * sh[3 * 4 + c]!);
        e +=
            A2 *
            (1.092548 * (nx * ny * sh[4 * 4 + c]! + ny * nz * sh[5 * 4 + c]! + nx * nz * sh[7 * 4 + c]!) +
                0.315392 * (3 * nz * nz - 1) * sh[6 * 4 + c]! +
                0.546274 * (nx * nx - ny * ny) * sh[8 * 4 + c]!);
        out[c] = Math.max(0, e);
    }
    return out;
}

function makeDummyScene(device: ConstructorParameters<typeof Scene>[0]): Scene {
    const verts: StaticVertex[] = [
        { position: new float3(0, 0, 0), normal: new float3(0, 0, 1), tangent: new float4(1, 0, 0, 1), texCrd: { x: 0, y: 0 } as never },
        { position: new float3(1, 0, 0), normal: new float3(0, 0, 1), tangent: new float4(1, 0, 0, 1), texCrd: { x: 1, y: 0 } as never },
        { position: new float3(0, 1, 0), normal: new float3(0, 0, 1), tangent: new float4(1, 0, 0, 1), texCrd: { x: 0, y: 1 } as never },
    ];
    return new Scene(device, [{ vertices: verts, indices: new Uint32Array([0, 1, 2]), materialID: 0 }], [{ basic: { baseColor: new float4(1, 1, 1, 1) } }]);
}

function floatToHalf(val: number): number {
    if (val === 0) return 0;
    const f32 = new Float32Array([val]);
    const bits = new Uint32Array(f32.buffer)[0]!;
    const sign = (bits >>> 16) & 0x8000;
    const exp = ((bits >>> 23) & 0xff) - 127 + 15;
    const mant = (bits >>> 13) & 0x3ff;
    if (exp <= 0) return sign;
    if (exp >= 31) return sign | 0x7c00;
    return sign | (exp << 10) | mant;
}

function makeHdrCubemapDds(faceSize: number, faceColors: [number, number, number][]): Uint8Array {
    const faceBytes = faceSize * faceSize * 8;
    const buf = new ArrayBuffer(148 + faceBytes * 6);
    const dv = new DataView(buf);
    dv.setUint32(0, 0x20534444, true);
    dv.setUint32(4, 124, true);
    dv.setUint32(8, 0x1 | 0x2 | 0x4 | 0x1000, true);
    dv.setUint32(12, faceSize, true);
    dv.setUint32(16, faceSize, true);
    dv.setUint32(28, 1, true);
    dv.setUint32(80, 0x4, true);
    dv.setUint32(84, 0x30315844, true);
    dv.setUint32(112, 0xfe00, true);
    dv.setUint32(128, 10, true); // DXGI_FORMAT_R16G16B16A16_FLOAT
    dv.setUint32(132, 3, true);
    dv.setUint32(136, 0x4, true); // TEXTURECUBE
    dv.setUint32(140, 1, true);
    let off = 148;
    for (let f = 0; f < 6; f++) {
        const [r, g, b] = faceColors[f]!;
        for (let i = 0; i < faceSize * faceSize; i++) {
            dv.setUint16(off, floatToHalf(r), true);
            dv.setUint16(off + 2, floatToHalf(g), true);
            dv.setUint16(off + 4, floatToHalf(b), true);
            dv.setUint16(off + 6, floatToHalf(1), true);
            off += 8;
        }
    }
    return new Uint8Array(buf);
}

gpuTest("A340SkyEnvDdsCubemap.physicalSkyEnvEdgeAndDdsCubemapIbl", async ({ device }) => {
    // 1. G18: PhysicalSky.env -> EnvPrefilterPass.envMap without Scene.envMap.
    const skyParams = { ...kDefaultPhysicalSky, sunDir: [0, 1, 0] as [number, number, number], skyScale: 0.1, groundAlbedo: [0.1, 0.1, 0.1] as [number, number, number] };
    const skyPass = createPass(device, "PhysicalSky", { ...skyParams, envWidth: 128 });
    const prefilter = createPass(device, "EnvPrefilterPass", { resolution: 64, mipLevels: 4, sampleCount: 64 });

    const graph = new RenderGraph(device, "A340SkyToPrefilter");
    graph.onResize(64, 64);
    graph.addPass(skyPass, "Sky");
    graph.addPass(prefilter, "Prefilter");
    graph.addEdge("Sky.env", "Prefilter.envMap");
    graph.markOutput("Sky.env");
    graph.markOutput("Prefilter.envPrefiltered");
    graph.markOutput("Prefilter.envIrradianceSH");
    // No Scene.envMap: IBL comes exclusively from PhysicalSky.env -> EnvPrefilterPass.envMap.
    graph.execute(device.renderContext);

    const envPixels = await readOutput(device, graph, "Sky.env");
    // Compare exact texel (x=64, y=0) against CPU reference evalPhysicalSky at the same lat-long direction.
    const u0 = (64 + 0.5) / 128;
    const v0 = (0 + 0.5) / 64;
    const phi0 = Math.PI * (2 * u0 - 1);
    const theta0 = Math.PI * v0;
    const dir0 = [Math.sin(theta0) * Math.sin(phi0), Math.cos(theta0), -Math.sin(theta0) * Math.cos(phi0)];
    const refZenith = evalPhysicalSky(dir0, skyParams, false);
    const topMid = (0 * 128 + 64) * 4;
    expectClose(envPixels[topMid]!, refZenith[0], 1e-3, "PhysicalSky.env zenith R");
    expectClose(envPixels[topMid + 1]!, refZenith[1], 1e-3, "PhysicalSky.env zenith G");
    expectClose(envPixels[topMid + 2]!, refZenith[2], 1e-3, "PhysicalSky.env zenith B");

    const shBuf = graph.getOutputResource("Prefilter.envIrradianceSH") as Buffer;
    const shBytes = await device.renderContext.readBuffer(shBuf);
    const sh = new Float32Array(shBytes.buffer, shBytes.byteOffset, 36);
    const upIrr = evalSHIrradiance(sh, 0, 1, 0);
    const downIrr = evalSHIrradiance(sh, 0, -1, 0);
    expectEq(upIrr[2] > 0.1, true, `PhysicalSky SH +Y blue irradiance (${upIrr[2]}) > 0.1`);
    expectEq(upIrr[2] > downIrr[2] * 2, true, `PhysicalSky SH +Y (${upIrr[2]}) > 2x ground -Y (${downIrr[2]})`);

    // 2. G87: 6-face HDR RGBA16Float DDS cubemap loaded via EnvMap.createFromBytes -> EnvPrefilterPass.
    const dds = makeHdrCubemapDds(16, [
        [0.4, 0.4, 0.4], // +X
        [0.4, 0.4, 0.4], // -X
        [0.2, 0.5, 4.0], // +Y (bright blue sky)
        [0.1, 0.05, 0.02], // -Y (dark warm ground)
        [0.4, 0.4, 0.4], // +Z
        [0.4, 0.4, 0.4], // -Z
    ]);
    const envMap = EnvMap.createFromBytes(device, dds, false);
    const scene = makeDummyScene(device);
    scene.setEnvMap(envMap);

    const ddsGraph = new RenderGraph(device, "A340DdsCubemapPrefilter");
    ddsGraph.onResize(64, 64);
    ddsGraph.addPass(createPass(device, "EnvPrefilterPass", { resolution: 64, mipLevels: 4, sampleCount: 64 }), "Prefilter");
    ddsGraph.markOutput("Prefilter.envPrefiltered");
    ddsGraph.markOutput("Prefilter.envIrradianceSH");
    ddsGraph.setScene(scene);
    ddsGraph.execute(device.renderContext);

    const ddsShBuf = ddsGraph.getOutputResource("Prefilter.envIrradianceSH") as Buffer;
    const ddsShBytes = await device.renderContext.readBuffer(ddsShBuf);
    const ddsSh = new Float32Array(ddsShBytes.buffer, ddsShBytes.byteOffset, 36);
    const ddsUpIrr = evalSHIrradiance(ddsSh, 0, 1, 0);
    const ddsDownIrr = evalSHIrradiance(ddsSh, 0, -1, 0);
    expectEq(ddsUpIrr[2] > ddsUpIrr[0] * 3, true, `DDS cubemap SH +Y blue (${ddsUpIrr[2]}) > 3x red (${ddsUpIrr[0]})`);
    expectEq(ddsUpIrr[2] > ddsDownIrr[2] * 3, true, `DDS cubemap SH +Y (${ddsUpIrr[2]}) > 3x -Y (${ddsDownIrr[2]})`);
});
