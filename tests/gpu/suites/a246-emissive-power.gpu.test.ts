/**
 * A246: emissive texture power comes from the RGBA8 texels the GPU holds, with straight alpha ignored.
 * The expected power is computed here from the texels written into the PNGs (not from any previous run), so a silent
 * zero (the old 2D-canvas read) can never serve as the reference.
 */
import { encode } from "fast-png";
import { decodeGltfTextureImage } from "../../../packages/falcor/src/Scene/Importer/GltfTextureImage.js";
import { Scene, TextureManager, float2, float3, float4 } from "@web-falcor/falcor";
import { buildGltfMaterials } from "../../../packages/falcor/src/Scene/Importer/GltfMaterialTextures.js";
import { gpuTest, expectEq } from "../harness/registry.js";

const kTextureIDMask = 0x1fffffff;

/** A 2x2 plane (area 4, two triangles of area 2) with UVs over the whole texture. */
function panel(materialID: number, x: number) {
    return {
        materialID,
        vertices: [new float3(x - 1, -1, 0), new float3(x + 1, -1, 0), new float3(x + 1, 1, 0), new float3(x - 1, 1, 0)].map((position, index) => ({
            position,
            normal: new float3(0, 0, 1),
            tangent: new float4(1, 0, 0, 1),
            texCrd: new float2(index === 1 || index === 2 ? 1 : 0, index >= 2 ? 1 : 0),
        })),
        indices: new Uint32Array([0, 1, 2, 0, 2, 3]),
    };
}

const srgbToLinear = (c: number) => (c <= 0.04045 ? c / 12.92 : Math.pow((c + 0.055) / 1.055, 2.4));
const luminance = (rgb: number[]) => 0.2126 * rgb[0]! + 0.7152 * rgb[1]! + 0.0722 * rgb[2]!;

gpuTest("A246.emissivePowerMatchesRgba8Texels", async ({ device }) => {
    // Uniform 4x4 RGBA8 textures, so every triangle's average radiance equals the texel regardless of footprint.
    const cases: { name: string; texel: [number, number, number, number] }[] = [
        { name: "opaque", texel: [200, 100, 50, 255] },
        { name: "alpha-bearing (64)", texel: [200, 100, 50, 64] },
        { name: "fully transparent (0)", texel: [255, 128, 240, 0] },
    ];
    const textures = await Promise.all(
        cases.map(({ texel }) => {
            const data = new Uint8Array(4 * 4 * 4);
            for (let i = 0; i < 16; i++) data.set(texel, i * 4);
            return decodeGltfTextureImage(new Blob([new Uint8Array(encode({ width: 4, height: 4, channels: 4, depth: 8, data }))]));
        }),
    );
    const manager = new TextureManager();
    const materials = await buildGltfMaterials(
        cases.map((_c, index) => ({ emissiveTexture: { index }, emissiveFactor: [1, 1, 1] })),
        textures,
        manager,
    );
    await Scene.prepareEmissiveTextures(device, materials, manager);
    const scene = new Scene(device, cases.map((_c, index) => panel(index, index * 3)), materials, [], manager);
    const flux = scene.getEmissiveFluxes();
    expectEq(flux.length, cases.length * 2, "two emissive triangles per panel");
    const report: string[] = [];
    cases.forEach(({ name, texel }, index) => {
        const linear = [texel[0], texel[1], texel[2]].map((c) => srgbToLinear(c / 255));
        const expectedPower = luminance(linear) * 4 * Math.PI; // luminance(radiance) * area * pi, area = 4
        const power = flux[index * 2]! + flux[index * 2 + 1]!;
        const read = manager.readLinearPixels(materials[index]!.basic!.texEmissive! & kTextureIDMask)!;
        for (let c = 0; c < 3; c++) {
            expectEq(Math.abs(read.rgb[c]! - linear[c]!) < 1e-4, true, `${name}: texel channel ${c} read back from the GPU (${read.rgb[c]} vs ${linear[c]})`);
        }
        expectEq(expectedPower > 0, true, `${name}: expected power from the texels is non-zero`);
        expectEq(Math.abs(power - expectedPower) / expectedPower < 1e-3, true, `${name}: emissive power ${power} vs expected ${expectedPower} from RGBA8 ${texel}`);
        report.push(`${name}: texel RGBA8 ${texel.join(",")} expected ${expectedPower.toFixed(5)} got ${power.toFixed(5)}`);
    });
    console.log(`# A246_EMISSIVE_POWER ${JSON.stringify(report)}`);
});
