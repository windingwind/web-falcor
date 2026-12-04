/**
 * A211 (P0-4): the BSDF energy tables are material-system data. Every scene's materialBuffer0 holds them bit-exact at
 * MaterialSystem.bsdfLutByteOffset (16-byte aligned, after all other regions), with or without other material data.
 */

import { MaterialType, Scene, float4, kBsdfLutTables } from "@web-falcor/falcor";
import { expectEq, gpuTest } from "../harness/registry.js";

type SceneInternals = { buffers: Record<string, { getBlob(): Promise<Uint8Array> }>; bsdfLutByteOffset: number };

async function tablesAtOffset(scene: Scene): Promise<{ offset: number; mismatches: number; size: number }> {
    const s = scene as unknown as SceneInternals;
    const blob = await s.buffers["materialBuffer0"]!.getBlob();
    const offset = s.bsdfLutByteOffset;
    const table = new Float32Array(blob.buffer.slice(blob.byteOffset + offset, blob.byteOffset + offset + kBsdfLutTables.byteLength));
    let mismatches = 0;
    for (let i = 0; i < kBsdfLutTables.length; i++) if (table[i] !== kBsdfLutTables[i]) mismatches++;
    return { offset, mismatches, size: blob.byteLength };
}

gpuTest("BsdfLut.sceneMaterialBufferHoldsTables", async ({ device }) => {
    // No materials at all, and a standard material with an extension record (clearcoat) before the tables.
    const empty = await tablesAtOffset(new Scene(device, [], [], []));
    expectEq(empty.offset, 0, "empty scene: tables start the buffer");
    expectEq(empty.mismatches, 0, "empty scene: tables bit-exact");
    expectEq(empty.size >= kBsdfLutTables.byteLength, true, "empty scene: buffer holds the whole table");

    const coated = new Scene(device, [], [{
        name: "coated",
        header: { materialType: MaterialType.Standard },
        basic: { baseColor: new float4(0.8, 0.2, 0.1, 1) },
        extension: { clearcoat: { factor: 1, roughness: 0.1 } },
    } as never], []);
    const withExtension = await tablesAtOffset(coated);
    expectEq(withExtension.offset > 0 && withExtension.offset % 16 === 0, true, `tables after the extension record, 16-aligned (offset ${withExtension.offset})`);
    expectEq(withExtension.mismatches, 0, "coated scene: tables bit-exact");
});
