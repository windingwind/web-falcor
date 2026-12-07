/**
 * A211 phase 4: the shipped BSDF energy tables (Blender 4.4.3 Cycles data) are reproducible from their definitions.
 * scripts/bsdf-lut/gen.mjs integrates what each cell of cycles_precompute averages (single-scatter GGX, VNDF sampling) with a
 * low-discrepancy sequence; a sparse subset of cells of the four integral tables is regenerated here and must match the
 * shipped values to the Monte Carlo noise of the shipped data. `node scripts/gen-bsdf-lut.mjs` compares every cell.
 * sheen_ltc (the Zeltner 2022 LTC fit: optimiser output plus a volumetric albedo) is not regenerated; it stays shipped data.
 */

import path from "node:path";
import { fileURLToPath } from "node:url";
import { describe, expect, it } from "vitest";
import { kBsdfLutTables } from "../src/index.js";

const here = path.dirname(fileURLToPath(import.meta.url));
const kGen = path.resolve(here, "../../../scripts/bsdf-lut/gen.mjs");

interface Gen {
    kLayout: Record<string, { offset: number; nx: number; ny: number; nz: number }>;
    generate(table: string, samples: number, cells?: number[]): Float32Array;
}

describe("BSDF energy tables regenerate from their definitions (A211 phase 4)", () => {
    for (const [table, stride, bound, samples] of [["ggxE", 53, 2e-3, 16384], ["ggxEavg", 7, 2e-3, 262144], ["genSchlickIorS", 211, 2e-3, 16384], ["genSchlickS", 211, 2e-3, 16384]] as const) {
        it(`${table} matches the shipped data (sparse cells)`, async () => {
            const gen = (await import(/* @vite-ignore */ kGen)) as Gen;
            const L = gen.kLayout[table]!;
            const total = L.nx * L.ny * L.nz;
            const cells: number[] = [];
            for (let i = 0; i < total; i += stride) cells.push(i);
            // The grazing/degenerate corners are where float32 behaviour matters: always include the first and last cell and the first z slice.
            cells.push(total - 1, 1, L.nx * L.ny - 1);
            const out = gen.generate(table, samples, cells);
            let max = 0;
            cells.forEach((flat, k) => { max = Math.max(max, Math.abs(out[k]! - kBsdfLutTables[L.offset + flat]!)); });
            expect(max).toBeLessThan(bound);
        }, 120_000);
    }
});
