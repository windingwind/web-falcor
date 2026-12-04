/**
 * A211 (P0-4): the BSDF energy tables (material-system data) and the shader-side offsets in BsdfEnergyLut.slangh agree,
 * and the scene's material buffer reads them at MaterialSystem.bsdfLutByteOffset.
 */

import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { describe, expect, it } from "vitest";
import { kBsdfLutBytes, kBsdfLutFloats, kBsdfLutOffsets, kBsdfLutTables } from "../src/index.js";

const here = path.dirname(fileURLToPath(import.meta.url));
const kHeader = path.resolve(here, "../shaders/WebFalcor/Rendering/Materials/BsdfEnergyLut.slangh");
const kMaterialSystem = path.resolve(here, "../shaders/WebFalcor/Overrides/Scene/Material/MaterialSystem.slang");

describe("BSDF energy tables (A211)", () => {
    it("keeps the TS table layout and the shader offsets in sync", () => {
        expect(kBsdfLutTables.length).toBe(kBsdfLutFloats);
        expect(kBsdfLutBytes).toBe(49280);
        const src = fs.readFileSync(kHeader, "utf8");
        const constant = (name: string) => Number(new RegExp(`static const uint ${name} = (\\d+)u;`).exec(src)?.[1]);
        expect(constant("kBsdfLutGgxE")).toBe(kBsdfLutOffsets.ggxE);
        expect(constant("kBsdfLutGgxEavg")).toBe(kBsdfLutOffsets.ggxEavg);
        expect(constant("kBsdfLutGenSchlickIorS")).toBe(kBsdfLutOffsets.genSchlickIorS);
        expect(constant("kBsdfLutGenSchlickS")).toBe(kBsdfLutOffsets.genSchlickS);
        expect(constant("kBsdfLutSheenLtc")).toBe(kBsdfLutOffsets.sheenLtc);
        // Table extents: 32x32, 32, 16^3, 16^3, 3x32x32.
        expect(kBsdfLutOffsets.ggxEavg - kBsdfLutOffsets.ggxE).toBe(32 * 32);
        expect(kBsdfLutOffsets.genSchlickIorS - kBsdfLutOffsets.ggxEavg).toBe(32);
        expect(kBsdfLutOffsets.genSchlickS - kBsdfLutOffsets.genSchlickIorS).toBe(16 ** 3);
        expect(kBsdfLutOffsets.sheenLtc - kBsdfLutOffsets.genSchlickS).toBe(16 ** 3);
        expect(kBsdfLutFloats - kBsdfLutOffsets.sheenLtc).toBe(3 * 32 * 32);
        expect(kBsdfLutTables[0]).toBe(1);
        expect(kBsdfLutTables.every(Number.isFinite)).toBe(true);
    });

    it("is read by MaterialSystem from materialBuffer0 at bsdfLutByteOffset (no extra binding)", () => {
        const src = fs.readFileSync(kMaterialSystem, "utf8");
        expect(src).toMatch(/struct MaterialSystem : IBsdfLut/);
        expect(src).toMatch(/asfloat\(materialBuffer0\.Load\(bsdfLutByteOffset \+ 4u \* index\)\)/);
        expect(src).not.toMatch(/StructuredBuffer<float>\s+\w*[Ll]ut/);
    });
});
