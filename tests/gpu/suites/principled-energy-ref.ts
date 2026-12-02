/**
 * CPU reference of DeferredLighting's Principled energy terms (PrincipledEnergy.slangh): the same Cycles tables
 * (Blender v4.4.3, Apache-2.0) and the same lookups (Cycles lookup_table_read{,_2D,_3D}). For CPU-parity tests.
 */
import { kPrincipledTableOffsets as O, kPrincipledTables as T } from "@web-falcor/render-passes";

const sat = (x: number) => Math.min(Math.max(x, 0), 1);

function read(x: number, offset: number, size: number): number {
    x = sat(x) * (size - 1);
    const index = Math.min(Math.trunc(x), size - 1), nindex = Math.min(index + 1, size - 1), t = x - index;
    const d0 = T[offset + index]!;
    return t === 0 ? d0 : (1 - t) * d0 + t * T[offset + nindex]!;
}
function read2D(x: number, y: number, offset: number, xs: number, ys: number): number {
    y = sat(y) * (ys - 1);
    const index = Math.min(Math.trunc(y), ys - 1), nindex = Math.min(index + 1, ys - 1), t = y - index;
    const d0 = read(x, offset + xs * index, xs);
    return t === 0 ? d0 : (1 - t) * d0 + t * read(x, offset + xs * nindex, xs);
}
function read3D(x: number, y: number, z: number, offset: number): number {
    z = sat(z) * 15;
    const index = Math.min(Math.trunc(z), 15), nindex = Math.min(index + 1, 15), t = z - index;
    const d0 = read2D(x, y, offset + 256 * index, 16, 16);
    return t === 0 ? d0 : (1 - t) * d0 + t * read2D(x, y, offset + 256 * nindex, 16, 16);
}

export interface PrincipledEnergyRef { specularAlbedo: number[]; diffuseWeight: number; multiscatter: number[] }

/** evalPrincipledEnergy(metallic, base, dielectricF0, roughness, cosTheta), as the shader. */
export function principledEnergy(metallic: number, base: number[], f0d: number[], roughness: number, cosTheta: number): PrincipledEnergyRef {
    const mu = sat(cosTheta), m = sat(metallic), f = Math.max(f0d[0]!, f0d[1]!, f0d[2]!);
    const hasD = f > 0 && m < 1;
    const sM = read3D(roughness, mu, 0.5, O.genSchlickS);
    const sD = hasD ? read3D(roughness, mu, Math.sqrt(Math.sqrt(f)), O.genSchlickIorS) : 0;
    const aM = base.map((b) => b + (1 - b) * sM), aD = hasD ? f0d.map((x) => x + (1 - x) * sD) : [0, 0, 0];
    const E = read2D(roughness, mu, O.ggxE, 32, 32), Eavg = read(roughness, O.ggxEavg, 32);
    const sf0 = Math.sqrt(sat(f));
    let sFss = 0;
    if (sf0 > 0 && sf0 < 1) { const eta = (1 + sf0) / (1 - sf0); sFss = sat(((eta - 1) / (4.08567 + 1.00071 * eta) - f) / (1 - f)); }
    const fss = [0, 1, 2].map((c) => m * (base[c]! + (1 - base[c]!) * (2 / 42)) + (1 - m) * (hasD ? f0d[c]! + (1 - f0d[c]!) * sFss : 0));
    const fms = fss.map((x) => (x * Eavg) / (1 - x * (1 - Eavg)));
    return {
        specularAlbedo: [0, 1, 2].map((c) => m * aM[c]! + (1 - m) * aD[c]!),
        diffuseWeight: sat(1 - Math.max(aD[0]!, aD[1]!, aD[2]!)),
        multiscatter: fms.map((x) => (E > 0 ? 1 + (x * (1 - E)) / E : 1)),
    };
}

/** Directional albedo of Cycles' Zeltner sheen lobe at view cosine c and sheen roughness r (sheen_ltc albedo block). */
export function sheenAlbedo(cosTheta: number, roughness: number): number {
    const r = Math.min(Math.max(roughness, 1e-3), 1);
    const a = read2D(cosTheta, r, O.sheenLtc, 32, 32), albedo = read2D(cosTheta, r, O.sheenLtc + 2048, 32, 32);
    return Math.abs(a) < 1e-5 || albedo < 1e-5 ? 0 : albedo;
}
