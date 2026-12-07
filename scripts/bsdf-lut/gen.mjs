/**
 * A211 phase 4: regenerates the BSDF energy tables of packages/falcor/src/Scene/Material/BsdfLutTables.ts from their
 * DEFINITIONS (Blender v4.4.3 intern/cycles/app/cycles_precompute.cpp: what each cell integrates, the axes and their
 * clamps). The estimator is written from that definition; no Cycles code is copied. Cycles uses a Sobol-Burley Monte
 * Carlo (2^20 .. 2^26 samples per cell); this module integrates the same quantity with a 2D low-discrepancy sequence
 * (R2, Roberts 2018), so the results agree with the shipped data to the Monte Carlo noise of the shipped data (about
 * 1e-3 at 2^20 samples for the 16^3 tables), not bit for bit.
 *
 * Definitions (single-scatter GGX reflection, shading normal +Z, alpha = roughness^2, VNDF sampling of the half vector,
 * wi = (sqrt(1 - mu^2), 0, mu); a sample whose reflected direction goes below the horizon contributes 0):
 *   ggx_E[y][x]             mean over samples of (1 + L(wi)) / (1 + L(wi) + L(wo)), roughness x/31, mu y/31 (both clamped to [1e-4, 1])
 *   ggx_Eavg[x]             integral over mu of 2 mu E(roughness, mu), roughness x/31
 *   gen_schlick_ior_s[z][y][x]  mean over samples of saturate((F(cos h.wi, ior) - F0) / (1 - F0)) with the dielectric Fresnel
 *                           F, ior = (1 + z^2) / (1 - z^2) where z = clamp(zIndex/15, 1e-4, 0.99) (so F0 = z^4), roughness x/15, mu y/15
 *   gen_schlick_s[z][y][x]  mean over samples of (1 - cos h.wi)^e with e = 5 (1 - z) / z, z = clamp(zIndex/15, 1e-4, 0.99)
 *   sheen_ltc               NOT regenerated: the Zeltner 2022 LTC fit (optimiser output) is shipped data (see docs/material-bsdf.md)
 * where L(c) = 0.5 (sqrt(1 + alpha^2 (1/c^2 - 1)) - 1) is the GGX Smith lambda.
 */

export const kLayout = {
    ggxE: { offset: 0, nx: 32, ny: 32, nz: 1 },
    ggxEavg: { offset: 1024, nx: 32, ny: 1, nz: 1 },
    genSchlickIorS: { offset: 1056, nx: 16, ny: 16, nz: 16 },
    genSchlickS: { offset: 5152, nx: 16, ny: 16, nz: 16 },
};

const clamp = (v, lo, hi) => Math.min(Math.max(v, lo), hi);
const sat = (v) => clamp(v, 0, 1);
const kPhi2 = 1.324717957244746;
const kA1 = 1 / kPhi2;
const kA2 = 1 / (kPhi2 * kPhi2);

/** Heitz 2018 GGX visible-normal sampling for wi in the local frame (isotropic alpha); returns the half vector via `out`. */
function sampleVndf(wix, wiz, alpha, u1, u2, out) {
    // Stretch the view direction.
    let sx = alpha * wix, sy = 0, sz = wiz;
    const sl = Math.hypot(sx, sy, sz);
    sx /= sl; sy /= sl; sz /= sl;
    const lensq = sx * sx + sy * sy;
    let t1x, t1y;
    if (lensq > 1e-7) { const inv = 1 / Math.sqrt(lensq); t1x = -sy * inv; t1y = sx * inv; } else { t1x = 1; t1y = 0; }
    // T2 = cross(w, T1), T1 has z = 0.
    const t2x = -sz * t1y, t2y = sz * t1x, t2z = sx * t1y - sy * t1x;
    // Disk sample, projected-area parameterisation.
    const r = Math.sqrt(u1), phi = 2 * Math.PI * u2;
    const dx = r * Math.cos(phi);
    let dy = r * Math.sin(phi);
    const s = 0.5 * (1 + sz);
    const hy0 = Math.sqrt(Math.max(0, 1 - dx * dx));
    dy = hy0 + (dy - hy0) * s;
    const dz = Math.sqrt(Math.max(0, 1 - dx * dx - dy * dy));
    const hx = dx * t1x + dy * t2x + dz * sx;
    const hy = dx * t1y + dy * t2y + dz * sy;
    const hz = dx * 0 + dy * t2z + dz * sz;
    // Unstretch.
    let ox = alpha * hx, oy = alpha * hy, oz = Math.max(0, hz);
    const l = Math.hypot(ox, oy, oz);
    out[0] = ox / l; out[1] = oy / l; out[2] = oz / l;
}

const lambda = (alpha2, c) => 0.5 * (Math.sqrt(1 + alpha2 * Math.max(1 / (c * c) - 1, 0)) - 1);

/** Dielectric Fresnel reflectance for a front-face hit (no refracted direction needed). */
function fresnelDielectric(cos, eta) {
    const c = Math.abs(cos);
    let g = eta * eta - 1 + c * c;
    if (g <= 0) return 1;
    g = Math.sqrt(g);
    const A = (g - c) / (g + c);
    const B = (c * (g + c) - 1) / (c * (g - c) + 1);
    return 0.5 * A * A * (1 + B * B);
}

/** The quantity each table averages, per VNDF sample: kind 'E' | 'ior_s' | 's'. */
function integrate(kind, rough, mu, param, n) {
    const alpha = rough * rough, alpha2 = alpha * alpha;
    const wix = Math.sqrt(Math.max(0, 1 - mu * mu)), wiz = mu;
    const lI = lambda(alpha2, mu);
    const h = [0, 0, 0];
    let sum = 0;
    let eta = 1, F0 = 0, ex = 0;
    if (kind === "ior_s") {
        // Single precision like the shipped data: at the first z slice (F0 = 1e-16) the float32 ior is exactly 1, which
        // makes the Fresnel term (and the cell) 0, where double precision would give a grazing-angle residue.
        const f = Math.fround;
        const f0 = f(f(f(param * param) * f(param * param)));
        const sq = f(Math.sqrt(clamp(f0, 0, 0.99)));
        eta = f(f(1 + sq) / f(1 - sq));
        F0 = f(f(f(eta - 1) / f(eta + 1)) ** 2);
    } else if (kind === "s") ex = 5 * ((1 - param) / param);
    let u1 = 0.5, u2 = 0.5;
    for (let i = 0; i < n; i++) {
        u1 = (u1 + kA1) % 1; u2 = (u2 + kA2) % 1;
        sampleVndf(wix, wiz, alpha, u1, u2, h);
        const cosHI = h[0] * wix + h[2] * wiz;
        const wox = 2 * cosHI * h[0] - wix, woz = 2 * cosHI * h[2] - wiz;
        if (woz < 0) continue; // below the horizon: the sampler rejects, the table counts 0
        if (kind === "E") sum += (1 + lI) / (1 + lI + lambda(alpha2, woz));
        else if (kind === "ior_s") sum += sat((fresnelDielectric(cosHI, eta) - F0) / (1 - F0));
        else sum += sat(Math.pow(Math.fround(1 - Math.fround(cosHI)), ex)); // float32 cos, as the shipped data (grazing/near-specular cells)
        void wox;
    }
    return sum / n;
}

/** One cell value. Indices follow the table layout: x = roughness, y = cos theta, z = third axis. */
export function cell(table, x, y, z, samples) {
    const L = kLayout[table];
    const rough = L.nx === 1 ? 0 : clamp(x / (L.nx - 1), 1e-4, 1);
    if (table === "ggxE") return sat(integrate("E", rough, clamp(y / (L.ny - 1), 1e-4, 1), 0, samples));
    if (table === "ggxEavg") {
        // Integral over mu of 2 mu E(rough, mu): midpoint rule over mu, 128 strata, samples/16 per stratum.
        const m = 256;
        let s = 0;
        for (let j = 0; j < m; j++) {
            const mu = clamp((j + 0.5) / m, 1e-4, 1);
            s += 2 * mu * integrate("E", clamp(x / (L.nx - 1), 1e-4, 1), mu, 0, Math.max(256, samples >> 4));
        }
        return sat(s / m);
    }
    const zz = clamp(z / (L.nz - 1), 1e-4, 0.99);
    const mu = clamp(y / (L.ny - 1), 1e-4, 1);
    return sat(integrate(table === "genSchlickIorS" ? "ior_s" : "s", rough, mu, zz, samples));
}

/** Generates a whole table (flat float array in the shipped layout). `cells`: optional list of flat indices. */
export function generate(table, samples, cells) {
    const L = kLayout[table];
    const total = L.nx * L.ny * L.nz;
    const idx = cells ?? Array.from({ length: total }, (_, i) => i);
    const out = new Float32Array(idx.length);
    idx.forEach((flat, k) => {
        const x = flat % L.nx, y = Math.floor(flat / L.nx) % L.ny, z = Math.floor(flat / (L.nx * L.ny));
        out[k] = cell(table, x, y, z, samples);
    });
    return out;
}
