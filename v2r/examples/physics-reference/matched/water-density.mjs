// Same kernel sum as the GPU, for one interior particle in the quantized initial lattice.
export function referenceDensity(spacing, support, cubic = false) {
    const h = Math.round(support * 4096), s = Math.round(spacing * 4096);
    const squaredRadius = h ** 2;
    const shift = squaredRadius >= 2 ** 22 ? 5 : 0;
    const reach = Math.floor(h / s);
    let total = 0;
    for (let z = -reach; z <= reach; z++)
        for (let y = -reach; y <= reach; y++)
            for (let x = -reach; x <= reach; x++) {
                const r2 = (x * x + y * y + z * z) * s * s;
                if (r2 >= squaredRadius) continue;
                if (cubic) {
                    const q = Math.floor(Math.floor(Math.sqrt(r2)) * 1024 / h);
                    const radius = q <= 512 ? q : 1024 - q;
                    const square = Math.floor(radius ** 2 / 1024);
                    const cube = Math.floor(square * radius / 1024);
                    total += q <= 512 ? 1024 - 6 * square + 6 * cube : 2 * cube;
                } else {
                    const q = 1024 - Math.floor(((r2 >> shift) * 1024) / (squaredRadius >> shift));
                    total += Math.floor(q ** 3 / 1024 ** 2);
                }
            }
    return total / 1024;
}

/** Field value at a planar free surface halfway between liquid and missing lattice layers. */
export function planarSurfaceIso(spacing, support, restDensity) {
    const reach = Math.ceil(support / spacing);
    let sum = 0;
    for (let z = -reach; z <= reach; z++) {
        for (let y = 0; y < reach; y++) {
            for (let x = -reach; x <= reach; x++) {
                const q = 2 * spacing * Math.hypot(x, y + 0.5, z) / support;
                if (q < 1) sum += 1 - 1.5 * q * q + 0.75 * q ** 3;
                else if (q < 2) sum += 0.25 * (2 - q) ** 3;
            }
        }
    }
    return sum / restDensity;
}
