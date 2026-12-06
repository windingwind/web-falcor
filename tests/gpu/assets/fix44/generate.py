"""Generate fix44's physical reference. Run with NumPy and SciPy from any directory.

ground.csv holds the registered ground pixel IDs and raster positions from the public
128x128 fix44 two-quad scene. The visibility cutoff of 0.95 fixes its 2,302 receivers.
For each roughness write little-endian float64 rows: pixel, RGB, RGB standard errors.
No measured engine radiance is an input.
"""
from pathlib import Path

import numpy as np
from numpy.polynomial.legendre import leggauss
from scipy.interpolate import RegularGridInterpolator
from scipy.stats import qmc

HERE = Path(__file__).resolve().parent
TABLES = HERE.parents[3] / "packages/falcor/src/Scene/Material/BsdfLutTables.ts"
SKY = np.array([0.4, 0.5, 0.6])
CAMERA = np.array([0.8, 2.2, 2.4])
IOR = 1.5
GAUSS_POINTS, GAUSS_WEIGHTS = leggauss(72)


def directional_albedo(roughness, no_v):
    # Independent interpolation of the published Blender 4.4.3 dielectric and GGX E tables (A211 phase 2 darkening).
    src = TABLES.read_text()
    e_txt = src.split("// table_ggx_E\n", 1)[1].split("// table_", 1)[0].strip().rstrip(",")
    eavg_txt = src.split("// table_ggx_Eavg\n", 1)[1].split("// table_", 1)[0].strip().rstrip(",")
    s_txt = src.split("// table_ggx_gen_schlick_ior_s\n", 1)[1].split("// table_", 1)[0].strip().rstrip(",")
    axis32 = np.linspace(0, 1, 32)
    axis16 = np.linspace(0, 1, 16)
    e_lut = RegularGridInterpolator((axis32, axis32), np.fromstring(e_txt, dtype=np.float32, sep=",").reshape(32, 32))
    eavg_lut = RegularGridInterpolator((axis32,), np.fromstring(eavg_txt, dtype=np.float32, sep=","))
    s_lut = RegularGridInterpolator((axis16, axis16, axis16), np.fromstring(s_txt, dtype=np.float32, sep=",").reshape(16, 16, 16))
    f0 = ((IOR - 1) / (IOR + 1)) ** 2
    sf0 = np.sqrt(f0)
    eta = (1.0 + sf0) / (1.0 - sf0)
    real_fss = (eta - 1.0) / (4.08567 + 1.00071 * eta)
    fss = f0 + (1.0 - f0) * np.clip((real_fss - f0) / (1.0 - f0), 0.0, 1.0)
    e_val = e_lut(np.column_stack((no_v, np.full(no_v.size, roughness))))
    e_avg = float(eavg_lut(np.array([roughness]))[0])
    fms = fss * e_avg / (1.0 - fss * (1.0 - e_avg))
    darkening = e_val + fms * (1.0 - e_val)
    coords = np.column_stack((np.full(no_v.size, f0 ** 0.25), no_v, np.full(no_v.size, roughness)))
    return darkening * (f0 + (1 - f0) * s_lut(coords))


def brdf_cos(no_v, no_l, vo_l, roughness):
    # Isotropic GGX, height-correlated Smith masking, exact unpolarized dielectric Fresnel.
    alpha2 = roughness ** 4
    vo_h2 = (1 + vo_l) * 0.5
    no_h2 = (no_l + no_v) ** 2 / (4 * vo_h2)
    cos_i = np.sqrt(vo_h2)
    cos_t = np.sqrt(1 - (1 - vo_h2) / IOR ** 2)
    rs = (cos_i - IOR * cos_t) / (cos_i + IOR * cos_t)
    rp = (cos_t - IOR * cos_i) / (cos_t + IOR * cos_i)
    fresnel = 0.5 * (rs ** 2 + rp ** 2)
    d = alpha2 / (np.pi * (1 + (alpha2 - 1) * no_h2) ** 2)
    sv = np.sqrt(alpha2 + (1 - alpha2) * no_v ** 2)
    sl = np.sqrt(alpha2 + (1 - alpha2) * no_l ** 2)
    return d * fresnel * no_l * 0.5 / (no_l * sv + no_v * sl)


def open_integral(no_v, roughness):
    # Deterministic normalization independent of both the visibility samples and engine output.
    q, weights = GAUSS_POINTS, GAUSS_WEIGHTS
    no_l = (q[:, None] + 1) / 2
    phi = (np.arange(144) + 0.5) * (2 * np.pi / 144)
    lx = np.sqrt(1 - no_l ** 2) * np.cos(phi)
    dots = no_v * no_l + np.sqrt(1 - no_v ** 2) * lx
    return np.pi * (brdf_cos(no_v, no_l, dots, roughness).mean(axis=1) @ weights)


def directions():
    batches = []
    for seed in range(196440, 196456):
        mu, u = qmc.Sobol(2, scramble=True, seed=seed).random_base2(12).T
        radius = np.sqrt(1 - mu ** 2)
        batches.append(np.stack((radius*np.cos(2*np.pi*u), mu, radius*np.sin(2*np.pi*u)), axis=-1))
    return np.stack(batches)


def generate():
    data = np.loadtxt(HERE / "ground.csv", delimiter=",", skiprows=1)
    pixels, points = data[:, 0], data[:, 1:].astype("f4").astype("f8")
    view = CAMERA - points
    view /= np.linalg.norm(view, axis=1, keepdims=True)
    rays = directions()
    dx, dy, dz = rays.transpose(2, 0, 1)
    for label in ("0.5", "0.9", "1"):
        roughness = float(np.float16(float(label)))
        albedo = directional_albedo(roughness, view[:, 1])
        rows = []
        for pixel, pos, v, energy in zip(pixels, points, view, albedo):
            gain = energy / open_integral(v[1], roughness)
            t = (0.6 - pos[1]) / dy
            x, z = pos[0] + t*dx, pos[2] + t*dz
            blocked = (t > 0) & (x >= -0.2) & (x <= 0.6) & (z >= -0.3) & (z <= 0.5)
            integrand = brdf_cos(v[1], dy, v[0]*dx + v[1]*dy + v[2]*dz, roughness)
            intensity = (2*np.pi*gain) * np.mean(integrand * ~blocked, axis=1)
            rows.append([pixel, *(SKY*intensity.mean()), *(SKY*intensity.std(ddof=1)/np.sqrt(len(intensity)))])
        np.asarray(rows, dtype="<f8").tofile(HERE / f"reference-{label}.bin")


if __name__ == "__main__":
    generate()
