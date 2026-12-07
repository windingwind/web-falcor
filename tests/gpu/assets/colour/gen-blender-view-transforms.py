"""
Regenerates blender-view-transforms.json: a synthetic linear Rec.709 sample set (greys 2^-10..2^8 in quarter stops,
ten hues at 2^-6..2^8) through Blender 4.4.3 view transforms AgX (all 10 AgX looks), Khronos PBR Neutral and Standard
(sRGB display), saved as 16-bit PNG and read back. Colour management only (OCIO on the CPU), no rendering.
Run: blender -b --factory-startup --python gen-blender-view-transforms.py -- OUT_DIR
"""
import bpy, json, os, sys
import numpy as np

out = sys.argv[sys.argv.index("--") + 1]
os.makedirs(out, exist_ok=True)
samples = []
for i in range(-40, 33):           # greys 2^-10 .. 2^8 in quarter stops
    v = 2.0 ** (i / 4.0)
    samples.append((v, v, v))
hues = [(1, 0, 0), (0, 1, 0), (0, 0, 1), (1, 1, 0), (0, 1, 1), (1, 0, 1), (1, 0.5, 0.1), (0.2, 0.6, 1), (0.9, 0.2, 0.5), (0.3, 1, 0.3)]
for h in hues:
    for e in range(-6, 9, 2):
        s = 2.0 ** e
        samples.append((h[0] * s, h[1] * s, h[2] * s))
samples.append((0.0, 0.0, 0.0))
n = len(samples)

img = bpy.data.images.new("ramp", width=n, height=1, float_buffer=True, alpha=True)
px = []
for r, g, b in samples:
    px += [r, g, b, 1.0]
img.pixels = px

scene = bpy.context.scene
scene.render.image_settings.file_format = "OPEN_EXR"

luma = np.array([0.2126, 0.7152, 0.0722], dtype=np.float64)
sample_arr = np.asarray(samples, dtype=np.float64)
energies = sample_arr @ luma
finite_mask = np.all(np.isfinite(sample_arr), axis=-1)
top_k = max(1, int(np.ceil(0.01 * n)))
top1_share = float(np.sort(energies[finite_mask])[-top_k:].sum() / max(float(energies[finite_mask].sum()), 1e-12))

res = {
    "receipt": {
        "blender_version": bpy.app.version_string,
        "blender_hash": bpy.app.build_hash.decode("utf-8", errors="replace") if isinstance(bpy.app.build_hash, bytes) else str(bpy.app.build_hash),
        "settings": {
            "mode": "OCIO_CPU_save_render_16bit_PNG",
            "display_device": "sRGB",
            "exposure": 0.0,
            "gamma": 1.0,
            "resolution": [n, 1],
        },
        "lights": [],
        "valid_pixel_fraction": float(np.mean(finite_mask)),
        "top1_pct_energy_share": round(top1_share, 6),
    },
    "samples": samples,
}

def eval_view(view, look="None"):
    scene.view_settings.view_transform = view
    scene.view_settings.look = look
    scene.view_settings.exposure = 0
    scene.view_settings.gamma = 1
    scene.display_settings.display_device = "sRGB"
    scene.render.image_settings.file_format = "PNG"
    scene.render.image_settings.color_depth = "16"
    tag = f"{view}_{look}".replace(" ", "_").replace("-", "_")
    path = f"{out}/{tag}.png"
    img.save_render(path, scene=scene)
    chk = bpy.data.images.load(path)
    chk.colorspace_settings.name = "Non-Color"
    p = list(chk.pixels)
    bpy.data.images.remove(chk)
    try:
        os.remove(path)
    except OSError:
        pass
    return [[round(p[4 * k], 6), round(p[4 * k + 1], 6), round(p[4 * k + 2], 6)] for k in range(n)]

for view in ["AgX", "Khronos PBR Neutral", "Standard"]:
    res[view] = eval_view(view, "None")

agx_looks = [
    "None",
    "AgX - Punchy",
    "AgX - Greyscale",
    "AgX - Very High Contrast",
    "AgX - High Contrast",
    "AgX - Medium High Contrast",
    "AgX - Base Contrast",
    "AgX - Medium Low Contrast",
    "AgX - Low Contrast",
    "AgX - Very Low Contrast",
]
res["AgXLooks"] = {look: (res["AgX"] if look == "None" else eval_view("AgX", look)) for look in agx_looks}

with open(f"{out}/blender-view-transforms.json", "w") as f:
    json.dump(res, f)
print("ok", n, len(res["AgXLooks"]))
