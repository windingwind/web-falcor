"""
Regenerates blender-display-devices.json: the synthetic linear Rec.709 sample set of gen-blender-view-transforms.py (greys,
ten hues over 2^-6..2^8, black) through Blender 4.4.3's Standard view on each of its displays (sRGB, Display P3, Rec.1886,
Rec.2020), saved as 16-bit PNG and read back raw. Standard is the identity view, so what differs per display is only the
gamut conversion from Rec.709 and the transfer function, which is what DisplayTransform implements. Colour management only.
Run: blender -b --factory-startup --python gen-blender-display-devices.py -- OUT_DIR
"""
import bpy, json, sys, os
out = sys.argv[sys.argv.index("--") + 1]
samples = []
for i in range(-40, 33):
    v = 2.0 ** (i / 4.0); samples.append((v, v, v))
hues = [(1,0,0),(0,1,0),(0,0,1),(1,1,0),(0,1,1),(1,0,1),(1,0.5,0.1),(0.2,0.6,1),(0.9,0.2,0.5),(0.3,1,0.3)]
for h in hues:
    for e in range(-6, 9, 2):
        s = 2.0 ** e; samples.append((h[0]*s, h[1]*s, h[2]*s))
samples.append((0.0, 0.0, 0.0))
n = len(samples)
img = bpy.data.images.new("ramp", width=n, height=1, float_buffer=True, alpha=True)
px = []
for r, g, b in samples: px += [r, g, b, 1.0]
img.pixels = px
scene = bpy.context.scene
scene.view_settings.view_transform = "Standard"
scene.view_settings.look = "None"
scene.view_settings.exposure = 0; scene.view_settings.gamma = 1
scene.render.image_settings.file_format = "PNG"; scene.render.image_settings.color_depth = "16"
res = {"samples": samples}
for display, key in (("sRGB", "sRGB"), ("Display P3", "DisplayP3"), ("Rec.1886", "Rec1886"), ("Rec.2020", "Rec2020")):
    scene.display_settings.display_device = display
    path = f"{out}/dd-{key}.png"
    img.save_render(path, scene=scene)
    chk = bpy.data.images.load(path); chk.colorspace_settings.name = "Non-Color"
    p = list(chk.pixels)
    res[key] = [[round(p[4*k], 6), round(p[4*k+1], 6), round(p[4*k+2], 6)] for k in range(n)]
    bpy.data.images.remove(chk)
    os.remove(path)
json.dump(res, open(f"{out}/blender-display-devices.json", "w"))
print("ok", n)
