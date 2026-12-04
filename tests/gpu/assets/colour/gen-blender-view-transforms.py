"""
Regenerates blender-view-transforms.json: a synthetic linear Rec.709 sample set (greys 2^-10..2^8 in quarter stops,
ten hues at 2^-6..2^8) through Blender 4.4.3 view transforms AgX, Khronos PBR Neutral and Standard (sRGB display),
saved as 16-bit PNG and read back. Colour management only (OCIO on the CPU), no rendering.
Run: blender -b --factory-startup --python gen-blender-view-transforms.py -- OUT_DIR
"""
import bpy, json, sys, math
out = sys.argv[sys.argv.index("--")+1]
samples = []
for i in range(-40, 33):           # greys 2^-10 .. 2^8 in quarter stops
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
scene.render.image_settings.file_format = "OPEN_EXR"
res = {"samples": samples}
for view in ["AgX", "Khronos PBR Neutral", "Standard"]:
    scene.view_settings.view_transform = view
    scene.view_settings.look = "None"
    scene.view_settings.exposure = 0; scene.view_settings.gamma = 1
    scene.display_settings.display_device = "sRGB"
    scene.render.image_settings.file_format = "PNG"; scene.render.image_settings.color_depth = "16"
    path = f"{out}/{view.replace(' ', '_')}.png"
    img.save_render(path, scene=scene)
    chk = bpy.data.images.load(path); chk.colorspace_settings.name = "Non-Color"
    p = list(chk.pixels)
    res[view] = [[round(p[4*k], 6), round(p[4*k+1], 6), round(p[4*k+2], 6)] for k in range(n)]
json.dump(res, open(f"{out}/blender-view-transforms.json", "w"))
print("ok", n)
