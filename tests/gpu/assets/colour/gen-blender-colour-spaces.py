"""
Regenerates blender-colour-spaces.json: a synthetic sample set (greys, ten hues over 2^-6..2^8, black, plus out-of-gamut and
negative primaries) read by Blender 4.4.3's colour management as if it were encoded in ACEScg, Linear Rec.2020,
Linear DCI-P3 D65 and ACES2065-1, i.e. converted by its OCIO config from that space to its scene-linear space
("Linear Rec.709"). Entry result[space][i] = Rec.709 value of samples[i] interpreted in `space`; the engine's
colorSpaceMatrix(space, Rec709) must reproduce it. Assumption the fixture rests on (true for float OpenEXR in Blender 4.4): the EXR writer stores the raw floats with no colour
management conversion on save, and the loader converts from the image's chosen `colorspace_settings` to scene linear.
Run: blender -b --factory-startup --python gen-blender-colour-spaces.py -- OUT_DIR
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
samples += [(-0.1, 0.5, 0.2), (1.5, -0.2, 0.0), (0.0, 0.0, 4.0), (-0.05, -0.05, 0.3)]  # out of gamut
n = len(samples)
img = bpy.data.images.new("src", width=n, height=1, float_buffer=True, alpha=True)
px = []
for r, g, b in samples: px += [r, g, b, 1.0]
img.pixels = px
scene = bpy.context.scene
s = scene.render.image_settings
s.file_format = "OPEN_EXR"; s.color_depth = "32"
src = f"{out}/cs-src.exr"
img.save_render(src, scene=scene)
res = {"samples": samples, "ocio_config": "Blender 4.4.3 colormanagement/config.ocio"}
for key, space in {"ACEScg": "ACEScg", "Rec2020": "Linear Rec.2020", "DisplayP3": "Linear DCI-P3 D65", "ACES2065_1": "ACES2065-1"}.items():
    chk = bpy.data.images.load(src)
    chk.colorspace_settings.name = space
    chk.reload()
    p = list(chk.pixels)
    res[key] = [[p[4*k], p[4*k+1], p[4*k+2]] for k in range(n)]
    bpy.data.images.remove(chk)
os.remove(src)
json.dump(res, open(f"{out}/blender-colour-spaces.json", "w"))
print("ok", n)
