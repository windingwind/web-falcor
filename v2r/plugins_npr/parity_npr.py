"""Parity of the 28 remaining RPI spatial passes (torch, frozen girecon rpi/rpi/{passes,passes_sg}.py) vs their TS+Slang web-falcor
ports in plugins_npr/. Same harness form as driver/exp4_ports.py: same RPI S100 view00/view01 AOVs (512^2, train split) uploaded through
V2RInput, 2+ param sets per pass, torch on CPU. Target max abs error <= 1e-3.
Split in two so the GPU node needs no torch (vp07 disk):
  ref (CPU torch, mallsoft):  python -I -B parity_npr.py ref NPZ_DIR REFDIR BATCH         -> REFDIR/BATCH/<Type>_<i>_<view>.npy (float32 RGB)
  gpu (numpy only, driver.mjs on 127.0.0.1:8765):  python -I -B parity_npr.py gpu PLUGIN_DIR NPZ_DIR REFDIR OUTDIR BATCH
(BATCH in B1..B4 or a comma list of types)"""
import json, os, sys
import numpy as np

LUTS = ["teal_orange", "bleach_bypass", "sepia", "cross_process", "mono", "warm", "cool"]
MASKS = ["ao", "shadow", "depth_near", "depth_far", "fresnel", "specular", "luma"]
MASK_AOV = {"ao": "ao", "shadow": "shadow", "depth_near": "depth", "depth_far": "depth", "fresnel": "normal", "specular": "specular", "luma": None}
PAL = dict(dark_r=0.08, dark_g=0.1, dark_b=0.25, mid_r=0.6, mid_g=0.45, mid_b=0.35, light_r=0.98, light_g=0.92, light_b=0.75)

# web-falcor type -> (rpi pass, [param sets])
C = {
    "TonemapAces": ("tonemap_aces", [{"prescale": 0.6}, {"prescale": 1.8}]),
    "TonemapReinhard": ("tonemap_reinhard", [{"prescale": 0.8, "white": 2.0}, {"prescale": 2.0, "white": 6.0}]),
    "TonemapFilmic": ("tonemap_filmic", [{"prescale": 1.2, "white": 4.0}, {"prescale": 3.0, "white": 11.0}]),
    "Exposure": ("exposure", [{"ev": 0.7}, {"ev": -1.3}]),
    "Curves": ("curves", [{"lift": 0.05, "gamma": 1.3, "gain": 0.9}, {"lift": -0.08, "gamma": 0.7, "gain": 1.2}]),
    "Lut": ("lut", [{"name": n, "strength": s} for n, s in zip(LUTS, [0.8, 1.0, 0.6, 0.9, 1.0, 0.5, 0.75])]),
    "ColorBalance": ("color_balance", [{"saturation": 1.4, "temperature": 0.2, "tint": -0.1}, {"saturation": 0.4, "temperature": -0.35, "tint": 0.3}]),
    "Fog": ("fog", [{"density": 1.5, "start": 0.1, "r": 0.7, "g": 0.75, "b": 0.8}, {"density": 4.0, "start": 0.3, "r": 0.9, "g": 0.6, "b": 0.45}]),
    "Dof": ("dof", [{"focus": 0.3, "max_coc": 4.0}, {"focus": 0.7, "max_coc": 9.0}]),
    "Blur": ("blur", [{"sigma": 0.8}, {"sigma": 3.5}]),
    "Sharpen": ("sharpen", [{"amount": 0.8, "sigma": 1.0}, {"amount": 1.8, "sigma": 2.2}]),
    "Vignette": ("vignette", [{"strength": 0.6, "radius": 0.5, "softness": 0.4}, {"strength": 1.0, "radius": 0.3, "softness": 0.8}]),
    "ChromaticAberration": ("chromatic_aberration", [{"shift": 1.5}, {"shift": 4.5}]),
    "Grain": ("grain", [{"amount": 0.03, "size": 1.0, "noiseSource": "input"}, {"amount": 0.1, "size": 2.5, "noiseSource": "input"}]),
    "Blend": ("blend", [{"mode": m, "opacity": 0.7} for m in ["mix", "multiply", "screen", "overlay", "add", "soft_light"]]),
    "MaskBlend": ("mask_blend", [{"mask": m, "threshold": 0.5, "softness": 0.1} for m in MASKS]),
    "Palette": ("palette", [{**PAL, "levels": 4, "softness": 0.08, "chroma": 0.3, "strength": 1.0},
                            {**PAL, "levels": 7, "softness": 0.2, "chroma": 0.8, "strength": 0.6}]),
    "Gooch": ("gooch", [{"cool": 0.3, "warm": 0.7, "strength": 0.8}, {"cool": 0.9, "warm": 0.2, "strength": 0.5}]),
    "Posterise": ("posterise", [{"levels": 4, "softness": 0.05}, {"levels": 9, "softness": 0.2}]),
    "Dither": ("dither", [{"levels": 3, "strength": 1.0}, {"levels": 7, "strength": 0.6}]),
    "Pixelate": ("pixelate", [{"block": 4}, {"block": 11}]),
    "Hatching": ("hatching", [{"angle": 0.8, "period": 8.0, "strength": 0.8, "cross": 0.5}, {"angle": 2.3, "period": 5.0, "strength": 1.0, "cross": 1.0}]),
    "Halftone": ("halftone", [{"cell": 8.0, "angle": 0.4, "strength": 0.9}, {"cell": 12.0, "angle": 1.2, "strength": 0.6}]),
    "Xdog": ("xdog", [{"sigma": 1.0, "threshold": 0.01, "strength": 0.9}, {"sigma": 2.2, "threshold": 0.004, "strength": 0.6}]),
    "Kuwahara": ("kuwahara", [{"radius": 2}, {"radius": 5}]),
    "Watercolor": ("watercolor", [{"wetness": 2.5, "edge": 0.6, "paper": 0.5, "granulation": 0.5, "grain_scale": 5.0, "strength": 1.0},
                                  {"wetness": 5.0, "edge": 1.0, "paper": 1.0, "granulation": 1.0, "grain_scale": 10.3, "strength": 0.7}]),
    "Painterly": ("painterly", [{"length": 8.0, "smooth": 4.0, "texture": 0.5, "strength": 1.0}, {"length": 14.0, "smooth": 7.0, "texture": 1.0, "strength": 0.8}]),
    "Sketch": ("sketch", [{"strokes": 2, "jitter": 1.5, "threshold": 0.1, "wash": 0.5, "strength": 1.0},
                          {"strokes": 4, "jitter": 3.5, "threshold": 0.04, "wash": 0.0, "strength": 0.8}]),
}
BATCHES = {
    "B1": ["TonemapAces", "TonemapReinhard", "TonemapFilmic", "Exposure", "Curves", "Lut", "ColorBalance"],
    "B2": ["Fog", "Dof", "Blur", "Sharpen", "Vignette", "ChromaticAberration", "Grain"],
    "B3": ["Blend", "MaskBlend", "Palette", "Gooch", "Posterise", "Dither", "Pixelate"],
    "B4": ["Hatching", "Halftone", "Xdog", "Kuwahara", "Watercolor", "Painterly", "Sketch"],
}
STATIC_PORTS = {"Gooch": {"src": "beauty", "shading": "shading"}, "Fog": {"src": "beauty", "depth": "depth"}, "Dof": {"src": "beauty", "depth": "depth"},
                "Grain": {"src": "beauty", "noise": "noise"}, "Blend": {"a": "beauty", "b": "diffuse"},
                "Watercolor": {"src": "beauty", "depth": "depth", "normal": "normal"}, "Painterly": {"src": "beauty", "normal": "normal"},
                "Sketch": {"src": "beauty", "depth": "depth", "normal": "normal"}}


def ports(wf, p):
    if wf == "MaskBlend":
        m = MASK_AOV[p["mask"]]
        return {"a": "beauty", "b": "diffuse", **({m: m} if m else {})}
    return STATIC_PORTS.get(wf, {"src": "beauty"})


VIEWS = ["view00", "view01"]


def cases(names):
    for wf in names:
        tp, sets = C[wf]
        for i, p in enumerate(sets):
            yield wf, tp, i, p


def main_ref(npz_dir, refdir, batch):
    import torch
    sys.path.insert(0, "/share/Projekte/npvs/girecon/rpi")  # read-only import of the frozen pass library
    from rpi.passes import REGISTRY
    import rpi.passes_sg  # noqa: F401  registers watercolor, painterly, palette, sketch (additive)
    from rpi.dsl import Ctx
    names = BATCHES[batch] if batch in BATCHES else batch.split(",")
    os.makedirs(f"{refdir}/{batch}", exist_ok=True)
    for view in VIEWS:
        z = np.load(f"{npz_dir}/{view}.npz")
        aov = {k: z[k].astype(np.float32) for k in z.files}
        H, W = aov["beauty"].shape[:2]
        g = torch.Generator(device="cpu").manual_seed(1234)  # == rpi.passes._grain's cached noise
        np.save(f"{refdir}/noise_{H}x{W}.npy", torch.randn(1, 1, H, W, generator=g)[0, 0].numpy())
        ctx = Ctx({k: torch.from_numpy(v).permute(2, 0, 1)[None] for k, v in aov.items()})
        for wf, tp, i, p in cases(names):
            ins = {"a": ctx.aov["beauty"], "b": ctx.aov["diffuse"]} if tp in ("blend", "mask_blend") else {"src": ctx.aov["beauty"]}
            with torch.no_grad():
                ref = REGISTRY[tp].fn(ins, dict(p), ctx)[0].permute(1, 2, 0).numpy().astype(np.float32)
            np.save(f"{refdir}/{batch}/{wf}_{i}_{view}.npy", ref)
        print(batch, view, "refs done", flush=True)


def main_gpu(plug, npz_dir, refdir, out, batch):
    sys.path.insert(0, os.environ.get("V2R_DRIVER", os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "driver")))
    from client import call, add_pass, decode, to_input, Timer
    os.makedirs(out, exist_ok=True)
    names = BATCHES[batch] if batch in BATCHES else batch.split(",")
    R = {"batch": batch, "load": {}, "cases": []}
    print(call("init")["out"], flush=True)
    for name in names:
        with Timer() as t:
            r = add_pass(name, open(f"{plug}/{name}.ts").read(), open(f"{plug}/{name}.cs.slang").read())
        R["load"][name] = {"wall_ms": t.ms, **r["out"]}
        print(name, r["out"], round(t.ms), flush=True)
    for view in VIEWS:
        z = np.load(f"{npz_dir}/{view}.npz")
        aov = {k: z[k].astype(np.float32) for k in z.files}
        H, W = aov["beauty"].shape[:2]
        aov["noise"] = np.load(f"{refdir}/noise_{H}x{W}.npy")[..., None]
        call("setInputs", {k: to_input(v) for k, v in aov.items()})
        for wf, tp, i, p in cases(names):
            pr = ports(wf, p)
            ref = np.load(f"{refdir}/{batch}/{wf}_{i}_{view}.npy")
            ir = {"passes": [{"id": f"in_{port}", "type": "V2RInput", "params": {"key": key}} for port, key in pr.items()]
                            + [{"id": "P", "type": wf, "params": p}],
                  "edges": [f"in_{port}.dst -> P.{port}" for port in pr], "outputs": ["P.dst"]}
            r = call("run", ir, {"width": W, "height": H, "frames": 10, "warmup": 2, "readback": ["P.dst"], "withScene": False})["out"]
            if not r.get("ok"):
                print("FAIL", wf, p, str(r.get("errors"))[:3000], r.get("logs", [])[-8:], flush=True)
                R["cases"].append({"pass": wf, "rpi": tp, "params": p, "view": view, "ok": False, "errors": r.get("errors"), "logs": r.get("logs", [])[-20:]})
                continue
            y = decode(r["images"]["P.dst"])[..., :3]
            d = np.abs(y - ref)
            rng = max(float(ref.max() - ref.min()), 1e-6)
            rec = {"pass": wf, "rpi": tp, "params": p, "view": view, "ok": True, "max_abs": float(d.max()), "mean_abs": float(d.mean()),
                   "p99_abs": float(np.percentile(d, 99)), "n_px_gt_1e-3": int((d.max(-1) > 1e-3).sum()),
                   "argmax_yx": [int(v) for v in np.unravel_index(int(d.max(-1).argmax()), d.shape[:2])],
                   "max_rel": float((d / (np.abs(ref) + 1e-3)).max()),
                   "psnr_db": float(10 * np.log10(rng ** 2 / max(float((d ** 2).mean()), 1e-20))),
                   "firstFrameMs": r["firstFrameMs"], "msPerFrame": r["msPerFrame"], "gpu_ms": r["gpuPassMs"].get("P")}
            R["cases"].append(rec)
            if rec["max_abs"] > 1e-3:  # keep the evidence for out-of-target cases only
                np.save(f"{out}/{wf}_{i}_{view}_slang.npy", y)
            print(json.dumps(rec), flush=True)
    json.dump(R, open(f"{out}/parity_{batch}.json", "w"), indent=1)


if __name__ == "__main__":
    if sys.argv[1] == "ref":
        main_ref(*sys.argv[2:5])
    else:
        main_gpu(*sys.argv[2:7])
