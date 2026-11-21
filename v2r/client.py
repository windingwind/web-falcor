"""Python client for the unified V2R web-falcor driver (research/driver/driver.mjs, INT 2026-11-13).
Agent-loop API: submit graph IR (+ pass code), get images, G-buffers, intermediate buffers, compile logs and GPU time back.
Sequence API (from driver_temporal): seq_begin / seq_step / seq_end keep one graph alive across frames (temporal history).
API endpoint: $V2R_API, default http://127.0.0.1:8765."""
import base64, json, os, time, urllib.request
import numpy as np

API = os.environ.get("V2R_API", "http://127.0.0.1:8765")


def post(path, obj, timeout=900):
    req = urllib.request.Request(API + path, data=json.dumps(obj).encode(), headers={"content-type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())


def call(fn, *args):
    return post("/call", {"fn": fn, "args": list(args)})


def add_pass(name, ts, slang):
    return post("/pass", {"name": name, "ts": ts, "slang": slang})


_FMT = {"rgba32float": (np.float32, 4), "rgba16float": (np.float16, 4), "rgba8unorm": (np.uint8, 4), "rgba8unorm-srgb": (np.uint8, 4),
        "bgra8unorm": (np.uint8, 4), "r32float": (np.float32, 1), "rg32float": (np.float32, 2), "r16float": (np.float16, 1),
        "r32uint": (np.uint32, 1), "rg32uint": (np.uint32, 2), "rgba32uint": (np.uint32, 4), "r8unorm": (np.uint8, 1),
        "rg16float": (np.float16, 2), "rgb10a2unorm": (np.uint32, 1)}


def decode(img):
    """-> (H, W, C) numpy; 8-bit formats scaled to [0,1]."""
    dt, c = _FMT[img["format"]]
    raw = np.frombuffer(base64.b64decode(img["b64"]), dtype=np.uint8)
    w, h = img["w"], img["h"]
    rowb = len(raw) // h  # readback rows may be padded to 256 B
    a = raw.reshape(h, rowb)[:, : w * c * np.dtype(dt).itemsize].copy().view(dt).reshape(h, w, c)
    if dt == np.uint8:
        a = a.astype(np.float32) / 255.0
    return a.astype(np.float32) if dt == np.float16 else a


def to_input(arr):
    """(H,W,C) float -> V2RInput payload (RGBA32F)."""
    h, w = arr.shape[:2]
    a = np.zeros((h, w, 4), np.float32)
    a[..., : arr.shape[2]] = arr
    if arr.shape[2] == 1:
        a[..., 1:3] = arr
    a[..., 3] = 1
    return {"w": w, "h": h, "b64": base64.b64encode(a.tobytes()).decode()}


def srgb(x):
    x = np.clip(x, 0, 1)
    return np.where(x <= 0.0031308, 12.92 * x, 1.055 * np.power(np.maximum(x, 1e-8), 1 / 2.4) - 0.055)


def save_png(path, rgb, already_srgb=False):
    from PIL import Image
    x = rgb[..., :3]
    x = x if already_srgb else srgb(x)
    Image.fromarray((np.clip(x, 0, 1) * 255 + 0.5).astype(np.uint8)).save(path)


class Timer:
    def __enter__(self):
        self.t = time.perf_counter(); return self

    def __exit__(self, *a):
        self.ms = (time.perf_counter() - self.t) * 1000


def reload_page():
    """Fresh browser page (new device, empty slang-wasm heap). Call init (and re-load plugins/inputs) afterwards."""
    return post("/reload", {})


def catalog(types=None):
    """Registered pass types with default params and reflect() fields (see app.ts catalog())."""
    return call("catalog", *([types] if types else []))["out"]


def seq_begin(ir, width, height, fps=24.0, with_scene=True):
    return call("beginSeq", ir, {"width": width, "height": height, "fps": fps, "withScene": with_scene})["out"]


def seq_step(readback, camera=None, bind=None, cut=False, state=None, aspect=None, time=None, frame_index=None,
             presentation_time=None, shake=None, shutter=None, deformation=None):
    """One sequence frame. Stack/3.1 hooks (all optional; see app.ts SeqFrame): frame_index sets passes' frameIndex,
    shake (CameraShakeOptions as a dict, events in presentation seconds at presentation_time) shakes the camera,
    shutter (ItemShutterRequest as a dict) renders and accumulates shutter sub-samples. Stack/4: deformation
    (ItemDeformation as a dict, see deformation-hook.ts) folds the scene at this frame's time and previous time."""
    f = {"readback": list(readback), "cut": bool(cut)}
    if camera is not None:
        f["camera"] = camera
    if aspect is not None:
        f["aspect"] = aspect
    if bind:
        f["bind"] = bind
    if state:
        f["state"] = list(state)
    optional = {"time": time, "frameIndex": frame_index, "presentationTime": presentation_time, "shake": shake, "shutter": shutter,
                "deformation": deformation}
    f.update({key: value for key, value in optional.items() if value is not None})
    r = call("stepSeq", f)["out"]
    if r.get("ok"):
        r["arrays"] = {k: (decode(v) if v else None) for k, v in r["images"].items()}
    return r


def seq_end():
    return call("endSeq")["out"]
