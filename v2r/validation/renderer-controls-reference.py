"""Check captured controls against analytic geometry and an independent area-light integral."""

import json
import math
import sys
from pathlib import Path

import numpy as np
from PIL import Image

SIZE = 128
EYE = np.array([2.25, 3.25, 3.7])
FORWARD = -EYE / np.linalg.norm(EYE)
BLOCK_MIN = np.array([-0.5, 0, -0.675])
BLOCK_MAX = np.array([0.5, 1.04, 0.675])


def channel(root, label, name, channels=1, dtype="<f4"):
    shape = (SIZE, SIZE) if channels == 1 else (SIZE, SIZE, channels)
    return np.fromfile(root / f"{label}-{name}.bin", dtype=dtype).reshape(shape)


def rectangle_irradiance(position, width, height):
    # Independent midpoint quadrature over the emitter projected solid angle.
    # Integrate the occluder analytically as a ray/box segment intersection.
    samples = (np.arange(96) + 0.5) / 96 - 0.5
    u, v = np.meshgrid(samples, samples)
    points = np.stack((0.4 + u * width, np.full_like(u, 2.0), 0.25 + v * height), axis=-1)
    origin = position + np.array([0, 1e-4, 0])
    segment = points - origin
    with np.errstate(divide="ignore", invalid="ignore"):
        lo, hi = (BLOCK_MIN - origin) / segment, (BLOCK_MAX - origin) / segment
    enter = np.minimum(lo, hi).max(axis=-1)
    leave = np.maximum(lo, hi).min(axis=-1)
    visible = (leave < np.maximum(enter, 0)) | (enter >= 1)
    delta = points - position
    distance2 = np.sum(delta * delta, axis=-1)
    integrand = visible * delta[..., 1] ** 2 / distance2 ** 2
    return float(integrand.mean()) * width * height * 4 / math.pi


def picture(path, values):
    pixels = np.rint(np.clip(values, 0, 1) * 255).astype(np.uint8)
    Image.fromarray(pixels).resize((384, 384)).save(path)


def check(root):
    metadata = json.loads((root / "controls.json").read_text())
    floor_id = metadata["selected"] + 1
    start = channel(root, "wide-panel", "Sensor.materialId", dtype="<u4")
    instances = channel(root, "wide-panel", "Sensor.instanceId", dtype="<u4")
    world = channel(root, "wide-panel", "G.posW", 4)
    hit = world[..., 3] != 0
    depth = channel(root, "wide-panel", "Sensor.viewDepth")
    ray = channel(root, "wide-panel", "Sensor.rayDistance")
    assert np.array_equal(hit, instances != 0) and np.array_equal(hit, start != 0)
    assert np.all(depth[~hit] == -1) and np.all(ray[~hit] == -1)
    delta = world[hit, :3] - EYE
    depth_error = float(np.max(np.abs(depth[hit] - delta @ FORWARD)))
    ray_error = float(np.max(np.abs(ray[hit] - np.linalg.norm(delta, axis=-1))))
    assert depth_error < 1e-5 and ray_error < 1e-5
    floor = start == floor_id
    assert np.all(np.abs(world[floor, 1]) < 1e-4)
    assert floor.sum() > 500 and (~floor & hit).sum() > 100

    base_albedo = channel(root, "wide-panel", "G.diffuseOpacity", 4)[..., :3]
    edited_albedo = channel(root, "material-change", "G.diffuseOpacity", 4)[..., :3]
    assert np.array_equal(base_albedo[hit & ~floor], edited_albedo[hit & ~floor])
    assert np.mean(np.abs(edited_albedo[floor] - base_albedo[floor])) > 0.20
    assert np.array_equal(start, channel(root, "material-change", "Sensor.materialId", dtype="<u4"))
    picture(root / "material-before.png", base_albedo)
    picture(root / "material-after.png", edited_albedo)
    picture(root / "sensor-depth.png", np.where(hit, 1 - depth / 9, 0))
    picture(root / "sensor-id.png", (instances % 3) * 0.4)

    area_errors = {}
    for label, dims in (("small-panel", (0.12, 0.12)), ("wide-panel", (1.8, 1.2))):
        diffuse = channel(root, label, "Light.diffuse", 4)[..., :3]
        candidates = np.argwhere(floor)
        indices = np.linspace(0, len(candidates) - 1, 101, dtype=int)
        expected = []
        actual = []
        for i in indices:
            y, x = candidates[i]
            expected.append(rectangle_irradiance(world[y, x, :3], *dims))
            actual.append(float(diffuse[y, x, 0] / base_albedo[y, x, 0]))
        scale = max(expected)
        error = float(np.mean(np.abs(np.array(actual) - expected)) / scale)
        assert error < 0.07, (label, error)
        area_errors[label] = error
        measured = np.full(hit.shape, 0.32)
        measured[floor] = diffuse[floor, 0] / base_albedo[floor, 0] / scale
        reference = np.full(hit.shape, 0.32)
        for y, x in candidates:
            reference[y, x] = rectangle_irradiance(world[y, x, :3], *dims) / scale
        picture(root / f"{label}.png", np.sqrt(measured.clip(0, 1)))
        picture(root / f"{label}-reference.png", np.sqrt(reference.clip(0, 1)))

    block = hit & ~floor
    shifted = channel(root, "camera-shift", "Sensor.materialId", dtype="<u4")
    shift_px = float(np.nonzero((shifted != 0) & (shifted != floor_id))[1].mean() - np.nonzero(block)[1].mean())
    assert abs(shift_px - 16) < 0.25
    clipped = channel(root, "camera-clipped", "Sensor.instanceId", dtype="<u4")
    assert not clipped.any()
    shifted_visibility = channel(root, "camera-shift", "Sensor.viewDepth")
    picture(root / "camera-center.png", np.where(hit, 1 - depth / 9, 0))
    picture(root / "camera-shift.png", np.where(shifted != 0, 1 - shifted_visibility / 9, 0))
    picture(root / "camera-clip.png", (clipped > 0).astype(np.float32))
    result = {
        "validated_pixels": int(hit.sum()), "view_depth_max_error": depth_error,
        "ray_distance_max_error": ray_error, "camera_shift_pixels": shift_px,
        "material_edit_pixels": int(floor.sum()), "area_normalized_mean_error": area_errors,
    }
    (root / "controls-reference.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result))


if __name__ == "__main__":
    check(Path(sys.argv[1]))
