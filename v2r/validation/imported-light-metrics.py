"""Measure imported scene lighting against the path-tracing samples and write report images."""
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image


def compare(root):
    receipt = json.loads((root / "scene.json").read_text())
    width, height = (receipt["size"][key] for key in ("width", "height"))

    def read(label, port):
        return np.fromfile(root / f"{label}-{port}.bin", dtype="<f4").reshape(height, width, 4)[..., :3]

    def blocks(image):
        return image.reshape(height // 8, 8, width // 8, 8, 3).mean(axis=(1, 3))

    def save_preview(label, values):
        values = np.maximum(values, 0)
        value = 1 - np.exp(-values * 0.35)
        rgb = np.rint(np.clip(value, 0, 1) ** (1 / 2.2) * 255).astype(np.uint8)
        Image.fromarray(rgb).save(root / f"{label}.png")

    result = {}
    for label in receipt["config"]["lightTypes"]:
        fast = read(label, "Light.color") - read("all-off", "Light.color")
        path = read(label, "Average.output") - read("all-off", "Average.output")
        assert np.isfinite(fast).all() and np.isfinite(path).all(), label
        reference = float(path.sum())
        assert abs(reference) > 1e-4, label
        spatial_error = np.abs(blocks(fast) - blocks(path)).sum() / np.abs(blocks(path)).sum()
        energy_error = abs(float(fast.sum()) - reference) / abs(reference)
        result[label] = {"energy_error": energy_error, "block_l1": float(spatial_error)}
        save_preview(f"{label}-path", path)
        save_preview(f"{label}-deferred", fast)
    for label in ("imported", "one-off", "point-moved"):
        file = root / f"{label}-Display.dst.bin"
        if file.exists():
            rgb = np.fromfile(file, dtype="u1").reshape(height, width, 4)[..., :3]
            Image.fromarray(rgb).save(root / f"{label}.png")
    (root / "reference-metrics.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result))


if __name__ == "__main__":
    compare(Path(sys.argv[1]))
