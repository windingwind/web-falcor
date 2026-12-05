"""Check real-scene sensor readbacks, material isolation, thin-lens optics, and contact AO."""
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image

from v2rh.domains.recognisability import ao_artifacts, ao_clean


def inspect(directory):
    receipt = json.loads((directory / "scene-receipt.json").read_text())
    config, selected = receipt["config"], receipt.get("selected")
    size = config["size"]

    def channel(label, port, count=1, dtype="<f4"):
        return np.fromfile(directory / f"{label}-{port}.bin", dtype=dtype).reshape(size, size, count)

    def picture(name, array):
        if array.dtype != np.uint8:
            array = np.rint(np.clip(array, 0, 1) * 255).astype(np.uint8)
        Image.fromarray(np.squeeze(array)).save(directory / f"{name}.png")

    def preview(label):
        picture(label, channel(label, "Display.dst", 4, "u1")[..., :3])

    world = channel("base", "G.posW", 4)
    normals = channel("base", "G.normW", 4)[..., :3]
    geometry = world[..., 3] != 0
    ao = {}
    for port in ("Legacy", "Contact"):
        values = channel("base", f"{port}.ao", 4)[..., 0]
        ao[port] = ao_artifacts(values, normals, world, config["radius"])
        ao[port]["gate_pass"] = ao_clean(ao[port])
        picture(port, np.where(geometry, values, 0.52))
    preview("base")
    result = {"ao": ao}
    if "camera" in config:
        eye = np.asarray(config["camera"]["origin"])
        forward = np.asarray(config["camera"]["target"]) - eye
        forward = forward / np.linalg.norm(forward)
        delta = world[geometry, :3] - eye
        geometric_depth = delta @ forward
        geometric_distance = np.linalg.norm(delta, axis=-1)
        values = {}
        for port, expected in (("viewDepth", geometric_depth), ("rayDistance", geometric_distance)):
            actual = channel("base", f"Sensor.{port}")[..., 0]
            assert np.all(actual[~geometry] == -1), port
            values[port] = float(np.max(np.abs(actual[geometry] - expected)))
            assert values[port] < 1e-4, values
        result["depth"] = {"pixels": int(geometry.sum()), "max_error": values}
        instance = channel("base", "Sensor.instanceId", dtype="<u4")[..., 0]
        material = channel("base", "Sensor.materialId", dtype="<u4")[..., 0]
        assert np.array_equal(instance != 0, geometry) and np.array_equal(material != 0, geometry)
        depth_image = np.zeros(geometry.shape)
        depth_image[geometry] = 1 - geometric_depth / np.quantile(geometric_depth, 0.99)
        picture("depth", depth_image)
        picture("ids", np.where(instance > 0, 0.22 + ((37 * instance) % 83) / 110, 0))

    if selected is not None:
        selected_mask = material == selected + 1
        base = channel("base", "G.diffuseOpacity", 4)
        edited = channel("material", "G.diffuseOpacity", 4)
        changed = np.any(base != edited, axis=-1)
        assert not np.any(changed & ~selected_mask)
        assert np.count_nonzero(changed) > 100
        result["material"] = {"name": receipt["materials"][selected]["name"], "pixels_changed": int(changed.sum())}
        for label, data in (("before", base), ("after", edited)):
            diffuse = np.clip(data[..., :3], 0, 1)
            srgb = np.where(diffuse < 0.0031308, 12.92 * diffuse, 1.055 * diffuse ** (1 / 2.4) - 0.055)
            picture(f"material-{label}-albedo", srgb)
        preview("material")

    if lens := config.get("lens"):
        preview("pinhole")
        assert np.all(channel("pinhole", "Focus.cocField", 2)[..., 0] == 0)
        scale = lens["aperture"] * size / (2 * np.tan(np.deg2rad(config["camera"]["fov"]) / 2))
        optics = {}
        for label in ("near", "far"):
            values = channel(label, "Focus.cocField", 2)[geometry, 0]
            expected = scale * (1 / lens[label] - 1 / geometric_depth)
            error = float(np.max(np.abs(values - expected)))
            assert error < 0.002, (label, error)
            optics[label] = {"max_error_px": error, "max_coc_px": float(np.abs(values).max())}
            preview(label)
        assert (directory / "near-Display.dst.bin").read_bytes() != (directory / "far-Display.dst.bin").read_bytes()
        motion = channel("sliding", "G.mvec", 2)
        optics["horizontal_motion_px"] = float(np.median(motion[..., 0][np.abs(motion[..., 0]) > 0.02]) * size)
        assert abs(optics["horizontal_motion_px"] + 0.06 * size) < 0.01, optics
        assert (directory / "cut-G.mvec.bin").read_bytes() == bytes(size * size * 8)
        result["optics"] = optics

    if config.get("area"):
        preview("unlit")
        preview("panel")

    (directory / "scene-reference.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result))


if __name__ == "__main__":
    inspect(Path(sys.argv[1]))
