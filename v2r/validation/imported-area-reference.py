"""Compare an imported scene's panel-light contribution against Blender geometry and CPU integration."""

import json
import math
import struct
import sys
from pathlib import Path

import bpy
import numpy as np
from mathutils import Vector


def blender_vector(v):
    return Vector((float(v[0]), -float(v[2]), float(v[1])))


def emitter_samples(spec):
    normal = np.asarray(spec["normal"], float)
    normal /= np.linalg.norm(normal)
    tangent = np.cross(spec["up"], normal)
    tangent /= np.linalg.norm(tangent)
    up = np.cross(normal, tangent)
    width, height = spec["size"]
    cells = (np.arange(40) + 0.5) / 40 - 0.5
    a, b = np.meshgrid(width * cells, height * cells)
    return np.asarray(spec["position"]) + a.reshape(-1, 1) * tangent + b.reshape(-1, 1) * up, normal


def irradiance(scene, depsgraph, position, surface, face, points, normal, area, non_opaque):
    rays = points - position
    lengths = np.linalg.norm(rays, axis=-1)
    directions = rays / lengths[:, None]
    integrand = np.maximum(directions @ surface, 0) * np.maximum(-directions @ normal, 0) / lengths**2
    if not np.any(integrand > 0):
        return 0.0, 0.0, False
    origin = blender_vector(position + face * 1e-4)
    ambiguous = False
    for i in np.flatnonzero(integrand > 0):
        blocked, _, _, polygon, obj, _ = scene.ray_cast(
            depsgraph, origin, blender_vector(directions[i]), distance=float(lengths[i] - 2e-4)
        )
        if blocked:
            integrand[i] = 0
            if obj and obj.type == "MESH" and polygon >= 0 and polygon < len(obj.data.polygons):
                slot = obj.data.polygons[polygon].material_index
                if slot < len(obj.data.materials):
                    material = obj.data.materials[slot]
                    ambiguous |= bool(material and material.name in non_opaque)
    unoccluded = np.maximum(directions @ surface, 0) * np.maximum(-directions @ normal, 0) / lengths**2
    return float(integrand.mean() * area / math.pi), float(unoccluded.mean() * area / math.pi), ambiguous


def compare(directory, scene_file):
    config = json.loads((directory / "scene-receipt.json").read_text())["config"]
    size = config["size"]
    spec = config["area"]
    with scene_file.open("rb") as asset:
        length, _ = struct.unpack_from("<II", asset.read(20), 12)
        gltf = json.loads(asset.read(length))
    non_opaque = {m["name"] for m in gltf["materials"] if m.get("alphaMode", "OPAQUE") != "OPAQUE"}
    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.ops.import_scene.gltf(filepath=str(scene_file))
    scene = bpy.context.scene
    depsgraph = bpy.context.evaluated_depsgraph_get()

    def channel(label, port):
        return np.fromfile(directory / f"{label}-{port}.bin", dtype="<f4").reshape(size, size, 4)

    world = channel("panel", "G.posW")
    shading = channel("panel", "G.normW")[..., :3]
    faces = channel("panel", "G.faceNormalW")[..., :3]
    albedo = channel("panel", "G.diffuseOpacity")[..., 0]
    effect = (channel("panel", "Light.diffuse") - channel("unlit", "Light.diffuse"))[..., 0]
    candidates = np.argwhere((world[..., 3] > 0) & (albedo > 0.06) & (shading[..., 1] > 0.75) &
                             (np.linalg.norm(world[..., :3] - spec["position"], axis=-1) < 2.5))
    assert len(candidates) > 100, "Need visible upward-facing receiving surfaces"
    samples = candidates[np.linspace(0, len(candidates) - 1, 128, dtype=int)]
    points, normal = emitter_samples(spec)
    expected, actual, clear = [], [], []
    skipped = 0
    for y, x in samples:
        visible, unoccluded, ambiguous = irradiance(scene, depsgraph, world[y, x, :3], shading[y, x], faces[y, x],
                                                   points, normal, math.prod(spec["size"]), non_opaque)
        if ambiguous:
            skipped += 1
            continue
        expected.append(visible)
        clear.append(unoccluded)
        actual.append(float(effect[y, x] / (albedo[y, x] * spec["radiance"][0])))
    scale = max(expected)
    assert scale > 0
    errors = np.abs(np.asarray(actual) - expected) / scale
    visibility = np.asarray(expected) / np.maximum(clear, 1e-12)
    penumbra = (visibility > 0.05) & (visibility < 0.95)
    result = {
        "samples": int(len(expected)),
        "excluded_non_opaque": skipped,
        "mean_error": float(errors.mean()),
        "partial_shadow_samples": int(penumbra.sum()),
        "penumbra_p95_error": float(np.quantile(errors[penumbra], 0.95)) if np.any(penumbra) else None,
        "penumbra_max_error": float(errors[penumbra].max()) if np.any(penumbra) else None,
    }
    (directory / "area-reference.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result))


if __name__ == "__main__":
    reference, asset = sys.argv[sys.argv.index("--") + 1 :]
    compare(Path(reference), Path(asset))
