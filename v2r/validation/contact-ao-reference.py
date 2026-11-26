"""Build the ContactAO fixtures and compare capture pixels against Blender's triangle BVH."""

import json
import math
import sys
from pathlib import Path

import bpy
import numpy as np
from mathutils import Vector
from mathutils.bvhtree import BVHTree

WIDTH = 128
RADIUS = 0.6
REFERENCE_SAMPLES = 256

# Blender coordinates. GLB export maps (x, y, z) to (x, z, -y).
BLOCKERS = {
    "slab": [((0.0, 0.0, 0.52), (1.0, 1.35, 1.04))],
    "corner": [((0.48, 0.1, 0.52), (0.14, 1.8, 1.04)), ((-0.34, 0.86, 0.52), (1.65, 0.14, 1.04))],
}


def make_scene(blockers):
    bpy.ops.object.select_all(action="SELECT")
    bpy.ops.object.delete(use_global=False)
    bpy.ops.mesh.primitive_plane_add(size=7)
    for center, dimensions in blockers:
        bpy.ops.mesh.primitive_cube_add(size=1, location=center)
        bpy.context.object.dimensions = dimensions
        bpy.ops.object.transform_apply(location=False, rotation=False, scale=True)


def build(directory):
    directory.mkdir(parents=True, exist_ok=True)
    for name, blockers in BLOCKERS.items():
        make_scene(blockers)
        bpy.ops.export_scene.gltf(filepath=str(directory / f"{name}.glb"), export_format="GLB")


def reference_directions():
    # Use a stratified disk with independent azimuth and radial strata.
    angles = 2 * math.pi * (np.arange(16) + 0.5) / 16
    areas = (np.arange(REFERENCE_SAMPLES // 16) + 0.5) / (REFERENCE_SAMPLES // 16)
    return [
        Vector((math.sqrt(area) * math.cos(angle), math.sqrt(area) * math.sin(angle), math.sqrt(1 - area)))
        for angle in angles for area in areas
    ]


def floor_reference(world, bvh, floor):
    reference = np.ones(world.shape[:2], dtype=np.float32)
    directions = reference_directions()
    for row, column in zip(*np.nonzero(floor)):
        x, _, z, _ = world[row, column]
        origin = Vector((float(x), -float(z), 1e-4))
        distances = (bvh.ray_cast(origin, ray, RADIUS)[3] for ray in directions)
        occlusion = sum((1 - distance / RADIUS) ** 2 for distance in distances if distance is not None)
        reference[row, column] = 1 - occlusion / len(directions)
    return reference


def read(directory, scene, channel):
    return np.fromfile(directory / f"{scene}-{channel}.f32", dtype="<f4").reshape(WIDTH, WIDTH, 4)


def write_gray(path, image):
    encoded = np.rint(np.clip(image, 0, 1) * 255).astype(np.uint8)
    path.write_bytes(f"P5\n{WIDTH} {WIDTH}\n255\n".encode() + encoded.tobytes())


def compare(directory):
    results = {}
    for scene, blockers in BLOCKERS.items():
        make_scene(blockers)
        bpy.ops.object.select_all(action="SELECT")
        bpy.ops.object.join()
        mesh = bpy.context.object
        depsgraph = bpy.context.evaluated_depsgraph_get()
        # Build a world-space BVH even when Blender chooses a translated active object on join.
        evaluated = mesh.evaluated_get(depsgraph)
        vertices = [evaluated.matrix_world @ v.co for v in evaluated.data.vertices]
        bvh = BVHTree.FromPolygons(vertices, [p.vertices[:] for p in evaluated.data.polygons])
        world = read(directory, scene, "G.posW")
        floor = (world[..., 3] > 0) & (np.abs(world[..., 1]) < 1e-4)
        ref = floor_reference(world, bvh, floor)
        legacy = read(directory, scene, "Legacy.ao")[..., 0]
        contact = read(directory, scene, "Contact.ao")[..., 0]
        open_floor = floor & (ref == 1)
        near = floor & (ref < 0.9)
        if min(int(open_floor.sum()), int(near.sum())) < 50:
            raise ValueError(f"{scene}: fixture does not cover both open and contact regions")
        false_dark = float((contact[open_floor] < 0.95).mean())
        near_error = float(np.abs(contact[near] - ref[near]).mean())
        results[scene] = {
            "open_pixels": int(open_floor.sum()), "contact_pixels": int(near.sum()),
            "legacy_open_dark_fraction": float((legacy[open_floor] < 0.95).mean()),
            "contact_open_dark_fraction": false_dark, "contact_mean_error": near_error,
        }
        if false_dark > 0.005 or near_error > 0.055:
            raise ValueError(f"{scene}: contact AO exceeds the open-floor or Blender reference tolerance")
        for key, values in (("legacy", legacy), ("contact", contact), ("reference", ref)):
            write_gray(directory / f"{scene}-{key}.pgm", np.where(floor, values, 0.72))
    (directory / "reference.json").write_text(json.dumps(results, indent=2) + "\n")


if __name__ == "__main__":
    command, output = sys.argv[sys.argv.index("--") + 1 :]
    {"build": build, "compare": compare}[command](Path(output))
