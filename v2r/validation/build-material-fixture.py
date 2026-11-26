"""Export a synthetic floor and cube with distinct Blender material slots."""

import sys
from pathlib import Path

import bpy


def assign(name, color):
    material = bpy.data.materials.new(name)
    material.diffuse_color = (*color, 1)
    bpy.context.object.data.materials.append(material)


bpy.ops.object.select_all(action="SELECT")
bpy.ops.object.delete(use_global=False)
bpy.ops.mesh.primitive_plane_add(size=7)
assign("Floor", (0.72, 0.72, 0.72))
bpy.ops.mesh.primitive_cube_add(size=1, location=(0, 0, 0.52))
bpy.context.object.dimensions = (1, 1.35, 1.04)
bpy.ops.object.transform_apply(location=False, rotation=False, scale=True)
assign("Block", (0.26, 0.19, 0.10))
target = Path(sys.argv[sys.argv.index("--") + 1])
bpy.ops.export_scene.gltf(filepath=str(target), export_format="GLB")
