"""Export a synthetic floor and cube with distinct Blender material slots, plus a normal-mapped panel.

The panel's normal map makes the pinned glTF importer generate MikkTSpace tangents (packages/falcor/wasm/mikktspace.wasm),
so every gate capture needs the wasm modules a real imported scene needs (conductor 2026-11-29: imported-scene load).
"""

import math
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


def normal_mapped_panel():
    """A small floor panel whose material carries a non-flat tangent-space normal map (32x32, packed into the GLB)."""
    size = 32
    image = bpy.data.images.new("PanelNormal", size, size, alpha=False, float_buffer=False)
    image.colorspace_settings.name = "Non-Color"
    pixels = []
    for y in range(size):
        for x in range(size):
            nx = 0.35 * math.sin(2 * math.pi * x / 8)
            ny = 0.35 * math.cos(2 * math.pi * y / 8)
            nz = math.sqrt(max(0.0, 1 - nx * nx - ny * ny))
            pixels += [0.5 + 0.5 * nx, 0.5 + 0.5 * ny, 0.5 + 0.5 * nz, 1.0]
    image.pixels = pixels
    image.pack()
    bpy.ops.mesh.primitive_plane_add(size=0.9, location=(1.25, -1.25, 0.01))
    material = bpy.data.materials.new("Panel")
    material.use_nodes = True
    nodes, links = material.node_tree.nodes, material.node_tree.links
    shader = next((node for node in nodes if node.type == "BSDF_PRINCIPLED"), None) or nodes.new("ShaderNodeBsdfPrincipled")
    output = next((node for node in nodes if node.type == "OUTPUT_MATERIAL"), None) or nodes.new("ShaderNodeOutputMaterial")
    links.new(shader.outputs["BSDF"], output.inputs["Surface"])
    shader.inputs["Base Color"].default_value = (0.55, 0.6, 0.66, 1)
    texture = nodes.new("ShaderNodeTexImage")
    texture.image = image
    normal = nodes.new("ShaderNodeNormalMap")
    links.new(texture.outputs["Color"], normal.inputs["Color"])
    links.new(normal.outputs["Normal"], shader.inputs["Normal"])
    bpy.context.object.data.materials.append(material)


normal_mapped_panel()
target = Path(sys.argv[sys.argv.index("--") + 1])
bpy.ops.export_scene.gltf(filepath=str(target), export_format="GLB")
