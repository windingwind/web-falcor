"""Independent Blender/Mantaflow comparison for the bounded plume and burner bench.

Run with Blender in background, for example:
    blender -b -t 4 --factory-startup --python smoke-fire-mantaflow.py -- OUT smoke wind
Modes are smoke/fire. Variants are control/wind/cutoff, as applicable.
"""

import json
import sys
from pathlib import Path

import bpy
from mathutils import Vector


output_arg, kind, variant = sys.argv[sys.argv.index("--") + 1:]
if (kind, variant) not in {
    ("smoke", "control"), ("smoke", "wind"), ("fire", "control"), ("fire", "cutoff"),
}:
    raise ValueError("Use smoke (control/wind) or fire (control/cutoff).")
output = Path(output_arg).resolve()
output.mkdir(parents=True, exist_ok=True)
last_frame = 68 if kind == "smoke" else 67
# Web-Falcor uses Y up. Blender uses Z up, so (x, y, z) becomes (x, -z, y).
domain_size = (1.4, 1.0, 1.6)
domain_base = (-0.7, -0.5, 0.0)
source_pos = (0.0, 0.0, 0.18)
source_radius = 0.085

bpy.ops.wm.read_factory_settings(use_empty=True)
scene = bpy.context.scene
scene.frame_start = 1  # frame 1 corresponds to solver state 0
scene.frame_end = last_frame + 1
scene.render.fps = 60


def cube(name, center, dimensions):
    bpy.ops.mesh.primitive_cube_add(size=1.0, location=center)
    obj = bpy.context.object
    obj.name = name
    obj.dimensions = dimensions
    bpy.ops.object.transform_apply(location=False, rotation=False, scale=True)
    return obj


def surface_material(name, rgb, metal=0.0):
    material = bpy.data.materials.new(name)
    material.use_nodes = True
    surface = material.node_tree.nodes.get("Principled BSDF")
    surface.inputs["Base Color"].default_value = (*rgb, 1)
    surface.inputs["Metallic"].default_value = metal
    surface.inputs["Roughness"].default_value = 0.38
    return material


def point_at(obj, point):
    obj.rotation_euler = (Vector(point) - obj.location).to_track_quat("-Z", "Y").to_euler()


if variant == "wind":
    bpy.ops.object.effector_add(type="WIND", location=(-1.2, 0, 0.3))
    wind = bpy.context.object
    wind.rotation_euler = Vector((1, 0, 0)).to_track_quat("Z", "Y").to_euler()
    wind.field.strength = 0.0
    wind.field.keyframe_insert(data_path="strength", frame=18)
    wind.field.strength = 16.0
    wind.field.keyframe_insert(data_path="strength", frame=19)


domain_center = tuple(a + b * 0.5 for a, b in zip(domain_base, domain_size))
domain = cube("Closed gas domain", domain_center, domain_size)
modifier = domain.modifiers.new("Mantaflow", "FLUID")
modifier.fluid_type = "DOMAIN"
gas = modifier.domain_settings
gas.domain_type = "GAS"
gas.resolution_max = 38
gas.cache_type = "MODULAR"
gas.cache_directory = str(output / "mantaflow")
gas.cache_data_format = "OPENVDB"
gas.cache_frame_start = 1
gas.cache_frame_end = scene.frame_end
gas.use_adaptive_domain = False
gas.use_noise = False
gas.vorticity = 0.05
if kind == "fire":
    gas.burning_rate = 6.0
    gas.flame_smoke = 0.45

bpy.ops.mesh.primitive_ico_sphere_add(subdivisions=2, radius=source_radius, location=source_pos)
emitter = bpy.context.object
emitter.name = "Smoke source" if kind == "smoke" else "Burner"
emitter.hide_render = True
modifier = emitter.modifiers.new("Inflow", "FLUID")
modifier.fluid_type = "FLOW"
source = modifier.flow_settings
source.flow_type = "SMOKE" if kind == "smoke" else "BOTH"
source.flow_behavior = "INFLOW"
source.surface_distance = 0.8
source.density = 1.0
source.temperature = 1.0
source.fuel_amount = 1.0
source.use_initial_velocity = True
source.velocity_coord = (0, 0, 0.52)
if variant == "cutoff":
    source.use_inflow = True
    source.keyframe_insert(data_path="use_inflow", frame=30)
    source.use_inflow = False
    source.keyframe_insert(data_path="use_inflow", frame=31)


volume = bpy.data.materials.new("Gas scatter and flame")
volume.use_nodes = True
nodes = volume.node_tree.nodes
nodes.clear()
material_out = nodes.new("ShaderNodeOutputMaterial")
scatter = nodes.new("ShaderNodeVolumePrincipled")
scatter.inputs["Color"].default_value = (0.64, 0.65, 0.66, 1)
scatter.inputs["Density"].default_value = 3
scatter.inputs["Blackbody Intensity"].default_value = 0.8 if kind == "fire" else 0
volume.node_tree.links.new(scatter.outputs["Volume"], material_out.inputs["Volume"])
domain.data.materials.append(volume)

deck = cube("Deck", (0, 0, -0.055), (3.5, 3, 0.1))
deck.data.materials.append(surface_material("Slate", (0.13, 0.16, 0.2)))
holder = cube("Emitter housing", (0, 0, 0.031), (0.27, 0.27, 0.062))
holder.data.materials.append(surface_material("Warm metal", (0.42, 0.23, 0.085), 0.45))

bpy.ops.object.camera_add(location=(1.55, -2.85, 1.03))
scene.camera = bpy.context.object
point_at(scene.camera, (0, 0, 0.55))
scene.camera.data.lens = 38

bpy.ops.object.light_add(type="POINT", location=(-0.85, -1.1, 1.8))
light = bpy.context.object
light.data.energy = 450
light.data.color = (1.0, 0.87, 0.72)
scene.world = bpy.data.worlds.new("Bench ambient")
scene.world.use_nodes = True
scene.world.node_tree.nodes["Background"].inputs["Color"].default_value = (0.15, 0.19, 0.27, 1)
scene.world.node_tree.nodes["Background"].inputs["Strength"].default_value = 0.4
scene.render.engine = "CYCLES"
scene.cycles.device = "CPU"
scene.cycles.samples = 16
scene.render.resolution_x = 512
scene.render.resolution_y = 512
scene.render.resolution_percentage = 100

scene.frame_set(1)
bpy.context.view_layer.objects.active = domain
bpy.ops.wm.save_as_mainfile(filepath=str(output / "bench.blend"))
bpy.ops.fluid.bake_data()
scene.frame_set(last_frame + 1)
bpy.context.view_layer.update()
evaluated = domain.evaluated_get(bpy.context.evaluated_depsgraph_get()).modifiers["Mantaflow"].domain_settings
width, depth, height = evaluated.domain_resolution
density = list(evaluated.density_grid)
release = list(evaluated.flame_grid) if kind == "fire" else []
assert density and len(density) == width * depth * height, "Blender did not publish a full smoke grid."
mass = sum(density)
assert mass > 0.0, "Blender did not produce smoke."
x_moment = sum(value * (domain_base[0] + (i % width + 0.5) * domain_size[0] / width)
               for i, value in enumerate(density))
z_moment = sum(value * (domain_base[2] + (i // (width * depth) + 0.5) * domain_size[2] / height)
               for i, value in enumerate(density))
cell_volume = domain_size[0] * domain_size[1] * domain_size[2] / len(density)
(output / "metrics.json").write_text(json.dumps({
    "blenderVersion": bpy.app.version_string, "kind": kind, "variant": variant, "physicsStep": last_frame,
    "smokeCenterXMetres": x_moment / mass, "smokeCenterYMetres": z_moment / mass,
    "integratedSmoke": mass * cell_volume, "integratedFlame": sum(release) * cell_volume,
}, indent=2) + "\n")
scene.render.filepath = str(output / "frame.png")
bpy.ops.render.render(write_still=True)
