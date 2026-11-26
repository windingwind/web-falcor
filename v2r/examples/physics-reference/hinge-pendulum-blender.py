"""Blender Bullet reference for a sphere pendulum with a massless rod and a hinge."""

import json
import math
import sys
from pathlib import Path

import bpy
from mathutils import Vector


output = Path(sys.argv[sys.argv.index("--") + 1]).resolve()
output.mkdir(parents=True, exist_ok=True)
bpy.ops.wm.read_factory_settings(use_empty=True)
scene = bpy.context.scene
scene.frame_start, scene.frame_end = 1, 125
scene.render.fps = 60
length, radius, angle, pivot_z = 0.65, 0.065, 0.15, 2.0
pivot = Vector((0.0, 0.0, pivot_z))
initial = Vector((length * math.sin(angle), 0.0, pivot_z - length * math.cos(angle)))


def material(name, color):
    mat = bpy.data.materials.new(name)
    mat.diffuse_color = (*color, 1)
    return mat


def sphere(name, center, size, active):
    bpy.ops.mesh.primitive_uv_sphere_add(segments=24, ring_count=16, radius=size, location=center)
    obj = bpy.context.object
    obj.name = name
    bpy.ops.rigidbody.object_add(type="ACTIVE" if active else "PASSIVE")
    rigid = obj.rigid_body
    rigid.mass = 1.0
    rigid.collision_shape = "SPHERE"
    rigid.linear_damping = 0.0
    rigid.angular_damping = 0.0
    rigid.use_deactivation = False
    return obj


fixed = sphere("Fixed pivot", pivot, 0.026, False)
fixed.data.materials.append(material("Pivot brass", (0.49, 0.31, 0.1)))
bob = sphere("Swinging bob", initial, radius, True)
bob.data.materials.append(material("Bob red", (0.7, 0.15, 0.045)))
bpy.ops.object.empty_add(type="PLAIN_AXES", location=pivot)
hinge = bpy.context.object
hinge.rotation_euler = Vector((0, -1, 0)).to_track_quat("Z", "Y").to_euler()
bpy.ops.rigidbody.constraint_add(type="HINGE")
hinge.rigid_body_constraint.object1 = fixed
hinge.rigid_body_constraint.object2 = bob
hinge.rigid_body_constraint.disable_collisions = True
scene.rigidbody_world.substeps_per_frame = 6
scene.rigidbody_world.solver_iterations = 10

bpy.ops.mesh.primitive_cylinder_add(vertices=16, radius=0.009, depth=length, location=(initial + pivot) * 0.5)
rod = bpy.context.object
rod.rotation_euler = (pivot - initial).to_track_quat("Z", "Y").to_euler()
bpy.context.view_layer.update()
rod.parent = bob
rod.matrix_parent_inverse = bob.matrix_world.inverted()
rod.data.materials.append(material("Rod brass", (0.44, 0.29, 0.09)))
bpy.ops.mesh.primitive_cube_add(size=1.0, location=(0, 0, -0.042))
deck = bpy.context.object
deck.scale = (3.7, 2.5, 0.085)
deck.data.materials.append(material("Deck slate", (0.13, 0.16, 0.20)))

bpy.ops.object.camera_add(location=(1.45, -2.8, 1.78))
scene.camera = bpy.context.object
scene.camera.rotation_euler = (Vector((0, 0, 1.62)) - scene.camera.location).to_track_quat("-Z", "Y").to_euler()
scene.camera.data.lens = 40
bpy.ops.object.light_add(type="POINT", location=(-0.9, -1.3, 2.7))
bpy.context.object.data.energy = 335
scene.world = bpy.data.worlds.new("Bench world")
scene.world.use_nodes = True
scene.world.node_tree.nodes["Background"].inputs["Color"].default_value = (0.16, 0.20, 0.28, 1)
scene.world.node_tree.nodes["Background"].inputs["Strength"].default_value = 0.45
scene.render.engine = "CYCLES"
scene.cycles.device = "CPU"
scene.cycles.samples = 16
scene.render.resolution_x = scene.render.resolution_y = 512
scene.render.resolution_percentage = 100

observations = []
for step in range(125):
    scene.frame_set(step + 1)
    transform = bob.evaluated_get(bpy.context.evaluated_depsgraph_get()).matrix_world
    observations.append(transform.translation.x)
cross = [
    (step + abs(before) / (abs(before) + abs(after))) / 60
    for step, (before, after) in enumerate(zip(observations, observations[1:]))
    if before * after < 0
]
assert len(cross) >= 2, "A released pendulum should cross centre twice."
period = 2 * (cross[1] - cross[0])
expected = 2 * math.pi * math.sqrt((length**2 + 0.4 * radius**2) / (9.81 * length))
assert abs(period - expected) < 0.055, (period, expected)
(output / "metrics.json").write_text(json.dumps({
    "blenderVersion": bpy.app.version_string,
    "periodSeconds": period, "analyticSeconds": expected, "frame0Metres": observations[0],
    "frame49Metres": observations[49], "centresXMetres": observations,
}, indent=2) + "\n")

for step in (0, 49):
    # Step 49 was already evaluated in the same cache by the sequential pass.
    scene.frame_set(step + 1)
    scene.render.filepath = str(output / f"frame-{step}.png")
    bpy.ops.render.render(write_still=True)
