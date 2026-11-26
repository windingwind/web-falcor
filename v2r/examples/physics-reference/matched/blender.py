"""Run Blender's half of the shared SI fixtures. Frames start at 1, physics steps at 0."""

import json
import math
import os
from statistics import quantiles
from struct import iter_unpack, unpack_from
import gzip
import sys
from pathlib import Path

import bpy
from mathutils import Vector


kind, directory = sys.argv[sys.argv.index("--") + 1:]
output = Path(directory).resolve()
output.mkdir(parents=True, exist_ok=True)
settings = json.loads(Path(__file__).with_name("settings.json").read_text())
case = settings[kind]


def to_blender(value):
    return Vector((value[0], -value[2], value[1]))


def to_falcor(value):
    return [value[0], value[2], -value[1]]


def midpoint(low, high):
    return [(a + b) / 2 for a, b in zip(low, high)]


def half_size(low, high):
    return [(b - a) / 2 for a, b in zip(low, high)]


def material(name, color, **options):
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    surface = mat.node_tree.nodes.get("Principled BSDF")
    surface.inputs["Base Color"].default_value = (*color, 1)
    for name, value in options.items():
        surface.inputs[name.replace("_", " ")].default_value = value
    return mat


def box(name, center, extent, color):
    bpy.ops.mesh.primitive_cube_add(size=2, location=to_blender(center))
    obj = bpy.context.object
    obj.name = name
    obj.scale = (extent[0], extent[2], extent[1])
    bpy.ops.object.transform_apply(location=False, rotation=False, scale=True)
    if color is not None:
        obj.data.materials.append(material(name, color))
    return obj


def cube_between(name, low, high, color=None):
    return box(name, midpoint(low, high), half_size(low, high), color)


def active(obj):
    bpy.context.view_layer.objects.active = obj


def evaluated(obj):
    return obj.evaluated_get(bpy.context.evaluated_depsgraph_get())


def deck():
    return box("Slate deck", [0, -0.05, 0], [2.3, 0.05, 1.35], [0.13, 0.16, 0.2])


def camera_and_lights(scene):
    camera = case["camera"]
    bpy.ops.object.camera_add(location=to_blender(camera["origin"]))
    scene.camera = bpy.context.object
    direction = to_blender(camera["target"]) - scene.camera.location
    scene.camera.rotation_euler = direction.to_track_quat("-Z", "Y").to_euler()
    scene.camera.data.lens_unit = "FOV"
    scene.camera.data.angle = math.radians(camera["fov"])
    for light in settings["lights"]:
        bpy.ops.object.light_add(type="POINT", location=to_blender(light["translation"]))
        obj = bpy.context.object
        obj.data.energy = 4 * math.pi * light["intensity"]
        obj.data.color = light["color"]
    scene.world = bpy.data.worlds.new("Bench ambient")
    scene.world.use_nodes = True
    bg = scene.world.node_tree.nodes["Background"]
    bg.inputs["Color"].default_value = (0.15, 0.19, 0.27, 1)
    bg.inputs["Strength"].default_value = 0.28


def rigid(scene):
    def enable(obj, mode, mass):
        active(obj)
        bpy.ops.rigidbody.object_add(type=mode)
        body = obj.rigid_body
        body.collision_shape = "BOX"
        body.use_margin = True
        body.collision_margin = 0
        body.mass = mass
        body.friction = math.sqrt(case["friction"])
        body.restitution = math.sqrt(case["restitution"])
        body.linear_damping = 0
        body.angular_damping = 0
        body.use_deactivation = False

    palette = [[0.26, 0.42, 0.59], [0.86, 0.35, 0.063], [0.36, 0.54, 0.27], [0.58, 0.17, 0.075]]
    enable(deck(), "PASSIVE", 1)
    bodies = []
    for index, spec in enumerate(case["bodies"]):
        obj = box(f"Crate {index + 1}", spec["center"], spec["extent"], palette[index])
        enable(obj, "ACTIVE", spec["mass"])
        bodies.append(obj)
    scene.rigidbody_world.substeps_per_frame = case["substeps"]
    scene.rigidbody_world.solver_iterations = case["iterations"]
    scene.rigidbody_world.point_cache.frame_end = scene.frame_end

    def measure(step):
        observations = []
        for body in bodies:
            pose = evaluated(body).matrix_world
            q = pose.to_quaternion()
            observations.append({"position": to_falcor(pose.translation), "orientation": [q.x, q.z, -q.y, q.w]})
        return observations
    return measure


def cloth(scene):
    deck()
    origin, spacing = case["origin"], case["spacing"]
    columns, rows = case["columns"], case["rows"]
    box("Cloth support", [0, origin[1] + 0.02, 0], [0.51, 0.02, 0.017], [0.28, 0.21, 0.1])
    points = [
        to_blender([origin[0] + x * spacing, origin[1] - y * spacing, origin[2]])
        for y in range(rows) for x in range(columns)
    ]
    triangles = []
    for y in range(rows - 1):
        for x in range(columns - 1):
            i = y * columns + x
            triangles.extend([(i, i + columns, i + 1), (i + 1, i + columns, i + columns + 1)])
    mesh = bpy.data.meshes.new("Cloth triangles")
    mesh.from_pydata(points, [], triangles)
    mesh.update()
    obj = bpy.data.objects.new("Copper cloth", mesh)
    scene.collection.objects.link(obj)
    mesh.materials.append(material("Copper cloth", [0.68, 0.18, 0.047], Roughness=0.82))
    for face in mesh.polygons:
        face.use_smooth = True
    # Step zero is cloned from the same flat rest mesh. Only the left pin is retained at step one.
    obj.vertex_groups.new(name="Retained pin").add([0], 1, "REPLACE")
    modifier = obj.modifiers.new("Blender cloth", "CLOTH")
    config = modifier.settings
    config.vertex_group_mass = "Retained pin"
    config.mass = case["vertexMassKg"]
    config.quality = case["substeps"]
    # Blender 4.4.3 cloth builds gravity as g*0.001 and advances in frame-scaled time.
    config.time_scale = math.sqrt(1000) / settings["fps"]
    average_spring_length = sum((points[a] - points[b]).length for a, b in
                                (tuple(edge.vertices) for edge in mesh.edges)) / len(mesh.edges)
    blender_stiffness = case["elasticStiffnessNPerM"] * average_spring_length / 1000
    for name in ("tension", "compression", "shear"):
        setattr(config, f"{name}_stiffness", blender_stiffness)
        setattr(config, f"{name}_damping", 0)
    config.bending_stiffness = 0
    config.bending_damping = 0
    config.air_damping = 0
    modifier.collision_settings.use_collision = False
    modifier.collision_settings.use_self_collision = False
    modifier.point_cache.frame_end = scene.frame_end
    edges = [(edge.vertices[0], edge.vertices[1]) for edge in mesh.edges]

    def measure(step):
        current = [vertex.co for vertex in evaluated(obj).data.vertices]
        return {
            "corner": to_falcor(current[columns - 1]),
            "pin": to_falcor(current[0]),
            "maxStretch": max((current[a] - current[b]).length / (points[a] - points[b]).length for a, b in edges) - 1,
        }
    return measure


def fluid_domain(fluid_type):
    domain = cube_between(f"{fluid_type} domain", case["low"], case["high"])
    modifier = domain.modifiers.new("Mantaflow", "FLUID")
    modifier.fluid_type = "DOMAIN"
    config = modifier.domain_settings
    config.domain_type = fluid_type
    spacing = case.get("referenceCellSize", case.get("cellSize"))
    config.resolution_max = round(max(b - a for a, b in zip(case["low"], case["high"])) / spacing)
    config.cache_type = "MODULAR"
    config.cache_directory = str(output / "cache")
    config.cache_frame_start = 1
    config.cache_frame_end = scene.frame_end
    config.use_adaptive_domain = False
    config.use_adaptive_timesteps = True
    config.timesteps_min = config.timesteps_max = case.get("substeps", 1)
    for side in ("front", "back", "left", "right", "top", "bottom"):
        setattr(config, f"use_collision_border_{side}", True)
    return domain, config


def flow(obj, flow_type, behavior):
    obj.hide_render = True
    modifier = obj.modifiers.new("Inflow", "FLUID")
    modifier.fluid_type = "FLOW"
    config = modifier.flow_settings
    config.flow_type = flow_type
    config.flow_behavior = behavior
    return config


def bake(domain, mesh=False):
    scene.frame_set(1)
    active(domain)
    bpy.ops.wm.save_as_mainfile(filepath=str(output / "fixture.blend"))
    bpy.ops.fluid.bake_data()
    if mesh:
        bpy.ops.fluid.bake_mesh()


def water(scene):
    deck()
    lo, hi = case["initialLow"], case["initialHigh"]
    domain, config = fluid_domain("LIQUID")
    config.use_mesh = True
    config.mesh_scale = 2
    config.mesh_smoothen_pos = config.mesh_smoothen_neg = 1
    config.simulation_method = "FLIP"
    config.flip_ratio = 0.95
    config.use_diffusion = False
    config.cache_data_format = "UNI"
    config.cache_resumable = True
    config.particle_band_width = 64
    config.surface_tension = 0
    source = cube_between("Water at rest", lo, hi)
    flow(source, "LIQUID", "GEOMETRY")
    domain.data.materials.append(material("Water", [0.18, 0.53, 0.64], Roughness=0.12, Transmission_Weight=0.75, IOR=1.333))
    for face in domain.data.polygons:
        face.use_smooth = True
    bake(domain, mesh=True)

    def grid_volume(step):
        packed = gzip.decompress((output / "cache" / "data" / f"phi_{step + 1:04}.uni").read_bytes())
        if packed[:4] != b"MNT3":
            raise RuntimeError("Unexpected Mantaflow grid format")
        nx, ny, nz = unpack_from("<3i", packed, 4)
        cell_count = nx * ny * nz
        # The grid holds signed distance in cell units. Approximate fractional occupancy across the interface.
        volume_in_cells = sum(max(0, min(1, 0.5 - value)) for value, in iter_unpack("<f", packed[-4 * cell_count:]))
        return volume_in_cells * case["referenceCellSize"] ** 3

    def measure(step):
        obj = evaluated(domain)
        mesh = obj.data
        if len(mesh.vertices) < 16:
            raise RuntimeError(f"No baked water surface at step {step}")
        points = [obj.matrix_world @ vertex.co for vertex in mesh.vertices]
        mesh.calc_loop_triangles()
        volume = sum(points[a].dot(points[b].cross(points[c])) for a, b, c in
                     (tri.vertices for tri in mesh.loop_triangles)) / 6
        return {
            "meshFront": max(p.x for p in points),
            "wetFront": max((p.x for p in points if p.z <= lo[1] + 0.10), default=None),
            "meshHeight": quantiles([p.z for p in points], n=20, method="inclusive")[-1],
            "meshVolume": abs(volume),
            "gridVolume": grid_volume(step),
        }
    return measure


def smoke(scene):
    deck()
    source_position = case["source"]
    box("Smoke housing", [0, 0.03, 0], [0.13, 0.03, 0.13], [0.42, 0.23, 0.085])
    bpy.ops.mesh.primitive_ico_sphere_add(subdivisions=3, radius=case["radius"], location=to_blender(source_position))
    emitter = bpy.context.object
    fan = box("Air inlet", case["windInletCenter"], case["windInletHalfSize"], None)
    domain, config = fluid_domain("GAS")
    config.cache_data_format = "UNI"
    config.use_noise = False
    config.vorticity = 0
    thermal = os.getenv("V2R_SMOKE_THERMAL") == "1"
    heat = case["thermal"]
    config.alpha = heat["densityBuoyancy"] if thermal else 0
    config.beta = heat["thermalBuoyancy"] if thermal else 0
    config_flow = flow(emitter, "SMOKE", "INFLOW")
    config_flow.surface_distance = case["surfaceBandCells"]
    config_flow.density = 1
    config_flow.temperature = heat["sourceHeat"] if thermal else 0
    config_flow.use_initial_velocity = True
    config_flow.velocity_coord = to_blender(case["initialVelocity"])
    config_flow.volume_density = 1
    config_flow.use_inflow = False
    config_flow.keyframe_insert(data_path="use_inflow", frame=1)
    config_flow.use_inflow = True
    config_flow.keyframe_insert(data_path="use_inflow", frame=2)
    fan_flow = flow(fan, "SMOKE", "INFLOW")
    fan_flow.density = 0
    fan_flow.temperature = 0
    fan_flow.surface_distance = case["surfaceBandCells"]
    fan_flow.volume_density = 1
    fan_flow.use_initial_velocity = True
    fan_flow.velocity_coord = to_blender(case["windVelocity"])
    fan_flow.use_inflow = False
    fan_flow.keyframe_insert(data_path="use_inflow", frame=case["windStep"])
    fan_flow.use_inflow = True
    fan_flow.keyframe_insert(data_path="use_inflow", frame=case["windStep"] + 1)
    medium = bpy.data.materials.new("Smoke")
    medium.use_nodes = True
    nodes = medium.node_tree.nodes
    nodes.clear()
    out = nodes.new("ShaderNodeOutputMaterial")
    scatter = nodes.new("ShaderNodeVolumePrincipled")
    scatter.inputs["Color"].default_value = (0.64, 0.65, 0.66, 1)
    scatter.inputs["Density"].default_value = 5
    medium.node_tree.links.new(scatter.outputs["Volume"], out.inputs["Volume"])
    domain.data.materials.append(medium)
    bake(domain)

    def measure(step):
        gas = evaluated(domain).modifiers["Mantaflow"].domain_settings
        width, depth, height = gas.domain_resolution
        density = list(gas.density_grid)
        if len(density) != width * height * depth:
            raise RuntimeError(f"Incomplete gas cache at step {step}")
        dx, dy, dz = [(b - a) / n for a, b, n in zip(case["low"], case["high"], (width, height, depth))]
        velocities = list(gas.velocity_grid)
        if len(velocities) != 3 * width * height * depth:
            raise RuntimeError("Incomplete gas velocity grid")
        strides = [1, width, width * depth]

        def probe(world, axis):
            x = round((world[0] - case["low"][0]) / dx - 0.5)
            y = round((case["high"][2] - world[2]) / dz - 0.5)
            z = round((world[1] - case["low"][1]) / dy - 0.5)
            i = x + width * (y + depth * z)
            # Blender's grid stores cells per Mantaflow time unit and uses negative face locations.
            cell_speed = 0.5 * (velocities[3 * i + axis] + velocities[3 * (i + strides[axis]) + axis])
            return cell_speed * dx * 2.5
        low_x, low_y, _ = case["low"]
        upper = int((source_position[1] + 2 * case["radius"] - low_y) / dy + 0.5)
        sum_rho, sum_y, upper_rho, upper_x = 0, 0, 0, 0
        for i, rho in enumerate(density):
            layer = i // (width * depth)
            sum_rho += rho
            sum_y += rho * (low_y + (layer + 0.5) * dy)
            if layer >= upper:
                upper_rho += rho
                upper_x += rho * (low_x + (i % width + 0.5) * dx)
        return {"centerHeight": sum_y / sum_rho if sum_rho > 0 else None,
                "upperCenterX": upper_x / upper_rho if upper_rho > 0 else None,
                "windProbeMps": probe(case["windProbe"], 0),
                "heatProbeMps": probe(case["heatProbe"], 2)}
    return measure


bpy.ops.wm.read_factory_settings(use_empty=True)
scene = bpy.context.scene
scene.unit_settings.system = "METRIC"
scene.unit_settings.scale_length = 1
scene.gravity = to_blender(settings["gravity"])
scene.frame_start, scene.frame_end = 1, case["steps"] + 1
scene.render.fps = settings["fps"]
scene.render.fps_base = 1
scene.render.resolution_x = scene.render.resolution_y = settings["size"]
scene.render.resolution_percentage = 100
scene.render.engine = "CYCLES"
scene.cycles.samples = 16
scene.cycles.device = "CPU"
scene.cycles.use_denoising = True
camera_and_lights(scene)
measure = {"rigid": rigid, "cloth": cloth, "water": water, "smoke": smoke}[kind](scene)
observation = []
for step in range(case["steps"] + 1):
    scene.frame_set(step + 1)
    observation.append(measure(step))
(output / "metrics.json").write_text(json.dumps({
    "engine": "Blender " + bpy.app.version_string,
    "steps": observation,
}, indent=2) + "\n")
scene.frame_set(case["snapshot"] + 1)
scene.render.filepath = str(output / "frame.png")
bpy.ops.render.render(write_still=True)
