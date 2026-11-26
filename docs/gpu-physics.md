# Fixed-step GPU physics

`WorldParticlePhysics` advances a seeded particle cloud and collides it with one world-space axis-aligned box. It exports the same 64-byte `ParticleRecord` format used by the existing emitter. Connect `Physics.records` to the optional `ParticleEmitterBindings.records` input to draw it. The sprite renderer still uses scene depth for occlusion, while the solver uses only world-space positions. The existing emitter remains the default on graphs without the buffer edge. Set the sprite pass's `fadeIn` and `fadeOut` to zero for an immediately visible cloud with no respawn.

## Sequence controls

- `beginSeq` creates the graph and a fresh simulation. `stepSeq({ physicsStep: n, ... })` samples absolute state `n`, separately from `frameIndex` and the scene's `time`. Without `physicsStep`, the pass uses the scene time and its configured `stepSeconds`.
- `movePhysicsBaffle("Physics", 20, [0, 0.39, 1.73])` records an instantaneous move before step 20. One move per step is kept. Replacing an earlier move invalidates the current state. Step zero can override the initial box pose.
- State zero contains the initial positions and velocities. Skipping queues all missing integration steps. Sampling the same step again keeps that state. Rewinding reinitializes and replays the event list. Camera cuts change rendering history independently of this sequence.
- Request `state: ["Physics"]` to inspect the step and box center. For raw positions and velocities, include `Physics.records` in the graph outputs and request it in `readback`. The driver returns its exact bytes as base64, with format `raw`. Particle records can be decoded with `decodeParticleRecords`. Shutter sub-samples use their scene times.

The per-particle solver is a semi-implicit gravity step with a swept point against an expanded box. A particle that a move places inside the box exits through the nearest face, with ties in axis order. One thread owns every record update. The simulator has no inter-particle forces and supports steps 0–3600 in the first clip implementation. The box pose snaps at the recorded step. Rendering the example's visible baffle uses paired glTF animation. Binding arbitrary scene mesh transforms to the solver is a separate integration.

### Shared clock for new graphs

Pass `physics.clock: { units: "SI", stepSeconds: 1 / 60 }` to `beginSeq`
and the same `clock` to `checkPhysics`. Every time-stepped pass must report
that duration via `physicsStepSeconds`. The driver rejects a mismatched
solver duration before running the graph. Stateless stages do not need to
report a duration. A time-stepped custom pass reports the duration in
seconds alongside its `setPhysicsStep` implementation.

A sample with `physicsStep: k` reads the state after step `k` and uses
`k * stepSeconds` inside the physics graph. A sample without an explicit
step takes the last completed physics step at the requested scene time.
Camera, presentation frames and render time remain independently editable.
Physics actions address the step before which they execute. Legacy graphs
without a shared clock retain their original time sampling.

Set `sampleSteps` on `checkPhysics` to check up to seven additional steps
before `finalStep`. The receipt includes each checkpoint's raw buffer hashes.
A fresh graph must agree byte for byte after skipping, repeating, and
rewinding through those checkpoints.

Use metres for positions, metres per second for velocity, metres per
second squared for gravity, kilograms for mass, and radians for rotation
angles. Solver-specific authoring parameters keep their previous meanings.
For example, the existing liquid rest density is a dimensionless kernel
sum. Existing cloth compliance uses the equivalent of unit inverse mass,
so for a stiffness in newtons per metre pass vertex mass divided by
stiffness. These solver-specific conversions still apply with a shared clock.

| Setting | Unit or meaning |
| --- | --- |
| Rigid impulse and lever arm | kg·m/s and world metres |
| Angular velocity | radians per second |
| Friction and restitution | Dimensionless coefficients |
| Cloth wind | Acceleration in m/s² |
| Smoke source and fan velocity | m/s. Legacy smoke wind relaxes the flow toward the supplied velocity |
| Liquid restDensity and viscosity | Kernel sum and solver coefficient, respectively. Both differ from SI material properties |

## Interactive example

Start the normal V2R driver in one terminal and run the example in another.

```sh
node v2r/driver.mjs --api-port 8765
node v2r/examples/particle-baffle.mjs /tmp/particle-baffle
```

The example loads its self-contained lab set, renders a no-move control, and sends the baffle action at step 20 through the live driver. It checks that the two paths differ, that switching perspective leaves all particle bytes unchanged, and that a skipped, cut or rewound sequence renders the same bytes at the original camera. Its optional output directory receives the two 512-square PPM previews and a JSON summary. These fixtures are for development validation, and formal scoring targets use the project's approved 615/620 devices and replay checks.

Targeted GPU test command (Linux) is `npm run test:gpu -- --filter WorldParticlePhysics`.

### Courtyard example

Pass the static fountain courtyard GLB as the second argument. It is an original scene from the V2 physics training-side expansion. The example uses the courtyard's geometry, materials and lights and places the baffle and particle stream on the paving in front of the fountain. The fountain uses the baked geometry at frame 16. The orange baffle is the collider.

```sh
node v2r/examples/particle-baffle.mjs /tmp/particle-baffle-courtyard /path/to/physics_plaza_fountain/frames/0016.glb
```

The source is `/data/nas/ac146902/v2r/scenes/2026-11-25_physics-world/batch-02/physics_plaza_fountain/frames/0016.glb`. Its SHA-256 is `15e5184461dc4dbb61cf43c4fe5386a4c6212cd1aad03731b002fff3e920b105`. Both sample variants record the WebGPU adapter and SHA-256 hashes of the raw simulation and rendered image in their JSON reports.

## Cloth, rigid bodies and liquid

These solvers are fixed-step render passes. Build the physics graph alongside the normal render graph in
`beginSeq(renderGraph, { width, height, fps, physics: { graph, bindings } })`. The driver executes this graph before
posing the scene. Each binding selects one mesh instance by its index in `scene.getTriangleMeshSources()` and one
marked raw output. The driver reads the bound geometry, then Scene updates the shared vertex and previous-vertex
buffers, the light collection and the software ray-tracing BVH. Raster, shadow maps and ray passes see the same
world-space positions. The host prepares scene geometry and uploads the vertex buffers. Supported physics meshes use GPU BVH refitting as described below.

- A vertex binding uses `{ mesh, output, stride, previous }`. Each record starts with current xyz, and both offsets
  are in floats. The vertex count must exactly match the imported mesh. With `body: i`, record `i` instead supplies
  the world-space translation for the mesh's local vertices. Use the original source order for vertex bindings.
- `stepSeq({ physicsStep, time, camera, cut, physicsReadback: [...], readback: [...] })` addresses an absolute
  state, independent of frame index and camera. Without a physics step, the scene clock selects the state.
  Motion is from the preceding physics step. On a cut the camera history and previous geometry both settle to
  the current sample. Shutter sampling uses the physics state at each scene sub-time.
- `physicsAction(passId, step, action)` adds an event before a step. Equal-step events apply in the submitted
  order. A past event triggers replay on the next sample. Use step zero to inspect initial state. The new passes
  accept at most 512 events each and replay up to step 3,600 from their initial state.
- `checkPhysics(graph, { finalStep, fps, actions })` builds two separate raw-buffer graphs, compiles their shaders
  by executing the graph, and compares marked bytes after consecutive sampling, skipping and rewinding. It returns
  output sizes, reflected allocation and raw SHA-256 digests. The graph budget is 16 MiB of declared raw buffers,
  bounded by the WebGPU device's storage/buffer limits. The check accepts up to 240 steps.
  Existing `/pass` submissions can register new TypeScript/Slang stages. A stateful stage should implement
  `setPhysicsStep`, use the supplied absolute step to replay, and optionally implement `schedulePhysicsAction`.
  Input, internal and output buffers belong in reflection. The budget applies to declared resources. Run
  plugin code in the project's existing trusted driver environment.

| Pass | Model-facing parameters and actions | State layout |
| --- | --- | --- |
| `XPBDCloth` | Grid dimensions and spacing, compliance, damping, iterations, substeps, gravity and wind. `{ kind: "pins", mask: 1 }` keeps the left pin patch and releases the right. `{ kind: "wind", acceleration: [0, 0, 4] }` sets wind acceleration in m/s². | `vertices`, 12 floats per vertex. Current xyz at 0, previous xyz at 4, velocity xyz at 8. |
| `RigidBodies` | Up to 32 spheres or axis-aligned boxes, initial center and velocity, extents, mass, friction, restitution and substeps. Mass 0 fixes a body. `{ kind: "impulse", body: 0, momentum: [19, 0, 0] }` adds momentum in kg·m/s. | `bodies`, 12 floats per body, same position and velocity offsets. |
| `SPHLiquid` | Seed, initial block, smoothing and pressure, viscosity, gravity, bounded domain and substeps. `{ kind: "gate" }` opens the divider. `{ kind: "viscosity", value: 8 }` changes the solver's viscosity coefficient. | `particles`, 12 floats per particle. Position w carries the density at the start of the last substep. `gate`, eight floats for current/previous gate center. |
| `LiquidSurface` | Connect `SPHLiquid.particles` to `particles`. The grid origin, cell dimensions, kernel radius and isovalue define the low-resolution surface. | `vertices`, eight floats per slot, current and previous xyz with w = 1 on active triangles. Reserve 36 vertices per tetrahedral grid cell or 15 for marching cubes. |

The XPBD pass uses distance constraints on structural and diagonal edges, an edge colouring of disjoint writes, one
workgroup, a plane and an optional sphere. It supports a 32×32 sheet. The rigid pass processes contacts in stable body
order with discrete substeps. Contact impulses act on translation. SPH uses a fixed neighbour summation order and
limits the number of particles to 1,024. Both surface modes write fixed triangle slots and collapse inactive
triangles. A changed occupancy uses the current position as the previous position for that sample. The grid
limits are 2,700 cells for tetrahedra and 6,600 for marching cubes. These prototype solvers use simple
contact geometry.

Start the normal driver and pass the original courtyard GLB listed above as the second argument.

```sh
node v2r/driver.mjs --api-port 8765
node v2r/examples/xpbd-cloth.mjs /tmp/cloth /path/to/courtyard.glb
node v2r/examples/rigid-bodies.mjs /tmp/rigid /path/to/courtyard.glb
node v2r/examples/sph-liquid.mjs /tmp/liquid /path/to/courtyard.glb
node v2r/examples/physics-code-edit.mjs /tmp/physics-code-validation.json
```

The three courtyard examples save same-time control and intervention images. They compare raw solver buffers
through a camera switch, skipped frames, a cut and rewind. They also compare same-camera beauty/Ray G-buffer
outputs and cut motion vectors. The code example submits two versions of a Slang particle stage, checks that its
output changes with the code, and exercises compile and resource-budget failures. These are development samples.
Formal scoring releases still follow the project's driver and cross-node reproducibility rules.

## Rotation and GPU ray-tracing updates

- `RigidBodies` with `rotation: true` accepts initial `orientation` (normalized xyzw quaternion) and
  `angularVelocity` (world radians per second). A timed impulse can include `arm`, the world-space offset
  from the center of mass to the application point, in meters. Friction and off-center contacts produce spin.
  Use a 24-float mesh binding with `previous: 4`, `body: i`, and `orientation: [12, 16]`.
  The state appends current quaternion, previous quaternion, then angular velocity (xyz plus padding) to
  the original 12-float linear layout. The original layout remains available for saved linear-motion clips.
  The oriented solver uses discrete substeps, stable ordering, and one contact point per body pair.
  Set `contactManifold: true` with `rotation: true` to use up to four clipped contacts for a box face
  or floor. Contacts match local anchors within an ordered body pair and reuse the prior accumulated
  impulses. The cache clears on replay reset and does not change the public pose layout.
  This discrete path still needs short enough substeps for fast objects.
- Physics mesh bindings automatically use GPU refit for fixed triangle meshes. The tree topology is built
  once from the bind pose. The GPU updates triangle coefficients and bounds, then combines bounds bottom-up
  on ordered dispatches. Raster and rays use the same packed positions. Use `physics.bvh: "cpu"` for the
  original implementation or `"gpu"` to require GPU support. Scenes with animated source meshes, procedural
  deformation, curves, or mirrored bound meshes use the CPU path in auto mode. The GPU path keeps the
  starting tree topology, while the host still prepares vertex normals and a conservative bound used by
  camera-dependent passes.
- Replay example `v2r/examples/rigid-rotation.mjs` takes the same arguments as the courtyard demos.
  Set `V2R_PHYSICS_BVH=cpu` or `gpu` to compare the ray-tracing paths in a demo.

### Cloth bending and self-contact

Set `bending: true` on `XPBDCloth` to preserve the resting angle between neighbouring triangles.
`bendCompliance` controls how readily the sheet folds. A positive `selfThickness` adds ordered
vertex-to-triangle contact checks and must be smaller than the vertex spacing. Set
`edgeContacts: true` to add interior edge-to-edge contacts. It uses more GPU work and retains the
closest candidate per edge. Contacts are discrete and skip immediate mesh neighbours. Strong or
very fast folds may need shorter substeps. `foldAngle` sets an optional initial fold in radians,
with zero starting flat. It is useful for authoring controlled release tests.

### Liquid resolution preset

The liquid demo uses a 36×12×15 lattice for splashsurf's dense marching-cubes reconstruction by default.
With either tetrahedral variant, the lattice is 18×8×9 or 24×10×11 when `V2R_LIQUID_FINE=1`.
The choices keep the same world-space extent, particles and time step. Benchmark the whole frame because mesh
size also affects scene geometry processing and ray traversal.

Particle initialization and step updates use integer arithmetic in stable particle order. The solver keeps
position and velocity on a 1/4096 grid and density on a 1/1024 grid. The public float records represent these
binary fractions exactly within the supported domain. The timestep is rounded to the nearest 1/32768 second
per substep. Very small displacements round to zero. Mesh extraction and shading still use floating point
and must pass the scoring adapter's end-to-end replay check.

The reconstruction deduplicates vertices on lattice edges, interpolates particle crowding to limit
smoothing near drops, averages each vertex with its mesh neighbours, then samples and smooths the shading normals. Current and
previous meshes use fixed edge slots and ascending particle order. A changed cube case settles the
new triangles' motion to their current shape.

Set `V2R_LIQUID_RECONSTRUCTION=splashsurf` for the earlier cubic-spline density and normals with
tetrahedral geometry, or `legacy` for the original faceted surface. In a custom graph, set
`splashsurf: true` and `meshReconstruction: true` on `LiquidSurface`, allocate 15 vertex slots
per cell, and bind `normalOct: 7` for the encoded world-space normals. Tune `iso` for the selected
particle radius and density scale. `positionIterations` and `normalIterations` control the two
smoothing stages. Use `featureNeighbours` to adjust where smoothing protects isolated drops.

### Neighbour grid and pressure projection

The liquid example selects `SPHLiquid.dfsph: true`. This version groups particles in a sparse,
integer grid and gathers neighbours in ascending particle order. Bucket collisions can add
candidates, which are rejected by the exact radius test. It caches kernel gradients within
each substep and uses the density operator's diagonal to correct compressive velocities,
first to reduce divergence and then to constrain predicted density. The pressure iterations
are fixed (`pressureIterations`, defaults to two density corrections after one divergence
correction). The gate demo uses one substep at 60 Hz. A second velocity buffer prevents an iteration from reading a partially updated
state. Use `V2R_LIQUID_SOLVER=explicit` to use the previous pressure force in the demo. Existing
graph specifications keep that explicit method unless they opt in to `dfsph`.

The projection uses project-specific kernel density units and box walls, a fixed time step,
and no warm start or solid boundary density term. For this mode, `pressure` controls projection
strength and `restDensity` is the target kernel density. Leave enough neighbour support for
the fluid volume. The current ceiling is still 1,024 particles. Per-particle neighbour
lists are bounded by the particle count, including when the entire domain crowds into a cell.
The worst-case storage for these lists is 8 MiB at 1,024 particles.

Mesh reconstruction caches particle candidates along the x-axis and triangle neighbour lists.
It retains ascending particle sums and the original mesh-neighbour order. Use
`featureMinWeight` on `LiquidSurface` to smooth sparsely supported droplets more strongly.
It defaults to zero in existing graphs. The gate demo uses 0.42. Tiny drops may shrink, so
use `V2R_LIQUID_SMOOTH_DROPS=0` to see the same trajectory with the prior smoothing weight.

### Imported batch sets

Set `V2R_IMPORTED_SET=1` to opt into each sample's authored placement, camera and baked-actor exclusions.
Pass the matching unmodified static snapshot as the second argument. The environment, existing materials and
lights come from the source scene. The demo supplies the live actor geometry and action. The source is from the
original project-built, train-side scene release under
`/data/nas/ac146902/v2r/scenes/2026-11-25_physics-world/`.

| Example | Source relative to the release |
| --- | --- |
| `xpbd-cloth.mjs` | `batch-01/physics_cloth_drape/frames/0001.glb` |
| `rigid-rotation.mjs` | `batch-02/game_bowling_lane/frames/0001.glb` |
| `sph-liquid.mjs` | `batch-01/physics_dam_break/frames/0002.glb` |

The demo scripts run camera-switch, skip, cut and rewind checks and save the raw-output hashes with the images.

For the DEV room demonstrations, run either variant with the locally staged G02 Bistro Interior GLB
from the D37 batch-02 release. The example writes the composed binary scene to its output directory.

```sh
node v2r/examples/bistro-physics.mjs cloth /tmp/bistro-cloth /path/to/G02/scene.glb
node v2r/examples/bistro-physics.mjs rigid /tmp/bistro-rigid /path/to/G02/scene.glb
```

The Bistro demos keep the source room and its materials, rebalance the imported lights for their
camera and add live cloth or rigid objects. The curtain limits single-ray specular occlusion to materials
with roughness up to 0.75, so the rough cloth does not show sharp silhouettes of window mullions. Amazon Lumberyard Bistro Interior is attributed to
Amazon via [NVIDIA ORCA](https://developer.nvidia.com/orca/amazon-lumberyard-bistro) under
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

### Solved smoke and fire

`SmokeFireGrid` follows the pressure projection and backtrace in NVIDIA Warp's
Stable Fluids example. It uses a three-dimensional, sealed box with cubic
cells and face velocities. Each step supplies smoke, heat and optional fuel,
applies hot-gas buoyancy and wind, projects face velocities to reduce
compression, then transports the scalars using those velocities. Pressure
uses a fixed number of iterations with separate input and output buffers.
Fuel above the ignition temperature burns down over time. The flame renders
from the model's burning rate independently of the residual smoke.

- `low`, `source` and `radius` are world-space positions and distance in
  metres. Cell spacing is `cellSize`. `sourceVelocity` and `wind` are m/s.
  `smokeRate` and `fuelRate` are rates in model concentration units.
  `heatRate` is the local temperature rise per second in Kelvin.
- `{kind: "wind", velocity: [x, y, z]}` and
  `{kind: "emitter", enabled: false}` apply before the requested step.
  An emitter action changes the source only. Existing smoke, fuel and heat
  remain in the simulated field and continue to evolve.
- Each `cells` record is 32 bytes, X fastest. The first four little-endian
  float32 words are the positive-X/Y/Z face velocities and padding.
  The next four are smoke density, temperature above ambient in K, fuel
  concentration and fuel consumed per second. The `domain` output is 32
  bytes: three little-endian uint32 dimensions and padding, then four
  float32 words for domain minimum XYZ and cell spacing. The separate
  `source` output publishes actual position XYZ and radius as float32 metres,
  so a wind item can require the source to remain fixed and measure the
  deflection only above the source.
- A sequence with no geometry deformation uses `bindings: []` and
  `renderBindings` of `{output, input}` pairs to connect the marked solver
  buffers to unconnected display inputs. For example, connect
  `Smoke.cells` and `Smoke.domain` to `Volume.cells` and `Volume.domain`
  on `PlaceableVolume` with `source: "Physics"`. This preserves separate
  state and display readbacks without copying cells to the CPU.
- `lightType: "Scene"` scatters up to four active scene lights in authored
  order. The pass integrates smoke tint and emission before tone mapping,
  uses world depth to clip the visible ray, and can self-shadow the smoke.
  It does not cast a shadow onto surfaces or model arbitrary colliders or
  combustion chemistry.

`v2r/examples/physics-reference/` reproduces the matched box, emitter, camera
and intervention comparison against Blender Mantaflow. Blender is an
independent behaviour check. Rate and density values are calibrated within
each solver and should not be equated between engines. The automated GPU
tests also check analytic smoke decay, pressure residual reduction, closed
walls, fuel exhaustion, light response and byte-identical state and images
at the same sample after a skip, camera cut and rewind.

### Rigid joints

Enable both `rotation` and `contactManifold` in `RigidBodies` to use
`joints`. Joints reference existing body indices. `bodyA: -1` (the
default) means a fixed point in the world. `anchorA` and `anchorB` are
positions in metres at rest, using the initial world coordinates. For a hinge
or slider, `axis` is its direction in the initial world orientation; limits
are relative to the assembled rest pose. Bodies joined to each other do not
collide unless `collideConnected` is true.

- `Ball` holds the two anchors together and allows free rotation.
- `Hinge` holds the anchors and allows rotation around its axis. Limits and
  position targets are radians. Velocity targets are radians per second and
  motor effort is in newton metres.
- `Slider` keeps the endpoints aligned on the rail and locks relative
  rotation. Its limits and targets are in metres or metres per second.
  Motor effort is in newtons.
- `Spring` uses a rest length in metres, stiffness in newtons per metre and
  damping in newton seconds per metre.

A configured hinge or slider motor accepts a timed `{kind: "motor", joint,
mode, target}` action. Modes are `Off`, `Position` and `Velocity`.
Commands execute before the requested step, in submission order, and replay
from the initial motor settings when a sample rewinds. The optional `joints`
output has one 16-byte little-endian float32 record per joint in authoring
order. Each record contains the coordinate, its rate, anchor or rail error
in metres, and the final motor impulse for the last substep. Ball and spring
coordinates are anchor distance and their rates are in metres per second.

The GPU acceptance tests compare a pendulum and an unforced spring with their
analytic periods, and check the motor effort, rail limit and exact replay.
The matched sphere-pendulum setup in `v2r/examples/physics-reference/` can
also be run in Blender.
