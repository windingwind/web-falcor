# Fixed-step GPU physics

`WorldParticlePhysics` advances a seeded particle cloud and collides it with one world-space axis-aligned box. It exports the same 64-byte `ParticleRecord` format used by the existing emitter. Connect `Physics.records` to the optional `ParticleEmitterBindings.records` input to draw it. The sprite renderer still uses scene depth for occlusion, while the solver uses only world-space positions. The existing emitter remains the default on graphs without the buffer edge. Set the sprite pass's `fadeIn` and `fadeOut` to zero for an immediately visible cloud with no respawn.

## Sequence controls

- `beginSeq` creates the graph and a fresh simulation. `stepSeq({ physicsStep: n, ... })` samples absolute state `n`, separately from `frameIndex` and the scene's `time`. Without `physicsStep`, the pass uses the scene time and its configured `stepSeconds`.
- `movePhysicsBaffle("Physics", 20, [0, 0.39, 1.73])` records an instantaneous move before step 20. One move per step is kept. Replacing an earlier move invalidates the current state. Step zero can override the initial box pose.
- State zero contains the initial positions and velocities. Skipping queues all missing integration steps. Sampling the same step again keeps that state. Rewinding reinitializes and replays the event list. Camera cuts change rendering history independently of this sequence.
- Request `state: ["Physics"]` to inspect the step and box center. For raw positions and velocities, include `Physics.records` in the graph outputs and request it in `readback`. The driver returns its exact bytes as base64, with format `raw`. Particle records can be decoded with `decodeParticleRecords`. Shutter sub-samples use their scene times.

The per-particle solver is a semi-implicit gravity step with a swept point against an expanded box. A particle that a move places inside the box exits through the nearest face, with ties in axis order. One thread owns every record update. The simulator has no inter-particle forces and supports steps 0–3600 in the first clip implementation. The box pose snaps at the recorded step. Rendering the example's visible baffle uses paired glTF animation. Binding arbitrary scene mesh transforms to the solver is a separate integration.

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
world-space positions. The existing CPU-side scene/BVH path remains the synchronization point.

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
| `LiquidSurface` | Connect `SPHLiquid.particles` to `particles`. The grid origin, cell dimensions, kernel radius and isovalue define the low-resolution surface. | `vertices`, eight floats per slot, current and previous xyz with w = 1 on active triangles. Reserve 36 vertices per grid cell. |

The XPBD pass uses distance constraints on structural and diagonal edges, an edge colouring of disjoint writes, one
workgroup, a plane and an optional sphere. It supports a 32×32 sheet. The rigid pass processes contacts in stable body
order with discrete substeps. Contact impulses act on translation. SPH uses a fixed neighbour summation order and
limits the number of particles to 1,024. The surface stage uses marching tetrahedra, writes fixed triangle slots,
and collapses inactive triangles. A tetrahedron whose occupancy changes uses its current position as its previous
position for that sample. The 1,600-cell limit keeps the shared CPU BVH path bounded. These prototype solvers use
simple contact geometry, and the liquid surface has faceted shading at the demonstrated resolution.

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
