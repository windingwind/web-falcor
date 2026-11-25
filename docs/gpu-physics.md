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
