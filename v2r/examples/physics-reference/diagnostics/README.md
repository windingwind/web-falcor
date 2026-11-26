# Water and smoke reference diagnostics

The fixtures are original DEV material. The shared geometry, clock and actions
live in the matched reference settings. No data are loaded from item splits.

## Water

Run `node v2r/examples/physics-reference/diagnostics/water.mjs OUT VARIANT`
against a running renderer driver. The program publishes per-step raw
measurements and checks the chosen state on both a skip and a rewind.
Use fresh browser processes to confirm cold replay.

The baseline uses 8 cm particles. The 4 cm variant samples the same 295 L
initial volume with 4,608 particles. The normalized reference density is the
kernel sum of the quantized resting lattice at the configured support.
Use the same 0.10 m near-floor region to locate the wet front in both grids.
The raw estimate adds half a spacing to the leading particle's centre.
The renderer can instead measure the earliest surface contour by running the
matched water case with `V2R_WATER_FINE_WALL=1`.

- The original wall only clamps a particle's position and reflects part of the
  normal velocity. The slipped control sets the normal rebound to zero,
  holding the tangential velocity unchanged.
- The pressure wall samples the solid volume at the same spacing as the liquid.
  It adds stationary neighbours to the density and gradient terms. Only fluid
  neighbours move. This follows the boundary-volume contribution in
  [SPlisHSPlasH's DFSPH solver](https://splishsplash.readthedocs.io/en/2.15.0/api/program_listing_file_SPlisHSPlasH_DFSPH_TimeStepDFSPH.cpp.html).
- The compact neighbour list visits particles in ascending index order. A
  capacity failure leaves a negative density sentinel until reset. The
  diagnostics reject that state. Increase the capacity only if the graph still
  fits its raw buffer budget.
- Use the shallow fixture to test the early Ritter speed where the reservoir
  length is seven times the depth. The analytic solution assumes a dry bed,
  uniform depth upstream, a frictionless floor and no reflected back wave.
  [Analytic solution](https://arxiv.org/abs/1110.0288).

## Smoke

Use the matched smoke runner with `V2R_SMOKE_REFERENCE_STEP=1` for the
reference step. Enable `V2R_SMOKE_INLET_SHELL=1`, `V2R_SMOKE_SECOND_ORDER=1`
and `V2R_SMOKE_CG=1` to reproduce the reference inlet and transport checks.
Set `V2R_SMOKE_THERMAL=1` on both runners for the heated fixture. The neutral fixture uses the same smoke and air inlet with both
buoyancy factors zero. Dense Blender cache files retain the clear-air velocity
needed for the probes.

| Term | Reference equation and Web-Falcor setting |
| --- | --- |
| Time and velocity | Blender 4.4.3 uses 2.5 solver units per second. Multiply cached face velocities by cell size and 2.5 for m/s. Web-Falcor stores m/s directly. |
| Velocity inlet | Blender assigns velocity to cells within the configured surface band, even when scalar density fills the entire emitter. Average the cell-centred source velocities at a face, then apply the signed increment up to the target. A zero transverse component leaves the existing flow. |
| Buoyancy | The vertical force per unit mass is gravity magnitude times the sum of the two normalized scalars weighted by their Blender coefficients and divided by domain extent. For temperature in K, divide the heat coefficient by the declared K per unit. The inert plume sets both coefficients to zero. |
| Flow field versus fan | Blender wind effector strength is an authored force field. The legacy Web-Falcor wind is velocity relaxation. The diagnostic comparison uses a geometric air inlet with a velocity in m/s. |
| Advection and pressure | The reference ordering feeds the medium, advects, applies buoyancy and inlet velocities, and projects pressure. The optional second-order transport corrects the first-order trace and limits values to the donor cells' range. The optional conjugate-gradient pressure solve uses a fixed reduction order. Mantaflow uses multigrid as a preconditioner. |

Mantaflow sources:
[step order and coefficients](https://github.com/blender/blender/blob/v4.4.3/intern/mantaflow/intern/strings/smoke_script.h),
[force and inlet equations](https://github.com/tum-pbs/mantaflow/blob/master/source/plugin/extforces.cpp),
[time and grid scaling](https://github.com/blender/blender/blob/v4.4.3/intern/mantaflow/intern/strings/fluid_script.h).
