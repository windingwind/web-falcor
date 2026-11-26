# Blender and Web-Falcor matched references

These four original fixtures contain no dataset content. Both runners read
`settings.json`. Coordinates are Web-Falcor world metres, Y up. Blender maps
`(x, y, z)` to `(x, -z, y)`. Web-Falcor step 0 and Blender frame 1 use the
initial state. The camera uses the same vertical field of view in both runners.

From the repository root, run each case (`rigid`, `cloth`, `water`, `smoke`):

```sh
blender -b -t 4 --factory-startup --python v2r/examples/physics-reference/matched/blender.py -- CASE BLENDER_OUT/CASE
node v2r/driver.mjs --api-port 18241
V2R_API=http://127.0.0.1:18241 node v2r/examples/physics-reference/matched/web-falcor.mjs CASE RENDERER_OUT/CASE
uv run --with matplotlib --with pillow python v2r/examples/physics-reference/matched/analyze.py BLENDER_OUT RENDERER_OUT FIGURES_OUT
```

Start a fresh driver for the second run. Compare the entire `metrics.json` and
`frame.ppm` for each case. Each driver run already checks render buffers and
physical state through a duplicate sample, alternate camera, a forward skip,
and a rewind at the selected step. This verifies repeatability within the
same renderer and device. The figure compares measurements between engines.

- Rigid combines each Blender material pair by setting the two inputs to
  the square root of the shared coefficient. The impactor starts at rest.
  Compare its pre-impact fall to both the continuous solution and the
  semi-implicit Euler result for the configured substeps.
- Cloth compensates for Blender 4.4.3's internal gravity and spring scaling.
  The shader uses unit inverse mass, so pass the physical mass divided by the
  physical spring stiffness as the constraint's effective compliance.
- Water uses a filled rectangular volume and a dry downstream channel.
  The Web-Falcor reference density of 6.89 is the kernel sum for the central
  particle at the configured spacing and support. Its mass is fixed by the
  number and nominal volumes of the particles. Blender resamples its
  particles. Its signed-distance grid gives a separate estimate of occupied
  volume, and the triangles give a geometric enclosed volume for both
  engines. The Ritter solution is an early shallow-water comparison.
- Smoke uses a neutral plume with an external fan. The fan feeds only velocity,
  and the emitter feeds the same nominal density and upward velocity in both
  engines. Prescribed source and inlet bounds are explicit options. Existing
  smoke templates use the original source and wind settings.
