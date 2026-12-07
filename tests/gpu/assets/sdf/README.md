# Analytic SDF test fixtures

Generate with `node scripts/gen-assets.mjs sdf --dest <directory>` and copy
`sdf/sdf-sphere-64.sdfg` and `sdf/sdf-primitives.sdf` from that directory.
The two fixtures preserve the original GPU tests' 64-cell analytic sphere
and CSG union/subtraction examples.
