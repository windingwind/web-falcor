#!/usr/bin/env bash
# Create a source-only gate input bundle from an exact local engine commit.
set -euo pipefail
engine=${1:?Usage: stage-stack5-driver-gate.sh ENGINE COMMIT GENERATED_FIXTURE OUTPUT}
commit=$(git -C "$engine" rev-parse "${2:?Pass the engine commit}^{commit}")
fixture=${3:?Pass the generated development fixture}
output=${4:?Pass a new staging directory}
here=$(cd "$(dirname "$0")" && pwd)
mkdir "$output"
git -C "$engine" archive "$commit" package.json package-lock.json tsconfig.base.json \
    packages/falcor/src packages/falcor/shaders packages/falcor/package.json \
    packages/render-passes/src packages/render-passes/package.json \
    scripts/vite-plugin-dir-listing.mjs v2r | gzip -n > "$output/source.tar.gz"
# The committed wasm modules (MikkTSpace tangents, Assimp, NRD, OpenSubdiv) ship as their own input, so source.tar.gz
# keeps its certified definition and an imported scene loads from the bundle alone.
git -C "$engine" archive "$commit" packages/falcor/wasm | gzip -n > "$output/wasm.tar.gz"
cp "$fixture" "$output/fixture.glb"
cp "$here/run-stack5-driver-gate.sh" "$here/stack5-joint-replay.mjs" "$here/unpack-stack5-driver-gate.sh" "$output/"
tree=$(git -C "$engine" rev-parse "$commit^{tree}")
python3 - "$output" "$commit" "$tree" <<'PY'
import hashlib
import json
import sys
from pathlib import Path

stage = Path(sys.argv[1])
files = ("source.tar.gz", "wasm.tar.gz", "fixture.glb", "run-stack5-driver-gate.sh", "stack5-joint-replay.mjs", "unpack-stack5-driver-gate.sh")
(stage / "identity.json").write_text(json.dumps({
    "engine_commit": sys.argv[2], "engine_tree": sys.argv[3],
    "inputs": {name: hashlib.sha256((stage / name).read_bytes()).hexdigest() for name in files},
}, indent=2) + "\n")
PY
