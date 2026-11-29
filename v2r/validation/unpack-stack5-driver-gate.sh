#!/usr/bin/env bash
# Overlay the exact input bundle onto a fresh directory with the shared runtime dependencies.
set -euo pipefail
stage=$(realpath "${1:?Usage: unpack-stack5-driver-gate.sh STAGE RUNTIME_DIRECTORY_OR_TAR EVIDENCE CLASS [joint|renderer]}")
runtime=$(realpath "${2:?Pass the approved runtime directory or tar}")
evidence=${3:?Pass the evidence directory}
class=${4:?Pass the driver class}
mode=${5:-joint}
scratch=$(mktemp -d "${TMPDIR:-/var/tmp}/v2r-s5-stage.XXXXXXXX")
engine="$scratch/engine"
mkdir -p "$engine/Falcor"
python3 - "$stage" <<'PY'
import hashlib
import json
import sys
from pathlib import Path

stage = Path(sys.argv[1])
inputs = json.loads((stage / "identity.json").read_text())["inputs"]
for name, expected in inputs.items():
    if hashlib.sha256((stage / name).read_bytes()).hexdigest() != expected:
        raise SystemExit(f"Staged file changed: {name}")
if (stage / "wasm.tar.gz").exists() and "wasm.tar.gz" not in inputs:
    raise SystemExit("wasm.tar.gz is staged but not pinned in identity.json")
PY
if [[ -f "$runtime" ]]; then
    # Select only the runtime from the existing NEMO archive.
    base=v2r-s3-stage
    tar -xf "$runtime" -C "$scratch" "$base/node" "$base/web-falcor/tools" \
        "$base/web-falcor/node_modules" "$base/web-falcor/pw-browsers" \
        "$base/web-falcor/Falcor/Source" "$base/web-falcor/Falcor/external"
    export PATH="$scratch/$base/node/bin:$PATH"
    runtime="$scratch/$base/web-falcor"
    export PLAYWRIGHT_BROWSERS_PATH="$runtime/pw-browsers"
fi
for dependency in tools node_modules Falcor/Source Falcor/external; do
    ln -s "$(realpath -e "$runtime/$dependency")" "$engine/$dependency"
done
tar -xzf "$stage/source.tar.gz" -C "$engine"
# Bundles staged before wasm.tar.gz existed lack it; imported scenes then fail at loadMikkTSpace. Add it with
# add-stack5-wasm.sh (verified against the release manifest). It is extracted only when identity.json pins it.
if [[ -f "$stage/wasm.tar.gz" ]]; then
    tar -xzf "$stage/wasm.tar.gz" -C "$engine"
fi
cp "$stage/stack5-joint-replay.mjs" "$engine/v2r/validation/"
mkdir -p "$evidence"
evidence=$(realpath "$evidence")
cd "$engine"
bash "$stage/run-stack5-driver-gate.sh" "$evidence" "$stage/fixture.glb" "$stage/identity.json" "$class" "$mode"
