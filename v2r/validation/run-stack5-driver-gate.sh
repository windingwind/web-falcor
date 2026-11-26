#!/usr/bin/env bash
# Run from the staged engine root on a Linux GPU worker.
set -euo pipefail

evidence=${1:?Usage: run-stack5-driver-gate.sh EVIDENCE FIXTURE.glb IDENTITY.json CLASS [joint|renderer]}
fixture=$(realpath "${2:?Pass the generated fixture}")
identity=$(realpath "${3:?Pass the staged engine identity}")
gate=${4:?Pass driver class 615 or 620}
mode=${5:-joint}
case "$gate:$mode" in
    615:joint|620:joint|615:renderer|620:renderer) ;;
    *) echo "Unsupported driver class or replay mode" >&2; exit 2 ;;
esac
mkdir -p "$evidence"
evidence=$(realpath "$evidence")
directory="$evidence/$gate"
mkdir "$directory"

if [[ -z ${SLURM_JOB_ID:-} ]]; then
    exec 9>"/var/tmp/wangxu-gpu-$(hostname -s)-0.lock"
    flock -n 9 || exit 75
fi
gpu_id=0
if [[ -n ${SLURM_JOB_ID:-} ]]; then
    # Slurm reports physical indices in SLURM_JOB_GPUS, while its device cgroup
    # renumbers the allocated GPU to zero for nvidia-smi inside the batch job.
    visible_gpus=$(nvidia-smi --query-gpu=uuid --format=csv,noheader | wc -l)
    (( visible_gpus == 1 )) || { echo "Allocate exactly one visible GPU" >&2; exit 2; }
fi
IFS=, read -r gpu version < <(nvidia-smi -i "$gpu_id" --query-gpu=name,driver_version --format=csv,noheader)
version=${version# }
case "$gate:$gpu:$version" in
    615:*RTX\ A6000:615.71.10|620:*H200*:620.70.06) ;;
    *) echo "Unexpected gate, GPU or driver ($gate, $gpu, $version)" >&2; exit 2 ;;
esac
if [[ -z ${SLURM_JOB_ID:-} ]]; then
    for sample in 1 2 3; do
        IFS=, read -r free util < <(nvidia-smi -i "$gpu_id" --query-gpu=memory.free,utilization.gpu --format=csv,noheader,nounits)
        (( free >= 16384 && util < 80 )) || exit 75
        (( sample == 3 )) || sleep 10
    done
fi

scratch=$(mktemp -d "${TMPDIR:-/var/tmp}/v2r-s5-gate.XXXXXXXX")
driver_pid=
stop_driver() {
    if [[ -n "$driver_pid" ]]; then
        kill "$driver_pid" 2>/dev/null || true
        wait "$driver_pid" || true
        driver_pid=
    fi
}
trap stop_driver EXIT
export VK_DRIVER_FILES=${VK_DRIVER_FILES:-/usr/share/vulkan/icd.d/nvidia_icd.x86_64.json}
export VK_ICD_FILENAMES="$VK_DRIVER_FILES"
port=${V2R_GATE_PORT:-18875}
export V2R_API="http://127.0.0.1:$port"
browser=$(node -e 'process.stdout.write(require("playwright").chromium.executablePath())')
browser_version=$("$browser" --version)

capture() {
    local label=$1
    export XDG_CACHE_HOME="$scratch/$label"
    export __GL_SHADER_DISK_CACHE_PATH="$XDG_CACHE_HOME/nvidia"
    mkdir -p "$__GL_SHADER_DISK_CACHE_PATH"
    node v2r/driver.mjs --api-port "$port" --pid-file "$XDG_CACHE_HOME/driver.pid" > "$directory/$label.log" 2>&1 &
    driver_pid=$!
    for (( attempt = 0; attempt < 180; attempt++ )); do
        if curl --silent --max-time 2 --output /dev/null "$V2R_API/"; then break; fi
        kill -0 "$driver_pid" 2>/dev/null || return 1
        sleep 1
    done
    kill -0 "$driver_pid"
    printf '%s\n' "$driver_pid" > "$directory/$label.pid"
    timeout 8m node v2r/validation/stack5-joint-replay.mjs "$fixture" "$directory/$label.json" "$mode"
    stop_driver
}

unset V2R_READY_DEVICE
echo "$gate $gpu $version — $mode"
capture warm
capture cold
python3 - "$directory" "$identity" "$gpu" "$version" "$browser_version" "$scratch" "$(node --version)" <<'PY'
import json
import sys
from pathlib import Path

directory, identity = map(Path, sys.argv[1:3])
gpu, version, browser, scratch, node = sys.argv[3:]
result = {
    **json.loads(identity.read_text()),
    "gpu": gpu, "driver_version": version, "browser": browser, "node": node,
}
for run in ("warm", "cold"):
    pid = directory / f"{run}.pid"
    result[f"{run}_process"] = int(pid.read_text())
    result[f"{run}_cache"] = f"{scratch}/{run}"
    pid.unlink()
(directory / "driver.json").write_text(json.dumps(result, indent=2) + "\n")
PY
echo "Completed $gate $mode receipts at $directory"
