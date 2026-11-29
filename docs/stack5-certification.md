# Stack/5 harness pin

Run the joint gate on the merged renderer and physics commit. It covers surface lighting, an area-lit physics volume, contact AO, a material edit, camera movement, raw depth and IDs, and the solver readbacks used by the volume. Use the generated development fixture. Record the stack item review alongside the gate so rl-env can verify the exact stack before enabling it.

## Run the pair

Generate a fixture once, stage the same bundle to both workers, and use distinct fresh evidence directories for each attempt.

```sh
blender -b --python v2r/validation/build-material-fixture.py -- /absolute/path/fixture.glb
bash v2r/validation/stage-stack5-driver-gate.sh . "$ENGINE_COMMIT" /absolute/path/fixture.glb /absolute/path/gate-input
```

On vp11 use an RTX A6000 on **615.71.10**. The worker takes the shared GPU lock and checks VRAM and load. On NEMO request one H200 on **620.70.06** via a Slurm batch job. On each worker, supply the installed WebGPU runtime (an engine runtime directory with tools, dependencies and Falcor sources, or the NEMO stack/3 runtime archive) and its Chromium installation.

```sh
bash "$STAGE/unpack-stack5-driver-gate.sh" "$STAGE" "$RUNTIME" "$EVIDENCE" 615 joint
# From the Mac, for the staged NEMO worker:
printf '%s\n' /absolute/nemo/path/runtime.tar joint > /tmp/nemo-runtime.txt
uni push /tmp/nemo-runtime.txt "nemo:$STAGE/"
uni submit nemo v2r/validation/stack5-nemo.sbatch "$STAGE" --single
```

The bundle carries the committed wasm modules (`packages/falcor/wasm/`: MikkTSpace, Assimp, NRD, OpenSubdiv) as their own input, `wasm.tar.gz`, pinned in `identity.json` next to `source.tar.gz`, whose definition is unchanged. The fixture's normal-mapped panel makes every capture generate MikkTSpace tangents, so the gate covers imported-scene loading. Bundles staged for `aaa13c12` before this change lack `wasm.tar.gz`; add it with `python3 v2r/validation/release-stack5-wasm.py --add STAGE RELEASE`, where RELEASE comes from `release-stack5-wasm.py ENGINE aaa13c12 RELEASE --certified-source-sha256 825f9d9f…`. The release regenerates `source.tar.gz`, stops unless it equals the certified sha, and records per-file sha256 and git blob ids in `wasm-manifest.json`. The pin is unchanged.

Put `renderer` on the second line of `nemo-runtime.txt` for a dry run. The batch writes to `receipts-$SLURM_JOB_ID/620`.

The collector starts two independent browser processes per worker with separate cache directories. Each captures a sequential replay and its exact repeat, nonzero history with ordinary camera motion, exact zero motion after a cut, a direct skip, and a rewind followed by a second skip. It stores the commands, frame times, observed history epochs, raw channel sizes and SHA-256 hashes. All readbacks are from the graph before previews or encoding. Bring the two worker directories (`615/` and `620/`) into one evidence directory on the NAS.

## Assemble and hand off

```sh
python3 v2r/validation/assemble-stack5-certificate.py \
  "$EVIDENCE" "$ENGINE_COMMIT" "$(git rev-parse "$ENGINE_COMMIT^{tree}")"
```

| File | What rl-env verifies |
| --- | --- |
| `drivers.json` | GPU, driver version, Chromium and Node versions, adapter details, source identity and cold process/cache separation |
| `passes-and-channels.json` | Live pass catalog plus the exact readback instances, ports, resource types, formats, units and sentinel values |
| `replay-receipts.json` | Fixture and command hashes, paths and hashes for worker receipts, and cross-driver comparison |
| `TARGET_DRIVERS.stack5.json` | Stack-specific entries for the two measured driver/GPU combinations |
| `stack5-pin.json` and `stack5-pin.sha256` | Full engine commit and tree, digest per component, and the SHA-256 of the exact pin bytes |

Review each gate and the byte-equality result before handing off the commit, pin hash, and component paths. The assembler emits the pin and proposed target entries only when the joint replay passes on both workers and all raw hashes match. Merge the proposed entries into the harness allowlist after stack review.

For a renderer-only dry run, use worker mode `renderer` and add `--dry-run` when assembling. That mode emits the manifests and the cross-driver comparison for review without a harness pin or proposed target entries. The shared lighting contract is [a2081275](stack5-lighting-protocol.md), and the [renderer controls](stack5-renderer-controls.md) describe the raw depth, ID and motion ports.
