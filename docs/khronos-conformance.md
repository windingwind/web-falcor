# Khronos glTF Conformance Test Set & Cycles References (A200)

Shared glTF 2.0 conformance suite for engine-vs-Cycles parity checks across glass (`A186`), glTF loader (`A199`), and material (`P0-4`) lanes.

## 1. Asset Library & Licences

- **Upstream source:** `https://github.com/KhronosGroup/glTF-Sample-Assets` @ `e124e8d8d7330a5372bc2b4d00d39a4a9d7997ea` (2026-11-20)
- **NAS scene library (plain folders):** `/data/nas/ac146902/v2r/scene-assets/khronos-gltf-conformance/`
  - Contains `INDEX.json`, `MANIFEST.sha256`, `MANIFEST.md5`, `LICENSES.md`, `LICENSES/`, `README.md`, and `models/<ModelName>/{<ModelName>.glb, README.md}`.
  - Registered in `/data/nas/ac146902/v2r/INDEX.tsv`.
  - Verify integrity after staging: `sha256sum -c MANIFEST.sha256` (manifest SHA-256: `d339dd65407acdb21261de19787dfa9f363606869f69eb83e29731f00ac0ca8b`).
- **Cycles reference cache:** `/data/nas/ac146902/v2r/cycles-refs/khronos_<ModelName>/<key>/`
  - Uses the exact `a159-cycles-reference/1` schema and `INDEX.json` / `MANIFEST.sha256` keying.
  - Each entry contains `scene-linear.exr` (32-bit multilayer float EXR with Combined + AOVs), `display.png` (512x512 sRGB at EV 0.0), `metadata.json`, and `MANIFEST.sha256`.

### Model Table (13 Models)

| Model | Category | GLB SHA-256 (12) | Licence | Camera | Cycles Ref Key (16) |
|---|---|---|---|---|---|
| `TransmissionTest` | `glass/transmission` | `dd9732dae551` | CC0-1.0 | `authored` | `5da22ef7a9c52a19` |
| `TransmissionRoughnessTest` | `glass/transmission-roughness` | `43ace8f8dfe0` | CC-BY-4.0 (AGI) | `fixed-conformance` | `e614e5bb4cfe7622` |
| `AttenuationTest` | `glass/volume-attenuation` | `7ca161b7f8a9` | CC-BY-4.0 (AGI) | `fixed-conformance` | `758f67d175b43fab` |
| `DragonAttenuation` | `glass/volume-attenuation-complex` | `ec97df715d42` | CC0-1.0 + Stanford Graphics | `fixed-conformance` | `15827fc516b6d122` |
| `AlphaBlendModeTest` | `gltf/alpha-blend-mask` | `37c3577d1430` | CC-BY-4.0 (AGI) | `fixed-conformance` | `f22a8883d947fdc4` |
| `IORTestGrid` | `glass/ior-fresnel` | `863cf24d0e48` | CC0-1.0 | `fixed-conformance` | `1e1db2bfa4b7770c` |
| `CompareAmbientOcclusion` | `material/ambient-occlusion` | `abdbb1427ccf` | CC0-1.0 + Khronos LegalMark | `fixed-conformance` | `108764e5c7c9160d` |
| `EmissiveStrengthTest` | `material/emissive-strength` | `074898ec4c36` | CC-BY-4.0 (AGI) | `fixed-conformance` | `4c4d67418164a24a` |
| `CompareEmissiveStrength` | `material/emissive-strength-compare` | `e40d8e1d9834` | CC0-1.0 + Khronos LegalMark | `fixed-conformance` | `63b7eb8102a55fc3` |
| `SheenTestGrid` | `material/sheen-grid` | `b3d82dde0ae6` | CC0-1.0 | `fixed-conformance` | `3d048a580beabf26` |
| `CompareSheen` | `material/sheen-compare` | `70b6ab5ba800` | CC0-1.0 + Khronos LegalMark | `fixed-conformance` | `32ffaae291b14dc9` |
| `ClearCoatTest` | `material/clearcoat-grid` | `c3a1cbe318cd` | CC-BY-4.0 (AGI) | `fixed-conformance` | `12207ea60005c38c` |
| `CompareClearcoat` | `material/clearcoat-compare` | `9dc6879f797c` | CC0-1.0 + Khronos LegalMark | `fixed-conformance` | `04c45bf036a1db85` |

Full attribution and licence texts are stored in `LICENSES.md` and `LICENSES/` inside the NAS scene folder.

## 2. Cycles Reference Contract

All 13 references were rendered on **NEMO CPU** (Slurm array job `9005105`, 16 cores/task) with:

- **Renderer:** Blender `4.4.3`, Cycles CPU, `256` samples, `use_adaptive_sampling = False`, `use_denoising = False`.
- **Bounces:** `max_bounces = 12`, `diffuse_bounces = 4`, `glossy_bounces = 4`, `transmission_bounces = 12`, `transparent_max_bounces = 8`.
- **Resolution & colour:** `512 × 512`, `Standard` view transform, `None` look, `exposure = 0.0`, `gamma = 1.0`.
- **Environment:** `policy = "default-env"`, constant linear RGB `[1.0, 1.0, 1.0]` (`authored_environment = false`).
- **Exposure:** fixed `display_ev = 0.0` (`display_meter = "fixed-ev0"`).
- **Camera:** authored perspective camera when present (`TransmissionTest`); otherwise a deterministic bounding-box camera (`45°` vertical FOV, `10%` margin; front `+Z` in glTF for flat test grids, 3/4 view for `DragonAttenuation`). The exact Falcor-coordinate camera dictionary is stored in `metadata.json["identity"]["camera"]`.
- **Keying:** `key = sha256(json.dumps(identity, sort_keys=True, separators=(",", ":"), allow_nan=False))`.

## 3. Running the Engine Side & Scoring (Any Lane)

GPU renders run on a cluster GPU node (e.g. `vp01`, `vp09`, or NEMO GPU — never on the Mac or `mallsoft`; check `nvidia-smi` first).

### Step 1 — Stage assets & Cycles references on the GPU node

```bash
# On the GPU node (or via uni pull from simtech:/data/nas/ac146902/v2r/):
ASSETS=/var/tmp/$USER-a200/khronos-gltf-conformance
REFS=/var/tmp/$USER-a200/cycles-refs

# Verify asset readback
(cd "$ASSETS" && sha256sum -c MANIFEST.sha256)
```

### Step 2 — Render the engine side with the exact camera & environment

For each model in `$ASSETS/INDEX.json`, read `$REFS/khronos_<Model>/<key>/metadata.json` and pass `identity.camera` and `identity.environment` verbatim into the engine harness. `a159.engine_scene` lives in the V2R items harness (`../eng/v2items-a159/a159/engine_scene.py`; add `../eng/v2items-a159` to `PYTHONPATH`):

```python
import importlib.util
import json
from pathlib import Path
from a159.engine_scene import engine_scene

spec = importlib.util.spec_from_file_location("a200_scorer", "scripts/khronos-conformance-score.py")
scorer = importlib.util.module_from_spec(spec)
spec.loader.exec_module(scorer)

assets = Path(ASSETS)
refs = Path(REFS)
out_dir = Path(OUT_DIR)
out_dir.mkdir(parents=True, exist_ok=True)

index = json.loads((assets / "INDEX.json").read_text())
for model in index["models"]:
    name = model["name"]
    _, meta = scorer.resolve_pinned_reference(refs, name, model["logical_scene"])
    camera = meta["identity"]["camera"]
    env = meta["identity"]["environment"]
    lighting = {
        "policy": env["policy"],
        "authored_environment": env["authored_environment"],
        "effective_fallback_sky": env["fallback_linear_rgb"],
    }
    # Serve assets via local HTTP server and pass model URL
    engine_scene(f"http://127.0.0.1:8000/{model['glb_path']}", camera, out_dir / f"{name}.npz", lighting=lighting)
```

### Step 3 — Score against the Cycles references

Run `scripts/khronos-conformance-score.py` on the resulting linear `<ModelName>.npz` outputs (containing `Blend.dst` or `linear`; use `--engine-key` to select another key explicitly). The scorer verifies each model's pinned 64-character Cycles reference key and identity digest, reads linear radiance directly from `scene-linear.exr` (`Combined` layer via `OpenImageIO`) or an adjacent pre-decoded `cycles.npz` (`linear` array), and fails loudly if neither linear source is readable (it never falls back to clipped 8-bit `display.png`).

On NEMO, Blender's bundled Python includes `OpenImageIO` and `numpy`:

```bash
/work/classic/st_ac146902-v2rh-rl/hq-scenes-r3-test/tools/blender-4.4.3-linux-x64/4.4/python/bin/python3.11 \
    scripts/khronos-conformance-score.py \
    --index "$ASSETS/INDEX.json" \
    --refs  "$REFS" \
    --engine "$OUT_DIR" \
    --out   "$OUT_DIR/conformance-score.json" \
    --strict
```

Pass `--models TransmissionTest AttenuationTest DragonAttenuation IORTestGrid` to score a lane-specific subset (e.g., `A186` glass). Each entry in `conformance-score.json` records `ref_key`, `ref_source` (`exr` or `npz`), and `engine_source` (`npz:<key>`).

### Thresholds (aligned with A159 protocol)

A model is marked `PASS` when all of the following hold (otherwise `REVIEW` with the failing flags listed, or `ERROR` on per-model read/shape mismatch):

| Metric | Threshold |
|---|---|
| `nan_inf_share` (linear engine output) | `== 0` |
| Valid reference pixels (`Y_cycles >= 0.02`) | `> 0` (else `no_valid_pixels`) |
| `|median_signed_E|` on `Y_cycles >= 0.02` | `<= 0.75` stop |
| `p95_abs_E` on `Y_cycles >= 0.02` | `<= 2.0` stops |
| `ssim` (non-overlapping 8×8 block SSIM on display sRGB at `EV = 0.0`) | `>= 0.85` |
| `black_diff` (`|share(Y_eng < 0.01) - share(Y_cyc < 0.01)|`) | `<= 0.02` |
