#!/usr/bin/env python3
"""Score engine renders against cached A200 Khronos glTF Cycles references.

Reads:
  - Cycles references in a159-cycles-reference/1 layout pinned by exact 64-hex key:
      <refs_root>/khronos_<Model>/<key>/{metadata.json, scene-linear.exr}
    Linear radiance is loaded directly from `scene-linear.exr` (Combined RGB via
    OpenImageIO) or from an adjacent pre-decoded `cycles.npz` (`linear` float32).
    Never falls back to clipped 8-bit `display.png` for exposure metrics.
  - Engine renders in `<engine_root>/<Model>.npz` containing `Blend.dst` or `linear`
    (float32 HxWx3 or HxWx4; override key with `--engine-key`).

Computes A159 protocol metrics (at metadata.json `display_ev`, default 0.0):
  - `median_signed_E`: median of log2((Y_eng + 0.01) / (Y_cyc + 0.01)) on Y_cyc >= 0.02
  - `p95_abs_E`: 95th percentile of |E| on Y_cyc >= 0.02
  - `mae_srgb`, `psnr_srgb`, and non-overlapping 8x8 block `ssim` on display sRGB
  - `black_diff`: |share(Y_eng < 0.01) - share(Y_cyc < 0.01)|
  - `nan_inf_share`: fraction of non-finite elements in linear engine output
  - `ref_source` (`exr` or `npz`) and `engine_source` (`npz:<key>`) per model

Usage:
  python3 scripts/khronos-conformance-score.py \
      --index /path/to/khronos-gltf-conformance/INDEX.json \
      --refs  /path/to/cycles-refs \
      --engine /path/to/engine-renders \
      --out   /path/to/score-report.json [--strict]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from pathlib import Path

import numpy as np

try:
    import OpenImageIO as oi
except ImportError:
    oi = None

# Pinned A200 256-spp Blender 4.4.3 Cycles reference keys (a159-cycles-reference/1).
PINNED_REF_KEYS: dict[str, str] = {
    'AlphaBlendModeTest': 'f22a8883d947fdc48d34edcdd05e794fc6a6716aa6826697007ef5f877d36383',
    'AttenuationTest': '758f67d175b43fabda18b85063b9fc02d2800a2bfce0b26fdf00a69c7f0fc9c3',
    'ClearCoatTest': '12207ea60005c38c525dfa03c3d16a860016d04cc30b86b785b09ea17f863a4e',
    'CompareAmbientOcclusion': '108764e5c7c9160d835f25cc26e313a107b8d5232e4f9b64f550b94ac2ac4b47',
    'CompareClearcoat': '04c45bf036a1db85d980b2facdbb2083438dfaf611c7d1baa82f430c4e71901d',
    'CompareEmissiveStrength': '63b7eb8102a55fc3586dbcfeb5bacbe150815be1c215a98d77d50cf435c6ec2a',
    'CompareSheen': '32ffaae291b14dc9c31cc50bea9cf4b2117a3ff6c0b9bf25326e1fcd723d9265',
    'DragonAttenuation': '15827fc516b6d122d5e088835f37e3926171197b8c3b5b54d2634fd782138586',
    'EmissiveStrengthTest': '4c4d67418164a24a8bb22418bbe095c79dfc27d2225f7854e45ed92f5dee8db1',
    'IORTestGrid': '1e1db2bfa4b7770c0fc2daf97310626e652c3bb37e85c254e1e874adc6861064',
    'SheenTestGrid': '3d048a580beabf26a046ddb794a75fa1beb820b2882db4baa5096bfbf86ffb21',
    'TransmissionRoughnessTest': 'e614e5bb4cfe76225044ed5e8c7676a1c716ab17fe6b4226405163394b7629aa',
    'TransmissionTest': '5da22ef7a9c52a1952deace1ff895cd319c7caa56fc9b59b7b66ae99d026642d',
}


def key_for(identity: dict) -> str:
    return hashlib.sha256(
        json.dumps(identity, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()
    ).hexdigest()


def linear_to_srgb(rgb: np.ndarray, ev: float = 0.0) -> np.ndarray:
    x = np.clip(rgb * (2.0 ** ev), 0.0, 1.0)
    return np.where(x <= 0.0031308, 12.92 * x, 1.055 * np.power(x, 1.0 / 2.4) - 0.055)


def luminance(rgb: np.ndarray) -> np.ndarray:
    return 0.2126 * rgb[..., 0] + 0.7152 * rgb[..., 1] + 0.0722 * rgb[..., 2]


def ssim_blocks(a: np.ndarray, b: np.ndarray, win: int = 8) -> float:
    """Non-overlapping 8x8 block SSIM over display RGB in [0, 1]."""
    c1 = 0.01 ** 2
    c2 = 0.03 ** 2
    h, w, c = a.shape
    bh, bw = h // win, w // win
    if bh == 0 or bw == 0:
        return float('nan')
    a_blk = a[: bh * win, : bw * win].reshape(bh, win, bw, win, c)
    b_blk = b[: bh * win, : bw * win].reshape(bh, win, bw, win, c)
    mu_a = a_blk.mean(axis=(1, 3))
    mu_b = b_blk.mean(axis=(1, 3))
    var_a = ((a_blk - mu_a[:, None, :, None, :]) ** 2).mean(axis=(1, 3))
    var_b = ((b_blk - mu_b[:, None, :, None, :]) ** 2).mean(axis=(1, 3))
    cov = ((a_blk - mu_a[:, None, :, None, :]) * (b_blk - mu_b[:, None, :, None, :])).mean(axis=(1, 3))
    num = (2.0 * mu_a * mu_b + c1) * (2.0 * cov + c2)
    den = (mu_a ** 2 + mu_b ** 2 + c1) * (var_a + var_b + c2)
    return float(np.mean(num / den))


def read_exr_combined(exr_path: Path) -> np.ndarray:
    """Read the Combined RGB float32 layer from a multilayer or single-layer EXR."""
    if oi is None:
        raise RuntimeError(
            f'OpenImageIO is required to read {exr_path.name} directly '
            '(run with Blender Python 4.4/python/bin/python3.11 or pre-decode cycles.npz)'
        )
    handle = oi.ImageInput.open(str(exr_path))
    if handle is None:
        raise ValueError(f'Unreadable Cycles EXR: {exr_path}')
    channels: dict[str, np.ndarray] = {}
    try:
        subimage = 0
        while handle.seek_subimage(subimage, 0):
            spec = handle.spec()
            image = handle.read_image(format=oi.FLOAT)
            sub_name = spec.get_string_attribute('oiio:subimagename')
            for i, cname in enumerate(spec.channelnames):
                full = cname if '.' in cname else (f'{sub_name}.{cname}' if sub_name else cname)
                channels[full] = image[..., i]
            subimage += 1
    finally:
        handle.close()

    # Prefer multilayer Combined.{R,G,B}; fall back to single-layer R,G,B if unprefixed.
    for prefix in ('Combined.', ''):
        selected = []
        for ch in ('R', 'G', 'B'):
            tag = f'{prefix}{ch}'
            matches = [v for k, v in channels.items() if k == tag or (prefix and k.endswith('.' + tag))]
            if len(matches) != 1:
                break
            selected.append(matches[0])
        else:
            return np.stack(selected, axis=-1).astype(np.float32)
    raise ValueError(f'Combined RGB channels not found in {exr_path} (saw: {sorted(channels)[:12]})')


def find_ref_entry(refs_root: Path, model_name: str, logical_scene: str) -> tuple[Path | None, str | None]:
    """Locate and verify the pinned Cycles reference entry for a model."""
    expected_key = PINNED_REF_KEYS.get(model_name)
    scene_dir = refs_root / logical_scene
    if not scene_dir.is_dir():
        return None, f'missing reference directory {scene_dir}'
    if expected_key is None:
        return None, f'model {model_name} has no pinned Cycles reference key in PINNED_REF_KEYS'
    ref_dir = scene_dir / expected_key
    meta_path = ref_dir / 'metadata.json'
    if not meta_path.is_file():
        return None, f'pinned reference key {expected_key} not found under {scene_dir}'
    meta = json.loads(meta_path.read_text())
    if meta.get('key') != expected_key or meta.get('logical_scene') != logical_scene:
        return None, f'metadata key/scene mismatch for {model_name}'
    if key_for(meta['identity']) != expected_key:
        return None, f'identity digest mismatch for {model_name} (key={expected_key})'
    return ref_dir, None


def resolve_pinned_reference(refs_root: Path, model_name: str, logical_scene: str) -> tuple[Path, dict]:
    """Resolve and verify the pinned Cycles reference directory and metadata for rendering/scoring."""
    ref_dir, err = find_ref_entry(refs_root, model_name, logical_scene)
    if ref_dir is None:
        raise ValueError(err or f'unable to resolve pinned reference for {model_name}')
    return ref_dir, json.loads((ref_dir / 'metadata.json').read_text())


def load_cycles(ref_dir: Path) -> tuple[np.ndarray, np.ndarray, dict, str]:
    """Load scene-linear Cycles reference from scene-linear.exr or cycles.npz (never PNG)."""
    meta = json.loads((ref_dir / 'metadata.json').read_text())
    ev = float(meta.get('display_ev', 0.0))
    exr_path = ref_dir / 'scene-linear.exr'
    npz_path = ref_dir / 'cycles.npz'

    if exr_path.is_file() and oi is not None:
        lin = read_exr_combined(exr_path)
        ref_source = 'exr'
    elif npz_path.is_file():
        with np.load(npz_path) as d:
            if 'linear' not in d:
                raise ValueError(f'cycles.npz missing "linear" array (keys={list(d.keys())})')
            lin = d['linear'][..., :3].astype(np.float32)
        ref_source = 'npz'
    elif exr_path.is_file():
        raise RuntimeError(
            f'Cannot read {exr_path}: OpenImageIO is not installed and no cycles.npz is present. '
            'Run with an OpenImageIO-enabled Python (e.g. Blender 4.4 python3.11) or decode cycles.npz first. '
            'Refusing to fall back to clipped 8-bit display.png.'
        )
    else:
        raise FileNotFoundError(f'Neither scene-linear.exr nor cycles.npz found in {ref_dir}')

    if lin.ndim != 3 or lin.shape[2] != 3 or not np.isfinite(lin).all():
        raise ValueError(f'Invalid Cycles linear image in {ref_dir}: shape={lin.shape}')
    return lin, linear_to_srgb(lin, ev), meta, ref_source


def load_engine(
    engine_root: Path,
    model_name: str,
    ev: float,
    engine_key: str | None = None,
) -> tuple[np.ndarray, np.ndarray, float, str] | None:
    """Load linear engine render from <ModelName>.npz (Blend.dst or linear)."""
    npz_path = engine_root / f'{model_name}.npz'
    if not npz_path.is_file():
        return None
    with np.load(npz_path) as d:
        keys = list(d.keys())
        if engine_key is not None:
            if engine_key not in d:
                raise ValueError(f'{npz_path.name} missing requested key {engine_key!r} (available: {keys})')
            chosen = engine_key
        elif 'Blend.dst' in d:
            chosen = 'Blend.dst'
        elif 'linear' in d:
            chosen = 'linear'
        else:
            raise ValueError(
                f'{npz_path.name} has neither "Blend.dst" nor "linear" (available: {keys}); '
                'pass --engine-key to select an explicit array'
            )
        arr = d[chosen][..., :3].astype(np.float32)
    non_finite = float((~np.isfinite(arr)).mean())
    clean = np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)
    return clean, linear_to_srgb(clean, ev), non_finite, f'npz:{chosen}'


def score_pair(
    cyc_lin: np.ndarray,
    cyc_disp: np.ndarray,
    eng_lin: np.ndarray,
    eng_disp: np.ndarray,
    nan_share: float,
) -> dict:
    if cyc_disp.shape != eng_disp.shape:
        raise ValueError(f'Shape mismatch: cycles={cyc_disp.shape} engine={eng_disp.shape}')
    y_cyc = luminance(cyc_lin)
    y_eng = luminance(eng_lin)
    mask = y_cyc >= 0.02

    flags: list[str] = []
    if mask.any():
        e = np.log2((np.maximum(y_eng[mask], 0.0) + 0.01) / (y_cyc[mask] + 0.01))
        med_e: float | None = round(float(np.median(e)), 4)
        p95_abs_e: float | None = round(float(np.percentile(np.abs(e), 95)), 4)
        if abs(med_e) > 0.75:
            flags.append('median_E>0.75')
        if p95_abs_e > 2.0:
            flags.append('p95_E>2.0')
    else:
        med_e = None
        p95_abs_e = None
        flags.append('no_valid_pixels')

    diff = np.abs(eng_disp - cyc_disp)
    mae = float(diff.mean())
    mse = float(((eng_disp - cyc_disp) ** 2).mean())
    psnr = float(10.0 * math.log10(1.0 / max(mse, 1e-12)))
    ssim = ssim_blocks(cyc_disp, eng_disp)
    black_diff = float(abs((y_eng < 0.01).mean() - (y_cyc < 0.01).mean()))

    if nan_share > 0.0:
        flags.append('nan_inf')
    if not math.isfinite(ssim) or ssim < 0.85:
        flags.append('ssim<0.85')
    if black_diff > 0.02:
        flags.append('black_diff>0.02')

    return {
        'median_signed_E': med_e,
        'p95_abs_E': p95_abs_e,
        'mae_srgb': round(mae, 5),
        'psnr_srgb': round(psnr, 2),
        'ssim': round(ssim, 4) if math.isfinite(ssim) else None,
        'black_diff': round(black_diff, 4),
        'nan_inf_share': round(nan_share, 6),
        'status': 'PASS' if not flags else 'REVIEW',
        'flags': flags,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description='Score linear engine renders vs pinned A200 Khronos Cycles EXR references.')
    ap.add_argument('--index', required=True, type=Path, help='Path to khronos-gltf-conformance/INDEX.json')
    ap.add_argument('--refs', required=True, type=Path, help='Path to cycles-refs root')
    ap.add_argument('--engine', required=True, type=Path, help='Directory containing <ModelName>.npz')
    ap.add_argument('--engine-key', default=None, help='Explicit NPZ array key (default: Blend.dst or linear)')
    ap.add_argument('--models', nargs='*', help='Optional subset of model names')
    ap.add_argument('--out', type=Path, help='Optional JSON report output path')
    ap.add_argument('--strict', action='store_true', help='Exit non-zero if any model is not PASS')
    args = ap.parse_args()

    index = json.loads(args.index.read_text())
    index_models = index.get('models', [])
    index_names = {m['name'] for m in index_models}
    selected = set(args.models) if args.models else None
    unknown_models = [name for name in (args.models or []) if name not in index_names]

    results = []
    print(f'{"Model":28s} {"Status":7s} {"Ref":4s} {"medE":>7s} {"p95|E|":>7s} {"SSIM":>7s} {"MAE":>8s} {"PSNR":>7s} {"Flags"}')
    print('-' * 98)
    for bad_name in unknown_models:
        err = f'unknown model {bad_name!r} not in INDEX.json'
        print(f'{bad_name:28s} {"UNKNOWN":7s} {"-":4s} {"-":>7s} {"-":>7s} {"-":>7s} {"-":>8s} {"-":>7s} {err}')
        results.append({'model': bad_name, 'status': 'UNKNOWN_MODEL', 'error': err})

    for model in index_models:
        name = model['name']
        if selected and name not in selected:
            continue
        ref_dir, ref_err = find_ref_entry(args.refs, name, model['logical_scene'])
        if ref_dir is None:
            print(f'{name:28s} {"MISSING":7s} {"-":4s} {"-":>7s} {"-":>7s} {"-":>7s} {"-":>8s} {"-":>7s} {ref_err}')
            results.append({'model': name, 'status': 'MISSING_REF', 'error': ref_err})
            continue
        try:
            cyc_lin, cyc_disp, meta, ref_source = load_cycles(ref_dir)
            ev = float(meta.get('display_ev', 0.0))
            eng = load_engine(args.engine, name, ev, engine_key=args.engine_key)
            if eng is None:
                print(f'{name:28s} {"MISSING":7s} {ref_source:4s} {"-":>7s} {"-":>7s} {"-":>7s} {"-":>8s} {"-":>7s} missing {name}.npz')
                results.append({'model': name, 'status': 'MISSING_ENGINE', 'ref_key': meta['key'], 'ref_source': ref_source})
                continue
            eng_lin, eng_disp, nan_share, eng_source = eng
            metrics = score_pair(cyc_lin, cyc_disp, eng_lin, eng_disp, nan_share)
            metrics['model'] = name
            metrics['category'] = model['category']
            metrics['ref_key'] = meta['key']
            metrics['ref_source'] = ref_source
            metrics['engine_source'] = eng_source
            results.append(metrics)
            med_s = f'{metrics["median_signed_E"]:+7.3f}' if metrics['median_signed_E'] is not None else '    N/A'
            p95_s = f'{metrics["p95_abs_E"]:7.3f}' if metrics['p95_abs_E'] is not None else '    N/A'
            ssim_s = f'{metrics["ssim"]:7.4f}' if metrics['ssim'] is not None else '    N/A'
            print(
                f'{name:28s} {metrics["status"]:7s} {ref_source:4s} '
                f'{med_s} {p95_s} {ssim_s} {metrics["mae_srgb"]:8.5f} {metrics["psnr_srgb"]:7.2f} '
                f'{",".join(metrics["flags"]) or "-"}'
            )
        except Exception as exc:
            print(f'{name:28s} {"ERROR":7s} {"-":4s} {"-":>7s} {"-":>7s} {"-":>7s} {"-":>8s} {"-":>7s} {exc}')
            results.append({'model': name, 'status': 'ERROR', 'error': str(exc)})

    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps({'schema': 'a200-conformance-score/2', 'results': results}, indent=2) + '\n')

    if args.strict:
        if not results:
            print('STRICT ERROR: no models scored (empty coverage)', file=sys.stderr)
            return 1
        if any(r.get('status') != 'PASS' for r in results):
            return 1
    return 0


if __name__ == '__main__':
    sys.exit(main())
