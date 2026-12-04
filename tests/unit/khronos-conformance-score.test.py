#!/usr/bin/env python3
"""Unit tests for A200 Khronos conformance scorer and doc render recipe."""
from __future__ import annotations

import importlib.util
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
SCORER_PATH = REPO_ROOT / 'scripts' / 'khronos-conformance-score.py'
DOC_PATH = REPO_ROOT / 'docs' / 'khronos-conformance.md'


def load_scorer():
    spec = importlib.util.spec_from_file_location('khronos_conformance_score', SCORER_PATH)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def make_fixture(tmp: Path, mod):
    """Create a minimal TransmissionTest fixture with a distractor 0000... ref key."""
    model_name = 'TransmissionTest'
    logical_scene = 'khronos_TransmissionTest'
    pinned_key = mod.PINNED_REF_KEYS[model_name]

    # Minimal identity whose digest we can't match without exact original camera, so
    # test resolve_pinned_reference with a matching synthetic PINNED_REF_KEYS override
    # OR build a real identity and monkeypatch PINNED_REF_KEYS for unit isolation.
    identity = {
        'blender': '4.4.3',
        'camera': {'origin': [0, 0, 2], 'target': [0, 0, 0], 'up': [0, 1, 0], 'fov': 45.0, 'choice': 'authored'},
        'denoise': False,
        'environment': {'authored_environment': False, 'fallback_linear_rgb': [1.0, 1.0, 1.0], 'policy': 'default-env'},
        'resolution': [16, 16],
        'samples': 256,
        'source_sha256': 'a' * 64,
    }
    real_key = mod.key_for(identity)

    refs = tmp / 'refs'
    scene_dir = refs / logical_scene

    # Distractor entry that sorts BEFORE any pinned key
    distractor_dir = scene_dir / ('0' * 64)
    distractor_dir.mkdir(parents=True)
    distractor_meta = {
        'key': '0' * 64,
        'logical_scene': logical_scene,
        'identity': {**identity, 'samples': 16},
        'display_ev': 0.0,
    }
    (distractor_dir / 'metadata.json').write_text(json.dumps(distractor_meta))

    # Matching pinned entry (for both real_key and pinned_key tests)
    for k, ident in [(real_key, identity)]:
        d = scene_dir / k
        d.mkdir(parents=True)
        meta = {'key': k, 'logical_scene': logical_scene, 'identity': ident, 'display_ev': 0.0}
        (d / 'metadata.json').write_text(json.dumps(meta))
        img = np.full((16, 16, 3), 0.5, dtype=np.float32)
        np.savez_compressed(d / 'cycles.npz', linear=img)

    index_path = tmp / 'INDEX.json'
    index_path.write_text(json.dumps({
        'models': [{'name': model_name, 'logical_scene': logical_scene, 'category': 'glass/transmission'}]
    }))

    engine_dir = tmp / 'engine'
    engine_dir.mkdir()
    img = np.full((16, 16, 3), 0.5, dtype=np.float32)
    np.savez_compressed(engine_dir / f'{model_name}.npz', **{'Blend.dst': img})

    return index_path, refs, engine_dir, model_name, logical_scene, real_key, pinned_key


class TestKhronosConformanceScorer(unittest.TestCase):
    def test_strict_unknown_and_partial_models_fail(self):
        """Finding 1: --strict --models must fail non-zero and name any unknown model."""
        mod = load_scorer()
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            index_path, refs, engine_dir, model_name, _, _, _ = make_fixture(tmp, mod)

            # Case A: unknown model only -> empty coverage must exit non-zero and name the model
            proc_a = subprocess.run(
                [
                    sys.executable, str(SCORER_PATH),
                    '--index', str(index_path),
                    '--refs', str(refs),
                    '--engine', str(engine_dir),
                    '--models', 'NoSuchModel',
                    '--strict',
                ],
                capture_output=True, text=True,
            )
            self.assertNotEqual(proc_a.returncode, 0, f'Expected non-zero exit for unknown model, got 0:\n{proc_a.stdout}')
            self.assertIn('NoSuchModel', proc_a.stdout + proc_a.stderr)

            # Case B: known model + unknown model -> incomplete coverage must exit non-zero
            proc_b = subprocess.run(
                [
                    sys.executable, str(SCORER_PATH),
                    '--index', str(index_path),
                    '--refs', str(refs),
                    '--engine', str(engine_dir),
                    '--models', model_name, 'AnotherBogusModel',
                    '--strict',
                ],
                capture_output=True, text=True,
            )
            self.assertNotEqual(proc_b.returncode, 0, f'Expected non-zero exit for partial unknown model, got 0:\n{proc_b.stdout}')
            self.assertIn('AnotherBogusModel', proc_b.stdout + proc_b.stderr)

    def test_doc_recipe_uses_pinned_reference_not_iterdir(self):
        """Finding 2: render recipe must resolve and verify the same pinned reference as the scorer."""
        doc_text = DOC_PATH.read_text()
        self.assertNotIn('.iterdir()', doc_text, 'docs/khronos-conformance.md must not pick the first directory via .iterdir()')
        self.assertIn('resolve_pinned_reference', doc_text, 'docs/khronos-conformance.md must use resolve_pinned_reference')

        mod = load_scorer()
        self.assertTrue(
            hasattr(mod, 'resolve_pinned_reference'),
            'scripts/khronos-conformance-score.py must export resolve_pinned_reference',
        )
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            _, refs, _, model_name, logical_scene, real_key, _ = make_fixture(tmp, mod)
            orig_pin = mod.PINNED_REF_KEYS[model_name]
            try:
                mod.PINNED_REF_KEYS[model_name] = real_key
                ref_dir, meta = mod.resolve_pinned_reference(refs, model_name, logical_scene)
                self.assertEqual(ref_dir.name, real_key)
                self.assertEqual(meta['key'], real_key)
                self.assertEqual(meta['identity']['samples'], 256)
            finally:
                mod.PINNED_REF_KEYS[model_name] = orig_pin


if __name__ == '__main__':
    unittest.main()
