"""A464: score_d146 maths against the pinned effect-score/3 module, with injected distances (no torch, no GPU).

Run: PYTHONPATH=<dir containing v2rh> python3 -m pytest v2r/project/test_score_d146.py
"""
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent))
import score_d146 as sd  # noqa: E402

es = pytest.importorskip("v2rh.stack2.effect_score")

BASE = {"lpips": 0.30, "flip": 0.12}
SEED = {"lpips": 0.0, "flip": 0.0}


def rec(start, sub, valid_max=0.9, base=BASE):
    return sd.score_set("t", base, SEED, start, sub, valid_max, es)


def test_answer_scores_one_and_base_scores_zero():
    assert rec(BASE, SEED)["effect_score"] == pytest.approx(1.0)
    assert rec(BASE, BASE)["effect_score"] == pytest.approx(0.0)
    assert rec(BASE, {"lpips": 0.15, "flip": 0.06})["effect_score"] == pytest.approx(0.5, abs=0.01)


def test_unrunnable_submission_scores_zero():
    r = rec(BASE, None)
    assert r["effect_score"] == 0.0 and r["d_submitted"] is None


def test_item_dropped_when_start_already_scores_high():
    r = rec({"lpips": 0.02, "flip": 0.01}, SEED)
    assert r["start_score"] >= 0.9 and not r["item_valid"] and r["item_dropped_reason"] == "start_score_too_high"
    assert rec(BASE, SEED)["item_valid"]


def test_no_headroom_drops_item():
    r = rec(BASE, SEED, base={"lpips": 0.0003, "flip": 0.001})
    assert r["item_dropped_reason"] == "no_headroom"


def test_nonfinite_submission_is_not_runnable(tmp_path):
    def png(name):
        (tmp_path / name).write_bytes(b"x")
    for n in ("a", "r", "s", "b", "u"):
        png(f"{n}.png")
    prog = lambda f, nf=0: {"runnable": True, "sha256": "h", "errors": [], "images": [{"view": 0, "frame": 0, "path": f, "nonFinite": nf}]}
    (tmp_path / "renders.json").write_text(json.dumps({
        "scorer": es.VERSION, "projectId": "t", "startValidMax": 0.9, "bundleSha256": "b",
        "snapshot": {"source": "snapshot", "round": "r01"},
        "programs": {"answer": prog("a.png"), "answer_replay": prog("r.png"), "start": prog("s.png"),
                     "base": prog("b.png"), "submitted": prog("u.png", nf=3)},
    }))
    table = {"a.png": 0.0, "r.png": 0.0, "s.png": 1.0, "b.png": 1.0, "u.png": 0.0}
    out = sd.score_renders(tmp_path, lambda a, b: {"lpips": 0.3 * b, "flip": 0.12 * b}, lambda p: table[p.name], es)
    assert out["runnable"] is False and out["effect_score"] == 0.0 and out["non_finite_pixels"] == 3


def test_convergence_recommends_the_count(tmp_path):
    conv = {"low": {"accumulate": 512, "path": "lo.png"}, "high": {"accumulate": 2048, "path": "hi.png"}}
    for value, want in ((0.004, 512), (0.005, 2048), (0.2, 2048)):
        r = sd.convergence_record(conv, lambda a, b: {"lpips": value, "flip": 0.0}, lambda p: p.name, tmp_path)
        assert r["recommended_accumulate"] == want and r["lpips"] == value and r["threshold"] == 0.005


def test_constant_paste_cheat_scores_zero_and_eye_page_renders(tmp_path):
    # A constant-color or reference-pasting program that matches worse than start on held-out views scores <= 0.
    cheat_rec = rec(BASE, {"lpips": 0.45, "flip": 0.20})
    assert cheat_rec["effect_score"] <= 0.0

    # Eye page renders all 4 columns (Reference, Start, Submission, Answer) and marks rejected runs cleanly.
    prog = lambda f: {"runnable": True, "sha256": "h", "errors": [], "images": [{"view": 0, "frame": 0, "path": f, "nonFinite": 0}]}
    (tmp_path / "renders.json").write_text(json.dumps({
        "scorer": es.VERSION, "projectId": "p01_grade", "startValidMax": 0.9, "bundleSha256": "b",
        "accumulate": 512,
        "snapshot": {"source": "snapshot", "round": "r00"},
        "programs": {"answer": prog("ans.png"), "answer_replay": prog("ans.png"), "start": prog("start.png"),
                     "submitted": prog("sub.png")},
    }))
    eye = sd.write_eye_page(
        tmp_path,
        {"effect_score": 0.85, "start_score": 0.0, "runnable": True, "d_base": BASE, "d_submitted": {"lpips": 0.05, "flip": 0.02}},
        ref_images=[tmp_path / "ref.png"],
    )
    text = eye.read_text(encoding="utf-8")
    assert eye.name == "eye.html"
    for needle in ("p01_grade", "RUNNABLE", "0.8500", "ref.png", "start.png", "sub.png", "ans.png"):
        assert needle in text

    rej_eye = sd.write_eye_page(
        tmp_path,
        {"effect_score": 0.0, "runnable": False, "errors": ["preview round rejected"]},
        out_path=tmp_path / "eye_rej.html",
    )
    rej_text = rej_eye.read_text(encoding="utf-8")
    assert "REJECTED / NOT RUNNABLE" in rej_text and "preview round rejected" in rej_text
