"""A464: D146 effect score from a rendered scoring set (`score-render.ts` output).

    python3 v2r/project/score_d146.py --renders OUT [--out OUT/score.json]

Needs the v2rh package (the pinned effect-score/3 module and the LPIPS/FLIP backend) on PYTHONPATH.

What it computes (all of it from the pinned `v2rh.stack2.effect_score`, nothing re-implemented):
- distance of every program to the ANSWER render, mean over the held-out views and frames (LPIPS, LDR-FLIP);
- d_base: base (or start) vs answer; d_seed: the answer re-rendered, vs answer (replay control; 0 for a deterministic item);
- S = effect_score of the submitted snapshot (image family; there is no response-gain control in D146 yet);
- the start program scored the same way: the item is dropped when S_start >= 0.9 or no metric has headroom.
A submitted program that failed to render, or has a NaN/Inf pixel, scores 0 and is reported as not runnable.
Accumulation (A471, the old v2rh score/protocol.py + convergence.py): scoring renders run `accumulate` graph executions
per frame (scoring.json, default 512). With `score-render.ts --convergence` the answer is also rendered at 512 and 2048
and `convergence` in the result says which count the item should be scored with: 2048 when the two differ by
>= 0.005 LPIPS (the old rule), else 512.
Half-strength and wrong-location controls are not used yet, so the validity check is the headroom check alone.
"""
from __future__ import annotations

import argparse
import json
import statistics
import sys
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

Distances = Mapping[str, float]
DistanceFn = Callable[[Any, Any], Distances]
METRICS = ("lpips", "flip")
CONVERGENCE_LPIPS = 0.005


def mean_distances(answer: Sequence[Any], other: Sequence[Any], distance: DistanceFn) -> dict[str, float]:
    """Mean over the paired images (one per view and frame) of each metric."""
    if len(answer) != len(other) or not answer:
        raise ValueError("answer and program renders must be paired and non-empty")
    rows = [distance(a, b) for a, b in zip(answer, other, strict=True)]
    return {m: statistics.fmean(r[m] for r in rows) for m in METRICS}


def score_set(
    item_id: str,
    d_base: Distances,
    d_seed: Distances,
    d_start: Distances,
    d_submitted: Distances | None,
    start_valid_max: float,
    es: Any,
) -> dict[str, Any]:
    """The score record from the five distance sets. `es` is the pinned effect_score module."""
    metrics = {
        m: es.metric_constants(d_base[m], [d_seed[m]], 0.0, None, None, half_defined=False, tolerance=es.replay_tolerance(m))
        for m in METRICS
    }
    item = es.ItemConstants(item_id, es.FIXED_SEED, "d146", metrics)
    start = es.effect_score(item, es.EpisodeMetrics(runnable=True, distances=dict(d_start)))
    submitted = (
        es.effect_score(item, es.EpisodeMetrics(runnable=True, distances=dict(d_submitted)))
        if d_submitted is not None
        else es.effect_score(item, es.EpisodeMetrics(runnable=False))
    )
    counted = [m for m, c in metrics.items() if c.valid]
    reasons = {m: list(c.reasons) for m, c in metrics.items() if not c.valid}
    dropped = None
    if not counted:
        dropped = "no_headroom"
    elif start.score >= start_valid_max:
        dropped = "start_score_too_high"
    return {
        "scorer": es.VERSION,
        "effect_score": submitted.score,
        "parts": dict(submitted.parts),
        "start_score": start.score,
        "item_valid": dropped is None,
        "item_dropped_reason": dropped,
        "metrics_dropped": reasons,
        "d_base": dict(d_base),
        "d_seed": dict(d_seed),
        "d_start": dict(d_start),
        "d_submitted": dict(d_submitted) if d_submitted is not None else None,
    }


def convergence_record(conv: Mapping[str, Any], distance: DistanceFn, read: Callable[[Path], Any], root: Path) -> dict[str, Any]:
    """The answer at the low vs the high accumulation count, and the count the item should be scored with."""
    low, high = conv["low"], conv["high"]
    lpips = float(distance(read(root / high["path"]), read(root / low["path"]))["lpips"])
    return {
        "accumulate_low": low["accumulate"],
        "accumulate_high": high["accumulate"],
        "lpips": lpips,
        "threshold": CONVERGENCE_LPIPS,
        "recommended_accumulate": high["accumulate"] if lpips >= CONVERGENCE_LPIPS else low["accumulate"],
    }


def _load_png_set(root: Path, images: Sequence[Mapping[str, Any]], read: Callable[[Path], Any]) -> list[Any]:
    return [read(root / i["path"]) for i in sorted(images, key=lambda i: (i["view"], i["frame"]))]


def score_renders(renders_dir: Path, distance: DistanceFn, read: Callable[[Path], Any], es: Any) -> dict[str, Any]:
    manifest = json.loads((renders_dir / "renders.json").read_text())
    if manifest.get("scorer") != es.VERSION:
        raise ValueError(f"renders were made for {manifest.get('scorer')}, scorer is {es.VERSION}")
    programs = manifest["programs"]
    for name in ("answer", "answer_replay", "start"):
        if not programs.get(name, {}).get("runnable"):
            raise ValueError(f"the item's own '{name}' program did not render: {programs.get(name, {}).get('errors')}")
    answer = _load_png_set(renders_dir, programs["answer"]["images"], read)

    def dist(name: str) -> dict[str, float]:
        return mean_distances(answer, _load_png_set(renders_dir, programs[name]["images"], read), distance)

    sub = programs.get("submitted", {})
    non_finite = sum(i["nonFinite"] for i in sub.get("images", []))
    runnable = bool(sub.get("runnable")) and non_finite == 0
    d_base = dist("base" if "base" in programs else "start")
    record = score_set(
        manifest["projectId"],
        d_base,
        dist("answer_replay"),
        dist("start"),
        dist("submitted") if runnable else None,
        float(manifest["startValidMax"]),
        es,
    )
    convergence = convergence_record(manifest["convergence"], distance, read, renders_dir) if "convergence" in manifest else None
    return {
        **record,
        "accumulate": manifest.get("accumulate"),
        **({"convergence": convergence} if convergence else {}),
        "runnable": runnable,
        "non_finite_pixels": non_finite,
        "errors": sub.get("errors", []),
        "snapshot": manifest["snapshot"],
        "program_sha256": {k: v["sha256"] for k, v in programs.items()},
        "bundle_sha256": manifest["bundleSha256"],
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--renders", type=Path, required=True)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args(argv)
    from v2rh.stack2 import effect_score as es
    from v2rh.stack2.metrics.backend import BatchedImageMetrics
    import numpy as np
    from PIL import Image

    def read_png(path: Path) -> Any:
        """An 8-bit RGB PNG as float32 display values in [0, 1] (as v2rh.stack2.metrics.pairs.read_png)."""
        return np.asarray(Image.open(path).convert("RGB"), np.float32) / 255.0

    metrics = BatchedImageMetrics()

    def distance(reference: Any, prediction: Any) -> Distances:
        d = metrics.distance(reference, prediction)
        return {"lpips": float(d.lpips), "flip": float(d.flip)}

    result = score_renders(args.renders, distance, read_png, es)
    (args.out or args.renders / "score.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
