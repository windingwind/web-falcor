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
import html
import json
import os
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


def write_eye_page(
    renders_dir: Path,
    score: Mapping[str, Any] | None = None,
    *,
    out_path: Path | None = None,
    ref_images: Sequence[Path | str] | None = None,
) -> Path:
    """Write a simple offline eye.html (Reference | Start | Submission | Answer on held-out views) next to score.json."""
    manifest = json.loads((renders_dir / "renders.json").read_text(encoding="utf-8"))
    target = (out_path or (renders_dir / "eye.html")).resolve()
    out_dir = target.parent
    programs = manifest.get("programs", {})

    def _index(name: str) -> dict[tuple[int, int], Mapping[str, Any]]:
        return {(int(i["view"]), int(i["frame"])): i for i in programs.get(name, {}).get("images", [])}

    start_map, sub_map, ans_map = _index("start"), _index("submitted"), _index("answer")
    keys = sorted(set(ans_map) | set(start_map) | set(sub_map))

    def _rel(p: Path | str | None) -> str | None:
        if p is None:
            return None
        abs_p = Path(p) if Path(p).is_absolute() else (renders_dir / p)
        return os.path.relpath(abs_p.resolve(), out_dir).replace("\\", "/")

    refs = [_rel(p) for p in (ref_images or [])]
    runnable = bool(score.get("runnable")) if score is not None else bool(programs.get("submitted", {}).get("runnable"))
    status_badge = (
        '<span class="ok">RUNNABLE</span>' if runnable else '<span class="rej">REJECTED / NOT RUNNABLE</span>'
    )
    errors = list(score.get("errors", [])) if score is not None else list(programs.get("submitted", {}).get("errors", []))
    err_html = (
        f'<div class="errors"><strong>Submission errors:</strong> {html.escape(" | ".join(str(e) for e in errors))}</div>'
        if errors
        else ""
    )

    def _fmt(v: Any) -> str:
        return f"{v:.4f}" if isinstance(v, (int, float)) else "—"

    def _cell(label: str, src: str | None, fallback: str) -> str:
        if not src:
            return f'<td class="cell missing"><div class="badge">{html.escape(fallback)}</div><div class="cap">{html.escape(label)}</div></td>'
        return f'<td class="cell"><img src="{html.escape(src)}" alt="{html.escape(label)}" loading="lazy" /><div class="cap">{html.escape(label)}</div></td>'

    rows: list[str] = []
    for idx, (view, frame) in enumerate(keys):
        ref_src = refs[min(idx, len(refs) - 1)] if refs else None
        s_img = start_map.get((view, frame))
        u_img = sub_map.get((view, frame))
        a_img = ans_map.get((view, frame))
        rows.append(
            f"<tr><th class=\"rowhdr\">view {view}<br/>frame {frame}</th>"
            + _cell("Reference", ref_src, "No ref supplied")
            + _cell("Start", _rel(s_img["path"]) if s_img else None, "Missing start")
            + _cell(
                "Submission",
                _rel(u_img["path"]) if (runnable and u_img) else None,
                "Missing submission" if runnable else "REJECTED / NOT RUNNABLE",
            )
            + _cell("Answer", _rel(a_img["path"]) if a_img else None, "Missing answer")
            + "</tr>"
        )

    d_sub = (score or {}).get("d_submitted") or {}
    d_base = (score or {}).get("d_base") or {}
    proj_id = html.escape(str(manifest.get("projectId", "")))
    rnd = html.escape(str((manifest.get("snapshot") or {}).get("round", "—")))
    doc = f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8" />
<title>Eye check — {proj_id}</title>
<style>
  body {{ font-family: system-ui, -apple-system, sans-serif; margin: 20px; background: #111; color: #eee; }}
  h1 {{ margin: 0 0 8px; font-size: 20px; }}
  .meta {{ display: flex; flex-wrap: wrap; gap: 14px; font-size: 13px; color: #ccc; margin-bottom: 14px; }}
  .ok {{ background: #1b5e20; color: #fff; padding: 2px 8px; border-radius: 4px; font-weight: 600; }}
  .rej {{ background: #b71c1c; color: #fff; padding: 2px 8px; border-radius: 4px; font-weight: 600; }}
  .errors {{ background: #3b1212; border: 1px solid #b71c1c; padding: 8px 12px; border-radius: 4px; margin-bottom: 14px; font-size: 13px; }}
  table {{ border-collapse: collapse; width: 100%; }}
  th, td {{ border: 1px solid #2b2b2b; padding: 8px; text-align: center; vertical-align: top; }}
  thead th {{ background: #1c1c1c; font-size: 13px; }}
  .rowhdr {{ background: #181818; font-size: 12px; width: 88px; }}
  .cell img {{ max-width: 256px; max-height: 256px; image-rendering: pixelated; display: block; margin: 0 auto; background: #000; }}
  .cap {{ margin-top: 4px; font-size: 11px; color: #aaa; }}
  .missing .badge {{ display: inline-block; margin: 48px 0; padding: 6px 10px; border: 1px dashed #666; color: #f88; font-size: 12px; }}
</style>
</head>
<body>
  <h1>{proj_id} {status_badge}</h1>
  <div class="meta">
    <span><strong>Round:</strong> {rnd}</span>
    <span><strong>Effect score:</strong> {_fmt((score or {}).get("effect_score"))}</span>
    <span><strong>Start score:</strong> {_fmt((score or {}).get("start_score"))}</span>
    <span><strong>Accumulate:</strong> {html.escape(str(manifest.get("accumulate", "—")))}</span>
    <span><strong>d_submitted (LPIPS/FLIP):</strong> {_fmt(d_sub.get("lpips"))} / {_fmt(d_sub.get("flip"))}</span>
    <span><strong>d_base (LPIPS/FLIP):</strong> {_fmt(d_base.get("lpips"))} / {_fmt(d_base.get("flip"))}</span>
    <span><strong>Non-finite px:</strong> {html.escape(str((score or {}).get("non_finite_pixels", 0)))}</span>
  </div>
  {err_html}
  <table>
    <thead>
      <tr><th>Held-out</th><th>Reference</th><th>Start</th><th>Submission</th><th>Answer</th></tr>
    </thead>
    <tbody>
{"".join(rows)}
    </tbody>
  </table>
</body>
</html>
"""
    target.write_text(doc, encoding="utf-8")
    return target


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--renders", type=Path, required=True)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--eye-out", type=Path, help="Optional eye.html path (default: next to --out)")
    parser.add_argument("--ref", action="append", type=Path, default=[], help="Optional reference image(s) for eye.html")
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
    score_out = args.out or args.renders / "score.json"
    score_out.write_text(json.dumps(result, indent=2) + "\n")
    eye_out = args.eye_out or score_out.with_name("eye.html")
    write_eye_page(args.renders, result, out_path=eye_out, ref_images=args.ref)
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
