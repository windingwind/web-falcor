/**
 * Eye-check HTML page generator for scored runs: Reference | Start | Submission | Answer on held-out views.
 *
 * Writes a self-contained `eye.html` right next to `score.json` with relative image paths so reviewers can
 * visually inspect every scored run offline.
 */
import { writeFileSync } from "node:fs";
import { dirname, relative, resolve } from "node:path";
import type { RenderedImage, RendersManifest } from "./scoring.js";

export interface EyePageScoreSummary {
    readonly effect_score?: number;
    readonly start_score?: number;
    readonly runnable?: boolean;
    readonly item_valid?: boolean;
    readonly item_dropped_reason?: string | null;
    readonly non_finite_pixels?: number;
    readonly errors?: readonly string[];
    readonly d_base?: Readonly<Record<string, number>>;
    readonly d_start?: Readonly<Record<string, number>>;
    readonly d_submitted?: Readonly<Record<string, number>> | null;
}

export interface EyePageOptions {
    readonly rendersDir: string;
    readonly manifest: RendersManifest;
    readonly score?: EyePageScoreSummary | null;
    /** Optional reference image paths (absolute or relative to `rendersDir`). */
    readonly refImages?: readonly string[];
    /** Output HTML path (defaults to `<rendersDir>/eye.html`). */
    readonly outPath?: string;
}

function escapeHtml(s: string): string {
    return s
        .replace(/&/g, "&amp;")
        .replace(/</g, "&lt;")
        .replace(/>/g, "&gt;")
        .replace(/"/g, "&quot;");
}

function fmtNum(v: unknown, digits = 4): string {
    return typeof v === "number" && Number.isFinite(v) ? v.toFixed(digits) : "—";
}

function toRelImg(fromDir: string, rendersDir: string, imgPath: string): string {
    const abs = resolve(rendersDir, imgPath);
    return relative(fromDir, abs).replace(/\\/g, "/");
}

function imgCell(label: string, relSrc: string | null, fallbackText: string): string {
    if (!relSrc) {
        return `<td class="cell missing"><div class="badge">${escapeHtml(fallbackText)}</div><div class="cap">${escapeHtml(label)}</div></td>`;
    }
    return `<td class="cell"><img src="${escapeHtml(relSrc)}" alt="${escapeHtml(label)}" loading="lazy" /><div class="cap">${escapeHtml(label)}</div></td>`;
}

export function buildEyePageHtml(options: EyePageOptions): string {
    const rendersDir = resolve(options.rendersDir);
    const outPath = resolve(options.outPath ?? resolve(rendersDir, "eye.html"));
    const outDir = dirname(outPath);
    const { manifest, score } = options;

    const indexImages = (imgs: readonly RenderedImage[] | undefined): Map<string, RenderedImage> => {
        const m = new Map<string, RenderedImage>();
        for (const img of imgs ?? []) m.set(`${img.view}:${img.frame}`, img);
        return m;
    };

    const startMap = indexImages(manifest.programs.start?.images);
    const subMap = indexImages(manifest.programs.submitted?.images);
    const ansMap = indexImages(manifest.programs.answer?.images);

    const keys = [...new Set([...ansMap.keys(), ...startMap.keys(), ...subMap.keys()])].sort((a, b) => {
        const [av, af] = a.split(":").map(Number);
        const [bv, bf] = b.split(":").map(Number);
        return (av ?? 0) - (bv ?? 0) || (af ?? 0) - (bf ?? 0);
    });

    const refPaths = (options.refImages ?? []).map((p) => toRelImg(outDir, rendersDir, p));
    const runnable = score ? Boolean(score.runnable) : Boolean(manifest.programs.submitted?.runnable);
    const statusBadge = runnable
        ? `<span class="ok">RUNNABLE</span>`
        : `<span class="rej">REJECTED / NOT RUNNABLE</span>`;

    const errors = score?.errors ?? manifest.programs.submitted?.errors ?? [];
    const errorHtml =
        errors.length > 0
            ? `<div class="errors"><strong>Submission errors:</strong> ${escapeHtml(errors.join(" | "))}</div>`
            : "";

    const rowsHtml = keys
        .map((key, idx) => {
            const [viewStr, frameStr] = key.split(":");
            const refSrc = refPaths.length > 0 ? refPaths[Math.min(idx, refPaths.length - 1)]! : null;
            const startImg = startMap.get(key);
            const subImg = subMap.get(key);
            const ansImg = ansMap.get(key);
            return `<tr>
  <th class="rowhdr">view ${escapeHtml(viewStr ?? "0")}<br/>frame ${escapeHtml(frameStr ?? "0")}</th>
  ${imgCell("Reference", refSrc, "No ref supplied")}
  ${imgCell("Start", startImg ? toRelImg(outDir, rendersDir, startImg.path) : null, "Missing start")}
  ${imgCell("Submission", runnable && subImg ? toRelImg(outDir, rendersDir, subImg.path) : null, runnable ? "Missing submission" : "REJECTED / NOT RUNNABLE")}
  ${imgCell("Answer", ansImg ? toRelImg(outDir, rendersDir, ansImg.path) : null, "Missing answer")}
</tr>`;
        })
        .join("\n");

    return `<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8" />
<title>Eye check — ${escapeHtml(manifest.projectId)}</title>
<style>
  body { font-family: system-ui, -apple-system, sans-serif; margin: 20px; background: #111; color: #eee; }
  h1 { margin: 0 0 8px; font-size: 20px; }
  .meta { display: flex; flex-wrap: wrap; gap: 14px; font-size: 13px; color: #ccc; margin-bottom: 14px; }
  .ok { background: #1b5e20; color: #fff; padding: 2px 8px; border-radius: 4px; font-weight: 600; }
  .rej { background: #b71c1c; color: #fff; padding: 2px 8px; border-radius: 4px; font-weight: 600; }
  .errors { background: #3b1212; border: 1px solid #b71c1c; padding: 8px 12px; border-radius: 4px; margin-bottom: 14px; font-size: 13px; }
  table { border-collapse: collapse; width: 100%; }
  th, td { border: 1px solid #2b2b2b; padding: 8px; text-align: center; vertical-align: top; }
  thead th { background: #1c1c1c; font-size: 13px; }
  .rowhdr { background: #181818; font-size: 12px; width: 88px; }
  .cell img { max-width: 256px; max-height: 256px; image-rendering: pixelated; display: block; margin: 0 auto; background: #000; }
  .cap { margin-top: 4px; font-size: 11px; color: #aaa; }
  .missing .badge { display: inline-block; margin: 48px 0; padding: 6px 10px; border: 1px dashed #666; color: #f88; font-size: 12px; }
</style>
</head>
<body>
  <h1>${escapeHtml(manifest.projectId)} ${statusBadge}</h1>
  <div class="meta">
    <span><strong>Round:</strong> ${escapeHtml(manifest.snapshot.round ?? "—")}</span>
    <span><strong>Effect score:</strong> ${fmtNum(score?.effect_score, 4)}</span>
    <span><strong>Start score:</strong> ${fmtNum(score?.start_score, 4)}</span>
    <span><strong>Accumulate:</strong> ${escapeHtml(String(manifest.accumulate ?? "—"))}</span>
    <span><strong>d_submitted (LPIPS/FLIP):</strong> ${fmtNum(score?.d_submitted?.["lpips"])} / ${fmtNum(score?.d_submitted?.["flip"])}</span>
    <span><strong>d_base (LPIPS/FLIP):</strong> ${fmtNum(score?.d_base?.["lpips"])} / ${fmtNum(score?.d_base?.["flip"])}</span>
    <span><strong>Non-finite px:</strong> ${escapeHtml(String(score?.non_finite_pixels ?? 0))}</span>
  </div>
  ${errorHtml}
  <table>
    <thead>
      <tr><th>Held-out</th><th>Reference</th><th>Start</th><th>Submission</th><th>Answer</th></tr>
    </thead>
    <tbody>
${rowsHtml}
    </tbody>
  </table>
</body>
</html>
`;
}

export function writeEyePage(options: EyePageOptions): string {
    const outPath = resolve(options.outPath ?? resolve(options.rendersDir, "eye.html"));
    writeFileSync(outPath, buildEyePageHtml({ ...options, outPath }), "utf8");
    return outPath;
}
