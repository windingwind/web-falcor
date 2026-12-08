/**
 * Picture checks and the multi-frame contact sheet of a D146 `run`.
 *
 * Ported from the old harness (v2rh `render/feedback.py` degenerate_fractions): a view that is (almost) all black or
 * all saturated tells the agent its program renders nothing useful. The checks only warn: they never change `ok`,
 * and they are computed from the agent's own output pixels (no reference, no scoring).
 */

/** A frame is flagged when at least this fraction of its pixels is black / saturated (the old DEGENERATE_PIXEL_FRACTION). */
export const kDegenerateFraction = 0.97;
const kBlackLevel = 1 / 255;
const kSaturatedLevel = 254 / 255;

/** Fractions of black, over-exposed and non-finite pixels of an RGBA float image (non-finite pixels count in no other class). */
export function pictureChecks(f32, width, height) {
    const pixels = Math.max(1, width * height);
    let black = 0, saturated = 0, nonFinite = 0;
    for (let i = 0; i + 3 < f32.length; i += 4) {
        const r = f32[i], g = f32[i + 1], b = f32[i + 2];
        if (!Number.isFinite(r) || !Number.isFinite(g) || !Number.isFinite(b)) { nonFinite++; continue; }
        if (r <= kBlackLevel && g <= kBlackLevel && b <= kBlackLevel) black++;
        else if (r >= kSaturatedLevel && g >= kSaturatedLevel && b >= kSaturatedLevel) saturated++;
    }
    return { blackFraction: black / pixels, overexposedFraction: saturated / pixels, nonFiniteFraction: nonFinite / pixels };
}

/** Warnings of one image's checks: [{code, output, frame?, fraction, text}] (empty when the picture is fine). */
export function pictureWarnings(output, checks, frameIndex) {
    const at = frameIndex === undefined ? "" : ` at frame ${frameIndex}`;
    const base = frameIndex === undefined ? { output } : { output, frame: frameIndex };
    const warnings = [];
    if (checks.nonFiniteFraction > 0) {
        warnings.push({ code: "NAN_PIXELS", ...base, fraction: checks.nonFiniteFraction,
            text: `${output}${at}: ${(checks.nonFiniteFraction * 100).toFixed(2)}% of the pixels are NaN or Inf.` });
    }
    if (checks.blackFraction >= kDegenerateFraction) {
        warnings.push({ code: "BLACK_IMAGE", ...base, fraction: checks.blackFraction,
            text: `${output}${at}: ${(checks.blackFraction * 100).toFixed(1)}% of the pixels are black; the graph renders (almost) nothing.` });
    }
    if (checks.overexposedFraction >= kDegenerateFraction) {
        warnings.push({ code: "OVEREXPOSED_IMAGE", ...base, fraction: checks.overexposedFraction,
            text: `${output}${at}: ${(checks.overexposedFraction * 100).toFixed(1)}% of the pixels are saturated white; lower the exposure.` });
    }
    return warnings;
}

/** Largest width of a contact sheet; wider grids are box-downscaled by an integer factor. */
export const kSheetMaxWidth = 2048;

/** Lays equally sized RGBA float frames out in a grid of `columns` (row major) and returns {f32, width, height, columns, scale}. */
export function buildContactSheet(frames, width, height, columns) {
    if (frames.length === 0) throw new Error("A contact sheet needs at least one frame.");
    const cols = Math.max(1, Math.min(columns ?? Math.min(frames.length, 4), frames.length));
    const rows = Math.ceil(frames.length / cols);
    const scale = Math.max(1, Math.ceil((cols * width) / kSheetMaxWidth));
    const cw = Math.floor(width / scale), ch = Math.floor(height / scale);
    const sheetW = cols * cw, sheetH = rows * ch;
    const sheet = new Float32Array(sheetW * sheetH * 4);
    for (let n = 0; n < frames.length; n++) {
        const src = frames[n];
        const ox = (n % cols) * cw, oy = Math.floor(n / cols) * ch;
        for (let y = 0; y < ch; y++) {
            for (let x = 0; x < cw; x++) {
                const acc = [0, 0, 0];
                for (let dy = 0; dy < scale; dy++) {
                    for (let dx = 0; dx < scale; dx++) {
                        const s = ((y * scale + dy) * width + (x * scale + dx)) * 4;
                        for (let c = 0; c < 3; c++) {
                            const v = src[s + c];
                            acc[c] += Number.isFinite(v) ? v : 0;
                        }
                    }
                }
                const d = ((oy + y) * sheetW + (ox + x)) * 4;
                const k = scale * scale;
                sheet[d] = acc[0] / k; sheet[d + 1] = acc[1] / k; sheet[d + 2] = acc[2] / k; sheet[d + 3] = 1;
            }
        }
    }
    return { f32: sheet, width: sheetW, height: sheetH, columns: cols, scale };
}
