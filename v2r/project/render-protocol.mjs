/**
 * D146 render protocol: accumulation and frame sequences for `runProject`.
 *
 * Ported from the old harness (v2rh `score/protocol.py`, `score/convergence.py`, and the engine's beginSeq/stepSeq):
 *  - accumulation: a path-traced or TAA graph needs several executions of the same frame to converge, so the
 *    agent's `run` executes 16 frames per output (1 for `--preview`) and the scorer 512 (2048 when the answer at 512
 *    is still >= 0.005 LPIPS from its 2048-frame render). Counts are configurable (CLI flags, scoring.json).
 *  - sequence: `run --frames a..b` builds the graph once and steps `a..b` in order with the graph's history kept;
 *    `warmup` frames before `a` are stepped first and not read back.
 *
 * This file is the pure part (constants, request parsing, the frame list), shared with cli.mjs; the engine side is
 * render-run.ts.
 */
/** Accumulated frames of one agent `run` (the old protocol's solving-side count). */
export const kSolveAccumulate = 16;
/** `run --preview`. */
export const kPreviewAccumulate = 1;
/** Scoring side: path-traced items at 512 frames, or 2048 when 512 has not converged. */
export const kScoreAccumulate = 512;
export const kScoreRetryAccumulate = 2048;
/** The old convergence rule: 2048 when the 512-frame answer is still this far (LPIPS) from its 2048-frame render. */
export const kConvergenceLpips = 0.005;
export const kMaxAccumulate = 4096;
/** Output frames of one sequence (every frame comes back as float32 over the driver, so it is capped). */
export const kMaxSequenceFrames = 64;
export const kMaxWarmupFrames = 512;

/** `accumulate` of a run request: an integer in [1, kMaxAccumulate]; `undefined` keeps `fallback`. */
export function parseAccumulate(raw, fallback, label = "accumulate") {
    if (raw === undefined || raw === null) return fallback;
    if (typeof raw !== "number" || !Number.isInteger(raw) || raw < 1 || raw > kMaxAccumulate) {
        throw new Error(`${label} must be an integer in [1, ${kMaxAccumulate}]`);
    }
    return raw;
}

/** `{first, last, warmup}` of a sequence request. */
export function parseSequence(raw, label = "sequence") {
    if (typeof raw !== "object" || raw === null || Array.isArray(raw)) throw new Error(`${label} must be an object {first, last, warmup?}`);
    const o = raw;
    const known = new Set(["first", "last", "warmup"]);
    const unknown = Object.keys(o).filter((k) => !known.has(k));
    if (unknown.length > 0) throw new Error(`${label}: unknown key(s) ${unknown.join(", ")}`);
    const int = (v, name, min, max) => {
        if (typeof v !== "number" || !Number.isInteger(v) || v < min || v > max) throw new Error(`${label}.${name} must be an integer in [${min}, ${max}]`);
        return v;
    };
    const first = int(o["first"], "first", 0, 1_000_000);
    const last = int(o["last"], "last", first, 1_000_000);
    if (last - first + 1 > kMaxSequenceFrames) throw new Error(`${label}: at most ${kMaxSequenceFrames} output frames (got ${last - first + 1})`);
    const warmup = o["warmup"] === undefined ? 0 : int(o["warmup"], "warmup", 0, kMaxWarmupFrames);
    return { first, last, warmup };
}

/** Parses the CLI text `a..b` (or a single `a`) into first/last. */
export function parseFrameRange(text) {
    const m = /^(\d+)(?:\.\.(\d+))?$/.exec(text.trim());
    if (!m) throw new Error(`--frames expects 'a..b' (or a single frame), got '${text}'`);
    const first = Number(m[1]);
    const last = m[2] === undefined ? first : Number(m[2]);
    if (last < first) throw new Error(`--frames ${text}: the last frame is before the first`);
    return { first, last };
}

/** The frames a sequence steps, in order: warm-up frames first (clamped at 0), then the output frames. */
export function sequenceSteps(spec) {
    const steps = [];
    for (let f = Math.max(0, spec.first - spec.warmup); f < spec.first; f++) steps.push({ frameIndex: f, warm: true });
    for (let f = spec.first; f <= spec.last; f++) steps.push({ frameIndex: f, warm: false });
    return steps;
}

/** Warm-up frames actually stepped (`warmup` clamped by the start of the clip). */
export function effectiveWarmup(spec) {
    return Math.min(spec.warmup, spec.first);
}
