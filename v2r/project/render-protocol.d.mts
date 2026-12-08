export const kSolveAccumulate: number;
export const kPreviewAccumulate: number;
export const kScoreAccumulate: number;
export const kScoreRetryAccumulate: number;
export const kConvergenceLpips: number;
export const kMaxAccumulate: number;
export const kMaxSequenceFrames: number;
export const kMaxWarmupFrames: number;

export interface SequenceSpec {
    /** First output frame (inclusive). */
    readonly first: number;
    /** Last output frame (inclusive). */
    readonly last: number;
    /** Frames stepped before `first` without readback (clamped at frame 0). */
    readonly warmup: number;
}

export interface SequenceStep {
    readonly frameIndex: number;
    /** True for warm-up frames: stepped, not read back. */
    readonly warm: boolean;
}

export function parseAccumulate(raw: unknown, fallback: number, label?: string): number;
export function parseSequence(raw: unknown, label?: string): SequenceSpec;
export function parseFrameRange(text: string): { first: number; last: number };
export function sequenceSteps(spec: SequenceSpec): SequenceStep[];
export function effectiveWarmup(spec: SequenceSpec): number;
