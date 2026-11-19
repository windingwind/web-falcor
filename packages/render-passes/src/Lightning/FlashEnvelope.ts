/** Shared explicit-time flash envelope for bolts, surface lights and cloud scattering. */

// Clean-room art controls: a fast first pulse followed by a weaker return pulse.
// Fractions are relative to the declared event duration, not frame count.
const kMinimumPeriod = 0.1;
const kMinimumDuration = 0.01;
const kMaximumDutyCycle = 0.45;
const kTailDuration = 1.5;
const kFirstDecay = 0.24;
const kReturnOffset = 0.45;
const kReturnStrength = 0.6;
const kReturnDecay = 0.16;

/** Return a bounded two-pulse flash with no accumulated simulation state. */
export function lightningFlash(time: number, period: number, duration: number, offset: number): number {
    const cycle = Math.max(period, kMinimumPeriod);
    const phase = ((time - offset) % cycle + cycle) % cycle;
    const width = Math.min(Math.max(duration, kMinimumDuration), cycle * kMaximumDutyCycle);
    if (phase >= width * kTailDuration) return 0;
    const first = Math.exp(-phase / (width * kFirstDecay));
    const second = phase >= width * kReturnOffset ? kReturnStrength * Math.exp(-(phase - width * kReturnOffset) / (width * kReturnDecay)) : 0;
    return Math.min(1, first + second);
}
