/** Tracks a fixed-step solver independently of render calls and camera history. */

/** Rejects indices that cannot identify a single, nonnegative simulation step. */
export function validatePhysicsStep(step: number): number {
    if (!Number.isSafeInteger(step) || step < 0) {
        throw new Error("Physics step must be a nonnegative safe integer.");
    }
    return step;
}

/** Maps scene time to the latest completed step, with step zero as the initial state. */
export function physicsStepAtTime(seconds: number, stepSeconds: number): number {
    if (!Number.isFinite(seconds) || !Number.isFinite(stepSeconds) || stepSeconds <= 0) {
        throw new Error("Physics time must be finite and the fixed time step must be positive.");
    }
    const steps = Math.max(0, seconds / stepSeconds);
    // Arithmetic on seconds can land just below an integer (for example at frame 31 at 60 Hz).
    const nearest = Math.round(steps);
    const step = Math.abs(steps - nearest) <= Number.EPSILON * Math.max(1, steps) ? nearest : Math.floor(steps);
    return validatePhysicsStep(step);
}

/** A render pass that can sample an absolute physics step as well as scene time. */
export interface PhysicsStepPass {
    /** The duration of one complete step, in seconds, for a shared-clock graph. */
    readonly physicsStepSeconds?: number;
    /** Selects the state to render on the next execution without changing the scene's camera or time. */
    setPhysicsStep(step: number): void;
}

/** Replays missing steps in order and reinitializes when a seek crosses backwards. */
export class FixedStepTimeline {
    private mCompletedStep: number | null = null;

    /** The current state, or null when the next sample must initialize the solver. */
    get completedStep(): number | null {
        return this.mCompletedStep;
    }

    /** Invalidates the state after an external change to the initial state or past events. */
    invalidate(): void {
        this.mCompletedStep = null;
    }

    /**
     * Establishes the requested state. Reset writes state zero; advance receives the destination step.
     * A duplicate sample submits no work. A failed callback leaves the timeline invalidated.
     */
    advanceTo(target: number, reset: () => void, advance: (step: number) => void): void {
        validatePhysicsStep(target);
        try {
            let current = this.mCompletedStep;
            if (current === null || target < current) {
                reset();
                current = 0;
            }
            for (let step = current + 1; step <= target; step++) {
                advance(step);
            }
            this.mCompletedStep = target;
        } catch (error) {
            this.invalidate();
            throw error;
        }
    }
}
