import { validatePhysicsStep, type FixedStepTimeline } from "./FixedStepTimeline.js";

/** Bounded replay from the initial state. Step zero is reserved for the graph's initial parameters. */
export const kMaximumPhysicsStep = 3600;

export function boundedPhysicsStep(step: number, minimum = 0): number {
    if (validatePhysicsStep(step) < minimum || step > kMaximumPhysicsStep) {
        throw new Error(`Physics step must be in [${minimum}, ${kMaximumPhysicsStep}].`);
    }
    return step;
}

/** Append-only event log. Events at a shared step are applied in submission order. */
export class PhysicsActions<Action> {
    private readonly mEvents = new Map<number, Action[]>();
    private mCount = 0;

    constructor(private readonly mTimeline: FixedStepTimeline) {}

    add(step: number, action: Action): void {
        boundedPhysicsStep(step, 1);
        if (this.mCount >= 512) throw new Error("A sequence may contain at most 512 actions per pass.");
        const events = this.mEvents.get(step) ?? [];
        events.push(action);
        this.mEvents.set(step, events);
        this.mCount++;
        const completed = this.mTimeline.completedStep;
        if (completed !== null && step <= completed) this.mTimeline.invalidate();
    }

    at(step: number): readonly Action[] {
        return this.mEvents.get(step) ?? [];
    }
}

export function readAction(value: unknown): Record<string, unknown> {
    if (!value || typeof value !== "object" || Array.isArray(value))
        throw new Error("Expected a physics action object.");
    return value as Record<string, unknown>;
}
