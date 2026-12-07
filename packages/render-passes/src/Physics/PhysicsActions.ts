import {
    FieldFlags,
    Properties,
    RenderData,
    RenderPassReflection,
    ResourceBindFlags,
    readFrameClockState,
    type PropertyValue,
} from "@web-falcor/falcor";
import { physicsStepAtTime, validatePhysicsStep, type FixedStepTimeline } from "./FixedStepTimeline.js";

/** Bounded replay from the initial state. Step zero is reserved for the graph's initial parameters. */
export const kMaximumPhysicsStep = 3600;
const kMaxActionCount = 512;

export function boundedPhysicsStep(step: number, minimum = 0): number {
    if (validatePhysicsStep(step) < minimum || step > kMaximumPhysicsStep) {
        throw new Error(`Physics step must be in [${minimum}, ${kMaximumPhysicsStep}].`);
    }
    return step;
}

export interface PhysicsActionSpec {
    readonly step: number;
    readonly value: Record<string, unknown>;
}

/** Declares the optional FrameClock/HitStopClock/MultiClockShutter input shared by stepped physics passes (A437). */
export function addPhysicsClockInput(reflection: RenderPassReflection): void {
    reflection
        .addInput("clock", "Optional FrameClock / HitStopClock / MultiClockShutter state (drives fixed physics step)")
        .bindFlags(ResourceBindFlags.ShaderResource)
        .flags(FieldFlags.Optional);
}

/** Resolves the target simulation step from the connected `clock` edge when present, else `fallbackStep`. */
export function resolvePhysicsStep(
    data: RenderData,
    passName: string,
    fallbackStep: number,
    stepSeconds: number,
): number {
    const clock = readFrameClockState(data, "clock", passName);
    if (!clock) return fallbackStep;
    return boundedPhysicsStep(physicsStepAtTime(clock.presentationTime, stepSeconds));
}

/** Splits an optional `actions` property out of `properties` before passing remaining keys to a pass settings reader. */
export function extractActionsProperty(properties: Properties): {
    hasActions: boolean;
    actionsRaw: unknown;
    rest: Properties;
} {
    const json = properties.toJSON();
    if (!Object.prototype.hasOwnProperty.call(json, "actions")) {
        return { hasActions: false, actionsRaw: undefined, rest: properties };
    }
    const { actions, ...restObj } = json;
    return {
        hasActions: true,
        actionsRaw: actions,
        rest: new Properties(restObj as Record<string, PropertyValue>),
    };
}

/** Validates an authored `actions` property array (`[{ step, value }]`) atomically before mutating solver state. */
export function parsePhysicsActionsProperty<Action>(
    passName: string,
    raw: unknown,
    parseValue: (value: unknown) => Action,
): { entries: { step: number; action: Action }[]; specs: PhysicsActionSpec[] } {
    if (!Array.isArray(raw)) {
        throw new Error(`${passName}: 'actions' must be an array of { step, value } entries.`);
    }
    if (raw.length > kMaxActionCount) {
        throw new Error(`${passName}: 'actions' may contain at most ${kMaxActionCount} entries.`);
    }
    const entries: { step: number; action: Action }[] = [];
    const specs: PhysicsActionSpec[] = [];
    for (let i = 0; i < raw.length; i++) {
        const item = raw[i];
        if (!item || typeof item !== "object" || Array.isArray(item)) {
            throw new Error(`${passName}: actions[${i}] must be an object { step, value }.`);
        }
        const obj = item as Record<string, unknown>;
        for (const k of Object.keys(obj)) {
            if (k !== "step" && k !== "value") {
                throw new Error(`${passName}: actions[${i}] has unknown key '${k}'.`);
            }
        }
        if (typeof obj.step !== "number") {
            throw new Error(`${passName}: actions[${i}].step must be an integer in [1, ${kMaximumPhysicsStep}].`);
        }
        const step = boundedPhysicsStep(obj.step, 1);
        const value = readAction(obj.value);
        const action = parseValue(value);
        entries.push({ step, action });
        specs.push({ step, value: structuredClone(value) });
    }
    return { entries, specs };
}

/** Append-only event log (with atomic property replacement). Events at a shared step are applied in submission order. */
export class PhysicsActions<Action> {
    private readonly mEvents = new Map<number, Action[]>();
    private mCount = 0;

    constructor(private readonly mTimeline: FixedStepTimeline) {}

    add(step: number, action: Action): void {
        boundedPhysicsStep(step, 1);
        if (this.mCount >= kMaxActionCount) throw new Error("A sequence may contain at most 512 actions per pass.");
        const events = this.mEvents.get(step) ?? [];
        events.push(action);
        this.mEvents.set(step, events);
        this.mCount++;
        const completed = this.mTimeline.completedStep;
        if (completed !== null && step <= completed) this.mTimeline.invalidate();
    }

    replaceAll(entries: readonly { step: number; action: Action }[]): void {
        this.mEvents.clear();
        this.mCount = 0;
        for (const { step, action } of entries) {
            const events = this.mEvents.get(step) ?? [];
            events.push(action);
            this.mEvents.set(step, events);
            this.mCount++;
        }
        this.mTimeline.invalidate();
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
