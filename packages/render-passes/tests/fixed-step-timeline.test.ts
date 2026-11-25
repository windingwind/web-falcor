/** CPU coverage of the sampling interface shared by the GPU physics passes. */
import { describe, expect, it } from "vitest";
import { FixedStepTimeline, physicsStepAtTime } from "../src/Physics/FixedStepTimeline.js";

function makeSolver() {
    const timeline = new FixedStepTimeline();
    const calls: number[] = [];
    let state = 0;
    return {
        timeline,
        calls,
        sample(target: number) {
            timeline.advanceTo(
                target,
                () => {
                    calls.push(0);
                    state = 0;
                },
                (step) => {
                    calls.push(step);
                    state = state * 2 + step;
                },
            );
            return state;
        },
    };
}

describe("FixedStepTimeline", () => {
    it("initializes step zero and does not advance when rendering it again", () => {
        const solver = makeSolver();
        expect(solver.sample(0)).toBe(0);
        expect(solver.sample(0)).toBe(0);
        expect(solver.calls).toEqual([0]);
    });

    it("replays skipped steps in the same order as consecutive samples", () => {
        const skipped = makeSolver();
        const consecutive = makeSolver();
        for (let step = 0; step < 7; step++) consecutive.sample(step);
        expect(skipped.sample(7)).toBe(consecutive.sample(7));
        expect(skipped.calls).toEqual(consecutive.calls);
    });

    it("rewinds and resets invalidated state", () => {
        const solver = makeSolver();
        const original = solver.sample(4);
        solver.sample(8);
        expect(solver.sample(4)).toBe(original);
        solver.timeline.invalidate();
        expect(solver.sample(4)).toBe(original);
        expect(solver.calls.slice(-10)).toEqual([0, 1, 2, 3, 4, 0, 1, 2, 3, 4]);
    });

    it("invalidates a failed step but preserves state after an invalid request", () => {
        const solver = makeSolver();
        solver.sample(2);
        expect(() => solver.sample(-1)).toThrow(/nonnegative/);
        expect(solver.timeline.completedStep).toBe(2);
        expect(() =>
            solver.timeline.advanceTo(
                4,
                () => {},
                () => {
                    throw new Error("step failure");
                },
            ),
        ).toThrow("step failure");
        expect(solver.timeline.completedStep).toBeNull();
        expect(solver.sample(2)).toBe(makeSolver().sample(2));
    });

    it("maps fixed time and ignores sub-frame render samples", () => {
        expect(physicsStepAtTime(-0.01, 1 / 60)).toBe(0);
        expect(physicsStepAtTime(31 / 60, 1 / 60)).toBe(31);
        expect(physicsStepAtTime(31.75 / 60, 1 / 60)).toBe(31);
        expect(() => physicsStepAtTime(0.1, 0)).toThrow(/fixed time step/);
    });
});
