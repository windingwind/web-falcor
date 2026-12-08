/**
 * D146 render protocol, engine side: executes a built graph with accumulation and frame sequences (see
 * render-protocol.mjs for the protocol, its constants and request parsing). Shared by `runProject` and the GPU tests.
 */
import type { RenderContext, RenderGraph } from "@web-falcor/falcor";
import { sampleFrame } from "../frame-controls.js";
import { sequenceSteps, type SequenceSpec } from "./render-protocol.mjs";

/** Executes the graph `count` times (an accumulating graph converges over them) and waits for the GPU. */
export async function executeAccumulated(graph: RenderGraph, ctx: RenderContext, count: number): Promise<void> {
    for (let i = 0; i < count; i++) {
        graph.execute(ctx);
        if (i + 1 < count) ctx.submit();
    }
    await ctx.submitAndWait();
}

/**
 * Steps a sequence on a graph built once. Every stepped frame samples the graph clock (FrameClock nodes, time =
 * frame / frameRate, motion reset on the first stepped frame), then accumulates `accumulate` executions; `onFrame`
 * runs after each output (non-warm-up) frame, before the next one is stepped.
 */
export async function runSequence(
    graph: RenderGraph,
    ctx: RenderContext,
    spec: SequenceSpec,
    frameRate: number,
    accumulate: number,
    onFrame: (frameIndex: number) => Promise<void>,
): Promise<void> {
    const steps = sequenceSteps(spec);
    for (let i = 0; i < steps.length; i++) {
        const { frameIndex, warm } = steps[i]!;
        sampleFrame(graph, frameIndex / frameRate, frameIndex, undefined, i === 0);
        await executeAccumulated(graph, ctx, accumulate);
        if (!warm) await onFrame(frameIndex);
    }
}
