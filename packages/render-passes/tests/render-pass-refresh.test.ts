import { afterEach, expect, it, vi } from "vitest";
import {
    ComputePass, Properties, RenderGraph, RenderPass, RenderPassReflection, RenderPassRefreshFlags,
    ResourceBindFlags, ResourceFormat, kRenderPassRefreshFlags, type Device, type RenderContext, type RenderData,
} from "@web-falcor/falcor";
import { AccumulatePass } from "../src/AccumulatePass/AccumulatePass.js";

class RefreshSource extends RenderPass {
    flags = RenderPassRefreshFlags.None;

    reflect(): RenderPassReflection {
        const reflection = new RenderPassReflection();
        reflection.addOutput("color", "Source image").texture2D(1, 1)
            .format(ResourceFormat.RGBA32Float).bindFlags(ResourceBindFlags.ShaderResource);
        return reflection;
    }

    execute(_ctx: RenderContext, data: RenderData): void {
        if (this.flags !== RenderPassRefreshFlags.None) data.addRefreshFlags(this.flags);
        this.flags = RenderPassRefreshFlags.None;
    }
}

class IntermediateImage extends RenderPass {
    flags = RenderPassRefreshFlags.None;
    readonly observed: (RenderPassRefreshFlags | undefined)[] = [];

    reflect(): RenderPassReflection {
        const reflection = new RenderPassReflection();
        reflection.addInput("input", "Source image").bindFlags(ResourceBindFlags.ShaderResource);
        reflection.addOutput("output", "Independent image").texture2D(1, 1)
            .format(ResourceFormat.RGBA32Float).bindFlags(ResourceBindFlags.ShaderResource);
        return reflection;
    }

    execute(_ctx: RenderContext, data: RenderData): void {
        if (this.flags !== RenderPassRefreshFlags.None) data.addRefreshFlags(this.flags);
        this.flags = RenderPassRefreshFlags.None;
        this.observed.push(data.executionDictionary.get(kRenderPassRefreshFlags) as RenderPassRefreshFlags | undefined);
    }
}

afterEach(() => {
    vi.restoreAllMocks();
    vi.unstubAllGlobals();
});

it.each([
    { autoReset: true, expected: [0, 1, 0, 1, 0, 1] },
    { autoReset: false, expected: [0, 1, 2, 3, 4, 5] },
])("handles graph refresh flags through an intermediate image with autoReset=$autoReset", ({ autoReset, expected }) => {
    vi.stubGlobal("GPUTextureUsage", { COPY_SRC: 1, COPY_DST: 2, TEXTURE_BINDING: 4, STORAGE_BINDING: 8, RENDER_ATTACHMENT: 16 });
    vi.stubGlobal("GPUBufferUsage", { COPY_SRC: 4, COPY_DST: 8, STORAGE: 128 });
    const createResource = () => ({ destroy: vi.fn() });
    const device = {
        gpuDevice: { createTexture: createResource, createBuffer: createResource },
        getFormatBindFlags: () => ResourceBindFlags.ShaderResource,
    } as unknown as Device;
    const context = { device, clearBuffer: vi.fn() } as unknown as RenderContext;
    const root = { PerFrameCB: { gAccumCount: -1 } };
    const dispatched: number[] = [];
    vi.spyOn(ComputePass, "create").mockReturnValue({
        getRootVar: () => root,
        execute: () => dispatched.push(root.PerFrameCB.gAccumCount),
    } as unknown as ComputePass);

    const graph = new RenderGraph(device, "Refresh flag propagation");
    const source = new RefreshSource(device);
    const intermediate = new IntermediateImage(device);
    const accumulation = new AccumulatePass(device, new Properties({ autoReset }));
    graph.addPass(source, "Source");
    graph.addPass(intermediate, "Intermediate");
    graph.addPass(accumulation, "Accum");
    graph.addEdge("Source.color", "Intermediate.input");
    graph.addEdge("Intermediate.output", "Accum.input");
    graph.markOutput("Accum.output");
    graph.onResize(1, 1);

    graph.execute(context);
    graph.execute(context);
    source.flags = RenderPassRefreshFlags.RenderOptionsChanged;
    intermediate.flags = RenderPassRefreshFlags.LightingChanged;
    graph.execute(context);
    graph.execute(context);
    intermediate.flags = RenderPassRefreshFlags.LightingChanged;
    graph.execute(context);
    graph.execute(context);

    const sourceImage = graph.getOutput("Source.color");
    const intermediateImage = graph.getOutput("Intermediate.output");
    expect(sourceImage).toBeDefined();
    expect(intermediateImage).toBeDefined();
    expect(sourceImage).not.toBe(intermediateImage);
    expect(intermediate.observed).toEqual([
        undefined, undefined, RenderPassRefreshFlags.RenderOptionsChanged | RenderPassRefreshFlags.LightingChanged,
        undefined, RenderPassRefreshFlags.LightingChanged, undefined,
    ]);
    expect(dispatched).toEqual(expected);
});
