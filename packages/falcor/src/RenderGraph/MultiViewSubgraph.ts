/**
 * MultiViewSubgraph: renders one scene through several derived cameras (DerivedViews.ts), each with its own inner
 * render graph, and copies chosen inner outputs into per-channel texture arrays (array layer = view index). It is the
 * generic hook behind cube-map projections (TrueWideAngleProjection) and later portals or other multi-view effects.
 *
 * Camera state. The main camera is whatever `scene.camera` is when execute() is called (the selected camera, or an
 * enclosing view when subgraphs nest). It is never modified: each view owns a Camera that becomes the scene camera
 * only while that view's inner graph executes (Scene.withCameraOverride), and the previous scene camera is restored
 * afterwards, also on errors. RenderGraph.execute calls beginFrame() on the scene camera, so each view camera rolls
 * its own previous-frame view-projection: motion vectors and HistoryTracker inside a view see that view's motion, and
 * the main camera's jitter sequence and previous matrix are not advanced by the extra executions. Views follow the main
 * camera's cuts: a changed main camera, Camera.resetHistory() on it, or a re-primed main camera (no motion this frame
 * but moved since this subgraph last ran; HistoryTracker's rule) resets every view's history.
 *
 * Inner graphs. buildGraph() is called once per view, so every view has its own pass instances and pass state (a
 * TAA or feedback pass inside a view keeps that view's history). The subgraph sizes each inner graph to the view
 * resolution, marks the channel outputs and executes the graphs in view order.
 *
 * Cost and memory. One inner graph execution per view (N times the inner graph's GPU work) plus one texture copy per
 * view and channel. The subgraph owns every inner graph's field resources and the channel arrays; their packed size is
 * checked against maxBytes when they are allocated (first execute, after dispose() or a scene change), and an
 * over-budget configuration throws with nothing left allocated. dispose() releases all of it.
 */

import type { Device } from "../Core/API/Device.js";
import type { RenderContext } from "../Core/API/RenderContext.js";
import { getFormatBytesPerBlock, ResourceFormat } from "../Core/API/Formats.js";
import type { Texture } from "../Core/API/Texture.js";
import { ResourceBindFlags } from "../Core/API/Types.js";
import { Camera } from "../Scene/Camera/Camera.js";
import type { Scene } from "../Scene/Scene.js";
import { poseDerivedViewCamera, validateDerivedViews, type DerivedView } from "./DerivedViews.js";
import { RenderGraph } from "./RenderGraph.js";

/** Builds the inner graph of one view; called once per view, and must return a new graph each time. */
export type ViewGraphBuilder = (device: Device, view: DerivedView, viewIndex: number) => RenderGraph;

/** Configuration of a MultiViewSubgraph; validated by the constructor before anything is allocated. */
export interface MultiViewSubgraphOptions {
    /** The derived cameras, rendered in this order; view i is array layer i of every channel. */
    readonly views: readonly DerivedView[];
    /** Resolution of every view (shared so that each channel is one texture array). */
    readonly width: number;
    readonly height: number;
    /** Channel name -> inner graph output ("Pass.field") copied into that channel's texture array each frame. */
    readonly channels: Readonly<Record<string, string>>;
    readonly buildGraph: ViewGraphBuilder;
    /** Ceiling in bytes for the inner graphs' field resources plus the channel arrays (packed sizes). */
    readonly maxBytes: number;
    /** Label for errors and GPU object names. */
    readonly name?: string;
}

/** One channel: its texture array (allocated on first execute) and the inner output it copies. */
interface Channel {
    readonly name: string;
    readonly output: string;
    array: Texture | null;
}

// WebGPU's default maxTextureDimension2D.
const kMaxViewResolution = 8192;

function sameMatrix(a: ArrayLike<number>, b: ArrayLike<number>): boolean {
    for (let i = 0; i < 16; i++) if (a[i] !== b[i]) return false;
    return true;
}

/** Several derived views of one scene, each rendered by its own inner graph, with per-view camera history. */
export class MultiViewSubgraph {
    private mViews: readonly DerivedView[];
    private readonly mWidth: number;
    private readonly mHeight: number;
    private readonly mChannels: readonly Channel[];
    private readonly mBuildGraph: ViewGraphBuilder;
    private readonly mMaxBytes: number;
    private readonly mName: string;
    private readonly mViewCameras: readonly Camera[];
    private mGraphs: RenderGraph[] | null = null;
    /** The scene the inner graphs and channel arrays are prepared for; null when nothing is allocated. */
    private mPreparedScene: Scene | null = null;
    /** Main camera state seen by the previous execute, to follow its cuts. */
    private mMainCamera: Camera | null = null;
    private mMainEpoch = 0;
    private mMainViewProj: Float32Array | null = null;
    private mExecuting = false;

    constructor(
        private readonly mDevice: Device,
        options: MultiViewSubgraphOptions,
    ) {
        validateDerivedViews(options.views);
        for (const [label, value] of [
            ["width", options.width],
            ["height", options.height],
        ] as const) {
            if (!Number.isInteger(value) || value < 1 || value > kMaxViewResolution) {
                throw new Error(`MultiViewSubgraph: ${label} must be an integer in [1, ${kMaxViewResolution}], got ${value}`);
            }
        }
        const channels = Object.entries(options.channels ?? {});
        if (channels.length === 0) throw new Error("MultiViewSubgraph: need at least one channel");
        for (const [name, output] of channels) {
            if (name.length === 0) throw new Error("MultiViewSubgraph: channel names must not be empty");
            if (typeof output !== "string" || output.lastIndexOf(".") <= 0 || output.endsWith(".")) {
                throw new Error(
                    `MultiViewSubgraph: channel '${name}' must name an inner output as "Pass.field", got ${JSON.stringify(output)}`,
                );
            }
        }
        if (typeof options.buildGraph !== "function") throw new Error("MultiViewSubgraph: buildGraph must be a function");
        if (!(Number.isInteger(options.maxBytes) && options.maxBytes > 0)) {
            throw new Error(`MultiViewSubgraph: maxBytes must be a positive integer, got ${options.maxBytes}`);
        }
        this.mViews = Object.freeze([...options.views]);
        this.mWidth = options.width;
        this.mHeight = options.height;
        this.mChannels = channels.map(([name, output]) => ({ name, output, array: null }));
        this.mBuildGraph = options.buildGraph;
        this.mMaxBytes = options.maxBytes;
        this.mName = options.name ?? "MultiViewSubgraph";
        this.mViewCameras = this.mViews.map((view) => new Camera(`${this.mName}:${view.name}`));
    }

    get views(): readonly DerivedView[] {
        return this.mViews;
    }

    get width(): number {
        return this.mWidth;
    }

    get height(): number {
        return this.mHeight;
    }

    get maxBytes(): number {
        return this.mMaxBytes;
    }

    /**
     * Replaces the views without rebuilding anything: the same number of views (the channel arrays keep one layer per
     * view), each still rendered by the graph built for its index. Use it for views that change over time, such as a
     * stereo rig following the main camera's zoom or an animated eye separation. Poses are rebuilt on the next execute;
     * the view cameras keep their history, so a changed view moves like a moving camera (motion vectors include the
     * change). Validated before anything is replaced.
     */
    setViews(views: readonly DerivedView[]): void {
        validateDerivedViews(views);
        if (views.length !== this.mViews.length) {
            throw new Error(`${this.mName}: setViews needs ${this.mViews.length} views (one per channel layer), got ${views.length}`);
        }
        this.mViews = Object.freeze([...views]);
    }

    /** Names of the channels, in configuration order. */
    get channelNames(): string[] {
        return this.mChannels.map((channel) => channel.name);
    }

    /** The camera of view `index` as of the last execute (read it, do not modify it). */
    getViewCamera(index: number): Camera {
        const camera = this.mViewCameras[index];
        if (!camera) throw new Error(`${this.mName}: no view ${index} (${this.mViews.length} views)`);
        return camera;
    }

    /** The texture array of channel `name` (layer i = view i); null before the first execute and after dispose(). */
    getChannel(name: string): Texture | null {
        const channel = this.mChannels.find((candidate) => candidate.name === name);
        if (!channel) throw new Error(`${this.mName}: unknown channel '${name}' (channels: ${this.channelNames.join(", ")})`);
        return channel.array;
    }

    /** Packed bytes currently owned: inner graph field resources plus channel arrays; 0 before use and after dispose(). */
    get allocatedBytes(): number {
        let bytes = 0;
        for (const graph of this.mGraphs ?? []) bytes += graph.getAllocatedBytes();
        for (const channel of this.mChannels) bytes += channel.array?.getTextureSizeInBytes() ?? 0;
        return bytes;
    }

    /** Builds the inner graphs and awaits their passes' asynchronous initialization (asset loading), if any. */
    async init(): Promise<void> {
        await Promise.all(this.buildGraphs().map((graph) => graph.init()));
    }

    /** Starts a new history in every view: the next execute renders each view as if for the first time. */
    resetHistory(): void {
        for (const camera of this.mViewCameras) camera.resetHistory();
    }

    /** Renders every view of `scene` from its current camera and fills the channel arrays. */
    execute(ctx: RenderContext, scene: Scene): void {
        // A view graph that executes its own subgraph would recurse forever.
        if (this.mExecuting) throw new Error(`${this.mName}: executed from inside one of its own views`);
        this.mExecuting = true;
        try {
            const main = scene.camera;
            this.prepare(ctx, scene);
            this.followMainCameraHistory(main);
            try {
                for (let index = 0; index < this.mViews.length; index++) this.renderView(ctx, scene, main, index);
            } catch (error) {
                // Some views advanced their history this frame and others did not; start over consistently.
                this.resetHistory();
                throw error;
            }
        } finally {
            this.mExecuting = false;
        }
    }

    /**
     * Releases every owned GPU resource (inner graph fields, channel arrays, and passes' own memory through their
     * dispose(context) where they have one). The subgraph stays usable; the next execute reallocates and starts a new
     * history in every view.
     */
    dispose(ctx: RenderContext): void {
        for (const graph of this.mGraphs ?? []) {
            graph.releaseResources(ctx);
            // RenderPass has no teardown hook; passes that own GPU memory follow the dispose(context) convention.
            for (const { pass } of graph.getPasses()) (pass as { dispose?: (context: RenderContext) => void }).dispose?.(ctx);
        }
        const arrays = this.mChannels.filter((channel) => channel.array !== null);
        if (arrays.length > 0) ctx.submit();
        for (const channel of arrays) {
            channel.array!.destroy();
            channel.array = null;
        }
        this.mPreparedScene = null;
        this.mMainCamera = null;
        this.mMainViewProj = null;
        this.resetHistory();
    }

    /** Creates the inner graphs once; each view gets a new graph sized to the view resolution. */
    private buildGraphs(): RenderGraph[] {
        if (this.mGraphs) return this.mGraphs;
        const graphs: RenderGraph[] = [];
        this.mViews.forEach((view, index) => {
            const graph = this.mBuildGraph(this.mDevice, view, index);
            if (!(graph instanceof RenderGraph))
                throw new Error(`${this.mName}: buildGraph did not return a RenderGraph for view '${view.name}'`);
            if (graphs.includes(graph))
                throw new Error(`${this.mName}: buildGraph returned the same graph for two views; each view needs its own`);
            if (graph.device !== this.mDevice) throw new Error(`${this.mName}: the graph of view '${view.name}' belongs to another device`);
            graph.onResize(this.mWidth, this.mHeight);
            for (const channel of this.mChannels) graph.markOutput(channel.output);
            graphs.push(graph);
        });
        this.mGraphs = graphs;
        return graphs;
    }

    /** Compiles the inner graphs for `scene` and allocates the channel arrays, within the budget. */
    private prepare(ctx: RenderContext, scene: Scene): void {
        if (this.mPreparedScene === scene) return;
        if (this.mPreparedScene) this.dispose(ctx);
        const graphs = this.buildGraphs();
        try {
            for (const graph of graphs) {
                graph.setScene(scene);
                graph.compile(ctx);
            }
            const formats = this.mChannels.map((channel) => this.channelFormat(graphs, channel));
            const arrayBytes = formats.reduce(
                (total, format) => total + this.mWidth * this.mHeight * this.mViews.length * getFormatBytesPerBlock(format),
                0,
            );
            const graphBytes = graphs.reduce((total, graph) => total + graph.getAllocatedBytes(), 0);
            if (graphBytes + arrayBytes > this.mMaxBytes) {
                throw new Error(
                    `${this.mName}: needs ${graphBytes + arrayBytes} bytes (${this.mViews.length} views at ${this.mWidth}x${this.mHeight}: ` +
                        `${graphBytes} in inner graphs, ${arrayBytes} in channel arrays), exceeding maxBytes ${this.mMaxBytes}`,
                );
            }
            this.mChannels.forEach((channel, index) => {
                channel.array = this.mDevice.createTexture2D(
                    this.mWidth,
                    this.mHeight,
                    formats[index]!,
                    this.mViews.length,
                    1,
                    undefined,
                    ResourceBindFlags.ShaderResource,
                );
                channel.array.name = `${this.mName}::${channel.name}`;
            });
            this.mPreparedScene = scene;
        } catch (error) {
            this.dispose(ctx);
            throw error;
        }
    }

    /** The format of a channel's inner output, which must exist at the view resolution and agree across views. */
    private channelFormat(graphs: readonly RenderGraph[], channel: Channel): ResourceFormat {
        let format = ResourceFormat.Unknown;
        graphs.forEach((graph, index) => {
            const output = this.innerOutput(graph, channel, index);
            if (format === ResourceFormat.Unknown) format = output.format;
            else if (output.format !== format) {
                throw new Error(
                    `${this.mName}: channel '${channel.name}' has format ${ResourceFormat[output.format]} in view '${this.mViews[index]!.name}' but ${ResourceFormat[format]} in view '${this.mViews[0]!.name}'`,
                );
            }
        });
        return format;
    }

    /** The inner output texture of a channel in one view graph, checked against the view resolution. */
    private innerOutput(graph: RenderGraph, channel: Channel, viewIndex: number): Texture {
        const view = this.mViews[viewIndex]!;
        const output = graph.getOutput(channel.output);
        if (!output)
            throw new Error(
                `${this.mName}: channel '${channel.name}': the graph of view '${view.name}' has no texture output '${channel.output}'`,
            );
        if (output.width !== this.mWidth || output.height !== this.mHeight || output.arraySize !== 1) {
            throw new Error(
                `${this.mName}: channel '${channel.name}': '${channel.output}' of view '${view.name}' is ${output.width}x${output.height}` +
                    ` (${output.arraySize} layers), expected one ${this.mWidth}x${this.mHeight} layer`,
            );
        }
        return output;
    }

    /** Resets every view's history when the main camera was cut since the previous execute. */
    private followMainCameraHistory(main: Camera): void {
        const data = main.getData();
        const current = data.viewProjMatNoJitter.data;
        const moved = this.mMainViewProj !== null && !sameMatrix(this.mMainViewProj, current);
        // HistoryTracker's primed-cut rule: no motion this frame, yet the camera differs from the one seen last time.
        const primed = moved && sameMatrix(data.prevViewProjMatNoJitter.data, current);
        if (main !== this.mMainCamera || main.historyEpoch !== this.mMainEpoch || primed) this.resetHistory();
        this.mMainCamera = main;
        this.mMainEpoch = main.historyEpoch;
        this.mMainViewProj = new Float32Array(current);
    }

    /** Executes one view's inner graph with its camera as the scene camera, then copies the channels into the arrays. */
    private renderView(ctx: RenderContext, scene: Scene, main: Camera, index: number): void {
        const view = this.mViews[index]!;
        const camera = this.mViewCameras[index]!;
        const graph = this.mGraphs![index]!;
        poseDerivedViewCamera(camera, main, view);
        const profiler = ctx.device.profilerHook;
        profiler?.startEvent(view.name);
        try {
            scene.withCameraOverride(camera, () => graph.execute(ctx));
        } finally {
            profiler?.endEvent(view.name);
        }
        for (const channel of this.mChannels) {
            // Read the output again: the graph may have recompiled (and reallocated) during this execute.
            const output = this.innerOutput(graph, channel, index);
            if (output.format !== channel.array!.format) {
                throw new Error(`${this.mName}: channel '${channel.name}' changed format in view '${view.name}' after allocation`);
            }
            ctx.copySubresource(channel.array!, 0, index, output, 0, 0);
        }
    }
}
