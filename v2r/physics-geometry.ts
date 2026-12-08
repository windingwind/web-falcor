import {
    Buffer,
    Properties,
    RenderGraph,
    createPass,
    type Device,
    type PropertyValue,
    type RenderPass,
    type Scene,
} from "@web-falcor/falcor";
import { PhysicsMeshWriteback, physicsStepAtTime, validatePhysicsStep, type PhysicsStepPass } from "@web-falcor/render-passes";
import { sampleFrame } from "./frame-controls.js";
import { readReplayGraph, type ReplayRecipeVersion } from "./replay-recipe-reader.js";

type PassSpec = { id: string; type: string; params?: Record<string, unknown> };
export type GraphSpec = {
    recipeVersion?: ReplayRecipeVersion;
    passes: PassSpec[];
    edges: (string | { src: string; dst: string })[];
    outputs: string[];
    tileGroups?: { members: string[]; extent: [number, number]; order: "row-major" }[];
};

export function buildGraph(device: Device, spec: GraphSpec, name: string, width: number, height: number): RenderGraph {
    const resolved = readReplayGraph(spec);
    const graph = new RenderGraph(device, name);
    graph.onResize(width, height);
    for (const pass of resolved.passes) {
        graph.addPass(createPass(device, pass.type, pass.params ?? {}), pass.id);
    }
    for (const group of resolved.tileGroups ?? []) graph.addTileGroup(group);
    for (const edge of resolved.edges) {
        const [src, dst] = typeof edge === "string" ? edge.split(/\s*(?:->|→)\s*/) : [edge.src, edge.dst];
        if (!src || !dst) throw new Error("Malformed graph edge.");
        graph.addEdge(src, dst);
    }
    for (const output of resolved.outputs) graph.markOutput(output);
    return graph;
}

function buildPhysicsGraph(device: Device, spec: GraphSpec): RenderGraph {
    if (
        spec.passes.length < 1 ||
        spec.passes.length > 16 ||
        spec.edges.length > 32 ||
        spec.outputs.length < 1 ||
        spec.outputs.length > 8
    ) {
        throw new Error("Physics graphs may use 1–16 passes, up to 32 edges and 1–8 outputs.");
    }
    if (new Set(spec.passes.map(({ id }) => id)).size !== spec.passes.length) {
        throw new Error("Physics graphs need unique pass IDs.");
    }
    const graph = buildGraph(device, spec, "V2R-physics", 1, 1);
    graph.setRawBufferBudget(16 * 1024 * 1024);
    return graph;
}

export type MeshPoseBinding = {
    mesh: number;
    output: string;
    /** Floats per record, with current xyz at offset zero. */
    stride: number;
    /** Offset to previous xyz, in floats inside the same record. Omit for topology changes. */
    previous?: number;
    /** Interpret a single record as a translation of the mesh's local vertices. */
    body?: number;
    /** Current and previous xyzw quaternions in the same body record. */
    orientation?: [number, number];
    /** Offset of a packed octahedral shading normal, measured in 32-bit words. */
    normalOct?: number;
};

export type PhysicsRenderBinding = {
    /** Marked solver output and unconnected display input, both raw buffers. */
    output: string;
    input: string;
};
/** Opt-in clock shared by all time-stepped passes in the physics graph. */
export type PhysicsClockSpec = { units: "SI"; stepSeconds: number };

function checkPhysicsClock(graph: RenderGraph, clock: PhysicsClockSpec): void {
    if (
        !clock || clock.units !== "SI" ||
        !Number.isFinite(clock.stepSeconds) || clock.stepSeconds < 0.001 || clock.stepSeconds > 0.1
    ) throw new Error("Physics clock requires SI units and a step duration from 0.001 to 0.1 seconds.");
    for (const { pass } of graph.getPasses()) {
        const timed = pass as RenderPass & Partial<PhysicsStepPass>;
        if (!timed.setPhysicsStep) continue;
        const actual = timed.physicsStepSeconds;
        if (actual === undefined || !Number.isFinite(actual) ||
            Math.abs(actual - clock.stepSeconds) > 4 * Number.EPSILON * clock.stepSeconds) {
            throw new Error(`${pass.name}: solver step duration differs from the shared physics clock.`);
        }
    }
}

export type PhysicsGeometrySpec = {
    graph: GraphSpec;
    clock?: PhysicsClockSpec;
    bindings: MeshPoseBinding[];
    renderBindings?: PhysicsRenderBinding[];
    bvh?: "gpu" | "cpu";
};
const kPassField = /^[a-zA-Z_][a-zA-Z0-9_-]*\.[a-zA-Z_][a-zA-Z0-9_]*$/;

function resolveRenderBindings(spec: PhysicsGeometrySpec, renderGraph?: RenderGraph): PhysicsRenderBinding[] {
    const bindings = spec.renderBindings ?? [];
    if (!Array.isArray(bindings) || bindings.length > 8)
        throw new Error("Provide up to eight physics display buffer bindings.");
    const inputs = new Set<string>();
    return bindings.map(({ output, input }) => {
        if (
            typeof input !== "string" ||
            !kPassField.test(input) ||
            !renderGraph?.getPass(input.split(".")[0]!) ||
            inputs.has(input) ||
            !spec.graph.outputs.includes(output)
        ) {
            throw new Error("Invalid physics display buffer binding.");
        }
        inputs.add(input);
        return { output, input };
    });
}
type ResolvedBinding = MeshPoseBinding & { count: number };

const kMaxPoseVertices = 100000;

function resolveBindings(spec: PhysicsGeometrySpec, scene: Scene): ResolvedBinding[] {
    if (!Array.isArray(spec.bindings) || spec.bindings.length > 32)
        throw new Error("Provide up to 32 physics mesh bindings.");
    const seen = new Set<number>();
    let total = 0;
    return spec.bindings.map((binding) => {
        const { mesh, output, stride, previous, body, orientation, normalOct } = binding;
        const vertices = scene.getTriangleMeshSources()[mesh]?.vertices;
        const count = vertices?.length;
        if (
            !Number.isInteger(mesh) ||
            !count ||
            seen.has(mesh) ||
            !spec.graph.outputs.includes(output) ||
            !Number.isInteger(stride) ||
            stride < 3 ||
            stride > 64 ||
            (body !== undefined && (!Number.isInteger(body) || body < 0 || body >= 32)) ||
            (orientation !== undefined &&
                (body === undefined ||
                    !Array.isArray(orientation) ||
                    orientation.length !== 2 ||
                    !orientation.every((offset) => Number.isInteger(offset) && offset >= 3 && offset + 4 <= stride))) ||
            (normalOct !== undefined &&
                (body !== undefined || !Number.isInteger(normalOct) || normalOct < 3 || normalOct >= stride)) ||
            (previous !== undefined && (!Number.isInteger(previous) || previous < 3 || previous + 3 > stride))
        ) {
            throw new Error(`Invalid physics mesh binding for mesh ${mesh}.`);
        }
        total += count;
        if (total > kMaxPoseVertices) throw new Error(`Physics geometry exceeds ${kMaxPoseVertices} vertices.`);
        seen.add(mesh);
        return { ...binding, count };
    });
}

/**
 * Executes the solver and writes solved poses directly into Scene GPU vertices via in-graph
 * `PhysicsMeshWriteback` nodes (D127 / A449 — zero CPU readback, zero `scene.setVertexPoses` bypass).
 *
 * When a `renderGraph` is supplied (normal V2R flow), each solver output's `PhysicsMeshWriteback`
 * node is inserted directly into `renderGraph`, wired to `FrameClock.clock` (if present) and every
 * unconnected `deformState` input (`GBufferRaster`, `VBufferRT`, `PathTracer`, `CascadedShadowMap`),
 * and fed the solver's raw output `Buffer` via `renderGraph.setInput(...)`. That keeps the solver
 * graph purely raw-buffer budgeted while running write-back inside the render graph after outermost
 * deformation restore and before scene geometry passes.
 *
 * When `renderGraph` is omitted (standalone callers), a companion non-budgeted `writebackGraph`
 * executes the same `PhysicsMeshWriteback` nodes in `sample()`.
 */
export class PhysicsGeometry {
    readonly graph: RenderGraph;
    private readonly bindings: ResolvedBinding[];
    private readonly clock?: PhysicsClockSpec;
    private readonly renderBindings: PhysicsRenderBinding[];
    private readonly writebackGraph?: RenderGraph;
    private readonly writebacks: { output: string; wbId: string; pass: PhysicsMeshWriteback }[] = [];

    constructor(
        device: Device,
        spec: PhysicsGeometrySpec,
        private readonly scene: Scene,
        private readonly renderGraph?: RenderGraph,
    ) {
        this.bindings = resolveBindings(spec, scene);
        this.renderBindings = resolveRenderBindings(spec, renderGraph);
        if (this.bindings.length === 0 && this.renderBindings.length === 0)
            throw new Error("Physics needs at least one mesh or display buffer binding.");
        if (spec.bvh !== undefined && spec.bvh !== "gpu" && spec.bvh !== "cpu")
            throw new Error("Invalid BVH refit mode.");
        this.graph = buildPhysicsGraph(device, spec.graph);
        if (spec.clock !== undefined) {
            checkPhysicsClock(this.graph, spec.clock);
            this.clock = { ...spec.clock };
        }
        // Lower mesh bindings into GPU PhysicsMeshWriteback nodes (one per solver output).
        const byOutput = new Map<string, ResolvedBinding[]>();
        for (const b of this.bindings) {
            const list = byOutput.get(b.output) ?? [];
            list.push(b);
            byOutput.set(b.output, list);
        }
        if (byOutput.size > 0) {
            const targetGraph = this.renderGraph ?? (this.writebackGraph = new RenderGraph(device, "V2R-physics-writeback"));
            const clockPass = this.renderGraph
                ? this.renderGraph.getPasses().find(({ pass }) => pass.type === "FrameClock" || pass.constructor.name === "FrameClock")
                : undefined;
            const addedIds = new Set<string>();
            let idx = 0;
            let prevWbId: string | undefined;
            for (const [output, group] of byOutput) {
                let wbId = `PhysicsMeshWriteback_${idx++}`;
                while (targetGraph.getPass(wbId)) wbId = `PhysicsMeshWriteback_${idx++}`;
                const wb = createPass(
                    device,
                    "PhysicsMeshWriteback",
                    new Properties({
                        bindings: group.map(({ mesh, stride, previous, body, orientation, normalOct }) => ({
                            mesh,
                            stride,
                            ...(previous !== undefined ? { previous } : {}),
                            ...(body !== undefined ? { body } : {}),
                            ...(orientation !== undefined ? { orientation } : {}),
                            ...(normalOct !== undefined ? { normalOct } : {}),
                        })),
                    } as Record<string, PropertyValue>),
                ) as PhysicsMeshWriteback;
                targetGraph.addPass(wb, wbId);
                addedIds.add(wbId);
                if (clockPass) targetGraph.addEdge(`${clockPass.name}.clock`, `${wbId}.clock`);
                if (prevWbId) targetGraph.addEdge(`${prevWbId}.deformState`, `${wbId}.inState`);
                this.writebacks.push({ output, wbId, pass: wb });
                prevWbId = wbId;
            }
            if (prevWbId) {
                if (this.renderGraph) {
                    const edges = this.renderGraph.getEdges();
                    let wired = false;
                    for (const { name, pass } of this.renderGraph.getPasses()) {
                        if (addedIds.has(name)) continue;
                        let hasDeformInput = false;
                        try {
                            hasDeformInput = pass.reflect({ defaultTexDims: [1, 1] }).getField("deformState")?.isInput() ?? false;
                        } catch {
                            hasDeformInput = false;
                        }
                        if (!hasDeformInput) continue;
                        if (edges.some((e) => e.dstPass === name && e.dstField === "deformState")) continue;
                        this.renderGraph.addEdge(`${prevWbId}.deformState`, `${name}.deformState`);
                        wired = true;
                    }
                    if (!wired) this.renderGraph.markOutput(`${prevWbId}.deformState`);
                } else {
                    targetGraph.markOutput(`${prevWbId}.deformState`);
                    targetGraph.setScene(this.scene);
                }
            }
        }
    }

    async sample(time: number, step: number | undefined, cut: boolean): Promise<void> {
        if (this.clock) {
            step = step === undefined ? physicsStepAtTime(time, this.clock.stepSeconds) : validatePhysicsStep(step);
            time = step * this.clock.stepSeconds;
        }
        sampleFrame(this.graph, time, undefined, step);
        const context = this.graph.device.renderContext;
        this.graph.execute(context);
        const targetGraph = this.renderGraph ?? this.writebackGraph;
        if (targetGraph && this.writebacks.length > 0) {
            for (const { output, wbId, pass } of this.writebacks) {
                const buffer = this.graph.getOutputResource(output);
                if (!(buffer instanceof Buffer)) throw new Error(`Physics output '${output}' is not a buffer.`);
                pass.setProperties(new Properties({ resetMotion: cut }));
                targetGraph.setInput(`${wbId}.buffer`, buffer);
            }
            if (this.writebackGraph) {
                this.writebackGraph.execute(context);
            }
        }
        for (const { output, input } of this.renderBindings) {
            const buffer = this.graph.getOutputResource(output);
            if (!(buffer instanceof Buffer)) throw new Error(`Physics display output '${output}' is not a buffer.`);
            this.renderGraph!.setInput(input, buffer);
        }
    }
}

/** Schedules a physics action through the pass's validated `setProperties({ actions })` contract (D127 / A449). */
export function scheduleAction(pass: RenderPass | undefined, step: number, action: unknown): void {
    if (!pass) throw new Error("The selected pass does not accept physics actions.");
    const receiver = pass as RenderPass & { schedulePhysicsAction?: (step: number, action: unknown) => void };
    if (!receiver.schedulePhysicsAction) throw new Error("The selected pass does not accept physics actions.");
    const existing = pass.getProperties().toJSON()["actions"];
    const prev = Array.isArray(existing) ? existing : [];
    pass.setProperties(
        new Properties({
            actions: [...prev, { step, value: action }],
        } as unknown as Record<string, PropertyValue>),
    );
}

export type PhysicsCheck = {
    finalStep: number;
    fps: number;
    clock?: PhysicsClockSpec;
    sampleSteps?: number[];
    actions?: { pass: string; step: number; value: unknown }[];
};

/** Compile and map marked outputs, comparing a stepped run to skips, a rewind and a fresh graph. */
export async function checkPhysicsGraph(device: Device, spec: GraphSpec, check: PhysicsCheck) {
    const { finalStep, fps, clock, sampleSteps = [], actions = [] } = check;
    if (
        !Number.isInteger(finalStep) ||
        finalStep < 2 ||
        finalStep > 240 ||
        !Number.isFinite(fps) ||
        fps < 1 ||
        fps > 240 ||
        actions.length > 512
    ) {
        throw new Error("Invalid physics check settings (2–240 steps, 1–240 Hz, up to 512 actions).");
    }
    if (!Array.isArray(sampleSteps) || sampleSteps.length > 7 ||
        sampleSteps.some((step, index) =>
            !Number.isInteger(step) || step < 0 || step >= finalStep || (index > 0 && step <= sampleSteps[index - 1]!))) {
        throw new Error("Provide up to seven strictly increasing replay steps before the final step.");
    }
    const checkpoints = new Set([...sampleSteps, finalStep]);
    const context = device.renderContext;
    const compile = () => buildPhysicsGraph(device, spec);
    const stepped = compile();
    const fresh = compile();
    const stepSeconds = clock?.stepSeconds ?? 1 / fps;
    const tick = (graph: RenderGraph, step: number) => {
        sampleFrame(graph, clock ? step * stepSeconds : step / fps, undefined, step);
        graph.execute(context);
    };
    const snapshot = async (graph: RenderGraph) => {
        const buffers = spec.outputs.map((name) => {
            const output = graph.getOutputResource(name);
            if (!(output instanceof Buffer)) throw new Error(`Physics output '${name}' is missing or not a buffer.`);
            return output;
        });
        return Promise.all(buffers.map((resource) => context.readBuffer(resource)));
    };
    const schedule = (graph: RenderGraph, event: NonNullable<PhysicsCheck["actions"]>[number]) =>
        scheduleAction(graph.getPass(event.pass), event.step, event.value);
    device.gpuDevice.pushErrorScope("validation");
    let errorScopeOpen = true;
    try {
        if (clock !== undefined) {
            checkPhysicsClock(stepped, clock);
            checkPhysicsClock(fresh, clock);
        }
        stepped.compile(context);
        fresh.compile(context);
        for (const event of actions) {
            if (!Number.isInteger(event.step) || event.step < 1 || event.step > finalStep) {
                throw new Error("A replay action must occur inside the checked interval.");
            }
            schedule(fresh, event);
        }
        const expected = new Map<number, Uint8Array[]>();
        for (let step = 0; step <= finalStep; step++) {
            for (const event of actions) if (event.step === step) schedule(stepped, event);
            tick(stepped, step);
            if (checkpoints.has(step)) expected.set(step, await snapshot(stepped));
        }
        const requireExact = async (step: number, operation: string) => {
            const sampled = await snapshot(fresh);
            expected.get(step)!.forEach((buffer, index) => {
                const actual = sampled[index]!;
                if (buffer.length !== actual.length || !buffer.every((byte, i) => byte === actual[i])) {
                    throw new Error(`Physics replay mismatch for '${spec.outputs[index]}' at step ${step} (${operation}).`);
                }
            });
        };
        for (const step of checkpoints) {
            tick(fresh, step);
            await requireExact(step, "skip");
            if (sampleSteps.length > 0) {
                tick(fresh, step);
                await requireExact(step, "repeat");
            }
        }
        tick(fresh, sampleSteps.length ? 0 : 1);
        for (const step of checkpoints) {
            tick(fresh, step);
            await requireExact(step, "rewind");
        }
        const error = await device.gpuDevice.popErrorScope();
        errorScopeOpen = false;
        if (error) throw new Error(`WebGPU validation: ${error.message}`);

        const hashOutputs = async (buffers: Uint8Array[]) => {
            const hashes = await Promise.all(buffers.map(async (data) => {
                const digest = await crypto.subtle.digest("SHA-256", Uint8Array.from(data));
                return Array.from(new Uint8Array(digest), (byte) => byte.toString(16).padStart(2, "0")).join("");
            }));
            return Object.fromEntries(spec.outputs.map((name, i) => [name, hashes[i]!]));
        };
        const final = expected.get(finalStep)!;
        const sha256 = await hashOutputs(final);
        const snapshots = sampleSteps.length ? await Promise.all([...expected].map(async ([step, buffers]) => ({
            step, sha256: step === finalStep ? sha256 : await hashOutputs(buffers),
        }))) : undefined;
        return {
            ok: true,
            replayExact: true,
            allocatedBytes: stepped.getAllocatedBytes(),
            outputs: Object.fromEntries(spec.outputs.map((name, i) => [name, final[i]!.byteLength])),
            sha256,
            ...(snapshots && { snapshots }),
        };
    } finally {
        if (errorScopeOpen) await device.gpuDevice.popErrorScope();
        stepped.releaseResources(context);
        fresh.releaseResources(context);
    }
}
