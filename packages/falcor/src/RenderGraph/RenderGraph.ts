/**
 * Render graph mirroring Falcor/RenderGraph/RenderGraph.h (+ the essential
 * parts of RenderGraphCompiler and ResourceCache).
 *
 * Divergence note: transient resources are allocated per-field without memory
 * aliasing (Falcor's ResourceCache lifetime analysis); correctness-identical,
 * more memory. Tracked for optimization later.
 */

import type { Device } from "../Core/API/Device.js";
import type { RenderContext } from "../Core/API/RenderContext.js";
import { Texture } from "../Core/API/Texture.js";
import { Buffer } from "../Core/API/Buffer.js";
import type { Resource } from "../Core/API/Resource.js";
import { MemoryType, ResourceBindFlags } from "../Core/API/Types.js";
import { ResourceFormat } from "../Core/API/Formats.js";
import { RenderPass, RenderData, createPass, type CompileData, type PassExpansion } from "./RenderPass.js";
import type { Properties } from "../Utils/Properties.js";
import { Field, FieldFlags, FieldType, RenderPassReflection, resourceTypeToFieldType } from "./RenderPassReflection.js";
import { ArgumentError, RuntimeError } from "../Core/Error.js";
import { Logger } from "../Utils/Logger.js";
import { pyRepr } from "../Utils/Scripting/ScriptWriter.js";

import { frameTiles, readTileGroup, type TileGroup, type RenderTile } from "./TileGroup.js";

/** One graph edge, srcPass.srcField -> dstPass.dstField (native: RenderGraph::EdgeData). */
export interface RenderGraphEdge {
    srcPass: string;
    srcField: string;
    dstPass: string;
    dstField: string;
}

interface CompiledPass {
    name: string;
    pass: RenderPass;
    /** field name -> allocated or externally-bound resource */
    resources: Map<string, Resource>;
}

/** TextureChannelFlags values used by markOutput (RGB is native's default). */
const kChannelsRGB = 7;
const kChannelNames: Record<number, string> = {
    1: "TextureChannelFlags.Red",
    2: "TextureChannelFlags.Green",
    4: "TextureChannelFlags.Blue",
    8: "TextureChannelFlags.Alpha",
    15: "TextureChannelFlags.RGBA",
};

/**
 * Graph executions in progress. A graph executed from inside a pass (MultiViewSubgraph's per-view graphs) is nested and
 * leaves the profiler frame to the outermost execution.
 */
let gExecuteDepth = 0;

/** A Python dict (PyProxy) or plain object as a plain object. */
function toPlainDict(d: unknown): Record<string, unknown> {
    const proxy = d as { toJs?: (o: object) => unknown } | null | undefined;
    if (proxy && typeof proxy.toJs === "function") return proxy.toJs({ dict_converter: Object.fromEntries }) as Record<string, unknown>;
    return (d as Record<string, unknown> | null | undefined) ?? {};
}

export class RenderGraph {
    private readonly aliases = new Map<string,{pass: RenderPass; spec: PassExpansion; connected: Set<string>}>();
    private readonly tileGroups: TileGroup[] = [];
    private authoredEdges: RenderGraphEdge[] = [];
    private authoredOutputs: {pass:string; field:string; masks:Set<number>}[] = [];
    private authoredInputs = new Map<string,Resource>();
    private invalidated(): void { this.compiled = null; }
    private passes = new Map<string, RenderPass>();
    private edges: RenderGraphEdge[] = [];
    private outputs: { pass: string; field: string; masks: Set<number> }[] = [];
    private externalInputs = new Map<string, Resource>();
    private renderSettingsKey: string | null = null;
    private compiled: CompiledPass[] | null = null;
    private allocated = new Map<string, Resource>(); // "pass.field" -> resource
    /** Persistent fields keep their resource across recompiles while the field is unchanged. */
    private persistent = new Map<string, { field: Field; resolved: string; resolve: boolean; resource: Resource }>();
    private rawBufferBudget: number | undefined;
    private defaultDims: [number, number] = [1920, 1080];
    /** Format for Unknown-format outputs (native: swapchain format; web keeps float for oracle parity). */
    private defaultFormat = ResourceFormat.RGBA32Float;

    constructor(
        public readonly device: Device,
        public name = "RenderGraph",
    ) {}

    // Python spellings of the graph API (RenderGraph's pybind11 bindings; dicts may arrive as PyProxies).
    /** Mirrors RenderGraph::createPass (python `create_pass` / `createPass`). */
    createPass(passName: string, passType: string, dict: unknown = {}): RenderPass {
        return this.addPass(createPass(this.device, passType, toPlainDict(dict)), passName);
    }
    create_pass(passName: string, passType: string, dict: unknown = {}): RenderPass {
        return this.createPass(passName, passType, dict);
    }
    remove_pass(name: string): void {
        this.removePass(name);
    }
    update_pass(name: string, dict: unknown): void {
        this.updatePass(name, toPlainDict(dict));
    }
    add_edge(src: string, dst: string): void {
        this.addEdge(src, dst);
    }
    remove_edge(src: string, dst: string): void {
        this.removeEdge(src, dst);
    }
    mark_output(name: string, mask?: number): void {
        this.markOutput(name, mask);
    }
    unmark_output(name: string): void {
        this.unmarkOutput(name);
    }
    get_pass(name: string): RenderPass | undefined {
        return this.getPass(name);
    }
    get_output(name: string): Texture | undefined {
        return this.getOutput(name);
    }
    /** Python `g["pass"]` (Pyodide subscripts JS objects through `get`). */
    get(name: string): RenderPass | undefined {
        return this.getPass(name);
    }
    /** Mirrors the python `print`: the graph as a script (§9: the web's exporter dialect, not native IR). */
    print(): void {
        Logger.info(this.exportScript());
    }

    /** An explicit schedule over ordinary graph nodes; no pipeline is created by the group. */
    addTileGroup(value: unknown): void {
        const group = readTileGroup(toPlainDict(value), this.passes);
        if (group.members.some(n => this.tileGroups.some(g => g.members.includes(n))))
            throw new RuntimeError("GlassTileScopeMismatch: overlapping tile groups.");
        this.tileGroups.push(group);
        this.invalidated();
    }

    /** Reconnect the public legacy alias after importing its visible member nodes. */
    restorePassGroup(id: string, type: string, props: unknown, connected: unknown): void {
        const first = this.passes.get(id);
        if (!first) throw new RuntimeError(`GlassMigrationError: missing owner '${id}'.`);
        const macro = createPass(this.device,type,toPlainDict(props));
        const values = Array.isArray(connected) ? connected : (connected as {toJs?(): unknown})?.toJs?.();
        if (!Array.isArray(values) || values.some(v => typeof v !== "string"))
            throw new RuntimeError("GlassMigrationError: expected a list of connected public input names.");
        const current = macro.expandGraph?.(id, () => this.configureGroup(id), this.passes);
        current?.configure(new Set(values));
        if (!current) throw new RuntimeError(`GlassMigrationError: '${type}' has no expansion.`);
        const matches = (layout: PassExpansion) =>
            this.tileGroups.findIndex(g => JSON.stringify(g) === JSON.stringify(layout.group));
        const spec = matches(current) >= 0 ? current : current.previousLayout?.() ?? current;
        const members = new Set(spec.passes.map(([name]) => name));
        const groupIndex = this.tileGroups.findIndex(g => JSON.stringify(g) === JSON.stringify(spec.group));
        const incoming = new Map<string,string>();
        const outgoing = new Map<string,string>();
        for (const [port,refs] of Object.entries(spec.inputs)) {
            if (values.includes(port)) for (const ref of refs) incoming.set(ref,id+"."+port);
        }
        for (const [port,ref] of Object.entries(spec.outputs)) outgoing.set(ref,id+"."+port);
        const mappedEdges: RenderGraphEdge[] = [];
        const seen = new Set<string>();
        const attached = new Map<string, Set<string>>();
        const internal = new Set(spec.edges.map(e=>JSON.stringify(e)));
        if (groupIndex < 0 || spec.passes.some(([name,p]) => {
            const member = this.passes.get(name);
            return member !== p;
        }))
            throw new RuntimeError(`GlassMigrationError: member layout of '${id}' differs from its export.`);
        for (const e of this.authoredEdges) {
            let src = e.srcField ? e.srcPass+"."+e.srcField : e.srcPass;
            let dst = e.dstField ? e.dstPass+"."+e.dstField : e.dstPass;
            if (members.has(e.srcPass) && members.has(e.dstPass)) {
                if (!internal.delete(JSON.stringify([src,dst]))) throw new RuntimeError(`GlassMigrationError: unexpected internal edge ${src} -> ${dst}.`);
                continue;
            }
            if (members.has(e.srcPass)) src = !e.srcField ? id : outgoing.get(src) ?? "";
            if (members.has(e.dstPass)) {
                const exact = dst;
                dst = !e.dstField ? id : incoming.get(dst) ?? "";
                if (e.dstField && dst) {
                    const k = JSON.stringify([src,dst]);
                    if (!attached.has(k)) attached.set(k,new Set());
                    attached.get(k)!.add(exact);
                }
            }
            if (!src || !dst) throw new RuntimeError(`GlassMigrationError: unknown public port on '${id}'.`);
            const key = JSON.stringify([src,dst]);
            if (seen.has(key)) continue;
            seen.add(key);
            const [srcPass,srcField] = splitFieldRef(src), [dstPass,dstField] = splitFieldRef(dst);
            mappedEdges.push({srcPass,srcField,dstPass,dstField});
        }
        for (const [k,ports] of attached) {
            const [,target] = JSON.parse(k) as [string,string];
            const port = splitFieldRef(target)[1];
            if (spec.inputs[port]?.some(ref => !ports.has(ref)))
                throw new RuntimeError(`GlassMissingEdge: incomplete imported fan-out for ${target}.`);
        }
        if (internal.size) throw new RuntimeError(`GlassMissingEdge: missing internal edge on '${id}'.`);
        const outputs = this.authoredOutputs.map(o => {
            if (!members.has(o.pass)) return o;
            const publicRef = outgoing.get(o.pass+"."+o.field);
            if (!publicRef) throw new RuntimeError(`GlassTileScopeMismatch: marked member output '${o.pass}.${o.field}'.`);
            const [pass,field] = splitFieldRef(publicRef);
            return {pass,field,masks:o.masks};
        });
        if (spec !== current) {
            for (const [name,node] of current.passes) {
                if (members.has(name) && this.passes.get(name) === node) continue;
                if (this.passes.has(name) && !(name === id && members.has(id) && this.passes.get(id)?.type === "GlassRefractionTrace")) throw new RuntimeError(`GlassMigrationError: member collision at '${name}'.`);
                node.name = name;
                if (this.scene) node.setScene(this.scene);
                this.passes.set(name,node);
            }
            this.tileGroups[groupIndex] = current.group;
        }
        this.authoredEdges = mappedEdges;
        this.authoredOutputs = outputs;
        this.aliases.set(id,{pass:macro,spec:current,connected:new Set(values)});
        this.syncRoutes();
    }

    private mapPort(ref: string, input: boolean): string[] {
        const [id,port] = splitFieldRef(ref);
        const alias = this.aliases.get(id);
        if (!alias) return [ref];
        const spec = alias.spec;
        if (!port) return [input ? spec.group.members[0]! : spec.passes[spec.passes.length-1]![0]];
        if (input) return spec.inputs[port] ?? [ref];
        return [spec.outputs[port] ?? ref];
    }

    /** Only an authoring edit can change the expanded nodes or their wiring. */
    private configureGroup(id: string): void {
        const alias = this.aliases.get(id);
        if (!alias) return;
        const previous = new Map(alias.spec.passes);
        const connected = new Set(this.authoredEdges.filter(e=>e.dstPass===id && e.dstField).map(e=>e.dstField));
        for (const ref of this.authoredInputs.keys()) {
            const [owner,port] = splitFieldRef(ref);
            if (owner === id) connected.add(port);
        }
        alias.connected = connected;
        alias.spec.configure(connected);
        for (const [name,node] of alias.spec.passes) {
            const existing = this.passes.get(name);
            if (existing && existing !== node)
                throw new RuntimeError(`GlassMigrationError: '${id}' cannot allocate member '${name}'.`);
            previous.delete(name);
        }
        for (const name of previous.keys()) this.passes.delete(name);
        for (const [name,node] of alias.spec.passes) {
            if (this.passes.has(name)) continue;
            node.name = name;
            if (this.scene) node.setScene(this.scene);
            this.passes.set(name,node);
        }
        this.syncRoutes();
    }

    /** Materialize the legacy port aliases onto the graph's registered pass instances. */
    private syncRoutes(): void {
        const edge = (src:string,dst:string): RenderGraphEdge => {
            const [srcPass,srcField] = splitFieldRef(src), [dstPass,dstField] = splitFieldRef(dst);
            return {srcPass,srcField,dstPass,dstField};
        };
        this.edges = [];
        for (const {spec} of this.aliases.values())
            for (const [src,dst] of spec.edges) this.edges.push(edge(src,dst));
        for (const e of this.authoredEdges) {
            const src = this.mapPort(e.srcField ? e.srcPass+"."+e.srcField : e.srcPass,false)[0]!;
            const dest = e.dstField ? e.dstPass+"."+e.dstField : e.dstPass;
            for (const dst of this.mapPort(dest,true)) this.edges.push(edge(src,dst));
        }
        this.outputs = this.authoredOutputs.map(o=>{
            const [pass,field] = splitFieldRef(this.mapPort(o.pass+"."+o.field,false)[0]!);
            return {pass,field,masks:o.masks};
        });
        this.externalInputs.clear();
        for (const [ref,resource] of this.authoredInputs)
            for (const port of this.mapPort(ref,true)) this.externalInputs.set(port,resource);
        this.invalidated();
    }

    /** An explicit structural edit takes ownership of the visible nodes and edges. */
    private detachGroup(id: string): void {
        const alias = this.aliases.get(id)!;
        const physicalEdges: RenderGraphEdge[] = [];
        const physicalEdge = (src:string,dst:string) => {
            const [srcPass,srcField] = splitFieldRef(src), [dstPass,dstField] = splitFieldRef(dst);
            physicalEdges.push({srcPass,srcField,dstPass,dstField});
        };
        for (const [src,dst] of alias.spec.edges) physicalEdge(src,dst);
        for (const e of this.authoredEdges) {
            const src = e.srcField ? e.srcPass+"."+e.srcField : e.srcPass;
            const dst = e.dstField ? e.dstPass+"."+e.dstField : e.dstPass;
            for (const ref of e.dstPass === id ? this.mapPort(dst,true) : [dst])
                physicalEdge(e.srcPass === id ? this.mapPort(src,false)[0]! : src,ref);
        }
        this.authoredEdges = physicalEdges;
        this.authoredOutputs = this.authoredOutputs.map(o=>{
            if (o.pass !== id) return o;
            const [pass,field] = splitFieldRef(this.mapPort(id+"."+o.field,false)[0]!);
            return {pass,field,masks:o.masks};
        });
        for (const [ref,resource] of [...this.authoredInputs]) {
            if (splitFieldRef(ref)[0] !== id) continue;
            this.authoredInputs.delete(ref);
            for (const port of this.mapPort(ref,true)) this.authoredInputs.set(port,resource);
        }
        this.aliases.delete(id);
        this.syncRoutes();
    }

    /** Returns true if `id` is currently an attached macro pass group (e.g. `GlassRefraction`). */
    isPassGroup(id: string): boolean {
        return this.aliases.has(id);
    }

    /**
     * Detaches an expanded macro pass group (e.g. `GlassRefraction`) into first-class editable nodes and edges
     * (A424 / N4). Once detached, member passes can be rewired, interposed, or edited freely and `exportScript()`
     * serializes the edited graph directly without `restorePassGroup`.
     */
    detachPassGroup(id: string): {
        readonly members: readonly string[];
        readonly edges: readonly (readonly [string, string])[];
        readonly inputs: Readonly<Record<string, readonly string[]>>;
        readonly outputs: Readonly<Record<string, string>>;
    } {
        const alias = this.aliases.get(id);
        if (!alias) throw new ArgumentError(`RenderGraph '${this.name}': '${id}' is not an attached pass group.`);
        const snapshot = {
            members: alias.spec.passes.map(([name]) => name),
            edges: alias.spec.edges.map(([s, d]) => [s, d] as const),
            inputs: Object.fromEntries(Object.entries(alias.spec.inputs).map(([k, v]) => [k, [...v]])),
            outputs: { ...alias.spec.outputs },
        };
        this.detachGroup(id);
        return snapshot;
    }

    private memberOwner(name: string): string | undefined {
        for (const [id,{spec}] of this.aliases)
            if (spec.passes.some(([member])=>member===name)) return id;
        return undefined;
    }

    /** Mirrors RenderGraph::addPass. */
    addPass(pass: RenderPass, name: string): RenderPass {
        if (this.passes.has(name)) {
            if ([...this.aliases.values()].some(a=>a.spec.passes.some(([n])=>n===name)))
                throw new RuntimeError(`GlassMigrationError: generated member '${name}' already exists.`);
            throw new ArgumentError(`Pass '${name}' already exists`);
        }
        if (pass.expandGraph) {
            const spec = pass.expandGraph(name, () => this.configureGroup(name));
            pass.name = name;
            this.aliases.set(name,{pass,spec,connected:new Set()});
            try {
                this.configureGroup(name);
                this.addTileGroup(spec.group);
            } catch (error) {
                this.aliases.delete(name);
                throw error;
            }
            return pass;
        }
        this.passes.set(name, pass);
        pass.name = name;
        if (this.scene) pass.setScene(this.scene);
        this.invalidated();
        return pass;
    }

    /** Mirrors RenderGraph::updatePass: recreates the pass from `props` alone (unset properties revert to defaults). */
    updatePass(name: string, props: Properties | Record<string, unknown>): void {
        const alias = this.aliases.get(name);
        if (alias) {
            const fresh = createPass(this.device,alias.pass.type || alias.pass.constructor.name,props);
            const spec = fresh.expandGraph!(name, () => this.configureGroup(name));
            const replaced = new Map(alias.spec.passes);
            spec.configure(alias.connected);
            for (const [id] of spec.passes)
                if (this.passes.has(id) && !replaced.has(id))
                    throw new RuntimeError(`GlassMigrationError: '${name}' cannot allocate member '${id}'.`);
            fresh.name = name;
            for (const [id] of replaced) this.passes.delete(id);
            this.aliases.set(name,{pass:fresh,spec,connected:alias.connected});
            this.configureGroup(name);
            return;
        }
        const owner = this.memberOwner(name);
        if (owner) this.detachGroup(owner);
        const old = this.passes.get(name);
        if (!old) throw new ArgumentError(`Can't update render pass '${name}'. Pass doesn't exist.`);
        const pass = createPass(this.device, old.type || old.constructor.name, props);
        pass.name = name;
        this.passes.set(name, pass);
        if (this.scene) pass.setScene(this.scene);
        this.invalidated();
    }

    removePass(name: string): void {
        const alias = this.aliases.get(name);
        const owner = this.memberOwner(name);
        if (!alias && owner) this.detachGroup(owner);
        const removed = new Set(alias ? alias.spec.passes.map(([id])=>id) : [name]);
        this.aliases.delete(name);
        for (const id of removed) this.passes.delete(id);
        const group = this.tileGroups.find(g=>g.members.some(id=>removed.has(id)));
        if (group) this.tileGroups.splice(this.tileGroups.indexOf(group),1);
        this.authoredEdges = this.authoredEdges.filter(e=>!removed.has(e.srcPass) && !removed.has(e.dstPass));
        this.authoredOutputs = this.authoredOutputs.filter(o=>!removed.has(o.pass));
        for (const key of this.authoredInputs.keys()) if (removed.has(splitFieldRef(key)[0])) this.authoredInputs.delete(key);
        for (const id of this.aliases.keys()) this.configureGroup(id);
        this.syncRoutes();
    }

    getPass(name: string): RenderPass | undefined {
        return this.passes.get(name);
    }

    /** Pass entries (name→pass) in insertion order, for UI/introspection. */
    getPasses(): { name: string; pass: RenderPass }[] {
        return [...this.passes].map(([name, pass]) => ({ name, pass }));
    }

    /** Edges in addEdge order (fresh copies), for UI/introspection. */
    getEdges(): RenderGraphEdge[] {
        return this.edges.map((e) => ({ ...e }));
    }

    /** Mirrors RenderGraph::addEdge("srcPass.field", "dstPass.field"). */
    addEdge(src: string, dst: string): void {
        const [srcPass, srcField] = splitFieldRef(src);
        const [dstPass, dstField] = splitFieldRef(dst);
        if (Boolean(srcField) !== Boolean(dstField)) throw new ArgumentError("addEdge: an execution edge requires two node names.");
        if (!this.passes.has(srcPass)) throw new ArgumentError(`addEdge: unknown source pass '${srcPass}'`);
        if (!this.passes.has(dstPass)) throw new ArgumentError(`addEdge: unknown destination pass '${dstPass}'`);
        // Old sky graphs routed the diffuse AOV to a specular cone input.
        if (srcField === "bentNormal" && dstField === "bentNormal" &&
            this.passes.get(srcPass)!.type === "SkyVisibility" &&
            ["DeferredLighting", "StyleShade"].includes(this.passes.get(dstPass)!.type)) {
            Logger.info(`RenderGraph '${this.name}': migrated obsolete sky specular edge '${src}' -> '${dst}'.`);
            return;
        }
        this.authoredEdges.push({srcPass,srcField,dstPass,dstField});
        if (this.aliases.has(dstPass)) this.configureGroup(dstPass);
        else this.syncRoutes();
    }

    /** Mirrors RenderGraph::removeEdge(src, dst). */
    removeEdge(src: string, dst: string): void {
        const [srcPass, srcField] = splitFieldRef(src);
        const [dstPass, dstField] = splitFieldRef(dst);
        const matches = (e:RenderGraphEdge) => e.srcPass===srcPass && e.srcField===srcField &&
            e.dstPass===dstPass && e.dstField===dstField;
        if (!this.authoredEdges.some(matches) && this.edges.some(matches)) {
            for (const owner of new Set([this.memberOwner(srcPass),this.memberOwner(dstPass)]))
                if (owner) this.detachGroup(owner);
        }
        this.authoredEdges = this.authoredEdges.filter(
            (e) => !(e.srcPass === srcPass && e.srcField === srcField && e.dstPass === dstPass && e.dstField === dstField),
        );
        if (this.aliases.has(dstPass)) this.configureGroup(dstPass);
        else this.syncRoutes();
    }

    /**
     * Mirrors RenderGraph::markOutput: `mask` (TextureChannelFlags, default RGB) selects
     * what frame capture writes; marking again adds a mask; "*" marks every available output.
     */
    markOutput(ref: string, mask = kChannelsRGB): void {
        if (mask === 0) throw new Error("Mask must be non-empty");
        if (ref === "*") {
            for (const o of this.getAvailableOutputs()) this.markOutput(o, mask);
            return;
        }
        const [pass, field] = splitFieldRef(ref);
        if (!field) throw new ArgumentError("markOutput requires a pass.field reference");
        const existing = this.authoredOutputs.find((o) => o.pass === pass && o.field === field);
        if (existing) {
            existing.masks.add(mask);
            return;
        }
        this.authoredOutputs.push({ pass, field, masks: new Set([mask]) });
        this.syncRoutes();
    }

    /** Mirrors RenderGraph::getOutputMasks (by output index, in mark order). */
    getOutputMasks(index: number): Set<number> {
        return new Set(this.outputs[index]?.masks ?? []);
    }

    /** Mirrors RenderGraph::getAvailableOutputs: every output field of every pass, "Pass.field". */
    getAvailableOutputs(): string[] {
        const out: string[] = [];
        for (const [name, pass] of this.passes) {
            const compileData: CompileData = { defaultTexDims: this.defaultDims, defaultTexFormat: this.defaultFormat, connectedResources: new RenderPassReflection() };
            for (const f of pass.reflect(compileData).fields) if (f.isOutput() && !(f.flags_ & FieldFlags.TileLocal)) out.push(`${name}.${f.name_}`);
        }
        return out;
    }

    /** Mirrors RenderGraph::unmarkOutput. */
    unmarkOutput(ref: string): void {
        const [pass, field] = splitFieldRef(ref);
        this.authoredOutputs = this.authoredOutputs.filter((o) => !(o.pass === pass && o.field === field));
        this.syncRoutes();
    }

    /**
     * Mirrors RenderGraphExporter: a python script reproducing this graph.
     * Divergence (docs §9): emits the camelCase dialect of the upstream
     * image-test graphs (what runGraphScript executes) rather than the native
     * snake_case IR.
     */
    exportScript(): string {
        let varName = this.name.replace(/\W/g, "_");
        if (/^\d/.test(varName)) varName = "_" + varName;
        const fn = `render_graph_${varName}`;
        const lines = ["from falcor import *", "", `def ${fn}():`, `    g = RenderGraph(${pyRepr(this.name)})`];
        for (const [name, pass] of this.passes) {
            pass.validateGraph(this.name);
            const live = pass.getProperties();
            const props = [...live.entries()].length > 0 ? live : pass.creationProps;
            lines.push(`    g.addPass(createPass(${pyRepr(pass.type || pass.constructor.name)}, ${pyRepr(props?.toJSON() ?? {})}), ${pyRepr(name)})`);
        }
        for (const group of this.tileGroups) lines.push(`    g.addTileGroup(${pyRepr(group)})`);
        for (const e of this.edges) lines.push(`    g.addEdge(${pyRepr(e.srcField ? `${e.srcPass}.${e.srcField}` : e.srcPass)}, ${pyRepr(e.dstField ? `${e.dstPass}.${e.dstField}` : e.dstPass)})`);
        for (const o of this.outputs)
            for (const mask of o.masks) lines.push(`    g.markOutput(${pyRepr(`${o.pass}.${o.field}`)}${mask === kChannelsRGB ? "" : `, ${kChannelNames[mask] ?? mask}`})`);
        for (const [id,alias] of this.aliases) lines.push(`    g.restorePassGroup(${pyRepr(id)}, ${pyRepr(alias.pass.type || alias.pass.constructor.name)}, ${pyRepr(alias.pass.getProperties().toJSON())}, ${pyRepr([...alias.connected].sort())})`);
        lines.push("    return g", "", `${varName} = ${fn}()`, `try: m.addGraph(${varName})`, "except NameError: None", "");
        return lines.join("\n");
    }

    /** Mirrors RenderGraph::setInput: binds an external resource to an unconnected input. */
    setInput(ref: string, resource: Resource): void {
        const [id,port] = splitFieldRef(ref);
        if (!port) throw new ArgumentError("setInput requires a pass.field reference");
        if (this.authoredInputs.get(ref) === resource) return;
        this.authoredInputs.set(ref,resource);
        if (this.aliases.has(id)) this.configureGroup(id);
        else this.syncRoutes();
    }

    private scene: import("../Scene/Scene.js").Scene | null = null;

    /** Mirrors RenderGraph::setScene: forwards to all passes. */
    setScene(scene: import("../Scene/Scene.js").Scene | null): void {
        this.scene = scene;
        for (const pass of this.passes.values()) pass.setScene(scene);
        this.invalidated();
    }

    /** Mirrors RenderGraph::renderOverlayUI: each executed pass draws its overlay (none before compile). */
    renderOverlayUI(drawList: import("../Utils/UI/OverlayDrawList.js").OverlayDrawList): void {
        for (const { pass } of this.compiled ?? []) pass.renderOverlayUI(drawList);
    }

    /** Mirrors RenderGraph::onResize(targetFbo): size-0 fields and Unknown formats follow the target. */
    onResize(width: number, height: number, format?: ResourceFormat): void {
        this.defaultDims = [width, height];
        if (format !== undefined && format !== ResourceFormat.Unknown) this.defaultFormat = format;
        this.invalidated();
    }

    /** Mirrors RenderGraph::getOutput (texture outputs; see getOutputResource for buffers). */
    getOutput(ref: string): Texture | undefined {
        const r = this.allocated.get(this.mapPort(ref,false)[0]!);
        return r instanceof Texture ? r : undefined;
    }

    getOutputResource(ref: string): Resource | undefined {
        return this.allocated.get(this.mapPort(ref,false)[0]!);
    }

    /** Marked output refs ("Pass.field"), in mark order (RenderGraph::getOutputName). */
    getOutputNames(): string[] {
        return this.authoredOutputs.map((o) => `${o.pass}.${o.field}`);
    }

    /** Topological order over pass dependencies (RenderGraphCompiler::sortPasses). */
    private sortPasses(): string[] {
        const inDegree = new Map<string, number>();
        const adj = new Map<string, Set<string>>();
        const groups = new Map<string,TileGroup>();
        for (const group of this.tileGroups) for (const member of group.members) groups.set(member,group);
        const unit = (id: string) => groups.get(id)?.members[0] ?? id;
        for (const name of this.passes.keys()) {
            inDegree.set(unit(name), 0);
            adj.set(unit(name), new Set());
        }
        for (const e of this.edges) {
            const a = unit(e.srcPass), b = unit(e.dstPass);
            if (a === b && groups.has(a)) {
                const members = groups.get(a)!.members;
                if (members.indexOf(e.srcPass) >= members.indexOf(e.dstPass))
                    throw new RuntimeError("GlassTileScopeMismatch: backward edge inside tile group.");
                continue;
            }
            if (!adj.get(a)!.has(b)) {
                adj.get(a)!.add(b);
                inDegree.set(b, inDegree.get(b)! + 1);
            }
        }
        const queue = [...inDegree.keys()].filter((n) => inDegree.get(n) === 0);
        const order: string[] = [];
        while (queue.length) {
            const n = queue.shift()!;
            order.push(...(groups.get(n)?.members ?? [n]));
            for (const m of adj.get(n)!) {
                inDegree.set(m, inDegree.get(m)! - 1);
                if (inDegree.get(m) === 0) queue.push(m);
            }
        }
        if (order.length !== this.passes.size) throw new RuntimeError("Render graph contains a cycle");
        return order;
    }

    /** Mirrors RenderGraphCompiler::compile + ResourceCache::allocateResources. */
    /** Restricts this graph to bounded raw buffers. Checked before allocating reflected resources. */
    setRawBufferBudget(bytes: number): void {
        if (!Number.isSafeInteger(bytes) || bytes <= 0) throw new RuntimeError("Invalid graph buffer budget.");
        this.rawBufferBudget = bytes;
        this.invalidated();
    }

    compile(ctx: RenderContext): void {
        if (!this.tileGroups.length) return this.compilePasses(ctx);

        // A tile graph can allocate both record buffers before a later texture allocation fails.
        const previous = this.ownedResources();
        const allocated = new Map(this.allocated);
        const persistent = new Map(this.persistent);
        try {
            this.compilePasses(ctx);
        } catch (error) {
            for (const resource of this.ownedResources()) if (!previous.has(resource)) resource.destroy();
            this.allocated = allocated;
            this.persistent = persistent;
            throw error;
        }
        const current = this.ownedResources();
        if (previous.size) ctx.submit();
        for (const resource of previous) if (!current.has(resource)) resource.destroy();
    }

    private compilePasses(ctx: RenderContext): void {
        const order = this.sortPasses();
        this.allocated.clear();

        // Per-pass CompileData carrying connectedResources: the already-reflected
        // source fields feeding this pass's inputs, renamed to the input field
        // (mirrors RenderGraphCompiler::prepPassCompilationData). Topological
        // order guarantees sources reflect before consumers.
        const reflections = new Map<string, ReturnType<RenderPass["reflect"]>>();
        const compileDatas = new Map<string, CompileData>();
        for (const name of order) {
            const connected = new RenderPassReflection();
            for (const e of this.edges) {
                if (e.dstPass !== name) continue;
                const srcField = reflections.get(e.srcPass)?.getField(e.srcField);
                if (srcField) connected.addConnectedField(e.dstField, srcField);
            }
            for (const [ref, res] of this.externalInputs) {
                if (!ref.startsWith(`${name}.`)) continue;
                const f = connected.addInput(ref.slice(name.length + 1), "External input resource");
                if (res instanceof Texture) {
                    f.format(res.format).resourceType(resourceTypeToFieldType(res.type), res.width, res.height, res.depth, res.sampleCount, res.mipCount, res.arraySize);
                } else if (res instanceof Buffer) {
                    f.rawBuffer(res.size);
                }
            }
            const compileData: CompileData = { defaultTexDims: this.defaultDims, defaultTexFormat: this.defaultFormat, connectedResources: connected };
            compileData.inputSource = (field, pass = name) => {
                const external = this.externalInputs.get(`${pass}.${field}`);
                if (external) return { owner: external, type: "External", field: "" };
                const edge = this.edges.find(e => e.dstPass === pass && e.dstField === field);
                return edge && { owner: edge.srcPass, type: this.passes.get(edge.srcPass)!.type, field: edge.srcField };
            };
            this.passes.get(name)!.validateGraph(this.name);
            compileData.passProperties = id => this.passes.get(id)?.getProperties();
            compileData.tileGroup = this.tileGroups.find(g => g.members.includes(name));
            compileDatas.set(name, compileData);
            reflections.set(name, this.passes.get(name)!.reflect(compileData));
        }

        for (const [name,r] of reflections) {
            for (const f of r.fields) {
                if (!(f.flags_ & FieldFlags.TileLocal)) continue;
                const group = compileDatas.get(name)?.tileGroup;
                if (!group || this.outputs.some(o => o.pass === name && o.field === f.name_)
                    || this.edges.some(e => e.srcPass === name && e.srcField === f.name_ && !group.members.includes(e.dstPass)))
                    throw new RuntimeError(`GlassTileScopeMismatch: '${name}.${f.name_}' is tile-local.`);
            }
        }

        if (this.rawBufferBudget !== undefined) {
            for (const edge of this.edges) {
                const source = reflections.get(edge.srcPass)?.getField(edge.srcField);
                const target = reflections.get(edge.dstPass)?.getField(edge.dstField);
                if (!source?.isOutput() || !target?.isInput() || target.type_ !== FieldType.RawBuffer
                    || source.type_ !== FieldType.RawBuffer || target.width !== source.width) {
                    throw new RuntimeError(`Incompatible physics edge '${edge.srcPass}.${edge.srcField}' to '${edge.dstPass}.${edge.dstField}'.`);
                }
            }
            for (const output of this.outputs) {
                if (!reflections.get(output.pass)?.getField(output.field)?.isOutput()) {
                    throw new RuntimeError(`Unknown physics output '${output.pass}.${output.field}'.`);
                }
            }
            let bytes = 0;
            const limits = this.device.gpuDevice.limits;
            const maxBuffer = Math.min(limits.maxStorageBufferBindingSize, limits.maxBufferSize);
            for (const [name, reflection] of reflections) {
                for (const field of reflection.fields) {
                    if (!field.isInternal() && !field.isOutput()) continue;
                    if (field.type_ !== FieldType.RawBuffer || !Number.isSafeInteger(field.width)
                        || field.width < 4 || field.width % 4 !== 0 || field.width > maxBuffer) {
                        throw new RuntimeError(`Invalid raw physics resource '${name}.${field.name_}'.`);
                    }
                    bytes += field.width;
                    if (bytes > this.rawBufferBudget) throw new RuntimeError("Physics graph exceeds its reflected buffer budget.");
                }
            }
        }

        const compiled: CompiledPass[] = [];
        const livePersistent = new Set<string>();
        for (const name of order) {
            const pass = this.passes.get(name)!;
            const reflection = reflections.get(name)!;
            const resources = new Map<string, Resource>();
            for (const [ref, resource] of this.externalInputs) {
                if (!(resource instanceof Buffer) || !ref.startsWith(`${name}.`)) continue;
                const field = reflection.getField(ref.slice(name.length + 1));
                const fromEdge = this.edges.some((edge) => `${edge.dstPass}.${edge.dstField}` === ref);
                if (!field?.isInput() || field.isOutput() || field.type_ !== FieldType.RawBuffer ||
                    (field.width !== 0 && field.width !== resource.size) || fromEdge) {
                    // width 0 = unsized input (e.g. GBufferRaster.clipBuffer: one float4 per instance); a sized input must match.
                    throw new RuntimeError(`Invalid external raw buffer binding '${ref}'.`);
                }
            }

            for (const field of reflection.fields) {
                const key = `${name}.${field.name_}`;

                if (field.isInput() && !field.isOutput()) {
                    const edge = this.edges.find((e) => e.dstPass === name && e.dstField === field.name_);
                    if (edge) {
                        const src = this.allocated.get(`${edge.srcPass}.${edge.srcField}`);
                        if (!src) throw new RuntimeError(`Edge source ${edge.srcPass}.${edge.srcField} not allocated`);
                        resources.set(field.name_, src);
                        continue;
                    }
                    const external = this.externalInputs.get(key);
                    if (external) {
                        resources.set(field.name_, external);
                        continue;
                    }
                    if (!field.isOptional()) {
                        const prefix = compileDatas.get(name)?.tileGroup ? "GlassMissingEdge: " : "";
                        throw new RuntimeError(`${prefix}Required input '${key}' is not connected`);
                    }
                    continue;
                }

                // Optional outputs are only allocated when consumed: connected to an
                // edge or marked as a graph output (RenderGraphCompiler::isResourceUsed —
                // unallocated optional outputs read back as null in RenderData, which
                // passes use to drive their is_valid_* defines).
                const isGraphOutput = this.outputs.some((o) => o.pass === name && o.field === field.name_);
                if (field.isOptional() && field.isOutput() && !field.isInput()) {
                    const consumed = isGraphOutput || this.edges.some((e) => e.srcPass === name && e.srcField === field.name_);
                    if (!consumed) continue;
                }

                // Output / internal / input-output: allocate, merging the connected inputs'
                // requirements (ResourceCache::registerField alias path).
                const merged = field.clone();
                if (isGraphOutput && merged.bindFlags_ !== ResourceBindFlags.None) merged.bindFlags_ |= ResourceBindFlags.ShaderResource;
                // Resolve bind flags if the output or any connected input left them None
                // (native computes this per alias before merge; merge ORs the flags).
                let resolve = field.bindFlags_ === ResourceBindFlags.None;
                for (const e of this.edges.filter((e) => e.srcPass === name && e.srcField === field.name_)) {
                    const dstField = reflections.get(e.dstPass)?.getField(e.dstField);
                    if (!dstField) continue;
                    resolve ||= dstField.bindFlags_ === ResourceBindFlags.None;
                    merged.merge(dstField);
                }
                if (!merged.isValid()) throw new RuntimeError(`RenderGraph: field '${key}' is invalid`);
                // Input-output passthrough: bind the connected source instead of allocating.
                if (field.isInput() && field.isOutput()) {
                    const edge = this.edges.find((e) => e.dstPass === name && e.dstField === field.name_);
                    if (edge) {
                        const src = this.allocated.get(`${edge.srcPass}.${edge.srcField}`)!;
                        resources.set(field.name_, src);
                        this.allocated.set(key, src);
                        continue;
                    }
                }

                let resource: Resource;
                const kept = merged.isPersistent() ? this.persistent.get(key) : undefined;
                const resolved = this.resolvedKey(merged);
                if (kept && kept.field.equals(merged) && kept.resolved === resolved && kept.resolve === resolve) {
                    resource = kept.resource;
                } else {
                    resource = this.allocateResource(merged, resolve);
                    if (merged.isPersistent()) this.persistent.set(key, { field: merged, resolved, resolve, resource });
                }
                if (merged.isPersistent()) livePersistent.add(key);
                resources.set(field.name_, resource);
                this.allocated.set(key, resource);
            }

            pass.compile(ctx, compileDatas.get(name)!);
            compiled.push({ name, pass, resources });
        }
        for (const key of this.persistent.keys()) if (!livePersistent.has(key)) this.persistent.delete(key);
        this.compiled = compiled;
        Logger.info(`RenderGraph '${this.name}' compiled: ${order.join(" -> ")}`);
    }

    /** Distinct resources the last compile allocated for pass fields; external inputs are bound, not owned. */
    private ownedResources(): Set<Resource> {
        const owned = new Set<Resource>(this.allocated.values());
        for (const { resource } of this.persistent.values()) owned.add(resource);
        for (const external of this.externalInputs.values()) owned.delete(external);
        return owned;
    }

    /** Packed bytes of the textures and buffers allocated for pass fields (external inputs excluded); 0 before compile. */
    getAllocatedBytes(): number {
        let bytes = 0;
        for (const resource of this.ownedResources()) {
            if (resource instanceof Texture) bytes += resource.getTextureSizeInBytes();
            else if (resource instanceof Buffer) bytes += resource.size;
        }
        return bytes;
    }

    /**
     * Destroys every texture and buffer allocated for pass fields (not external inputs, not pass-internal resources)
     * and drops the compiled state; the next execute recompiles and allocates again. Web addition: native graphs free
     * their ResourceCache on destruction, which JavaScript has no deterministic hook for.
     */
    releaseResources(ctx: RenderContext): void {
        const owned = this.ownedResources();
        // Recorded commands may still reference the resources.
        if (owned.size > 0) ctx.submit();
        for (const resource of owned) resource.destroy();
        this.allocated.clear();
        this.persistent.clear();
        this.invalidated();
    }

    /** Graph-default-dependent part of a field's allocation (size-0 dims, Unknown format). */
    private resolvedKey(field: Field): string {
        const format = field.format_ === ResourceFormat.Unknown ? this.defaultFormat : field.format_;
        return `${field.width || this.defaultDims[0]}x${field.height || this.defaultDims[1]}|${format}`;
    }

    /** Mirrors ResourceCache::createResourceForPass (resolveBindFlags comes from registerField, see compile). */
    private allocateResource(field: Field, resolveBindFlags: boolean): Resource {
        let bindFlags = field.bindFlags_;

        if (field.type_ === FieldType.RawBuffer) {
            if (resolveBindFlags) bindFlags = ResourceBindFlags.UnorderedAccess | ResourceBindFlags.ShaderResource;
            return new Buffer(this.device, { size: field.width, bindFlags, memoryType: MemoryType.DeviceLocal, name: field.name_ });
        }

        let format = field.format_ === ResourceFormat.Unknown ? this.defaultFormat : field.format_;
        // WebGPU has no r8uint/r16uint storage textures: promote UAV-bound
        // narrow uint formats to r32uint (uint reads are value-identical).
        const wantsUav = resolveBindFlags || (bindFlags & ResourceBindFlags.UnorderedAccess) !== 0;
        if (wantsUav && (format === ResourceFormat.R8Uint || format === ResourceFormat.R16Uint)) {
            format = ResourceFormat.R32Uint;
        }
        if (resolveBindFlags) {
            let mask = ResourceBindFlags.UnorderedAccess | ResourceBindFlags.ShaderResource;
            // WebGPU cannot render to 1D textures.
            if ((field.isOutput() || field.isInternal()) && field.type_ !== FieldType.Texture1D) mask |= ResourceBindFlags.DepthStencil | ResourceBindFlags.RenderTarget;
            bindFlags |= mask & this.device.getFormatBindFlags(format);
        }
        return new Texture(this.device, {
            type: field.getResourceType(),
            width: field.width || this.defaultDims[0],
            height: field.height || this.defaultDims[1],
            depth: field.depth || 1,
            arraySize: field.arraySize || 1,
            mipLevels: field.mipCount || 1,
            sampleCount: field.sampleCount || 1,
            format,
            bindFlags,
            name: field.name_,
        });
    }

    /**
     * Awaits async pass initialization (asset loading). Call once before the
     * first execute (web divergence, docs §9).
     */
    async init(): Promise<void> {
        await Promise.all([...this.passes.values()].map((p) => p.initAsync()));
        this.invalidated(); // reflection may depend on loaded assets (e.g. ImageLoader size)
    }

    /** Graph-wide pass dictionary (mirrors InternalDictionary; persists across frames). */
    private readonly passDictionary = new Map<string, unknown>();

    /** Mirrors RenderGraphExe::execute (plus Mogwai's per-frame scene tick). */
    execute(ctx: RenderContext): void {
        // Mirrors RenderGraph::execute's mRecompile check (passes call requestRecompile).
        for (const pass of this.passes.values()) {
            if (pass.recompileRequested) {
                pass.recompileRequested = false;
                this.invalidated();
            }
        }
        // Mirrors IScene::UpdateFlags::RenderSettingsChanged -> passes recreate their
        // programs (scene light-usage defines changed); setScene drops cached kernels.
        if (this.scene) {
            const key = this.scene.getRenderSettingsKey();
            if (this.renderSettingsKey !== null && key !== this.renderSettingsKey) {
                for (const pass of this.passes.values()) pass.setScene(this.scene);
            }
            this.renderSettingsKey = key;
        }
        if (!this.compiled) this.compile(ctx);
        // A418: restore any prior CameraEdit/CameraShake/DollyZoom overrides before camera.beginFrame()
        // so jitter and previous-matrix history roll on the restored camera cleanly.
        if (gExecuteDepth === 0 && this.scene) {
            this.scene.restoreOwnedCameraEdit();
        }
        // Native Mogwai calls Scene::update() (camera beginFrame: jitter pattern
        // advance) before executing the graph each frame; web folds it in here.
        this.scene?.camera.beginFrame();
        const profiler = ctx.device.profilerHook;
        profiler?.startEvent("RenderGraphExe::execute()");
        const executionDictionary = new Map<string, unknown>();
        // A223 / A418 / A429: restore any prior graph-owned scene overrides before executing the outermost
        // graph so removing/disconnecting edit nodes or running an unedited graph on the same Scene is cleanly isolated.
        if (gExecuteDepth === 0 && this.scene) {
            this.scene.restoreImportedMaterials();
            this.scene.restoreImportedLighting();
            this.scene.restoreOwnedDeformationEdit();
            this.scene.restoreOwnedAnimationEdit();
            const hasObjectEdit = this.compiled!.some((step) => (step.pass.type || step.pass.constructor.name) === "ObjectEdit");
            if (!hasObjectEdit) {
                this.scene.restoreOwnedObjectEdits();
            }
        }
        gExecuteDepth++;
        try {
            const run = ({ pass, resources }: CompiledPass, tile?: RenderTile) => {
                const label = pass.name || pass.constructor.name;
                profiler?.startEvent(label);
                pass.execute(ctx, new RenderData(resources, this.defaultDims, this.passDictionary, executionDictionary, tile));
                profiler?.endEvent(label);
            };
            for (let i = 0; i < this.compiled!.length;) {
                const step = this.compiled![i]!;
                const group = this.tileGroups.find(g => g.members[0] === step.name);
                if (!group) { run(step); ++i; continue; }
                for (const tile of frameTiles(this.defaultDims, group.extent)) {
                    for (let j = 0; j < group.members.length; ++j) run(this.compiled![i+j]!, tile);
                    // Submit before queue.writeBuffer updates any member's tile origin again.
                    ctx.submit();
                }
                i += group.members.length;
            }
        } finally {
            gExecuteDepth--;
        }
        profiler?.endEvent("RenderGraphExe::execute()");
        // Web: the outermost graph closes the profiler frame (native SampleApp does it once per frame).
        if (gExecuteDepth === 0) profiler?.endFrame(ctx.getEncoder());
    }
}

/** Python literal for a property value (vectors as floatN(...) factory calls). */
function splitFieldRef(ref: string): [string, string] {
    const idx = ref.lastIndexOf(".");
    if (idx === -1 && ref.length) return [ref, ""];
    if (idx <= 0 || idx === ref.length-1) throw new ArgumentError(`Invalid field reference '${ref}' (expected "pass.field")`);
    return [ref.slice(0, idx), ref.slice(idx + 1)];
}
