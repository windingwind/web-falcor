/**
 * Declarative, JSON-serializable, strictly validated subgraph specification (`SubgraphSpec`, A424 / N4).
 *
 * Used by multi-view and macro render passes (`StereoViews`, `TrueWideAngleProjection`, `GlassRefraction`)
 * so their inner pipelines are inspectable, editable, validated (unknown-key rejection matching A419),
 * and round-trippable through `getProperties()` / `setProperties()` and `RenderGraph.exportScript()`.
 */
import type { Device } from "../Core/API/Device.js";
import type { PropertyValue } from "../Utils/Properties.js";
import { RenderGraph } from "./RenderGraph.js";
import { createPass, getRegisteredRenderPasses } from "./RenderPass.js";

/** One node inside a declarative `SubgraphSpec`. */
export interface SubgraphPassSpec {
    readonly name: string;
    readonly type: string;
    readonly properties?: Readonly<Record<string, PropertyValue>>;
}

/** Declarative, JSON-serializable render-graph subgraph description. */
export interface SubgraphSpec {
    readonly passes: readonly SubgraphPassSpec[];
    readonly edges: readonly (readonly [string, string])[];
    readonly outputs: Readonly<Record<string, string>>;
}

const kSpecKeys = new Set(["passes", "edges", "outputs"]);
const kPassKeys = new Set(["name", "type", "properties"]);

function isPlainObject(value: unknown): value is Record<string, unknown> {
    return value !== null && typeof value === "object" && !Array.isArray(value);
}

function validateFieldRef(ownerPass: string, label: string, ref: unknown, passNames: ReadonlySet<string>, requireField: boolean): string {
    if (typeof ref !== "string" || ref.length === 0) {
        throw new Error(`${ownerPass}: ${label} must be a non-empty string, got ${JSON.stringify(ref)}`);
    }
    const dot = ref.indexOf(".");
    if (requireField && (dot <= 0 || dot === ref.length - 1)) {
        throw new Error(`${ownerPass}: ${label} must be "Pass.field", got ${JSON.stringify(ref)}`);
    }
    const passName = dot >= 0 ? ref.slice(0, dot) : ref;
    if (!passNames.has(passName)) {
        throw new Error(`${ownerPass}: ${label} references unknown pass '${passName}' (declared: ${[...passNames].join(", ")})`);
    }
    return ref;
}

/**
 * Parses and validates a `SubgraphSpec` structure:
 * - rejects unknown keys on the top-level spec, pass entries, and outputs;
 * - requires unique non-empty pass names and registered pass types;
 * - checks every edge and output references a declared pass;
 * - checks every required output channel is present.
 */
export function parseSubgraphSpec(
    ownerPass: string,
    value: unknown,
    requiredOutputs: readonly string[],
): SubgraphSpec {
    if (!isPlainObject(value)) {
        throw new Error(`${ownerPass}: subgraph spec must be an object with { passes, edges, outputs }`);
    }
    for (const key of Object.keys(value)) {
        if (!kSpecKeys.has(key)) {
            throw new Error(`${ownerPass}: unknown property '${key}' in subgraph spec (known: passes, edges, outputs)`);
        }
    }
    const rawPasses = value["passes"];
    if (!Array.isArray(rawPasses) || rawPasses.length === 0) {
        throw new Error(`${ownerPass}: subgraph spec 'passes' must be a non-empty array`);
    }
    const registered = new Set(getRegisteredRenderPasses());
    const passNames = new Set<string>();
    const passes: SubgraphPassSpec[] = [];
    for (let i = 0; i < rawPasses.length; i++) {
        const entry = rawPasses[i];
        if (!isPlainObject(entry)) {
            throw new Error(`${ownerPass}: subgraph passes[${i}] must be an object with { name, type, properties? }`);
        }
        for (const key of Object.keys(entry)) {
            if (!kPassKeys.has(key)) {
                throw new Error(`${ownerPass}: unknown property '${key}' in subgraph passes[${i}] (known: name, type, properties)`);
            }
        }
        const name = entry["name"];
        const type = entry["type"];
        if (typeof name !== "string" || name.length === 0 || name.includes(".")) {
            throw new Error(`${ownerPass}: subgraph passes[${i}].name must be a non-empty string without '.', got ${JSON.stringify(name)}`);
        }
        if (passNames.has(name)) {
            throw new Error(`${ownerPass}: duplicate pass name '${name}' in subgraph spec`);
        }
        if (typeof type !== "string" || type.length === 0) {
            throw new Error(`${ownerPass}: subgraph passes[${i}].type must be a non-empty string, got ${JSON.stringify(type)}`);
        }
        if (!registered.has(type)) {
            throw new Error(`${ownerPass}: unknown render pass type '${type}' in subgraph passes[${i}]`);
        }
        const rawProps = entry["properties"];
        let properties: Record<string, PropertyValue> | undefined;
        if (rawProps !== undefined) {
            if (!isPlainObject(rawProps)) {
                throw new Error(`${ownerPass}: subgraph passes[${i}].properties must be an object`);
            }
            properties = structuredClone(rawProps) as Record<string, PropertyValue>;
        }
        passNames.add(name);
        passes.push(properties !== undefined ? { name, type, properties } : { name, type });
    }

    const rawEdges = value["edges"];
    if (!Array.isArray(rawEdges)) {
        throw new Error(`${ownerPass}: subgraph spec 'edges' must be an array of [src, dst] pairs`);
    }
    const edges: [string, string][] = [];
    for (let i = 0; i < rawEdges.length; i++) {
        const pair = rawEdges[i];
        if (!Array.isArray(pair) || pair.length !== 2) {
            throw new Error(`${ownerPass}: subgraph edges[${i}] must be a [src, dst] pair`);
        }
        const src = validateFieldRef(ownerPass, `edges[${i}][0]`, pair[0], passNames, false);
        const dst = validateFieldRef(ownerPass, `edges[${i}][1]`, pair[1], passNames, false);
        edges.push([src, dst]);
    }

    const rawOutputs = value["outputs"];
    if (!isPlainObject(rawOutputs)) {
        throw new Error(`${ownerPass}: subgraph spec 'outputs' must be an object mapping channel names to "Pass.field"`);
    }
    const requiredSet = new Set(requiredOutputs);
    const outputs: Record<string, string> = {};
    for (const [channel, ref] of Object.entries(rawOutputs)) {
        if (!requiredSet.has(channel)) {
            throw new Error(`${ownerPass}: unknown subgraph output channel '${channel}' (known: ${requiredOutputs.join(", ")})`);
        }
        outputs[channel] = validateFieldRef(ownerPass, `outputs.${channel}`, ref, passNames, true);
    }
    for (const req of requiredOutputs) {
        if (!(req in outputs)) {
            throw new Error(`${ownerPass}: subgraph spec missing required output '${req}'`);
        }
    }

    return { passes, edges, outputs };
}

/** Instantiates a live `RenderGraph` from a validated `SubgraphSpec`. */
export function buildRenderGraphFromSpec(device: Device, graphName: string, spec: SubgraphSpec): RenderGraph {
    const graph = new RenderGraph(device, graphName);
    for (const entry of spec.passes) {
        graph.addPass(createPass(device, entry.type, entry.properties ?? {}), entry.name);
    }
    for (const [src, dst] of spec.edges) {
        graph.addEdge(src, dst);
    }
    return graph;
}

/**
 * Parses a `SubgraphSpec` AND validates every inner pass's properties by instantiating them via `createPass`
 * (catching unknown/invalid inner pass properties atomically before mutating the parent pass).
 */
export function validateSubgraphSpec(
    device: Device,
    ownerPass: string,
    value: unknown,
    requiredOutputs: readonly string[],
): SubgraphSpec {
    const spec = parseSubgraphSpec(ownerPass, value, requiredOutputs);
    buildRenderGraphFromSpec(device, `${ownerPass}::validate`, spec);
    return spec;
}

/** Deep-clones a `SubgraphSpec` as a plain `PropertyValue` suitable for `Properties`. */
export function cloneSubgraphSpec(spec: SubgraphSpec): SubgraphSpec {
    return structuredClone(spec);
}
