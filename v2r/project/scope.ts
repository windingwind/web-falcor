/**
 * Browser-safe editable scope enforcement, path jailing, static pass-code safety checks,
 * node-type allowlist/denylist, and `params_only` graph topology invariance verification
 * for D146 projects (A461).
 *
 * Delegates to `./rules-core.mjs` (zero Node builtins, safe in Chromium GPU tests).
 */
import type { PropertyValue, RenderGraph } from "@web-falcor/falcor";
import type { GraphTopologySnapshot } from "./rules-core.mjs";

export {
    checkTypeScriptSource,
    checkWritePermission,
    countNumericLiterals,
    isAgentHiddenPath,
    kBaselineFileRel,
    kDefaultDeniedNodeTypes,
    normalizeProjectRelPath,
    verifyNodeTypePolicy,
    verifyParamsOnlyTopology,
    type CheckResult,
    type GraphTopologySnapshot,
} from "./rules-core.mjs";

/** Extracts deterministic topology + serialized properties from a constructed `RenderGraph`. */
export function extractGraphTopology(graph: RenderGraph): GraphTopologySnapshot {
    const entries = graph.getPasses();
    const passes = entries
        .map(({ name, pass }) => ({
            id: name,
            type: pass.type || pass.constructor?.name || "UnknownPass",
        }))
        .sort((a, b) => a.id.localeCompare(b.id));

    const edges = graph.getEdges()
        .map((e) => `${e.srcPass}.${e.srcField} -> ${e.dstPass}.${e.dstField}`)
        .sort();

    const outputs = graph.getOutputNames().slice().sort();

    const passProperties: Record<string, Record<string, PropertyValue>> = {};
    for (const { name, pass } of entries) {
        const props = pass.getProperties();
        passProperties[name] = Object.fromEntries(
            [...props.entries()].sort(([a], [b]) => a.localeCompare(b)),
        );
    }

    return { passes, edges, outputs, passProperties };
}
