/**
 * Explicit, versioned benchmark-v1 graph-reader migrations (A345 / R6, Route C).
 *
 * Frozen v1 pass cards (tests/fixtures/v1-agent-contract/pass_cards.json) stay byte-identical and
 * express legacy CSM graphs with only `CSM.shadowMap -> dst.shadowMap`. The engine itself is strict
 * edge-only (no dictionary fallback, no hidden RenderGraph auto-wiring).
 *
 * Version strictness (matches A227):
 *   - `recipeVersion === undefined`: current graph, strict pass-through (no migrations).
 *   - `recipeVersion === "v1"`: for each CascadedShadowMap pass `<csm>` whose `shadowMap` feeds a
 *     consumer `<dst>` in `kCsmShadowMapConsumers` whose `<dst>.cascadeData` input is unconnected,
 *     adds `<csm>.cascadeData -> <dst>.cascadeData` and logs once per added edge:
 *       `A345 v1-csm-cascadedata-edge: "<csm>" -> "<dst>"`
 *   - Any other `recipeVersion`: throws `Unsupported replay recipe version: ...`.
 */

import { kCascadeDataField } from "../RasterLighting/CascadedShadowMap.js";

export const kV1RecipeVersion = "v1";
export const kV1CsmCascadeDataMigrationId = "v1-csm-cascadedata-edge";

export const kCsmShadowMapConsumers: ReadonlySet<string> = new Set([
    "DeferredLighting",
    "FroxelFog",
    "LitDustMotes",
    "PlaceableVolume",
    "VisibilityQuery",
    "ShadowVisibility",
    "ForwardAlphaBlend",
    "ForwardTranslucency",
]);

export interface V1GraphPassSpec {
    readonly id: string;
    readonly type: string;
    readonly params?: Record<string, unknown>;
}

export type V1GraphEdge = string | { readonly src: string; readonly dst: string };

export interface V1GraphSpec {
    readonly recipeVersion?: unknown;
    readonly passes: readonly V1GraphPassSpec[];
    readonly edges: readonly V1GraphEdge[];
    readonly outputs?: readonly string[];
}

export interface V1GraphMigrationRecord {
    readonly migration: string;
    readonly addedEdge: string;
    readonly sourceEdge: string;
    readonly sourceNode: string;
    readonly targetNode: string;
}

export interface V1GraphMigrationOptions {
    /** Called once per applied migration with the named log line (defaults to `console.info`). */
    readonly log?: (message: string) => void;
    /**
     * When true, allow a `src.shadowMap -> dst.shadowMap` edge whose source node is not listed in
     * `spec.passes` (as in frozen `pass_cards.json` single-pass card examples where `CSM` is external).
     */
    readonly allowImplicitCsmSource?: boolean;
}

export interface V1GraphMigrationResult<T extends V1GraphSpec> {
    readonly graph: T;
    readonly applied: readonly V1GraphMigrationRecord[];
}

function parseEdgeSpec(edge: V1GraphEdge): [string, string, string, string] | null {
    let lhs: string;
    let rhs: string;
    if (typeof edge === "string") {
        const parts = edge.split(/\s*(?:->|→)\s*/);
        if (parts.length !== 2 || !parts[0] || !parts[1]) return null;
        lhs = parts[0].trim();
        rhs = parts[1].trim();
    } else {
        lhs = edge.src.trim();
        rhs = edge.dst.trim();
    }
    const sDot = lhs.indexOf(".");
    const dDot = rhs.indexOf(".");
    if (sDot <= 0 || dDot <= 0) return null;
    return [lhs.slice(0, sDot).trim(), lhs.slice(sDot + 1).trim(), rhs.slice(0, dDot).trim(), rhs.slice(dDot + 1).trim()];
}

function formatEdgeSpec(edge: V1GraphEdge): string {
    return typeof edge === "string" ? edge : `${edge.src} -> ${edge.dst}`;
}

/**
 * Migrate a `recipeVersion: "v1"` graph spec to the strict edge-only CSM contract.
 * Unversioned graphs (`recipeVersion === undefined`) are returned untouched.
 * Any other `recipeVersion` throws `Unsupported replay recipe version: ...`.
 * Pure with respect to `spec`; never mutates the input spec or its edges array.
 */
export function migrateV1Graph<T extends V1GraphSpec>(
    spec: T,
    options: V1GraphMigrationOptions = {},
): V1GraphMigrationResult<T> {
    if (spec.recipeVersion === undefined) {
        return { graph: spec, applied: [] };
    }
    if (spec.recipeVersion !== kV1RecipeVersion) {
        throw new Error(`Unsupported replay recipe version: ${JSON.stringify(spec.recipeVersion)}.`);
    }

    const log = options.log ?? ((msg: string) => console.info(msg));
    const allowImplicit = options.allowImplicitCsmSource === true;
    const passTypes = new Map<string, string>();
    for (const p of spec.passes) passTypes.set(p.id, p.type);

    // Track every consumer whose `cascadeData` input is already connected so we never duplicate it.
    const connectedCascadeDsts = new Set<string>();
    for (const edge of spec.edges) {
        const parsed = parseEdgeSpec(edge);
        if (parsed && parsed[3] === kCascadeDataField) {
            connectedCascadeDsts.add(parsed[2]);
        }
    }

    const newEdges: V1GraphEdge[] = [...spec.edges];
    const applied: V1GraphMigrationRecord[] = [];

    for (const edge of spec.edges) {
        const parsed = parseEdgeSpec(edge);
        if (!parsed) continue;
        const [srcNode, srcPort, dstNode, dstPort] = parsed;
        if (srcPort !== "shadowMap" || dstPort !== "shadowMap") continue;

        const srcType = passTypes.get(srcNode);
        const isCsmSource = srcType === "CascadedShadowMap" || (allowImplicit && srcType === undefined);
        const dstType = passTypes.get(dstNode);
        const isCsmConsumer = dstType !== undefined && kCsmShadowMapConsumers.has(dstType);
        if (!isCsmSource || !isCsmConsumer) continue;
        if (connectedCascadeDsts.has(dstNode)) continue;

        const addedEdge = `${srcNode}.${kCascadeDataField} -> ${dstNode}.${kCascadeDataField}`;
        const sourceEdge = formatEdgeSpec(edge);
        connectedCascadeDsts.add(dstNode);
        newEdges.push(typeof edge === "string" ? addedEdge : { src: `${srcNode}.${kCascadeDataField}`, dst: `${dstNode}.${kCascadeDataField}` });
        applied.push({
            migration: kV1CsmCascadeDataMigrationId,
            addedEdge,
            sourceEdge,
            sourceNode: srcNode,
            targetNode: dstNode,
        });
        log(`A345 ${kV1CsmCascadeDataMigrationId}: "${srcNode}" -> "${dstNode}"`);
    }

    return {
        graph: { ...spec, edges: newEdges } as T,
        applied,
    };
}
