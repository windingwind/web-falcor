import type { PropertyValue } from "@web-falcor/falcor";
import type { EditableScopePolicy } from "./schema.js";

export interface CheckResult {
    readonly ok: boolean;
    readonly errors: readonly string[];
    readonly fixes: readonly string[];
}

export interface GraphTopologySnapshot {
    readonly passes: readonly { readonly id: string; readonly type: string }[];
    readonly edges: readonly string[];
    readonly outputs: readonly string[];
    readonly passProperties: Readonly<Record<string, Readonly<Record<string, PropertyValue>>>>;
}

export declare const kBaselineFileRel: string;
export declare const kDefaultDeniedNodeTypes: readonly string[];

export declare function normalizePropValue<T>(v: T): T;
export declare function normalizeProjectRelPath(relPath: string): string;
export declare function isAgentHiddenPath(relPath: string): boolean;
export declare function checkWritePermission(relPath: string, scope: EditableScopePolicy): CheckResult;
export declare function countNumericLiterals(source: string): number;
export declare function checkTypeScriptSource(relPath: string, source: string, scope: EditableScopePolicy): CheckResult;
export declare function validateManifestStrict(raw: unknown): unknown;
export declare function resolveNodePolicy(scope?: Partial<EditableScopePolicy>): {
    readonly allowed: Set<string> | null;
    readonly denied: Set<string>;
};
export declare function verifyNodeTypePolicy(
    baseline: GraphTopologySnapshot | null,
    candidate: GraphTopologySnapshot,
    scope: EditableScopePolicy,
    customPassTypes?: readonly string[],
): CheckResult;
export declare function verifyParamsOnlyTopology(
    baseline: GraphTopologySnapshot,
    candidate: GraphTopologySnapshot,
    editablePassIds?: readonly string[],
    editableParams?: readonly string[],
): CheckResult;
