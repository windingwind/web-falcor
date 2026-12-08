import type { PropertyValue } from "@web-falcor/falcor";
import type { EditableScopePolicy, ProjectManifest } from "./schema.js";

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

export interface ProjectRuleCheckOptions {
    readonly fileOverrides?: Readonly<Record<string, string>>;
    readonly baseline?: GraphTopologySnapshot | null;
    readonly topologyValidator?: (graphSource: string) => Promise<GraphTopologySnapshot> | GraphTopologySnapshot;
}

export interface ProjectRuleCheckResult extends CheckResult {
    readonly topology: GraphTopologySnapshot | null;
}

export declare const kBaselineFileRel: string;
export declare const kDefaultDeniedNodeTypes: readonly string[];

export declare function normalizeProjectRelPath(relPath: string): string;
export declare function isAgentHiddenPath(relPath: string): boolean;
export declare function checkWritePermission(relPath: string, scope: EditableScopePolicy): CheckResult;
export declare function countNumericLiterals(source: string): number;
export declare function checkTypeScriptSource(relPath: string, source: string, scope: EditableScopePolicy): CheckResult;
export declare function extractGraphTopologyFromSource(source: string, manifest?: Partial<ProjectManifest>): Promise<GraphTopologySnapshot>;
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
export declare function ensureBaselineTopology(rootDir: string, manifest: ProjectManifest): Promise<GraphTopologySnapshot | null>;
export declare function checkProjectRules(
    rootDir: string,
    manifest: ProjectManifest,
    options?: ProjectRuleCheckOptions,
): Promise<ProjectRuleCheckResult>;
