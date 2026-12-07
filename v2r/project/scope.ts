/**
 * Editable scope enforcement, path jailing, static pass-code safety checks, and
 * `params_only` graph topology invariance verification for D146 projects.
 */
import type { PropertyValue, RenderGraph } from "@web-falcor/falcor";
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

const kReadOnlyPrefixes = ["scene/", "refs/", "artifacts/"];
const kReadOnlyExact = new Set(["project.json"]);

/** Normalizes a project-relative path and rejects traversal / absolute paths. */
export function normalizeProjectRelPath(relPath: string): string {
    const trimmed = relPath.trim().replace(/\\/g, "/");
    if (!trimmed || trimmed.startsWith("/") || /^[A-Za-z]:/.test(trimmed)) {
        throw new Error(`Path must be relative to the project root: '${relPath}'`);
    }
    const parts = trimmed.split("/");
    if (parts.some((p) => p === ".." || p === "." || p === "")) {
        throw new Error(`Path escapes or contains invalid segment: '${relPath}'`);
    }
    return trimmed;
}

/** Checks whether writing `relPath` is permitted under `scope`. */
export function checkWritePermission(relPath: string, scope: EditableScopePolicy): CheckResult {
    let norm: string;
    try {
        norm = normalizeProjectRelPath(relPath);
    } catch (e) {
        return {
            ok: false,
            errors: [String(e instanceof Error ? e.message : e)],
            fixes: ["Use a clean project-relative path such as 'graph.ts' or 'passes/MyPass.ts'."],
        };
    }

    if (kReadOnlyExact.has(norm) || kReadOnlyPrefixes.some((p) => norm.startsWith(p))) {
        return {
            ok: false,
            errors: [`'${norm}' is read-only (scene/, refs/, artifacts/, and project.json cannot be edited).`],
            fixes: [
                scope.mode === "graph_and_passes"
                    ? "Edit 'graph.ts' or custom pass files under 'passes/' instead."
                    : "Edit 'graph.ts' instead.",
            ],
        };
    }

    if (norm === "graph.ts") {
        return { ok: true, errors: [], fixes: [] };
    }

    if (norm.startsWith("passes/")) {
        if (scope.mode !== "graph_and_passes") {
            return {
                ok: false,
                errors: [`Writing '${norm}' is forbidden under editableScope.mode='${scope.mode}'.`],
                fixes: ["Edit 'graph.ts' using registered engine nodes (passes/ is read-only in this scope)."],
            };
        }
        const sub = norm.slice("passes/".length);
        if (sub.includes("/")) {
            return {
                ok: false,
                errors: [`Nested subdirectories under passes/ are not allowed: '${norm}'.`],
                fixes: ["Place custom pass files directly under passes/ (e.g. 'passes/MyPass.ts' and 'passes/MyPass.cs.slang')."],
            };
        }
        if (!/^[A-Za-z][A-Za-z0-9_]*(\.ts|\.cs\.slang|\.slang)$/.test(sub)) {
            return {
                ok: false,
                errors: [`Unsupported pass filename '${norm}'; expected <Name>.ts, <Name>.cs.slang, or <Name>.slang.`],
                fixes: ["Rename the file to match '<PassName>.ts' or '<PassName>.cs.slang'."],
            };
        }
        if (scope.allowedPassFiles && !scope.allowedPassFiles.includes(sub)) {
            return {
                ok: false,
                errors: [`'${norm}' is not in editableScope.allowedPassFiles (${scope.allowedPassFiles.join(", ")}).`],
                fixes: [`Write only to an allowed pass file: ${scope.allowedPassFiles.map((f) => `passes/${f}`).join(", ")}.`],
            };
        }
        return { ok: true, errors: [], fixes: [] };
    }

    return {
        ok: false,
        errors: [`Writing '${norm}' is not allowed in a D146 project.`],
        fixes: [
            scope.mode === "graph_and_passes"
                ? "Only 'graph.ts' and 'passes/<Name>.{ts,cs.slang,slang}' are writable."
                : "Only 'graph.ts' is writable in this scope.",
        ],
    };
}

/** Counts numeric literals in source (stripping line/block comments) for anti-pixel-copying budgets. */
export function countNumericLiterals(source: string): number {
    const stripped = source.replace(/\/\*[\s\S]*?\*\//g, "").replace(/\/\/[^\n]*/g, "");
    const matches = stripped.match(/(?<![A-Za-z0-9_])(?:\d+\.\d*|\.\d+|\d+)(?:[eE][+-]?\d+)?(?![A-Za-z0-9_])/g);
    return matches ? matches.length : 0;
}

const kAllowedTsImports = new Set(["@web-falcor/falcor", "@web-falcor/render-passes"]);
const kImportSpecRe = /(?:^|[\n;])\s*import\s+(?:type\s+)?(?:[\s\S]*?\s+from\s+)?["']([^"']+)["']/g;
const kDynamicImportRe = /\bimport\s*\(\s*["']([^"']+)["']\s*\)/g;
const kForbiddenConstructs: readonly [RegExp, string][] = [
    [/\beval\s*\(/, "eval() is forbidden"],
    [/\bnew\s+Function\s*\(/, "new Function() is forbidden"],
    [/\bprocess\.env\b/, "process.env access is forbidden"],
    [/\bchild_process\b/, "child_process access is forbidden"],
    [/\bnode:fs\b|\bfrom\s+["']fs["']/, "filesystem imports are forbidden in graph/pass sources"],
];

/** Static import & safety check for `graph.ts` and `passes/*.ts`. */
export function checkTypeScriptSource(relPath: string, source: string, scope: EditableScopePolicy): CheckResult {
    const errors: string[] = [];
    const fixes: string[] = [];
    const isPassFile = relPath.startsWith("passes/");

    for (const [re, msg] of kForbiddenConstructs) {
        if (re.test(source)) {
            errors.push(`${relPath}: ${msg}.`);
            fixes.push(`Remove the disallowed construct (${msg}) from '${relPath}'.`);
        }
    }

    const specs: string[] = [];
    for (const m of source.matchAll(kImportSpecRe)) specs.push(m[1]!);
    for (const m of source.matchAll(kDynamicImportRe)) specs.push(m[1]!);

    for (const spec of specs) {
        if (kAllowedTsImports.has(spec)) continue;
        if (isPassFile) {
            // Pass modules may import their own local shaders (?raw) or sibling helper modules.
            if (/^\.\/[A-Za-z0-9_.-]+(\.cs\.slang\?raw|\.slang\?raw|\.js|\.ts)$/.test(spec)) continue;
            errors.push(`${relPath}: disallowed import '${spec}'.`);
            fixes.push(
                "Custom passes may import only '@web-falcor/falcor', '@web-falcor/render-passes', or local './<File>.cs.slang?raw' / './<Helper>.js'.",
            );
        } else {
            // graph.ts may additionally import custom passes from ./passes/*.js (or .ts) and the project schema types.
            if (/^\.\/passes\/[A-Za-z][A-Za-z0-9_]*(\.js|\.ts)?$/.test(spec)) continue;
            errors.push(`${relPath}: disallowed import '${spec}'.`);
            fixes.push(
                "graph.ts may import only '@web-falcor/falcor', '@web-falcor/render-passes', or './passes/<Name>.js'.",
            );
        }
    }

    if (scope.maxEmbeddedNumbers !== undefined) {
        const count = countNumericLiterals(source);
        if (count > scope.maxEmbeddedNumbers) {
            errors.push(`${relPath}: embedded numeric literal count ${count} exceeds budget ${scope.maxEmbeddedNumbers}.`);
            fixes.push(`Reduce literal numbers in '${relPath}' to at most ${scope.maxEmbeddedNumbers}.`);
        }
    }

    return { ok: errors.length === 0, errors, fixes };
}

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

/**
 * Verifies `params_only` invariance: identical pass IDs, pass types, edges, and marked outputs
 * compared to the baseline graph (and if `editablePassIds` is set, non-editable passes must keep
 * identical serialized properties).
 */
export function verifyParamsOnlyTopology(
    baseline: GraphTopologySnapshot,
    candidate: GraphTopologySnapshot,
    editablePassIds?: readonly string[],
): CheckResult {
    const errors: string[] = [];
    const fixes: string[] = [];

    const basePasses = new Map(baseline.passes.map((p) => [p.id, p.type]));
    const candPasses = new Map(candidate.passes.map((p) => [p.id, p.type]));

    for (const [id, type] of basePasses) {
        if (!candPasses.has(id)) {
            errors.push(`params_only violation: baseline pass '${id}' (${type}) was removed.`);
            fixes.push(`Restore pass '${id}' (${type}) in graph.ts.`);
        } else if (candPasses.get(id) !== type) {
            errors.push(`params_only violation: pass '${id}' changed type from '${type}' to '${candPasses.get(id)}'.`);
            fixes.push(`Keep pass '${id}' as type '${type}'.`);
        }
    }
    for (const [id, type] of candPasses) {
        if (!basePasses.has(id)) {
            errors.push(`params_only violation: new pass '${id}' (${type}) was added.`);
            fixes.push(`Remove pass '${id}'; adding passes is not allowed in params_only scope.`);
        }
    }

    const baseEdges = new Set(baseline.edges);
    const candEdges = new Set(candidate.edges);
    for (const e of baseEdges) {
        if (!candEdges.has(e)) {
            errors.push(`params_only violation: baseline edge '${e}' was removed.`);
            fixes.push(`Restore edge '${e}' in graph.ts.`);
        }
    }
    for (const e of candEdges) {
        if (!baseEdges.has(e)) {
            errors.push(`params_only violation: new edge '${e}' was added.`);
            fixes.push(`Remove edge '${e}'; rewiring edges is not allowed in params_only scope.`);
        }
    }

    const baseOuts = new Set(baseline.outputs);
    const candOuts = new Set(candidate.outputs);
    for (const o of baseOuts) {
        if (!candOuts.has(o)) {
            errors.push(`params_only violation: marked output '${o}' was removed.`);
            fixes.push(`Keep markOutput('${o}') in graph.ts.`);
        }
    }
    for (const o of candOuts) {
        if (!baseOuts.has(o)) {
            errors.push(`params_only violation: new marked output '${o}' was added.`);
            fixes.push(`Remove markOutput('${o}') in params_only scope.`);
        }
    }

    if (editablePassIds && errors.length === 0) {
        const editable = new Set(editablePassIds);
        for (const [id, baseProps] of Object.entries(baseline.passProperties)) {
            if (editable.has(id)) continue;
            const candProps = candidate.passProperties[id] ?? {};
            if (JSON.stringify(baseProps) !== JSON.stringify(candProps)) {
                errors.push(`params_only violation: properties of non-editable pass '${id}' were modified.`);
                fixes.push(`Revert property edits on pass '${id}' (editable passes: ${editablePassIds.join(", ")}).`);
            }
        }
    }

    return { ok: errors.length === 0, errors, fixes };
}
