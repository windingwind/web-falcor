/**
 * Pure, browser-safe D146 rule core (`v2r-project/1`, A461).
 *
 * Zero Node builtins so browser GPU tests (`scope.ts`) and Node tools (`rules.mjs`, `cli.mjs`)
 * share the exact same path, static TS, node-type, and `params_only` topology checks.
 */

export const kBaselineFileRel = "artifacts/.baseline-topology.json";

/** Camera and geometry-mutating node types denied by default unless explicitly allowed per item. */
export const kDefaultDeniedNodeTypes = Object.freeze([
    "CameraEdit",
    "CameraShake",
    "DollyZoom",
    "ObjectEdit",
    "KeyframeAnimation",
    "Sculpt",
    "WorldBend",
]);

const kReadOnlyPrefixes = ["scene/", "refs/", "artifacts/", "library/"];
const kReadOnlyExact = new Set(["project.json"]);

const kAllowedTsImports = new Set(["@web-falcor/falcor", "@web-falcor/render-passes"]);
const kImportSpecRe = /(?:^|[\n;])\s*import\s+(?:type\s+)?(?:[\s\S]*?\s+from\s+)?["']([^"']+)["']/g;
const kDynamicImportRe = /\bimport\s*\(\s*["']([^"']+)["']\s*\)/g;
const kForbiddenConstructs = [
    [/\beval\s*\(/, "eval() is forbidden"],
    [/\bnew\s+Function\s*\(/, "new Function() is forbidden"],
    [/\bprocess\.env\b/, "process.env access is forbidden"],
    [/\bchild_process\b/, "child_process access is forbidden"],
    [/\bnode:fs\b|\bfrom\s+["']fs["']/, "filesystem imports are forbidden in graph/pass sources"],
    [/\bfetch\s*\(/, "network fetch() is forbidden in graph/pass sources"],
    [/\bXMLHttpRequest\b|\bWebSocket\b/, "network APIs are forbidden in graph/pass sources"],
    [/data:image\//i, "embedded image data URLs are forbidden in graph/pass sources"],
];
const kEncodedBlobStringRe = /["'`](?:[A-Fa-f0-9]{256,}|[A-Za-z0-9+/=]{256,})["'`]/;

/** Returns true for held-out / answer / scoring paths that must never be readable or listable by the agent. */
export function isAgentHiddenPath(relPath) {
    const norm = String(relPath ?? "").trim().replace(/\\/g, "/").toLowerCase();
    if (!norm) return false;
    const segments = norm.split("/");
    if (segments[0] === "answer" || segments[0] === "scoring.json") return true;
    if (segments[0].startsWith("held_out") || segments[0].startsWith("held-out")) return true;
    if (segments[0] === "refs" && segments.length > 1) {
        const base = segments[1];
        if (base.startsWith("answer") || base.startsWith("held_out") || base.startsWith("held-out")) return true;
    }
    return false;
}

export function normalizePropValue(v) {
    if (v === null || v === undefined || typeof v !== "object") return v;
    if (Array.isArray(v)) return v.map(normalizePropValue);
    if (ArrayBuffer.isView(v)) return Array.from(v);
    const out = {};
    for (const k of Object.keys(v).sort()) out[k] = normalizePropValue(v[k]);
    return out;
}

/** Normalizes a project-relative path and rejects traversal / absolute paths. */
export function normalizeProjectRelPath(relPath) {
    const trimmed = String(relPath ?? "").trim().replace(/\\/g, "/");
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
export function checkWritePermission(relPath, scope) {
    let norm;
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
            errors: [`'${norm}' is read-only (scene/, refs/, artifacts/, library/, and project.json cannot be edited).`],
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
export function countNumericLiterals(source) {
    const stripped = source.replace(/\/\*[\s\S]*?\*\//g, "").replace(/\/\/[^\n]*/g, "");
    const matches = stripped.match(/(?<![A-Za-z0-9_])(?:\d+\.\d*|\.\d+|\d+)(?:[eE][+-]?\d+)?(?![A-Za-z0-9_])/g);
    return matches ? matches.length : 0;
}

/** Static import & safety check for `graph.ts` and `passes/*.ts`. */
export function checkTypeScriptSource(relPath, source, scope) {
    const errors = [];
    const fixes = [];
    const isPassFile = relPath.startsWith("passes/");

    for (const [re, msg] of kForbiddenConstructs) {
        if (re.test(source)) {
            errors.push(`${relPath}: ${msg}.`);
            fixes.push(`Remove the disallowed construct (${msg}) from '${relPath}'.`);
        }
    }
    if (kEncodedBlobStringRe.test(source)) {
        errors.push(`${relPath}: embedded encoded data blob (>=256 contiguous hex/base64 chars) is forbidden.`);
        fixes.push(`Remove embedded image/blob strings from '${relPath}' and compute the effect procedurally.`);
    }

    const specs = [];
    for (const m of source.matchAll(kImportSpecRe)) specs.push(m[1]);
    for (const m of source.matchAll(kDynamicImportRe)) specs.push(m[1]);

    for (const spec of specs) {
        if (kAllowedTsImports.has(spec)) continue;
        if (isPassFile) {
            if (/^\.\/[A-Za-z0-9_.-]+(\.cs\.slang\?raw|\.slang\?raw|\.js|\.ts)$/.test(spec)) continue;
            errors.push(`${relPath}: disallowed import '${spec}'.`);
            fixes.push(
                "Custom passes may import only '@web-falcor/falcor', '@web-falcor/render-passes', or local './<File>.cs.slang?raw' / './<Helper>.js'.",
            );
        } else {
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

const kAllowedManifestKeys = new Set([
    "schema",
    "id",
    "description",
    "scene",
    "width",
    "height",
    "frameRate",
    "frames",
    "outputs",
    "refs",
    "editableScope",
    "budgets",
]);
const kAllowedScopeKeys = new Set([
    "mode",
    "editablePassIds",
    "editableParams",
    "allowedNodeTypes",
    "deniedNodeTypes",
    "allowedPassFiles",
    "maxEmbeddedNumbers",
]);
const kValidScopeModes = new Set(["params_only", "graph", "graph_and_passes"]);

/** Strict project.json validator shared by CLI and browser/Node tooling. */
export function validateManifestStrict(raw) {
    if (!raw || typeof raw !== "object" || Array.isArray(raw)) {
        throw new Error("project.json must be a JSON object.");
    }
    for (const k of Object.keys(raw)) {
        if (!kAllowedManifestKeys.has(k)) {
            throw new Error(`project.json has unknown key '${k}'.`);
        }
    }
    if (raw.schema !== "v2r-project/1") {
        throw new Error(`project.json schema must be 'v2r-project/1', got '${String(raw.schema)}'.`);
    }
    if (typeof raw.id !== "string" || !raw.id.trim()) {
        throw new Error("project.json 'id' must be a non-empty string.");
    }
    if (typeof raw.scene !== "string" || !raw.scene.trim()) {
        throw new Error("project.json 'scene' must be a non-empty string.");
    }
    if (!Number.isInteger(raw.width) || raw.width < 1 || !Number.isInteger(raw.height) || raw.height < 1) {
        throw new Error("project.json 'width' and 'height' must be positive integers.");
    }
    if (!Array.isArray(raw.outputs) || raw.outputs.length === 0) {
        throw new Error("project.json 'outputs' must be a non-empty array.");
    }
    const scope = raw.editableScope;
    if (!scope || typeof scope !== "object" || Array.isArray(scope)) {
        throw new Error("project.json 'editableScope' must be an object.");
    }
    for (const k of Object.keys(scope)) {
        if (!kAllowedScopeKeys.has(k)) {
            throw new Error(`project.json editableScope has unknown key '${k}'.`);
        }
    }
    if (!kValidScopeModes.has(scope.mode)) {
        throw new Error(`project.json editableScope.mode must be params_only|graph|graph_and_passes, got '${String(scope.mode)}'.`);
    }
    return raw;
}

/** Single canonical node allow/deny policy used by both library generation and rule checks. */
export function resolveNodePolicy(scope) {
    const allowed = scope?.allowedNodeTypes ? new Set(scope.allowedNodeTypes) : null;
    const denied = scope?.deniedNodeTypes !== undefined
        ? new Set(scope.deniedNodeTypes)
        : new Set(kDefaultDeniedNodeTypes.filter((t) => !allowed?.has(t)));
    return { allowed, denied };
}

/**
 * Verifies allowed/denied node types on the built graph.
 * Camera and geometry nodes (`kDefaultDeniedNodeTypes`) are denied by default
 * unless explicitly opted in via `allowedNodeTypes` or overridden via `deniedNodeTypes`.
 * Nodes inherited unchanged (same ID, type, and serialized properties) from the
 * starting baseline graph are preserved so baseline camera/scene setup remains valid.
 */
export function verifyNodeTypePolicy(baseline, candidate, scope, customPassTypes = []) {
    const errors = [];
    const fixes = [];

    const { allowed: explicitAllowed, denied: effectiveDenied } = resolveNodePolicy(scope);

    const customSet = scope.mode === "graph_and_passes" ? new Set(customPassTypes) : new Set();
    const basePassTypes = new Map((baseline?.passes ?? []).map((p) => [p.id, p.type]));
    const baseProps = baseline?.passProperties ?? {};
    const candProps = candidate.passProperties ?? {};

    const isUnchangedBaseline = (id, type) =>
        basePassTypes.get(id) === type &&
        JSON.stringify(normalizePropValue(baseProps[id] ?? {})) === JSON.stringify(normalizePropValue(candProps[id] ?? {}));

    for (const { id, type } of candidate.passes) {
        if (isUnchangedBaseline(id, type)) continue;

        if (effectiveDenied.has(type)) {
            errors.push(`Node policy violation: pass '${id}' uses denied node type '${type}'.`);
            fixes.push(`Remove or revert edits to '${id}' ('${type}' is denied by project policy).`);
            continue;
        }
        if (explicitAllowed && !explicitAllowed.has(type) && !customSet.has(type)) {
            errors.push(`Node policy violation: pass '${id}' uses node type '${type}' which is not in allowedNodeTypes.`);
            fixes.push(`Use only allowed node types: ${[...explicitAllowed].join(", ")}.`);
        }
    }

    return { ok: errors.length === 0, errors, fixes };
}

/**
 * Verifies `params_only` invariance: identical pass IDs, pass types, edges, and marked outputs
 * compared to the baseline graph, plus `editablePassIds` and/or `editableParams` (`PassId.param`) locks.
 */
export function verifyParamsOnlyTopology(baseline, candidate, editablePassIds, editableParams) {
    const errors = [];
    const fixes = [];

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

    if (errors.length === 0 && (editablePassIds !== undefined || editableParams !== undefined)) {
        const editablePassSet = new Set(editablePassIds ?? []);
        const editableParamSet = new Set(editableParams ?? []);
        const allPassIds = new Set([
            ...Object.keys(baseline.passProperties ?? {}),
            ...Object.keys(candidate.passProperties ?? {}),
        ]);
        for (const id of [...allPassIds].sort()) {
            if (editablePassSet.has(id)) continue;
            const baseProps = normalizePropValue(baseline.passProperties?.[id] ?? {});
            const candProps = normalizePropValue(candidate.passProperties?.[id] ?? {});
            if (editableParams !== undefined) {
                const keys = new Set([...Object.keys(baseProps), ...Object.keys(candProps)]);
                for (const k of [...keys].sort()) {
                    if (editableParamSet.has(`${id}.${k}`)) continue;
                    if (JSON.stringify(baseProps[k]) !== JSON.stringify(candProps[k])) {
                        errors.push(`params_only violation: parameter '${id}.${k}' is not editable.`);
                        fixes.push(
                            `Revert '${id}.${k}' (editable params: ${editableParams.length > 0 ? editableParams.join(", ") : "none"}).`,
                        );
                    }
                }
            } else if (JSON.stringify(baseProps) !== JSON.stringify(candProps)) {
                errors.push(`params_only violation: properties of non-editable pass '${id}' were modified.`);
                fixes.push(`Revert property edits on pass '${id}' (editable passes: ${(editablePassIds ?? []).join(", ")}).`);
            }
        }
    }

    return { ok: errors.length === 0, errors, fixes };
}
