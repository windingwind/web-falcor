/**
 * Node-side D146 project rule engine (`v2r-project/1`, A461).
 *
 * Re-exports the browser-safe core from `./rules-core.mjs` and adds the
 * filesystem + VM graph-topology builder (`extractGraphTopologyFromSource`,
 * `ensureBaselineTopology`, `checkProjectRules`) shared by `tools.ts` and `cli.mjs`.
 */
import { existsSync, mkdirSync, readdirSync, readFileSync, writeFileSync } from "node:fs";
import { dirname, resolve } from "node:path";
import vm from "node:vm";
import {
    checkTypeScriptSource,
    checkWritePermission,
    kBaselineFileRel,
    normalizePropValue,
    verifyNodeTypePolicy,
    verifyParamsOnlyTopology,
} from "./rules-core.mjs";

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
} from "./rules-core.mjs";

const kRegisterPassRe = /\bregisterRenderPass\s*\(\s*["']([A-Za-z][A-Za-z0-9_]*)["']/g;

let cachedTs = undefined;
async function loadTypeScript() {
    if (cachedTs !== undefined) return cachedTs;
    try {
        const mod = await import("typescript");
        cachedTs = mod.default ?? mod;
    } catch {
        cachedTs = null;
    }
    return cachedTs;
}

function rewriteEsmToCjs(js) {
    let out = js;
    // Strip `import type ...` (already erased by stripTypeScriptTypes, defensive).
    out = out.replace(/^\s*import\s+type\s+[^;\n]+;?/gm, "");
    // `import { a, b as c } from "spec";`
    out = out.replace(/^\s*import\s*\{([^}]+)\}\s*from\s*["']([^"']+)["']\s*;?/gm, (_m, names, spec) => {
        const mapped = names
            .split(",")
            .map((s) => s.trim())
            .filter(Boolean)
            .map((s) => {
                const asM = /^(\w+)\s+as\s+(\w+)$/.exec(s);
                return asM ? `${asM[1]}: ${asM[2]}` : s;
            })
            .join(", ");
        return `const { ${mapped} } = require(${JSON.stringify(spec)});`;
    });
    // `import * as ns from "spec";`
    out = out.replace(/^\s*import\s+\*\s+as\s+(\w+)\s+from\s*["']([^"']+)["']\s*;?/gm, (_m, ns, spec) =>
        `const ${ns} = require(${JSON.stringify(spec)});`,
    );
    // `import def from "spec";`
    out = out.replace(/^\s*import\s+(\w+)\s+from\s*["']([^"']+)["']\s*;?/gm, (_m, def, spec) =>
        `const ${def} = ((m) => (m && m.default !== undefined ? m.default : m))(require(${JSON.stringify(spec)}));`,
    );
    // `import "spec";`
    out = out.replace(/^\s*import\s+["']([^"']+)["']\s*;?/gm, (_m, spec) => `require(${JSON.stringify(spec)});`);
    // `export default ...;`
    out = out.replace(/^\s*export\s+default\s+/gm, "exports.default = ");
    // `export function name(...)` -> keep declaration in scope and export at end.
    const exportedNames = [];
    out = out.replace(/^\s*export\s+(async\s+)?function\s+(\w+)/gm, (_m, asyncKw, name) => {
        exportedNames.push(name);
        return `${asyncKw ?? ""}function ${name}`;
    });
    // `export const/let/var name = ...`
    out = out.replace(/^\s*export\s+(const|let|var)\s+(\w+)\s*=/gm, (_m, kw, name) => {
        exportedNames.push(name);
        return `${kw} ${name} =`;
    });
    // `export class Name ...`
    out = out.replace(/^\s*export\s+class\s+(\w+)/gm, (_m, name) => {
        exportedNames.push(name);
        return `class ${name}`;
    });
    // `export { a, b };`
    out = out.replace(/^\s*export\s*\{([^}]+)\}\s*;?/gm, (_m, names) =>
        names
            .split(",")
            .map((s) => s.trim())
            .filter(Boolean)
            .map((s) => {
                const asM = /^(\w+)\s+as\s+(\w+)$/.exec(s);
                return asM ? `exports.${asM[2]} = ${asM[1]};` : `exports.${s} = ${s};`;
            })
            .join(" "),
    );
    if (exportedNames.length > 0) {
        out += `\n${exportedNames.map((n) => `exports.${n} = ${n};`).join("\n")}\n`;
    }
    return out;
}

async function transpileTsToCjs(source) {
    const ts = await loadTypeScript();
    if (ts) {
        const transpiled = ts.transpileModule(source, {
            compilerOptions: {
                module: ts.ModuleKind.CommonJS,
                target: ts.ScriptTarget.ES2022,
                esModuleInterop: true,
            },
            reportDiagnostics: true,
        });
        const syntaxErr = (transpiled.diagnostics ?? []).find((d) => d.category === ts.DiagnosticCategory.Error);
        if (syntaxErr) {
            throw new Error(`TypeScript syntax error: ${ts.flattenDiagnosticMessageText(syntaxErr.messageText, "\n")}`);
        }
        return transpiled.outputText;
    }
    // Zero-dependency fallback on Node >= 22.6 when node_modules/typescript is not installed.
    const mod = await import("node:module");
    if (typeof mod.stripTypeScriptTypes !== "function") {
        throw new Error("TypeScript compiler unavailable for graph topology validation.");
    }
    const stripped = mod.stripTypeScriptTypes(source, { mode: "transform" });
    return rewriteEsmToCjs(stripped);
}

/**
 * Transpiles `graph.ts` and executes `buildGraph(ctx)` in a sandboxed VM with
 * lightweight `RenderGraph`/`createPass`/`Properties` recorders to extract the
 * built graph topology without requiring a WebGPU device.
 */
export async function extractGraphTopologyFromSource(source, manifest) {
    const cjsCode = await transpileTsToCjs(source);

    class MockProperties {
        constructor(init = {}) {
            this._map = new Map(init instanceof MockProperties ? init.entries() : Object.entries(init ?? {}));
        }
        entries() { return this._map.entries(); }
        get(k, def) { return this._map.has(k) ? this._map.get(k) : def; }
        set(k, v) { this._map.set(k, v); return this; }
        toObject() {
            const out = {};
            for (const [k, v] of [...this._map.entries()].sort(([a], [b]) => a.localeCompare(b))) {
                out[k] = normalizePropValue(v);
            }
            return out;
        }
    }

    class MockPass {
        constructor(type, props) {
            this.type = type;
            this._props = new MockProperties(props instanceof MockProperties ? props : (props ?? {}));
        }
        setProperties(props) {
            const incoming = props instanceof MockProperties ? props : new MockProperties(props ?? {});
            for (const [k, v] of incoming.entries()) this._props.set(k, v);
        }
        getProperties() { return this._props; }
    }

    class MockRenderGraph {
        constructor(_device, name = "") {
            this.name = name;
            this._passes = new Map();
            this._edges = [];
            this._outputs = new Set();
        }
        onResize() {}
        addPass(pass, id) {
            this._passes.set(id, pass);
            return pass;
        }
        getPass(id) { return this._passes.get(id); }
        addEdge(src, dst) { this._edges.push(`${src} -> ${dst}`); }
        markOutput(port) { this._outputs.add(port); }
        unmarkOutput(port) { this._outputs.delete(port); }
        toSnapshot() {
            const passes = [...this._passes.entries()]
                .map(([id, p]) => ({ id, type: p.type || "UnknownPass" }))
                .sort((a, b) => a.id.localeCompare(b.id));
            const edges = this._edges.slice().sort();
            const outputs = [...this._outputs].sort();
            const passProperties = {};
            for (const [id, p] of [...this._passes.entries()].sort(([a], [b]) => a.localeCompare(b))) {
                passProperties[id] = p.getProperties().toObject();
            }
            return { passes, edges, outputs, passProperties };
        }
    }

    const falcorStub = {
        RenderGraph: MockRenderGraph,
        Properties: MockProperties,
        createPass: (_device, type, props) => new MockPass(type, props),
        registerRenderPass: () => {},
        float2: (...a) => a,
        float3: (...a) => a,
        float4: (...a) => a,
    };

    const exportsObj = {};
    const moduleObj = { exports: exportsObj };
    const sandboxRequire = (spec) => {
        if (spec === "@web-falcor/falcor") return falcorStub;
        if (spec === "@web-falcor/render-passes") return {};
        if (/^\.\/passes\/[A-Za-z][A-Za-z0-9_]*(\.js|\.ts)?$/.test(spec)) return {};
        throw new Error(`Disallowed runtime import '${spec}' during topology validation.`);
    };
    const fn = vm.runInNewContext(
        `(function(exports, require, module) {\n${cjsCode}\n})`,
        { Math, Number, String, Boolean, Array, Object, Map, Set, JSON, Float32Array, Uint32Array, Int32Array, Uint8Array },
        { timeout: 2000 },
    );
    fn(exportsObj, sandboxRequire, moduleObj);
    const modExports = moduleObj.exports;
    const builder = modExports.buildGraph ?? modExports.default;
    if (typeof builder !== "function") {
        throw new Error("graph.ts must export buildGraph(ctx) or default(ctx).");
    }
    const g = builder({
        device: {},
        scene: {},
        width: manifest?.width ?? 512,
        height: manifest?.height ?? 512,
        frameIndex: (manifest?.frames ?? [0])[0] ?? 0,
        frameRate: manifest?.frameRate ?? 24,
    });
    if (!g || typeof g.toSnapshot !== "function") {
        throw new Error("graph.ts buildGraph(ctx) must return a RenderGraph.");
    }
    return g.toSnapshot();
}

/** Auto-registers and loads the baseline graph topology from the starting `graph.ts`. */
export async function ensureBaselineTopology(rootDir, manifest) {
    const baselinePath = resolve(rootDir, kBaselineFileRel);
    if (existsSync(baselinePath)) {
        return JSON.parse(readFileSync(baselinePath, "utf8"));
    }
    const graphPath = resolve(rootDir, "graph.ts");
    if (!existsSync(graphPath)) return null;
    const snap = await extractGraphTopologyFromSource(readFileSync(graphPath, "utf8"), manifest);
    mkdirSync(dirname(baselinePath), { recursive: true });
    writeFileSync(baselinePath, `${JSON.stringify(snap, null, 2)}\n`, "utf8");
    return snap;
}

function collectCustomPassTypes(passSources) {
    const types = [];
    for (const src of passSources.values()) {
        for (const m of src.matchAll(kRegisterPassRe)) types.push(m[1]);
    }
    return types;
}

/**
 * Unified D146 rule checker called by `write`, `edit`, `run`, and `submit`.
 */
export async function checkProjectRules(rootDir, manifest, options = {}) {
    const scope = manifest.editableScope;
    const overrides = options.fileOverrides ?? {};
    const errors = [];
    const fixes = [];

    for (const relPath of Object.keys(overrides)) {
        const perm = checkWritePermission(relPath, scope);
        if (!perm.ok) {
            errors.push(...perm.errors);
            fixes.push(...perm.fixes);
        }
    }
    if (errors.length > 0) return { ok: false, errors, fixes, topology: null };

    const graphPath = resolve(rootDir, "graph.ts");
    const graphSource = overrides["graph.ts"] ?? (existsSync(graphPath) ? readFileSync(graphPath, "utf8") : null);
    if (graphSource === null) {
        return {
            ok: false,
            errors: ["Missing 'graph.ts' in project root."],
            fixes: ["Create 'graph.ts' exporting buildGraph(ctx) -> RenderGraph."],
            topology: null,
        };
    }

    const passFiles = new Map();
    const passDir = resolve(rootDir, "passes");
    if (existsSync(passDir)) {
        for (const entry of readdirSync(passDir, { withFileTypes: true })) {
            if (entry.name.startsWith(".") || entry.name === "README.md") continue;
            const rel = `passes/${entry.name}`;
            if (entry.isDirectory()) {
                errors.push(`Nested subdirectories under passes/ are not allowed: '${rel}'.`);
                fixes.push("Remove nested subdirectories under passes/.");
                continue;
            }
            if (entry.isFile()) {
                const perm = checkWritePermission(rel, scope);
                if (!perm.ok) {
                    errors.push(...perm.errors);
                    fixes.push(...perm.fixes);
                } else {
                    passFiles.set(rel, readFileSync(resolve(passDir, entry.name), "utf8"));
                }
            }
        }
    }
    for (const [rel, content] of Object.entries(overrides)) {
        if (rel.startsWith("passes/")) passFiles.set(rel, content);
    }

    const graphStatic = checkTypeScriptSource("graph.ts", graphSource, scope);
    if (!graphStatic.ok) {
        errors.push(...graphStatic.errors);
        fixes.push(...graphStatic.fixes);
    }
    const tsPassSources = new Map();
    for (const [rel, content] of passFiles) {
        if (!rel.endsWith(".ts")) continue;
        tsPassSources.set(rel, content);
        const passStatic = checkTypeScriptSource(rel, content, scope);
        if (!passStatic.ok) {
            errors.push(...passStatic.errors);
            fixes.push(...passStatic.fixes);
        }
    }
    if (errors.length > 0) return { ok: false, errors, fixes, topology: null };

    let baseline = options.baseline ?? null;
    if (!baseline) {
        try {
            baseline = await ensureBaselineTopology(rootDir, manifest);
        } catch (e) {
            const msg = `baseline graph.ts failed topology extraction: ${String(e instanceof Error ? e.message : e)}`;
            return { ok: false, errors: [msg], fixes: [], topology: null };
        }
    }

    let candidate;
    try {
        candidate = options.topologyValidator
            ? await options.topologyValidator(graphSource)
            : await extractGraphTopologyFromSource(graphSource, manifest);
    } catch (e) {
        const msg = `graph.ts failed validation: ${String(e instanceof Error ? e.message : e)}`;
        return {
            ok: false,
            errors: [msg],
            fixes: ["Fix the TypeScript or pass-property error in graph.ts and retry."],
            topology: null,
        };
    }

    const customPassTypes = collectCustomPassTypes(tsPassSources);
    const nodeCheck = verifyNodeTypePolicy(baseline, candidate, scope, customPassTypes);
    if (!nodeCheck.ok) {
        errors.push(...nodeCheck.errors);
        fixes.push(...nodeCheck.fixes);
    }

    if (scope.mode === "params_only") {
        if (!baseline) {
            errors.push(`Params-only baseline topology is missing (${kBaselineFileRel}).`);
            fixes.push("Initialize the project baseline topology before editing or submitting a params_only project.");
        } else {
            const topoCheck = verifyParamsOnlyTopology(
                baseline,
                candidate,
                scope.editablePassIds,
                scope.editableParams,
            );
            if (!topoCheck.ok) {
                errors.push(...topoCheck.errors);
                fixes.push(...topoCheck.fixes);
            }
        }
    }

    return { ok: errors.length === 0, errors, fixes, topology: candidate };
}
