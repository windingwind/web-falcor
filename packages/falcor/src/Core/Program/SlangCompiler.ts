/**
 * Runtime Slang->WGSL compiler wrapping slang-wasm (the same compiler front-end
 * native Falcor embeds via slang-gfx). See docs §4.1.
 *
 * Translation-unit semantics: Falcor injects program defines into every
 * translation unit of a compile request. The wasm binding's module API keeps
 * preprocessor state per module, so we reproduce Falcor's behavior by creating
 * one Slang session per define-set (== Falcor's ProgramVersion granularity) and
 * prepending the define header to every module source registered in that
 * session's filesystem.
 */

import { DefineList } from "./DefineList.js";
import { RuntimeError } from "../Error.js";
import { lowerHostShareableBools, lowerWriteOnlyStorageTextures, relaxSubgroupUniformity } from "./WgslBoolLowering.js";

/** Slang stage ids (slang.h SlangStage). */
export enum ShaderType {
    Vertex = 1,
    Hull = 2,
    Domain = 3,
    Geometry = 4,
    Pixel = 5,
    Compute = 6,
}

export interface EntryPointDesc {
    name: string;
    type: ShaderType;
    /** Index into the program's module list (default 0). */
    moduleIndex?: number;
}

export interface CompileResult {
    /** WGSL source per entry point, in request order. */
    entryPointCode: string[];
    /** Slang reflection (ProgramLayout.toJsonObject()). */
    reflection: SlangReflectionJson;
}

/** Shape of the slang reflection JSON we rely on (subset). */
export interface SlangReflectionJson {
    parameters?: SlangReflectionParameter[];
    /** getStringHash() literals, string -> signed 32-bit hash. */
    hashedStrings?: Record<string, number>;
    entryPoints?: {
        name: string;
        stage?: string;
        threadGroupSize?: number[];
        parameters?: SlangReflectionParameter[];
        bindings?: unknown[];
    }[];
}

export interface SlangReflectionParameter {
    name: string;
    binding?: { kind: string; index?: number; space?: number; offset?: number; size?: number; used?: number };
    type?: SlangReflectionType;
}

export interface SlangReflectionType {
    kind: string;
    name?: string;
    baseShape?: string;
    elementCount?: number;
    rowCount?: number;
    columnCount?: number;
    scalarType?: string;
    elementType?: SlangReflectionType;
    resultType?: SlangReflectionType;
    fields?: (SlangReflectionParameter & { binding?: { kind: string; offset?: number; size?: number } })[];
    access?: string;
    /** Present on parameterBlock types: element layout incl. total uniform size. */
    elementVarLayout?: {
        type?: SlangReflectionType;
        bindings?: { kind: string; index?: number; offset?: number; size?: number; count?: number }[];
    };
    [key: string]: unknown;
}

/**
 * Type conformances without slang-wasm's conformance components: each
 * createDynamicObject<I, T>(id, data) becomes a generated switch that
 * reinterprets `data` as the type registered for `id` (what the conformance
 * table does natively). Unregistered IDs fall back to the first conformance.
 */
export function lowerDynamicObjects(source: string, conformances: { typeName: string; interfaceName: string; id: number }[]): string {
    const re = /createDynamicObject\s*<\s*(\w+)\s*,\s*([^>]+?)\s*>\s*\(/g;
    if (conformances.length === 0 || !re.test(source)) return source;
    const used = new Set<string>();
    const out = source.replace(re, (_m, iface: string, dataType: string) => {
        used.add(iface);
        return `__webfalcor_createDynamicObject_${iface}<${dataType}>(`;
    });
    const fns = [...used].map((iface) => {
        const cases = conformances.filter((c) => c.interfaceName === iface).sort((a, b) => a.id - b.id);
        if (cases.length === 0) return "";
        const body = cases.map((c) => `    case ${c.id}: return reinterpret<${c.typeName}, T>(data);`).join("\n");
        return `\n${iface} __webfalcor_createDynamicObject_${iface}<T>(int typeId, T data)\n{\n    switch (typeId)\n    {\n${body}\n    default: return reinterpret<${cases[0]!.typeName}, T>(data);\n    }\n}\n`;
    });
    return out + fns.join("");
}

/**
 * WGSL has no typed (texel) buffers: Buffer<T>/RWBuffer<T> become StructuredBuffer<T>/
 * RWStructuredBuffer<T>, which index and Load the same way (the host binds typed buffers as
 * storage buffers). GetDimensions differs in arity and 3-component elements get a 16-byte
 * stride, which the shaders that need it handle in their overrides.
 */
export function lowerTypedBuffers(source: string): string {
    return source.replace(/\b(RW)?Buffer\s*</g, (_m, rw: string | undefined) => `${rw ?? ""}StructuredBuffer<`);
}

/**
 * Wraps the operand of Slang's vector/matrix negation `(vecN<T>(0) - x)` in parentheses.
 * The bare `(0)` constructor only comes from negation (user zeros emit `(0.0f)`/`(i32(0))`).
 */
export function parenthesizeNegations(wgsl: string): string {
    const re = /\((?:vec[234]|mat[234]x[234])<(?:f32|f16|i32|u32)>\(0\) - /g;
    const starts = [...wgsl.matchAll(re)].map((m) => m.index! + m[0].length);
    let out = wgsl;
    // Last first: inner negations sit later in the text, and edits there keep earlier offsets valid.
    for (const start of starts.reverse()) {
        let depth = 0;
        let end = start;
        for (; end < out.length; end++) {
            const c = out[end];
            if (c === "(" || c === "[") depth++;
            else if (c === ")" || c === "]") {
                if (depth === 0) break;
                depth--;
            }
        }
        out = `${out.slice(0, start)}(${out.slice(start, end)})${out.slice(end)}`;
    }
    return out;
}

/** A compile unit: shader-root path (for #line / relative imports), optional module name, and its sources. */
export interface CompileModule {
    path: string;
    name?: string;
    sources: ({ file: string } | { string: string; path?: string })[];
}

/** Source-file registry: shader path (Falcor-style, e.g. "Utils/Math/MathHelpers.slang") -> source. */
export type ShaderSourceResolver = (path: string) => string | undefined;

interface SlangModuleApi {
    findAndCheckEntryPoint(name: string, stage: number): SlangComponentApi | null;
}
interface SlangComponentApi {
    link(): SlangComponentApi;
    getEntryPointCode(entryPointIndex: number, targetIndex: number): string;
    getLayout(targetIndex: number): { toJsonObject(): SlangReflectionJson } | null;
}
interface SlangSessionApi {
    loadModuleFromSource(source: string, name: string, path: string): (SlangModuleApi & SlangComponentApi) | null;
    createCompositeComponentType(components: unknown[]): SlangComponentApi;
}
interface SlangWasmApi {
    createGlobalSession(): { createSession(target: number): SlangSessionApi | null } | null;
    getCompileTargets(): { name: string; value: number }[];
    getLastError(): { type: string; message: string };
    FS: {
        createPath(parent: string, path: string, canRead: boolean, canWrite: boolean): void;
        writeFile(path: string, data: string): void;
        analyzePath(path: string): { exists: boolean };
        symlink(target: string, linkPath: string): void;
    };
}

/** One loaded slang-wasm build: the module, its process-wide global session and WGSL target id. */
export interface SlangRuntime {
    readonly url: string;
    readonly instance: SlangWasmApi;
    readonly globalSession: { createSession(target: number): SlangSessionApi | null };
    readonly wgslTargetId: number;
}

const runtimes = new Map<string, Promise<SlangRuntime>>();
let defaultRuntime: SlangRuntime | null = null;

/** Loads a slang-wasm build once per URL (`moduleUrl` points at its slang-wasm.js). */
export function loadSlangRuntime(moduleUrl: string): Promise<SlangRuntime> {
    let rt = runtimes.get(moduleUrl);
    if (!rt) {
        rt = (async () => {
            const { default: factory } = (await import(/* @vite-ignore */ moduleUrl)) as { default: () => Promise<SlangWasmApi> };
            const instance = await factory();
            const wgsl = instance.getCompileTargets().find((t) => t.name === "WGSL");
            if (!wgsl) throw new RuntimeError("slang-wasm build lacks the WGSL target");
            // One global session per build: each loads the full Slang core module and is never
            // freed — creating one per define-set exhausts the wasm heap after ~15 program variants.
            const globalSession = instance.createGlobalSession();
            if (!globalSession) throw new RuntimeError("Failed to create Slang global session");
            return { url: moduleUrl, instance, globalSession, wgslTargetId: wgsl.value };
        })();
        runtimes.set(moduleUrl, rt);
    }
    return rt;
}

/** Loads the default slang-wasm build (idempotent). */
export async function initSlang(moduleUrl: string): Promise<void> {
    if (defaultRuntime) return;
    defaultRuntime = await loadSlangRuntime(moduleUrl);
}

export function isSlangInitialized(): boolean {
    return defaultRuntime !== null;
}

export class SlangCompiler {
    /** Session cache keyed by define-set (mirrors ProgramVersion caching). */
    private sessions = new Map<string, SlangSessionApi>();
    private registeredFiles: string[] = [];

    private readonly rt: SlangRuntime;

    constructor(
        private readonly resolveSource: ShaderSourceResolver,
        private readonly filePaths: string[],
        runtime?: SlangRuntime,
        /** Extra source rewrite for this build (e.g. constructs an older Slang can't emit). */
        private readonly transform: (source: string) => string = (source) => source,
    ) {
        if (!runtime && !defaultRuntime) throw new RuntimeError("Call initSlang() before constructing SlangCompiler");
        this.rt = runtime ?? defaultRuntime!;
        this.registeredFiles = filePaths;
    }

    /**
     * Rewrites #include directives to absolute MEMFS paths. The wasm binding has
     * no -I search-path API; Falcor includes are shader-root-relative, with
     * occasional same-directory relative includes.
     */
    private rewriteIncludes(source: string, filePath: string): string {
        const dir = filePath.split("/").slice(0, -1).join("/");
        const known = new Set(this.registeredFiles);
        return lowerTypedBuffers(this.transform(source)).replace(/^(\s*#\s*include\s+")([^"]+)(")/gm, (_m, pre: string, target: string, post: string) => {
            if (target.startsWith("/")) return `${pre}${target}${post}`;
            if (known.has(target)) return `${pre}/${target}${post}`;
            // Same-directory relative, with `..` segments resolved (NRD's "../Include/NRD.hlsli").
            const parts: string[] = [];
            for (const seg of (dir ? `${dir}/${target}` : target).split("/")) {
                if (seg === "..") parts.pop();
                else if (seg !== ".") parts.push(seg);
            }
            const relative = parts.join("/");
            if (known.has(relative)) return `${pre}/${relative}${post}`;
            return `${pre}${target}${post}`; // leave unresolved; slang reports the error
        });
    }

    /** Define-set key whose header the (global) MEMFS files currently carry. */
    private fsOwnerKey: string | null = null;

    /** Writes all registered shader files with this define header prepended.
     *  MEMFS is shared across sessions while modules load lazily per session,
     *  so the files must carry the ACTIVE session's defines whenever a compile
     *  may trigger implicit module loads. */
    private writeShaderFiles(defines: DefineList): void {
        const slang = this.rt.instance;
        const header = defines.toHeader();
        const dirs = new Set<string>();
        this.shaderDirectories.clear();
        for (const path of this.registeredFiles) {
            const source = this.resolveSource(path);
            if (source === undefined) continue;
            let directory = "";
            for (const part of path.split("/")) {
                let children = this.shaderDirectories.get(directory);
                if (!children) this.shaderDirectories.set(directory, (children = new Set()));
                children.add(part);
                directory = directory ? `${directory}/${part}` : part;
            }
            const dir = path.split("/").slice(0, -1).join("/");
            if (dir) {
                slang.FS.createPath("/", dir, true, true);
                dirs.add(dir);
            }
            const rewritten = this.rewriteIncludes(source, path);
            // Prepend program defines to modules only — .slangh files are textually
            // included into units that already carry the defines (avoid redefinition).
            const prefix = path.endsWith(".slangh") || path.endsWith(".h") ? "" : header;
            // #line keeps diagnostics pointing at the original source.
            slang.FS.writeFile(`/${path}`, `${prefix}#line 1 "${path}"\n${rewritten}`);
        }
        // Modules loaded implicitly from the FS are recorded without a leading
        // slash, so their imports resolve relative to their own directory.
        // Falcor imports are shader-root-relative: symlink each top-level root
        // into every directory so dir-relative resolution lands at the root.
        for (const dir of dirs) this.linkShaderRoots(dir);
        this.fsOwnerKey = defines.key();
    }

    /** Registered directory children before adding import aliases. */
    private readonly shaderDirectories = new Map<string, Set<string>>();

    /** Links every top-level shader root into `dir`, so root-relative imports resolve from it. */
    private linkShaderRoots(dir: string): void {
        for (const root of this.shaderDirectories.get("") ?? []) {
            if (!root.includes(".")) this.linkShaderPath(root, `${dir}/${root}`);
        }
    }

    private linkShaderPath(source: string, destination: string): void {
        if (this.shaderDirectories.has(destination)) {
            // A real directory such as WebFalcor/Scene can share a name with an import root.
            // Link the root's children into it and keep existing local files.
            for (const name of this.shaderDirectories.get(source) ?? []) {
                this.linkShaderPath(`${source}/${name}`, `${destination}/${name}`);
            }
            return;
        }
        try {
            this.rt.instance.FS.symlink(`/${source}`, `/${destination}`);
        } catch {
            // A real file or an existing import alias already supplies the path.
        }
    }

    /** Sessions hold compiled-module caches that grow the wasm heap; past
     *  ~20 program variants slang-wasm aborts ("unreachable"). Keep an LRU of
     *  recent sessions and delete() evicted ones (embind teardown). */
    private static readonly kMaxSessions = 6;

    /** Source each session loaded per module name. */
    private loadedSources = new WeakMap<SlangSessionApi, Map<string, string>>();

    /** Sessions replaced after a module-name conflict; kept alive (deleting them lost the GPU device). */
    private retiredSessions: SlangSessionApi[] = [];

    private evictSession(key: string): void {
        const session = this.sessions.get(key);
        this.sessions.delete(key);
        if (session) this.retiredSessions.push(session);
    }

    /** Releases every cached session (embind teardown); used by shader reload. */
    dispose(): void {
        for (const session of this.sessions.values()) (session as { delete?: () => void }).delete?.();
        this.sessions.clear();
        this.fsOwnerKey = null;
    }

    private getSession(defines: DefineList): SlangSessionApi {
        const key = defines.key();
        let session = this.sessions.get(key) ?? null;
        if (session) {
            // LRU touch.
            this.sessions.delete(key);
            this.sessions.set(key, session);
        } else {
            while (this.sessions.size >= SlangCompiler.kMaxSessions) {
                const [oldKey, old] = this.sessions.entries().next().value as [string, SlangSessionApi];
                this.sessions.delete(oldKey);
                (old as { delete?: () => void }).delete?.();
            }
            session = this.rt.globalSession.createSession(this.rt.wgslTargetId) ?? null;
            if (!session) throw new RuntimeError("Failed to create Slang session");
            this.sessions.set(key, session);
        }
        // A session created for another define set may have stamped the shared
        // MEMFS with its header since this session last compiled; refresh so
        // lazy module loads during the upcoming compile see OUR defines.
        if (this.fsOwnerKey !== key) this.writeShaderFiles(defines);
        return session;
    }

    /**
     * Compiles a program (one or more source modules + entry points) to WGSL +
     * reflection. Mirrors ProgramManager::createProgramKernels' compile request;
     * multiple modules cover Falcor's multi-translation-unit programs (e.g.
     * FullScreenPass.vs.slang + user pixel shader).
     */
    compile(
        modulesIn: string | string[] | CompileModule[],
        entryPoints: EntryPointDesc[],
        defines = new DefineList(),
        typeConformances: { typeName: string; interfaceName: string; id: number }[] = [],
    ): CompileResult {
        const list: CompileModule[] = (typeof modulesIn === "string" ? [modulesIn] : modulesIn).map((m) => (typeof m === "string" ? { path: m, sources: [{ file: m }] } : m));
        const paths = list.map((m) => m.path);
        const slang = this.rt.instance;
        const header = defines.toHeader();
        // Populate MEMFS and its directory index before linking any external
        // module directory: a registered but unavailable file creates neither.
        let session = this.getSession(defines);
        const prepared = list.map(({ path, name, sources }) => {
            // One translation unit per module: its files and strings in order (ProgramDesc::ShaderModule).
            const parts = sources.map((src) => {
                if ("file" in src) {
                    const text = this.resolveSource(src.file);
                    if (text === undefined) throw new RuntimeError(`Shader source not found: ${src.file}`);
                    return `#line 1 "${src.file}"\n${this.rewriteIncludes(text, src.file)}`;
                }
                return `#line 1 "${src.path ?? path}"\n${lowerTypedBuffers(this.transform(src.string))}`;
            });
            const joined = parts.join("\n");
            const rewritten = lowerDynamicObjects(joined, typeConformances);
            // Sessions cache modules by name: a conformance-lowered variant needs its own name.
            const variant = rewritten === joined ? "" : `__tc_${typeConformances.map((c) => `${c.typeName}_${c.id}`).join("_")}`;
            const moduleName = (name ?? path.replace(/[/.]/g, "_")) + variant;
            const loadPath = `/${variant ? path.replace(/(\.[^./]*)?$/, `${variant}$1`) : path}`.replace(/^\/+/, "/");
            // A module outside the shader tree (e.g. a script's own shader) still imports Falcor modules.
            const loadDir = loadPath.split("/").slice(1, -1).join("/");
            if (loadDir && !this.registeredFiles.some((f) => f.startsWith(`${loadDir}/`))) {
                slang.FS.createPath("/", loadDir, true, true);
                this.linkShaderRoots(loadDir);
            }
            return { path, moduleName, loadPath, source: `${header}${rewritten}` };
        });
        // Slang rejects reloading a module name with different source in one session: start a fresh one.
        let loaded = this.loadedSources.get(session);
        if (loaded && prepared.some((m) => loaded!.has(m.moduleName) && loaded!.get(m.moduleName) !== m.source)) {
            this.evictSession(defines.key());
            session = this.getSession(defines);
            loaded = undefined;
        }
        if (!loaded) this.loadedSources.set(session, (loaded = new Map()));
        const modules: (SlangModuleApi & SlangComponentApi)[] = prepared.map(({ path, moduleName, loadPath, source }) => {
            const module = session.loadModuleFromSource(source, moduleName, loadPath);
            loaded!.set(moduleName, source);
            if (!module) {
                const err = slang.getLastError();
                throw new RuntimeError(`Slang compilation failed for ${path}:\n${err.type}: ${err.message}`);
            }
            return module;
        });

        const eps: SlangComponentApi[] = entryPoints.map((ep) => {
            // Without a module index the entry point belongs to the last module that has it
            // (native csEntry applies to the most recently added module).
            let moduleIndex = ep.moduleIndex ?? modules.length - 1;
            let found = modules[moduleIndex]!.findAndCheckEntryPoint(ep.name, ep.type);
            for (let i = modules.length - 2; !found && ep.moduleIndex === undefined && i >= 0; i--) {
                found = modules[i]!.findAndCheckEntryPoint(ep.name, ep.type);
                if (found) moduleIndex = i;
            }
            if (!found) {
                const err = slang.getLastError();
                throw new RuntimeError(`Entry point '${ep.name}' not found in ${paths[moduleIndex]}:\n${err.type}: ${err.message}`);
            }
            return found;
        });

        const composite = session.createCompositeComponentType([...modules, ...eps]);
        const linked = composite.link();
        // Bools in cbuffer/structured-buffer layouts aren't host-shareable in WGSL; lower them to u32.
        // RWTextures that are only written become write-only (WGSL's read_write is r32-only).
        const entryPointCode = entryPoints.map((_ep, i) => lowerWriteOnlyStorageTextures(relaxSubgroupUniformity(lowerHostShareableBools(linked.getEntryPointCode(i, 0)))));
        // slang-wasm can abort WGSL emission silently (no diagnostics, empty code): fail loudly, naming the program.
        for (const [i, code] of entryPointCode.entries()) {
            if (!code || (!code.includes("@compute") && !code.includes("@fragment") && !code.includes("@vertex"))) throw new RuntimeError(emptyEmissionMessage(paths, entryPoints[i]!.name, defines, slang.getLastError()));
        }
        const layout = linked.getLayout(0);
        if (!layout) throw new RuntimeError("Slang reflection unavailable");
        return { entryPointCode, reflection: layout.toJsonObject() };
    }
}

/**
 * Error text for a silent WGSL emission failure (slang-wasm returns no code and no diagnostic). Names the program, the
 * entry point and every define, and lists the known causes, so the failure is attributable (R7: no silent miss).
 */
export function emptyEmissionMessage(paths: readonly string[], entryPoint: string, defines: DefineList, lastError?: { type: string; message: string }): string {
    const defineList = [...defines.entries()].map(([k, v]) => (v === "" ? k : `${k}=${v}`)).join(" ");
    const last = lastError && lastError.message ? `\nslang last error: ${lastError.type}: ${lastError.message}` : "";
    return (
        `Slang emitted no WGSL for entry point '${entryPoint}' of ${paths.join(" + ")} (silent backend failure, no diagnostic).\n` +
        "Likely causes: a type that outgrows its interface's [anyValueSize] slot (e.g. a material instance larger than " +
        "FALCOR_MATERIAL_INSTANCE_SIZE; see tests/material-instance-size.test.ts), fp64 constructs, or another construct the " +
        `WGSL backend cannot emit.\ndefines (${defines.size}): ${defineList}${last}`
    );
}
