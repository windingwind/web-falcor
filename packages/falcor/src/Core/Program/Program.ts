/**
 * Program & ProgramManager mirroring Falcor/Core/Program/Program.h and
 * ProgramManager.h. A Program is (source path + entry points + defines);
 * ProgramVersion is the compiled artifact for one define-set: WGSL + shader
 * modules + reflection + parsed bindings.
 */

import { Device } from "../API/Device.js";
import { DefineList } from "./DefineList.js";
import { fixupWgsl } from "./WgslFixups.js";
import { SlangCompiler, ShaderType, loadSlangRuntime, type SlangRuntime, type CompileModule, type ShaderSourceResolver, type EntryPointDesc } from "./SlangCompiler.js";
import { kShaderOverrides } from "./ShaderOverrides.js";
import { ProgramReflection, isLoadOnlyWgsl, parseWgslBindings, type WgslBinding } from "./ProgramReflection.js";
import { RuntimeError } from "../Error.js";

/** Mirrors ProgramDesc::ShaderSource: a file (shader-root path) or a code string. */
export type ShaderSourceDesc = { file: string } | { string: string; path?: string };

/** Mirrors ProgramDesc::ShaderModule: one translation unit from files and strings; a named module can be imported by name. */
export interface ShaderModuleDesc {
    name?: string;
    sources: ShaderSourceDesc[];
}

export interface ProgramDesc {
    /**
     * Shader module path(s) relative to the shader root, e.g.
     * "RenderPasses/ToneMapper/ToneMapper.cs.slang". Multiple modules mirror
     * Falcor's multi-translation-unit programs; entry points reference modules
     * via moduleIndex.
     */
    path?: string | string[];
    /** Modules composed of files and strings (ProgramDesc::addShaderModule); appended after `path`. */
    modules?: ShaderModuleDesc[];
    /** Mirrors ProgramDesc::addTypeConformances: IDs for createDynamicObject<Interface, T>(id, data). */
    typeConformances?: TypeConformance[];
    entryPoints: EntryPointDesc[];
    /**
     * slang-wasm build to compile with (URL of its slang-wasm.js) instead of the default; it must
     * be loaded first with ProgramManager.loadSlangRuntime. For kernels a newer Slang breaks.
     */
    slangRuntime?: string;
}

/** Mirrors TypeConformance + its conformance ID. */
export interface TypeConformance {
    typeName: string;
    interfaceName: string;
    id: number;
}

export interface EntryPointKernel {
    name: string;
    type: ShaderType;
    wgsl: string;
    module: GPUShaderModule;
    bindings: WgslBinding[];
}

/** Flattens a ProgramDesc into the compiler's module list. */
function programModules(desc: ProgramDesc): CompileModule[] {
    const paths = desc.path === undefined ? [] : typeof desc.path === "string" ? [desc.path] : desc.path;
    const out: CompileModule[] = paths.map((path) => ({ path, sources: [{ file: path }] }));
    (desc.modules ?? []).forEach((m, i) => {
        const first = m.sources[0];
        const path = first && "file" in first ? first.file : (first && "string" in first && first.path) || `${m.name ?? `ShaderStringModule${i}`}.slang`;
        out.push({ path, name: m.name, sources: m.sources });
    });
    return out;
}

/** Compiled program for one define-set (mirrors Falcor::ProgramVersion/ProgramKernels). */
export class ProgramVersion {
    constructor(
        public readonly reflection: ProgramReflection,
        public readonly kernels: EntryPointKernel[],
    ) {}

    getKernel(name: string, type?: ShaderType): EntryPointKernel {
        const k = this.kernels.find((k) => k.name === name && (type === undefined || k.type === type));
        if (!k) throw new RuntimeError(`No kernel '${name}'${type !== undefined ? ` of stage ${ShaderType[type]}` : ""} in program version`);
        return k;
    }
}

export class Program {
    private versions = new Map<string, ProgramVersion>();
    /** Shader generation the cached versions were compiled in. */
    private generation = 0;

    constructor(
        public readonly device: Device,
        public readonly desc: ProgramDesc,
        public readonly defines: DefineList,
    ) {}

    /** Mirrors Program::getActiveVersion: compile-on-miss per define-set. */
    getActiveVersion(): ProgramVersion {
        const manager = this.device.programManager;
        // A shader reload invalidates everything compiled before it.
        if (manager.generation !== this.generation) {
            this.versions.clear();
            this.generation = manager.generation;
        }
        const key = this.defines.key();
        let version = this.versions.get(key);
        if (!version) {
            version = manager.compileProgram(this.desc, this.defines);
            this.versions.set(key, version);
        }
        return version;
    }

    addDefine(name: string, value: string | number | boolean = ""): this {
        this.defines.add(name, value);
        return this;
    }

    removeDefine(name: string): this {
        this.defines.remove(name);
        return this;
    }

    /** Mirrors Program::setDefines: replaces the define set. */
    setDefines(defines: DefineList | Record<string, string | number | boolean>): this {
        this.defines.clear();
        this.defines.addAll(defines);
        return this;
    }

    /** Mirrors Program::getTypeConformances. */
    getTypeConformances(): TypeConformance[] {
        return [...(this.desc.typeConformances ?? [])];
    }

    /** Mirrors Program::setTypeConformances; conformances are part of the compile, so versions are dropped. */
    setTypeConformances(conformances: TypeConformance[]): this {
        this.desc.typeConformances = [...conformances];
        this.versions.clear();
        return this;
    }

    /** Mirrors Program::addTypeConformance: an already listed type/interface pair keeps its ID. */
    addTypeConformance(typeName: string, interfaceName: string, id: number): this {
        const list = this.getTypeConformances();
        if (list.some((c) => c.typeName === typeName && c.interfaceName === interfaceName)) return this;
        return this.setTypeConformances([...list, { typeName, interfaceName, id }]);
    }

    /** Mirrors Program::removeTypeConformance. */
    removeTypeConformance(typeName: string, interfaceName: string): this {
        return this.setTypeConformances(this.getTypeConformances().filter((c) => c.typeName !== typeName || c.interfaceName !== interfaceName));
    }
}

function shaderTypeToVisibility(type: ShaderType): GPUShaderStageFlags {
    switch (type) {
        case ShaderType.Compute: return GPUShaderStage.COMPUTE;
        case ShaderType.Vertex: return GPUShaderStage.VERTEX;
        case ShaderType.Pixel: return GPUShaderStage.FRAGMENT;
        default: return GPUShaderStage.COMPUTE;
    }
}

/** Mirrors Falcor::ProgramManager (device-owned program factory + cache + global defines). */
/** Mirrors ProgramManager::CompilationStats (times in seconds): versions are Slang compiles, kernels the WGSL modules. */
export interface CompilationStats {
    programVersionCount: number;
    /** Program versions served from the program cache (no Slang compile, no shader module creation). */
    programVersionCacheHits: number;
    programKernelsCount: number;
    programVersionMaxTime: number;
    programKernelsMaxTime: number;
    programVersionTotalTime: number;
    programKernelsTotalTime: number;
}

const kNoCompilationStats: CompilationStats = { programVersionCount: 0, programVersionCacheHits: 0, programKernelsCount: 0, programVersionMaxTime: 0, programKernelsMaxTime: 0, programVersionTotalTime: 0, programKernelsTotalTime: 0 };

export class ProgramManager {
    readonly globalDefines = new DefineList();
    private stats: CompilationStats = { ...kNoCompilationStats };

    /** Mirrors ProgramManager::getCompilationStats. */
    getCompilationStats(): CompilationStats {
        return { ...this.stats };
    }

    /** Mirrors ProgramManager::resetCompilationStats. */
    resetCompilationStats(): void {
        this.stats = { ...kNoCompilationStats };
    }
    private compiler: SlangCompiler;
    /** Compilers over other slang-wasm builds, by URL (ProgramDesc.slangRuntime). */
    private altCompilers = new Map<string, { runtime: SlangRuntime; compiler: SlangCompiler }>();
    private resolveSource: ShaderSourceResolver;
    private filePaths: string[];
    /** Bumped by reloadAllPrograms; Programs drop cached versions when it moves. */
    private reloadGeneration = 0;
    /**
     * Program cache shared by all Programs of this device: compiled versions keyed by everything that determines the
     * compile (modules incl. inline source strings, entry points, effective defines, type conformances, Slang runtime).
     * Shader files are resolved by path, so the cache is cleared whenever the sources can change (reloadAllPrograms).
     * Without it every new pass instance recompiles its shaders, e.g. each rebuild of a render graph. ProgramVersions
     * are immutable after creation, so sharing them between Programs is safe.
     */
    private versionCache = new Map<string, ProgramVersion>();
    /** Device-wide GPUComputePipeline cache keyed by entryPoint + final WGSL (shared across ComputePass instances). */
    private computePipelineCache = new Map<string, GPUComputePipeline>();
    /** Device-wide GraphicsStateObject cache keyed by vertex/fragment WGSL + raster state (shared across GraphicsState instances). */
    private renderPipelineCache = new Map<string, unknown>();
    /** Set to false to compile every Program version anew (e.g. to measure compile times). */
    programCacheEnabled = true;

    constructor(
        private readonly device: Device,
        resolveSource: ShaderSourceResolver,
        filePaths: string[],
    ) {
        this.resolveSource = resolveSource;
        this.filePaths = filePaths;
        this.compiler = this.createCompiler();

        // f16 demotion: when the device lacks shader-f16, map half types to f32 at
        // the token level (WGSL 'enable f16' would fail validation otherwise).
        // Literals like 1.h constant-fold; f16tof32/f32tof16 lower to pack/unpack2x16float.
        // Divergence: f16 storage precision becomes f32 math with f16 rounding only at
        // pack boundaries. 16-bit index buffers are unsupported in this mode.
        if (!device.hasFeature("shader-f16")) {
            this.globalDefines.addAll({
                WEBFALCOR_NO_F16: 1,
                float16_t: "float",
                float16_t2: "float2",
                float16_t3: "float3",
                float16_t4: "float4",
            });
        }
        // WGSL has no 16-bit integers at all (PathState.rejectedHits etc.);
        // demote unconditionally — packing code masks to 16 bits already.
        this.globalDefines.addAll({
            uint16_t: "uint",
            uint16_t2: "uint2",
            uint16_t4: "uint4",
            int16_t: "int",
        });
    }

    /** Substitutes WGSL-incompatible upstream files with WebFalcor overrides (docs §4.3). */
    private createCompiler(runtime?: SlangRuntime): SlangCompiler {
        const resolveWithOverrides: ShaderSourceResolver = (path) => this.resolveSource(kShaderOverrides[path] ?? path);
        // Older builds lack ByteAddressBuffer.Load2/3/4 for WGSL; the generic Load<T> is equivalent.
        const transform = runtime ? (src: string) => src.replace(/\.Load([234])\(/g, ".Load<uint$1>(") : undefined;
        return new SlangCompiler(resolveWithOverrides, this.filePaths, runtime, transform);
    }

    /** Loads another slang-wasm build for programs that name it in ProgramDesc.slangRuntime. */
    async loadSlangRuntime(url: string): Promise<void> {
        if (this.altCompilers.has(url)) return;
        const runtime = await loadSlangRuntime(url);
        if (!this.altCompilers.has(url)) this.altCompilers.set(url, { runtime, compiler: this.createCompiler(runtime) });
    }

    /** The shader sources in use; wrap these to patch a file and reload. */
    getSourceProvider(): { resolveSource: ShaderSourceResolver; filePaths: string[] } {
        return { resolveSource: this.resolveSource, filePaths: this.filePaths };
    }

    /** Counter identifying the current shader generation (see reloadAllPrograms). */
    get generation(): number {
        return this.reloadGeneration;
    }

    /**
     * Mirrors ProgramManager::reloadAllPrograms: throws away every compiled
     * version so the next use recompiles from the current sources. Passes pick
     * the new kernels up on their next `getRootVar`/`execute`, which is where
     * render passes already re-bind, so a live render graph keeps running.
     *
     * The shader sources live in the app (it fetches them), so pass `source`
     * after re-fetching them; without it the existing resolver is re-read,
     * which is enough when the app mutates its own source map in place.
     */
    reloadAllPrograms(source?: { resolveSource: ShaderSourceResolver; filePaths: string[] }): void {
        if (source) {
            this.resolveSource = source.resolveSource;
            this.filePaths = source.filePaths;
        }
        this.versionCache.clear();
        this.computePipelineCache.clear();
        this.renderPipelineCache.clear();
        this.compiler.dispose();
        this.compiler = this.createCompiler();
        for (const alt of this.altCompilers.values()) {
            alt.compiler.dispose();
            alt.compiler = this.createCompiler(alt.runtime);
        }
        this.reloadGeneration++;
    }

    /** Adds shader files (e.g. a script's own modules) so imports resolve them; reloads programs if any changed. */
    addShaderFiles(files: Record<string, string>): void {
        const changed = Object.entries(files).filter(([path, source]) => this.resolveSource(path) !== source);
        if (changed.length === 0) return;
        const extra = new Map(changed);
        const prev = this.resolveSource;
        const known = new Set(this.filePaths);
        this.reloadAllPrograms({ resolveSource: (path) => extra.get(path) ?? prev(path), filePaths: [...this.filePaths, ...[...extra.keys()].filter((p) => !known.has(p))] });
    }

    createProgram(desc: ProgramDesc, defines = new DefineList()): Program {
        return new Program(this.device, desc, defines);
    }

    compileProgram(desc: ProgramDesc, defines: DefineList): ProgramVersion {
        const allDefines = this.globalDefines.clone().addAll(defines);
        const alt = desc.slangRuntime ? this.altCompilers.get(desc.slangRuntime) : undefined;
        if (desc.slangRuntime && !alt) throw new RuntimeError(`Slang runtime ${desc.slangRuntime} not loaded (ProgramManager.loadSlangRuntime)`);
        const compiler = alt?.compiler ?? this.compiler;
        const modules = programModules(desc);
        const cacheKey = JSON.stringify([modules, desc.entryPoints, allDefines.key(), desc.typeConformances ?? [], desc.slangRuntime ?? ""]);
        if (this.programCacheEnabled) {
            const cached = this.versionCache.get(cacheKey);
            if (cached) {
                this.stats.programVersionCacheHits++;
                return cached;
            }
        }
        const t0 = performance.now();
        const result = compiler.compile(modules, desc.entryPoints, allDefines, desc.typeConformances ?? []);
        const t1 = performance.now();
        const codes = desc.entryPoints.map((_ep, i) => fixupWgsl(result.entryPointCode[i]!));
        const loadOnly = isLoadOnlyWgsl(codes);
        const kernels = desc.entryPoints.map((ep, i) => {
            const wgsl = codes[i]!;
            return {
                name: ep.name,
                type: ep.type,
                wgsl,
                module: this.device.gpuDevice.createShaderModule({ label: `${String(desc.path ?? desc.modules?.[0]?.name ?? "")}:${ep.name}`, code: wgsl }),
                bindings: parseWgslBindings(wgsl, shaderTypeToVisibility(ep.type), loadOnly),
            };
        });
        const [versionTime, kernelsTime] = [(t1 - t0) / 1000, (performance.now() - t1) / 1000];
        const st = this.stats;
        st.programVersionCount++;
        st.programKernelsCount += kernels.length;
        st.programVersionTotalTime += versionTime;
        st.programKernelsTotalTime += kernelsTime;
        st.programVersionMaxTime = Math.max(st.programVersionMaxTime, versionTime);
        st.programKernelsMaxTime = Math.max(st.programKernelsMaxTime, kernelsTime);
        const version = new ProgramVersion(new ProgramReflection(result.reflection), kernels);
        if (this.programCacheEnabled) this.versionCache.set(cacheKey, version);
        return version;
    }

    /** Drops all cached program versions (Programs keep the versions they already hold). */
    clearProgramCache(): void {
        this.versionCache.clear();
        this.computePipelineCache.clear();
        this.renderPipelineCache.clear();
    }

    /** Returns a cached GPUComputePipeline for `key` (entry + final WGSL), or creates and caches it. */
    getOrCreateComputePipeline(key: string, create: () => GPUComputePipeline): GPUComputePipeline {
        if (this.programCacheEnabled) {
            const cached = this.computePipelineCache.get(key);
            if (cached) return cached;
        }
        const pipeline = create();
        if (this.programCacheEnabled) this.computePipelineCache.set(key, pipeline);
        return pipeline;
    }

    /** Returns a cached render pipeline / GraphicsStateObject for `key` (WGSL + state), or creates and caches it. */
    getOrCreateRenderPipeline<T>(key: string, create: () => T): T {
        if (this.programCacheEnabled) {
            const cached = this.renderPipelineCache.get(key) as T | undefined;
            if (cached !== undefined) return cached;
        }
        const value = create();
        if (this.programCacheEnabled) this.renderPipelineCache.set(key, value);
        return value;
    }

    /** Number of program versions in the program cache. */
    get programCacheSize(): number {
        return this.versionCache.size;
    }
}

declare module "../API/Device.js" {
    interface Device {
        programManager: ProgramManager;
        /** Initializes the program system (slang-wasm + shader source registry). */
        setProgramManager(manager: ProgramManager): void;
    }
}

Device.prototype.setProgramManager = function (manager: ProgramManager): void {
    Object.defineProperty(this, "programManager", { value: manager, writable: false, configurable: true });
};
