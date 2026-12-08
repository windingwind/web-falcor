/**
 * Compute pass mirroring Falcor/Core/Pass/ComputePass.h.
 */

import type { Device } from "../API/Device.js";
import type { ComputeContext } from "../API/ComputeContext.js";
import { DefineList } from "../Program/DefineList.js";
import { ShaderType } from "../Program/SlangCompiler.js";
import { ParameterBlock, makeRootVar, type ShaderVar } from "../Program/ParameterBlock.js";
import type { ProgramReflection, WgslBinding } from "../Program/ProgramReflection.js";
import { RuntimeError } from "../Error.js";
import type { Program, ProgramVersion, EntryPointKernel, ShaderModuleDesc, TypeConformance } from "../Program/Program.js";

export interface ComputePassDesc {
    path?: string;
    /** ProgramDesc shader modules (files and strings), after `path`. */
    modules?: ShaderModuleDesc[];
    /** ProgramDesc::addTypeConformances. */
    typeConformances?: TypeConformance[];
    csEntry?: string;
    defines?: DefineList | Record<string, string | number | boolean>;
    /** ProgramDesc.slangRuntime: compile with another (preloaded) slang-wasm build. */
    slangRuntime?: string;
}

export class ComputePass {
    readonly program: Program;
    private version: ProgramVersion;
    private kernel: EntryPointKernel;
    private pipeline: GPUComputePipeline | null = null;
    private vars: ParameterBlock;
    private root: ShaderVar;
    private readonly entry: string;
    private readonly label: string;

    /** Mirrors ComputePass::create. */
    static create(device: Device, desc: ComputePassDesc): ComputePass {
        return new ComputePass(device, desc);
    }

    private constructor(
        public readonly device: Device,
        desc: ComputePassDesc,
    ) {
        const defines = desc.defines instanceof DefineList ? desc.defines : new DefineList().addAll(desc.defines ?? {});
        const entry = desc.csEntry ?? "main";
        this.program = device.programManager.createProgram({ path: desc.path, modules: desc.modules, typeConformances: desc.typeConformances, entryPoints: [{ name: entry, type: ShaderType.Compute }], slangRuntime: desc.slangRuntime }, defines);
        this.entry = entry;
        this.label = `${desc.path ?? desc.modules?.[0]?.name ?? "ComputePass"}:${entry}`;
        ({ version: this.version, kernel: this.kernel, vars: this.vars, root: this.root, pipeline: this.pipeline } = this.build());
    }

    /** Builds the kernel and bindings from the program's live version (pipeline is created lazily on execute after storage format retargeting). */
    private build() {
        const version = this.program.getActiveVersion();
        const kernel = version.getKernel(this.entry);
        checkBindingLimits(this.label, kernel.bindings, this.device.limits);
        checkBindGroupLimit(this.label, kernel.bindings, this.device.limits);
        const vars = new ParameterBlock(this.device, version.reflection, kernel.bindings);
        return { version, kernel, vars, root: makeRootVar(vars), pipeline: null as GPUComputePipeline | null };
    }

    /** Creates or fetches a cached GPUComputePipeline for the current kernel and bind group layouts. */
    private ensurePipeline(): GPUComputePipeline {
        if (this.pipeline) return this.pipeline;
        const gpu = this.device.gpuDevice;
        const cacheKey = `${this.kernel.name}\0${this.kernel.wgsl}`;
        this.pipeline = this.device.programManager.getOrCreateComputePipeline(cacheKey, () => {
            const groupIndices = this.vars.getGroupIndices();
            const maxGroup = groupIndices.length ? Math.max(...groupIndices) : -1;
            const layouts: GPUBindGroupLayout[] = [];
            for (let g = 0; g <= maxGroup; g++) {
                layouts.push(this.vars.getBindGroupLayout(g) ?? gpu.createBindGroupLayout({ entries: [] }));
            }
            // Labels name the shader in WebGPU validation errors (e.g. a binding count over the adapter's limit).
            return gpu.createComputePipeline({
                label: this.label,
                layout: gpu.createPipelineLayout({ label: this.label, bindGroupLayouts: layouts }),
                compute: { module: this.kernel.module, entryPoint: this.kernel.name },
            });
        });
        return this.pipeline;
    }

    /** Rebuilds after a shader reload; bindings are set per frame, so callers
     *  that fetch the root var before executing pick the new kernel up. */
    private refresh(): void {
        if (this.program.getActiveVersion() === this.version) return;
        ({ version: this.version, kernel: this.kernel, vars: this.vars, root: this.root, pipeline: this.pipeline } = this.build());
    }

    /** Storage textures take their bound textures' formats (native UAV semantics): patch the WGSL declarations and invalidate the pipeline. */
    private retargetStorageFormats(): void {
        const changed = this.vars.retargetStorageFormats();
        if (!changed) return;
        let wgsl = this.kernel.wgsl;
        for (const [name, format] of changed) {
            wgsl = wgsl.replace(new RegExp(`(var\\s+${name}\\s*:\\s*texture_storage_\\w+<\\s*)\\w+`), `$1${format}`);
        }
        const gpu = this.device.gpuDevice;
        const module = gpu.createShaderModule({ code: wgsl, label: `${this.kernel.name} (storage formats retargeted)` });
        this.kernel = { ...this.kernel, wgsl, module };
        this.pipeline = null;
    }

    /** Mirrors ComputePass::getRootVar. */
    getRootVar(): ShaderVar {
        this.refresh();
        return this.root;
    }

    getParameterBlock(): ParameterBlock {
        this.refresh();
        return this.vars;
    }

    /** Mirrors getProgram()->getReflector(). */
    getReflector(): ProgramReflection {
        this.refresh();
        return this.version.reflection;
    }

    getThreadGroupSize(): [number, number, number] {
        return this.version.reflection.getEntryPoint(this.kernel.name).threadGroupSize;
    }

    /** Mirrors ComputePass::execute(ctx, nThreads): total threads, ceil-divided by group size. */
    execute(ctx: ComputeContext, threadsX: number, threadsY = 1, threadsZ = 1): void {
        this.refresh();
        this.retargetStorageFormats();
        const [gx, gy, gz] = this.getThreadGroupSize();
        const groups: [number, number, number] = [Math.ceil(threadsX / gx), Math.ceil(threadsY / gy), Math.ceil(threadsZ / gz)];
        const bindGroups = this.vars.getGroupIndices().map((g) => ({ index: g, group: this.vars.getBindGroup(g) }));
        const tw = ctx.device.profilerHook?.passTimestampWrites();
        const pipeline = this.ensurePipeline();
        const pass = ctx.getEncoder().beginComputePass(tw ? { timestampWrites: tw } : undefined);
        pass.setPipeline(pipeline);
        for (const { index, group } of bindGroups) pass.setBindGroup(index, group);
        pass.dispatchWorkgroups(...groups);
        pass.end();
    }
}

/** Throws a readable error when a kernel binds more resources per stage than the GPU allows (WebGPU only reports it later, unlabeled). */
function checkBindingLimits(label: string, bindings: readonly WgslBinding[], limits: GPUSupportedLimits): void {
    const count = (pred: (e: GPUBindGroupLayoutEntry) => boolean) => bindings.filter((b) => pred(b.layoutEntry)).length;
    const checks: [string, number, keyof GPUSupportedLimits][] = [
        ["storage buffers", count((e) => e.buffer?.type === "storage" || e.buffer?.type === "read-only-storage"), "maxStorageBuffersPerShaderStage"],
        ["storage textures", count((e) => !!e.storageTexture), "maxStorageTexturesPerShaderStage"],
        ["sampled textures", count((e) => !!e.texture), "maxSampledTexturesPerShaderStage"],
        ["samplers", count((e) => !!e.sampler), "maxSamplersPerShaderStage"],
        ["uniform buffers", count((e) => e.buffer?.type === "uniform" || (!!e.buffer && e.buffer.type === undefined)), "maxUniformBuffersPerShaderStage"],
    ];
    for (const [what, n, limit] of checks) {
        const max = limits[limit] as number;
        if (n > max) throw new RuntimeError(`${label} binds ${n} ${what}, but this GPU allows ${max} per shader stage (${limit}).`);
    }
}

/** Throws a readable error when a kernel uses more bind groups than the GPU allows (WebGPU reports it only as an invalid pipeline layout). */
function checkBindGroupLimit(label: string, bindings: readonly WgslBinding[], limits: GPUSupportedLimits): void {
    const groups = new Map<number, string[]>();
    for (const b of bindings) groups.set(b.group, [...(groups.get(b.group) ?? []), b.name]);
    const count = groups.size ? Math.max(...groups.keys()) + 1 : 0;
    if (count <= limits.maxBindGroups) return;
    const desc = [...groups.entries()]
        .sort((a, b) => a[0] - b[0])
        .map(([g, names]) => `group ${g}: ${names.length} bindings (${names.slice(0, 4).join(", ")}${names.length > 4 ? ", ..." : ""})`)
        .join("; ");
    throw new RuntimeError(`${label} uses ${count} bind groups, but this GPU allows ${limits.maxBindGroups} (maxBindGroups). ${desc}`);
}
