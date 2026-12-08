/**
 * Lut: 3D-LUT colour grading look — supports both built-in 17^3 looks (`name`) and external/inline
 * Adobe/Iridas `.cube` 3D LUT files (`cubeFile` / `cubeData`, matching Blender/OCIO & UE colour-grading LUTs; A428 / N2).
 *
 * Inputs:  src (colour).
 * Outputs: dst (RGBA32Float graded colour).
 */
import {
    AssetResolver,
    Buffer,
    ComputePass,
    MemoryType,
    Properties,
    RenderData,
    RenderPass,
    RenderPassReflection,
    ResourceBindFlags,
    ResourceFormat,
    RuntimeError,
    registerRenderPass,
    type CompileData,
    type Device,
    type RenderContext,
} from "@web-falcor/falcor";
import { PropertyReader } from "../Utils/PropertyReader.js";
import { parseCubeLut, type ParsedCubeLut } from "./CubeLut.js";

const kPassName = "Lut";
const kShaderPath = "RenderPasses/Stylize/Lut.cs.slang";

export const kLutLookNames = [
    "teal_orange",
    "bleach_bypass",
    "sepia",
    "cross_process",
    "mono",
    "warm",
    "cool",
    "cinematic",
    "golden",
    "neutral",
] as const;

export type LutLookName = (typeof kLutLookNames)[number];

interface LutParams {
    readonly name: LutLookName;
    readonly strength: number;
    readonly cubeFile: string;
    readonly cubeData: string;
}

const kDefaults: LutParams = {
    name: "teal_orange",
    strength: 1.0,
    cubeFile: "",
    cubeData: "",
};

function parseLookName(value: unknown): LutLookName {
    if (typeof value === "string" && (kLutLookNames as readonly string[]).includes(value)) {
        return value as LutLookName;
    }
    throw new Error(`expected one of ${kLutLookNames.join(", ")}, got ${JSON.stringify(value)}`);
}

function parseCubeString(value: unknown): string {
    if (typeof value !== "string") throw new Error(`expected a string, got ${JSON.stringify(value)}`);
    return value;
}

export class Lut extends RenderPass {
    private mParams: LutParams = { ...kDefaults };
    private mParsedCube: ParsedCubeLut | null = null;
    private mCubeBuffer: Buffer | null = null;
    private mCubeBufferDirty = false;
    private mDummyBuffer: Buffer | null = null;
    private mPass: ComputePass | null = null;
    private mReady = false;
    /** Result of the latest `cubeFile` async load; rejects on load/parse error (no silent fallback). */
    reloadPromise: Promise<void> = Promise.resolve();
    private mReloadChain: Promise<void> = Promise.resolve();
    lastReloadError: RuntimeError | null = null;

    constructor(device: Device, properties: Properties) {
        super(device);
        this.setProperties(properties);
        this.mReady = true;
    }

    override setProperties(properties: Properties): void {
        const reader = new PropertyReader(kPassName, properties);
        const cur = this.mParams;
        const next: LutParams = {
            name: reader.structured("name", cur.name, parseLookName),
            strength: reader.number("strength", cur.strength, 0, 1),
            cubeFile: reader.structured("cubeFile", cur.cubeFile, parseCubeString),
            cubeData: reader.structured("cubeData", cur.cubeData, parseCubeString),
        };
        reader.rejectUnknown();
        if (next.cubeFile.length > 0 && next.cubeData.length > 0) {
            throw new Error(`${kPassName}: specify either 'cubeFile' or 'cubeData', not both`);
        }
        // Validate inline .cube text atomically before mutating any state.
        let parsedInline: ParsedCubeLut | null = null;
        if (next.cubeData.length > 0) {
            parsedInline = parseCubeLut(next.cubeData);
        }

        const fileChanged = next.cubeFile !== cur.cubeFile;
        const dataChanged = next.cubeData !== cur.cubeData;
        this.mParams = next;
        if (next.cubeData.length > 0) {
            this.mParsedCube = parsedInline;
            this.mCubeBufferDirty = dataChanged || !this.mCubeBuffer;
            this.lastReloadError = null;
            this.reloadPromise = Promise.resolve();
        } else if (next.cubeFile.length === 0) {
            this.mParsedCube = null;
            this.mCubeBufferDirty = false;
            this.lastReloadError = null;
            this.reloadPromise = Promise.resolve();
        } else if (fileChanged && this.mReady) {
            this.mParsedCube = null;
            this.mCubeBufferDirty = false;
            const path = next.cubeFile;
            const job = this.mReloadChain.then(async () => {
                if (this.mParams.cubeFile !== path) return;
                await this.loadCubeFile(path);
            });
            this.mReloadChain = job.catch(() => {});
            this.reloadPromise = job;
        }
    }

    override getProperties(): Properties {
        return new Properties({
            name: this.mParams.name,
            strength: this.mParams.strength,
            ...(this.mParams.cubeFile.length > 0 ? { cubeFile: this.mParams.cubeFile } : {}),
            ...(this.mParams.cubeData.length > 0 ? { cubeData: this.mParams.cubeData } : {}),
        });
    }

    override async initAsync(): Promise<void> {
        if (this.mParams.cubeFile.length > 0 && !this.mParsedCube) {
            await this.loadCubeFile(this.mParams.cubeFile);
        }
    }

    private async loadCubeFile(filename: string): Promise<void> {
        try {
            const url = (await AssetResolver.getDefaultResolver().resolvePath(filename)) ?? filename;
            const res = await fetch(url);
            if (!res.ok) {
                throw new Error(`HTTP ${res.status} fetching '${url}'`);
            }
            const text = await res.text();
            const parsed = parseCubeLut(text);
            if (this.mParams.cubeFile !== filename) return;
            this.mParsedCube = parsed;
            this.mCubeBufferDirty = true;
            this.lastReloadError = null;
        } catch (err) {
            const wrapped = new RuntimeError(`${kPassName}: failed to load cubeFile '${filename}': ${(err as Error).message}`);
            if (this.mParams.cubeFile === filename) {
                this.mParsedCube = null;
                this.lastReloadError = wrapped;
            }
            throw wrapped;
        }
    }

    override reflect(cd: CompileData): RenderPassReflection {
        const r = new RenderPassReflection();
        const [w, h] = cd.defaultTexDims;
        r.addInput("src", "colour").bindFlags(ResourceBindFlags.ShaderResource);
        r.addOutput("dst", "LUT graded colour")
            .texture2D(w, h)
            .format(ResourceFormat.RGBA32Float)
            .bindFlags(ResourceBindFlags.UnorderedAccess | ResourceBindFlags.ShaderResource);
        return r;
    }

    private ensureCubeBuffers(): Buffer {
        if (this.mParsedCube) {
            const data = this.mParsedCube.data;
            if (!this.mCubeBuffer || this.mCubeBuffer.size !== data.byteLength) {
                this.mCubeBuffer?.destroy();
                this.mCubeBuffer = new Buffer(this.device, {
                    size: data.byteLength,
                    structSize: 16,
                    bindFlags: ResourceBindFlags.ShaderResource,
                    memoryType: MemoryType.DeviceLocal,
                    name: `${kPassName}::cubeLut`,
                });
                this.mCubeBufferDirty = true;
            }
            if (this.mCubeBufferDirty) {
                this.mCubeBuffer.setBlob(data);
                this.mCubeBufferDirty = false;
            }
            return this.mCubeBuffer;
        }
        if (!this.mDummyBuffer) {
            this.mDummyBuffer = new Buffer(this.device, {
                size: 16,
                structSize: 16,
                bindFlags: ResourceBindFlags.ShaderResource,
                memoryType: MemoryType.DeviceLocal,
                name: `${kPassName}::dummyCubeLut`,
            });
            this.mDummyBuffer.setBlob(new Float32Array([0, 0, 0, 1]));
        }
        return this.mDummyBuffer;
    }

    override execute(ctx: RenderContext, rd: RenderData): void {
        if (this.lastReloadError) throw this.lastReloadError;
        if (this.mParams.cubeFile.length > 0 && !this.mParsedCube) {
            throw new RuntimeError(`${kPassName}: cubeFile '${this.mParams.cubeFile}' is not loaded yet (await graph.initAsync() or pass.reloadPromise)`);
        }
        const src = rd.getTexture("src");
        const dst = rd.getTexture("dst");
        if (!src || !dst) return;
        const W = dst.width;
        const H = dst.height;
        this.mPass ??= ComputePass.create(this.device, { path: kShaderPath });
        const root = this.mPass.getRootVar();
        const cb = root["CB"];
        cb["frameDim"] = [W, H];
        cb["dim"] = [W, H];
        cb["scale"] = W / 512;
        cb["mode"] = 0;
        cb["sigma"] = 0;
        cb["R"] = 0;
        cb["nameId"] = kLutLookNames.indexOf(this.mParams.name);
        cb["strength"] = this.mParams.strength;
        if (this.mParsedCube) {
            cb["cubeSize"] = this.mParsedCube.size;
            cb["domainMin"] = [...this.mParsedCube.domainMin];
            cb["domainMax"] = [...this.mParsedCube.domainMax];
        } else {
            cb["cubeSize"] = 0;
            cb["domainMin"] = [0, 0, 0];
            cb["domainMax"] = [1, 1, 1];
        }
        root["t0"] = src;
        root["gCubeLut"] = this.ensureCubeBuffers();
        root["outT"] = dst;
        this.mPass.execute(ctx, W, H);
    }
}

registerRenderPass(kPassName, (d, p) => new Lut(d, p), {
    desc: "3D-LUT colour grading look (built-in 17^3 looks or custom Adobe/Iridas .cube 3D LUT).",
});
