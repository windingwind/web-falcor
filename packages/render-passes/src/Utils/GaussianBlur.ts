/**
 * Gaussian blur pass mirroring Source/RenderPasses/Utils/GaussianBlur:
 * separable two-pass fullscreen blur whose output inherits the connected
 * source's format and dimensions (via CompileData::connectedResources).
 * Weights replicate the native float math exactly (Math.fround discipline).
 */

import {
    Buffer,
    Fbo,
    FullScreenPass,
    MemoryType,
    Properties,
    RenderData,
    RenderPass,
    RenderPassReflection,
    ResourceBindFlags,
    ResourceType,
    RuntimeError,
    Texture,
    TextureAddressingMode,
    TextureFilteringMode,
    registerRenderPass,
    type CompileData,
    type Device,
    type RenderContext,
    type Sampler,
    type UIWidgets,
} from "@web-falcor/falcor";
import { PropertyReader } from "./PropertyReader.js";

const kShaderFile = "RenderPasses/Utils/GaussianBlur/GaussianBlur.ps.slang";
const f = Math.fround;
const kPassName = "GaussianBlur";
/** Kernel width in taps (the UI slider offers 1..15; the weights are a plain buffer, so wider kernels are valid). */
const kKernelWidthMax = 255;
/** Sigma in texels (the UI slider starts at 0.001: the weights divide by sigma^2). */
const kSigmaMin = 0.001;
const kSigmaMax = 1000;

export class GaussianBlur extends RenderPass {
    private mKernelWidth = 5;
    private mSigma = 2;
    private ready = false;
    private horizontal: FullScreenPass | null = null;
    private vertical: FullScreenPass | null = null;
    private weights: Buffer | null = null;
    private sampler: Sampler;
    private tmp: Texture | null = null;
    private fbo = new Fbo();
    private tmpFbo = new Fbo();

    constructor(device: Device, props: Properties) {
        super(device);
        this.setProperties(props);
        this.sampler = device.createSampler({
            minFilter: TextureFilteringMode.Linear,
            magFilter: TextureFilteringMode.Linear,
            mipFilter: TextureFilteringMode.Point,
            addressModeU: TextureAddressingMode.Clamp,
            addressModeV: TextureAddressingMode.Clamp,
            addressModeW: TextureAddressingMode.Clamp,
        });
    }

    /** Python properties (GaussianBlur::setKernelWidth/setSigma; native recompiles the graph, here the kernel rebuilds). */
    get kernelWidth(): number {
        return this.mKernelWidth;
    }
    set kernelWidth(kernelWidth: number) {
        this.mKernelWidth = Math.round(kernelWidth) | 1; // odd width
        if (this.horizontal) this.createPrograms();
    }
    get sigma(): number {
        return this.mSigma;
    }
    set sigma(sigma: number) {
        this.mSigma = sigma;
        if (this.horizontal) this.createPrograms();
    }

    override setProperties(props: Properties): void {
        const reader = new PropertyReader(kPassName, props);
        // The v1 agent card advertises an int, and `bind_parameters` may supply a float (e.g. 1.4, 98.6). The Python
        // setter above rounds with Math.round, so a fraction is rounded the same way here; any input that rounds into
        // [1, kKernelWidthMax] is accepted (kKernelWidthMax + 0.49 is the largest such input). Even widths stay valid, as on
        // main's constructor. The stored value is the rounded integer, so getProperties round-trips.
        const kernelWidth = Math.round(reader.number("kernelWidth", this.mKernelWidth, 0.5, kKernelWidthMax + 0.49));
        const sigma = reader.number("sigma", this.mSigma, kSigmaMin, kSigmaMax);
        reader.rejectUnknown();
        const changed = kernelWidth !== this.mKernelWidth || sigma !== this.mSigma;
        this.mKernelWidth = kernelWidth;
        this.mSigma = sigma;
        if (changed && this.horizontal) this.createPrograms();
    }

    override getProperties(): Properties {
        return new Properties({ kernelWidth: this.mKernelWidth, sigma: this.mSigma });
    }

    override reflect(compileData: CompileData): RenderPassReflection {
        const r = new RenderPassReflection();
        this.ready = false;
        const edge = compileData.connectedResources?.getField("src");
        if (edge) {
            const shape = (field: ReturnType<RenderPassReflection["addInput"]>) =>
                field.format(edge.format_).resourceType(edge.type_, edge.width, edge.height, edge.depth, edge.sampleCount, edge.mipCount, edge.arraySize);
            shape(r.addInput("src", "input image to be blurred"));
            shape(r.addOutput("dst", "output blurred image"));
            this.ready = true;
        } else {
            r.addInput("src", "input image to be blurred");
            r.addOutput("dst", "output blurred image");
        }
        return r;
    }

    override compile(_ctx: RenderContext, _compileData: CompileData): void {
        if (!this.ready) throw new RuntimeError("GaussianBlur: Missing incoming reflection information");
        this.createPrograms();
    }

    private createPrograms(): void {
        const defines: Record<string, string | number> = { _KERNEL_WIDTH: this.mKernelWidth };
        this.horizontal = FullScreenPass.create(this.device, { path: kShaderFile, defines: { ...defines, _HORIZONTAL_BLUR: 1 } });
        this.vertical = FullScreenPass.create(this.device, { path: kShaderFile, defines: { ...defines, _VERTICAL_BLUR: 1 } });
        this.updateKernel();
    }

    /** Mirrors GaussianBlur::renderUI (setKernelWidth/setSigma rebuild the kernels; native recompiles the graph). */
    override renderUI(ui: UIWidgets): void {
        ui.slider("Kernel Width", this.mKernelWidth, 1, 15, 2, (v) => (this.kernelWidth = v));
        ui.slider("Sigma", this.mSigma, 0.001, this.mKernelWidth / 2, 0.001, (v) => (this.sigma = v));
    }

    /** Mirrors GaussianBlur::updateKernel + getCoefficient with C float semantics. */
    private updateKernel(): void {
        const center = Math.floor(this.mKernelWidth / 2);
        const coeff = (x: number): number => {
            const sigmaSquared = f(this.mSigma * this.mSigma);
            const p = f(-f(x * x) / f(2 * sigmaSquared));
            const e = f(Math.exp(p));
            const a = f(f(2 * f(Math.PI)) * sigmaSquared);
            return f(e / a);
        };
        const weights = new Array<number>(center + 1);
        let sum = 0;
        for (let i = 0; i <= center; i++) {
            weights[i] = coeff(i);
            sum = f(sum + (i === 0 ? weights[i]! : f(2 * weights[i]!)));
        }
        const data = new Float32Array(this.mKernelWidth);
        for (let i = 0; i <= center; i++) {
            const w = f(weights[i]! / sum);
            data[center + i] = w;
            data[center - i] = w;
        }
        this.weights = new Buffer(this.device, {
            size: this.mKernelWidth * 4,
            structSize: 4,
            bindFlags: ResourceBindFlags.ShaderResource,
            memoryType: MemoryType.DeviceLocal,
            name: "GaussianBlur::weights",
        });
        this.weights.setBlob(new Uint8Array(data.buffer));
    }

    override execute(ctx: RenderContext, renderData: RenderData): void {
        const src = renderData.getTexture("src")!;
        const dst = renderData.getTexture("dst")!;
        if (!this.horizontal || !this.vertical) throw new RuntimeError("GaussianBlur: compile() has not run");

        if (!this.tmp || this.tmp.width !== src.width || this.tmp.height !== src.height || this.tmp.format !== src.format) {
            this.tmp = new Texture(this.device, {
                type: ResourceType.Texture2D,
                width: src.width,
                height: src.height,
                format: src.format,
                bindFlags: ResourceBindFlags.RenderTarget | ResourceBindFlags.ShaderResource,
                name: "GaussianBlur::tmp",
            });
        }

        this.tmpFbo.attachColorTarget(this.tmp, 0);
        {
            const root = this.horizontal.getRootVar();
            root["gSampler"] = this.sampler;
            root["gSrcTex"] = src;
            root["weights"] = this.weights!;
            this.horizontal.execute(ctx, this.tmpFbo);
        }

        this.fbo.attachColorTarget(dst, 0);
        {
            const root = this.vertical.getRootVar();
            root["gSampler"] = this.sampler;
            root["gSrcTex"] = this.tmp;
            root["weights"] = this.weights!;
            this.vertical.execute(ctx, this.fbo);
        }
    }
}

registerRenderPass("GaussianBlur", (device, props) => new GaussianBlur(device, props));
