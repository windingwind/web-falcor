/**
 * AutoExposureHistogramPass: histogram auto exposure as a graph node (A188, P0-6), after Filament's and Unreal's
 * metering: a 64-bin log2-luminance histogram, the mean of the pixels between two percentiles (bright windows or black
 * borders do not drag it), the photographic EV100 for that luminance clamped to [minEV, maxEV], and exponential
 * adaptation between frames.
 *
 * Input : color (linear HDR, Rec.709). Pixels with a NaN or infinite channel are not metered; with none left, the
 *         meter reads the bottom of the range, which the EV clamp bounds.
 * Output: exposure (1 x 1 RGBA32Float) = (linear exposure 1 / (1.2 * 2^EV100), adapted EV100, metered luminance,
 *         target EV100). Connect it to ToneMapper.exposure (ToneMapper autoExposure = true).
 * Params: minLogLum / maxLogLum (histogram range in log2 luminance, -12 / 16: it spans the scene luminances that
 *         the default EV100 clamp can expose, with four stops of margin, so physically scaled scenes do not pile up in
 *         the end bins), lowPercentile / highPercentile (0.10 / 0.95),
 *         minEV / maxEV (EV100 clamp, -4 / 12), speedUp / speedDown (adaptation rate per frame towards a brighter /
 *         darker target: EV' = target + (EV - target) * exp(-speed); 0 holds, 100 is instant; 0.05 / 0.0167, Unreal's 3/s
 *         and 1/s at 60 frames per second).
 * The first frame, and the first after a resize or a property change, take the target without adaptation.
 * Deterministic: exact integer histogram counts and a fixed-order resolve.
 */

import {
    Buffer,
    ComputePass,
    MemoryType,
    Properties,
    RenderData,
    RenderPass,
    RenderPassReflection,
    ResourceBindFlags,
    ResourceFormat,
    registerRenderPass,
    type CompileData,
    type Device,
    type RenderContext,
    type UIWidgets,
} from "@web-falcor/falcor";
import { PropertyReader } from "../Utils/PropertyReader.js";

const kPassName = "AutoExposureHistogramPass";
const kShaderFile = "RenderPasses/AutoExposure/AutoExposureHistogram.cs.slang";
const kBinCount = 64;
const kLogLumLimit = 64;
const kEVLimit = 64;
const kSpeedMax = 100;

interface HistogramSettings {
    minLogLum: number;
    maxLogLum: number;
    lowPercentile: number;
    highPercentile: number;
    minEV: number;
    maxEV: number;
    speedUp: number;
    speedDown: number;
}

const kDefaults: HistogramSettings = {
    minLogLum: -12,
    maxLogLum: 16,
    lowPercentile: 0.1,
    highPercentile: 0.95,
    minEV: -4,
    maxEV: 12,
    speedUp: 0.05,
    speedDown: 1 / 60,
};

export class AutoExposureHistogramPass extends RenderPass {
    private mSettings: HistogramSettings = { ...kDefaults };
    private mClear: ComputePass | null = null;
    private mBuild: ComputePass | null = null;
    private mResolve: ComputePass | null = null;
    private mHistogram: Buffer | null = null;
    private mState: Buffer | null = null;
    /** Take the target exposure without adaptation on the next frame. */
    private mReset = true;
    private mFrameDim: [number, number] = [0, 0];

    constructor(device: Device, props: Properties) {
        super(device);
        this.setProperties(props);
    }

    override setProperties(props: Properties): void {
        const reader = new PropertyReader(kPassName, props);
        const s = this.mSettings;
        const next: HistogramSettings = {
            minLogLum: reader.number("minLogLum", s.minLogLum, -kLogLumLimit, kLogLumLimit),
            maxLogLum: reader.number("maxLogLum", s.maxLogLum, -kLogLumLimit, kLogLumLimit),
            lowPercentile: reader.number("lowPercentile", s.lowPercentile, 0, 1),
            highPercentile: reader.number("highPercentile", s.highPercentile, 0, 1),
            minEV: reader.number("minEV", s.minEV, -kEVLimit, kEVLimit),
            maxEV: reader.number("maxEV", s.maxEV, -kEVLimit, kEVLimit),
            speedUp: reader.number("speedUp", s.speedUp, 0, kSpeedMax),
            speedDown: reader.number("speedDown", s.speedDown, 0, kSpeedMax),
        };
        reader.rejectUnknown();
        if (!(next.minLogLum < next.maxLogLum)) throw new Error(`${kPassName}: minLogLum (${next.minLogLum}) must be below maxLogLum (${next.maxLogLum})`);
        if (!(next.lowPercentile < next.highPercentile)) throw new Error(`${kPassName}: lowPercentile (${next.lowPercentile}) must be below highPercentile (${next.highPercentile})`);
        if (!(next.minEV <= next.maxEV)) throw new Error(`${kPassName}: minEV (${next.minEV}) must not exceed maxEV (${next.maxEV})`);
        this.mSettings = next;
        this.mReset = true;
    }

    override getProperties(): Properties {
        return new Properties({ ...this.mSettings });
    }

    override renderUI(ui: UIWidgets): void {
        const s = this.mSettings;
        const set = (name: keyof HistogramSettings) => (v: number) => this.setProperties(new Properties({ [name]: v }));
        ui.slider("Min log2 luminance", s.minLogLum, -kLogLumLimit, s.maxLogLum - 0.1, 0.1, set("minLogLum"));
        ui.slider("Max log2 luminance", s.maxLogLum, s.minLogLum + 0.1, kLogLumLimit, 0.1, set("maxLogLum"));
        ui.slider("Low percentile", s.lowPercentile, 0, s.highPercentile - 0.01, 0.01, set("lowPercentile"));
        ui.slider("High percentile", s.highPercentile, s.lowPercentile + 0.01, 1, 0.01, set("highPercentile"));
        ui.slider("Min EV100", s.minEV, -kEVLimit, s.maxEV, 0.1, set("minEV"));
        ui.slider("Max EV100", s.maxEV, s.minEV, kEVLimit, 0.1, set("maxEV"));
        ui.slider("Speed up (per frame)", s.speedUp, 0, 1, 0.001, set("speedUp"));
        ui.slider("Speed down (per frame)", s.speedDown, 0, 1, 0.001, set("speedDown"));
    }

    override reflect(_compileData: CompileData): RenderPassReflection {
        const r = new RenderPassReflection();
        r.addInput("color", "Linear HDR colour (Rec.709)").bindFlags(ResourceBindFlags.ShaderResource);
        r.addOutput("exposure", "1x1: linear exposure, adapted EV100, metered luminance, target EV100")
            .texture2D(1, 1)
            .format(ResourceFormat.RGBA32Float)
            .bindFlags(ResourceBindFlags.UnorderedAccess | ResourceBindFlags.ShaderResource);
        return r;
    }

    private createBuffer(elements: number, structSize: number, name: string): Buffer {
        return new Buffer(this.device, {
            size: elements * structSize,
            structSize,
            bindFlags: ResourceBindFlags.ShaderResource | ResourceBindFlags.UnorderedAccess,
            memoryType: MemoryType.DeviceLocal,
            name,
        });
    }

    override execute(ctx: RenderContext, renderData: RenderData): void {
        const color = renderData.getTexture("color")!;
        const exposure = renderData.getTexture("exposure")!;
        if (color.width !== this.mFrameDim[0] || color.height !== this.mFrameDim[1]) {
            this.mFrameDim = [color.width, color.height];
            this.mReset = true;
        }
        this.mHistogram ??= this.createBuffer(kBinCount, 4, `${kPassName}::histogram`);
        this.mState ??= this.createBuffer(1, 16, `${kPassName}::state`);
        if (!this.mClear) {
            this.mClear = ComputePass.create(this.device, { path: kShaderFile, csEntry: "clearMain" });
            this.mBuild = ComputePass.create(this.device, { path: kShaderFile, csEntry: "buildMain" });
            this.mResolve = ComputePass.create(this.device, { path: kShaderFile, csEntry: "resolveMain" });
        }
        const s = this.mSettings;
        const kernels = [this.mClear, this.mBuild!, this.mResolve!];
        for (const kernel of kernels) {
            const root = kernel.getRootVar();
            const cb = root["CB"]!;
            cb["gFrameDim"] = [color.width, color.height];
            cb["gMinLogLum"] = s.minLogLum;
            cb["gLogLumRange"] = s.maxLogLum - s.minLogLum;
            cb["gLowPercentile"] = s.lowPercentile;
            cb["gHighPercentile"] = s.highPercentile;
            cb["gMinEV"] = s.minEV;
            cb["gMaxEV"] = s.maxEV;
            cb["gSpeedUp"] = s.speedUp;
            cb["gSpeedDown"] = s.speedDown;
            cb["gReset"] = this.mReset ? 1 : 0;
            root["gColor"] = color;
            root["gHistogram"] = this.mHistogram;
            root["gState"] = this.mState;
            root["gExposure"] = exposure;
        }
        this.mClear.execute(ctx, kBinCount);
        this.mBuild!.execute(ctx, color.width, color.height);
        this.mResolve!.execute(ctx, 1);
        this.mReset = false;
    }
}

registerRenderPass("AutoExposureHistogramPass", (device, props) => new AutoExposureHistogramPass(device, props), {
    desc: "Histogram auto exposure: percentile-clipped log-luminance mean, EV100 clamp, temporal adaptation; feeds ToneMapper.exposure",
});
