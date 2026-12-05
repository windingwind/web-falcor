/**
 * HiZBuild: hierarchical min/max depth pyramid (Hi-Z) for screen-space tracing (reflections, GI, contact shadows,
 * occlusion tests).
 *
 * Output `hiz` is an RG32Float texture with a mip chain: r = minimum, g = maximum of the input depth over each texel's
 * footprint. Mip 0 copies the selected channel of `depth`; each further mip halves the size (floor, at least 1) and
 * reduces the previous one in a separate dispatch (one bind per mip, so it stays within WebGPU's storage-texture
 * limits). For odd sizes the last texel of a row/column also covers the left-over source texel, so the min/max bounds
 * are conservative at every size. With standard depth (near = 0) the r channel is the nearest depth (classic Hi-Z),
 * with reversed depth it is the g channel.
 *
 * Input  : depth (any float texture: GBufferRaster/VBufferRaster depth, GBufferRT depth, linearZ, ...).
 * Params : channel (input channel, default 0), mipCount (0 = full chain down to 1x1).
 */

import {
    ComputePass,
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
import { PropertyReader } from "./PropertyReader.js";

const kPassName = "HiZBuild";
/** Input channel: a texel has at most four channels. */
const kChannelMax = 3;
/** Mip count limit (0 = full chain); a 2^31 texture has 32 levels. */
const kMipCountMax = 32;
const kShaderFile = "RenderPasses/Utils/HiZBuild.cs.slang";

/** Mip count of a full chain for a w x h base level. */
export function hiZMipCount(w: number, h: number): number {
    return Math.floor(Math.log2(Math.max(w, h, 1))) + 1;
}

export class HiZBuild extends RenderPass {
    private p = { channel: 0, mipCount: 0 };
    private copyPass: ComputePass | null = null;
    private reducePass: ComputePass | null = null;

    constructor(device: Device, props: Properties) {
        super(device);
        this.apply(props);
    }

    override setProperties(props: Properties): void {
        // The mip count shapes the reflected output, so a change recompiles the graph.
        if (this.apply(props)) this.requestRecompile();
    }

    /** Validates every property, then assigns; returns whether the mip count changed. */
    private apply(props: Properties): boolean {
        const reader = new PropertyReader(kPassName, props);
        const channel = reader.integer("channel", this.p.channel, 0, kChannelMax);
        const mipCount = reader.integer("mipCount", this.p.mipCount, 0, kMipCountMax);
        reader.rejectUnknown();
        const mipsChanged = mipCount !== this.p.mipCount;
        this.p = { channel, mipCount };
        return mipsChanged;
    }

    override getProperties(): Properties {
        return new Properties({ ...this.p });
    }

    override renderUI(_ui: UIWidgets): void {}

    override reflect(compileData: CompileData): RenderPassReflection {
        const r = new RenderPassReflection();
        const [w, h] = compileData.defaultTexDims;
        const full = hiZMipCount(w, h);
        const mips = this.p.mipCount > 0 ? Math.min(this.p.mipCount, full) : full;
        r.addInput("depth", "Depth (selected channel)").bindFlags(ResourceBindFlags.ShaderResource);
        r.addOutput("hiz", "Min (r) / max (g) depth pyramid").texture2D(w, h, 1, mips).format(ResourceFormat.RG32Float)
            .bindFlags(ResourceBindFlags.UnorderedAccess | ResourceBindFlags.ShaderResource);
        return r;
    }

    override execute(ctx: RenderContext, rd: RenderData): void {
        const depth = rd.getTexture("depth"), hiz = rd.getTexture("hiz");
        if (!depth || !hiz) return;
        this.copyPass ??= ComputePass.create(this.device, { path: kShaderFile, csEntry: "copyMip0" });
        this.reducePass ??= ComputePass.create(this.device, { path: kShaderFile, csEntry: "reduce" });
        const W = hiz.width, H = hiz.height;
        {
            const root = this.copyPass.getRootVar();
            root["CB"]!["gDstDim"] = [W, H];
            root["CB"]!["gSrcDim"] = [W, H];
            root["CB"]!["gChannel"] = this.p.channel;
            root["gDepth"] = depth;
            root["gDstMip"] = hiz.getUAV(0);
            this.copyPass.execute(ctx, W, H);
        }
        const root = this.reducePass.getRootVar();
        for (let mip = 1; mip < hiz.mipCount; mip++) {
            const sw = Math.max(1, W >> (mip - 1)), sh = Math.max(1, H >> (mip - 1));
            const dw = Math.max(1, W >> mip), dh = Math.max(1, H >> mip);
            root["CB"]!["gDstDim"] = [dw, dh];
            root["CB"]!["gSrcDim"] = [sw, sh];
            root["CB"]!["gChannel"] = this.p.channel;
            root["gSrcMip"] = hiz.getSRV(mip - 1, 1);
            root["gDstMip"] = hiz.getUAV(mip);
            this.reducePass.execute(ctx, dw, dh);
        }
    }
}

registerRenderPass("HiZBuild", (device, props) => new HiZBuild(device, props), {
    desc: "Hierarchical min/max depth pyramid (one dispatch per mip)",
});
