/// <reference types="vite/client" />
/** Bloom: port of the RPI torch pass (rpi/rpi/passes.py). Scaffolded by `web-falcor new Bloom`, then edited. */
import { ComputePass, Properties, RenderData, RenderPass, RenderPassReflection, ResourceBindFlags, ResourceFormat, ResourceType, Texture,
    registerRenderPass, type CompileData, type Device, type RenderContext } from "@web-falcor/falcor";
import shaderSource from "./Bloom.cs.slang?raw";

export class Bloom extends RenderPass {
    private p = { threshold: 0.8, intensity: 0.5, radius: 10 };
    private passes: ComputePass[] = [];
    private tex: Texture[] = [];
    constructor(device: Device, props: Properties) {
        super(device);
        for (const k of Object.keys(this.p) as (keyof typeof this.p)[]) this.p[k] = props.get(k, this.p[k]);
    }
    override getProperties(): Properties { return new Properties({ ...this.p }); }
    override reflect(cd: CompileData): RenderPassReflection {
        const r = new RenderPassReflection();
        const [w, h] = cd.defaultTexDims;
        r.addInput("src", "colour (linear)").bindFlags(ResourceBindFlags.ShaderResource);
        r.addOutput("dst", "colour + bloom").texture2D(w, h).format(ResourceFormat.RGBA32Float)
            .bindFlags(ResourceBindFlags.UnorderedAccess | ResourceBindFlags.ShaderResource);
        return r;
    }
    private pass(i: number): ComputePass {
        // one ComputePass per dispatch: each keeps its own constant buffer, so all 8 dispatches can share one encoder
        return (this.passes[i] ??= ComputePass.create(this.device, { modules: [{ sources: [{ string: shaderSource, path: "Plugins/Bloom/Bloom.cs.slang" }] }] }));
    }
    override execute(ctx: RenderContext, rd: RenderData): void {
        const src = rd.getTexture("src"), dst = rd.getTexture("dst");
        if (!src || !dst) return;
        const sw = Math.floor(dst.width / 4), sh = Math.floor(dst.height / 4);
        if (!this.tex.length || this.tex[0]!.width !== sw || this.tex[0]!.height !== sh) {
            this.tex = [0, 1, 2, 3, 4, 5].map((i) => new Texture(this.device, { type: ResourceType.Texture2D, width: sw, height: sh, format: ResourceFormat.RGBA32Float,
                bindFlags: ResourceBindFlags.UnorderedAccess | ResourceBindFlags.ShaderResource, name: `Bloom::t${i}` } as never));
        }
        const [small, tmp, b0, b1, b2, dummy] = this.tex as [Texture, Texture, Texture, Texture, Texture, Texture];
        const r = this.p.radius * (dst.width / 512) / 4;
        let k = 0;
        const run = (mode: number, inA: Texture, out: Texture, sigma: number, w: number, h: number) => {
            const pass = this.pass(k++);
            const root = pass.getRootVar();
            root["CB"]["frameDim"] = [dst.width, dst.height];
            root["CB"]["smallDim"] = [sw, sh];
            root["CB"]["mode"] = mode;
            root["CB"]["threshold"] = this.p.threshold;
            root["CB"]["intensity"] = this.p.intensity;
            root["CB"]["sigma"] = sigma;
            // a texture may not be sampled and written in one dispatch: unused slots get a dummy
            const c = mode === 3;
            root["src"] = src; root["inA"] = inA; root["b0"] = c ? b0 : dummy; root["b1"] = c ? b1 : dummy; root["b2"] = c ? b2 : dummy; root["outT"] = out;
            pass.execute(ctx, w, h);
        };
        run(0, dummy, small, 0, sw, sh);
        [[r * 0.25, b0], [r * 0.5, b1], [r, b2]].forEach(([s, out]) => {
            run(1, small, tmp, s as number, sw, sh);
            run(2, tmp, out as Texture, s as number, sw, sh);
        });
        run(3, small, dst, 0, dst.width, dst.height);
    }
}
registerRenderPass("Bloom", (d, p) => new Bloom(d, p), { desc: "RPI bloom (pyramid-free 3-sigma Gaussian bloom)" });
