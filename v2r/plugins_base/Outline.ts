/// <reference types="vite/client" />
/** Outline: port of the RPI torch pass (rpi/rpi/passes.py). Scaffolded by `web-falcor new Outline`, then edited. */
import { ComputePass, Properties, RenderData, RenderPass, RenderPassReflection, ResourceBindFlags, ResourceFormat, registerRenderPass,
    type CompileData, type Device, type RenderContext } from "@web-falcor/falcor";
import shaderSource from "./Outline.cs.slang?raw";

export class Outline extends RenderPass {
    private p = { threshold: 0.15, thickness: 1, opacity: 1.0, color: 0.05 };
    private pass: ComputePass | null = null;
    constructor(device: Device, props: Properties) {
        super(device);
        for (const k of Object.keys(this.p) as (keyof typeof this.p)[]) this.p[k] = props.get(k, this.p[k]);
    }
    override getProperties(): Properties { return new Properties({ ...this.p }); }
    override reflect(cd: CompileData): RenderPassReflection {
        const r = new RenderPassReflection();
        const [w, h] = cd.defaultTexDims;
        r.addInput("src", "colour").bindFlags(ResourceBindFlags.ShaderResource);
        r.addInput("depth", "normalised depth (r), far = 1").bindFlags(ResourceBindFlags.ShaderResource);
        r.addInput("normal", "normal (rgb)").bindFlags(ResourceBindFlags.ShaderResource);
        r.addOutput("dst", "outlined colour").texture2D(w, h).format(ResourceFormat.RGBA32Float)
            .bindFlags(ResourceBindFlags.UnorderedAccess | ResourceBindFlags.ShaderResource);
        return r;
    }
    override execute(ctx: RenderContext, rd: RenderData): void {
        const src = rd.getTexture("src"), d = rd.getTexture("depth"), n = rd.getTexture("normal"), dst = rd.getTexture("dst");
        if (!src || !d || !n || !dst) return;
        this.pass ??= ComputePass.create(this.device, { modules: [{ sources: [{ string: shaderSource, path: "Plugins/Outline/Outline.cs.slang" }] }] });
        const scale = dst.width / 512;
        const k = 2 * Math.max(1, Math.round(this.p.thickness * scale)) - 1;
        const root = this.pass.getRootVar();
        root["CB"]["frameDim"] = [dst.width, dst.height];
        root["CB"]["threshold"] = this.p.threshold;
        root["CB"]["halfK"] = (k - 1) >> 1;
        root["CB"]["opacity"] = this.p.opacity;
        root["CB"]["color"] = this.p.color;
        root["CB"]["scale"] = scale;
        root["src"] = src; root["depth"] = d; root["normal"] = n; root["dst"] = dst;
        this.pass.execute(ctx, dst.width, dst.height);
    }
}
registerRenderPass("RPIOutline", (d, p) => new Outline(d, p), { desc: "RPI outline (depth/normal edges)" });
