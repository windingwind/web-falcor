/// <reference types="vite/client" />
/** Toon: port of the RPI torch pass (rpi/rpi/passes.py). Scaffolded by `web-falcor new Toon`, then edited. */
import { ComputePass, Properties, RenderData, RenderPass, RenderPassReflection, ResourceBindFlags, ResourceFormat, registerRenderPass,
    type CompileData, type Device, type RenderContext } from "@web-falcor/falcor";
import shaderSource from "./Toon.cs.slang?raw";

export class Toon extends RenderPass {
    private levels = 3;
    private softness = 0.1;
    private pass: ComputePass | null = null;
    constructor(device: Device, props: Properties) {
        super(device);
        this.levels = props.get("levels", 3);
        this.softness = props.get("softness", 0.1);
    }
    override getProperties(): Properties { return new Properties({ levels: this.levels, softness: this.softness }); }
    override reflect(cd: CompileData): RenderPassReflection {
        const r = new RenderPassReflection();
        const [w, h] = cd.defaultTexDims;
        r.addInput("src", "colour").bindFlags(ResourceBindFlags.ShaderResource);
        r.addInput("shading", "white-diffuse shading (r)").bindFlags(ResourceBindFlags.ShaderResource);
        r.addOutput("dst", "toon colour").texture2D(w, h).format(ResourceFormat.RGBA32Float)
            .bindFlags(ResourceBindFlags.UnorderedAccess | ResourceBindFlags.ShaderResource);
        return r;
    }
    override execute(ctx: RenderContext, rd: RenderData): void {
        const src = rd.getTexture("src"), sh = rd.getTexture("shading"), dst = rd.getTexture("dst");
        if (!src || !sh || !dst) return;
        this.pass ??= ComputePass.create(this.device, { modules: [{ sources: [{ string: shaderSource, path: "Plugins/Toon/Toon.cs.slang" }] }] });
        const root = this.pass.getRootVar();
        root["CB"]["frameDim"] = [dst.width, dst.height];
        root["CB"]["levels"] = Math.round(this.levels);
        root["CB"]["softness"] = this.softness;
        root["src"] = src; root["shading"] = sh; root["dst"] = dst;
        this.pass.execute(ctx, dst.width, dst.height);
    }
}
registerRenderPass("Toon", (d, p) => new Toon(d, p), { desc: "RPI toon (soft shading quantisation)" });
