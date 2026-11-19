/// <reference types="vite/client" />
/** RPITrails: port of the RPI temporal pass `trails` (state: previous output). Note: reproject "mv" without a connected mv
 *  input falls back to zero motion = screen (RPI get_mv semantics). */
import { registerRenderPass, type Device, type Properties, type RenderContext, type RenderData } from "@web-falcor/falcor";
import { TemporalPass } from "./TemporalHistory";
import shader from "./RPITrails.cs.slang?raw";

const D = { decay: 0.85, mode: "max", reproject: "screen", autoCut: 0 };

export class RPITrails extends TemporalPass<typeof D> {
    constructor(device: Device, props: Properties) {
        super(device, props, D, "RPITrails", shader, [["src", "colour (linear)"], ["mv", "motion vectors (xy)", true]]);
    }
    override execute(ctx: RenderContext, rd: RenderData): void {
        const src = rd.getTexture("src"), dst = rd.getTexture("dst");
        if (!src || !dst) return;
        const mv = rd.getTexture("mv");
        const W = dst.width, H = dst.height, h = this.history;
        h.begin(W, H, this.scene);
        const { prev, next } = h.pair("hist", W, H);
        const s = this.stage(0), r = s.getRootVar(), cb = r["CB"];
        cb["frameDim"] = [W, H]; cb["hasHist"] = h.valid ? 1 : 0;
        cb["useMv"] = this.p.reproject === "mv" && mv ? 1 : 0; cb["modeMax"] = this.p.mode === "max" ? 1 : 0; cb["decay"] = Number(this.p.decay);
        r["src"] = src; r["hist"] = h.valid ? prev : this.dummy("r"); r["mv"] = mv ?? this.dummy("r2"); r["dst"] = dst; r["histOut"] = next;
        s.execute(ctx, W, H);
        h.end();
    }
}
registerRenderPass("RPITrails", (d, p) => new RPITrails(d, p), { desc: "RPI trails / ghosting (history feedback)" });
