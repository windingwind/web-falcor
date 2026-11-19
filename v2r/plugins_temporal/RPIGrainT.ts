/// <reference types="vite/client" />
/** RPIGrainT: port of the RPI temporal pass `grain_t` (animated film grain; seed from the History frame counter). */
import { registerRenderPass, type Device, type Properties, type RenderContext, type RenderData } from "@web-falcor/falcor";
import { TemporalPass, f32 } from "./TemporalHistory";
import shader from "./RPIGrainT.cs.slang?raw";

const D = { amount: 0.08, size: 1.5, chroma: 0.3, hold: 1, autoCut: 0 };

export class RPIGrainT extends TemporalPass<typeof D> {
    constructor(device: Device, props: Properties) {
        super(device, props, D, "RPIGrainT", shader, [["src", "colour (linear)"]]);
    }
    override execute(ctx: RenderContext, rd: RenderData): void {
        const src = rd.getTexture("src"), dst = rd.getTexture("dst");
        if (!src || !dst) return;
        const W = dst.width, H = dst.height, h = this.history;
        h.begin(W, H, this.scene);
        const hold = Math.max(1, Math.round(Number(this.p.hold)));
        const scale = W / 512;
        // torch: s = clamp((size - 1) * 0.5 * scale + 0.3, min 0.3) in float32; r = ceil(3 s) + 1
        let s = f32(f32(f32(f32(f32(Number(this.p.size)) - 1) * 0.5) * f32(scale)) + f32(0.3));
        s = Math.max(s, f32(0.3));
        const r = Math.ceil(3 * s) + 1;
        const pw = Math.ceil(W / 16), ph = Math.ceil(H / 16);
        const A = h.texture("noise", W, H), B = h.texture("blurH", W, H), C = h.texture("blurV", W, H);
        const part = h.texture("partial", pw, ph), st1 = h.texture("mean", 1, 1), st2 = h.texture("std", 1, 1);
        let i = 0;
        const run = (mode: number, io: { src?: unknown; inA?: unknown; part?: unknown; stat?: unknown; outA?: unknown; partOut?: unknown; statOut?: unknown }, tw: number, th: number) => {
            const ps = this.stage(i++), rv = ps.getRootVar(), cb = rv["CB"];
            cb["frameDim"] = [W, H]; cb["partDim"] = [pw, ph]; cb["mode"] = mode; cb["seed"] = 1000 + Math.floor(h.frame / hold);
            cb["chroma"] = Number(this.p.chroma); cb["sigma"] = s; cb["radius"] = r; cb["amount"] = Number(this.p.amount);
            rv["src"] = io.src ?? this.dummy("r0"); rv["inA"] = io.inA ?? this.dummy("r1"); rv["part"] = io.part ?? this.dummy("r2");
            rv["stat"] = io.stat ?? this.dummy("r3"); rv["outA"] = io.outA ?? this.dummy("w0"); rv["partOut"] = io.partOut ?? this.dummy("w1");
            rv["statOut"] = io.statOut ?? this.dummy("w2");
            ps.execute(ctx, tw, th);
        };
        run(0, { outA: A }, W, H);
        run(1, { inA: A, outA: B }, W, H);
        run(2, { inA: B, outA: C }, W, H);
        run(3, { inA: C, partOut: part }, W, H);
        run(4, { part, statOut: st1 }, 16, 16);
        run(5, { inA: C, stat: st1, partOut: part }, W, H);
        run(6, { part, stat: st1, statOut: st2 }, 16, 16);
        run(7, { src, inA: C, stat: st2, outA: dst }, W, H);
        h.end();
    }
}
registerRenderPass("RPIGrainT", (d, p) => new RPIGrainT(d, p), { desc: "RPI animated film grain" });
