/// <reference types="vite/client" />
/** RPIMotionBlur: port of the RPI temporal pass `motion_blur` (stateless apart from the frame's MV; the first frame after a
 *  reset/cut uses zero motion, as RPI's clips have mv = 0 at frame 0). */
import { registerRenderPass, type Device, type Properties, type RenderContext, type RenderData } from "@web-falcor/falcor";
import { TemporalPass, f32 } from "./TemporalHistory";
import shader from "./RPIMotionBlur.cs.slang?raw";

const D = { shutter: 1.0, samples: 12 };

export class RPIMotionBlur extends TemporalPass<typeof D> {
    constructor(device: Device, props: Properties) {
        super(device, props, D, "RPIMotionBlur", shader, [["src", "colour (linear)"], ["mv", "motion vectors (xy)", true]]);
    }
    override execute(ctx: RenderContext, rd: RenderData): void {
        const src = rd.getTexture("src"), dst = rd.getTexture("dst");
        if (!src || !dst) return;
        const mv = rd.getTexture("mv");
        const W = dst.width, H = dst.height;
        this.history.begin(W, H, this.scene);                  // stateless: History only keeps the frame counter
        const sh = Number(this.p.shutter);
        if (sh === 0) { ctx.blit(src, dst); this.history.end(); return; }          // torch returns x unchanged
        const n = Math.min(16, Math.max(2, Math.round(Number(this.p.samples))));
        const cs = new Array(16).fill(0);
        for (let k = 0; k < n; k++) cs[k] = f32(f32(k / (n - 1) - 0.5) * f32(sh));
        const s = this.stage(0), r = s.getRootVar(), cb = r["CB"];
        cb["frameDim"] = [W, H]; cb["n"] = n; cb["hasMv"] = mv && this.history.valid ? 1 : 0;   // first frame of a clip / after a cut: zero motion (RPI mv frame 0 = 0;
                                                            // Falcor mvec would still point to the pre-cut camera)
        cb["cs"] = [cs.slice(0, 4), cs.slice(4, 8), cs.slice(8, 12), cs.slice(12, 16)];
        r["src"] = src; r["mv"] = mv ?? this.dummy("r"); r["dst"] = dst;
        s.execute(ctx, W, H);
        this.history.end();
    }
}
registerRenderPass("RPIMotionBlur", (d, p) => new RPIMotionBlur(d, p), { desc: "RPI MV gather motion blur" });
