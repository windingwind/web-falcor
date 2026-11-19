/// <reference types="vite/client" />
/** RPITaa: port of the RPI temporal pass `taa` (rpi/passes_temporal.py) on the shared History infrastructure.
 *  Inputs: src (linear colour), mv (optional, xy = RPI/Falcor motion vector), disocc (optional, x = 1 no valid history). */
import { registerRenderPass, type Device, type Properties, type RenderContext, type RenderData } from "@web-falcor/falcor";
import { TemporalPass, halton, f32 } from "./TemporalHistory";
import shader from "./RPITaa.cs.slang?raw";

const CLAMP = ["none", "minmax", "variance"];
const D = { alpha: 0.1, jitter: 1.0, clamp: "variance", gamma: 1.0, autoCut: 0 };

export class RPITaa extends TemporalPass<typeof D> {
    constructor(device: Device, props: Properties) {
        super(device, props, D, "RPITaa", shader, [["src", "colour (linear)"], ["mv", "motion vectors (xy)", true], ["disocc", "disocclusion (x)", true]]);
    }
    override execute(ctx: RenderContext, rd: RenderData): void {
        const src = rd.getTexture("src"), dst = rd.getTexture("dst");
        if (!src || !dst) return;
        const mv = rd.getTexture("mv"), dis = rd.getTexture("disocc");
        const W = dst.width, H = dst.height, h = this.history;
        h.begin(W, H, this.scene);
        const { prev, next } = h.pair("hist", W, H);
        const j = Number(this.p.jitter);
        let cur = src;
        if (j !== 0) {
            const k = (h.frame % 8) + 1;
            const jx = f32(f32(j) * f32(halton(k, 2) - 0.5)), jy = f32(f32(j) * f32(halton(k, 3) - 0.5));
            cur = h.texture("cur", W, H);
            const s0 = this.stage(0), r0 = s0.getRootVar(), cb0 = r0["CB"];
            cb0["frameDim"] = [W, H]; cb0["mode"] = 0; cb0["hasHist"] = 0; cb0["jitterOff"] = [f32(jx / W), f32(jy / H)];
            cb0["hasMv"] = 0; cb0["hasDisocc"] = 0; cb0["clampMode"] = 0; cb0["alpha"] = 1; cb0["gamma"] = 1;
            r0["src"] = src; r0["cur"] = this.dummy("r"); r0["hist"] = this.dummy("r"); r0["mv"] = this.dummy("r"); r0["disocc"] = this.dummy("r");
            r0["curOut"] = cur; r0["dst"] = this.dummy("w1"); r0["histOut"] = this.dummy("w2");
            s0.execute(ctx, W, H);
        }
        const s1 = this.stage(1), r1 = s1.getRootVar(), cb = r1["CB"];
        cb["frameDim"] = [W, H]; cb["mode"] = 1; cb["hasHist"] = h.valid ? 1 : 0; cb["jitterOff"] = [0, 0];
        cb["hasMv"] = mv ? 1 : 0; cb["hasDisocc"] = dis ? 1 : 0; cb["clampMode"] = Math.max(0, CLAMP.indexOf(String(this.p.clamp)));
        cb["alpha"] = Number(this.p.alpha); cb["gamma"] = Number(this.p.gamma);
        r1["src"] = this.dummy("r"); r1["cur"] = cur; r1["hist"] = h.valid ? prev : this.dummy("r");
        r1["mv"] = mv ?? this.dummy("r"); r1["disocc"] = dis ?? this.dummy("r");
        r1["curOut"] = this.dummy("w0"); r1["dst"] = dst; r1["histOut"] = next;
        s1.execute(ctx, W, H);
        h.end();
    }
}
registerRenderPass("RPITaa", (d, p) => new RPITaa(d, p), { desc: "RPI temporal AA (jitter + MV-reprojected, clamped history)" });
