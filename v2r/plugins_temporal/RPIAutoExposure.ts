/// <reference types="vite/client" />
/** RPIAutoExposure: port of the RPI temporal pass `auto_exposure` (eye adaptation; state = adapted log-luminance on the GPU).
 *  fps comes from the shared temporal clock (driver: V2R.setFps; default 24). */
import { registerRenderPass, type Device, type Properties, type RenderContext, type RenderData } from "@web-falcor/falcor";
import { TemporalPass, temporalClock } from "./TemporalHistory";
import shader from "./RPIAutoExposure.cs.slang?raw";

const D = { key: 0.3, speed: 1.0, limit: 3.0, strength: 1.0, autoCut: 0 };

export class RPIAutoExposure extends TemporalPass<typeof D> {
    constructor(device: Device, props: Properties) {
        super(device, props, D, "RPIAutoExposure", shader, [["src", "colour (linear HDR)"]]);
    }
    override execute(ctx: RenderContext, rd: RenderData): void {
        const src = rd.getTexture("src"), dst = rd.getTexture("dst");
        if (!src || !dst) return;
        const W = dst.width, H = dst.height, h = this.history;
        h.begin(W, H, this.scene);
        const pw = Math.ceil(W / 16), ph = Math.ceil(H / 16);
        const part = h.texture("partial", pw, ph);
        const { prev, next } = h.pair("adapt", 1, 1);
        const set = (i: number, mode: number) => {
            const s = this.stage(i), r = s.getRootVar(), cb = r["CB"];
            cb["frameDim"] = [W, H]; cb["partDim"] = [pw, ph]; cb["mode"] = mode; cb["hasHist"] = h.valid ? 1 : 0;
            cb["speed"] = Number(this.p.speed); cb["fps"] = temporalClock().fps; cb["key"] = Number(this.p.key);
            cb["limit"] = Number(this.p.limit); cb["strength"] = Number(this.p.strength);
            r["src"] = mode === 1 ? this.dummy("r0") : src; r["part"] = mode === 1 ? part : this.dummy("r1");
            r["aPrev"] = mode === 1 && h.valid ? prev : this.dummy("r2"); r["stat"] = mode === 2 ? next : this.dummy("r3");
            r["partOut"] = mode === 0 ? part : this.dummy("w0"); r["aNext"] = mode === 1 ? next : this.dummy("w1"); r["dst"] = mode === 2 ? dst : this.dummy("w2");
            return s;
        };
        set(0, 0).execute(ctx, W, H);
        set(1, 1).execute(ctx, 16, 16);
        set(2, 2).execute(ctx, W, H);
        h.end();
    }
}
registerRenderPass("RPIAutoExposure", (d, p) => new RPIAutoExposure(d, p), { desc: "RPI auto exposure / eye adaptation" });
