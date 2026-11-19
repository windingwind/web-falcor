/// <reference types="vite/client" />
/** RPIBoilingLines: port of the RPI temporal pass `boiling_lines` (hand-drawn wobbling outline; noise seed from the History
 *  frame counter). Inputs: src, depth (x = normalised depth), normal (rgb). */
import { registerRenderPass, type Device, type Properties, type RenderContext, type RenderData } from "@web-falcor/falcor";
import { TemporalPass, f32 } from "./TemporalHistory";
import shader from "./RPIBoilingLines.cs.slang?raw";

const D = { threshold: 0.1, thickness: 2, opacity: 1.0, color: 0.0, amplitude: 2.5, cell: 10.0, hold: 2, autoCut: 0 };

export class RPIBoilingLines extends TemporalPass<typeof D> {
    constructor(device: Device, props: Properties) {
        super(device, props, D, "RPIBoilingLines", shader, [["src", "colour (linear)"], ["depth", "depth (x)"], ["normal", "normal (rgb)"]]);
    }
    override execute(ctx: RenderContext, rd: RenderData): void {
        const src = rd.getTexture("src"), dst = rd.getTexture("dst"), dep = rd.getTexture("depth"), nrm = rd.getTexture("normal");
        if (!src || !dst || !dep || !nrm) return;
        const W = dst.width, H = dst.height, h = this.history;
        h.begin(W, H, this.scene);
        const scale = W / 512;
        const pyRound = (v: number) => { const r = Math.round(v); return Math.abs(v % 1) === 0.5 && r % 2 !== 0 ? r - 1 : r; }; // half-even
        const k = 2 * Math.max(1, pyRound(Number(this.p.thickness) * scale)) - 1;
        const hold = Math.max(1, pyRound(Number(this.p.hold)));
        const mask = h.texture("mask", W, H);
        const set = (i: number, mode: number) => {
            const s = this.stage(i), r = s.getRootVar(), cb = r["CB"];
            cb["frameDim"] = [W, H]; cb["mode"] = mode; cb["threshold"] = Number(this.p.threshold); cb["halfK"] = (k - 1) / 2;
            cb["scale"] = scale; cb["opacity"] = Number(this.p.opacity); cb["color"] = Number(this.p.color);
            cb["amp"] = f32(f32(Number(this.p.amplitude)) * f32(scale)); cb["cellPx"] = f32(Number(this.p.cell) * scale);
            cb["seed"] = Math.floor(h.frame / hold);
            r["src"] = mode === 1 ? src : this.dummy("r0"); r["depth"] = dep; r["normal"] = nrm; r["mask"] = mode === 1 ? mask : this.dummy("r1");
            r["maskOut"] = mode === 0 ? mask : this.dummy("w0"); r["dst"] = mode === 1 ? dst : this.dummy("w1");
            return s;
        };
        set(0, 0).execute(ctx, W, H);
        set(1, 1).execute(ctx, W, H);
        h.end();
    }
}
registerRenderPass("RPIBoilingLines", (d, p) => new RPIBoilingLines(d, p), { desc: "RPI boiling (hand-drawn, wobbling) outlines" });
