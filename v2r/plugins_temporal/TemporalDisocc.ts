/// <reference types="vite/client" />
/** TemporalDisocc: disocclusion mask from GBuffer posW + mvec + the camera and the previous frame's depth (History pair).
 *  Feeds RPITaa.disocc in live graphs (the RPI clips provide disocc from Mitsuba instead). */
import { registerRenderPass, type Device, type Properties, type RenderContext, type RenderData } from "@web-falcor/falcor";
import { TemporalPass } from "./TemporalHistory";
import shader from "./TemporalDisocc.cs.slang?raw";

const D = { tol: 0.01, autoCut: 0 };

export class TemporalDisocc extends TemporalPass<typeof D> {
    private prevCam: { pos: number[]; fwd: number[] } | null = null;
    constructor(device: Device, props: Properties) {
        super(device, props, D, "TemporalDisocc", shader, [["posW", "GBuffer posW"], ["mv", "GBuffer mvec"]]);
    }
    override execute(ctx: RenderContext, rd: RenderData): void {
        const pw = rd.getTexture("posW"), mv = rd.getTexture("mv"), dst = rd.getTexture("dst");
        if (!pw || !mv || !dst || !this.scene) return;
        const W = dst.width, H = dst.height, h = this.history;
        h.begin(W, H, this.scene);
        const cam = this.scene.camera, pos = cam.getPosition(), tgt = cam.getTarget();
        const f = [tgt.x - pos.x, tgt.y - pos.y, tgt.z - pos.z], fl = Math.hypot(...f);
        const curCam = { pos: [pos.x, pos.y, pos.z], fwd: f.map((v) => v / fl) };
        const { prev, next } = h.pair("z", W, H);
        const s = this.stage(0), r = s.getRootVar(), cb = r["CB"];
        const pc = h.valid && this.prevCam ? this.prevCam : curCam;
        cb["frameDim"] = [W, H]; cb["hasHist"] = h.valid && this.prevCam ? 1 : 0; cb["tol"] = Number(this.p.tol);
        cb["prevCamPos"] = pc.pos; cb["prevCamFwd"] = pc.fwd; cb["camPos"] = curCam.pos; cb["camFwd"] = curCam.fwd;
        r["posW"] = pw; r["mv"] = mv; r["prevZ"] = h.valid ? prev : this.dummy("r"); r["zOut"] = next; r["dst"] = dst;
        s.execute(ctx, W, H);
        this.prevCam = curCam;
        h.end();
    }
}
registerRenderPass("TemporalDisocc", (d, p) => new TemporalDisocc(d, p), { desc: "disocclusion mask (RPI definition) from GBuffer + history" });
