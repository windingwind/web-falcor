/**
 * VHS: analogue tape look. In YIQ, luma is sampled with a random per-line horizontal jitter (lineJitter px) and an extra
 * shift and noise inside a tracking band that rolls down the frame (tracking, trackingSpeed in frame heights per frame);
 * chroma is low-passed horizontally (chromaBlur px box) and shifted (chromaOffset px); tape noise on luma.
 * Time = the pass's frame counter (+ frameOffset), so the effect animates over a clip and is deterministic per frame index.
 * out = lerp(src, vhs, strength); strength = 0 is the identity.
 *
 * Inputs : src. Params : chromaBlur, chromaOffset, lineJitter, tracking, trackingSpeed, noise, seed, frameOffset, strength.
 */

import { Properties, registerRenderPass, type Device, type RenderContext, type RenderData, type ShaderVar } from "@web-falcor/falcor";
import { PropertyReader } from "../Utils/PropertyReader.js";
import { StylePostPass, type PortSpec } from "./StyleCommon.js";

const kDefaults = { chromaBlur: 4, chromaOffset: 2, lineJitter: 1, tracking: 0.5, trackingSpeed: 0.02, noise: 0.05, seed: 0, frameOffset: 0, strength: 1 };

const kMaxUint32 = 4294967295;

export class VHS extends StylePostPass<typeof kDefaults> {
    protected readonly shaderFile = "RenderPasses/Stylize/VHS.cs.slang";
    protected readonly outputDesc = "VHS-filtered colour";
    protected readonly ports: readonly PortSpec[] = [["src", "Colour (linear)", false, "gSrc"]];
    private frame = 0;

    constructor(device: Device, props: Properties) {
        super(device, new Properties(), kDefaults);
        this.setProperties(props);
    }

    /** Validates the whole update first; an invalid or unknown property leaves the pass unchanged. */
    override setProperties(props: Properties): void {
        const reader = new PropertyReader("VHS", props);
        const next = {
            chromaBlur: reader.number("chromaBlur", this.p.chromaBlur, 0, 256),
            chromaOffset: reader.number("chromaOffset", this.p.chromaOffset, -256, 256),
            lineJitter: reader.number("lineJitter", this.p.lineJitter, 0, 256),
            tracking: reader.number("tracking", this.p.tracking, 0, 10),
            trackingSpeed: reader.number("trackingSpeed", this.p.trackingSpeed, -10, 10),
            noise: reader.number("noise", this.p.noise, 0, 10),
            seed: reader.number("seed", this.p.seed, -kMaxUint32, kMaxUint32),
            frameOffset: reader.number("frameOffset", this.p.frameOffset, -kMaxUint32, kMaxUint32),
            strength: reader.number("strength", this.p.strength, 0, 1),
        };
        reader.rejectUnknown();
        this.p = next;
    }

    protected setConstants(cb: ShaderVar, _W: number, _H: number, _rd: RenderData): void {
        cb["gFrame"] = (this.frame + Math.round(this.p.frameOffset)) >>> 0;
        cb["gSeed"] = Math.round(this.p.seed) >>> 0;
        cb["gChromaBlur"] = this.p.chromaBlur;
        cb["gChromaOffset"] = this.p.chromaOffset;
        cb["gLineJitter"] = this.p.lineJitter;
        cb["gTracking"] = this.p.tracking;
        cb["gTrackingSpeed"] = this.p.trackingSpeed;
        cb["gNoise"] = this.p.noise;
        cb["gStrength"] = this.p.strength;
    }

    override execute(ctx: RenderContext, rd: RenderData): void {
        super.execute(ctx, rd);
        this.frame++;
    }
}

registerRenderPass("VHS", (device, props) => new VHS(device, props), { desc: "VHS tape: chroma bleed/offset, line jitter, rolling tracking band, noise" });
