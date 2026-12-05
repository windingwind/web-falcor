/**
 * SelectiveColour: keep one hue band in colour, desaturate the rest ("colour key" / sin-city red).
 * The mask is a soft band around `keepHue` (OKLCh hue angle in degrees, of `src` or, with source "albedo", of the
 * lighting-independent albedo), gated by a minimum chroma so greys never count as the key colour.
 * Saturation is scaled by satKeep inside the band and by satRest outside (around Rec. 709 luma, in linear RGB).
 * satKeep = satRest = 1 is the identity. OKLCh hues of pure sRGB primaries: red ~29, yellow ~110, green ~142, cyan ~195,
 * blue ~264, magenta ~328 degrees.
 *
 * Inputs : src, albedo (optional, for source "albedo").
 * Params : keepHue (deg), hueWidth (deg), softness (deg), minChroma (OKLab chroma), satKeep, satRest, source {src|albedo}.
 */

import { Properties, registerRenderPass, type Device, type RenderData, type ShaderVar } from "@web-falcor/falcor";
import { PropertyReader } from "../Utils/PropertyReader.js";
import { StylePostPass, enumIndex, type PortSpec } from "./StyleCommon.js";

const kSources = ["src", "albedo"] as const;
const kDefaults = {
    keepHue: 29,
    hueWidth: 20,
    softness: 15,
    minChroma: 0.05,
    satKeep: 1,
    satRest: 0,
    source: "src" as string | number,
};

/** A source name, or its index (as enumIndex has always accepted). */
function parseSource(value: unknown): string | number {
    if (typeof value === "string" && (kSources as readonly string[]).includes(value)) return value;
    if (typeof value === "number" && Number.isInteger(value) && value >= 0 && value < kSources.length) return value;
    throw new Error(`expected one of ${kSources.join(", ")}, got ${JSON.stringify(value)}`);
}

export class SelectiveColour extends StylePostPass<typeof kDefaults> {
    protected readonly shaderFile = "RenderPasses/Stylize/SelectiveColour.cs.slang";
    protected readonly outputDesc = "Selectively desaturated colour";
    protected readonly ports: readonly PortSpec[] = [
        ["src", "Colour (linear)", false, "gSrc"],
        ["albedo", "Albedo for the hue mask (optional)", true, "gAlbedo"],
    ];

    constructor(device: Device, props: Properties) {
        super(device, new Properties(), kDefaults);
        this.setProperties(props);
    }

    /** Validates the whole update first; an invalid or unknown property leaves the pass unchanged. */
    override setProperties(props: Properties): void {
        const reader = new PropertyReader("SelectiveColour", props);
        const next = {
            keepHue: reader.number("keepHue", this.p.keepHue, -360, 720),
            hueWidth: reader.number("hueWidth", this.p.hueWidth, 0, 360),
            softness: reader.number("softness", this.p.softness, 0, 360),
            minChroma: reader.number("minChroma", this.p.minChroma, 0, 10),
            satKeep: reader.number("satKeep", this.p.satKeep, -100, 100),
            satRest: reader.number("satRest", this.p.satRest, -100, 100),
            source: reader.structured<string | number>("source", this.p.source, parseSource),
        };
        reader.rejectUnknown();
        this.p = next;
    }

    protected setConstants(cb: ShaderVar, _W: number, _H: number, _rd: RenderData): void {
        cb["gKeepHue"] = this.p.keepHue;
        cb["gHueWidth"] = this.p.hueWidth;
        cb["gSoftness"] = this.p.softness;
        cb["gMinChroma"] = this.p.minChroma;
        cb["gSatKeep"] = this.p.satKeep;
        cb["gSatRest"] = this.p.satRest;
        cb["gSource"] = enumIndex("SelectiveColour", "source", this.p.source, kSources);
    }
}

registerRenderPass("SelectiveColour", (device, props) => new SelectiveColour(device, props), {
    desc: "Keep one hue band (OKLCh) in colour and desaturate the rest",
});
