/**
 * Focus fields and the CoC field contract shared by ApertureBokeh and SpatialFocusField.
 *
 * A focus field gives every pixel its own focus power (1 / focal distance); FocusField.slang evaluates it and
 * BokehCoc.cs.slang turns it into the CoC field: an RG32Float texture with r = signed CoC radius in pixels (negative in
 * front of the focal plane, unclamped) and g = view depth. SpatialFocusField writes that texture; ApertureBokeh
 * computes it itself with the uniform field or takes it from its `cocField` input.
 */

import { ComputePass, ResourceFormat, type Device, type RenderContext, type ShaderVar, type Texture } from "@web-falcor/falcor";
import { bindThinLens, type ResolvedThinLens } from "./ThinLens.js";

const kCocShader = "RenderPasses/Camera/BokehCoc.cs.slang";

/** Format of a CoC field texture (r = signed CoC in pixels, g = view depth). */
export const kCocFieldFormat = ResourceFormat.RG32Float;

/** FocusField in FocusField.slang. */
export interface FocusFieldConstants {
    readonly tangentScale: readonly [number, number];
    readonly tiltGradient: readonly [number, number];
    readonly imageScale: readonly [number, number];
    readonly splitNormal: readonly [number, number];
    readonly splitOffset: number;
    readonly splitHalfWidth: number;
    readonly splitPowerDelta: number;
}

/** The thin lens's single focal plane: every pixel keeps the base focus power exactly. */
export const kUniformFocusField: FocusFieldConstants = {
    tangentScale: [0, 0],
    tiltGradient: [0, 0],
    imageScale: [0, 0],
    splitNormal: [0, 0],
    splitOffset: 0,
    splitHalfWidth: 0,
    splitPowerDelta: 0,
};

/** Fills a FocusField shader struct. */
export function bindFocusField(variable: ShaderVar, field: FocusFieldConstants): void {
    variable["tangentScale"] = [...field.tangentScale];
    variable["tiltGradient"] = [...field.tiltGradient];
    variable["imageScale"] = [...field.imageScale];
    variable["splitNormal"] = [...field.splitNormal];
    variable["splitOffset"] = field.splitOffset;
    variable["splitHalfWidth"] = field.splitHalfWidth;
    variable["splitPowerDelta"] = field.splitPowerDelta;
}

/** The CoC kernel (BokehCoc.cs.slang): writes the CoC field of a frame for a thin lens and a focus field. */
export class CocFieldKernel {
    private mPass: ComputePass | null = null;

    constructor(private readonly mDevice: Device) {}

    /** Writes `cocField` (kCocFieldFormat, the frame size) from the GBuffer world positions `position`. */
    execute(context: RenderContext, position: Texture, cocField: Texture, lens: ResolvedThinLens, field: FocusFieldConstants): void {
        this.mPass ??= ComputePass.create(this.mDevice, { path: kCocShader });
        const root = this.mPass.getRootVar();
        root["CB"]["gFrameDim"] = [cocField.width, cocField.height];
        bindThinLens(root["CB"]["gLens"], lens);
        bindFocusField(root["CB"]["gFocus"], field);
        root["gPosition"] = position;
        root["gCocField"] = cocField;
        this.mPass.execute(context, cocField.width, cocField.height);
    }
}
