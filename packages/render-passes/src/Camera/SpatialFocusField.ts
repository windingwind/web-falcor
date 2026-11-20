/**
 * SpatialFocusField: focus that is not a single plane at one distance. It writes a CoC field (FocusField.ts) for
 * ApertureBokeh's `cocField` input, from two optical controls that can be combined:
 *  - a tilted focal plane (tilt-shift / Scheimpflug): the plane of focus turns about an image-space hinge axis through
 *    the on-axis focus point, so the focus distance changes across the frame. A moderate tilt lays a narrow band of
 *    focus across the scene, the miniature look of the regatta in The Social Network (2010); a tilt near 90 degrees lays
 *    the plane of focus along a receding floor, which then stays sharp from front to back.
 *  - a split-field diopter: a half-lens on one side of an image-space line adds focus power, so a near subject on that
 *    side and a far subject on the other are both sharp (Blow Out, 1981; The Diving Bell and the Butterfly, 2007). The
 *    soft band models the defocused edge of the diopter glass.
 * The CoC is evaluated per source pixel and ApertureBokeh scatters it, so a near subject that crosses the boundary is
 * sharp on the diopter side and a defocused foreground on the other side, spreading over the background there, while
 * the diopter side's blurred background stays off the sharp part.
 *
 * Geometry (all angles counter-clockwise from screen right, y up):
 *  - tilt: focus power = basePower * (1 - tan(tiltAngle) * dot(b, t)) with t the view-space slope (x / z, y / z) of the
 *    pixel's ray and b = (-sin(tiltAxisAngle), cos(tiltAxisAngle)) the image direction across the hinge axis. A positive
 *    tilt about the horizontal axis (tiltAxisAngle 0) pushes the focus farther towards the top of the frame.
 *  - split: the boundary passes through splitPosition (texture coordinates: u right, v down) with its normal at
 *    splitAngle pointing into the diopter side (180 = diopter on the left). Within splitSoftness (image heights) of the
 *    line the diopter's added power fades in with a smoothstep; 0 is a hard edge.
 * Every parameter is a plain property with no history, so a shot can set it per frame from any clock.
 *
 * Input  : posW     (GBufferRaster posW; w = 0 where there is no geometry)
 * Output : cocField (RG32Float: r = signed CoC radius in pixels, g = view depth)
 */

import {
    Properties,
    RenderPass,
    RenderPassReflection,
    ResourceBindFlags,
    registerRenderPass,
    type CompileData,
    type Device,
    type RenderContext,
    type RenderData,
    type Texture,
} from "@web-falcor/falcor";
import { addTexInput } from "../Stylize/StyleCommon.js";
import { CocFieldKernel, kCocFieldFormat, type FocusFieldConstants } from "./FocusField.js";
import { PropertyReader } from "./PropertyReader.js";
import {
    kDefaultThinLens,
    kMaximumDistance,
    kMinimumDistance,
    kThinLensPropertyNames,
    readThinLens,
    resolveThinLens,
    thinLensProperties,
    type ResolvedThinLens,
    type ThinLensSettings,
} from "./ThinLens.js";

const kPassName = "SpatialFocusField";
// tan(85 deg) = 11.4: steeper planes leave almost the whole frame beyond the plane's horizon (focus at infinity).
const kMaximumTiltDegrees = 85;
const kMaximumAngleDegrees = 360;
// A boundary point may lie outside the frame (an oblique line entering from a corner); one frame beyond each edge.
const kMinimumSplitCoordinate = -1;
const kMaximumSplitCoordinate = 2;
// A soft band wider than the frame height is no longer a boundary.
const kMaximumSplitSoftness = 1;
const kRadiansPerDegree = Math.PI / 180;

/** Tilted and/or split focus for ApertureBokeh; see the file comment. */
export class SpatialFocusField extends RenderPass {
    private mLens: ThinLensSettings = kDefaultThinLens;
    private mTiltAngle = 0;
    private mTiltAxisAngle = 0;
    private mSplitDiopter = false;
    private mSplitFocalDistance = 1;
    private mSplitPosition: [number, number] = [0.5, 0.5];
    private mSplitAngle = 180;
    // A defocused diopter edge is never perfectly hard; 5% of the frame height reads as a soft seam.
    private mSplitSoftness = 0.05;

    private readonly mCocKernel: CocFieldKernel;

    constructor(device: Device, properties: Properties) {
        super(device);
        this.mCocKernel = new CocFieldKernel(device);
        this.setProperties(properties);
    }

    /** Validates the whole update before applying any of it; an invalid value throws and keeps the previous state. */
    override setProperties(properties: Properties): void {
        const reader = new PropertyReader(kPassName, properties);
        reader.rejectUnknown(kPropertyNames);
        const lens = readThinLens(reader, this.mLens);
        const tiltAngle = reader.number("tiltAngle", this.mTiltAngle, -kMaximumTiltDegrees, kMaximumTiltDegrees);
        const tiltAxisAngle = reader.number("tiltAxisAngle", this.mTiltAxisAngle, -kMaximumAngleDegrees, kMaximumAngleDegrees);
        const splitDiopter = reader.boolean("splitDiopter", this.mSplitDiopter);
        const splitFocalDistance = reader.number("splitFocalDistance", this.mSplitFocalDistance, kMinimumDistance, kMaximumDistance);
        const splitPosition = reader.pair("splitPosition", this.mSplitPosition, kMinimumSplitCoordinate, kMaximumSplitCoordinate);
        const splitAngle = reader.number("splitAngle", this.mSplitAngle, -kMaximumAngleDegrees, kMaximumAngleDegrees);
        const splitSoftness = reader.number("splitSoftness", this.mSplitSoftness, 0, kMaximumSplitSoftness);
        this.mLens = lens;
        this.mTiltAngle = tiltAngle;
        this.mTiltAxisAngle = tiltAxisAngle;
        this.mSplitDiopter = splitDiopter;
        this.mSplitFocalDistance = splitFocalDistance;
        this.mSplitPosition = splitPosition;
        this.mSplitAngle = splitAngle;
        this.mSplitSoftness = splitSoftness;
    }

    /** Every property; feeding it back to setProperties is a no-op. */
    override getProperties(): Properties {
        return new Properties({
            ...thinLensProperties(this.mLens),
            tiltAngle: this.mTiltAngle,
            tiltAxisAngle: this.mTiltAxisAngle,
            splitDiopter: this.mSplitDiopter,
            splitFocalDistance: this.mSplitFocalDistance,
            splitPosition: [...this.mSplitPosition],
            splitAngle: this.mSplitAngle,
            splitSoftness: this.mSplitSoftness,
        });
    }

    override reflect(compileData: CompileData): RenderPassReflection {
        const reflection = new RenderPassReflection();
        const [width, height] = compileData.defaultTexDims;
        addTexInput(reflection, "posW", "World position (GBufferRaster posW; w = 0 without geometry)");
        reflection
            .addOutput("cocField", "CoC field for ApertureBokeh.cocField (r = signed CoC in pixels, g = view depth)")
            .texture2D(width, height)
            .format(kCocFieldFormat)
            .bindFlags(ResourceBindFlags.UnorderedAccess | ResourceBindFlags.ShaderResource);
        return reflection;
    }

    override execute(context: RenderContext, renderData: RenderData): void {
        const position = renderData.getTexture("posW");
        const cocField = renderData.getTexture("cocField");
        if (!position || !cocField) return;
        validateInputSize(position, cocField);
        const lens = resolveThinLens(this.scene, this.mLens, cocField.height);
        this.mCocKernel.execute(context, position, cocField, lens, this.focusField(lens, cocField.width, cocField.height));
    }

    /** The FocusField constants of the current properties for a frame of the given size; see the file comment. */
    private focusField(lens: ResolvedThinLens, width: number, height: number): FocusFieldConstants {
        const aspect = width / height;
        const tanHalfFovY = Math.tan(0.5 * lens.fovY);
        const tilt = Math.tan(this.mTiltAngle * kRadiansPerDegree);
        const axis = this.mTiltAxisAngle * kRadiansPerDegree;
        const acrossAxis = [-Math.sin(axis), Math.cos(axis)];
        // Image positions are device coordinates scaled to image heights, centred on the frame with y up.
        const imageScale: [number, number] = [0.5 * aspect, 0.5];
        const [u, v] = this.mSplitPosition;
        const boundaryPoint = [(2 * u - 1) * imageScale[0], (1 - 2 * v) * imageScale[1]];
        const normalAngle = this.mSplitAngle * kRadiansPerDegree;
        const splitNormal: [number, number] = [Math.cos(normalAngle), Math.sin(normalAngle)];
        return {
            tangentScale: [tanHalfFovY * aspect, tanHalfFovY],
            tiltGradient: [-lens.focusPower * tilt * acrossAxis[0]!, -lens.focusPower * tilt * acrossAxis[1]!],
            imageScale,
            splitNormal,
            splitOffset: splitNormal[0] * boundaryPoint[0]! + splitNormal[1] * boundaryPoint[1]!,
            splitHalfWidth: 0.5 * this.mSplitSoftness,
            splitPowerDelta: this.mSplitDiopter ? 1 / this.mSplitFocalDistance - lens.focusPower : 0,
        };
    }
}

/** The kernel addresses posW and the field by the same pixel. */
function validateInputSize(position: Texture, cocField: Texture): void {
    if (position.width !== cocField.width || position.height !== cocField.height) {
        throw new Error(`${kPassName}: posW is ${position.width}x${position.height} but the field is ${cocField.width}x${cocField.height}`);
    }
}

const kPropertyNames: readonly string[] = [
    ...kThinLensPropertyNames,
    "tiltAngle",
    "tiltAxisAngle",
    "splitDiopter",
    "splitFocalDistance",
    "splitPosition",
    "splitAngle",
    "splitSoftness",
];

registerRenderPass(kPassName, (device, properties) => new SpatialFocusField(device, properties), {
    desc: "Tilted focal plane and split-field diopter as a CoC field for ApertureBokeh",
});
