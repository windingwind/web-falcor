/**
 * PaintCanvasAdvection model: the settings of the PaintCanvasAdvection pass, their validation, and a CPU reference of
 * PaintCanvasAdvection.cs.slang (same formulas in float64), used by the tests to check exact values.
 *
 * The look is paint on glass (Aleksandr Petrov's films, Loving Vincent, 2017): one wet layer of oil paint that is pushed
 * along by the motion and repainted from the current frame, rather than a filter applied to each frame on its own.
 *
 * Per pixel p (pixel centres at p + 0.5) and frame:
 *  1. velocity  v(p) = -mvec(p) * frameDim + flowWeight * flow(p) * frameDim, in pixels per frame (forward). `mvec` is
 *               the G-buffer convention of this repository (previous minus current position, UV units), so -mvec is
 *               the forward motion; `flow` is a control field in forward UV units per frame (current minus previous),
 *               sampled nearest by UV so it may have any size. Either input may be absent (it then contributes zero);
 *  2. stroke    the bristle factor b = 1 + strokeJitter * (2 n - 1), with n the H09 seeded 1D value noise across the
 *               motion direction (cells of strokeWidth pixels). Neighbouring bristle lines advect by different lengths,
 *               so smeared paint reads as strokes along the motion. b = 1 where v = 0 or strokeJitter = 0;
 *  3. advect    semi-Lagrangian, one explicit step per frame: d = stepScale * b * v; the paint arriving at p comes from
 *               q = p + 0.5 - d, read from the previous canvas with a bilinear filter on texel loads (edges clamp).
 *               A source q outside [0, width] x [0, height] is off-canvas: `boundary` Clamp keeps the clamped edge
 *               paint (it smears in from the border), Reinject repaints the pixel from the current frame;
 *  4. inject    the current colour is blended into the advected paint by
 *                   r = saturate(injectionRate + motionInjection * |d| + disocclusionInjection * mismatch),
 *               where mismatch = | |v(p)| - s(q) | and s is the speed (|v| in pixels per frame) the canvas stored where the
 *               arriving paint was laid down. Paint arriving from a surface that moved differently (a revealed
 *               background behind a moving object, whose own velocity is now zero) is unreliable and is repainted.
 *               r = 1 on the first frame after a reset and for off-canvas sources under Reinject;
 *               paint = r >= 1 ? src : advected + (src - advected) * r;
 *  5. canvas    the new canvas texel is (paint.rgb, |v(p)|);
 *  6. output    paint blended over `src` by `strength` (weights strength and 1 - strength); alpha is `src` alpha.
 * With stepScale 0 (or no motion inputs) nothing moves and the canvas is an exponential blend towards `src`: a static
 * frame converges as (1 - injectionRate)^k. Frame counts, never wall-clock time, drive the canvas, so a given seed and
 * frame sequence (colour, motion and flow) always produce the same images.
 */

import { seededValueNoise1D, type PropertyValue } from "@web-falcor/falcor";
import type { PropertyReader } from "../Utils/PropertyReader.js";

/** What the canvas does where the advection source lies outside the frame. Values mirror kBoundary* in the shader. */
export enum CanvasBoundary {
    /** Keep the paint of the nearest edge texel: paint smears in from the border. */
    Clamp = 0,
    /** Repaint the pixel from the current frame (full re-injection). */
    Reinject = 1,
}

/** Settings of the PaintCanvasAdvection pass (the pass properties). */
export interface PaintCanvasAdvectionSettings {
    /** Blend of the paint canvas over `src`; 0 returns `src` bit for bit (the canvas keeps updating). */
    readonly strength: number;
    /** Share of the per-frame motion the paint is advected by each frame (1 follows the motion, 0 freezes the canvas). */
    readonly stepScale: number;
    /** Weight of the optional control flow field added to the motion vectors (ignored when `flow` is unconnected). */
    readonly flowWeight: number;
    /** Share of the current colour painted into the canvas every frame, before the reliability terms. */
    readonly injectionRate: number;
    /** Extra re-injection per pixel of advection distance: fast paint is repainted sooner. */
    readonly motionInjection: number;
    /** Extra re-injection per pixel-per-frame of speed mismatch between the arriving paint and the pixel (disocclusion). */
    readonly disocclusionInjection: number;
    readonly boundary: CanvasBoundary;
    /** Spread of the bristle factor 1 +- strokeJitter across the motion direction (0 = uniform advection). */
    readonly strokeJitter: number;
    /** Width of one bristle-noise cell across the motion, in pixels. */
    readonly strokeWidth: number;
    /** Bristle-noise seed (uint32). */
    readonly seed: number;
}

/**
 * Defaults, picked by eye on moving scenes: a tenth of the current frame is painted in each frame, so paint that no
 * longer matches the image fades with a half-life of about 6.6 frames; 0.02 per pixel of motion repaints fast-moving
 * paint sooner (a 10-pixel step adds 0.2); a speed mismatch of 2 pixels per frame fully repaints a revealed pixel.
 * Bristles of 3 pixels advected at 0.5 to 1.5 times the motion read as brush strokes at 1080p.
 */
export const kDefaultPaintCanvasAdvection: PaintCanvasAdvectionSettings = Object.freeze({
    strength: 1,
    stepScale: 1,
    flowWeight: 1,
    injectionRate: 0.1,
    motionInjection: 0.02,
    disocclusionInjection: 0.5,
    boundary: CanvasBoundary.Reinject,
    strokeJitter: 0.5,
    strokeWidth: 3,
    seed: 0,
});

// ---- property ranges ----

// Four times the motion already smears paint well past the objects that moved it; more only streaks the frame.
const kMaximumStepScale = 4;
// A control field eight times stronger than the motion vectors fully dominates them.
const kMaximumFlowWeight = 8;
// Per-pixel injection gains: 1 per pixel already repaints anything that moved or mismatched by one pixel.
const kMaximumInjectionGain = 1;
// One pixel is the finest bristle the screen can show; 64-pixel cells are bands rather than strokes.
const kMinimumStrokeWidth = 1;
const kMaximumStrokeWidth = 64;
const kMaximumSeed = 0xffffffff;

// ---- shared model constants (mirrored in the shader) ----

// H09 stream of the bristle noise, so other seeded terms added later stay independent. Mirrors kStrokeStream.
const kStrokeStream = 1;

/** Reads every PaintCanvasAdvection property present in `reader`; the caller assigns the result only if all are valid. */
export function readPaintCanvasAdvectionSettings(
    reader: PropertyReader,
    current: PaintCanvasAdvectionSettings,
): PaintCanvasAdvectionSettings {
    return {
        strength: reader.number("strength", current.strength, 0, 1),
        stepScale: reader.number("stepScale", current.stepScale, 0, kMaximumStepScale),
        flowWeight: reader.number("flowWeight", current.flowWeight, 0, kMaximumFlowWeight),
        injectionRate: reader.number("injectionRate", current.injectionRate, 0, 1),
        motionInjection: reader.number("motionInjection", current.motionInjection, 0, kMaximumInjectionGain),
        disocclusionInjection: reader.number("disocclusionInjection", current.disocclusionInjection, 0, kMaximumInjectionGain),
        boundary: reader.enumeration("boundary", current.boundary, CanvasBoundary),
        strokeJitter: reader.number("strokeJitter", current.strokeJitter, 0, 1),
        strokeWidth: reader.number("strokeWidth", current.strokeWidth, kMinimumStrokeWidth, kMaximumStrokeWidth),
        seed: reader.integer("seed", current.seed, 0, kMaximumSeed),
    };
}

/** The settings as pass properties (enums by name); reading them back is a no-op. */
export function paintCanvasAdvectionProperties(settings: PaintCanvasAdvectionSettings): Record<string, PropertyValue> {
    return {
        strength: settings.strength,
        stepScale: settings.stepScale,
        flowWeight: settings.flowWeight,
        injectionRate: settings.injectionRate,
        motionInjection: settings.motionInjection,
        disocclusionInjection: settings.disocclusionInjection,
        boundary: CanvasBoundary[settings.boundary]!,
        strokeJitter: settings.strokeJitter,
        strokeWidth: settings.strokeWidth,
        seed: settings.seed,
    };
}

/**
 * Bristle factor 1 + strokeJitter * (2 n - 1) at pixel (x, y) for forward velocity (velocityX, velocityY): n is H09 seeded
 * value noise across the motion direction, so the factor is constant along a stroke and varies between strokes.
 */
export function paintStrokeFactor(
    x: number,
    y: number,
    velocityX: number,
    velocityY: number,
    settings: PaintCanvasAdvectionSettings,
): number {
    const speed = Math.hypot(velocityX, velocityY);
    if (settings.strokeJitter === 0 || speed === 0) return 1;
    // Unit vector across the motion (the motion direction turned by 90 degrees).
    const acrossX = -velocityY / speed;
    const acrossY = velocityX / speed;
    const across = ((x + 0.5) * acrossX + (y + 0.5) * acrossY) / settings.strokeWidth;
    const noise = seededValueNoise1D(across, settings.seed, kStrokeStream);
    return 1 + settings.strokeJitter * (2 * noise - 1);
}

/** Re-injection share r in [0, 1] before the reset and boundary overrides; see the file comment (step 4). */
export function paintInjectionShare(displacement: number, speedMismatch: number, settings: PaintCanvasAdvectionSettings): number {
    const rate = settings.injectionRate + settings.motionInjection * displacement + settings.disocclusionInjection * speedMismatch;
    return Math.min(Math.max(rate, 0), 1);
}

/** Paint after injecting `share` of the current colour; exact at both ends (share 0 keeps, share 1 repaints). */
export function injectPaint(advected: number, current: number, share: number): number {
    return share >= 1 ? current : advected + (current - advected) * share;
}

/** An RGBA32 frame stored row by row, top row first (the layout of a texture readback and of a texture upload). */
export interface PaintFrame {
    readonly width: number;
    readonly height: number;
    readonly data: Float32Array;
}

/** One frame of pass inputs: `src` colour, and the optional motion vectors (rg, frame size) and control flow (rg, any size). */
export interface PaintInputs {
    readonly source: PaintFrame;
    readonly motion?: PaintFrame;
    readonly flow?: PaintFrame;
}

/**
 * CPU reference of the pass over a frame sequence: the same canvas, advection, injection and output, in float64. step()
 * mirrors one execute of the pass; reset() mirrors resetHistory().
 */
export class PaintCanvasReference {
    /** RGBA per texel: paint rgb and the speed it was laid down with. */
    private mCanvas: Float64Array;
    private mHistoryValid = false;

    constructor(
        readonly width: number,
        readonly height: number,
        public settings: PaintCanvasAdvectionSettings,
    ) {
        this.mCanvas = new Float64Array(width * height * 4);
    }

    /** Canvas texel (x, y) after the last step(): paint rgb and stored speed. */
    texel(x: number, y: number): [number, number, number, number] {
        const offset = (y * this.width + x) * 4;
        const canvas = this.mCanvas;
        return [canvas[offset]!, canvas[offset + 1]!, canvas[offset + 2]!, canvas[offset + 3]!];
    }

    /** An empty canvas: the next step() paints the current frame as it is. */
    reset(): void {
        this.mCanvas.fill(0);
        this.mHistoryValid = false;
    }

    /** Advects the canvas, injects `inputs.source` (same size) and returns the pass output. */
    step(inputs: PaintInputs): PaintFrame {
        const { source } = inputs;
        if (source.width !== this.width || source.height !== this.height) throw new Error("PaintCanvasReference: frame size changed");
        const settings = this.settings;
        const next = new Float64Array(this.mCanvas.length);
        const output = new Float32Array(source.data.length);
        for (let y = 0; y < this.height; y++) {
            for (let x = 0; x < this.width; x++) {
                const offset = (y * this.width + x) * 4;
                const [velocityX, velocityY] = this.velocity(inputs, x, y);
                const speed = Math.hypot(velocityX, velocityY);
                const bristle = paintStrokeFactor(x, y, velocityX, velocityY, settings);
                const displacementX = settings.stepScale * bristle * velocityX;
                const displacementY = settings.stepScale * bristle * velocityY;
                const sourceX = x + 0.5 - displacementX;
                const sourceY = y + 0.5 - displacementY;
                const offCanvas = sourceX < 0 || sourceY < 0 || sourceX > this.width || sourceY > this.height;
                const arriving = this.sampleBilinear(sourceX - 0.5, sourceY - 0.5);
                let share = paintInjectionShare(Math.hypot(displacementX, displacementY), Math.abs(speed - arriving[3]), settings);
                if (!this.mHistoryValid || (offCanvas && settings.boundary === CanvasBoundary.Reinject)) share = 1;
                for (let channel = 0; channel < 3; channel++) {
                    const live = source.data[offset + channel]!;
                    const paint = injectPaint(arriving[channel]!, live, share);
                    next[offset + channel] = paint;
                    output[offset + channel] = settings.strength === 0 ? live : paint * settings.strength + live * (1 - settings.strength);
                }
                next[offset + 3] = speed;
                output[offset + 3] = source.data[offset + 3]!;
            }
        }
        this.mCanvas = next;
        this.mHistoryValid = true;
        return { width: this.width, height: this.height, data: output };
    }

    /** Forward velocity in pixels per frame at pixel (x, y): -mvec plus the weighted control flow. */
    private velocity(inputs: PaintInputs, x: number, y: number): [number, number] {
        let velocityX = 0;
        let velocityY = 0;
        if (inputs.motion) {
            const offset = (y * this.width + x) * 4;
            velocityX -= inputs.motion.data[offset]! * this.width;
            velocityY -= inputs.motion.data[offset + 1]! * this.height;
        }
        if (inputs.flow) {
            const flow = inputs.flow;
            // Nearest texel by UV, so a control field of any size covers the frame.
            const flowX = Math.min(Math.floor(((x + 0.5) / this.width) * flow.width), flow.width - 1);
            const flowY = Math.min(Math.floor(((y + 0.5) / this.height) * flow.height), flow.height - 1);
            const offset = (flowY * flow.width + flowX) * 4;
            velocityX += this.settings.flowWeight * flow.data[offset]! * this.width;
            velocityY += this.settings.flowWeight * flow.data[offset + 1]! * this.height;
        }
        return [velocityX, velocityY];
    }

    /** Bilinear read of the canvas at texel coordinates (texel centres on integers), edges clamped. */
    private sampleBilinear(texelX: number, texelY: number): [number, number, number, number] {
        const left = Math.floor(texelX);
        const top = Math.floor(texelY);
        const fractionX = texelX - left;
        const fractionY = texelY - top;
        const column0 = clampIndex(left, this.width);
        const column1 = clampIndex(left + 1, this.width);
        const row0 = clampIndex(top, this.height);
        const row1 = clampIndex(top + 1, this.height);
        const result: [number, number, number, number] = [0, 0, 0, 0];
        for (let channel = 0; channel < 4; channel++) {
            const read = (column: number, row: number): number => this.mCanvas[(row * this.width + column) * 4 + channel]!;
            const upper = read(column0, row0) + (read(column1, row0) - read(column0, row0)) * fractionX;
            const lower = read(column0, row1) + (read(column1, row1) - read(column0, row1)) * fractionX;
            result[channel] = upper + (lower - upper) * fractionY;
        }
        return result;
    }
}

function clampIndex(index: number, size: number): number {
    return Math.min(Math.max(index, 0), size - 1);
}
