/**
 * CharcoalErasure model: the settings of the CharcoalErasure pass, their validation, and a CPU reference of
 * CharcoalErasure.cs.slang and CharcoalPaper.slang (same formulas in float64), used by the tests to check exact values.
 *
 * The effect follows how William Kentridge made Drawings for Projection (1989-2003): one charcoal drawing is
 * photographed, partly erased and redrawn for every frame, so whatever moves leaves a grey "smoky wake" of
 * imperfectly erased charcoal that fades while the new drawing is made on top of it.
 *
 * Per pixel and frame (all densities in [0, 1], 0 = bare paper, 1 = solid charcoal):
 *  1. tone      t = sRGB encoding of the Rec. 709 luminance of `src` (as GradientMap), so mid grey reads as mid grey;
 *  2. pressure  p = saturate(pressure * curve(1 - t)) with the named PressureCurve and `contrast`;
 *  3. deposit   D = saturate(p * (1 + g) - g * (1 - tooth)) with g = grainStrength and tooth the paper's tooth
 *               (CharcoalPaper: two octaves of 2D value noise on H09 seeded hashes, fixed to the screen like the sheet
 *               under Kentridge's rostrum camera). Light pressure only catches the peaks of the tooth; p = 0 leaves the
 *               paper bare and p = 1 fills it solid for any tooth, so grain never changes the darkest and lightest tones;
 *  4. canvas    the pass keeps two densities from the previous redraw: the drawing D' and the ghost G'. A redraw
 *               erases what left the drawing, max(D' - D, 0), imperfectly, and ages the older ghosts:
 *                   G = over(retention * smudge(G'), residual * max(D' - D, 0)),
 *               with residual = 1 - erasureEfficiency, retention = 1 - ghostDecay and over(a, b) = a + b (1 - a) (two
 *               layers of partial charcoal coverage). smudge() mixes in a 3 x 3 binomial blur by `smudge`;
 *  5. output    density = over(D, G): the new marks are drawn over the ghosts; colour = lerp(paperColour,
 *               charcoalColour, density), blended over `src` by `strength`; alpha is `src` alpha.
 * A ghost created at erasure therefore holds residual * erased and is multiplied by retention at every later redraw,
 * (1 - erasureEfficiency) * (1 - ghostDecay)^k after k redraws, until smudging or new erasure reaches it.
 *
 * redrawInterval N > 1 redraws only on frames whose index since the last reset is a multiple of N and holds the
 * canvas (no erasure, no decay) in between, like animating "on Ns". Frame counts, never wall-clock time, drive the
 * canvas, so a given seed and frame sequence always produce the same images.
 */

import { seededHash, seededUniform, type PropertyValue } from "@web-falcor/falcor";
import type { PropertyReader, Vector3 } from "../Utils/PropertyReader.js";

/** How darkness (1 - tone) maps to charcoal pressure before the `pressure` gain. Values mirror kCurve* in the shader. */
export enum PressureCurve {
    /** curve(d) = d; `contrast` is ignored. */
    Linear = 0,
    /** curve(d) = d^contrast: above 1 only the darker tones receive marks, below 1 the light tones fill in. */
    Gamma = 1,
    /** curve(d) = d^c / (d^c + (1 - d)^c) with c = contrast: an S-curve about mid grey, steeper for larger contrast. */
    Sigmoid = 2,
}

/** Settings of the CharcoalErasure pass (the pass properties). Colours are linear RGB. */
export interface CharcoalErasureSettings {
    /** Blend of the charcoal image over `src`; 0 returns `src` bit for bit (the canvas keeps updating). */
    readonly strength: number;
    /** Gain from darkness to charcoal pressure; above 1 darkens and saturates the mid tones. */
    readonly pressure: number;
    readonly pressureCurve: PressureCurve;
    /** Exponent of the Gamma and Sigmoid curves (1 = linear). */
    readonly contrast: number;
    /** Size of one paper-tooth noise cell in pixels (the coarse octave; the fine octave is half of it). */
    readonly grainScale: number;
    /** How much the tooth gates deposition: 0 gives even tone, 1 lets light pressure mark only the tooth's peaks. */
    readonly grainStrength: number;
    /** Share of the charcoal that a redraw removes where marks leave the drawing; 1 erases cleanly, without ghosts. */
    readonly erasureEfficiency: number;
    /** Share of ghost density lost at each redraw; 0 keeps ghosts until they are drawn over or smudged away. */
    readonly ghostDecay: number;
    /** Weight of the 3 x 3 binomial blur mixed into the ghosts at each redraw (0 = no smudging). */
    readonly smudge: number;
    /** Redraw every N frames and hold the canvas in between (1 = redraw every frame). */
    readonly redrawInterval: number;
    /** Paper-tooth noise seed (uint32). */
    readonly seed: number;
    readonly paperColour: Vector3;
    readonly charcoalColour: Vector3;
}

/**
 * Defaults: a Kentridge-like sheet. The tooth cell of 3 px reads as paper grain at 1080p; a 0.75 erasure efficiency and
 * 3% decay per redraw leave a ghost of 25% density that halves in about 23 frames (about a second at 24 fps), long
 * enough to see the wake trail behind a walking figure. The paper is a warm off-white (sRGB 236, 228, 212) and the
 * charcoal a near-black (sRGB 30, 29, 31), both picked by eye and converted to linear RGB.
 */
export const kDefaultCharcoalErasure: CharcoalErasureSettings = Object.freeze({
    strength: 1,
    pressure: 1,
    pressureCurve: PressureCurve.Sigmoid,
    contrast: 1.5,
    grainScale: 3,
    grainStrength: 0.6,
    erasureEfficiency: 0.75,
    ghostDecay: 0.03,
    smudge: 0.25,
    redrawInterval: 1,
    seed: 0,
    paperColour: [0.84, 0.78, 0.66] as Vector3,
    charcoalColour: [0.015, 0.014, 0.016] as Vector3,
});

// ---- property ranges ----

// Pressure 2 already saturates every tone darker than 75% grey (linear curve); more is a flat fill.
const kMaximumPressure = 2;
// Exponents from 1/4 to 4 span a flat wash to a near-binary threshold.
const kMinimumContrast = 0.25;
const kMaximumContrast = 4;
// One pixel is the finest tooth the screen can show; 64-pixel cells are mottling rather than grain.
const kMinimumGrainScale = 1;
const kMaximumGrainScale = 64;
// Two seconds at 12 fps: longer holds stop reading as animation.
const kMaximumRedrawInterval = 24;
const kMaximumSeed = 0xffffffff;

// ---- shared model constants (mirrored in the shaders) ----

// Rec. 709 luminance weights, as GradientMap.
const kLuminanceWeights: Vector3 = [0.2126, 0.7152, 0.0722];
// The paper tooth sums a coarse and a fine octave; the coarse one dominates so the cell size stays readable.
// Mirrors kCoarseToothWeight / kFineToothWeight in CharcoalPaper.slang.
const kCoarseToothWeight = 2 / 3;
const kFineToothWeight = 1 / 3;
// Independent H09 streams of the two octaves and the per-row hash. Mirrors kTooth*Stream in CharcoalPaper.slang.
const kToothCoarseStream = 1;
const kToothFineStream = 2;
// 3 x 3 binomial kernel [1 2 1]^T [1 2 1] / 16: the smallest separable blur, one pixel of reach per redraw.
const kSmudgeKernel: readonly number[] = [1 / 16, 2 / 16, 1 / 16, 2 / 16, 4 / 16, 2 / 16, 1 / 16, 2 / 16, 1 / 16];

/** Reads every CharcoalErasure property present in `reader`; the caller assigns the result only if all are valid. */
export function readCharcoalErasureSettings(reader: PropertyReader, current: CharcoalErasureSettings): CharcoalErasureSettings {
    return {
        strength: reader.number("strength", current.strength, 0, 1),
        pressure: reader.number("pressure", current.pressure, 0, kMaximumPressure),
        pressureCurve: reader.enumeration("pressureCurve", current.pressureCurve, PressureCurve),
        contrast: reader.number("contrast", current.contrast, kMinimumContrast, kMaximumContrast),
        grainScale: reader.number("grainScale", current.grainScale, kMinimumGrainScale, kMaximumGrainScale),
        grainStrength: reader.number("grainStrength", current.grainStrength, 0, 1),
        erasureEfficiency: reader.number("erasureEfficiency", current.erasureEfficiency, 0, 1),
        ghostDecay: reader.number("ghostDecay", current.ghostDecay, 0, 1),
        smudge: reader.number("smudge", current.smudge, 0, 1),
        redrawInterval: reader.integer("redrawInterval", current.redrawInterval, 1, kMaximumRedrawInterval),
        seed: reader.integer("seed", current.seed, 0, kMaximumSeed),
        paperColour: reader.vector3("paperColour", current.paperColour, 0, 1),
        charcoalColour: reader.vector3("charcoalColour", current.charcoalColour, 0, 1),
    };
}

/** The settings as pass properties (owned arrays, enums by name); reading them back is a no-op. */
export function charcoalErasureProperties(settings: CharcoalErasureSettings): Record<string, PropertyValue> {
    return {
        strength: settings.strength,
        pressure: settings.pressure,
        pressureCurve: PressureCurve[settings.pressureCurve]!,
        contrast: settings.contrast,
        grainScale: settings.grainScale,
        grainStrength: settings.grainStrength,
        erasureEfficiency: settings.erasureEfficiency,
        ghostDecay: settings.ghostDecay,
        smudge: settings.smudge,
        redrawInterval: settings.redrawInterval,
        seed: settings.seed,
        paperColour: [...settings.paperColour],
        charcoalColour: [...settings.charcoalColour],
    };
}

/** True on frames that redraw the canvas; `frameIndex` counts frames since the last reset (0 always redraws). */
export function isRedrawFrame(frameIndex: number, redrawInterval: number): boolean {
    return frameIndex % redrawInterval === 0;
}

/** Perceptual tone in [0, 1]: the sRGB encoding of the Rec. 709 luminance, clamped to [0, 1]. */
export function charcoalTone(red: number, green: number, blue: number): number {
    const luminance = kLuminanceWeights[0] * red + kLuminanceWeights[1] * green + kLuminanceWeights[2] * blue;
    return encodeSrgb(Math.min(Math.max(luminance, 0), 1));
}

/** Charcoal pressure in [0, 1] for a tone: saturate(pressure * curve(1 - tone)). */
export function charcoalPressure(tone: number, settings: CharcoalErasureSettings): number {
    const darkness = 1 - tone;
    return saturate(settings.pressure * pressureCurve(darkness, settings.pressureCurve, settings.contrast));
}

/** The named pressure curve on darkness in [0, 1]; every curve maps 0 to 0 and 1 to 1. */
export function pressureCurve(darkness: number, curve: PressureCurve, contrast: number): number {
    // The endpoints are exact without pow(0, c), which shader languages leave loosely specified.
    if (darkness <= 0) return 0;
    if (darkness >= 1) return 1;
    switch (curve) {
        case PressureCurve.Linear:
            return darkness;
        case PressureCurve.Gamma:
            return Math.pow(darkness, contrast);
        case PressureCurve.Sigmoid: {
            const dark = Math.pow(darkness, contrast);
            const light = Math.pow(1 - darkness, contrast);
            return dark / (dark + light);
        }
    }
}

/**
 * Height of the paper's tooth in [0, 1) at pixel (x, y): two octaves (cells of grainScale and grainScale / 2 pixels)
 * of smooth 2D value noise. Lattice values are H09 seeded uniforms addressed by (seed, row hash, column).
 */
export function paperTooth(x: number, y: number, grainScale: number, seed: number): number {
    const u = (x + 0.5) / grainScale;
    const v = (y + 0.5) / grainScale;
    return (
        kCoarseToothWeight * valueNoise2D(u, v, seed, kToothCoarseStream) +
        kFineToothWeight * valueNoise2D(2 * u, 2 * v, seed, kToothFineStream)
    );
}

/** Charcoal density deposited by `pressure` on paper of the given tooth height; see the file comment (step 3). */
export function charcoalDeposit(pressure: number, tooth: number, grainStrength: number): number {
    return saturate(pressure * (1 + grainStrength) - grainStrength * (1 - tooth));
}

/** Coverage of two stacked layers of partial charcoal (each in [0, 1]); a solid top layer gives exactly 1. */
export function overDensity(top: number, bottom: number): number {
    return top + bottom * (1 - top);
}

/** The two densities the canvas keeps per pixel between redraws. */
export interface CanvasTexel {
    /** Density of the current drawing (the last redraw's deposit). */
    readonly drawing: number;
    /** Density of the imperfectly erased charcoal under it. */
    readonly ghost: number;
}

/**
 * One redraw of one canvas texel: `previous` is the texel before the redraw with its ghost already smudged, `deposit` the
 * new drawing's density. Charcoal that left the drawing is erased down to (1 - erasureEfficiency) of itself and stacked
 * on the older ghosts, which keep (1 - ghostDecay) of their density.
 */
export function redrawCanvasTexel(previous: CanvasTexel, deposit: number, settings: CharcoalErasureSettings): CanvasTexel {
    const erased = Math.max(previous.drawing - deposit, 0);
    const agedGhost = (1 - settings.ghostDecay) * previous.ghost;
    return { drawing: deposit, ghost: overDensity(agedGhost, (1 - settings.erasureEfficiency) * erased) };
}

/** Visible charcoal density of a texel: the drawing over its ghosts. */
export function canvasDensity(texel: CanvasTexel): number {
    return overDensity(texel.drawing, texel.ghost);
}

/** An RGBA32 frame stored row by row, top row first (the layout of a texture readback). */
export interface CharcoalFrame {
    readonly width: number;
    readonly height: number;
    readonly data: Float32Array;
}

/**
 * CPU reference of the pass over a frame sequence: the same canvas, redraw cadence and output, in float64. step()
 * mirrors one execute of the pass; reset() mirrors resetHistory().
 */
export class CharcoalCanvasReference {
    private mDrawing: Float64Array;
    private mGhost: Float64Array;
    private mFrameIndex = 0;

    constructor(
        readonly width: number,
        readonly height: number,
        public settings: CharcoalErasureSettings,
    ) {
        this.mDrawing = new Float64Array(width * height);
        this.mGhost = new Float64Array(width * height);
    }

    /** Frames since the last reset that step() has rendered. */
    get frameIndex(): number {
        return this.mFrameIndex;
    }

    /** Texel (x, y) of the canvas after the last step(). */
    texel(x: number, y: number): CanvasTexel {
        const index = y * this.width + x;
        return { drawing: this.mDrawing[index]!, ghost: this.mGhost[index]! };
    }

    /** A clean sheet: the next step() is frame 0 and draws without ghosts. */
    reset(): void {
        this.mDrawing.fill(0);
        this.mGhost.fill(0);
        this.mFrameIndex = 0;
    }

    /** Renders one frame of `source` (same size) and returns the pass output. */
    step(source: CharcoalFrame): CharcoalFrame {
        if (source.width !== this.width || source.height !== this.height) throw new Error("CharcoalCanvasReference: frame size changed");
        // Frame 0 always redraws, so a held frame always has a canvas to show.
        if (isRedrawFrame(this.mFrameIndex, this.settings.redrawInterval)) this.redraw(source);
        this.mFrameIndex++;
        return this.compose(source);
    }

    /** Erase, age, smudge and redraw every texel from the previous canvas. */
    private redraw(source: CharcoalFrame): void {
        const settings = this.settings;
        const drawing = new Float64Array(this.mDrawing.length);
        const ghost = new Float64Array(this.mGhost.length);
        for (let y = 0; y < this.height; y++) {
            for (let x = 0; x < this.width; x++) {
                const index = y * this.width + x;
                const offset = index * 4;
                const tone = charcoalTone(source.data[offset]!, source.data[offset + 1]!, source.data[offset + 2]!);
                const tooth = paperTooth(x, y, settings.grainScale, settings.seed);
                const deposit = charcoalDeposit(charcoalPressure(tone, settings), tooth, settings.grainStrength);
                const previous = { drawing: this.mDrawing[index]!, ghost: this.smudgedGhost(x, y) };
                const next = redrawCanvasTexel(previous, deposit, settings);
                drawing[index] = next.drawing;
                ghost[index] = next.ghost;
            }
        }
        this.mDrawing = drawing;
        this.mGhost = ghost;
    }

    /** The previous ghost at (x, y) with `smudge` of the 3 x 3 binomial blur mixed in; edges clamp. */
    private smudgedGhost(x: number, y: number): number {
        const center = this.mGhost[y * this.width + x]!;
        if (this.settings.smudge === 0) return center;
        let blurred = 0;
        for (let dy = -1; dy <= 1; dy++) {
            for (let dx = -1; dx <= 1; dx++) {
                const sampleX = Math.min(Math.max(x + dx, 0), this.width - 1);
                const sampleY = Math.min(Math.max(y + dy, 0), this.height - 1);
                blurred += kSmudgeKernel[(dy + 1) * 3 + dx + 1]! * this.mGhost[sampleY * this.width + sampleX]!;
            }
        }
        return center + (blurred - center) * this.settings.smudge;
    }

    /** The output colour of the current canvas, blended over `source` by strength. */
    private compose(source: CharcoalFrame): CharcoalFrame {
        const settings = this.settings;
        const data = new Float32Array(source.data.length);
        for (let index = 0; index < this.width * this.height; index++) {
            const offset = index * 4;
            const density = overDensity(this.mDrawing[index]!, this.mGhost[index]!);
            for (let channel = 0; channel < 3; channel++) {
                const paper = settings.paperColour[channel]!;
                const charcoal = paper + (settings.charcoalColour[channel]! - paper) * density;
                const live = source.data[offset + channel]!;
                data[offset + channel] = settings.strength === 0 ? live : charcoal * settings.strength + live * (1 - settings.strength);
            }
            data[offset + 3] = source.data[offset + 3]!;
        }
        return { width: this.width, height: this.height, data };
    }
}

/** Smooth (smoothstep-weighted bilinear) value noise on the integer lattice; positions must be nonnegative. */
function valueNoise2D(u: number, v: number, seed: number, stream: number): number {
    const column = Math.floor(u);
    const row = Math.floor(v);
    const weightU = smoothstepWeight(u - column);
    const weightV = smoothstepWeight(v - row);
    const lattice = (dx: number, dy: number): number => latticeValue(column + dx, row + dy, seed, stream);
    const top = lattice(0, 0) + (lattice(1, 0) - lattice(0, 0)) * weightU;
    const bottom = lattice(0, 1) + (lattice(1, 1) - lattice(0, 1)) * weightU;
    return top + (bottom - top) * weightV;
}

/** Seeded uniform of a lattice point: the row hash becomes the seed of the column's sample. */
function latticeValue(column: number, row: number, seed: number, stream: number): number {
    return seededUniform(seededHash(seed, row >>> 0, stream), column >>> 0, stream);
}

function smoothstepWeight(fraction: number): number {
    return fraction * fraction * (3 - 2 * fraction);
}

/** The sRGB transfer function (IEC 61966-2-1), as GradientMap's encodeSrgb. */
function encodeSrgb(linear: number): number {
    return linear <= 0.0031308 ? 12.92 * linear : 1.055 * Math.pow(linear, 1 / 2.4) - 0.055;
}

function saturate(value: number): number {
    return Math.min(Math.max(value, 0), 1);
}
