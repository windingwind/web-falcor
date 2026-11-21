/**
 * WorldBend: the Inception-style fold of a city (N03), a scene preset on the ConsistentDeformationStage (H07).
 *
 * The street ahead of a pivot rolls up onto a cylinder and continues as a wall, or over the viewer's head for angles
 * beyond 90 degrees, as in the Paris fold of Inception (2010). This is real geometry, not a screen-space warp: the
 * preset turns its parameters into a BendDeformation (docs/consistent-deformation-stage.md) and installs it on the
 * scene, so occlusion under camera motion, shadow maps, ray-traced passes and motion vectors all follow the folded
 * city. See docs/world-bend.md.
 *
 * The fold angle is either the constant `angleDeg` property or, when set, an authored ScalarCurve over shot time
 * (H01). Time is explicit: `applyTo(scene, time, previousTime)` installs the deformations of both times, so motion
 * vectors depend on the two times only, and a camera cut passes the same time twice. Property updates are atomic.
 */

import {
    BendDeformation,
    BendRegion,
    BendSide,
    DeformationStage,
    Properties,
    float3,
    type ScalarCurve,
    type Scene,
} from "@web-falcor/falcor";
import { PropertyReader, type Vector3 } from "../Utils/PropertyReader.js";

// Property names (graph scripts and getProperties use them).
const kAngleDeg = "angleDeg";
const kBendLength = "bendLength";
const kPivot = "pivot";
const kDirection = "direction";
const kUp = "up";
const kSide = "side";
const kRegion = "region";
const kBandHalfWidth = "bandHalfWidth";
const kBandFalloff = "bandFalloff";

// A full roll; the BendDeformation limit, in degrees.
const kMaximumAngleDeg = 360;
// World-unit limit of BendDeformation (rejects unit mistakes such as millimetres).
const kMaximumLength = 1e6;
// A quarter fold over 10 units (radius 6.4): taller than typical street buildings, so the defaults do not fold through them.
const kDefaultAngleDeg = 90;
const kDefaultBendLength = 10;

/** The fold preset; see the file comment. */
export class WorldBend {
    /** Name used in error messages. */
    static readonly kTypeName = "WorldBend";

    private mAngleDeg = kDefaultAngleDeg;
    private mBendLength = kDefaultBendLength;
    private mPivot: Vector3 = [0, 0, 0];
    private mDirection: Vector3 = [0, 0, -1];
    private mUp: Vector3 = [0, 1, 0];
    private mSide = BendSide.Positive;
    private mRegion = BendRegion.Unbounded;
    private mBandHalfWidth = 5;
    private mBandFalloff = 2;
    /** Fold angle in degrees over shot time in seconds; overrides angleDeg when set. */
    private mAngleCurve: ScalarCurve | null = null;

    constructor(properties: Properties = new Properties()) {
        this.setProperties(properties);
    }

    /**
     * Applies a batch of property updates atomically: every value is validated (including the frame of direction and
     * up) before any is assigned, so a rejected update leaves the preset unchanged. Absent properties keep their value.
     */
    setProperties(properties: Properties): void {
        const reader = new PropertyReader(WorldBend.kTypeName, properties);
        const angleDeg = reader.number(kAngleDeg, this.mAngleDeg, -kMaximumAngleDeg, kMaximumAngleDeg);
        const bendLength = reader.number(kBendLength, this.mBendLength, 0, kMaximumLength);
        const pivot = reader.vector3(kPivot, this.mPivot, -kMaximumLength, kMaximumLength);
        const direction = reader.vector3(kDirection, this.mDirection, -kMaximumLength, kMaximumLength);
        const up = reader.vector3(kUp, this.mUp, -kMaximumLength, kMaximumLength);
        const side = reader.enumeration(kSide, this.mSide, BendSide);
        const region = reader.enumeration(kRegion, this.mRegion, BendRegion);
        const bandHalfWidth = reader.number(kBandHalfWidth, this.mBandHalfWidth, 0, kMaximumLength);
        const bandFalloff = reader.number(kBandFalloff, this.mBandFalloff, 0, kMaximumLength);
        reader.rejectUnknown();
        if (bendLength === 0) throw new Error(`${WorldBend.kTypeName}: property '${kBendLength}' must be greater than 0`);
        // The deformation checks what the reader cannot: a non-zero direction and an up side not parallel to it.
        try {
            BendDeformation.create({ ...bendFrame(pivot, direction, up), angle: 0, bendLength, side, region, bandHalfWidth, bandFalloff });
        } catch (error) {
            throw new Error(`${WorldBend.kTypeName}: ${(error as Error).message.replace(/^BendDeformation: /, "")}`);
        }
        this.mAngleDeg = angleDeg;
        this.mBendLength = bendLength;
        this.mPivot = pivot;
        this.mDirection = direction;
        this.mUp = up;
        this.mSide = side;
        this.mRegion = region;
        this.mBandHalfWidth = bandHalfWidth;
        this.mBandFalloff = bandFalloff;
    }

    /** The current properties, enums by name (the form setProperties and graph scripts accept). */
    getProperties(): Properties {
        return new Properties({
            [kAngleDeg]: this.mAngleDeg,
            [kBendLength]: this.mBendLength,
            [kPivot]: [...this.mPivot],
            [kDirection]: [...this.mDirection],
            [kUp]: [...this.mUp],
            [kSide]: BendSide[this.mSide]!,
            [kRegion]: BendRegion[this.mRegion]!,
            [kBandHalfWidth]: this.mBandHalfWidth,
            [kBandFalloff]: this.mBandFalloff,
        });
    }

    /**
     * Animates the fold angle: `curve` gives degrees over shot time in seconds (e.g. a fold that opens over a shot);
     * null returns to the constant angleDeg. Values outside [-360, 360] are rejected when a time is sampled.
     */
    setAngleCurve(curve: ScalarCurve | null): void {
        this.mAngleCurve = curve;
    }

    /** The fold angle in degrees at shot time `time` (seconds). */
    angleAt(time: number): number {
        if (!Number.isFinite(time)) throw new Error(`${WorldBend.kTypeName}: time must be finite, got ${time}`);
        return this.mAngleCurve ? this.mAngleCurve.sample(time) : this.mAngleDeg;
    }

    /** The bend at shot time `time`. */
    deformationAt(time: number): BendDeformation {
        const angleDeg = this.angleAt(time);
        if (!(Math.abs(angleDeg) <= kMaximumAngleDeg)) {
            throw new Error(`${WorldBend.kTypeName}: the fold angle at time ${time} is ${angleDeg} degrees, outside [-360, 360]`);
        }
        return BendDeformation.create({
            ...bendFrame(this.mPivot, this.mDirection, this.mUp),
            angle: (angleDeg * Math.PI) / 180,
            bendLength: this.mBendLength,
            side: this.mSide,
            region: this.mRegion,
            bandHalfWidth: this.mBandHalfWidth,
            bandFalloff: this.mBandFalloff,
        });
    }

    /** The stage of a frame at `time` whose previous frame was at `previousTime` (equal times: no fold motion, e.g. at a cut). */
    stageAt(time: number, previousTime: number = time): DeformationStage {
        return DeformationStage.create(this.deformationAt(time), this.deformationAt(previousTime));
    }

    /** Installs the fold of `time` / `previousTime` on the scene; it takes effect at the scene's next animate(). */
    applyTo(scene: Scene, time: number, previousTime: number = time): void {
        scene.setDeformationStage(this.stageAt(time, previousTime));
    }
}

/** Pivot, direction and up as BendDeformation vectors. */
function bendFrame(pivot: Vector3, direction: Vector3, up: Vector3): { pivot: float3; direction: float3; up: float3 } {
    return { pivot: new float3(...pivot), direction: new float3(...direction), up: new float3(...up) };
}
