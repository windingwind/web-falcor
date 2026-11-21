/**
 * Item-driver deformation hook (v2r-stack/4): installs a per-frame scene deformation (the ConsistentDeformationStage,
 * H07, through the WorldBend preset, N03) for each rendered sample, before the scene is posed.
 *
 * A sample's `deformation` field describes the fold as a pure function of shot time: WorldBend properties (pivot,
 * direction, up, angleDeg, bendLength, side, region, band) and an optional angle curve. The driver evaluates it at the
 * sample's explicit time and at its explicit previous time, so the current and previous deformed geometry (and with it
 * the motion vectors) depend only on the request, never on render order: a cold render of a frame is bitwise equal to
 * the same frame inside a clip. A sample without the field renders without a stage; the hook removes a stage it
 * installed before such a sample and at the end or start of a sequence, so one item's fold never leaks into the next.
 */
import { CurveInterpolation, Properties, ScalarCurve, type PropertyValue, type Scene } from "@web-falcor/falcor";
import { WorldBend } from "@web-falcor/render-passes";

/** One angle key of an item deformation: degrees at shot time `time` (seconds). */
export interface ItemDeformationKey {
    time: number;
    value: number;
}

/** The fold angle over shot time; overrides `bend.angleDeg` when present. */
export interface ItemDeformationCurve {
    keys: ItemDeformationKey[];
    /** Key interpolation by name; default "Linear". */
    interpolation?: "Step" | "Linear" | "CubicHermite";
}

/** The `deformation` field of a stepSeq frame or a run() still. */
export interface ItemDeformation {
    /** WorldBend properties (docs/world-bend.md); absent ones keep the preset defaults. */
    bend: Record<string, PropertyValue>;
    angleCurve?: ItemDeformationCurve;
    /** Shot time the deformation is evaluated at; defaults to the frame's scene time. */
    time?: number;
    /** Shot time of the previous rendered sample (the motion-vector reference); defaults to `time` (no fold motion). */
    previousTime?: number;
}

// Scenes whose current stage was installed by this hook (the hook only removes what it installed).
const kHookStages = new WeakSet<Scene>();

/** The validated WorldBend preset of a request; throws with the reason on any invalid property or key. */
export function parseItemDeformation(request: ItemDeformation): WorldBend {
    if (typeof request !== "object" || request === null || typeof request.bend !== "object" || request.bend === null) {
        throw new Error("deformation needs a 'bend' object of WorldBend properties.");
    }
    const preset = new WorldBend(new Properties({ ...request.bend }));
    if (request.angleCurve !== undefined) {
        const { keys, interpolation = "Linear" } = request.angleCurve;
        if (!Array.isArray(keys) || keys.length === 0) throw new Error("deformation.angleCurve needs at least one key.");
        const mode = CurveInterpolation[interpolation];
        if (mode === undefined)
            throw new Error(`deformation.angleCurve.interpolation must be Step, Linear or CubicHermite; got ${interpolation}.`);
        preset.setAngleCurve(
            new ScalarCurve(
                keys.map((key) => ({ time: key.time, value: key.value })),
                mode,
            ),
        );
    }
    return preset;
}

/**
 * Installs the request's stage on the scene for a sample at `frameTime`; it takes effect at the scene's next
 * animate(). Returns the evaluated angles (degrees) for the frame record.
 */
export function installItemDeformation(
    scene: Scene,
    request: ItemDeformation,
    frameTime: number,
): { time: number; previousTime: number; angleDeg: number; previousAngleDeg: number } {
    const preset = parseItemDeformation(request);
    const time = request.time ?? frameTime;
    const previousTime = request.previousTime ?? time;
    if (!Number.isFinite(time) || !Number.isFinite(previousTime)) throw new Error("deformation times must be finite.");
    preset.applyTo(scene, time, previousTime);
    kHookStages.add(scene);
    return { time, previousTime, angleDeg: preset.angleAt(time), previousAngleDeg: preset.angleAt(previousTime) };
}

/** Removes a stage this hook installed (null stage: the scene renders undeformed, bit for bit like no stage). */
export function clearItemDeformation(scene: Scene | null): boolean {
    if (!scene || !kHookStages.has(scene)) return false;
    scene.setDeformationStage(null);
    kHookStages.delete(scene);
    return true;
}
