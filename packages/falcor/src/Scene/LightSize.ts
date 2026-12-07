/**
 * The one definition of light size (A401): point/spot `radius` (scene units, metres) and sun `angularDiameterDeg` (degrees, the FULL
 * angle, Blender's sun angle). Defaults, ranges, the degree/radian conversions and the RangeError checks live here and nowhere else:
 * SceneLight, the importers, the pyscene bridge and any light-edit node import them.
 *
 * Both sizes default to 0 (glTF punctual lights are zero size). A Blender (COMPAT) import has radius 0 and a sun of 0.526 degrees, so a
 * graph that must match it sets `kCompatSunAngularDiameterDeg`.
 */

/** Default radius of a point/spot light: a delta light. */
export const kDefaultLightRadius = 0;
/** Default angular diameter of a Directional light, degrees: a delta light. */
export const kDefaultSunAngularDiameterDeg = 0;
/** Blender 4.4's sun angle (`bpy.data.lights.new`, kept by the glTF importer), degrees: what a COMPAT oracle graph sets. */
export const kCompatSunAngularDiameterDeg = 0.526;
/** Angular diameter of a DistantLight that was given none (Falcor's DistantLight constructor), degrees. */
export const kDistantDefaultAngularDiameterDeg = 0.53;
/** A sun cannot span more than the hemisphere: the full angle is below 180 degrees. */
export const kMaxAngularDiameterDeg = 180;

const kDegToRad = Math.PI / 180;

/** `radius` must be a finite number >= 0 (undefined stays undefined). */
export function checkLightRadius(radius: number | undefined, name = "radius"): number | undefined {
    if (radius === undefined) return undefined;
    if (typeof radius !== "number" || !Number.isFinite(radius) || radius < 0) throw new RangeError(`Light ${name} must be a finite number >= 0, got ${String(radius)}`);
    return radius;
}

/** `angularDiameterDeg` must be a finite number in [0, 180) (undefined stays undefined). */
export function checkAngularDiameterDeg(deg: number | undefined, name = "angularDiameterDeg"): number | undefined {
    if (deg === undefined) return undefined;
    if (typeof deg !== "number" || !Number.isFinite(deg) || deg < 0 || deg >= kMaxAngularDiameterDeg) {
        throw new RangeError(`Light ${name} must be a finite number in [0, ${kMaxAngularDiameterDeg}) degrees, got ${String(deg)}`);
    }
    return deg;
}

/** Half-angle in radians of a sun with the given full angular diameter in degrees (the angle the shaders cone-sample). */
export function angularDiameterDegToHalfAngleRad(deg: number): number {
    return 0.5 * deg * kDegToRad;
}

/** Full angular diameter in degrees of a sun with the given half-angle in radians. */
export function halfAngleRadToAngularDiameterDeg(rad: number): number {
    return (2 * rad) / kDegToRad;
}
