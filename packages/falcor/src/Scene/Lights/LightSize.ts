/**
 * Shared light-size definitions (A223 / A401): point/spot physical radius and sun/distant angular diameter.
 * Used by LightEdit, A401 light-size controls, and scene importers so all paths share one contract.
 */

const kDegToRad = Math.PI / 180;
const kRadToDeg = 180 / Math.PI;

/** Default physical radius (scene units) for point and spot lights (0 = punctual). */
export const kDefaultPunctualLightRadius = 0;

/** Default angular diameter (degrees) for sun / distant lights (0 = sharp directional). */
export const kDefaultSunAngularDiameterDeg = 0;

/** Blender Cycles 4.4 / COMPAT oracle default sun angular diameter (degrees; 0.00918 rad ≈ 0.526 deg). */
export const kCompatSunAngularDiameterDeg = 0.526;

/** Maximum valid sun angular diameter (degrees). */
export const kMaxSunAngularDiameterDeg = 90;

/** Validates a point/spot light physical radius (finite, >= 0). */
export function validatePunctualLightRadius(radius: number): number {
    if (!Number.isFinite(radius) || radius < 0) {
        throw new RangeError(`Light radius must be finite and >= 0, got ${radius}`);
    }
    return radius;
}

/** Validates a sun/distant angular diameter in degrees (finite, in [0, 90]). */
export function validateSunAngularDiameterDeg(angularDiameterDeg: number): number {
    if (!Number.isFinite(angularDiameterDeg) || angularDiameterDeg < 0 || angularDiameterDeg > kMaxSunAngularDiameterDeg) {
        throw new RangeError(`Sun angularDiameterDeg must be finite and in [0, ${kMaxSunAngularDiameterDeg}], got ${angularDiameterDeg}`);
    }
    return angularDiameterDeg;
}

/** Converts sun angular diameter (degrees) to Falcor DistantLight half-angle (radians). */
export function sunAngularDiameterDegToHalfAngleRad(angularDiameterDeg: number): number {
    return 0.5 * validateSunAngularDiameterDeg(angularDiameterDeg) * kDegToRad;
}

/** Converts Falcor DistantLight half-angle (radians) to sun angular diameter (degrees). */
export function sunHalfAngleRadToAngularDiameterDeg(halfAngleRad: number): number {
    if (!Number.isFinite(halfAngleRad) || halfAngleRad < 0) {
        throw new RangeError(`Sun half-angle must be finite and >= 0, got ${halfAngleRad}`);
    }
    return 2 * halfAngleRad * kRadToDeg;
}
