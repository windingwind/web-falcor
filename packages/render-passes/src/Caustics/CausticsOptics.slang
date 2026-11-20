/**
 * Dielectric interface optics of the caustic photons: Snell refraction and the exact unpolarised Fresnel reflectance.
 * The formulas and conventions are GlassOptics.ts' (refractDirection, fresnelDielectric), the CPU reference that
 * GlassRefraction.cs.slang also mirrors; they live in this module so the photon kernel can import them without
 * touching the glass kernel. `normal` faces the incident side; `eta` = n_incident / n_transmitted.
 */

/**
 * Refraction at an interface; false under total internal reflection. eta exactly 1 passes the ray through unchanged
 * (no square-root round trip), as in GlassOptics.refractDirection.
 */
bool refractDirection(const float3 incident, const float3 normal, const float eta, out float3 transmitted)
{
    transmitted = incident;
    if (eta == 1.f) return true;
    const float cosIncident = -dot(incident, normal);
    const float sinTransmittedSquared = eta * eta * (1.f - cosIncident * cosIncident);
    if (sinTransmittedSquared > 1.f) return false;
    const float cosTransmitted = sqrt(1.f - sinTransmittedSquared);
    transmitted = eta * incident + (eta * cosIncident - cosTransmitted) * normal;
    return true;
}

/** Exact unpolarised Fresnel reflectance; 1 under total internal reflection, 0 for an index-matched interface. */
float fresnelDielectric(const float cosIncident, const float eta)
{
    if (eta == 1.f) return 0.f;
    const float sinTransmittedSquared = eta * eta * (1.f - cosIncident * cosIncident);
    if (sinTransmittedSquared >= 1.f) return 1.f;
    const float cosTransmitted = sqrt(1.f - sinTransmittedSquared);
    const float senkrecht = (eta * cosIncident - cosTransmitted) / (eta * cosIncident + cosTransmitted);
    const float parallel = (eta * cosTransmitted - cosIncident) / (eta * cosTransmitted + cosIncident);
    return 0.5f * (senkrecht * senkrecht + parallel * parallel);
}
