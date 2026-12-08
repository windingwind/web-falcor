/**
 * Participating-media transport for the PathTracer (A355 / D139 P5):
 *  - Multi-GridVolume heterogeneous transport (`USE_GRID_VOLUMES`): union-bounds summed-majorant delta tracking for
 *    free-flight sampling (selecting colliding volume proportional to sigma_t_i / sum(sigma_t)), collision estimator
 *    for multi-volume emission, and ratio / delta tracking for transmittance & visibility.
 *  - Analytical exponential / homogeneous height fog (`USE_HEIGHT_FOG`): shares FroxelFog's height-fog parameters
 *    (density, heightFalloff, heightBase, upAxis, albedo, anisotropy, maxDistance) via exact closed-form optical depth
 *    and inverse-CDF free-flight sampling, composed with GridVolumes via the competing Poisson process theorem.
 */
import Scene.Scene;
import Utils.Geometry.IntersectionHelpers;
import Utils.Sampling.SampleGeneratorInterface;
import Utils.Sampling.TinyUniformSampleGenerator;

static const float kRatioTrackingRouletteThreshold = 0.1f;
static const float kMinimumMajorant = 1e-8f;
static const uint kMaxPathGridVolumes = 8u;

/** Height-fog parameters stored inside PathTracer (not a global cbuffer, preserving WebGPU's 4-bind-group limit). */
struct PathHeightFogData
{
    float4 densityFalloffBaseG; ///< x = density, y = heightFalloff, z = heightBase, w = anisotropy g
    float4 upMaxDist;           ///< xyz = unit upAxis, w = maxDistance
    float4 albedoPad;           ///< rgb = scattering albedo, w = unused
};

/** Outcome of tracking one path segment through participating media. */
struct GridVolumeSegment
{
    bool scattered;   ///< A real collision happened before the end of the segment.
    float distance;   ///< Ray distance of the real collision (valid when scattered).
    float3 albedo;    ///< Throughput weight of the collision: the medium's single-scattering albedo.
    float3 emission;  ///< Emitted radiance gathered along the tracked part, to be multiplied by the path throughput.
    float anisotropy; ///< Henyey-Greenstein g of the colliding medium (valid when scattered).
};

struct HeightFogModel
{
    /** Exact optical depth integral of density * exp(-falloff * (dot(p, up) - heightBase)) over [tMin, tEnd]. */
    static float opticalDepth(const PathHeightFogData fog, const float3 origin, const float3 dir, const float tMin, const float tMax)
    {
        const float density = fog.densityFalloffBaseG.x;
        if (!(density > 0.f)) return 0.f;
        const float maxDist = fog.upMaxDist.w;
        const float tEnd = min(tMax, tMin + maxDist);
        const float L = tEnd - tMin;
        if (!(L > 0.f)) return 0.f;

        const float falloff = fog.densityFalloffBaseG.y;
        const float h0 = dot(origin, fog.upMaxDist.xyz) - fog.densityFalloffBaseG.z;
        const float dh = dot(dir, fog.upMaxDist.xyz);
        const float dStart = density * exp(min(-falloff * (h0 + tMin * dh), 20.f));
        const float k = falloff * dh;
        const float x = k * L;
        if (abs(x) < 1e-4f)
        {
            return max(0.f, dStart * L * (1.f - 0.5f * x + (1.f / 6.f) * x * x));
        }
        // For k < 0 (going down, density growing), cap exponent so exp(-x) never overflows.
        const float expNegX = exp(min(-x, 40.f));
        return max(0.f, dStart * (1.f - expNegX) / k);
    }

    /** Exact transmittance exp(-opticalDepth) through height fog over [tMin, tMax]. */
    static float transmittance(const PathHeightFogData fog, const float3 origin, const float3 dir, const float tMin, const float tMax)
    {
        const float tau = opticalDepth(fog, origin, dir, tMin, tMax);
        return tau > 0.f ? exp(-tau) : 1.f;
    }

    /** Exact inverse-CDF free-flight distance sample through height fog over [tMin, tMax]. */
    static bool sampleDistance<S : ISampleGenerator>(
        const PathHeightFogData fog,
        const float3 origin,
        const float3 dir,
        const float tMin,
        const float tMax,
        inout S sg,
        out float scatterT)
    {
        scatterT = tMax;
        const float density = fog.densityFalloffBaseG.x;
        if (!(density > 0.f)) return false;
        const float tEnd = min(tMax, tMin + fog.upMaxDist.w);
        const float L = tEnd - tMin;
        if (!(L > 0.f)) return false;

        const float falloff = fog.densityFalloffBaseG.y;
        const float h0 = dot(origin, fog.upMaxDist.xyz) - fog.densityFalloffBaseG.z;
        const float dh = dot(dir, fog.upMaxDist.xyz);
        const float dStart = density * exp(min(-falloff * (h0 + tMin * dh), 20.f));
        if (dStart < kMinimumMajorant) return false;

        const float u = sampleNext1D(sg);
        const float targetTau = -log(max(1.f - u, 1e-30f));
        const float k = falloff * dh;
        float s;
        if (abs(k) < 1e-5f)
        {
            s = targetTau / dStart;
        }
        else
        {
            const float ratio = (k / dStart) * targetTau;
            if (k > 0.f && ratio >= 1.f) return false;
            s = -log(max(1.f - ratio, 1e-30f)) / k;
        }
        if (!(s > 0.f) || s >= L) return false;
        scatterT = tMin + s;
        return true;
    }
};

struct PathTracedGridVolume
{
    /** True if any grid volume in the scene has a density grid. */
    static bool isPresent()
    {
        const uint count = min(gScene.getGridVolumeCount(), kMaxPathGridVolumes);
        for (uint i = 0; i < count; i++)
        {
            if (gScene.getGridVolume(i).hasDensityGrid()) return true;
        }
        return false;
    }

    /** True if the ray interval [tMin, tMax] intersects any density-bearing GridVolume AABB. */
    static bool meetsGridVolume(const float3 origin, const float3 dir, const float tMin, const float tMax)
    {
        const uint count = min(gScene.getGridVolumeCount(), kMaxPathGridVolumes);
        for (uint i = 0; i < count; i++)
        {
            const GridVolume vol = gScene.getGridVolume(i);
            if (!vol.hasDensityGrid()) continue;
            const AABB bounds = vol.getBounds();
            float2 nf;
            if (!intersectRayAABB(origin, dir, bounds.minPoint, bounds.maxPoint, nf)) continue;
            if (max(nf.x, tMin) < min(nf.y, tMax)) return true;
        }
        return false;
    }

    /** True if the ray meets any active medium (height fog or any density-bearing GridVolume). */
    static bool meetsVolume(const float3 origin, const float3 dir, const float tMin, const float tMax)
    {
#if USE_HEIGHT_FOG
        return true;
#elif USE_GRID_VOLUMES
        return meetsGridVolume(origin, dir, tMin, tMax);
#else
        return false;
#endif
    }

    /** Computes the union interval [tStart, tEnd] and summed majorant across all intersecting GridVolumes. */
    static bool gridSpanAndMajorant(
        const float3 origin,
        const float3 dir,
        const float tMin,
        const float tMax,
        out float2 span,
        out float totalMajorant)
    {
        span = float2(tMax, tMin);
        totalMajorant = 0.f;
        const uint count = min(gScene.getGridVolumeCount(), kMaxPathGridVolumes);
        for (uint i = 0; i < count; i++)
        {
            const GridVolume vol = gScene.getGridVolume(i);
            if (!vol.hasDensityGrid()) continue;
            const AABB bounds = vol.getBounds();
            float2 nf;
            if (!intersectRayAABB(origin, dir, bounds.minPoint, bounds.maxPoint, nf)) continue;
            nf.x = max(nf.x, tMin);
            nf.y = min(nf.y, tMax);
            if (!(nf.x < nf.y)) continue;
            Grid dGrid;
            gScene.getGrid(vol.getDensityGrid(), dGrid);
            const float maj = vol.data.densityScale * dGrid.getMaxValue();
            if (maj < kMinimumMajorant) continue;
            span.x = min(span.x, nf.x);
            span.y = max(span.y, nf.y);
            totalMajorant += maj;
        }
        return totalMajorant >= kMinimumMajorant && span.x < span.y;
    }

    /** Samples one GridVolume's stochastic extinction only (no emission lookup; used by transmittance/visibility). */
    static float sampleDensityAt<S : ISampleGenerator>(
        const uint volIdx,
        const float3 posW,
        inout S sg)
    {
        const GridVolume vol = gScene.getGridVolume(volIdx);
        if (!vol.hasDensityGrid()) return 0.f;
        const AABB bounds = vol.getBounds();
        if (any(posW < bounds.minPoint) || any(posW > bounds.maxPoint)) return 0.f;

        Grid dGrid;
        gScene.getGrid(vol.getDensityGrid(), dGrid);
        Grid::Accessor dAcc = dGrid.createAccessor();
        const float3 indexPos = mul(vol.data.invTransform, float4(posW, 1.f)).xyz;
        return max(0.f, vol.data.densityScale * dGrid.lookupStochasticIndex(indexPos, sampleNext3D(sg), dAcc));
    }

    /** Samples one GridVolume's stochastic extinction and optional Direct emission at world position posW. */
    static float sampleVolumeAt<S : ISampleGenerator>(
        const uint volIdx,
        const float3 posW,
        inout S sg,
        out float3 emission)
    {
        emission = float3(0.f);
        const GridVolume vol = gScene.getGridVolume(volIdx);
        if (!vol.hasDensityGrid()) return 0.f;
        const AABB bounds = vol.getBounds();
        if (any(posW < bounds.minPoint) || any(posW > bounds.maxPoint)) return 0.f;

        Grid dGrid;
        gScene.getGrid(vol.getDensityGrid(), dGrid);
        Grid::Accessor dAcc = dGrid.createAccessor();
        const float3 indexPos = mul(vol.data.invTransform, float4(posW, 1.f)).xyz;
        const float ext = vol.data.densityScale * dGrid.lookupStochasticIndex(indexPos, sampleNext3D(sg), dAcc);
        if (ext > 0.f && vol.hasEmissionGrid())
        {
            Grid eGrid;
            gScene.getGrid(vol.getEmissionGrid(), eGrid);
            Grid::Accessor eAcc = eGrid.createAccessor();
            const float3 eIdx = eGrid.worldToIndexPos(dGrid.indexToWorldPos(indexPos));
            const float3 le = float3(vol.data.emissionScale * eGrid.lookupLinearIndex(eIdx, eAcc));
            emission = (1.f - vol.data.albedo) * ext * le;
        }
        return max(0.f, ext);
    }

    /**
     * Tracks a path segment [tMin, tMax] through height fog and/or multiple GridVolumes using the competing
     * Poisson process theorem: sample exact analytical height-fog distance tFog first, then track GridVolumes up to
     * min(tMax, tFog) with multi-volume majorant delta tracking.
     */
    static GridVolumeSegment trackSegment<S : ISampleGenerator>(
        const float3 origin,
        const float3 dir,
        const float tMin,
        const float tMax,
        inout S sg,
        const PathHeightFogData fog = {})
    {
        GridVolumeSegment segment;
        segment.scattered = false;
        segment.distance = tMax;
        segment.albedo = float3(1.f);
        segment.emission = float3(0.f);
        segment.anisotropy = 0.f;

        float gridMaxT = tMax;
        bool fogHit = false;
        float fogT = tMax;
#if USE_HEIGHT_FOG
        fogHit = HeightFogModel::sampleDistance(fog, origin, dir, tMin, tMax, sg, fogT);
        if (fogHit) gridMaxT = fogT;
#endif

#if USE_GRID_VOLUMES
        float2 span;
        float totalMajorant;
        if (gridSpanAndMajorant(origin, dir, tMin, gridMaxT, span, totalMajorant))
        {
            const float invMajorant = 1.f / totalMajorant;
            const uint count = min(gScene.getGridVolumeCount(), kMaxPathGridVolumes);
            float t = span.x;
            while (true)
            {
                t -= log(max(1.f - sampleNext1D(sg), 1e-30f)) * invMajorant;
                if (t >= span.y) break;

                const float3 posW = origin + t * dir;
                float sumExt = 0.f;
                float exts[kMaxPathGridVolumes];
                for (uint i = 0; i < count; i++)
                {
                    float3 em;
                    const float ext = sampleVolumeAt(i, posW, sg, em);
                    exts[i] = ext;
                    sumExt += ext;
                    segment.emission += em * invMajorant;
                }
                const float u = sampleNext1D(sg) * totalMajorant;
                if (u < sumExt)
                {
                    float acc = 0.f;
                    uint hitIdx = 0;
                    for (uint i = 0; i < count; i++)
                    {
                        acc += exts[i];
                        if (u < acc) { hitIdx = i; break; }
                    }
                    const GridVolume hitVol = gScene.getGridVolume(hitIdx);
                    segment.scattered = true;
                    segment.distance = t;
                    segment.albedo = hitVol.data.albedo;
                    segment.anisotropy = hitVol.getAnisotropy();
                    return segment;
                }
            }
        }
#endif

#if USE_HEIGHT_FOG
        if (fogHit)
        {
            segment.scattered = true;
            segment.distance = fogT;
            segment.albedo = fog.albedoPad.rgb;
            segment.anisotropy = fog.densityFalloffBaseG.w;
            return segment;
        }
#endif
        return segment;
    }

    /** Unbiased transmittance along [tMin, tMax]: exact analytical height fog * multi-GridVolume ratio tracking. */
    static float evalTransmittance<S : ISampleGenerator>(
        const float3 origin,
        const float3 dir,
        const float tMin,
        const float tMax,
        inout S sg,
        const PathHeightFogData fog = {})
    {
        float transmittance = 1.f;
#if USE_HEIGHT_FOG
        transmittance *= HeightFogModel::transmittance(fog, origin, dir, tMin, tMax);
        if (transmittance <= 0.f) return 0.f;
#endif
#if USE_GRID_VOLUMES
        float2 span;
        float totalMajorant;
        if (gridSpanAndMajorant(origin, dir, tMin, tMax, span, totalMajorant))
        {
            const float invMajorant = 1.f / totalMajorant;
            const uint count = min(gScene.getGridVolumeCount(), kMaxPathGridVolumes);
            float t = span.x;
            while (true)
            {
                t -= log(max(1.f - sampleNext1D(sg), 1e-30f)) * invMajorant;
                if (t >= span.y) break;
                const float3 posW = origin + t * dir;
                float sumExt = 0.f;
                for (uint i = 0; i < count; i++)
                {
                    sumExt += sampleDensityAt(i, posW, sg);
                }
                transmittance *= max(0.f, 1.f - sumExt * invMajorant);
                if (transmittance < kRatioTrackingRouletteThreshold)
                {
                    if (sampleNext1D(sg) >= transmittance) return 0.f;
                    transmittance = 1.f;
                }
            }
        }
#endif
        return transmittance;
    }

    /** Binary visibility through height fog and/or multi-GridVolumes (true with probability equal to transmittance). */
    static bool sampleVisibility<S : ISampleGenerator>(
        const float3 origin,
        const float3 dir,
        const float tMin,
        const float tMax,
        inout S sg,
        const PathHeightFogData fog = {})
    {
#if USE_HEIGHT_FOG
        const float fogT = HeightFogModel::transmittance(fog, origin, dir, tMin, tMax);
        if (fogT <= 0.f || (fogT < 1.f && sampleNext1D(sg) >= fogT)) return false;
#endif
#if USE_GRID_VOLUMES
        float2 span;
        float totalMajorant;
        if (gridSpanAndMajorant(origin, dir, tMin, tMax, span, totalMajorant))
        {
            const float invMajorant = 1.f / totalMajorant;
            const uint count = min(gScene.getGridVolumeCount(), kMaxPathGridVolumes);
            float t = span.x;
            while (true)
            {
                t -= log(max(1.f - sampleNext1D(sg), 1e-30f)) * invMajorant;
                if (t >= span.y) break;
                const float3 posW = origin + t * dir;
                float sumExt = 0.f;
                for (uint i = 0; i < count; i++)
                {
                    sumExt += sampleDensityAt(i, posW, sg);
                }
                if (sampleNext1D(sg) * totalMajorant < sumExt) return false;
            }
        }
#endif
        return true;
    }
};
