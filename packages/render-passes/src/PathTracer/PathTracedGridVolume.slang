/**
 * Heterogeneous grid-volume transport for the PathTracer: free-flight sampling with delta tracking, emission with a
 * collision estimator, and transmittance with ratio or delta tracking, all through the scene's first GridVolume.
 *
 * The TracePass and GeneratePaths overrides call this module only when the host sets USE_GRID_VOLUMES (the scene has
 * a grid volume with a density grid and the PathTracer property `useGridVolumes` is on). It mirrors the conventions
 * of Falcor's GridVolumeSampler (Rendering/Volumes/GridVolumeSampler.slang): density in world units scaled by
 * `densityScale`, the global majorant `densityScale * maxValue`, stochastic trilinear density lookups in the density
 * grid's index space, and only the first volume. See docs/path-traced-grid-volumes-design.md for the estimators.
 */
import Scene.Scene;
import Utils.Geometry.IntersectionHelpers;
import Utils.Sampling.SampleGeneratorInterface;
import Utils.Sampling.TinyUniformSampleGenerator;

// Ratio tracking switches to Russian roulette below this transmittance, as GridVolumeSampler's ratio trackers do: the
// remaining collisions would only shrink an already small weight.
static const float kRatioTrackingRouletteThreshold = 0.1f;

// Grids with a smaller majorant (per world unit) are treated as empty: the free-flight steps 1 / majorant would
// overflow, and such a medium attenuates nothing visible.
static const float kMinimumMajorant = 1e-8f;

/** Outcome of tracking one path segment through the grid volume. */
struct GridVolumeSegment
{
    bool scattered;  ///< A real collision happened before the end of the segment.
    float distance;  ///< Ray distance of the real collision (valid when scattered).
    float3 albedo;   ///< Throughput weight of the collision: the volume's single-scattering albedo.
    float3 emission; ///< Emitted radiance gathered along the tracked part, to be multiplied by the path throughput.
};

/** Medium parameters and grids of the traced volume, resolved once per query. */
struct GridVolumeMedium
{
    GridVolume volume;
    Grid densityGrid;
    Grid emissionGrid;
    Grid::Accessor densityAccessor;
    Grid::Accessor emissionAccessor;
    bool hasEmission;
    float majorant; ///< densityScale * the density grid's maximum value, per world unit.

    /** Loads the scene's first grid volume and its grids. */
    __init()
    {
        volume = gScene.getGridVolume(0);
        gScene.getGrid(volume.getDensityGrid(), densityGrid);
        densityAccessor = densityGrid.createAccessor();
        hasEmission = volume.hasEmissionGrid();
        // A volume without an emission grid reuses the density grid so the struct is always fully initialized.
        gScene.getGrid(hasEmission ? volume.getEmissionGrid() : volume.getDensityGrid(), emissionGrid);
        emissionAccessor = emissionGrid.createAccessor();
        majorant = volume.data.densityScale * densityGrid.getMaxValue();
    }

    /** Density grid index-space position of a world-space position (GridVolumeData.invTransform). */
    float3 indexPosition(const float3 positionW)
    {
        return mul(volume.data.invTransform, float4(positionW, 1.f)).xyz;
    }

    /**
     * Extinction at a density-grid index position, one stochastic trilinear lookup.
     * The expected value is the trilinear density, and every sample is a voxel value <= the majorant.
     */
    [mutating]
    float sampleExtinction(const float3 indexPos, const float3 u)
    {
        return volume.data.densityScale * densityGrid.lookupStochasticIndex(indexPos, u, densityAccessor);
    }

    /** Emitted radiance (mode Direct) at a density-grid index position, trilinear in the emission grid's index space. */
    [mutating]
    float3 emittedRadiance(const float3 indexPos)
    {
        if (!hasEmission) return float3(0.f);
        // The two grids may differ in voxel size: map through the density grid's local (volume) space.
        const float3 emissionIndexPos = emissionGrid.worldToIndexPos(densityGrid.indexToWorldPos(indexPos));
        return float3(volume.data.emissionScale * emissionGrid.lookupLinearIndex(emissionIndexPos, emissionAccessor));
    }
};

/** Entry points used by the PathTracer kernels. */
struct PathTracedGridVolume
{
    /** True if the scene's first grid volume has a density grid (the host only enables tracing then). */
    static bool isPresent()
    {
        return gScene.getGridVolumeCount() > 0 && gScene.getGridVolume(0).hasDensityGrid();
    }

    /**
     * Clips the ray interval [tMin, tMax] to the volume's world bounds.
     * \return True if the clipped interval is not empty.
     */
    static bool clipToBounds(const float3 origin, const float3 dir, const float tMin, const float tMax, out float2 nearFar)
    {
        nearFar = float2(0.f);
        if (!isPresent()) return false;
        const AABB bounds = gScene.getGridVolume(0).getBounds();
        if (!intersectRayAABB(origin, dir, bounds.minPoint, bounds.maxPoint, nearFar)) return false;
        nearFar.x = max(nearFar.x, tMin);
        nearFar.y = min(nearFar.y, tMax);
        return nearFar.x < nearFar.y;
    }

    /** True if the ray interval [tMin, tMax] meets the volume's bounds (GeneratePaths and TracePass share this test). */
    static bool meetsVolume(const float3 origin, const float3 dir, const float tMin, const float tMax)
    {
        float2 nearFar;
        return clipToBounds(origin, dir, tMin, tMax, nearFar);
    }

    /**
     * Tracks a path segment with delta tracking: samples the first real collision in [tMin, tMax] and gathers
     * emission at every tentative collision reached (collision estimator of the integral of T * sigma_a * Le).
     * \param[in] origin Segment origin (world space).
     * \param[in] dir Normalized segment direction.
     * \param[in] tMin Segment start distance.
     * \param[in] tMax Segment end distance (the next surface hit, or the ray's far limit on a miss).
     * \param[in,out] sg The path's sample generator.
     */
    static GridVolumeSegment trackSegment<S : ISampleGenerator>(const float3 origin, const float3 dir, const float tMin, const float tMax, inout S sg)
    {
        GridVolumeSegment segment;
        segment.scattered = false;
        segment.distance = tMax;
        segment.albedo = float3(1.f);
        segment.emission = float3(0.f);

        float2 nearFar;
        if (!clipToBounds(origin, dir, tMin, tMax, nearFar)) return segment;
        GridVolumeMedium medium = GridVolumeMedium();
        if (medium.majorant < kMinimumMajorant) return segment;

        const float invMajorant = 1.f / medium.majorant;
        // sigma_a / sigma_t: the share of each collision that is absorption, and so emission (source term sigma_a * Le).
        const float3 absorptionShare = 1.f - medium.volume.data.albedo;
        float t = nearFar.x;
        while (true)
        {
            t -= log(1.f - sampleNext1D(sg)) * invMajorant;
            if (t >= nearFar.y) return segment;

            const float3 indexPos = medium.indexPosition(origin + t * dir);
            const float extinction = medium.sampleExtinction(indexPos, sampleNext3D(sg));
            if (medium.hasEmission)
            {
                segment.emission += absorptionShare * extinction * invMajorant * medium.emittedRadiance(indexPos);
            }
            // Real collision with probability sigma_t / majorant, otherwise a null collision.
            if (sampleNext1D(sg) * medium.majorant < extinction)
            {
                segment.scattered = true;
                segment.distance = t;
                segment.albedo = medium.volume.data.albedo;
                return segment;
            }
        }
        return segment;
    }

    /**
     * Transmittance along [tMin, tMax] by ratio tracking with Russian roulette (an unbiased estimate; used for NEE
     * shadow rays from volume vertices, where the weight multiplies the light contribution).
     */
    static float evalTransmittance<S : ISampleGenerator>(const float3 origin, const float3 dir, const float tMin, const float tMax, inout S sg)
    {
        float2 nearFar;
        if (!clipToBounds(origin, dir, tMin, tMax, nearFar)) return 1.f;
        GridVolumeMedium medium = GridVolumeMedium();
        if (medium.majorant < kMinimumMajorant) return 1.f;

        const float invMajorant = 1.f / medium.majorant;
        float transmittance = 1.f;
        float t = nearFar.x;
        while (true)
        {
            t -= log(1.f - sampleNext1D(sg)) * invMajorant;
            if (t >= nearFar.y) return transmittance;
            const float extinction = medium.sampleExtinction(medium.indexPosition(origin + t * dir), sampleNext3D(sg));
            // The max guards against negative grid values, which a fog volume should not hold.
            transmittance *= max(0.f, 1.f - extinction * invMajorant);
            if (transmittance < kRatioTrackingRouletteThreshold)
            {
                if (sampleNext1D(sg) >= transmittance) return 0.f;
                transmittance = 1.f;
            }
        }
        return transmittance;
    }

    /**
     * Binary visibility through the volume along [tMin, tMax] by delta tracking: true with probability equal to the
     * transmittance. Used behind PathTracer's boolean IVisibilityQuery for NEE from surfaces.
     */
    static bool sampleVisibility<S : ISampleGenerator>(const float3 origin, const float3 dir, const float tMin, const float tMax, inout S sg)
    {
        float2 nearFar;
        if (!clipToBounds(origin, dir, tMin, tMax, nearFar)) return true;
        GridVolumeMedium medium = GridVolumeMedium();
        if (medium.majorant < kMinimumMajorant) return true;

        const float invMajorant = 1.f / medium.majorant;
        float t = nearFar.x;
        while (true)
        {
            t -= log(1.f - sampleNext1D(sg)) * invMajorant;
            if (t >= nearFar.y) return true;
            const float extinction = medium.sampleExtinction(medium.indexPosition(origin + t * dir), sampleNext3D(sg));
            if (sampleNext1D(sg) * medium.majorant < extinction) return false;
        }
        return true;
    }

    /** Henyey-Greenstein anisotropy of the traced volume. */
    static float anisotropy()
    {
        return gScene.getGridVolume(0).getAnisotropy();
    }
};
