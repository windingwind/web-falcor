/**
 * WebFalcor override of Scene/RaytracingInline.slang (docs §5).
 *
 * WebGPU has no ray tracing API: DXR 1.1 RayQuery is replaced by a stack-based
 * traversal over the software BVH built by the host (Scene/SoftwareRT/Bvh.ts,
 * bound as gScene.webfalcorBvhNodes/webfalcorBvhTris). The public surface
 * (SceneRayQuery<UseAlphaTest> implementing ISceneRayQuery) matches upstream.
 *
 * Semantics: triangle geometry via the BVH; SDF grid instances via
 * SDFGridIntersector (NDSDF/SVO whole-grid; SBS/SVS over a per-primitive
 * AABB BVH — upstream intersection code, WebFalcor traversal).
 * RAY_FLAG_ACCEPT_FIRST_HIT honored via traceVisibilityRay, the triangle face-culling flags per triangle;
 * Ray inclusion uses the lower eight bits of the query and instance masks.
 * Double-sided materials keep both triangle faces eligible.
 */
#include "Scene/SceneDefines.slangh"
#include "Utils/Math/MathConstants.slangh"

__exported import Scene.Shading;
__exported import Scene.SceneRayQueryInterface;
#if defined(MAX_TRANSPARENT_BOUNCES) && defined(SCENE_HAS_ALPHA_BLEND)
import Rendering.Materials.TexLODHelpers;
#endif
#ifdef MAX_TRANSPARENT_BOUNCES
import Utils.Sampling.SampleGenerator;
#endif
import Utils.Geometry.IntersectionHelpers;
#if SCENE_SDF_GRID_COUNT > 0 || SCENE_HAS_GEOMETRY_TYPE(GEOMETRY_TYPE_CURVE) || SCENE_HAS_GEOMETRY_TYPE(GEOMETRY_TYPE_DISPLACED_TRIANGLE_MESH)
import Scene.Intersection;
#endif

/** Intersect original packed vertices and keep the hit inside the caller's ray interval. */
bool intersectTriangle(const float3 origin, const WatertightTriangleRay setup, const float tMin, const float tMax,
                       const float3 v0, const float3 v1, const float3 v2,
                       out float t, out float2 barycentrics)
{
    barycentrics = float2(0.f);
    t = 0.f;
    if (all(cross(v1 - v0, v2 - v0) == float3(0.f))) return false;
    float3 weights;
    float tError;
    if (!intersectPreparedRayTriangle(origin, setup, v0, v1, v2, tMin, tMax, weights, t, tError)) return false;
    if (!(t > tError)) return false;
    barycentrics = weights.yz;
    return true;
}

/** Ray/AABB slab test. Returns true if [tMin, tMax] overlaps the box. */
bool intersectAabb(const float3 origin, const float3 invDir, const float tMin, const float tMax,
                   const float3 bbMin, const float3 bbMax)
{
    const float3 t0 = (bbMin - origin) * invDir;
    const float3 t1 = (bbMax - origin) * invDir;
    float3 tSmall = min(t0, t1);
    float3 tBig = max(t0, t1);
    // A ray parallel to a slab can start on its boundary (0 * inf).
    // Remove that interval only if the origin is in the slab.
    for (uint axis = 0; axis < 3u; ++axis)
    {
        if (!isinf(invDir[axis])) continue;
        if (origin[axis] < bbMin[axis] || origin[axis] > bbMax[axis]) return false;
        tSmall[axis] = tMin;
        tBig[axis] = tMax;
    }
    // PBRT-v4 §6.8.2 expands the far endpoint by two gamma(3).
    tBig = max(tBig, tBig * (1.f + 3.5762793e-7f));
    const float tEnter = max(max(tSmall.x, tSmall.y), max(tSmall.z, tMin));
    const float tExit = min(min(tBig.x, tBig.y), min(tBig.z, tMax));
    return tEnter <= tExit;
}

// Prepare signs and parallel axes once. A finite reciprocal avoids 0 * inf
// on a slab plane; parallel axes are handled explicitly, not approximated.
bool intersectPreparedTriangleAabb(float3 origin, float3 invDir, bool3 negative,
                                   bool3 parallel, float tMin, float tMax,
                                   float3 bbMin, float3 bbMax)
{
    if (any(parallel & ((origin < bbMin) | (origin > bbMax))))
        return false;
    const float3 nearCorner = select(negative, bbMax, bbMin);
    const float3 farCorner = select(negative, bbMin, bbMax);
    const float3 nearT = select(parallel, float3(tMin), (nearCorner - origin) * invDir);
    const float3 farT = select(parallel, float3(tMax), (farCorner - origin) * invDir);
    const float entry = max(tMin, max(nearT.x, max(nearT.y, nearT.z)));
    // Padding is monotone, so reducing the selected endpoints first gives
    // the same clipped exit, including an endpoint selected from tMax.
    const float exitBeforePadding = min(farT.x, min(farT.y, farT.z));
    const float exit = min(tMax, max(exitBeforePadding, exitBeforePadding * (1.f + 3.5762793e-7f)));
    return entry <= exit;
}

/** Candidate triangle filter; the software stand-in for an any-hit shader (false = IgnoreHit). */
interface ITriangleHitFilter
{
    bool accept(const uint instance, const uint primitive, const float2 barycentrics, const float t);
};

/** Material alpha test through the material system (mirrors upstream candidate handling). */
struct AlphaTestHitFilter : ITriangleHitFilter
{
    bool enabled;
    bool accept(const uint instance, const uint primitive, const float2 barycentrics, const float t)
    {
#if defined(GBUFFER_EXCLUDE_ALPHA_BLEND) && GBUFFER_EXCLUDE_ALPHA_BLEND
        GeometryInstanceID instanceID;
        instanceID.index = instance;
        const uint hitMaterial = gScene.getMaterialID(instanceID);
        if (gScene.materials.getMaterialHeader(hitMaterial).isAlphaBlend()) return false;
#endif
        if (!enabled) return true;
        TriangleHit candidate;
        candidate.instanceID.index = instance;
        candidate.primitiveIndex = primitive;
        candidate.barycentrics = barycentrics;
        const VertexData v = gScene.getVertexData(candidate);
        const uint materialID = gScene.getMaterialID(candidate.instanceID);
        return !gScene.materials.alphaTest(v, materialID, 0.f);
    }
};

/** Frame-time constant for non-motion BVH callers (A7). */
float defaultFrameMotionTime()
{
#if defined(SCENE_HAS_MOTION_BLUR) && SCENE_HAS_MOTION_BLUR
    return gScene.webfalcorMotionFrameTime;
#else
    return 0.5f;
#endif
}

/** Software BVH traversal; returns closest triangle hit (or none). Every caller passes an explicit rayTime (A7). */
bool traverseBvh(const Ray ray, const bool anyHit, const bool useAlphaTest,
                 out uint hitInstance, out uint hitPrimitive, out float2 hitBarycentrics, out float hitT,
                 const float rayTime, const uint rayFlags = RAY_FLAG_NONE)
{
    AlphaTestHitFilter filter = { useAlphaTest };
    return traverseBvhFiltered(ray, anyHit, filter, hitInstance, hitPrimitive, hitBarycentrics, hitT, rayTime, rayFlags);
}

// Ray queries without an emissive triangle payload must keep all candidate identities eligible.
static const uint2 kNoEmissiveVisibilityEndpoint = uint2(0xffffffffu);

bool rayInstanceMatches(const uint instance, const uint inclusionMask)
{
#ifdef WEBFALCOR_HAS_INSTANCE_MASKS
    return (gScene.geometryInstances[instance].getRayInstanceMask() & inclusionMask) != 0u;
#else
    return (inclusionMask & 0xffu) != 0u;
#endif
}

/** Software BVH traversal with a caller-supplied candidate filter and explicit rayTime (no default; A7). */
bool traverseBvhFiltered<F : ITriangleHitFilter>(const Ray ray, const bool anyHit, F filter,
                 out uint hitInstance, out uint hitPrimitive, out float2 hitBarycentrics, out float hitT,
                 const float rayTime,
                 const uint rayFlags = RAY_FLAG_NONE, const uint2 endpoint = kNoEmissiveVisibilityEndpoint,
                 const uint instanceInclusionMask = 0xffu)
{
    const uint cullFlags = rayFlags & (RAY_FLAG_CULL_BACK_FACING_TRIANGLES | RAY_FLAG_CULL_FRONT_FACING_TRIANGLES);
    hitInstance = 0;
    hitPrimitive = 0;
    hitBarycentrics = float2(0.f);
    hitT = ray.tMax;
    bool found = false;

    WatertightTriangleRay triangleRay;
    if (!prepareWatertightTriangleRay(ray.dir, triangleRay)) return false;
    const float3 invDirUnclamped = float3(1.f) / ray.dir;
    const bool3 parallelAxes = isinf(invDirUnclamped);
    const bool3 negativeAxes = invDirUnclamped < 0.f;
    const float3 invDir = clamp(invDirUnclamped, float3(-FLT_MAX), float3(FLT_MAX));

    uint stack[32];
    uint stackSize = 0;
    uint node = 0;

    // Empty scene guard: node count encoded implicitly by buffer size is not
    // available; hosts always upload at least the root.
    for (;;)
    {
        const float4 n0 = gScene.webfalcorBvhNodes[node * 2];
        const float4 n1 = gScene.webfalcorBvhNodes[node * 2 + 1];
        if (intersectPreparedTriangleAabb(ray.origin, invDir, negativeAxes, parallelAxes, ray.tMin, hitT, n0.xyz, n1.xyz))
        {
            const uint leftFirst = asuint(n0.w);
            const uint triCount = asuint(n1.w);
            if (triCount > 0)
            {
                // Leaf: test triangles.
                for (uint i = 0; i < triCount; i++)
                {
                    const uint tri = leftFirst + i;
                    const float4 t0 = gScene.webfalcorBvhNodes[gScene.webfalcorBvhTrisOffset + tri * 3];
                    const float4 t1 = gScene.webfalcorBvhNodes[gScene.webfalcorBvhTrisOffset + tri * 3 + 1];
                    const float4 t2 = gScene.webfalcorBvhNodes[gScene.webfalcorBvhTrisOffset + tri * 3 + 2];
                    const uint instance = asuint(t0.w);
                    const uint primitive = asuint(t1.w);
                    if (!rayInstanceMatches(instance, instanceInclusionMask)) continue;
                    // The sampled triangle's plane is the terminal surface, so it cannot block its own sample.
                    if (all(uint2(instance, primitive) == endpoint)) continue;
                    float3 tv0 = t0.xyz;
                    float3 tv1 = t1.xyz;
                    float3 tv2 = t2.xyz;
#if defined(SCENE_HAS_MOTION_BLUR) && SCENE_HAS_MOTION_BLUR
                    {
                        float3 mv0, mv1, mv2;
                        if (gScene.getMotionTrianglePositions(instance, primitive, rayTime, mv0, mv1, mv2))
                        {
                            tv0 = mv0; tv1 = mv1; tv2 = mv2;
                        }
                    }
#endif
                    float t;
                    float2 uv;
                    if (intersectTriangle(ray.origin, triangleRay, ray.tMin, hitT, tv0, tv1, tv2, t, uv))
                    {
                        // DXR facing: counter-clockwise from the ray in BLAS space is front; t2.w bit 0 marks
                        // instanced triangles whose transform flips the winding into world space.
                        if (cullFlags != 0 && !gScene.materials.getMaterialHeader(gScene.geometryInstances[instance].materialID).isDoubleSided())
                        {
                            const float3 e1 = tv1 - tv0;
                            const float3 e2 = tv2 - tv0;
                            const bool frontFacing = (dot(e1, cross(ray.dir, e2)) > 0.f) != ((asuint(t2.w) & 1u) != 0);
                            if (frontFacing ? (cullFlags & RAY_FLAG_CULL_FRONT_FACING_TRIANGLES) != 0 : (cullFlags & RAY_FLAG_CULL_BACK_FACING_TRIANGLES) != 0) continue;
                        }
                        if (filter.accept(instance, primitive, uv, t))
                        {
                            hitT = t;
                            hitInstance = instance;
                            hitPrimitive = primitive;
                            hitBarycentrics = uv;
                            found = true;
                            if (anyHit) return true;
                        }
                    }
                }
            }
            else
            {
                // Inner: descend left (node + 1), push right (leftFirst).
                if (stackSize < 32)
                {
                    stack[stackSize] = leftFirst;
                    stackSize++;
                }
                node = node + 1;
                continue;
            }
        }
        if (stackSize == 0) break;
        stackSize--;
        node = stack[stackSize];
    }
    return found;
}

#if SCENE_SDF_GRID_COUNT > 0
// The native SDF path puts each procedural primitive (whole grid for NDSDF/SVO;
// one AABB per brick/voxel for SBS/SVS) in the BLAS, so the closest-hit shader
// calls intersectSDF once per primitive the ray crosses. WebFalcor's software
// RT has no procedural BLAS: NDSDF/SVO have a single whole-grid primitive
// (ID 0); SBS/SVS traverse a host-built BVH over their primitive AABBs
// (gScene.webfalcorSdfBvh, one BVH per distinct grid) so a ray only tests the handful
// of bricks/voxels it actually crosses.
#if SCENE_SDF_GRID_IMPLEMENTATION == SCENE_SDF_GRID_IMPLEMENTATION_SBS || SCENE_SDF_GRID_IMPLEMENTATION == SCENE_SDF_GRID_IMPLEMENTATION_SVS
#define WEBFALCOR_SDF_USE_PRIMITIVE_BVH 1
#endif

#if WEBFALCOR_SDF_USE_PRIMITIVE_BVH
/** Primitive index i from the merged SDF BVH buffer (packed 4-per-float4). */
uint webfalcorSdfPrimIndex(uint i)
{
    const float4 packed = gScene.webfalcorSdfBvh[gScene.webfalcorSdfPrimOffset + (i >> 2)];
    return asuint(packed[i & 3]);
}

/** Closest hit over the SDF primitive-AABB BVH for one instance. Updates
    io_hitT / io_hitData / io_instance / found for each nearer intersectSDF hit. */
void intersectSdfInstanceBvh(const Ray ray, const GeometryInstanceID instanceID, inout float io_hitT, inout SDFGridHitData io_hitData, inout uint io_instance, inout bool found)
{
    // Brick AABBs are grid-local: cull with the ray in instance space (same t parameterization).
    const GeometryInstanceData instance = gScene.geometryInstances[instanceID.index];
    const float4x4 worldMat = gScene.loadWorldMatrix(instance.globalMatrixID);
    const float3x3 invTransposeMat = gScene.loadInverseTransposeWorldMatrix(instance.globalMatrixID);
    const float3 localOrigin = mul(ray.origin - float3(worldMat[0].w, worldMat[1].w, worldMat[2].w), invTransposeMat);
    const float3 invDir = float3(1.f) / mul(ray.dir, invTransposeMat);
    uint stack[32];
    uint stackSize = 0;
    // Each instance's header names its grid's BVH root.
    uint node = asuint(gScene.webfalcorSdfBvh[(instanceID.index - gScene.webfalcorSdfInstanceFirst) * 2].x);
    for (;;)
    {
        const float4 n0 = gScene.webfalcorSdfBvh[node * 2];
        const float4 n1 = gScene.webfalcorSdfBvh[node * 2 + 1];
        if (intersectAabb(localOrigin, invDir, ray.tMin, io_hitT, n0.xyz, n1.xyz))
        {
            const uint leftFirst = asuint(n0.w);
            const uint count = asuint(n1.w);
            if (count > 0)
            {
                for (uint i = 0; i < count; i++)
                {
                    const uint prim = webfalcorSdfPrimIndex(leftFirst + i);
                    Ray clipped = ray;
                    clipped.tMax = io_hitT;
                    SDFGridHitData hitData;
                    float t;
                    if (SDFGridIntersector::intersect(clipped, instanceID, prim, hitData, t))
                    {
                        io_hitT = t;
                        io_hitData = hitData;
                        io_instance = instanceID.index;
                        found = true;
                    }
                }
            }
            else
            {
                if (stackSize < 32) { stack[stackSize] = leftFirst; stackSize++; }
                node = node + 1;
                continue;
            }
        }
        if (stackSize == 0) break;
        stackSize--;
        node = stack[stackSize];
    }
}

/** Any-hit over the SDF primitive-AABB BVH for one instance. */
bool intersectSdfInstanceBvhAny(const Ray ray, const GeometryInstanceID instanceID)
{
    // Brick AABBs are grid-local: cull with the ray in instance space (same t parameterization).
    const GeometryInstanceData instance = gScene.geometryInstances[instanceID.index];
    const float4x4 worldMat = gScene.loadWorldMatrix(instance.globalMatrixID);
    const float3x3 invTransposeMat = gScene.loadInverseTransposeWorldMatrix(instance.globalMatrixID);
    const float3 localOrigin = mul(ray.origin - float3(worldMat[0].w, worldMat[1].w, worldMat[2].w), invTransposeMat);
    const float3 invDir = float3(1.f) / mul(ray.dir, invTransposeMat);
    uint stack[32];
    uint stackSize = 0;
    // Each instance's header names its grid's BVH root.
    uint node = asuint(gScene.webfalcorSdfBvh[(instanceID.index - gScene.webfalcorSdfInstanceFirst) * 2].x);
    for (;;)
    {
        const float4 n0 = gScene.webfalcorSdfBvh[node * 2];
        const float4 n1 = gScene.webfalcorSdfBvh[node * 2 + 1];
        if (intersectAabb(localOrigin, invDir, ray.tMin, ray.tMax, n0.xyz, n1.xyz))
        {
            const uint leftFirst = asuint(n0.w);
            const uint count = asuint(n1.w);
            if (count > 0)
            {
                for (uint i = 0; i < count; i++)
                {
                    const uint prim = webfalcorSdfPrimIndex(leftFirst + i);
                    if (SDFGridIntersector::intersectAny(ray, instanceID, prim)) return true;
                }
            }
            else
            {
                if (stackSize < 32) { stack[stackSize] = leftFirst; stackSize++; }
                node = node + 1;
                continue;
            }
        }
        if (stackSize == 0) break;
        stackSize--;
        node = stack[stackSize];
    }
    return false;
}
#endif

/** Closest SDF grid instance hit (see the primitive-BVH note above). */
bool intersectSdfGrids(const Ray ray, const float tMaxIn, out uint outInstance, out SDFGridHitData outHitData, out float outT,
                       const uint instanceInclusionMask)
{
    outInstance = 0;
    outHitData = {};
    outT = tMaxIn;
    bool found = false;
    for (uint i = 0; i < gScene.webfalcorSdfInstanceCount; i++)
    {
        GeometryInstanceID instanceID;
        instanceID.index = gScene.webfalcorSdfInstanceFirst + i;
        if (!rayInstanceMatches(instanceID.index, instanceInclusionMask)) continue;
#if WEBFALCOR_SDF_USE_PRIMITIVE_BVH
        intersectSdfInstanceBvh(ray, instanceID, outT, outHitData, outInstance, found);
#else
        // NDSDF/SVO: a single whole-grid primitive (ID 0).
        Ray clipped = ray;
        clipped.tMax = outT;
        SDFGridHitData hitData;
        float t;
        if (SDFGridIntersector::intersect(clipped, instanceID, 0, hitData, t))
        {
            outT = t;
            outInstance = instanceID.index;
            outHitData = hitData;
            found = true;
        }
#endif
    }
    return found;
}

/** Any-hit over SDF grid instances (visibility rays). */
bool intersectSdfGridsAny(const Ray ray, const uint instanceInclusionMask)
{
    for (uint i = 0; i < gScene.webfalcorSdfInstanceCount; i++)
    {
        GeometryInstanceID instanceID;
        instanceID.index = gScene.webfalcorSdfInstanceFirst + i;
        if (!rayInstanceMatches(instanceID.index, instanceInclusionMask)) continue;
#if WEBFALCOR_SDF_USE_PRIMITIVE_BVH
        if (intersectSdfInstanceBvhAny(ray, instanceID)) return true;
#else
        if (SDFGridIntersector::intersectAny(ray, instanceID, 0)) return true;
#endif
    }
    return false;
}
#endif

#if SCENE_HAS_GEOMETRY_TYPE(GEOMETRY_TYPE_CURVE)
// Curve segments (linear swept spheres) are procedural primitives in the
// native BLAS; the software path loops the segments of each curve instance
// (flat loop — fine for test scenes; a segment-AABB BVH is the perf
// follow-up, as done for SDF bricks).
/** Curve prim entry i from the merged BVH buffer ((instance << 24) | segment). */
uint webfalcorCurvePrimEntry(uint i)
{
    const float4 packed = gScene.webfalcorBvhNodes[gScene.webfalcorCurvePrimOffset + (i >> 2)];
    return asuint(packed[i & 3]);
}

bool intersectCurves(const Ray ray, const float tMaxIn, out uint outInstance, out uint outSegment, out float2 outUV, out float outT,
                     const uint instanceInclusionMask)
{
    outInstance = 0;
    outSegment = 0;
    outUV = float2(0.f);
    outT = tMaxIn;
    bool found = false;

    const float3 invDir = float3(1.f) / ray.dir;
    const uint base = gScene.webfalcorCurveBvhOffset;
    uint stack[32];
    uint stackSize = 0;
    uint node = 0;
    for (;;)
    {
        const float4 n0 = gScene.webfalcorBvhNodes[base + node * 2];
        const float4 n1 = gScene.webfalcorBvhNodes[base + node * 2 + 1];
        if (intersectAabb(ray.origin, invDir, ray.tMin, outT, n0.xyz, n1.xyz))
        {
            const uint leftFirst = asuint(n0.w);
            const uint count = asuint(n1.w);
            if (count > 0)
            {
                for (uint i = 0; i < count; i++)
                {
                    const uint entry = webfalcorCurvePrimEntry(leftFirst + i);
                    GeometryInstanceID instanceID;
                    instanceID.index = gScene.webfalcorCurveInstanceFirst + (entry >> 24);
                    if (!rayInstanceMatches(instanceID.index, instanceInclusionMask)) continue;
                    const uint segment = entry & 0xffffff;
                    Ray clipped = ray;
                    clipped.tMax = outT;
                    CurveIntersector::Attribs attribs;
                    float t;
                    if (CurveIntersector::intersect(clipped, instanceID, segment, attribs, t))
                    {
                        outT = t;
                        outInstance = instanceID.index;
                        outSegment = segment;
                        outUV = attribs.barycentrics;
                        found = true;
                    }
                }
            }
            else
            {
                if (stackSize < 32) { stack[stackSize] = leftFirst; stackSize++; }
                node = node + 1;
                continue;
            }
        }
        if (stackSize == 0) break;
        stackSize--;
        node = stack[stackSize];
    }
    return found;
}

bool intersectCurvesAny(const Ray ray, const uint instanceInclusionMask)
{
    uint instance;
    uint segment;
    float2 uv;
    float t;
    return intersectCurves(ray, ray.tMax, instance, segment, uv, t, instanceInclusionMask);
}
#endif

#if SCENE_HAS_GEOMETRY_TYPE(GEOMETRY_TYPE_DISPLACED_TRIANGLE_MESH)
/** Displaced prim entry i ((meshInstance << 24) | triangle). */
uint webfalcorDisplacedPrimEntry(uint i)
{
    const float4 packed = gScene.webfalcorBvhNodes[gScene.webfalcorDisplacedPrimOffset + (i >> 2)];
    return asuint(packed[i & 3]);
}

/** Closest displaced-triangle hit over the displaced AABB region. */
bool intersectDisplaced(const Ray ray, const float tMaxIn, out uint outInstance, out uint outTriangle,
                        out DisplacedTriangleMeshIntersector::Attribs outAttribs, out float outT,
                        const uint instanceInclusionMask)
{
    outInstance = 0;
    outTriangle = 0;
    outAttribs = {};
    outT = tMaxIn;
    bool found = false;

    const float3 invDir = float3(1.f) / ray.dir;
    const uint base = gScene.webfalcorDisplacedBvhOffset;
    uint stack[32];
    uint stackSize = 0;
    uint node = 0;
    for (;;)
    {
        const float4 n0 = gScene.webfalcorBvhNodes[base + node * 2];
        const float4 n1 = gScene.webfalcorBvhNodes[base + node * 2 + 1];
        if (intersectAabb(ray.origin, invDir, ray.tMin, outT, n0.xyz, n1.xyz))
        {
            const uint leftFirst = asuint(n0.w);
            const uint count = asuint(n1.w);
            if (count > 0)
            {
                for (uint i = 0; i < count; i++)
                {
                    const uint entry = webfalcorDisplacedPrimEntry(leftFirst + i);
                    GeometryInstanceID instanceID;
                    instanceID.index = entry >> 24;
                    if (!rayInstanceMatches(instanceID.index, instanceInclusionMask)) continue;
                    const uint tri = entry & 0xffffff;
                    Ray clipped = ray;
                    clipped.tMax = outT;
                    DisplacedTriangleMeshIntersector::Attribs attribs;
                    float t;
                    if (DisplacedTriangleMeshIntersector::intersect(clipped, instanceID, tri, attribs, t))
                    {
                        outT = t;
                        outInstance = instanceID.index;
                        outTriangle = tri;
                        outAttribs = attribs;
                        found = true;
                    }
                }
            }
            else
            {
                if (stackSize < 32) { stack[stackSize] = leftFirst; stackSize++; }
                node = node + 1;
                continue;
            }
        }
        if (stackSize == 0) break;
        stackSize--;
        node = stack[stackSize];
    }
    return found;
}
#endif

#if defined(MAX_TRANSPARENT_BOUNCES) && defined(SCENE_HAS_ALPHA_BLEND)
/** glTF BLEND mixes the surface BSDF with straight-through transmission. MASK is handled by the intersection filter.
    KHR_materials_unlit is camera-only (A387; Blender's importer mixes Transparent with Emission by Light Path "Is Camera
    Ray"): every ray except the camera's (primary = true) passes through it, so unlit surfaces neither shadow nor
    reflect nor block light. */
float alphaBlendOpacity(const HitInfo hit, const bool primary = false)
{
    if (hit.getType() != HitType::Triangle) return 1.f;
    const TriangleHit triangle = hit.getTriangleHit();
    const uint materialID = gScene.getMaterialID(triangle.instanceID);
    const MaterialHeader header = gScene.materials.getMaterialHeader(materialID);
    if (!primary && header.isUnlit()) return 0.f;
    if (!header.isAlphaBlend()) return 1.f;
    return saturate(gScene.materials.getBaseColorAlpha(gScene.getVertexData(triangle), materialID, ExplicitLodTextureSampler(0.f)));
}

/** Sample the null-transmission branch without changing the estimator weight or direction. */
bool sampleAlphaBlendPassThrough(const HitInfo hit, inout SampleGenerator sg, const bool primary = false)
{
    const float opacity = alphaBlendOpacity(hit, primary);
    return opacity == 0.f || (opacity < 1.f && sampleNext1D(sg) >= opacity);
}

/** Closest-hit ray intervals are inclusive. Move past the hit without moving the ray or shortening its endpoint. */
float afterAlphaBlendHit(const float hitT)
{
    return asfloat(asuint(abs(hitT)) + 1u);
}
#endif

/** Scene ray query (mirrors upstream SceneRayQuery<UseAlphaTest>). */
struct SceneRayQuery<let UseAlphaTest : int> : ISceneRayQuery
{
    HitInfo traceRay(const Ray ray, out float hitT, uint rayFlags = RAY_FLAG_NONE, uint instanceInclusionMask = 0xff)
    {
        AlphaTestHitFilter filter = { UseAlphaTest != 0 };
        return traceRayFiltered(ray, filter, hitT, rayFlags, kNoEmissiveVisibilityEndpoint, instanceInclusionMask);
    }

    HitInfo traceRayAtTime(const Ray ray, const float rayTime, out float hitT, uint rayFlags = RAY_FLAG_NONE, uint instanceInclusionMask = 0xff)
    {
        AlphaTestHitFilter filter = { UseAlphaTest != 0 };
        return traceRayFilteredAtTime(ray, filter, rayTime, hitT, rayFlags, kNoEmissiveVisibilityEndpoint, instanceInclusionMask);
    }

    /** Apply a custom material filter to triangle candidates, preserving other geometry queries. */
    HitInfo traceRayFiltered<F : ITriangleHitFilter>(const Ray ray, F filter, out float hitT, uint rayFlags = RAY_FLAG_NONE,
                                                    const uint2 endpoint = kNoEmissiveVisibilityEndpoint, const uint instanceInclusionMask = 0xffu)
    {
        return traceRayFilteredAtTime(ray, filter, defaultFrameMotionTime(), hitT, rayFlags, endpoint, instanceInclusionMask);
    }

    HitInfo traceRayFilteredAtTime<F : ITriangleHitFilter>(const Ray ray, F filter, const float rayTime, out float hitT, uint rayFlags = RAY_FLAG_NONE,
                                                          const uint2 endpoint = kNoEmissiveVisibilityEndpoint, const uint instanceInclusionMask = 0xffu)
    {
        uint instance, primitive;
        float2 barycentrics;
        float t;
        HitInfo hit = {};
        hitT = 0.f;
        if (traverseBvhFiltered(ray, false, filter, instance, primitive, barycentrics, t, rayTime, rayFlags, endpoint, instanceInclusionMask))
        {
            TriangleHit triangleHit;
            triangleHit.instanceID.index = instance;
            triangleHit.primitiveIndex = primitive;
            triangleHit.barycentrics = barycentrics;
            hit = HitInfo(triangleHit);
            hitT = t;
        }
#if SCENE_SDF_GRID_COUNT > 0
        {
            // SDF grids compete with the closest triangle hit.
            const float sdfTMax = hit.isValid() ? hitT : ray.tMax;
            uint sdfInstance;
            SDFGridHitData sdfHitData;
            float sdfT;
            if (intersectSdfGrids(ray, sdfTMax, sdfInstance, sdfHitData, sdfT, instanceInclusionMask))
            {
                SDFGridHit sdfGridHit;
                sdfGridHit.instanceID.index = sdfInstance;
                sdfGridHit.hitData = sdfHitData;
                hit = HitInfo(sdfGridHit);
                hitT = sdfT;
            }
        }
#endif
#if SCENE_HAS_GEOMETRY_TYPE(GEOMETRY_TYPE_CURVE)
        {
            // Curve segments compete with the closest hit so far.
            const float curveTMax = hit.isValid() ? hitT : ray.tMax;
            uint curveInstance;
            uint curveSegment;
            float2 curveUV;
            float curveT;
            if (intersectCurves(ray, curveTMax, curveInstance, curveSegment, curveUV, curveT, instanceInclusionMask))
            {
                CurveHit curveHit;
                curveHit.instanceID.index = curveInstance;
                curveHit.primitiveIndex = curveSegment;
                curveHit.barycentrics = curveUV;
                hit = HitInfo(curveHit);
                hitT = curveT;
            }
        }
#endif
#if SCENE_HAS_GEOMETRY_TYPE(GEOMETRY_TYPE_DISPLACED_TRIANGLE_MESH)
        {
            // Displaced triangles compete with the closest hit so far.
            const float dispTMax = hit.isValid() ? hitT : ray.tMax;
            uint dispInstance;
            uint dispTriangle;
            DisplacedTriangleMeshIntersector::Attribs dispAttribs;
            float dispT;
            if (intersectDisplaced(ray, dispTMax, dispInstance, dispTriangle, dispAttribs, dispT, instanceInclusionMask))
            {
                DisplacedTriangleHit displacedHit;
                displacedHit.instanceID.index = dispInstance;
                displacedHit.primitiveIndex = dispTriangle;
                displacedHit.barycentrics = dispAttribs.barycentrics;
                displacedHit.displacement = dispAttribs.displacement;
                hit = HitInfo(displacedHit);
                hitT = dispT;
            }
        }
#endif
        return hit;
    }

    bool traceVisibilityRay(const Ray ray, uint rayFlags = RAY_FLAG_NONE, uint instanceInclusionMask = 0xff)
    {
        return traceVisibilityRayTo(ray, kNoEmissiveVisibilityEndpoint, rayFlags, instanceInclusionMask);
    }

    bool traceVisibilityRayAtTime(const Ray ray, const float rayTime, uint rayFlags = RAY_FLAG_NONE, uint instanceInclusionMask = 0xff)
    {
        return traceVisibilityRayToAtTime(ray, kNoEmissiveVisibilityEndpoint, rayTime, rayFlags, instanceInclusionMask);
    }

    bool traceVisibilityRayTo(const Ray ray, const uint2 endpoint, uint rayFlags = RAY_FLAG_NONE,
                              const uint instanceInclusionMask = 0xffu)
    {
        return traceVisibilityRayToAtTime(ray, endpoint, defaultFrameMotionTime(), rayFlags, instanceInclusionMask);
    }

    bool traceVisibilityRayToAtTime(const Ray ray, const uint2 endpoint, const float rayTime, uint rayFlags = RAY_FLAG_NONE,
                                    const uint instanceInclusionMask = 0xffu)
    {
        uint instance, primitive;
        float2 barycentrics;
        float t;
        AlphaTestHitFilter filter = { UseAlphaTest != 0 };
        if (traverseBvhFiltered(ray, true, filter, instance, primitive, barycentrics, t, rayTime, rayFlags, endpoint, instanceInclusionMask)) return false;
#if SCENE_SDF_GRID_COUNT > 0
        if (intersectSdfGridsAny(ray, instanceInclusionMask)) return false;
#endif
#if SCENE_HAS_GEOMETRY_TYPE(GEOMETRY_TYPE_CURVE)
        if (intersectCurvesAny(ray, instanceInclusionMask)) return false;
#endif
#if SCENE_HAS_GEOMETRY_TYPE(GEOMETRY_TYPE_DISPLACED_TRIANGLE_MESH)
        {
            uint instance;
            uint tri;
            DisplacedTriangleMeshIntersector::Attribs attribs;
            float t;
            if (intersectDisplaced(ray, ray.tMax, instance, tri, attribs, t, instanceInclusionMask)) return false;
        }
#endif
        return true;
    }
#ifdef MAX_TRANSPARENT_BOUNCES
    /** Trace a scatter ray while counting null events separately from BSDF vertices.
        Returns false when advancing through the last hit would exceed the transparent budget. */
    bool traceAlphaScatter(Ray ray, const uint maxTransparentBounces, inout uint transparentBounces,
                           inout SampleGenerator sg, out HitInfo hit, out float hitT, const bool primary = false)
    {
        return traceAlphaScatterAtTime(ray, defaultFrameMotionTime(), maxTransparentBounces, transparentBounces, sg, hit, hitT, primary);
    }

    bool traceAlphaScatterAtTime(Ray ray, const float rayTime, const uint maxTransparentBounces, inout uint transparentBounces,
                                 inout SampleGenerator sg, out HitInfo hit, out float hitT, const bool primary = false)
    {
#ifdef SCENE_HAS_ALPHA_BLEND
        while (true)
        {
            hit = traceRayAtTime(ray, rayTime, hitT);
            if (!hit.isValid() || !sampleAlphaBlendPassThrough(hit, sg, primary)) return true;
            if (transparentBounces >= maxTransparentBounces) return false;
            ++transparentBounces;
            ray.tMin = afterAlphaBlendHit(hitT);
        }
#else
        hit = traceRayAtTime(ray, rayTime, hitT);
        return true;
#endif
    }

    /** Direct-light transmittance for alpha-blended surfaces. Opaque-only scenes keep the any-hit query. */
    float traceAlphaTransmittance(Ray ray, const uint maxTransparentBounces, const uint2 endpoint)
    {
        return traceAlphaTransmittanceAtTime(ray, defaultFrameMotionTime(), maxTransparentBounces, endpoint);
    }

    float traceAlphaTransmittanceAtTime(Ray ray, const float rayTime, const uint maxTransparentBounces, const uint2 endpoint)
    {
#ifdef SCENE_HAS_ALPHA_BLEND
        float transmittance = 1.f;
        AlphaTestHitFilter filter = { UseAlphaTest != 0 };
        for (uint layer = 0u; ray.tMin <= ray.tMax; ++layer)
        {
            float hitT;
            const HitInfo hit = traceRayFilteredAtTime(ray, filter, rayTime, hitT, RAY_FLAG_NONE, endpoint);
            if (!hit.isValid()) break;
            if (layer >= maxTransparentBounces) return 0.f;
            transmittance *= 1.f - alphaBlendOpacity(hit);
            if (transmittance == 0.f) return 0.f;
            ray.tMin = afterAlphaBlendHit(hitT);
        }
        return transmittance;
#else
        return traceVisibilityRayToAtTime(ray, endpoint, rayTime) ? 1.f : 0.f;
#endif
    }
#endif
};
