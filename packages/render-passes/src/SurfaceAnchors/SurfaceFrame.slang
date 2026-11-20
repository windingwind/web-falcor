/**
 * SurfaceFrame: the surface frame of a point given by (geometry instance, triangle, barycentrics) at the current or
 * the previous pose, for rigid, skinned and morphed triangle meshes. Part of the H06 SkinnedSurfaceAnchors hook (see
 * SkinnedSurfaceAnchors.ts and docs/skinned-surface-anchors.md); SurfaceFrame.ts mirrors the frame math on the CPU.
 *
 * Use: `#include "Scene/SceneDefines.slangh"`, `import RenderPasses.SurfaceAnchors.SurfaceFrame;`, compile with the
 * scene defines (scene.getSceneDefines()) and bind the scene (scene.bindShaderData). Entry points:
 *   evalSurfaceFrame(instanceID, triangleIndex, barycentrics, previous)  any surface point;
 *   evalSurfaceFrameFromHit(hit, previous)                               a decoded HitInfo;
 *   evalSurfaceFrameFromPackedHit(packedHit, previous)                   a V-buffer texel (VBufferRaster or
 *                                                                        GBufferRaster `vbuffer`), the per-pixel use;
 *   isSurfaceAnchorInRange(instanceID, triangleIndex, instanceCount)     bounds check for indices from outside.
 * Barycentrics are the weights (w0, w1, w2) of the triangle's vertices 0, 1, 2 (TriangleHit.getBarycentricWeights()).
 *
 * Poses. Scene.animate deforms skinned and morphed meshes on the CPU into the scene vertex buffer and keeps the
 * deformed positions of the frame before in `prevVertices` (positions only), selected by the instance flag IsDynamic;
 * rigid instances keep their object-space vertices and move with `worldMatrices` / `prevWorldMatrices`. So:
 *  - positions: current = world matrix x scene vertices; previous = previous world matrix x (prevVertices for dynamic
 *    instances, scene vertices otherwise). Both run through the same code, so a mesh that did not move gives the same
 *    frame for both poses bit for bit, and the previous position of a frame equals the current one of the frame before;
 *  - shading normal: interpolated vertex normals, by the (previous) inverse-transpose world matrix. Dynamic instances
 *    have no previous normals, so their previous normal is the current one carried along with the triangle: expressed
 *    in the current triangle's edge frame and rebuilt in the previous triangle's (exact for rigid motion of the
 *    triangle, the identity when its corners did not move);
 *  - tangent, in this order: the interpolated vertex tangent of rigid instances (when tangent.w != 0); the triangle's
 *    UV gradient dP/du; a fixed orthonormal basis of the normal. Each candidate is orthogonalised against the shading
 *    normal. Dynamic instances skip the vertex tangent: Scene.animate skins positions and normals but leaves tangents
 *    in the bind pose, while the UV gradient follows the deformed triangle.
 * Degenerate triangles (twice the area at most kMinimumTriangleAreaRatio x the longest squared edge) keep their
 * interpolated position, take the shading normal as face normal (kFallbackNormal if that is zero too) and skip the UV
 * tangent; degenerate UVs (same test in UV space) skip the UV tangent.
 */
import Scene.Scene;
import Utils.Math.MathHelpers;

/** Frame flags. Values mirror SurfaceFrameFlags in SurfaceFrame.ts. */
/** Instance and triangle exist and the instance is a triangle mesh; nothing else is set without it. */
static const uint kSurfaceFrameValid = 0x1;
/** The triangle has (almost) no area at this pose. */
static const uint kSurfaceFrameDegenerateTriangle = 0x2;
/** The triangle's texture coordinates span (almost) no area. */
static const uint kSurfaceFrameDegenerateUv = 0x4;
/** The tangent is the interpolated vertex tangent. */
static const uint kSurfaceFrameTangentFromVertex = 0x8;
/** The tangent is the UV gradient dP/du; with neither tangent flag it is the fallback basis of the normal. */
static const uint kSurfaceFrameTangentFromUv = 0x10;

/**
 * Smallest |cross(e1, e2)| / (longest edge)^2 of a usable triangle. The ratio is scale free; float32 cross products
 * of well-shaped triangles stay far above 1e-6, slivers below it have normals dominated by rounding.
 * Mirrors kMinimumTriangleAreaRatio in SurfaceFrame.ts.
 */
static const float kMinimumTriangleAreaRatio = 1e-6f;
/** The same test for the UV triangle. Mirrors kMinimumUvAreaRatio in SurfaceFrame.ts. */
static const float kMinimumUvAreaRatio = 1e-6f;
/**
 * Smallest length, relative to the candidate, that a tangent candidate keeps after removing its normal component;
 * below it the candidate is within about 0.06 degrees of the normal and its direction is noise.
 * Mirrors kMinimumTangentRatio in SurfaceFrame.ts.
 */
static const float kMinimumTangentRatio = 1e-3f;
/** Normal of a frame without any usable normal (degenerate triangle with zero vertex normals). */
static const float3 kFallbackNormal = float3(0.f, 1.f, 0.f);

/** Surface frame of one point at one pose. All vectors are world space and unit length on valid frames. */
struct SurfaceFrame
{
    float3 positionW;    ///< Interpolated position.
    float3 faceNormalW;  ///< Geometric normal on the front-face side; the shading normal on degenerate triangles.
    float3 normalW;      ///< Interpolated shading normal (no normal map).
    float3 tangentW;     ///< Tangent orthogonal to normalW; see the file comment for its source.
    float bitangentSign; ///< bitangent = cross(normalW, tangentW) * bitangentSign (+1 or -1).
    float2 texC;         ///< Interpolated texture coordinate (the same at both poses).
    uint flags;          ///< kSurfaceFrame* bits.

    bool isValid()
    {
        return (flags & kSurfaceFrameValid) != 0;
    }

    float3 getBitangent()
    {
        return cross(normalW, tangentW) * bitangentSign;
    }
};

/**
 * True when the instance is a plain triangle mesh. Reads the instance's own type: Scene.getGeometryInstanceType()
 * compares against customPrimitiveInstanceOffset, which the web scene leaves at 0, so it reports every instance as
 * Custom.
 */
bool isTriangleMeshInstance(const GeometryInstanceID instanceID)
{
    return gScene.getGeometryInstance(instanceID).getType() == GeometryType::TriangleMesh;
}

/** The frame returned for points that are not on a triangle mesh: all zero, no flag set. */
SurfaceFrame makeInvalidSurfaceFrame()
{
    SurfaceFrame frame;
    frame.positionW = float3(0.f);
    frame.faceNormalW = float3(0.f);
    frame.normalW = float3(0.f);
    frame.tangentW = float3(0.f);
    frame.bitangentSign = 0.f;
    frame.texC = float2(0.f);
    frame.flags = 0;
    return frame;
}

/**
 * True when `instanceID` is one of the scene's `instanceCount` geometry instances, is a triangle mesh, and has a
 * triangle `triangleIndex`. Check indices that do not come from the scene's own V-buffer before evalSurfaceFrame.
 */
bool isSurfaceAnchorInRange(const GeometryInstanceID instanceID, const uint triangleIndex, const uint instanceCount)
{
    if (instanceID.index >= instanceCount) return false;
    if (!isTriangleMeshInstance(instanceID)) return false;
    return triangleIndex < gScene.getMeshDesc(instanceID).getTriangleCount();
}

/** True when the triangle (a, b, c) spans less than `minimumRatio` x its longest squared edge (also for NaN). */
bool isDegenerateTriangle(const float3 a, const float3 b, const float3 c, const float minimumRatio)
{
    const float3 ab = b - a;
    const float3 ac = c - a;
    const float3 bc = c - b;
    const float longestSquared = max(dot(ab, ab), max(dot(ac, ac), dot(bc, bc)));
    return !(length(cross(ab, ac)) > minimumRatio * longestSquared);
}

/** isDegenerateTriangle() for a triangle in UV space. */
bool isDegenerateUvTriangle(const float2 a, const float2 b, const float2 c)
{
    return isDegenerateTriangle(float3(a, 0.f), float3(b, 0.f), float3(c, 0.f), kMinimumUvAreaRatio);
}

/**
 * Carries the direction `d` from the triangle (a0, a1, a2) to the triangle (b0, b1, b2): its coordinates in the first
 * triangle's edge frame (first edge, in-plane perpendicular, face normal) applied to the second's. Identical corners
 * return `d` unchanged; a degenerate triangle on either side too.
 */
float3 transferDirection(const float3 d, const float3 a0, const float3 a1, const float3 a2, const float3 b0, const float3 b1, const float3 b2)
{
    if (all(a0 == b0) && all(a1 == b1) && all(a2 == b2)) return d;
    if (isDegenerateTriangle(a0, a1, a2, kMinimumTriangleAreaRatio) || isDegenerateTriangle(b0, b1, b2, kMinimumTriangleAreaRatio)) return d;
    const float3 fromX = normalize(a1 - a0);
    const float3 fromZ = normalize(cross(a1 - a0, a2 - a0));
    const float3 fromY = cross(fromZ, fromX);
    const float3 toX = normalize(b1 - b0);
    const float3 toZ = normalize(cross(b1 - b0, b2 - b0));
    const float3 toY = cross(toZ, toX);
    return dot(d, fromX) * toX + dot(d, fromY) * toY + dot(d, fromZ) * toZ;
}

/** `candidate` without its component along the unit `normal`, normalised; false when too little of it remains. */
bool orthogonalizeTangent(const float3 candidate, const float3 normal, out float3 tangent)
{
    const float3 residual = candidate - normal * dot(normal, candidate);
    const float residualLength = length(residual);
    tangent = residual / residualLength;
    return residualLength > kMinimumTangentRatio * length(candidate);
}

/**
 * The frame of the point with weights `barycentrics` on the world-space triangle (p0, p1, p2), given its interpolated
 * world shading normal (not normalised) and vertex tangent (w = 0: none), and its vertex texture coordinates.
 * Mirrors buildSurfaceFrame() in SurfaceFrame.ts.
 */
SurfaceFrame buildSurfaceFrame(
    const float3 p0,
    const float3 p1,
    const float3 p2,
    const float3 interpolatedNormal,
    const float4 interpolatedTangent,
    const float2 uv0,
    const float2 uv1,
    const float2 uv2,
    const float3 barycentrics,
    const bool frontFaceClockwise
)
{
    SurfaceFrame frame;
    frame.flags = kSurfaceFrameValid;
    frame.positionW = p0 * barycentrics.x + p1 * barycentrics.y + p2 * barycentrics.z;
    frame.texC = uv0 * barycentrics.x + uv1 * barycentrics.y + uv2 * barycentrics.z;

    const float3 e1 = p1 - p0;
    const float3 e2 = p2 - p0;
    const bool degenerate = isDegenerateTriangle(p0, p1, p2, kMinimumTriangleAreaRatio);
    if (degenerate) frame.flags |= kSurfaceFrameDegenerateTriangle;
    float3 faceNormal = normalize(cross(e1, e2));
    if (frontFaceClockwise) faceNormal = -faceNormal;

    const float normalLength = length(interpolatedNormal);
    if (normalLength > 0.f)
        frame.normalW = interpolatedNormal / normalLength;
    else
        frame.normalW = degenerate ? kFallbackNormal : faceNormal;
    frame.faceNormalW = degenerate ? frame.normalW : faceNormal;

    const float2 duv1 = uv1 - uv0;
    const float2 duv2 = uv2 - uv0;
    const bool degenerateUv = isDegenerateUvTriangle(uv0, uv1, uv2);
    if (degenerateUv) frame.flags |= kSurfaceFrameDegenerateUv;

    float3 tangent;
    if (interpolatedTangent.w != 0.f && orthogonalizeTangent(interpolatedTangent.xyz, frame.normalW, tangent))
    {
        frame.tangentW = tangent;
        frame.bitangentSign = interpolatedTangent.w < 0.f ? -1.f : 1.f;
        frame.flags |= kSurfaceFrameTangentFromVertex;
        return frame;
    }
    if (!degenerate && !degenerateUv)
    {
        // dP/du and dP/dv solve e1 = dP/du duv1.x + dP/dv duv1.y, e2 = dP/du duv2.x + dP/dv duv2.y.
        const float determinant = duv1.x * duv2.y - duv2.x * duv1.y;
        const float3 dPdu = (e1 * duv2.y - e2 * duv1.y) / determinant;
        const float3 dPdv = (e2 * duv1.x - e1 * duv2.x) / determinant;
        if (orthogonalizeTangent(dPdu, frame.normalW, tangent))
        {
            frame.tangentW = tangent;
            frame.bitangentSign = dot(cross(frame.normalW, tangent), dPdv) < 0.f ? -1.f : 1.f;
            frame.flags |= kSurfaceFrameTangentFromUv;
            return frame;
        }
    }
    // Fixed basis of the normal (Duff et al. 2017, "Building an Orthonormal Basis, Revisited"): deterministic and
    // continuous except across the plane n.z = 0.
    float3 bitangent;
    branchlessONB(frame.normalW, frame.tangentW, bitangent);
    frame.bitangentSign = 1.f;
    return frame;
}

/** Weighted sum of three values; the same order of operations everywhere keeps both poses bitwise comparable. */
float3 interpolate3(const float3 a, const float3 b, const float3 c, const float3 weights)
{
    return a * weights.x + b * weights.y + c * weights.z;
}

/**
 * The surface frame of the point with weights `barycentrics` on triangle `triangleIndex` of geometry instance
 * `instanceID`, at the current pose or, with `previous`, at the previous pose (see the file comment). Indices must be
 * in range (isSurfaceAnchorInRange); instances that are not triangle meshes return makeInvalidSurfaceFrame().
 */
SurfaceFrame evalSurfaceFrame(const GeometryInstanceID instanceID, const uint triangleIndex, const float3 barycentrics, const bool previous)
{
    if (!isTriangleMeshInstance(instanceID)) return makeInvalidSurfaceFrame();
    const GeometryInstanceData instance = gScene.getGeometryInstance(instanceID);
    const uint3 localIndices = gScene.getLocalIndices(instance.ibOffset, triangleIndex, (instance.flags & uint(GeometryInstanceFlags::Use16BitIndices)) != 0);
    const uint3 indices = localIndices + instance.vbOffset;
    const StaticVertexData v0 = gScene.getVertex(indices.x);
    const StaticVertexData v1 = gScene.getVertex(indices.y);
    const StaticVertexData v2 = gScene.getVertex(indices.z);

    const bool dynamic = instance.isDynamic();
    const float3 objectNormal = interpolate3(v0.normal, v1.normal, v2.normal, barycentrics);
    float4 objectTangent = v0.tangent * barycentrics.x + v1.tangent * barycentrics.y + v2.tangent * barycentrics.z;
    // Dynamic instances keep bind-pose tangents (see the file comment); w = 0 means "no vertex tangent".
    objectTangent.w = dynamic ? 0.f : sign(objectTangent.w);

    // One code path for both poses: only the matrices and, for dynamic instances, the vertex positions differ.
    const bool previousDynamic = previous && dynamic;
    const float4x4 world = previous ? gScene.loadPrevWorldMatrix(instance.globalMatrixID) : gScene.loadWorldMatrix(instance.globalMatrixID);
    const float3x3 inverseTransposeWorld = previous && !dynamic
        ? gScene.loadPrevInverseTransposeWorldMatrix(instance.globalMatrixID)
        : gScene.loadInverseTransposeWorldMatrix(instance.globalMatrixID);
    float3 o0 = v0.position;
    float3 o1 = v1.position;
    float3 o2 = v2.position;
    if (previousDynamic)
    {
        const uint3 prevIndices = localIndices + gScene.meshes[instance.geometryID].prevVbOffset;
        o0 = gScene.prevVertices[prevIndices.x].position;
        o1 = gScene.prevVertices[prevIndices.y].position;
        o2 = gScene.prevVertices[prevIndices.z].position;
    }
    const float3 p0 = mul(world, float4(o0, 1.f)).xyz;
    const float3 p1 = mul(world, float4(o1, 1.f)).xyz;
    const float3 p2 = mul(world, float4(o2, 1.f)).xyz;

    // For dynamic instances inverseTransposeWorld is the current one: the vertex normals are current-pose normals.
    float3 normal = mul(inverseTransposeWorld, objectNormal);
    if (previousDynamic)
    {
        const float4x4 currentWorld = gScene.loadWorldMatrix(instance.globalMatrixID);
        const float3 c0 = mul(currentWorld, float4(v0.position, 1.f)).xyz;
        const float3 c1 = mul(currentWorld, float4(v1.position, 1.f)).xyz;
        const float3 c2 = mul(currentWorld, float4(v2.position, 1.f)).xyz;
        normal = transferDirection(normal, c0, c1, c2, p0, p1, p2);
    }
    const float4 tangent = float4(mul((float3x3)world, objectTangent.xyz), objectTangent.w);
    return buildSurfaceFrame(p0, p1, p2, normal, tangent, v0.texCrd, v1.texCrd, v2.texCrd, barycentrics, gScene.isWorldFrontFaceCW(instanceID));
}

/** evalSurfaceFrame() of a hit; hits that are not on a triangle mesh (and misses) return makeInvalidSurfaceFrame(). */
SurfaceFrame evalSurfaceFrameFromHit(const HitInfo hit, const bool previous)
{
    if (!hit.isValid() || hit.getType() != HitType::Triangle) return makeInvalidSurfaceFrame();
    const TriangleHit triangleHit = hit.getTriangleHit();
    return evalSurfaceFrame(triangleHit.instanceID, triangleHit.primitiveIndex, triangleHit.getBarycentricWeights(), previous);
}

/**
 * evalSurfaceFrame() of a V-buffer texel (`vbuffer` of VBufferRaster or GBufferRaster): the per-pixel entry point,
 * e.g. `const SurfaceFrame frame = evalSurfaceFrameFromPackedHit(gVBuffer[pixel], false);`. Background texels return
 * makeInvalidSurfaceFrame().
 */
SurfaceFrame evalSurfaceFrameFromPackedHit(const PackedHitInfo packedHit, const bool previous)
{
    return evalSurfaceFrameFromHit(HitInfo(packedHit), previous);
}
