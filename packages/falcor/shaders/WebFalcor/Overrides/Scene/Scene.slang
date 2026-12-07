/**
 * WebFalcor override of Scene/Scene.slang (docs §4.3, §6.2).
 * Diff vs upstream: grids/sdfGrids resource-struct arrays (unsupported in WGSL)
 * become single instances; index-based access ignores the index. Scenes with
 * more than one grid volume / SDF grid are unsupported until the volume
 * milestone introduces packed storage. Face normals of degenerate (collinear /
 * zero-area) triangles fall back to the shading normal instead of NaN
 * (normalizeFaceNormal; docs/degenerate-face-normal.md).
 */
/***************************************************************************
 # Copyright (c) 2015-24, NVIDIA CORPORATION. All rights reserved.
 #
 # Redistribution and use in source and binary forms, with or without
 # modification, are permitted provided that the following conditions
 # are met:
 #  * Redistributions of source code must retain the above copyright
 #    notice, this list of conditions and the following disclaimer.
 #  * Redistributions in binary form must reproduce the above copyright
 #    notice, this list of conditions and the following disclaimer in the
 #    documentation and/or other materials provided with the distribution.
 #  * Neither the name of NVIDIA CORPORATION nor the names of its
 #    contributors may be used to endorse or promote products derived
 #    from this software without specific prior written permission.
 #
 # THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS "AS IS" AND ANY
 # EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
 # IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR
 # PURPOSE ARE DISCLAIMED.  IN NO EVENT SHALL THE COPYRIGHT OWNER OR
 # CONTRIBUTORS BE LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL,
 # EXEMPLARY, OR CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED TO,
 # PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES; LOSS OF USE, DATA, OR
 # PROFITS; OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY
 # OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT
 # (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
 # OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
 **************************************************************************/
#include "SceneDefines.slangh"

__exported import Scene.HitInfo;
__exported import Scene.SceneTypes;
__exported import Scene.Camera.Camera;
__exported import Scene.Lights.LightData;
__exported import Scene.Lights.LightCollection;
__exported import Scene.Lights.LightProfile;
__exported import Scene.Lights.EnvMap;
__exported import Scene.Material.MaterialSystem;
__exported import Scene.Volume.GridVolume;
__exported import Scene.SDFs.SDFGrid;

import Utils.Attributes;
import Utils.Math.MathHelpers;
import Utils.Math.MatrixUtils;
import Utils.Geometry.GeometryHelpers;
import Utils.SlangUtils;
import Scene.SDFs.SDFVoxelCommon;
import Scene.Displacement.DisplacementMapping;
import Rendering.Materials.TexLODHelpers;

#ifndef SCENE_GEOMETRY_TYPES
// This error occurs when a shader imports Scene.slang without setting the defines
// returned by Scene::getSceneDefines().
#error "SCENE_GEOMETRY_TYPES not defined!"
#endif

// ---------------------------------------------------------------------------
// WebFalcor: face normals of degenerate triangles (docs/degenerate-face-normal.md).
//
// A collinear or zero-area triangle has cross(e1, e2) = 0, and normalize() of a zero (or denormal) vector is NaN. The
// rasterizer still covers single pixels of exactly collinear triangles (the vertices snapped to the subpixel grid are
// no longer collinear), so such NaNs reach the G-buffer and everything that offsets along the face normal. Every face
// normal built in this module therefore normalizes only vectors that pass isNormalizable(); a degenerate triangle gets
// the shading normal instead, else a fixed axis. For every other triangle the arithmetic is unchanged (same operations
// in the same order), so the results stay bit-identical.

/** Bits of the float32 exponent field; all set = inf or NaN (IEEE 754 binary32). */
static const uint kFaceNormalFloatExponentMask = 0x7f800000u;

/** Smallest squared length that normalize() maps to a finite unit vector: FLT_MIN = 2^-126, the smallest normal
    float32. From there on rsqrt(lengthSq) <= 2^63 stays finite; below it the vector is zero or denormal (and denormals
    may be flushed to zero). This is the documented degeneracy threshold of the face-normal guard: it only catches
    triangles without a computable normal, never thin but valid ones. */
static const float kMinNormalizableLengthSq = 1.175494351e-38f;

/** Face normal of a degenerate triangle whose shading normal is unusable too (e.g. zero vertex normals): +Z, the same
    default the glTF importer gives vertices whose faces are all degenerate (GltfImporter.ts generateSmoothNormals). Any
    finite unit vector keeps the normal offsets (shadow-map bias, ray origins) finite; none is "right" for such a
    triangle, which has no orientation. */
static const float3 kDegenerateFaceNormal = float3(0.f, 0.f, 1.f);

/** True when x is neither inf nor NaN. A bit test rather than isinf/isnan: WGSL lets implementations assume that
    floats are finite and fold those checks away. */
bool isFiniteSceneFloat(float x)
{
    return (asuint(x) & kFaceNormalFloatExponentMask) != kFaceNormalFloatExponentMask;
}

/** True when every component of v is finite. */
bool isAllFinite(float3 v)
{
    return isFiniteSceneFloat(v.x) && isFiniteSceneFloat(v.y) && isFiniteSceneFloat(v.z);
}

/** True when every component of v is finite. */
bool isAllFinite(float4 v)
{
    return isFiniteSceneFloat(v.x) && isFiniteSceneFloat(v.y) && isFiniteSceneFloat(v.z) && isFiniteSceneFloat(v.w);
}

/** True when normalize(n) is a finite unit vector (finite squared length of at least kMinNormalizableLengthSq). */
bool isNormalizable(float3 n)
{
    const float lengthSq = dot(n, n);
    return isFiniteSceneFloat(lengthSq) && lengthSq >= kMinNormalizableLengthSq;
}

/** Face normal to use for a degenerate triangle: the (unnormalized) shading normal when it normalizes, else
    kDegenerateFaceNormal. The shading normal is the best stand-in: it is what the material shades with, and it lies
    on the front side the face normal would have. */
float3 getDegenerateFaceNormal(float3 shadingNormal)
{
    return isNormalizable(shadingNormal) ? normalize(shadingNormal) : kDegenerateFaceNormal;
}

/** normalize(faceNormal) for a valid triangle; getDegenerateFaceNormal(shadingNormal) when faceNormal does not
    normalize (collinear or zero-area triangle, or non-finite input).
    \param[in] faceNormal Unnormalized face normal, e.g. cross(e1, e2) (in the space of shadingNormal).
    \param[in] shadingNormal Unnormalized fallback normal (interpolated vertex normal), may be zero.
    \return Finite unit vector.
*/
float3 normalizeFaceNormal(float3 faceNormal, float3 shadingNormal)
{
    return isNormalizable(faceNormal) ? normalize(faceNormal) : getDegenerateFaceNormal(shadingNormal);
}

/** Scene data required for rendering.
*/
/** WebFalcor: a grid's stats and the byte offset of its NanoVDB grid in gScene.gridData (48 B). */
struct GridInfo
{
    int3 minIndex;
    float minValue;
    int3 maxIndex;
    float maxValue;
    uint baseAddress;
    uint brickZ; // z offset of this grid's bricks in the shared range/indirection textures
    uint atlasZ; // z offset of its atlas in the shared atlas texture
    uint _pad2;
};

struct Scene
{
    // Raytracing
    // WebFalcor SoftwareRT (docs §5): BVH buffers consumed by the
    // RaytracingInline override. Nodes: 2x float4 each; tris: 3x float4 each.
    // One merged buffer (storage-buffer budget: 16 per stage on the dev GPU):
    // BVH nodes at [0, webfalcorBvhTrisOffset), triangles after.
    StructuredBuffer<float4> webfalcorBvhNodes;
    uint webfalcorBvhTrisOffset;

    // WebFalcor SoftwareRT: SDF grid instances live at
    // [webfalcorSdfInstanceFirst, +Count) in geometryInstances and are
    // intersected by a linear loop in the RaytracingInline override
    // (procedural AABBs have no software-BVH entries; counts are tiny).
    uint webfalcorSdfInstanceFirst;
    uint webfalcorSdfInstanceCount;

    // Curve instances occupy [webfalcorCurveInstanceFirst, +Count) in
    // geometryInstances (after SDF instances; not in the triangle BVH).
    uint webfalcorCurveInstanceFirst;
    uint webfalcorCurveInstanceCount;
    // Curve segment-AABB BVH rides in webfalcorBvhNodes: nodes at
    // [webfalcorCurveBvhOffset, webfalcorCurvePrimOffset), prim entries
    // ((instance << 24) | segment) packed 4-per-float4 after.
    uint webfalcorCurveBvhOffset;
    uint webfalcorCurvePrimOffset;
    // Displaced-triangle AABB BVH region (same merged buffer; prim entries
    // (meshInstance << 24) | triangleIndex).
    uint webfalcorDisplacedBvhOffset;
    uint webfalcorDisplacedPrimOffset;
#if defined(SCENE_HAS_MOTION_BLUR) && SCENE_HAS_MOTION_BLUR
    // A409: object motion blur payload packed inside webfalcorBvhNodes (zero extra storage buffers).
    uint webfalcorMotionSteps;
    uint webfalcorMotionInstanceOffset;
    uint webfalcorMotionEmissiveOffset;
    float webfalcorMotionFrameTime;
#endif
    // SparseBrickSet/SparseVoxelSet: procedural-primitive count + a BVH over
    // the primitive AABBs (no procedural BLAS on the software RT path). The
    // RaytracingInline override traverses this to prune tens of thousands of
    // voxel AABBs to the few a ray crosses. Zero/empty for other grid types.
    uint webfalcorSdfBrickCount;
    // One merged buffer (16-storage-buffer budget): a 2x float4 header per SDF instance (BVH root,
    // SBS grid fields), BVH nodes (2x float4 each), then primitive indices packed 4-per-float4.
    StructuredBuffer<float4> webfalcorSdfBvh;
    uint webfalcorSdfPrimOffset; // float4 index where the packed prim indices begin

    // WebFalcor: RaytracingAccelerationStructure has no WGSL representation
    // (slangc emits an invalid empty-typed binding). Removed for the raster
    // path; M6's SoftwareRT binds its BVH via SceneRayQuery instead.

    // Instance transforms
    // WebFalcor: world + inverse-transpose matrices share ONE buffer each for
    // current/prev (storage-buffer budget, same pattern as the BVH merge):
    // world at [0, webfalcorInvTransposeOffset), inverse-transpose after.
    [root] StructuredBuffer<float4x4> worldMatrices;
    StructuredBuffer<float4x4> prevWorldMatrices;
    uint webfalcorInvTransposeOffset;

    // Instances
    [root] StructuredBuffer<GeometryInstanceData> geometryInstances;

    // Triangle meshes
    StructuredBuffer<MeshDesc> meshes;

    /// Vertex data for this frame.
    SplitVertexBuffer vertices;
#if SCENE_HAS_UV1
    StructuredBuffer<float2> texCrd1;                               ///< WebFalcor: TEXCOORD_1 per global vertex (glTF material slots).
#endif

    StructuredBuffer<PrevVertexData> prevVertices;                  ///< Vertex data for the previous frame, for dynamic meshes only.
#if SCENE_HAS_INDEXED_VERTICES
    /// Vertex indices, three indices per triangle packed tightly. The format is specified per mesh.
    SplitIndexBuffer indexData;
#endif

    // Curves
    StructuredBuffer<CurveDesc> curves;

    StructuredBuffer<StaticCurveVertexData> curveVertices;
    StructuredBuffer<DynamicCurveVertexData> prevCurveVertices;
    ByteAddressBuffer curveIndices;

    // SDF Grids
    // WebFalcor: WGSL has no arrays of resource-bearing structs; single instance
    // (multi-grid packing lands with the volume work, docs §6.2).
    SDFGrid sdfGrid0;

    // Procedural primitives
    StructuredBuffer<AABB> proceduralPrimitiveAABBs;                ///< Global list of AABBs for procedural primitives (curves, custom primitives, etc.).

    // Custom primitives
    uint customPrimitiveInstanceOffset;
    uint customPrimitiveInstanceCount;
    uint customPrimitiveAABBOffset;
    StructuredBuffer<CustomPrimitiveDesc> customPrimitives;

    // Materials
    ParameterBlock<MaterialSystem> materials;

    // Lights and camera
    uint lightCount;
    StructuredBuffer<LightData> lights;
    LightCollection lightCollection;
    EnvMap envMap;
    Camera camera;

    // Grid volumes
    uint gridVolumeCount;
    StructuredBuffer<GridVolume> gridVolumes;
    // WebFalcor: every grid's NanoVDB data shares one buffer (no binding arrays); gridInfos holds
    // each grid's stats, byte offset and brick z offsets (the grids' bricks stack along z in shared textures).
    StructuredBuffer<uint> gridData;
    StructuredBuffer<GridInfo> gridInfos;
    Texture3D<float2> gridRangeTex;
    Texture3D<uint4> gridIndirectionTex;
    Texture3D<float> gridAtlasTex;

    // Geometry access

    /** Return the geometry type for a given global geometry instance ID.
        \param[in] instanceID Global geometry instance ID.
        \return The type of geometry this instance represents.
    */
    GeometryType getGeometryInstanceType(const GeometryInstanceID instanceID)
    {
        if (instanceID.index >= customPrimitiveInstanceOffset) return GeometryType::Custom;
        return geometryInstances[instanceID.index].getType();
    }

    // Mesh and instance data access

    float4x4 loadWorldFromInstance(const uint matrixID)
    {
        return loadWorldMatrix(matrixID);
    }

    float4x4 loadInstanceFromWorld(const uint matrixID)
    {
        return transpose(worldMatrices[webfalcorInvTransposeOffset + matrixID]);
    }

    float4x4 getWorldFromInstance(const GeometryInstanceID instanceID)
    {
        const uint matrixID = geometryInstances[instanceID.index].globalMatrixID;
        return loadWorldFromInstance(matrixID);
    }

    float4x4 getInstanceFromWorld(const GeometryInstanceID instanceID)
    {
        const uint matrixID = geometryInstances[instanceID.index].globalMatrixID;
        return loadInstanceFromWorld(matrixID);
    }

    float4x4 loadWorldMatrix(const uint matrixID)
    {
        return worldMatrices[matrixID];
    }

    float4x4 loadPrevWorldMatrix(const uint matrixID)
    {
        return prevWorldMatrices[matrixID];
    }

    float3x3 loadInverseTransposeWorldMatrix(const uint matrixID)
    {
        return float3x3(worldMatrices[webfalcorInvTransposeOffset + matrixID]);
    }

    float3x3 loadPrevInverseTransposeWorldMatrix(const uint matrixID)
    {
        return float3x3(prevWorldMatrices[webfalcorInvTransposeOffset + matrixID]);
    }

    float4x4 getWorldMatrix(const GeometryInstanceID instanceID)
    {
        uint matrixID = geometryInstances[instanceID.index].globalMatrixID;
        return loadWorldMatrix(matrixID);
    }

    float4x4 getPrevWorldMatrix(const GeometryInstanceID instanceID)
    {
        uint matrixID = geometryInstances[instanceID.index].globalMatrixID;
        return loadPrevWorldMatrix(matrixID);
    }

    float3x3 getInverseTransposeWorldMatrix(const GeometryInstanceID instanceID)
    {
        uint matrixID = geometryInstances[instanceID.index].globalMatrixID;
        return loadInverseTransposeWorldMatrix(matrixID);
    }

    float3x3 getPrevInverseTransposeWorldMatrix(const GeometryInstanceID instanceID)
    {
        uint matrixID = geometryInstances[instanceID.index].globalMatrixID;
        return loadPrevInverseTransposeWorldMatrix(matrixID);
    }

    bool isWorldMatrixFlippedWinding(const GeometryInstanceID instanceID)
    {
        return (geometryInstances[instanceID.index].flags & uint(GeometryInstanceFlags::TransformFlipped)) != 0;
    }

    bool isObjectFrontFaceCW(const GeometryInstanceID instanceID)
    {
        return (geometryInstances[instanceID.index].flags & uint(GeometryInstanceFlags::IsObjectFrontFaceCW)) != 0;
    }

    bool isWorldFrontFaceCW(const GeometryInstanceID instanceID)
    {
        return (geometryInstances[instanceID.index].flags & uint(GeometryInstanceFlags::IsWorldFrontFaceCW)) != 0;
    }

    GeometryInstanceData getGeometryInstance(const GeometryInstanceID instanceID)
    {
        return geometryInstances[instanceID.index];
    }

    MeshDesc getMeshDesc(const GeometryInstanceID instanceID)
    {
        return meshes[geometryInstances[instanceID.index].geometryID];
    }

    // Materials access

    /** Return the material ID for a geometry instance.
        \param[in] instanceID Global geometry instance ID.
        \return Material ID.
    */
    uint getMaterialID(const GeometryInstanceID instanceID)
    {
        return geometryInstances[instanceID.index].materialID;
    };

    // Lights access

    uint getLightCount()
    {
        return lightCount;
    }

    LightData getLight(uint lightIndex)
    {
        return lights[lightIndex];
    }

    // Volume access

    uint getGridCount()
    {
        return SCENE_GRID_COUNT;
    }

    void getGrid(const uint gridIndex, out Grid grid)
    {
        const GridInfo info = gridInfos[gridIndex];
        grid.minIndex = info.minIndex;
        grid.minValue = info.minValue;
        grid.maxIndex = info.maxIndex;
        grid.maxValue = info.maxValue;
        grid.baseAddress = info.baseAddress;
        grid.brickZ = info.brickZ;
        grid.atlasZ = info.atlasZ;
        grid.buf = gridData;
        grid.rangeTex = gridRangeTex;
        grid.indirectionTex = gridIndirectionTex;
        grid.atlasTex = gridAtlasTex;
    }

    uint getGridVolumeCount()
    {
        return gridVolumeCount;
    }

    GridVolume getGridVolume(const uint volumeIndex)
    {
        return gridVolumes[volumeIndex];
    }

    // Geometry access

    /** Returns the local vertex indices for a given triangle.
        \param[in] ibOffset Offset into the index buffer.
        \param[in] triangleIndex Index of the triangle.
        \param[in] use16Bit Flag indicating that the indices are stored in 16-bit format.
        \return Vertex indices local to the current mesh.
    */
    uint3 getLocalIndices(const uint ibOffset, const uint triangleIndex, const bool use16Bit)
    {
#if SCENE_HAS_INDEXED_VERTICES
        // Determine what format of the indices.
        // It's only if the scene has mixed formats that we incur the cost of checking the flag bit.
#if SCENE_HAS_16BIT_INDICES && SCENE_HAS_32BIT_INDICES
        bool read16Bit = use16Bit;
#elif SCENE_HAS_16BIT_INDICES
        bool read16Bit = true;
#elif SCENE_HAS_32BIT_INDICES
        bool read16Bit = false;
#else
        #error Scene vertex formats are not specified
#endif
        // Load the vertex indices.
        uint baseIndex = ibOffset * 4;
        uint3 vtxIndices;
        if (read16Bit)
        {
            vtxIndices = (uint3)indexData.Load16b(ibOffset, triangleIndex);
        }
        else
        {
            vtxIndices = indexData.Load32b(ibOffset, triangleIndex);
        }
#else // !SCENE_HAS_INDEXED_VERTICES
        uint baseIndex = triangleIndex * 3;
        uint3 vtxIndices = { baseIndex, baseIndex + 1, baseIndex + 2 };
#endif
        return vtxIndices;
    }

    /** Returns the global vertex indices for a given triangle.
        \param[in] meshID Mesh ID.
        \param[in] triangleIndex Index of the triangle in the given mesh.
        \return Vertex indices into the global vertex buffer.
    */
    uint3 getIndices(const uint meshID, const uint triangleIndex)
    {
        const MeshDesc mesh = meshes[meshID];
        uint3 vtxIndices = getLocalIndices(mesh.ibOffset, triangleIndex, mesh.flags & uint(MeshFlags::Use16BitIndices));
        vtxIndices += mesh.vbOffset;
        return vtxIndices;
    }

    /** Returns the global vertex indices for a given triangle.
        \param[in] instanceID Geometry instance ID of the mesh.
        \param[in] triangleIndex Index of the triangle in the given mesh.
        \return Vertex indices into the global vertex buffer.
    */
    uint3 getIndices(const GeometryInstanceID instanceID, const uint triangleIndex)
    {
        const GeometryInstanceData instance = getGeometryInstance(instanceID);
        uint3 vtxIndices = getLocalIndices(instance.ibOffset, triangleIndex, instance.flags & uint(GeometryInstanceFlags::Use16BitIndices));
        vtxIndices += instance.vbOffset;
        return vtxIndices;
    }

    /** Returns vertex data for a vertex.
        \param[in] index Global vertex index.
        \return Vertex data.
    */
    StaticVertexData getVertex(const uint index)
    {
        return vertices[index].unpack();
    }

    /** WebFalcor: TEXCOORD_1 of a vertex when the scene carries it (SCENE_HAS_UV1), else the given TEXCOORD_0.
        \param[in] index Global vertex index.
        \param[in] texCrd0 The vertex's TEXCOORD_0 (the fallback).
    */
    float2 getTexCrd1(const uint index, const float2 texCrd0)
    {
#if SCENE_HAS_UV1
        return texCrd1[index];
#else
        return texCrd0;
#endif
    }

    /** WebFalcor: fills v.texC1 for a triangle (SCENE_HAS_UV1 only). */
    void interpolateTexCrd1(inout VertexData v, const uint3 vtxIndices, const float3 barycentrics)
    {
#if SCENE_HAS_UV1
        v.texC1 = texCrd1[vtxIndices[0]] * barycentrics[0] + texCrd1[vtxIndices[1]] * barycentrics[1] + texCrd1[vtxIndices[2]] * barycentrics[2];
#endif
    }

    /** Returns a triangle's face normal in object space.
        \param[in] vertices Unpacked fetched vertices which can be used for further computations involving individual vertices.
        \param[in] isFrontFaceCW True if front-facing side has clockwise winding in object space.
        \param[out] Face normal in object space (normalized), or float3(0) for a degenerate (collinear or zero-area)
            triangle; the caller substitutes getDegenerateFaceNormal() after its transform (WebFalcor).
    */
    float3 getFaceNormalInObjectSpace(const StaticVertexData vertices[3], const bool isFrontFaceCW)
    {
        float3 p0 = vertices[0].position;
        float3 p1 = vertices[1].position;
        float3 p2 = vertices[2].position;
        float3 N = cross(p1 - p0, p2 - p0);
        if (!isNormalizable(N)) return float3(0.f);
        N = normalize(N);
        return isFrontFaceCW ? -N : N;
    }

    /** WebFalcor: a triangle's unnormalized face normal in world space (the inverse transpose applied to the
        winding-oriented object-space cross product). Zero for a degenerate triangle.
    */
    float3 getUnnormalizedFaceNormalW(const GeometryInstanceID instanceID, const uint triangleIndex)
    {
        uint3 vtxIndices = getIndices(instanceID, triangleIndex);
        float3 p0 = vertices[vtxIndices[0]].position;
        float3 p1 = vertices[vtxIndices[1]].position;
        float3 p2 = vertices[vtxIndices[2]].position;
        float3 N = cross(p1 - p0, p2 - p0);
        if (isObjectFrontFaceCW(instanceID)) N = -N;
        float3x3 worldInvTransposeMat = getInverseTransposeWorldMatrix(instanceID);
        return mul(worldInvTransposeMat, N);
    }

    /** Returns a triangle's face normal in world space.
        WebFalcor: a degenerate triangle gets its mean vertex normal (the shading normal at the centroid), else
        kDegenerateFaceNormal. Callers that have the interpolated shading normal at hand use the overload below.
        \param[in] instanceID Geometry instance ID of the mesh.
        \param[in] triangleIndex Index of the triangle in the given mesh.
        \param[out] Face normal in world space (normalized).
    */
    float3 getFaceNormalW(const GeometryInstanceID instanceID, const uint triangleIndex)
    {
        const float3 N = getUnnormalizedFaceNormalW(instanceID, triangleIndex);
        if (isNormalizable(N)) return normalize(N);

        // Degenerate triangle (rare): fetch the vertex normals only now.
        const uint3 vtxIndices = getIndices(instanceID, triangleIndex);
        const float3 normalSum = getVertex(vtxIndices[0]).normal + getVertex(vtxIndices[1]).normal + getVertex(vtxIndices[2]).normal;
        return getDegenerateFaceNormal(mul(getInverseTransposeWorldMatrix(instanceID), normalSum));
    }

    /** WebFalcor: a triangle's face normal in world space, with the interpolated shading normal as the fallback for a
        degenerate triangle (raster paths, where the rasterizer can cover pixels of collinear triangles).
        \param[in] instanceID Geometry instance ID of the mesh.
        \param[in] triangleIndex Index of the triangle in the given mesh.
        \param[in] shadingNormalW Interpolated shading normal in world space (need not be normalized).
        \return Face normal in world space (normalized, finite).
    */
    float3 getFaceNormalW(const GeometryInstanceID instanceID, const uint triangleIndex, const float3 shadingNormalW)
    {
        return normalizeFaceNormal(getUnnormalizedFaceNormalW(instanceID, triangleIndex), shadingNormalW);
    }

    /** Returns a triangle's area in world space.
        \param[in] instanceID Geometry instance ID of the mesh.
        \param[in] triangleIndex Index of the triangle in the given mesh.
        \param[out] Triangle area.
    */
    float getFaceAreaW(const GeometryInstanceID instanceID, const uint triangleIndex)
    {
        float3 p[3];
        getVertexPositionsW(instanceID, triangleIndex, p);
        return 0.5f * length(cross(p[1] - p[0], p[2] - p[0]));
    }

    /** Computes the face normal and area of a triangle given its vertices.
        \param[in] instanceID Geometry instance ID of the mesh.
        \param[in] p Position of vertex 0,1,2 in world space.
        \param[out] triangleArea Triangle area in world space units.
        \return Face normal in world space (normalized).
    */
    float3 computeFaceNormalAndAreaW(const GeometryInstanceID instanceID, const float3 p[3], out float triangleArea)
    {
        // Compute face normal in world space.
        // The length of the vector is twice the triangle area since we're in world space.
        // Note that this is not true if the normal is transformed using the inverse-transpose.
        float3 e[2];
        e[0] = p[1] - p[0];
        e[1] = p[2] - p[0];
        float3 N = cross(e[0], e[1]);
        triangleArea = 0.5f * length(N);

        // Flip the normal depending on final winding order in world space.
        if (isWorldFrontFaceCW(instanceID)) N = -N;

        // WebFalcor: a degenerate triangle (area 0, so it carries no emitted power) gets the fixed axis.
        return isNormalizable(N) ? normalize(N) : kDegenerateFaceNormal;
    }

    /** Returns a triangle's face normal and area in world space.
        This function should only be used if the triangle area is needed, as it is less efficient than computing just its normal.
        \param[in] instanceID Geometry instance ID of the mesh.
        \param[in] triangleIndex Index of the triangle in the given mesh.
        \param[out] triangleArea Triangle area in world space units.
        \return Face normal in world space (normalized).
    */
    float3 getFaceNormalAndAreaW(const GeometryInstanceID instanceID, const uint triangleIndex, out float triangleArea)
    {
        uint3 vtxIndices = getIndices(instanceID, triangleIndex);

        // Load vertices and transform to world space.
        float3 p[3];
        [unroll]
        for (int i = 0; i < 3; i++)
        {
            p[i] = vertices[vtxIndices[i]].position;
            p[i] = mul(getWorldMatrix(instanceID), float4(p[i], 1.f)).xyz;
        }

        return computeFaceNormalAndAreaW(instanceID, p, triangleArea);
    }

    /** Interpolated vertex attributes for a given triangle and transform to world space.
        \param[in] vertices Unpacked fetched vertices which can be used for further computations involving individual vertices.
        \param[in] worldMat Triangle object to world transform.
        \param[in] worldInvTransposeMat Triangle object to world inverse transpose transform.
        \param[in] isFrontFaceCW True if front-facing side has clockwise winding in object space.
        \param[in] barycentrics Barycentric coordinates in the triangle.
        \return Interpolated vertex attributes.
    */
    VertexData computeVertexData(const StaticVertexData vertices[3], const float4x4 worldMat, const float3x3 worldInvTransposeMat, const bool isFrontFaceCW, const float3 barycentrics)
    {
        VertexData v = {};

        v.posW = vertices[0].position * barycentrics[0];
        v.posW += vertices[1].position * barycentrics[1];
        v.posW += vertices[2].position * barycentrics[2];

        v.normalW = vertices[0].normal * barycentrics[0];
        v.normalW += vertices[1].normal * barycentrics[1];
        v.normalW += vertices[2].normal * barycentrics[2];

        v.tangentW = vertices[0].tangent * barycentrics[0];
        v.tangentW += vertices[1].tangent * barycentrics[1];
        v.tangentW += vertices[2].tangent * barycentrics[2];
        v.tangentW.w = sign(v.tangentW.w); // Preserve zero to indicate invalid tangent.

        v.texC = vertices[0].texCrd * barycentrics[0];
        v.texC += vertices[1].texCrd * barycentrics[1];
        v.texC += vertices[2].texCrd * barycentrics[2];

        v.curveRadius = vertices[0].curveRadius * barycentrics[0];
        v.curveRadius += vertices[1].curveRadius * barycentrics[1];
        v.curveRadius += vertices[2].curveRadius * barycentrics[2];

        v.faceNormalW = getFaceNormalInObjectSpace(vertices, isFrontFaceCW);

        v.posW = mul(worldMat, float4(v.posW, 1.f)).xyz;
        v.normalW = mul(worldInvTransposeMat, v.normalW);
        v.faceNormalW = mul(worldInvTransposeMat, v.faceNormalW);
        v.tangentW.xyz = mul((float3x3)worldMat, v.tangentW.xyz);
        v.curveRadius = length(mul((float3x3)worldMat, float3(v.curveRadius, 0.f, 0.f)));

        v.normalW = normalize(v.normalW);
        // WebFalcor: a degenerate triangle (zero object-space normal) gets the interpolated shading normal instead.
        v.faceNormalW = isNormalizable(v.faceNormalW) ? normalize(v.faceNormalW) : getDegenerateFaceNormal(v.normalW);
        v.tangentW.xyz = normalize(v.tangentW.xyz);
        return v;
    }

    /** Returns the interpolated vertex attributes for a given triangle.
        \param[in] instanceID Geometry instance ID of the mesh.
        \param[in] triangleIndex Index of the triangle in the given mesh.
        \param[in] barycentrics Barycentric coordinates in the triangle.
        \param[out] Unpacked fetched vertices which can be used for further computations involving individual vertices.
        \return Interpolated vertex attributes.
    */
    VertexData getVertexData(const GeometryInstanceID instanceID, const uint triangleIndex, const float3 barycentrics, out StaticVertexData vertices[3])
    {
        const uint3 vtxIndices = getIndices(instanceID, triangleIndex);
        vertices = { gScene.getVertex(vtxIndices[0]), gScene.getVertex(vtxIndices[1]), gScene.getVertex(vtxIndices[2]) };

        const float4x4 worldMat = gScene.getWorldMatrix(instanceID);
        const float3x3 worldInvTransposeMat = getInverseTransposeWorldMatrix(instanceID);
        const bool isFrontFaceCW = isObjectFrontFaceCW(instanceID);
        VertexData v = computeVertexData(vertices, worldMat, worldInvTransposeMat, isFrontFaceCW, barycentrics);
        interpolateTexCrd1(v, vtxIndices, barycentrics);
        return v;
    }

    /** Returns the interpolated vertex attributes for a given triangle.
        \param[in] instanceID Geometry instance ID of the mesh.
        \param[in] triangleIndex Index of the triangle in the given mesh.
        \param[in] barycentrics Barycentric coordinates in the triangle.
        \return Interpolated vertex attributes.
    */
    VertexData getVertexData(const GeometryInstanceID instanceID, const uint triangleIndex, const float3 barycentrics)
    {
        StaticVertexData vertices[3];
        return getVertexData(instanceID, triangleIndex, barycentrics, vertices);
    }

    /** Returns the interpolated vertex attributes for a given hitpoint.
        \param[in] hit Triangle hit info.
        \return Interpolated vertex attributes.
    */
    VertexData getVertexData(const TriangleHit hit)
    {
        return getVertexData(hit.instanceID, hit.primitiveIndex, hit.getBarycentricWeights());
    }

    /** Returns the interpolated vertex attributes for a given hitpoint.
        \param[in] hit Triangle hit info.
        \param[out] Unpacked fetched vertices which can be used for further computations involving individual vertices.
        \return Interpolated vertex attributes.
    */
    VertexData getVertexData(const TriangleHit hit, out StaticVertexData vertices[3])
    {
        return getVertexData(hit.instanceID, hit.primitiveIndex, hit.getBarycentricWeights(), vertices);
    }

#if defined(SCENE_HAS_MOTION_BLUR) && SCENE_HAS_MOTION_BLUR
    float readPackedMotionFloat(const uint baseFloat4, const uint floatIndex)
    {
        return webfalcorBvhNodes[baseFloat4 + (floatIndex >> 2u)][floatIndex & 3u];
    }

    float3 readPackedMotionFloat3(const uint baseFloat4, const uint floatIndex)
    {
        return float3(
            readPackedMotionFloat(baseFloat4, floatIndex),
            readPackedMotionFloat(baseFloat4, floatIndex + 1u),
            readPackedMotionFloat(baseFloat4, floatIndex + 2u)
        );
    }

    static float4 motionSlerpQuat(const float4 a, float4 b, const float t)
    {
        float d = dot(a, b);
        if (d < 0.f) { d = -d; b = -b; }
        if (d > 0.99995f) return normalize(lerp(a, b, t));
        const float theta = acos(clamp(d, -1.f, 1.f));
        const float sinTheta = sin(theta);
        const float w0 = sin((1.f - t) * theta) / sinTheta;
        const float w1 = sin(t * theta) / sinTheta;
        return normalize(a * w0 + b * w1);
    }

    void evalMotionTRS(const uint dataOffset, const float rayTime, out float4 q, out float4 y, out float4 z, out float4 w)
    {
        const uint steps = max(webfalcorMotionSteps, 2u);
        const float clamped = clamp(rayTime, 0.f, 1.f);
        const float scaled = clamped * float(steps - 1u);
        const uint seg = min(uint(floor(scaled)), steps - 2u);
        const float frac = scaled - float(seg);
        const uint o0 = dataOffset + seg * 4u;
        const uint o1 = o0 + 4u;
        q = motionSlerpQuat(webfalcorBvhNodes[o0], webfalcorBvhNodes[o1], frac);
        y = lerp(webfalcorBvhNodes[o0 + 1u], webfalcorBvhNodes[o1 + 1u], frac);
        z = lerp(webfalcorBvhNodes[o0 + 2u], webfalcorBvhNodes[o1 + 2u], frac);
        w = lerp(webfalcorBvhNodes[o0 + 3u], webfalcorBvhNodes[o1 + 3u], frac);
    }

    static void composeMotionMatrices(const float4 q, const float4 y, const float4 z, const float4 w,
                                      out float4x4 worldMat, out float3x3 invTransposeMat)
    {
        const float xx = q.x * q.x, yy = q.y * q.y, zz = q.z * q.z;
        const float xy = q.x * q.y, xz = q.x * q.z, yz = q.y * q.z;
        const float wx = q.w * q.x, wy = q.w * q.y, wz = q.w * q.z;
        const float3x3 R = float3x3(
            1.f - 2.f * (yy + zz), 2.f * (xy - wz),       2.f * (xz + wy),
            2.f * (xy + wz),       1.f - 2.f * (xx + zz), 2.f * (yz - wx),
            2.f * (xz - wy),       2.f * (yz + wx),       1.f - 2.f * (xx + yy)
        );
        const float3x3 S = float3x3(y.xyz, z.xyz, w.xyz);
        const float3x3 M = mul(R, S);
        worldMat = float4x4(
            M[0].x, M[0].y, M[0].z, y.w,
            M[1].x, M[1].y, M[1].z, z.w,
            M[2].x, M[2].y, M[2].z, w.w,
            0.f,    0.f,    0.f,    1.f
        );
        const float3 c0 = cross(M[1], M[2]);
        const float3 c1 = cross(M[2], M[0]);
        const float3 c2 = cross(M[0], M[1]);
        const float det = dot(M[0], c0);
        if (abs(det) > 1e-12f)
        {
            const float invDet = 1.f / det;
            invTransposeMat = float3x3(c0 * invDet, c1 * invDet, c2 * invDet);
        }
        else
        {
            invTransposeMat = R;
        }
    }

    /** Evaluates triangle world positions at `rayTime` for moving instances (A2). Returns false if static. */
    bool getMotionTrianglePositions(const uint instance, const uint primitive, const float rayTime,
                                    out float3 v0, out float3 v1, out float3 v2)
    {
        v0 = float3(0.f); v1 = float3(0.f); v2 = float3(0.f);
        if (webfalcorMotionSteps < 2u) return false;
        const float4 hdr = webfalcorBvhNodes[webfalcorMotionInstanceOffset + instance];
        const uint kind = asuint(hdr.x);
        if (kind == 0u) return false;
        const uint dataOffset = asuint(hdr.y);
        GeometryInstanceID instID;
        instID.index = instance;
        const uint3 idx = getIndices(instID, primitive);
        if (kind == 1u)
        {
            float4 q, y, z, w;
            evalMotionTRS(dataOffset, rayTime, q, y, z, w);
            float4x4 wm;
            float3x3 itm;
            composeMotionMatrices(q, y, z, w, wm, itm);
            v0 = mul(wm, float4(getVertex(idx[0]).position, 1.f)).xyz;
            v1 = mul(wm, float4(getVertex(idx[1]).position, 1.f)).xyz;
            v2 = mul(wm, float4(getVertex(idx[2]).position, 1.f)).xyz;
            return true;
        }
        // kind == 2u: deforming mesh (per-step world pos.xyz + normal.xyz + tangent.xyzw packed as 10 floats/vertex).
        const uint vCount = asuint(hdr.z);
        const uint vbOffset = geometryInstances[instance].vbOffset;
        const uint3 localIdx = idx - uint3(vbOffset);
        const uint steps = max(webfalcorMotionSteps, 2u);
        const float scaled = clamp(rayTime, 0.f, 1.f) * float(steps - 1u);
        const uint seg = min(uint(floor(scaled)), steps - 2u);
        const float frac = scaled - float(seg);
        const uint stride = vCount * 10u;
        const uint base0 = seg * stride;
        const uint base1 = base0 + stride;
        v0 = lerp(readPackedMotionFloat3(dataOffset, base0 + localIdx[0] * 10u), readPackedMotionFloat3(dataOffset, base1 + localIdx[0] * 10u), frac);
        v1 = lerp(readPackedMotionFloat3(dataOffset, base0 + localIdx[1] * 10u), readPackedMotionFloat3(dataOffset, base1 + localIdx[1] * 10u), frac);
        v2 = lerp(readPackedMotionFloat3(dataOffset, base0 + localIdx[2] * 10u), readPackedMotionFloat3(dataOffset, base1 + localIdx[2] * 10u), frac);
        return true;
    }

    /** Evaluates full VertexData (posW, faceNormalW, normalW, tangentW) at `rayTime` (A4 / B3). */
    VertexData getMotionVertexData(const TriangleHit hit, const float rayTime, out StaticVertexData vertices[3])
    {
        if (webfalcorMotionSteps < 2u) return getVertexData(hit, vertices);
        const float4 hdr = webfalcorBvhNodes[webfalcorMotionInstanceOffset + hit.instanceID.index];
        const uint kind = asuint(hdr.x);
        if (kind == 0u) return getVertexData(hit, vertices);
        const uint dataOffset = asuint(hdr.y);
        const float3 barycentrics = hit.getBarycentricWeights();
        const uint3 vtxIndices = getIndices(hit.instanceID, hit.primitiveIndex);
        vertices = { getVertex(vtxIndices[0]), getVertex(vtxIndices[1]), getVertex(vtxIndices[2]) };
        const bool isFrontFaceCW = isObjectFrontFaceCW(hit.instanceID);
        if (kind == 1u)
        {
            float4 q, y, z, w;
            evalMotionTRS(dataOffset, rayTime, q, y, z, w);
            float4x4 wm;
            float3x3 itm;
            composeMotionMatrices(q, y, z, w, wm, itm);
            VertexData v = computeVertexData(vertices, wm, itm, isFrontFaceCW, barycentrics);
            interpolateTexCrd1(v, vtxIndices, barycentrics);
            return v;
        }
        // kind == 2u: deforming mesh (world positions + smooth normals + tangents interpolated & re-orthonormalized at rayTime).
        const uint vCount = asuint(hdr.z);
        const uint vbOffset = geometryInstances[hit.instanceID.index].vbOffset;
        const uint3 localIdx = vtxIndices - uint3(vbOffset);
        const uint steps = max(webfalcorMotionSteps, 2u);
        const float scaled = clamp(rayTime, 0.f, 1.f) * float(steps - 1u);
        const uint seg = min(uint(floor(scaled)), steps - 2u);
        const float frac = scaled - float(seg);
        const uint stride = vCount * 10u;
        const uint base0 = seg * stride;
        const uint base1 = base0 + stride;
        [unroll]
        for (uint k = 0; k < 3u; ++k)
        {
            const uint f0 = base0 + localIdx[k] * 10u;
            const uint f1 = base1 + localIdx[k] * 10u;
            vertices[k].position = lerp(readPackedMotionFloat3(dataOffset, f0), readPackedMotionFloat3(dataOffset, f1), frac);
            const float3 n = normalize(lerp(readPackedMotionFloat3(dataOffset, f0 + 3u), readPackedMotionFloat3(dataOffset, f1 + 3u), frac));
            vertices[k].normal = n;
            const float3 tRaw = lerp(readPackedMotionFloat3(dataOffset, f0 + 6u), readPackedMotionFloat3(dataOffset, f1 + 6u), frac);
            const float3 tOrtho = tRaw - n * dot(tRaw, n);
            const float tLen = length(tOrtho);
            const float3 tDir = tLen > 1e-6f ? (tOrtho / tLen) : perp_stark(n);
            const float tSign = readPackedMotionFloat(dataOffset, f0 + 9u);
            vertices[k].tangent = float4(tDir, tSign);
        }
        const float4x4 id4 = float4x4(1,0,0,0, 0,1,0,0, 0,0,1,0, 0,0,0,1);
        const float3x3 id3 = float3x3(1,0,0, 0,1,0, 0,0,1);
        VertexData v = computeVertexData(vertices, id4, id3, isFrontFaceCW, barycentrics);
        interpolateTexCrd1(v, vtxIndices, barycentrics);
        return v;
    }

    /** Evaluates an emissive triangle at `rayTime` so NEE and BSDF sampling stay consistent (A6). */
    EmissiveTriangle getEmissiveTriangleAtTime(const uint triangleIndex, const float rayTime)
    {
        EmissiveTriangle tri = lightCollection.getTriangle(triangleIndex);
        if (webfalcorMotionSteps < 2u) return tri;
        const uint wordIdx = triangleIndex * 2u;
        const float4 packed = webfalcorBvhNodes[webfalcorMotionEmissiveOffset + (wordIdx >> 2u)];
        const uint lane = wordIdx & 3u;
        const uint inst = asuint(packed[lane]);
        const uint prim = asuint(packed[lane + 1u]);
        float3 v0, v1, v2;
        if (getMotionTrianglePositions(inst, prim, rayTime, v0, v1, v2))
        {
            tri.posW[0] = v0;
            tri.posW[1] = v1;
            tri.posW[2] = v2;
            const float3 e = cross(v1 - v0, v2 - v0);
            const float len = length(e);
            tri.area = 0.5f * len;
            tri.normal = len > 1e-12f ? (e / len) : tri.normal;
        }
        return tri;
    }
#endif

    /** Returns the interpolated vertex attributes for a given hitpoint.
        \param[in] hit Displaced triangle hit info.
        \return Interpolated vertex attributes.
    */
    VertexData getVertexData(const DisplacedTriangleHit hit, const float3 viewDir)
    {
        const uint3 vtxIndices = getIndices(hit.instanceID, hit.primitiveIndex);
        const StaticVertexData vertices[3] = { gScene.getVertex(vtxIndices[0]), gScene.getVertex(vtxIndices[1]), gScene.getVertex(vtxIndices[2]) };
        const float3 barycentrics = hit.getBarycentricWeights();
        const float4x4 worldMat = gScene.getWorldMatrix(hit.instanceID);
        const float3x3 worldInvTransposeMat = getInverseTransposeWorldMatrix(hit.instanceID);
        const bool isFrontFaceCW = isObjectFrontFaceCW(hit.instanceID);
        VertexData v = computeVertexData(vertices, worldMat, worldInvTransposeMat, isFrontFaceCW, barycentrics);
        interpolateTexCrd1(v, vtxIndices, barycentrics);

        // Offset surface along the displaced direction to avoid self-intersections because of precision.
        v.posW += v.normalW * (hit.displacement * DisplacementData::kSurfaceSafetyScaleBias.x + DisplacementData::kSurfaceSafetyScaleBias.y);

        // Load displacement data.
        const uint materialID = getMaterialID(hit.instanceID);
        DisplacementData displacementData;
        materials.loadDisplacementData(materialID, displacementData);

        // Update face normal according to local displacement map values.
        // This is only an approximation in order to get plausible displaced face and smooth normals.
        float3 adjustedFaceNormalW = computeDisplacedTriangleNormal(barycentrics, vertices, worldMat, worldInvTransposeMat, displacementData);

        float dpVN = dot(viewDir, adjustedFaceNormalW);
        if (dpVN < 0.f)
        {
            // Keep the normal normal with viewDir
            adjustedFaceNormalW = normalize(adjustedFaceNormalW + viewDir * -(dpVN * 1.0001f));
        }

        float3 faceNormalDelta = adjustedFaceNormalW - v.faceNormalW;
        v.normalW = normalize(v.normalW + faceNormalDelta);
        v.faceNormalW = adjustedFaceNormalW;

        return v;
    }


    /** Returns interpolated vertex attributes in a ray tracing hit program when ray cones are used for texture LOD.
       \param[in] instanceID Geometry instance ID of the mesh.
       \param[in] triangleIndex Index of the triangle in the given mesh.
       \param[in] barycentrics Barycentric coordinates in the triangle.
       \return Interpolated vertex attributes.
   */
    VertexData getVertexDataRayCones(const GeometryInstanceID instanceID, const uint triangleIndex, const float3 barycentrics)
    {
        StaticVertexData triangleVertices[3];
        VertexData v = getVertexData(instanceID, triangleIndex, barycentrics, triangleVertices);
        v.coneTexLODValue = computeRayConeTriangleLODValue(triangleVertices, float3x3(getWorldMatrix(instanceID)));
        return v;
    }

    /** Returns interpolated position in world space for the previous frame.
        \param[in] hit Hit info.
        \return Interpolated position in world space for the previous frame.
    */
    float3 getPrevPosW(const HitInfo hit)
    {
        switch (hit.getType())
        {
        case HitType::Triangle:
            return gScene.getPrevPosW(hit.getTriangleHit());
        case HitType::DisplacedTriangle:
            return gScene.getPrevPosW(hit.getDisplacedTriangleHit());
        case HitType::Curve:
            return gScene.getPrevPosWFromCurve(hit.getCurveHit());
        default:
            return 0.f;
        }
    }

    /** Returns interpolated position on a triangle in world space for the previous frame.
        \param[in] instanceID Geometry instance ID of the mesh.
        \param[in] triangleIndex Index of the triangle in the given mesh.
        \param[in] barycentrics Barycentric coordinates in the triangle.
        \return Interpolated position in world space for the previous frame.
    */
    float3 getPrevPosW(const GeometryInstanceID instanceID, const uint triangleIndex, const float3 barycentrics)
    {
        float3 prevPos = {};

        const GeometryInstanceData instance = getGeometryInstance(instanceID);
        uint3 vtxIndices = getLocalIndices(instance.ibOffset, triangleIndex, instance.flags & uint(GeometryInstanceFlags::Use16BitIndices));

        if (instance.isDynamic())
        {
            // For dynamic meshes, the previous position is stored in a separate buffer.
            vtxIndices += meshes[instance.geometryID].prevVbOffset;

            prevPos += prevVertices[vtxIndices[0]].position * barycentrics[0];
            prevPos += prevVertices[vtxIndices[1]].position * barycentrics[1];
            prevPos += prevVertices[vtxIndices[2]].position * barycentrics[2];
        }
        else
        {
            // For non-dynamic meshes, the previous positions are the same as the current.
            vtxIndices += instance.vbOffset;

            prevPos += vertices[vtxIndices[0]].position * barycentrics[0];
            prevPos += vertices[vtxIndices[1]].position * barycentrics[1];
            prevPos += vertices[vtxIndices[2]].position * barycentrics[2];
        }

        const float4x4 prevWorldMat = loadPrevWorldMatrix(instance.globalMatrixID);
        return mul(prevWorldMat, float4(prevPos, 1.f)).xyz;
    }

    /** Returns interpolated position on a triangle in world space for the previous frame.
        \param[in] hit Triangle hit info.
        \return Interpolated position in world space for the previous frame.
    */
    float3 getPrevPosW(const TriangleHit hit)
    {
        return getPrevPosW(hit.instanceID, hit.primitiveIndex, hit.getBarycentricWeights());
    }

    /** Returns interpolated position on a displaced triangle in world space for the previous frame.
        \param[in] hit Displaced triangle hit info.
        \return Interpolated position in world space for the previous frame.
    */
    float3 getPrevPosW(const DisplacedTriangleHit hit)
    {
        float3 prevPos = {};
        float3 prevNormal = {};

        const float3 barycentrics = hit.getBarycentricWeights();
        const GeometryInstanceData instance = getGeometryInstance(hit.instanceID);
        uint3 vtxIndices = getLocalIndices(instance.ibOffset, hit.primitiveIndex, instance.flags & uint(GeometryInstanceFlags::Use16BitIndices));

        // For non-dynamic meshes, the previous position/normal is the same as the current.
        vtxIndices += instance.vbOffset;

        prevPos += vertices[vtxIndices[0]].position * barycentrics[0];
        prevPos += vertices[vtxIndices[1]].position * barycentrics[1];
        prevPos += vertices[vtxIndices[2]].position * barycentrics[2];

        prevNormal += vertices[vtxIndices[0]].unpack().normal * barycentrics[0];
        prevNormal += vertices[vtxIndices[1]].unpack().normal * barycentrics[1];
        prevNormal += vertices[vtxIndices[2]].unpack().normal * barycentrics[2];

        // Offset surface along the displaced direction to avoid self-intersections because of precision.
        prevPos += prevNormal * (hit.displacement * DisplacementData::kSurfaceSafetyScaleBias.x + DisplacementData::kSurfaceSafetyScaleBias.y);

        const float4x4 prevWorldMat = loadPrevWorldMatrix(instance.globalMatrixID);
        return mul(prevWorldMat, float4(prevPos, 1.f)).xyz;
    }


    /** Returns a triangle's vertex positions in world space.
        \param[in] instanceID Geometry instance ID of the mesh.
        \param[in] triangleIndex Index of the triangle in the given mesh.
        \param[out] p Position of vertex 0,1,2 in world space.
    */
    void getVertexPositionsW(const GeometryInstanceID instanceID, const uint triangleIndex, out float3 p[3])
    {
        uint3 vtxIndices = getIndices(instanceID, triangleIndex);
        float4x4 worldMat = getWorldMatrix(instanceID);

        [unroll]
        for (int i = 0; i < 3; i++)
        {
            p[i] = vertices[vtxIndices[i]].position;
            p[i] = mul(worldMat, float4(p[i], 1.f)).xyz;
        }
    }

    /** Returns a triangle's texture coordinates.
        \param[in] instanceID Geometry instance ID of the mesh.
        \param[in] triangleIndex Index of the triangle in the given mesh.
        \param[out] texC Texture coordinate of vertex 0,1,2.
    */
    void getVertexTexCoords(const GeometryInstanceID instanceID, const uint triangleIndex, out float2 texC[3])
    {
        uint3 vtxIndices = getIndices(instanceID, triangleIndex);

        [unroll]
        for (int i = 0; i < 3; i++)
        {
            texC[i] = vertices[vtxIndices[i]].texCrd;
        }
    }

    // Curve access

    CurveDesc getCurveDesc(const GeometryInstanceID instanceID)
    {
        return curves[geometryInstances[instanceID.index].geometryID];
    }

    /** Returns the global curve vertex indices for the first control point of a curve segment.
        \param[in] instanceID Geometry instance ID of the curve.
        \param[in] curgeSegIndex Index of the curve segment in the given curve.
        \return Index of the first control point into the global curve vertex buffer.
    */
    uint getFirstCurveVertexIndex(const GeometryInstanceID instanceID, const uint curveSegIndex)
    {
        uint baseIndex = geometryInstances[instanceID.index].ibOffset + curveSegIndex;
        uint vertexIndex = curveIndices.Load(baseIndex * 4);
        vertexIndex += geometryInstances[instanceID.index].vbOffset;
        return vertexIndex;
    }

    /** Returns curve vertex data.
        \param[in] index Global curve vertex index.
        \return Curve vertex data.
    */
    StaticCurveVertexData getCurveVertex(const uint index)
    {
        return curveVertices[index];
    }

    /** Returns the interpolated vertex attributes for a curve segment.
        \param[in] instanceID Geometry instance ID of the curve.
        \param[in] curveSegIndex Index of the curve segment in the given curve.
        \param[in] uv UV parameters (between 0 and 1) of the ray-curve hit point.
        \return Interpolated vertex attributes.
    */
    VertexData getVertexDataFromCurve(const GeometryInstanceID instanceID, const uint curveSegIndex, const float2 uv)
    {
        const uint v0Index = getFirstCurveVertexIndex(instanceID, curveSegIndex);
        VertexData v = {};

        StaticCurveVertexData vertices[2] = { getCurveVertex(v0Index), getCurveVertex(v0Index + 1) };

        // Note that worldMat should have an isotropic scale component.
        // Otherwise the curve endcaps might not be spheres.
        const float4x4 worldMat = getWorldMatrix(instanceID);
        const float4 sphereA = transformSphere(float4(vertices[0].position, vertices[0].radius), worldMat);
        const float4 sphereB = transformSphere(float4(vertices[1].position, vertices[1].radius), worldMat);

        float3 hitPos, sphereCenter;
        uvToCurveHitPos(uv, sphereA, sphereB, hitPos, sphereCenter);

        v.posW = hitPos;
        v.normalW = hitPos - sphereCenter;
        float curveRadius = length(v.normalW);
        v.curveRadius = curveRadius;
        v.normalW /= curveRadius;
        v.faceNormalW = v.normalW;

        // Note that the tangent direction is not perpendicular to the normal direction.
        // The tangent space will be orthonormalized later when preparing ShadingData.
        v.tangentW = float4(normalize(sphereB.xyz - sphereA.xyz), 1.f);

        // All curve segments in a strand share the same texture coordinates (i.e., determined at the root of the strand).
        v.texC = vertices[0].texCrd * (1.f - uv.x) + vertices[1].texCrd * uv.x;

        return v;
    }

    /** Returns the interpolated vertex attributes for a given hitpoint on curves.
        \param[in] hit Curve hit info.
        \return Interpolated vertex attributes.
    */
    VertexData getVertexDataFromCurve(const CurveHit hit)
    {
        return getVertexDataFromCurve(hit.instanceID, hit.primitiveIndex, hit.barycentrics);
    }

    /** Returns interpolated position on a curve in world space for the previous frame.
        \param[in] instanceID Geometry instance ID of the curve.
        \param[in] curveSegIndex Index of the curve segment in the given curve.
        \param[in] uv UV parameters (between 0 and 1) of the ray-curve hit point.
        \return Interpolated position in world space for the previous frame.
    */
    float3 getPrevPosWFromCurve(const GeometryInstanceID instanceID, const uint curveSegIndex, const float2 uv)
    {
        const uint v0Index = getFirstCurveVertexIndex(instanceID, curveSegIndex);
        VertexData v = {};

        float3 positions[2] = { prevCurveVertices[v0Index].position, prevCurveVertices[v0Index + 1].position };
        float radii[2] = { getCurveVertex(v0Index).radius, getCurveVertex(v0Index + 1).radius };

        // Note that prevWorldMat should have an isotropic scale component.
        // Otherwise the curve endcaps might not be spheres.
        const float4x4 prevWorldMat = getPrevWorldMatrix(instanceID);
        const float4 sphereA = transformSphere(float4(positions[0], radii[0]), prevWorldMat);
        const float4 sphereB = transformSphere(float4(positions[1], radii[1]), prevWorldMat);

        float3 hitPos, sphereCenter;
        uvToCurveHitPos(uv, sphereA, sphereB, hitPos, sphereCenter);
        return hitPos;
    }

    /** Returns interpolated position on a curve in world space for the previous frame.
        \param[in] hit Curve hit info.
        \return Interpolated position in world space for the previous frame.
    */
    float3 getPrevPosWFromCurve(const CurveHit hit)
    {
        return getPrevPosWFromCurve(hit.instanceID, hit.primitiveIndex, hit.barycentrics);
    }

    // SDF grid access

    void getSDFGrid(const GeometryInstanceID instanceID, out SDFGrid sdfGrid)
    {
        sdfGrid = sdfGrid0;
#if SCENE_SDF_GRID_IMPLEMENTATION == SCENE_SDF_GRID_IMPLEMENTATION_SBS
        // WebFalcor: grids are packed into sdfGrid0; the per-instance header holds this grid's fields.
        const uint4 h0 = asuint(webfalcorSdfBvh[(instanceID.index - webfalcorSdfInstanceFirst) * 2]);
        sdfGrid.virtualGridWidth = h0.y;
        sdfGrid.virtualBricksPerAxis = h0.z;
        sdfGrid.indirectionZOffset = h0.w;
        sdfGrid.normalizationFactor = webfalcorSdfBvh[(instanceID.index - webfalcorSdfInstanceFirst) * 2 + 1].x;
#endif
    }

    /** Returns the interpolated vertex attributes for an SDF grid.
    \param[in] hit SDF grid hit info.
    \param[in] posW The world position of the hit point.
    \return Interpolated vertex attributes.
    */
    VertexData getVertexDataFromSDFGrid(const SDFGridHit hit, float3 posW)
    {
        VertexData v;

        const GeometryInstanceData instance = geometryInstances[hit.instanceID.index];
        SDFGrid sdfGrid;
        getSDFGrid(hit.instanceID, sdfGrid);

        // Load Matrices.
        const float4x4 worldMat = loadWorldMatrix(instance.globalMatrixID);
        const float3x3 worldInvTransposeMat = loadInverseTransposeWorldMatrix(instance.globalMatrixID);

        // Multiplying v.M to perform the intended (M^T).v
        const float3 hitPosition = mul(posW - extractTranslate(worldMat), worldInvTransposeMat);

        float3 gradient;
        sdfGrid.decodeHit(hit.hitData, hitPosition, gradient);

        v.posW = posW;
        v.normalW = normalize(mul(worldInvTransposeMat, normalize(gradient)));
        v.tangentW = float4(perp_stark(v.normalW), 1.0f);
        v.faceNormalW = v.normalW;

        v.texC = float2(0.0f);
        v.coneTexLODValue = 0.0f;

        return v;
    }

    /** Returns the interpolated vertex attributes for an SDF grid.
    \param[in] hit SDF grid hit info.
    \param[in] rayOrigin The origin of the ray that led to the hit.
    \param[in] rayDir The normalized direction of the ray that led to the hit.
    \return Interpolated vertex attributes.
    */
    VertexData getVertexDataFromSDFGrid(const SDFGridHit hit, float3 rayOrigin, float3 rayDir)
    {
        return getVertexDataFromSDFGrid(hit, rayOrigin + rayDir * hit.hitData.hitT);
    }

    /** Returns world position of a point on an SDF grid for the previous frame.
        \param[in] hit SDF grid hit info.
        \param[in] posW SDF The world position of the point for the current frame.
        \return Position in world space for the previous frame.
    */
    float3 getPrevPosWFromSDFGrid(const SDFGridHit hit, float3 posW)
    {
        const GeometryInstanceData instance = geometryInstances[hit.instanceID.index];

        // Load Matrices.
        const float4x4 worldMat = loadWorldMatrix(instance.globalMatrixID);
        const float3x3 worldInvTransposeMat = loadInverseTransposeWorldMatrix(instance.globalMatrixID);
        const float4x4 prevWorldMat = loadPrevWorldMatrix(instance.globalMatrixID);

        /// Multiplying v.M to perform the intended (M^T).v
        const float4 hitPosition = float4(mul(posW - extractTranslate(worldMat), worldInvTransposeMat), 1.0f);

        return mul(prevWorldMat, hitPosition).xyz;
    }

    // Custom primitive access

    uint getCustomPrimitiveIndex(const GeometryInstanceID instanceID)
    {
        return instanceID.index - customPrimitiveInstanceOffset;
    }

    AABB getCustomPrimitiveAABB(const GeometryInstanceID instanceID)
    {
        // There is one AABB per custom primitive so we can directly index into the global AABB list.
        uint customPrimitiveIndex = getCustomPrimitiveIndex(instanceID);
        uint index = customPrimitiveAABBOffset + customPrimitiveIndex;
        return proceduralPrimitiveAABBs[index];
    }

    // Curvature helpers

    /** Returns the estimated curvature from a triangle vertex attributes for ray tracing using the provided estimator.
        \param[in] instanceID Geometry instance ID of the mesh.
        \param[in] triangleIndex Index of the triangle in the given mesh.
        \param[in] curvatureEstimator Generic triangle curvature estimator to use.
        \return Estimated curvature.
    */
    float computeCurvatureGeneric<TCE : ITriangleCurvatureEstimator>(const GeometryInstanceID instanceID, const uint triangleIndex, const TCE curvatureEstimator)
    {
        const uint3 vtxIndices = getIndices(instanceID, triangleIndex);
        StaticVertexData vertices[3] = { getVertex(vtxIndices[0]), getVertex(vtxIndices[1]), getVertex(vtxIndices[2]) };
        float3 normals[3];
        float3 pos[3];
        normals[0] = vertices[0].normal;
        normals[1] = vertices[1].normal;
        normals[2] = vertices[2].normal;
        pos[0] = vertices[0].position;
        pos[1] = vertices[1].position;
        pos[2] = vertices[2].position;
        float3 edge01 = pos[1] - pos[0];
        float3 edge02 = pos[2] - pos[0];
        float3 edge12 = pos[2] - pos[1];
        float curvature01 = dot(normals[1] - normals[0], edge01) / dot(edge01, edge01);
        float curvature02 = dot(normals[2] - normals[0], edge02) / dot(edge02, edge02);
        float curvature12 = dot(normals[2] - normals[1], edge12) / dot(edge12, edge12);

        return curvatureEstimator.eval(edge01, edge02, edge12, curvature01, curvature02, curvature12);
    }

    /** Returns the estimated isoctropic curvature from vertex attributes for ray tracing.
        \param[in] instanceID Geometry instance ID of the mesh.
        \param[in] triangleIndex Index of the triangle in the given mesh.
        \return Estimated curvature.
    */
    float computeCurvatureIsotropic(const GeometryInstanceID instanceID, const uint triangleIndex)
    {
        TriangleCurvature_Average tce = { };
        //TriangleCurvature_Max tce = { };          // Over-estimates curvature using max of the 3 edges.
        return computeCurvatureGeneric(instanceID, triangleIndex, tce);
    }

    /** Returns the estimated visible curvature from vertex attributes for ray tracing using the ellipse intersection of a cone with the surface.
        \param[in] instanceID Geometry instance ID of the mesh.
        \param[in] triangleIndex Index of the triangle in the given mesh.
        \return Estimated curvature.
    */
    float computeCurvatureVisibleEllipse(const GeometryInstanceID instanceID, const uint triangleIndex, const float3 rayDir, const float rayConeWidth, const float rayConeAngle)
    {
        TriangleCurvature_EllipseVis tce = { rayDir, rayConeWidth, rayConeAngle };
        return computeCurvatureGeneric(instanceID, triangleIndex, tce);
    }

    /** Returns the estimated isoctropic curvature from vertex attributes for ray tracing at the first hit point.
        \param[in] instanceID Geometry instance ID of the mesh.
        \param[in] triangleIndex Index of the triangle in the given mesh.
        \param[in] rayDir Ray direction.
        \return Estimated curvature.
    */
    float computeCurvatureIsotropicFirstHit(const GeometryInstanceID instanceID, const uint triangleIndex, const float3 rayDir)
    {
        TriangleCurvature_DirClosestDP tce = { rayDir };
        return computeCurvatureGeneric(instanceID, triangleIndex, tce);
    }
};

ParameterBlock<Scene> gScene;
