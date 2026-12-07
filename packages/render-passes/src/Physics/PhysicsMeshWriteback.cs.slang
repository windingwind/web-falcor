/**
 * PhysicsMeshWriteback (A437): GPU-resident compute kernel writing solved physics raw buffers
 * (RigidBodies, XPBDCloth, XPBDSoftBody, etc.) directly into Scene::vertices (stride 48 B = 12 uints)
 * and Scene::prevVertices (stride 16 B = float4), with zero CPU readback.
 */

cbuffer CB
{
    uint gVertexCount;
    uint gVbOffset;
    uint gStride;
    uint gPrevOffset;
    uint gIsBody;
    uint gBodyIndex;
    uint gHasOrientation;
    uint gOrientCurOffset;
    uint gOrientPrevOffset;
    uint gHasNormalOct;
    uint gNormalOctOffset;
    uint gCut;
};

StructuredBuffer<uint> gSourceBuf;
StructuredBuffer<float4> gLocalPos;     ///< local xyz positions (rigid body bindings)
StructuredBuffer<float4> gLocalNormal;  ///< local xyz normals (rigid body bindings)
RWStructuredBuffer<uint> gSceneVertices;
RWStructuredBuffer<float4> gScenePrevVertices;

float3 rotateByQuat(const float4 q, const float3 v)
{
    const float3 t = 2.f * cross(q.xyz, v);
    return v + q.w * t + cross(q.xyz, t);
}

float3 decodeOctNormal2x16(const uint packed)
{
    const uint x16 = packed & 0xffffu;
    const uint y16 = packed >> 16u;
    const float fx = clamp(float(int(x16 << 16u) >> 16) / 32767.f, -1.f, 1.f);
    const float fy = clamp(float(int(y16 << 16u) >> 16) / 32767.f, -1.f, 1.f);
    float3 n = float3(fx, fy, 1.f - abs(fx) - abs(fy));
    if (n.z < 0.f)
    {
        const float ox = (1.f - abs(n.y)) * (n.x >= 0.f ? 1.f : -1.f);
        const float oy = (1.f - abs(n.x)) * (n.y >= 0.f ? 1.f : -1.f);
        n.x = ox;
        n.y = oy;
    }
    const float len2 = dot(n, n);
    return len2 > 1e-12f ? n * rsqrt(len2) : float3(0.f, 1.f, 0.f);
}

[numthreads(64, 1, 1)]
void main(uint3 tid: SV_DispatchThreadID)
{
    const uint i = tid.x;
    if (i >= gVertexCount) return;

    const uint rec = (gIsBody != 0u ? gBodyIndex : i) * gStride;
    const uint prevOff = gCut != 0u ? 0u : gPrevOffset;

    const float3 recCur = float3(
        asfloat(gSourceBuf[rec + 0u]),
        asfloat(gSourceBuf[rec + 1u]),
        asfloat(gSourceBuf[rec + 2u]),
    );
    const float3 recPrev = float3(
        asfloat(gSourceBuf[rec + prevOff + 0u]),
        asfloat(gSourceBuf[rec + prevOff + 1u]),
        asfloat(gSourceBuf[rec + prevOff + 2u]),
    );

    float3 curPos = recCur;
    float3 prevPos = recPrev;
    bool writeNormal = false;
    float3 newNormal = float3(0.f, 1.f, 0.f);

    if (gIsBody != 0u)
    {
        const float3 localP = gLocalPos[i].xyz;
        if (gHasOrientation != 0u)
        {
            const float4 qCur = float4(
                asfloat(gSourceBuf[rec + gOrientCurOffset + 0u]),
                asfloat(gSourceBuf[rec + gOrientCurOffset + 1u]),
                asfloat(gSourceBuf[rec + gOrientCurOffset + 2u]),
                asfloat(gSourceBuf[rec + gOrientCurOffset + 3u]),
            );
            const uint qPrevOff = gCut != 0u ? gOrientCurOffset : gOrientPrevOffset;
            const float4 qPrev = float4(
                asfloat(gSourceBuf[rec + qPrevOff + 0u]),
                asfloat(gSourceBuf[rec + qPrevOff + 1u]),
                asfloat(gSourceBuf[rec + qPrevOff + 2u]),
                asfloat(gSourceBuf[rec + qPrevOff + 3u]),
            );
            curPos = recCur + rotateByQuat(qCur, localP);
            prevPos = recPrev + rotateByQuat(qPrev, localP);
            newNormal = normalize(rotateByQuat(qCur, gLocalNormal[i].xyz));
            writeNormal = true;
        }
        else
        {
            curPos = recCur + localP;
            prevPos = recPrev + localP;
        }
    }
    else if (gHasNormalOct != 0u)
    {
        newNormal = decodeOctNormal2x16(gSourceBuf[rec + gNormalOctOffset]);
        writeNormal = true;
    }

    const uint vIdx = gVbOffset + i;
    const uint baseWord = vIdx * 12u;
    gSceneVertices[baseWord + 0u] = asuint(curPos.x);
    gSceneVertices[baseWord + 1u] = asuint(curPos.y);
    gSceneVertices[baseWord + 2u] = asuint(curPos.z);

    if (writeNormal)
    {
        const uint nx = f32tof16(newNormal.x) & 0xffffu;
        const uint ny = f32tof16(newNormal.y) & 0xffffu;
        const uint nz = f32tof16(newNormal.z) & 0xffffu;
        const uint prevWord5 = gSceneVertices[baseWord + 5u];
        gSceneVertices[baseWord + 4u] = (ny << 16u) | nx;
        gSceneVertices[baseWord + 5u] = (prevWord5 & 0xffff0000u) | nz;
    }

    gScenePrevVertices[vIdx] = float4(prevPos, 0.f);
}
