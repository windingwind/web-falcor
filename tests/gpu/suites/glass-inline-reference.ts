// Public parity fixture. Receiver visits and operand order come from 487e4592.
// The observer writes the unweighted hit RGB before tracing another lobe.
export const inlineReceiver = `float3 shadeOpaqueHit(TriangleHit hit, float3 rayDirection, GlassTraceSettings settings)
{
    const uint rec = beginReceiver();
    GlassReceiverLight receiver;
#if SAMPLED_SKY_GGX
    SkyLobeTrace lobes[2];
    float coatShare;
    float3 radiance[2];
    for (uint visit = 0u; visit < 3u; ++visit)
    {
        if (visit > 0u)
        {
            const SkyLobeTrace trace = lobes[visit - 1u];
            if (!trace.found) continue;
            hit = trace.hit;
            rayDirection = trace.direction;
        }
#endif
        const VertexData vertex = gScene.getVertexData(hit);
        const uint materialID = gScene.getMaterialID(hit.instanceID);
        const ShadingData sd = gScene.materials.prepareShadingData(vertex, materialID, -rayDirection);
        let mi = gScene.materials.getMaterialInstance(sd, ExplicitLodTextureSampler(0.f));
#if SAMPLED_SKY_GGX
        if (visit > 0u)
        {
            const SkyLobeTrace trace = lobes[visit - 1u];
            const float3 hitRGB = shadePreparedReflection(sd, mi, settings.pixel);
            gRecords[rec + visit] = asuint(float4(hitRGB, 0.f));
            const float3 local = trace.throughput * hitRGB;
            radiance[visit - 1u] = trace.broad + local + trace.distant;
            continue;
        }
#endif
        const BSDFProperties p = mi.getProperties(sd);
#if USE_ENV_LIGHT && SKY_VISIBILITY
        if (sd.mtl.getActiveLobes() == 0)
        {
#if USE_EMISSIVE
            gRecords[rec+4u] = uint4(asuint(p.emission), 0u);
            return p.emission;
#else
            gRecords[rec+4u] = uint4(0u);
            return float3(0.f);
#endif
        }
#endif
        receiver = lightGlassReceiver(hit, sd, mi, p, settings);
#if SAMPLED_SKY_GGX
        traceGlassLobes(sd, p, receiver.normal, receiver.baseAlbedo, hit, settings, coatShare, lobes);
        for (uint i = 0u; i < 2u; ++i)
        {
            const SkyLobeTrace trace = lobes[i];
            const uint addr = lobeAddress(rec, i);
            gRecords[addr+1u] = uint4(0u);
            if (trace.found)
            {
                gRecords[addr] = uint4(trace.hit.instanceID.index, trace.hit.primitiveIndex, asuint(trace.hit.barycentrics));
                gRecords[addr+1u] = uint4(asuint(trace.direction), 1u);
                gRecords[addr+2u] = asuint(float4(trace.throughput, 0.f));
            }
            gRecords[addr+3u] = asuint(float4(trace.broad, 0.f));
            gRecords[addr+4u] = asuint(float4(trace.distant, 0.f));
            radiance[i] = trace.broad + trace.distant;
        }
    }
    const float3 coat = coatShare * radiance[1];
#if SKY_VISIBILITY && BRDF_MODEL != 0
    receiver.diffuse *= 1.f - coatShare;
    receiver.specular = (1.f - coatShare) * (receiver.specular + radiance[0] * receiver.baseAlbedo) + coat;
#else
    receiver.specular += (radiance[0] * max(receiver.baseAlbedo - coatShare, float3(0.f)) + coat) * receiver.materialSpecAO;
#endif
#endif
    const float3 rgb = receiver.diffuse * receiver.diffuseWeight + receiver.specular + receiver.additive;
    gRecords[rec+4u] = uint4(asuint(rgb), 0u);
    return rgb;
}`;
