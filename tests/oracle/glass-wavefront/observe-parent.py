"""Install write-only observations in a private git archive of 487e4592."""
import pathlib, sys
root = pathlib.Path(sys.argv[1])
glass = root / 'packages/render-passes/src/Glass'
def replace(file, anchor, new):
    text = file.read_text()
    if text.count(anchor) != 1: raise ValueError(f"{file.name}: expected one {anchor!r}")
    file.write_text(text.replace(anchor,new))
source = glass/'GlassSceneRadiance.slangh'
replace(source, 'float3 shadeOpaqueHit(', 'RWStructuredBuffer<uint4> gParity;\nfloat3 shadeOpaqueHit(')
replace(source, '    GlassReceiverLight receiver;\n#if SAMPLED_SKY_GGX', '''    const uint addr = (settings.pixel.y * gFrameDim.x + settings.pixel.x) * 14u;
    GlassReceiverLight receiver;
#if SAMPLED_SKY_GGX''')
replace(source, 'const float3 local = trace.throughput * shadePreparedReflection(sd, mi, settings.pixel);',
'''const float3 hitRGB = shadePreparedReflection(sd, mi, settings.pixel);
            const float3 local = trace.throughput * hitRGB;
            const uint i = addr + 2u + (visit-1u)*6u;
            gParity[i] = uint4(trace.hit.instanceID.index, trace.hit.primitiveIndex, asuint(trace.hit.barycentrics));
            gParity[i+1u] = uint4(asuint(trace.direction), 1u);
            gParity[i+4u] = asuint(float4(local,0.f));
            gParity[i+5u] = asuint(float4(hitRGB,0.f));''')
replace(source,'for (uint i = 0u; i < 2u; ++i) lobeRadiance[i] = lobes[i].broad + lobes[i].distant;',
'''for (uint i = 0u; i < 2u; ++i)
        {
            lobeRadiance[i] = lobes[i].broad + lobes[i].distant;
            const uint k = addr + 2u + i*6u;
            gParity[k+2u] = asuint(float4(lobes[i].broad,0.f));
            gParity[k+3u] = asuint(float4(lobes[i].distant,0.f));
        }''')
replace(source,'    return receiver.diffuse * receiver.diffuseWeight + receiver.specular + receiver.additive;',
'''    gParity[addr] = uint4(1u,0u,0u,0u);
    gParity[addr+1u] = asuint(float4(receiver.diffuse * receiver.diffuseWeight,0.f));
    return receiver.diffuse * receiver.diffuseWeight + receiver.specular + receiver.additive;''')
replace(glass/'GlassRefraction.ts','        root["gOutput"] = destination;\n        for (const', '        root["gParity"] = (globalThis as any).a196Parity;\n        root["gOutput"] = destination;\n        for (const')
