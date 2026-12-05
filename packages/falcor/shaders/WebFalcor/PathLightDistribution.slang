// Versioned packed layout is defined in PathLightTree.ts and PathLightSampler.ts.
ByteAddressBuffer gPathLightDistribution;

static const uint kPathLightTreeMode = 2u;
static const uint kPathLightHeaderBytes = 48u;
static const uint kPathLightRowBytes = 16u;
static const uint kPathLightNodeBytes = 64u;
static const uint kPathLightNoIndex = 0xffffffffu;
static const uint kPathLightUnboundedIndex = 0x80000000u;
static const uint kPathLightMaxDepth = 20u;

export struct PathLightReceiver
{
    float3 pos;
    float3 normal;
    bool upper;
    bool lower;
};

struct PathLightNode
{
    float3 center;
    float radius;
    float3 axis;
    float coneCos;
    float power;
    uint left;
    uint right;
    uint parent;
    uint lightIndex;
};

PathLightNode loadPathLightNode(uint index)
{
    const uint offset = gPathLightDistribution.Load(40) + index * kPathLightNodeBytes;
    const float4 sphere = asfloat(gPathLightDistribution.Load4(offset));
    const float4 cone = asfloat(gPathLightDistribution.Load4(offset + 16));
    const uint4 links = gPathLightDistribution.Load4(offset + 32);
    return PathLightNode(sphere.xyz, sphere.w, cone.xyz, cone.w, asfloat(links.x),
                         links.y, links.z, links.w, gPathLightDistribution.Load(offset + 48));
}

// Bound the receiver projection over all directions subtended by the node sphere.
float pathLightCosUpper(float cosCenter, float cosExtent, float sinExtent)
{
    if (cosCenter >= cosExtent) return 1.f;
    return cosCenter * cosExtent + sqrt(max(0.f, 1.f - cosCenter * cosCenter)) * sinExtent;
}

float pathLightImportance(PathLightNode node, PathLightReceiver receiver)
{
    const float3 toLight = node.center - receiver.pos;
    const float distance = length(toLight);
    const float nearDistance = max(distance - node.radius, 0.001f);
    const float distanceWeight = rcp(nearDistance) * rcp(nearDistance);
    if (distance <= node.radius) return node.power * distanceWeight;

    const float3 direction = toLight / distance;
    const float sinExtent = saturate(node.radius / distance);
    const float cosExtent = sqrt(max(0.f, 1.f - sinExtent * sinExtent));
    const float emissionCos = pathLightCosUpper(clamp(dot(node.axis, -direction), -1.f, 1.f), cosExtent, sinExtent);
    if (emissionCos + 0.00001f < node.coneCos) return 0.f;

    float cosine = 1.f;
    if (receiver.upper != receiver.lower)
    {
        const float3 normal = receiver.upper ? receiver.normal : -receiver.normal;
        cosine = saturate(pathLightCosUpper(clamp(dot(normal, direction), -1.f, 1.f), cosExtent, sinExtent));
    }
    return node.power * distanceWeight * cosine;
}

float pathLightLeftProbability(PathLightNode left, PathLightNode right, PathLightReceiver receiver)
{
    const float powerMix = clamp(left.power / (left.power + right.power), 0.25f, 0.75f);
    const float leftImportance = pathLightImportance(left, receiver);
    const float rightImportance = pathLightImportance(right, receiver);
    const float totalImportance = leftImportance + rightImportance;
    const float importance = totalImportance > 0.f ? leftImportance / totalImportance : powerMix;
    // Keep positive support even if a conservative bound is zero or rounds to zero.
    return lerp(importance, powerMix, 0.125f);
}

bool samplePathLightCdf(float u, out uint lightIndex, out float pmf)
{
    uint begin = 0;
    const uint count = gPathLightDistribution.Load(12);
    uint end = count;
    while (begin < end)
    {
        const uint mid = begin + (end - begin) / 2;
        if (u < asfloat(gPathLightDistribution.Load(kPathLightHeaderBytes + kPathLightRowBytes * mid))) end = mid;
        else begin = mid + 1;
    }
    lightIndex = kPathLightNoIndex;
    pmf = 0.f;
    if (begin == count) return false;
    const uint row = kPathLightHeaderBytes + kPathLightRowBytes * begin;
    lightIndex = gPathLightDistribution.Load(row + 8);
    pmf = asfloat(gPathLightDistribution.Load(row + 4));
    return pmf > 0.f;
}

export bool samplePathAnalyticLight(PathLightReceiver receiver, float u, out uint lightIndex, out float pmf)
{
    if (gPathLightDistribution.Load(20) != kPathLightTreeMode) return samplePathLightCdf(u, lightIndex, pmf);

    const float pUnbounded = asfloat(gPathLightDistribution.Load(36));
    const float last = asfloat(0x3f7fffffu);
    if (u < pUnbounded)
    {
        const bool valid = samplePathLightCdf(clamp(u / pUnbounded, 0.f, last), lightIndex, pmf);
        pmf *= pUnbounded;
        return valid;
    }

    lightIndex = kPathLightNoIndex;
    pmf = 0.f;
    if (gPathLightDistribution.Load(32) == 0u) return false;
    pmf = 1.f - pUnbounded;
    u = clamp((u - pUnbounded) / pmf, 0.f, last);
    PathLightNode node = loadPathLightNode(0);
    while (node.lightIndex == kPathLightNoIndex)
    {
        const PathLightNode left = loadPathLightNode(node.left);
        const PathLightNode right = loadPathLightNode(node.right);
        const float pLeft = pathLightLeftProbability(left, right, receiver);
        if (u < pLeft)
        {
            node = left;
            pmf *= pLeft;
            u = clamp(u / pLeft, 0.f, last);
        }
        else
        {
            node = right;
            pmf *= 1.f - pLeft;
            u = clamp((u - pLeft) / (1.f - pLeft), 0.f, last);
        }
    }
    lightIndex = node.lightIndex;
    return true;
}

// Reconstruct the leaf route so both techniques multiply root-to-leaf.
export float pathAnalyticLightPMF(PathLightReceiver receiver, uint lightIndex)
{
    if (lightIndex >= gPathLightDistribution.Load(28)) return 0.f;
    const uint mapped = gPathLightDistribution.Load(kPathLightHeaderBytes + lightIndex * kPathLightRowBytes + 12);
    if (mapped == kPathLightNoIndex) return 0.f;
    if (gPathLightDistribution.Load(20) != kPathLightTreeMode)
        return asfloat(gPathLightDistribution.Load(kPathLightHeaderBytes + mapped * kPathLightRowBytes + 4));

    const float pUnbounded = asfloat(gPathLightDistribution.Load(36));
    if ((mapped & kPathLightUnboundedIndex) != 0u)
    {
        const uint row = mapped & ~kPathLightUnboundedIndex;
        return pUnbounded * asfloat(gPathLightDistribution.Load(kPathLightHeaderBytes + row * kPathLightRowBytes + 4));
    }

    uint route = 0;
    uint depth = 0;
    uint index = mapped;
    PathLightNode node = loadPathLightNode(index);
    while (node.parent != kPathLightNoIndex && depth < kPathLightMaxDepth)
    {
        const uint parent = node.parent;
        node = loadPathLightNode(parent);
        route = (route << 1) | uint(node.right == index);
        index = parent;
        ++depth;
    }
    float pmf = 1.f - pUnbounded;
    while (depth > 0)
    {
        const PathLightNode left = loadPathLightNode(node.left);
        const PathLightNode right = loadPathLightNode(node.right);
        const float pLeft = pathLightLeftProbability(left, right, receiver);
        const bool useRight = (route & 1u) != 0u;
        pmf *= useRight ? 1.f - pLeft : pLeft;
        node = useRight ? right : left;
        route >>= 1;
        --depth;
    }
    return pmf;
}

export float3 pathLightCategoryProbabilities()
{
    return asfloat(gPathLightDistribution.Load3(0));
}
