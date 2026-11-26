// Adapted from Newton, copyright (c) 2025 The Newton Developers (Apache-2.0).
// See THIRD-PARTY-NOTICES.md and licenses/Newton-Apache-2.0.txt.

float3 normalizedAdjoint(float3 value, float lengthValue, float3 derivative)
{
    return (derivative - value * dot(value, derivative)) / lengthValue;
}

/// Signed angle and its vertex derivatives for two triangles sharing x2--x3.
public bool clothHinge(float3 x0, float3 x1, float3 x2, float3 x3, out float angle, out float3 gradients[4])
{
    const float3 x02 = x2 - x0, x03 = x3 - x0, x12 = x2 - x1, x13 = x3 - x1;
    const float3 edge = x3 - x2;
    const float3 a = cross(x02, x03), b = cross(x13, x12);
    const float lengthA = length(a), lengthB = length(b), lengthEdge = length(edge);
    const float minimumArea = 0.01f * lengthEdge * lengthEdge;
    if (lengthEdge < 1e-6f || lengthA < minimumArea || lengthB < minimumArea)
    {
        angle = 0.f;
        return false;
    }
    const float3 nA = a / lengthA, nB = b / lengthB, e = edge / lengthEdge;
    const float sine = dot(cross(nA, nB), e), cosine = dot(nA, nB);
    angle = atan2(sine, cosine);
    const float denom = max(sine * sine + cosine * cosine, 1e-8f);
    const float3 adjA = normalizedAdjoint(nA, lengthA, (cosine * cross(nB, e) - sine * nB) / denom);
    const float3 adjB = normalizedAdjoint(nB, lengthB, (cosine * cross(e, nA) - sine * nA) / denom);
    gradients[0] = cross(adjA, edge);
    gradients[1] = cross(adjB, -edge);
    gradients[2] = cross(adjA, -x03) + cross(adjB, x13);
    gradients[3] = cross(adjA, x02) + cross(adjB, -x12);
    return true;
}

/// Weights of the point on a triangle closest to p. Call only for non-degenerate triangles.
public float3 clothTriangleWeights(float3 a, float3 b, float3 c, float3 p)
{
    const float3 ab = b - a, ac = c - a;
    const float d1 = dot(ab, p - a), d2 = dot(ac, p - a);
    if (d1 <= 0.f && d2 <= 0.f) return float3(1.f, 0.f, 0.f);
    const float d3 = dot(ab, p - b), d4 = dot(ac, p - b);
    if (d3 >= 0.f && d4 <= d3) return float3(0.f, 1.f, 0.f);
    const float vc = d1 * d4 - d3 * d2;
    if (vc <= 0.f && d1 >= 0.f && d3 <= 0.f)
    {
        const float v = d1 / (d1 - d3);
        return float3(1.f - v, v, 0.f);
    }
    const float d5 = dot(ab, p - c), d6 = dot(ac, p - c);
    if (d6 >= 0.f && d5 <= d6) return float3(0.f, 0.f, 1.f);
    const float vb = d5 * d2 - d1 * d6;
    if (vb <= 0.f && d2 >= 0.f && d6 <= 0.f)
    {
        const float w = d2 / (d2 - d6);
        return float3(1.f - w, 0.f, w);
    }
    const float va = d3 * d6 - d5 * d4;
    if (va <= 0.f && d4 >= d3 && d5 >= d6)
    {
        const float w = (d4 - d3) / (d4 - d3 + d5 - d6);
        return float3(0.f, 1.f - w, w);
    }
    const float v = vb / (va + vb + vc), w = vc / (va + vb + vc);
    return float3(1.f - v - w, v, w);
}

#if EDGE_CONTACTS || HULL_CONTACTS
// Adapted from Warp's intersect.h, copyright (c) 2022 NVIDIA CORPORATION & AFFILIATES.
public float2 clothClosestEdgeWeights(float3 p, float3 q, float3 r, float3 s)
{
    const float3 u = q - p, v = s - r, delta = p - r;
    const float a = dot(u, u), e = dot(v, v), f = dot(v, delta), c = dot(u, delta);
    if (a <= 1e-12f) return float2(0.f, e <= 1e-12f ? 0.f : saturate(f / e));
    if (e <= 1e-12f) return float2(saturate(-c / a), 0.f);
    const float b = dot(u, v), product = b * b;
    const float determinant = fma(a, e, -product) + fma(-b, b, product);
    const float first = determinant > 1e-8f * a * e ? saturate((b * f - c * e) / determinant) : 0.f;
    const float second = (b * first + f) / e;
    if (second < 0.f) return float2(saturate(-c / a), 0.f);
    if (second > 1.f) return float2(saturate((b - c) / a), 1.f);
    return float2(first, second);
}
#endif
