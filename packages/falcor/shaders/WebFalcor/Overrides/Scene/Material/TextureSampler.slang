/**
 * WebFalcor override of Scene/Material/TextureSampler.slang (docs §4.3).
 * Diff vs upstream: ITextureSampler and all implementations gain a
 * Texture2DArray overload (uv.z = layer) used by the MaterialSystem override's
 * packed texture array (WGSL has no binding arrays). uv.xy are layer
 * coordinates and uvScale the texture's share of the layer, so LODs use the
 * texture's own size and explicit gradients map into layer space.
 */
/***************************************************************************
 # Copyright (c) 2015-23, NVIDIA CORPORATION. All rights reserved.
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

/** Interface for texture sampling techniques.
    Types implementing this interface support sampling using different LOD computation techniques
*/
[anyValueSize(32)]
interface ITextureSampler
{
    /** Sample from a 2D texture using the level of detail computed by this method
    */
    float4 sampleTexture(Texture2D t, SamplerState s, float2 uv);
    /// WebFalcor: layered-array variant (uv.z = layer) for the packed material texture array.
    float4 sampleTexture(Texture2DArray t, SamplerState s, float3 uv, float2 uvScale);
#ifdef MATERIAL_SYSTEM_HAS_AUTHORED_SAMPLERS
    float getAuthoredLod(float2 uv, float2 dim);
#endif
};

#ifdef MATERIAL_SYSTEM_HAS_AUTHORED_SAMPLERS
float gradientMaterialLod(float2 dx, float2 dy, float2 dim)
{
    dx *= dim;
    dy *= dim;
    return 0.5f * log2(max(dot(dx, dx), dot(dy, dy)));
}
#endif

/** Texture sampling using implicit gradients from finite differences within quads.

    Shader model 6.5 and lower *only* supports gradient operations in pixel shaders.
    Usage in other shader stages will generate a compiler error.

    Shader model 6.6 adds support for gradient operations in other shader stages,
    but the application is responsible for making sure the neighboring threads
    within 2x2 quads have appropriate data for gradient computations to be valid.
*/
struct ImplicitLodTextureSampler : ITextureSampler
{
    __init()
    {
    }

#ifdef MATERIAL_SYSTEM_HAS_AUTHORED_SAMPLERS
    float getAuthoredLod(float2 uv, float2 dim)
    {
        return gradientMaterialLod(ddx(uv), ddy(uv), dim);
    }
#endif

    float4 sampleTexture(Texture2D t, SamplerState s, float2 uv)
    {
        return t.Sample(s, uv);
    }

    float4 sampleTexture(Texture2DArray t, SamplerState s, float3 uv, float2 uvScale)
    {
        return t.Sample(s, uv);
    }
};

/** Texture sampling using an explicit scalar level of detail.
*/
struct ExplicitLodTextureSampler : ITextureSampler
{
    float lod; ///< The explicit level of detail to use

    __init(float lod)
    {
        this.lod = lod;
    }

#ifdef MATERIAL_SYSTEM_HAS_AUTHORED_SAMPLERS
    float getAuthoredLod(float2 uv, float2 dim)
    {
        return lod;
    }
#endif

    float4 sampleTexture(Texture2D t, SamplerState s, float2 uv)
    {
        return t.SampleLevel(s, uv, lod);
    }

    float4 sampleTexture(Texture2DArray t, SamplerState s, float3 uv, float2 uvScale)
    {
        return t.SampleLevel(s, uv, lod);
    }
};

/** Texture sampling using an explicit scalar level of detail using ray cones (with texture dimensions
    "subtracted" from the LOD value, and added back in before SampleLevel()).
*/
struct ExplicitRayConesLodTextureSampler : ITextureSampler
{
    float rayconesLODWithoutTexDims;    ///< this is \Delta_t, which is texture independent, plus the rest of the terms, except the texture size, which is added below

    __init(float rayconesLODWithoutTexDims)
    {
        this.rayconesLODWithoutTexDims = rayconesLODWithoutTexDims;
    }

#ifdef MATERIAL_SYSTEM_HAS_AUTHORED_SAMPLERS
    float getAuthoredLod(float2 uv, float2 dim)
    {
        return 0.5f * log2(dim.x * dim.y) + rayconesLODWithoutTexDims;
    }
#endif

    float4 sampleTexture(Texture2D t, SamplerState s, float2 uv)
    {
        uint txw, txh;
        t.GetDimensions(txw, txh);
        float lambda = 0.5 * log2(txw * txh) + rayconesLODWithoutTexDims;
        return t.SampleLevel(s, uv, lambda);
    }

    float4 sampleTexture(Texture2DArray t, SamplerState s, float3 uv, float2 uvScale)
    {
        uint txw, txh;
        uint _elems;
        t.GetDimensions(txw, txh, _elems);
        float lambda = 0.5 * log2(txw * uvScale.x * txh * uvScale.y) + rayconesLODWithoutTexDims;
        return t.SampleLevel(s, uv, lambda);
    }
};


/** Texture sampling using an explicit scalar, i.e., isotropic, level of detail using ray diffs,
    with the final LOD computations done below, since they are dependent on texture dimensions.
    Use ExplicitGradientTextureSampler if you want anisotropic filtering with ray diffs.
*/
struct ExplicitRayDiffsIsotropicTextureSampler : ITextureSampler
{
    enum class Mode { IsotropicOpenGLStyle, IsotropicPBRTStyle };
    static const Mode kMode = Mode::IsotropicOpenGLStyle;

    float2 dUVdx;               ///< derivatives in x over uv
    float2 dUVdy;               ///< derivatives in y over uv

    __init(float2 dUVdx, float2 dUVdy)
    {
        this.dUVdx = dUVdx;
        this.dUVdy = dUVdy;
    }

#ifdef MATERIAL_SYSTEM_HAS_AUTHORED_SAMPLERS
    float getAuthoredLod(float2 uv, float2 dim)
    {
        if (kMode == Mode::IsotropicPBRTStyle)
            return log2(2.f * max(dim.x * max(abs(dUVdx.x), abs(dUVdy.x)), dim.y * max(abs(dUVdx.y), abs(dUVdy.y))));
        return gradientMaterialLod(dUVdx, dUVdy, dim);
    }
#endif

    float4 sampleTexture(Texture2D t, SamplerState s, float2 uv)
    {
        uint2 dim;
        t.GetDimensions(dim.x, dim.y);

        switch (kMode)
        {
        case Mode::IsotropicOpenGLStyle:
            {
                // Sharper, but alias sometimes for sharp edges textures.
                const float2 duvdx = dUVdx * dim.x;
                const float2 duvdy = dUVdy * dim.y;
                const float lambda = 0.5f * log2(max(dot(duvdx, duvdx), dot(duvdy, duvdy)));
                return t.SampleLevel(s, uv, lambda);
            }
        case Mode::IsotropicPBRTStyle:
            {
                // PBRT style (much blurrier, but never (?) aliases).
                const float filterWidth = 2.f * max(dim.x * max(abs(dUVdx.x), abs(dUVdy.x)), dim.y * max(abs(dUVdx.y), abs(dUVdy.y)));
                const float lambda = log2(filterWidth);
                return t.SampleLevel(s, uv, lambda);
            }
        }

        return float4(0.f);
    }

    float4 sampleTexture(Texture2DArray t, SamplerState s, float3 uv, float2 uvScale)
    {
        uint2 arrayDim;
        uint _elems;
        t.GetDimensions(arrayDim.x, arrayDim.y, _elems);
        const float2 dim = arrayDim * uvScale;

        switch (kMode)
        {
        case Mode::IsotropicOpenGLStyle:
            {
                // Sharper, but alias sometimes for sharp edges textures.
                const float2 duvdx = dUVdx * dim.x;
                const float2 duvdy = dUVdy * dim.y;
                const float lambda = 0.5f * log2(max(dot(duvdx, duvdx), dot(duvdy, duvdy)));
                return t.SampleLevel(s, uv, lambda);
            }
        case Mode::IsotropicPBRTStyle:
            {
                // PBRT style (much blurrier, but never (?) aliases).
                const float filterWidth = 2.f * max(dim.x * max(abs(dUVdx.x), abs(dUVdy.x)), dim.y * max(abs(dUVdx.y), abs(dUVdy.y)));
                const float lambda = log2(filterWidth);
                return t.SampleLevel(s, uv, lambda);
            }
        }

        return float4(0.f);
    }
};

/** Texture sampling using explicit screen-space gradients.
*/
struct ExplicitGradientTextureSampler : ITextureSampler
{
    float2 gradX; ///< Gradient of texture coordinate in the screen-space X direction
    float2 gradY; ///< Gradient of texture coordiante in teh screen-space Y direction

    __init(float2 gradX, float2 gradY)
    {
        this.gradX = gradX;
        this.gradY = gradY;
    }

#ifdef MATERIAL_SYSTEM_HAS_AUTHORED_SAMPLERS
    float getAuthoredLod(float2 uv, float2 dim)
    {
        return gradientMaterialLod(gradX, gradY, dim);
    }
#endif

    float4 sampleTexture(Texture2D t, SamplerState s, float2 uv)
    {
        return t.SampleGrad(s, uv, gradX, gradY);
    }

    float4 sampleTexture(Texture2DArray t, SamplerState s, float3 uv, float2 uvScale)
    {
        return t.SampleGrad(s, uv, gradX * uvScale, gradY * uvScale);
    }
};

/** Texture sampling using filtered importance sampling
    The filters applied are controlled by the UV and LOD jitter values passed at init time.
*/
struct StochasticTextureSampler : ITextureSampler
{
    float2 gradX;           ///< Gradient of texture coordinate in the screen-space X direction
    float2 gradY;           ///< Gradient of texture coordiante in teh screen-space Y direction
    float2 uvJitter;        ///< Stochastic uv jitter
    float lodJitter;        ///< Stochastic lod jitter
    float maxAnisotropy;    ///< Max anisotropy (ratio between major and minor ellipse axes)

    __init(
    float2 gradX, float2 gradY, float2 uvJitter, float lodJitter, float maxAnisotropy=64)    
    {
        this.gradX = gradX;
        this.gradY = gradY;
        this.uvJitter = uvJitter;
        this.lodJitter = lodJitter;
        this.maxAnisotropy = maxAnisotropy;
    }

#ifdef MATERIAL_SYSTEM_HAS_AUTHORED_SAMPLERS
    float getAuthoredLod(float2 uv, float2 dim)
    {
        const float2 x = gradX * dim;
        const float2 y = gradY * dim;
        const float minorLength = min(length(x), length(y));
        const float majorLength = max(length(x), length(y));
        return log2(minorLength > 0.f ? max(minorLength, majorLength / maxAnisotropy) : 0.f) + lodJitter;
    }
#endif

    float4 sampleTexture(Texture2D t, SamplerState s, float2 uv)
    {       
        uint2 dim;
        t.GetDimensions(dim.x, dim.y);    
        let dudx = dim.x * gradX.x;
        let dvdx = dim.y * gradX.y;
        let dudy = dim.x * gradY.x;
        let dvdy = dim.y * gradY.y;

        // Find min and max ellipse axis
        float2 maxAxis = float2(dudy, dvdy);
        float2 minAxis = float2(dudx, dvdx);
        if (dot(minAxis, minAxis) > dot(maxAxis, maxAxis))
        {
            minAxis = float2(dudy, dvdy);
            maxAxis = float2(dudx, dvdx);
        }

        float minAxisLength = length(minAxis);
        float maxAxisLength = length(maxAxis);
        
        if (minAxisLength > 0 && (minAxisLength * maxAnisotropy) < maxAxisLength)
        {
            let scale = maxAxisLength / (minAxisLength * maxAnisotropy);
            minAxisLength *= scale;
        }       

        // No need to clamp to min and max lod levels, as HW should do it for free.
        let lod = log2(minAxisLength) + lodJitter;

        uv.xy = uv.xy * dim + uvJitter;
        uv.xy = (floor(uv.xy) + 0.5) / dim;        

        return t.SampleLevel(s, uv, lod);
    }

    float4 sampleTexture(Texture2DArray t, SamplerState s, float3 uv, float2 uvScale)
    {       
        uint2 arrayDim;
        uint _elems;
        t.GetDimensions(arrayDim.x, arrayDim.y, _elems);
        const float2 dim = arrayDim * uvScale;
        let dudx = dim.x * gradX.x;
        let dvdx = dim.y * gradX.y;
        let dudy = dim.x * gradY.x;
        let dvdy = dim.y * gradY.y;

        // Find min and max ellipse axis
        float2 maxAxis = float2(dudy, dvdy);
        float2 minAxis = float2(dudx, dvdx);
        if (dot(minAxis, minAxis) > dot(maxAxis, maxAxis))
        {
            minAxis = float2(dudy, dvdy);
            maxAxis = float2(dudx, dvdx);
        }

        float minAxisLength = length(minAxis);
        float maxAxisLength = length(maxAxis);
        
        if (minAxisLength > 0 && (minAxisLength * maxAnisotropy) < maxAxisLength)
        {
            let scale = maxAxisLength / (minAxisLength * maxAnisotropy);
            minAxisLength *= scale;
        }       

        // No need to clamp to min and max lod levels, as HW should do it for free.
        let lod = log2(minAxisLength) + lodJitter;

        uv.xy = uv.xy * arrayDim + uvJitter;
        uv.xy = (floor(uv.xy) + 0.5) / arrayDim;

        return t.SampleLevel(s, uv, lod);
    }
};


#ifdef MATERIAL_SYSTEM_HAS_AUTHORED_SAMPLERS
// These modes mirror encodeMaterialTextureSampler on the host. Work in each image's
// texel coordinates so bilinear taps cannot leak into a neighboring tile or padded area.
struct AuthoredMaterialTextureSampler : ITextureSampler
{
    uint state;
    float lod;
    uint2 baseDim;
    uint maxMip;

    float wrapUv(float v, uint wrap)
    {
        if (wrap == 0) return frac(v);
        if (wrap == 1) return clamp(v, 0.f, 1.f);
        return 1.f - abs(2.f * frac(0.5f * v) - 1.f);
    }

    int wrapTexel(int v, int size, uint wrap)
    {
        if (wrap == 0)
        {
            if (v < 0) return size - 1;
            if (v >= size) return 0;
            return v;
        }
        // Mirrored coordinates have already been folded. Both taps at an edge use the edge texel.
        return clamp(v, 0, size - 1);
    }

    float4 sampleLevel(Texture2DArray t, float3 uv, uint level, bool linearFilter)
    {
        const int2 dim = int2(max(baseDim >> level, uint2(1)));
        const uint wrapU = (state >> 5) & 3;
        const uint wrapV = (state >> 7) & 3;
        const float2 xy = float2(wrapUv(uv.x, wrapU), wrapUv(uv.y, wrapV)) * float2(dim);
        const int layer = int(uv.z);
#ifdef MATERIAL_SYSTEM_AUTHORED_LINEAR
        if (linearFilter)
        {
            const float2 centered = xy - 0.5f;
            const int2 base = int2(floor(centered));
            const float2 weight = frac(centered);
            const int x0 = wrapTexel(base.x, dim.x, wrapU);
            const int x1 = wrapTexel(base.x + 1, dim.x, wrapU);
            const int y0 = wrapTexel(base.y, dim.y, wrapV);
            const int y1 = wrapTexel(base.y + 1, dim.y, wrapV);
            const int mip = int(level);
            return lerp(
                lerp(t.Load(int4(x0, y0, layer, mip)), t.Load(int4(x1, y0, layer, mip)), weight.x),
                lerp(t.Load(int4(x0, y1, layer, mip)), t.Load(int4(x1, y1, layer, mip)), weight.x),
                weight.y
            );
        }
#endif
        const int2 p = min(int2(xy), dim - 1);
        return t.Load(int4(p, layer, int(level)));
    }

    float getAuthoredLod(float2 uv, float2 dim) { return lod; }

    float4 sampleTexture(Texture2D t, SamplerState s, float2 uv)
    {
        return t.SampleLevel(s, uv, lod);
    }

    float4 sampleTexture(Texture2DArray t, SamplerState s, float3 uv, float2 uvScale)
    {
        const bool linearFilter = (state & (lod > 0.f ? 4 : 2)) != 0;
        const uint mipFilter = (state >> 3) & 3;
        if (mipFilter == 0 || lod <= 0.f) return sampleLevel(t, uv, 0, linearFilter);
        const float level = min(lod, float(maxMip));
#ifdef MATERIAL_SYSTEM_AUTHORED_LINEAR_MIP
        if (mipFilter == 2)
        {
            const uint lower = uint(level);
            const float4 value = sampleLevel(t, uv, lower, linearFilter);
            if (lower == maxMip || frac(level) == 0.f) return value;
            return lerp(value, sampleLevel(t, uv, lower + 1, linearFilter), frac(level));
        }
#endif
        return sampleLevel(t, uv, uint(floor(level + 0.5f)), linearFilter);
    }
};
#endif
