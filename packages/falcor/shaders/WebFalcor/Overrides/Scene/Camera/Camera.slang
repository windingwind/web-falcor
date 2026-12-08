/***************************************************************************
 # Copyright (c) 2015-22, NVIDIA CORPORATION. All rights reserved.
 #
 # WebFalcor override: adds orthographic primary ray generation when
 # `data.projMat[3][3] != 0.f` (glTF 2.0 `camera.orthographic`, A332/G81)
 # while preserving perspective `computeRayPinhole` / `computeRayThinlens`
 # verbatim.
 **************************************************************************/
import Scene.Camera.CameraData;
__exported import Utils.Math.Ray;
import Utils.Math.MathHelpers;

struct Camera
{
    CameraData data;

    float3 getPosition() { return data.posW; }
    float4x4 getViewProj() { return data.viewProjMat; }
    bool isOrthographic() { return data.projMat[3][3] != 0.f; }

    /** Convert the camera's view-depth planes to distances along its normalized ray. */
    float2 getRayClipInterval(const float3 rayDir)
    {
        const float invCos = isOrthographic() ? 1.f : 1.f / dot(normalize(data.cameraW), rayDir);
        return float2(data.nearZ, data.farZ) * invCos;
    }

    /** Computes a camera ray for a given pixel assuming a pinhole (or orthographic) camera model.
        The camera jitter is taken into account to compute the sample position on the image plane.
        \param[in] pixel Pixel coordinates with origin in top-left.
        \param[in] frameDim Image plane dimensions in pixels.
        \param[in] applyJitter true if jitter should be applied else false.
        \return Returns the camera ray.
    */
    Ray computeRayPinhole(uint2 pixel, uint2 frameDim, bool applyJitter = true)
    {
        Ray ray;

        if (isOrthographic())
        {
            float2 p = (pixel + float2(0.5f, 0.5f)) / frameDim;
            if (applyJitter) p += float2(-data.jitterX, data.jitterY);
            float2 ndc = float2(2, -2) * p + float2(-1, 1);

            ray.origin = data.posW + ndc.x * data.cameraU + ndc.y * data.cameraV;
            ray.dir = normalize(data.cameraW);
            ray.tMin = data.nearZ;
            ray.tMax = data.farZ;
            return ray;
        }

        // Compute the normalized ray direction assuming a pinhole camera.
        ray.origin = data.posW;
        ray.dir = normalize(computeNonNormalizedRayDirPinhole(pixel, frameDim, applyJitter));

        const float2 clip = getRayClipInterval(ray.dir);
        ray.tMin = clip.x;
        ray.tMax = clip.y;

        return ray;
    }

    /** Computes the primary ray's direction, non-normalized assuming pinhole camera model.
        The camera jitter is taken into account to compute the sample position on the image plane.
        \param[in] pixel Pixel coordinates with origin in top-left.
        \param[in] frameDim Image plane dimensions in pixels.
        \param[in] applyJitter True if jitter should be applied else false.
        \return Returns the non-normalized ray direction
    */
    float3 computeNonNormalizedRayDirPinhole(uint2 pixel, uint2 frameDim, bool applyJitter = true)
    {
        if (isOrthographic())
        {
            return data.cameraW;
        }

        // Compute sample position in screen space in [0,1] with origin at the top-left corner.
        // The camera jitter offsets the sample by +-0.5 pixels from the pixel center.
        float2 p = (pixel + float2(0.5f, 0.5f)) / frameDim;
        if (applyJitter) p += float2(-data.jitterX, data.jitterY);
        float2 ndc = float2(2, -2) * p + float2(-1, 1);

        // Compute the non-normalized ray direction assuming a pinhole camera.
        return ndc.x * data.cameraU + ndc.y * data.cameraV + data.cameraW;
    }

    /** Computes a camera ray for a given pixel assuming a thin-lens camera model.
        The camera jitter is taken into account to compute the sample position on the image plane.
        \param[in] pixel Pixel coordinates with origin in top-left.
        \param[in] frameDim Image plane dimensions in pixels.
        \param[in] u Uniform 2D sample.
        \return Returns the camera ray.
    */
    Ray computeRayThinlens(uint2 pixel, uint2 frameDim, float2 u)
    {
        if (isOrthographic())
        {
            return computeRayPinhole(pixel, frameDim, true);
        }

        Ray ray;

        // Sample position in screen space in [0,1] with origin at the top-left corner.
        // The camera jitter offsets the sample by +-0.5 pixels from the pixel center.
        float2 p = (pixel + float2(0.5f, 0.5f)) / frameDim + float2(-data.jitterX, data.jitterY);
        float2 ndc = float2(2, -2) * p + float2(-1, 1);

        // Compute the normalized ray direction assuming a thin-lens camera.
        ray.origin = data.posW;
        ray.dir = ndc.x * data.cameraU + ndc.y * data.cameraV + data.cameraW;
        float2 apertureSample = sample_disk(u); // Sample lies in the unit disk [-1,1]^2
        float3 rayTarget = ray.origin + ray.dir;
        ray.origin += data.apertureRadius * (apertureSample.x * normalize(data.cameraU) + apertureSample.y * normalize(data.cameraV));
        ray.dir = normalize(rayTarget - ray.origin);

        const float2 clip = getRayClipInterval(ray.dir);
        ray.tMin = clip.x;
        ray.tMax = clip.y;

        return ray;
    }
};
