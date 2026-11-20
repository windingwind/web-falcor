/**
 * Bokeh footprints for ApertureBokeh: the aperture shape scaled by a pixel's CoC radius.
 *
 * Every shape is inscribed in the unit circle, so a CoC radius r bounds the footprint by a disc of radius r:
 *  - Disc: the circle itself;
 *  - Polygon: a regular n-blade iris with its vertices on the circle (one vertex points up at rotation 0);
 *  - Anamorphic: an oval with vertical semi-axis 1 and horizontal semi-axis 1 / squeeze (rotated with the shape).
 * A shape is described by its gauge h(v) (Minkowski functional): the shape scaled by r is { v : h(v) <= r }. Because the
 * shapes lie inside the unit circle, h(v) >= |v|, which is what bounds the gather (BokehDilate).
 *
 * Offsets are in pixels with y pointing up, so rotations are counter-clockwise on screen. The struct is filled by
 * ApertureBokeh.ts (apertureShapeConstants).
 */

/** Values of ApertureShapeParams.kind; mirror ApertureShape in ApertureBokeh.ts. */
static const uint kShapeDisc = 0;
static const uint kShapePolygon = 1;
static const uint kShapeAnamorphic = 2;

/** Largest blade count; mirrors kMaximumBladeCount in ApertureBokeh.ts. */
static const uint kMaxBlades = 9;

/** Half the width of the one-pixel coverage ramp centred on a footprint's boundary (anti-aliased shape edges). */
static const float kCoverageRampHalfWidth = 0.5f;

/**
 * A pixel always covers itself: footprints below this radius are the pixel alone (coverage 1 at its centre, 0 one
 * pixel away), so in-focus pixels pass through the gather unchanged.
 */
static const float kMinimumFootprintRadius = 0.5f;

/** Smallest footprint area: a pixel cannot scatter its colour over less than itself. */
static const float kMinimumFootprintArea = 1.f;

/** The aperture shape; see the file comment. */
struct ApertureShapeParams
{
    uint kind;
    uint bladeCount;
    float areaPerSquaredRadius;  ///< Area of the shape scaled by r, divided by r^2.
    float polygonGaugeScale;     ///< 1 / cos(pi / bladeCount): turns an edge-normal projection into the gauge.
    float2 axisX;                ///< Unit x axis of the rotated shape (y up).
    float2 axisY;                ///< Unit y axis of the rotated shape; the anamorphic oval's long axis.
    float squeeze;               ///< Anamorphic long-to-short axis ratio.
    float4 bladeNormals[kMaxBlades]; ///< Unit outward normals of the polygon's edges in xy (y up).
};

/** The gauge h(offset) of the shape: offset lies on the boundary of the shape scaled by h. */
float apertureGauge(ApertureShapeParams shape, float2 offset)
{
    if (shape.kind == kShapePolygon)
    {
        // The edge facing the offset is the one with the largest normal projection; its distance from the centre is
        // cos(pi / n) for the unit-circumradius polygon.
        float projection = dot(offset, shape.bladeNormals[0].xy);
        for (uint blade = 1; blade < shape.bladeCount; blade++)
        {
            projection = max(projection, dot(offset, shape.bladeNormals[blade].xy));
        }
        return projection * shape.polygonGaugeScale;
    }
    if (shape.kind == kShapeAnamorphic)
    {
        const float2 local = float2(dot(offset, shape.axisX), dot(offset, shape.axisY));
        return length(float2(local.x * shape.squeeze, local.y));
    }
    return length(offset);
}

/** Fraction of a pixel at gauge `gauge` covered by a footprint of CoC radius `radius`. */
float footprintCoverage(float gauge, float radius)
{
    return saturate(max(radius, kMinimumFootprintRadius) - gauge + kCoverageRampHalfWidth);
}

/**
 * Area of the footprint of CoC radius `radius`. A pixel's colour is spread uniformly over it, so a covered pixel
 * receives coverage / area of it; the coverage ramp is centred on the boundary, so the summed coverage of all pixels
 * matches this area.
 */
float footprintArea(ApertureShapeParams shape, float radius)
{
    return max(shape.areaPerSquaredRadius * radius * radius, kMinimumFootprintArea);
}
