/**
 * CPU reference of the surface-frame math in SurfaceFrame.slang (H06 SkinnedSurfaceAnchors): the frame of a point on
 * a world-space triangle, the degenerate-triangle and degenerate-UV tests, and the transfer of a direction from one
 * pose of a triangle to another. Tests and host code use it to predict what the shader returns; it runs in float64,
 * so it matches the GPU to float32 rounding, not bit for bit.
 */

/** Three-component vector. */
export type SurfaceVec3 = readonly [number, number, number];
/** Two-component vector. */
export type SurfaceVec2 = readonly [number, number];
/** Four-component vector (tangent xyz plus bitangent sign w). */
export type SurfaceVec4 = readonly [number, number, number, number];

/** Frame flags. Mirrors the kSurfaceFrame* constants in SurfaceFrame.slang. */
export enum SurfaceFrameFlags {
    /** Instance and triangle exist and the instance is a triangle mesh; nothing else is set without it. */
    Valid = 0x1,
    /** The triangle has (almost) no area at this pose. */
    DegenerateTriangle = 0x2,
    /** The triangle's texture coordinates span (almost) no area. */
    DegenerateUv = 0x4,
    /** The tangent is the interpolated vertex tangent. */
    TangentFromVertex = 0x8,
    /** The tangent is the UV gradient dP/du; with neither tangent flag it is the fallback basis of the normal. */
    TangentFromUv = 0x10,
}

/**
 * Smallest |cross(e1, e2)| / (longest edge)^2 of a usable triangle; scale free. float32 cross products of
 * well-shaped triangles stay far above it. Mirrors SurfaceFrame.slang.
 */
export const kMinimumTriangleAreaRatio = 1e-6;
/** The same test for the UV triangle. Mirrors SurfaceFrame.slang. */
export const kMinimumUvAreaRatio = 1e-6;
/** Smallest relative length a tangent candidate keeps after removing its normal component. Mirrors SurfaceFrame.slang. */
export const kMinimumTangentRatio = 1e-3;
/** Normal of a frame without any usable normal. Mirrors kFallbackNormal in SurfaceFrame.slang. */
export const kFallbackNormal: SurfaceVec3 = [0, 1, 0];

/** One triangle at one pose, in world space, with its interpolation inputs. */
export interface SurfaceTriangle {
    readonly positions: readonly [SurfaceVec3, SurfaceVec3, SurfaceVec3];
    /** World-space vertex shading normals (need not be unit length). */
    readonly normals: readonly [SurfaceVec3, SurfaceVec3, SurfaceVec3];
    /** World-space vertex tangents with the bitangent sign in w, or null when the mesh has none (or is dynamic). */
    readonly tangents: readonly [SurfaceVec4, SurfaceVec4, SurfaceVec4] | null;
    readonly texCoords: readonly [SurfaceVec2, SurfaceVec2, SurfaceVec2];
    /** True when the front face winds clockwise in world space (GeometryInstanceFlags.IsWorldFrontFaceCW). */
    readonly frontFaceClockwise?: boolean;
}

/** The surface frame of one point (SurfaceFrame in SurfaceFrame.slang). */
export interface SurfaceFrameValue {
    readonly positionW: SurfaceVec3;
    readonly faceNormalW: SurfaceVec3;
    readonly normalW: SurfaceVec3;
    readonly tangentW: SurfaceVec3;
    /** bitangent = cross(normalW, tangentW) * bitangentSign. */
    readonly bitangentSign: number;
    readonly texC: SurfaceVec2;
    /** SurfaceFrameFlags bits. */
    readonly flags: number;
}

/** Barycentric weights (w0, w1, w2) of an anchor's (u, v): the weights of vertices 1 and 2, as in TriangleHit. */
export function barycentricWeights(barycentrics: SurfaceVec2): SurfaceVec3 {
    return [1 - barycentrics[0] - barycentrics[1], barycentrics[0], barycentrics[1]];
}

/** True when the triangle spans at most `minimumRatio` x its longest squared edge (also for NaN corners). */
export function isDegenerateTriangle(a: SurfaceVec3, b: SurfaceVec3, c: SurfaceVec3, minimumRatio = kMinimumTriangleAreaRatio): boolean {
    const ab = subtract(b, a);
    const ac = subtract(c, a);
    const bc = subtract(c, b);
    const longestSquared = Math.max(dot(ab, ab), dot(ac, ac), dot(bc, bc));
    return !(length(cross(ab, ac)) > minimumRatio * longestSquared);
}

/** isDegenerateTriangle() for a triangle in UV space. */
export function isDegenerateUvTriangle(a: SurfaceVec2, b: SurfaceVec2, c: SurfaceVec2): boolean {
    return isDegenerateTriangle([a[0], a[1], 0], [b[0], b[1], 0], [c[0], c[1], 0], kMinimumUvAreaRatio);
}

/**
 * Carries the direction `d` from triangle `from` to triangle `to`: its coordinates in the first triangle's edge frame
 * applied to the second's. Identical or degenerate triangles return `d`. Mirrors transferDirection() in SurfaceFrame.slang.
 */
export function transferDirection(
    d: SurfaceVec3,
    from: readonly [SurfaceVec3, SurfaceVec3, SurfaceVec3],
    to: readonly [SurfaceVec3, SurfaceVec3, SurfaceVec3],
): SurfaceVec3 {
    const same = from.every((corner, index) => corner.every((component, axis) => component === to[index]![axis]));
    if (same || isDegenerateTriangle(...from) || isDegenerateTriangle(...to)) return d;
    const fromFrame = edgeFrame(from);
    const toFrame = edgeFrame(to);
    const local = fromFrame.map((axis) => dot(d, axis));
    return add(add(scale(toFrame[0], local[0]!), scale(toFrame[1], local[1]!)), scale(toFrame[2], local[2]!));
}

/** The frame of the point with `weights` on `triangle`. Mirrors buildSurfaceFrame() in SurfaceFrame.slang. */
export function buildSurfaceFrame(triangle: SurfaceTriangle, weights: SurfaceVec3): SurfaceFrameValue {
    const [p0, p1, p2] = triangle.positions;
    const [uv0, uv1, uv2] = triangle.texCoords;
    let flags = SurfaceFrameFlags.Valid as number;
    const positionW = interpolate(triangle.positions, weights);
    const texC: SurfaceVec2 = [
        uv0[0] * weights[0] + uv1[0] * weights[1] + uv2[0] * weights[2],
        uv0[1] * weights[0] + uv1[1] * weights[1] + uv2[1] * weights[2],
    ];

    const e1 = subtract(p1, p0);
    const e2 = subtract(p2, p0);
    const degenerate = isDegenerateTriangle(p0, p1, p2);
    if (degenerate) flags |= SurfaceFrameFlags.DegenerateTriangle;
    let faceNormal = normalize(cross(e1, e2));
    if (triangle.frontFaceClockwise === true) faceNormal = scale(faceNormal, -1);

    const interpolatedNormal = interpolate(triangle.normals, weights);
    const normalLength = length(interpolatedNormal);
    let normalW: SurfaceVec3;
    if (normalLength > 0) normalW = scale(interpolatedNormal, 1 / normalLength);
    else normalW = degenerate ? kFallbackNormal : faceNormal;
    const faceNormalW = degenerate ? normalW : faceNormal;
    const frame = { positionW, faceNormalW, normalW, texC };

    const degenerateUv = isDegenerateUvTriangle(uv0, uv1, uv2);
    if (degenerateUv) flags |= SurfaceFrameFlags.DegenerateUv;

    if (triangle.tangents) {
        const tangents = triangle.tangents;
        const interpolatedTangent = interpolate([xyz(tangents[0]), xyz(tangents[1]), xyz(tangents[2])], weights);
        const sign = Math.sign(tangents[0][3] * weights[0] + tangents[1][3] * weights[1] + tangents[2][3] * weights[2]);
        const tangent = sign !== 0 ? orthogonalizeTangent(interpolatedTangent, normalW) : null;
        if (tangent) {
            return { ...frame, tangentW: tangent, bitangentSign: sign < 0 ? -1 : 1, flags: flags | SurfaceFrameFlags.TangentFromVertex };
        }
    }
    if (!degenerate && !degenerateUv) {
        const duv1 = [uv1[0] - uv0[0], uv1[1] - uv0[1]] as const;
        const duv2 = [uv2[0] - uv0[0], uv2[1] - uv0[1]] as const;
        const determinant = duv1[0] * duv2[1] - duv2[0] * duv1[1];
        const dPdu = scale(subtract(scale(e1, duv2[1]), scale(e2, duv1[1])), 1 / determinant);
        const dPdv = scale(subtract(scale(e2, duv1[0]), scale(e1, duv2[0])), 1 / determinant);
        const tangent = orthogonalizeTangent(dPdu, normalW);
        if (tangent) {
            const bitangentSign = dot(cross(normalW, tangent), dPdv) < 0 ? -1 : 1;
            return { ...frame, tangentW: tangent, bitangentSign, flags: flags | SurfaceFrameFlags.TangentFromUv };
        }
    }
    return { ...frame, tangentW: orthonormalBasisTangent(normalW), bitangentSign: 1, flags };
}

/**
 * First vector of the branchless orthonormal basis of a unit normal (Duff et al. 2017, "Building an Orthonormal
 * Basis, Revisited"), as branchlessONB() in Falcor's MathHelpers.slang.
 */
export function orthonormalBasisTangent(normal: SurfaceVec3): SurfaceVec3 {
    const sign = normal[2] >= 0 ? 1 : -1;
    const a = -1 / (sign + normal[2]);
    const b = normal[0] * normal[1] * a;
    return [1 + sign * normal[0] * normal[0] * a, sign * b, -sign * normal[0]];
}

/** `candidate` without its component along the unit `normal`, normalised; null when too little of it remains. */
function orthogonalizeTangent(candidate: SurfaceVec3, normal: SurfaceVec3): SurfaceVec3 | null {
    const residual = subtract(candidate, scale(normal, dot(normal, candidate)));
    const residualLength = length(residual);
    return residualLength > kMinimumTangentRatio * length(candidate) ? scale(residual, 1 / residualLength) : null;
}

/** First edge, in-plane perpendicular and unit face normal of a non-degenerate triangle. */
function edgeFrame(triangle: readonly [SurfaceVec3, SurfaceVec3, SurfaceVec3]): [SurfaceVec3, SurfaceVec3, SurfaceVec3] {
    const edge = subtract(triangle[1], triangle[0]);
    const x = normalize(edge);
    const z = normalize(cross(edge, subtract(triangle[2], triangle[0])));
    return [x, cross(z, x), z];
}

function interpolate(values: readonly [SurfaceVec3, SurfaceVec3, SurfaceVec3], weights: SurfaceVec3): SurfaceVec3 {
    return add(add(scale(values[0], weights[0]), scale(values[1], weights[1])), scale(values[2], weights[2]));
}

function xyz(a: SurfaceVec4): SurfaceVec3 {
    return [a[0], a[1], a[2]];
}

function add(a: SurfaceVec3, b: SurfaceVec3): SurfaceVec3 {
    return [a[0] + b[0], a[1] + b[1], a[2] + b[2]];
}

function subtract(a: SurfaceVec3, b: SurfaceVec3): SurfaceVec3 {
    return [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
}

function scale(a: SurfaceVec3, factor: number): SurfaceVec3 {
    return [a[0] * factor, a[1] * factor, a[2] * factor];
}

function dot(a: SurfaceVec3, b: SurfaceVec3): number {
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
}

function cross(a: SurfaceVec3, b: SurfaceVec3): SurfaceVec3 {
    return [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
}

function length(a: SurfaceVec3): number {
    return Math.hypot(a[0], a[1], a[2]);
}

function normalize(a: SurfaceVec3): SurfaceVec3 {
    return scale(a, 1 / length(a));
}
