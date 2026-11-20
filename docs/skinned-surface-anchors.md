# SkinnedSurfaceAnchors

Framework hook H06: surface points that stay on rigid, skinned and morphed meshes, with their surface frame at the
current and the previous pose.

## Purpose

An anchor is a point on a triangle mesh, given as (geometry instance, triangle, barycentrics). The hook recovers its
world position, face normal, shading normal, tangent and texture coordinate at the current pose and at the previous
pose, so that lines, strokes, hatching or particles can be attached to a moving character surface and carried from
one frame to the next. It has two parts:

- `SurfaceFrame.slang`, a Slang module that any pass can import. It evaluates the frame of one point, and it has a
  per-pixel entry point that reads a V-buffer texel. D04 SurfaceTonalHatching uses this to orient its hatching.
- The `SkinnedSurfaceAnchors` compute pass. It resolves a list of anchors into a buffer of records, with the screen
  position and offscreen and occlusion flags of each anchor. It can also write the per-pixel frames as textures.

Scope: anchors and surface frames only. The hook draws nothing: no strokes or lines (D06 PersistentSurfaceStrokes is
reserved) and no boiling or time-jittered lines (D02 SurfaceBoilingLines is reserved). It has no randomness and no
time-dependent jitter.

## Where the poses come from

`Scene.animate` deforms skinned and morphed meshes on the CPU and uploads them into the scene vertex buffer. Skinned
meshes land in world space with an identity world matrix. It also writes the deformed positions of the frame before
into `prevVertices` (positions only), and the instance flag IsDynamic tells which instances use them. Rigid instances
keep their object-space vertices and move with `worldMatrices` and `prevWorldMatrices`. The hook reads these buffers
and does no skinning of its own.

| Quantity | Current pose | Previous pose |
|---|---|---|
| Position | world matrix × scene vertices | previous world matrix × (`prevVertices` if dynamic, else scene vertices) |
| Face normal | from the triangle's world corners | the same, from the previous corners |
| Shading normal | interpolated vertex normals × inverse-transpose world matrix | rigid: the previous matrix; dynamic: the current normal carried with the triangle (see below) |
| Tangent | see the tangent rule | the same rule on the previous corners and normal |
| UV | interpolated vertex UVs | the same |

Both poses run through one code path, and only the matrices and vertex positions differ. As a result, a mesh that did
not move gives the same frame at both poses bit for bit, and the previous position of an anchor equals its current
position in the frame before, also bit for bit. On the first `animate` after the scene is built, the previous pose of
a dynamic mesh is its bind pose (this is how `Scene.animate` fills `prevVertices`).

Dynamic meshes have no previous normals. Their previous shading normal is the current one, carried along with the
triangle. It is expressed in the current triangle's edge frame (first edge, in-plane perpendicular, face normal) and
rebuilt in the previous triangle's edge frame. This is exact when the triangle moves rigidly, and it is the identity
when the triangle's corners did not move. In the blend region of linear-blend skinning, the skinned vertex normals
turn by the weighted bone rotation while the surface also turns with the weight gradient, so the carried normal
differs from the skinned normal of the frame before. In the test, the difference is 0.031 for a 15-degree bend step.

### Tangent rule

The tangent is the first usable candidate in this list. Each candidate is orthogonalised against the shading normal
and dropped when less than `kMinimumTangentRatio` (1e-3) of its length remains.

1. The interpolated vertex tangent of a rigid instance (when `tangent.w != 0`; the bitangent sign is `sign(w)`).
2. The UV gradient dP/du of the triangle (on non-degenerate triangles with non-degenerate UVs). The bitangent sign
   comes from dP/dv.
3. A fixed orthonormal basis of the normal (Duff et al. 2017, "Building an Orthonormal Basis, Revisited", as
   `branchlessONB` in Falcor). It is deterministic and continuous except across the plane n.z = 0.

Dynamic instances skip the vertex tangent, because `Scene.animate` skins positions and normals but leaves tangents in
the bind pose. The UV gradient follows the deformed triangle instead. It is constant per triangle, so it is continuous
where the UV map is affine across neighbouring triangles, and it steps by the change of the UV gradient elsewhere.

### Degenerate triangles and UVs

A triangle is degenerate when twice its area is at most `kMinimumTriangleAreaRatio` (1e-6) times its longest squared
edge. This test is scale free, and it also catches coincident corners and NaN. A degenerate triangle keeps its
interpolated position. Its face normal becomes the shading normal (or `kFallbackNormal` (0, 1, 0) when the vertex
normals are zero too), and its tangent comes from the vertex tangent or the fallback basis. A UV triangle is
degenerate by the same test in UV space, and then the UV-gradient tangent is skipped. Both cases are reported as
flags.

## Slang API (per-pixel and per-point)

```slang
#include "Scene/SceneDefines.slangh"
import RenderPasses.SurfaceAnchors.SurfaceFrame;

Texture2D<PackedHitInfo> gVBuffer;   // VBufferRaster / GBufferRaster `vbuffer`

const SurfaceFrame frame = evalSurfaceFrameFromPackedHit(gVBuffer[pixel], false);  // current pose
if (frame.isValid()) { /* frame.tangentW, frame.getBitangent(), frame.normalW, frame.texC, ... */ }
```

Compile with `scene.getSceneDefines()` and bind the scene with `scene.bindShaderData(root)`.

| Function | Use |
|---|---|
| `SurfaceFrame evalSurfaceFrameFromPackedHit(PackedHitInfo packedHit, bool previous)` | Per pixel from a V-buffer texel; background returns an invalid frame |
| `SurfaceFrame evalSurfaceFrameFromHit(HitInfo hit, bool previous)` | A decoded hit (also from ray queries) |
| `SurfaceFrame evalSurfaceFrame(GeometryInstanceID instanceID, uint triangleIndex, float3 barycentrics, bool previous)` | Any point; barycentrics are the weights of vertices 0, 1, 2 |
| `bool isSurfaceAnchorInRange(GeometryInstanceID instanceID, uint triangleIndex, uint instanceCount)` | Bounds check for indices that do not come from the scene's own V-buffer |

`SurfaceFrame` has these fields: `positionW`, `faceNormalW`, `normalW`, `tangentW`, `bitangentSign`, `texC` and
`flags` (`kSurfaceFrameValid`, `kSurfaceFrameDegenerateTriangle`, `kSurfaceFrameDegenerateUv`,
`kSurfaceFrameTangentFromVertex`, `kSurfaceFrameTangentFromUv`). It also has the methods `isValid()` and
`getBitangent()`. Only triangle meshes give valid frames; displaced triangle meshes, curves and SDF grids are
reported as invalid. `SurfaceFrame.ts` (`buildSurfaceFrame`, `transferDirection`, `isDegenerateTriangle`,
`orthonormalBasisTangent`) is the CPU reference of the same math.

## The pass: inputs and outputs

| Port | Format | Meaning |
|---|---|---|
| `depth` (in, optional) | D32Float (GBufferRaster / VBufferRaster `depth`) | Scene depth; enables the occlusion test |
| `vbuffer` (in, optional) | RGBA32Uint (GBufferRaster / VBufferRaster `vbuffer`) | Hits for the per-pixel frame outputs |
| `anchors` (out) | raw buffer, 160 bytes per anchor (at least one record) | `SurfaceAnchorRecord` per anchor; decode with `decodeSurfaceAnchorRecords` |
| `surfaceNormal` (out, optional) | RGBA32Float | (shading normal, 1) per V-buffer pixel; 0 on background |
| `surfaceTangent` (out, optional) | RGBA32Float | (tangent, bitangent sign); 0 on background |
| `surfaceTexC` (out, optional) | RGBA32Float | (u, v, frame flags, 1); 0 on background |

Connected inputs and per-pixel outputs must all have the same size. Screen positions use that size, or the graph's
default size when nothing is connected.

A record contains the current and previous position, shading normal, face normal and tangent (with the bitangent
sign in w), plus the view depth along the camera forward axis. It also holds the screen position (pixel coordinates,
x right, y down, pixel centres at +0.5, from the current jittered view-projection, as rasterised), the NDC depth, the
scene view depth under the anchor, the UV, `flags` (current frame flags plus `SurfaceAnchorFlags`) and `prevFlags`.
Anchors with an instance or triangle out of range get an all-zero record without `Valid`. Their indices are checked
before anything is read.

## Parameters

| Property | Range | Default | Meaning |
|---|---|---|---|
| `anchors` | list of at most 4096 `{ instance, triangle, barycentrics: [u, v] }` | `[]` | Integer indices; u, v ≥ 0, u + v ≤ 1 are the weights of vertices 1 and 2 |
| `occlusionTolerance` | 0–1 | 0.01 | Relative view-depth margin before an anchor counts as occluded |

```js
{ anchors: [ { instance: 0, triangle: 812, barycentrics: [0.3, 0.2] },
             { instance: 0, triangle: 1630, barycentrics: [0.25, 0.5] } ],
  occlusionTolerance: 0.01 }
```

An update is validated as a whole: any invalid value or unknown name throws and keeps the previous state. Indices are
not checked against the scene in the property, because scenes change; the shader flags them instead. A list of a
different length makes the graph recompile, since it sizes the output buffer.

## Visibility rule

- Offscreen: the anchor is behind the eye (clip w ≤ 0), outside the frame, or outside the depth range [0, 1]. No
  occlusion test is run for it.
- Occlusion, run only for anchors on screen and only with a `depth` input: the depth texel under the anchor is
  unprojected at the texel centre with the inverse view-projection. The anchor is `Occluded` when its view depth is
  greater than that surface's view depth × (1 + `occlusionTolerance`). `DepthTested` records that the test ran.
- Why 1 %: the texel centre lies up to 0.71 px away from the anchor. On a surface at angle θ to the view plane this
  moves the depth by about 0.71 × (2 tan(fovY/2) / height) × tan θ of the distance, which is 4e-4 tan θ at 1080p and
  45 degrees. So 1 % keeps surfaces up to about 88 degrees from being reported as self-occluded, while an occluder
  more than 1 % in front is still detected.

## Determinism and cost

There is no randomness, no history and no wall clock. Fresh graphs repeat bit for bit. The only state is the uploaded
anchor list, which is re-uploaded when the list changes. The anchor kernel runs one thread per anchor, with about 12
vertex loads and three small matrix products per pose. The per-pixel kernel runs one thread per pixel, with the same
work for the current pose only. The per-pixel outputs are three RGBA32Float targets (48 bytes per pixel). GPU timings
have not been measured yet.

## Limits

- Tangents of dynamic meshes are per-triangle UV gradients (see the tangent rule). Skinning vertex tangents in
  `Scene.animate` would give them continuous vertex tangents.
- Previous normals of dynamic meshes are carried with the triangle. In skinning blend regions they differ from the
  previous frame's skinned vertex normals by a few hundredths per 15 degrees of bend.
- Occlusion uses one depth texel. Anchors within a pixel of a depth edge can take the depth of the other side. Thin
  occluders below one pixel are missed.
- Only plain triangle meshes are supported. Displaced meshes, curves and SDF grids are flagged invalid. Normal maps
  are not applied.
- The anchor list is a property, bounded at 4096 entries. Bulk sources such as particle emitters need a buffer input,
  which is not provided yet.
- Mirrored instances follow `IsWorldFrontFaceCW`, which the web scene does not set (as for every pass).

## Licence

Original implementation under the project's licence; no Shadertoy or NC source adapted. The orthonormal-basis
fallback follows the published formula of Duff et al. 2017 (JCGT), as already used by Falcor's `branchlessONB`.
