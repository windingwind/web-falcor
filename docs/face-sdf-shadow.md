# FaceSdfShadow

`FaceSdfShadow` draws the art-directed face shadow of anime characters. A head-space threshold map is selected by
the light direction and mirrored left/right. When the head turns, the shadow keeps its painted shape.

## Purpose

Anime faces look wrong when they are lit by their normals: noses, lips and cheeks give blotchy shadows. Guilty Gear
Xrd (GDC 2015) hand-edits normals for this reason. Dragon Ball FighterZ, Guilty Gear Strive and Genshin-style characters
use a face shadow threshold map instead. For each point of the face, the map stores the horizontal light angle at which
the point falls into shadow. This pass implements the threshold-map technique for faces only. It is not general
cel/toon lighting: body lighting stays with other passes.

Each frame, for every head binding of `CharacterStyleBindings`:

1. The head frame comes from the binding (node, origin, forward, up in node-local space) and the node's world matrix,
   taken from `Scene.getAnimationNodePose(node).world`. side = cross(up, forward), the character's left.
2. The light direction is moved into the head frame. Its horizontal angle φ from forward gives the threshold
   t = φ / π: 0 for light from the front, 0.5 from the side, 1 from behind. Light from the character's right
   (negative side component) samples the map mirrored, u → 1 − u.
3. Elevation rule: as the light's elevation above or below the head's horizontal plane rises from `elevationFadeStart`
   to 90°, t fades smoothly to 0, so the face is unshadowed under a vertical light. The azimuth of a near-vertical
   light is unstable. Anime shading keeps overhead and under-lights flat instead of painting a side shadow that flips
   when the light crosses the vertical.
4. A face pixel is lit when map(u, v) > t. The edge is anti-aliased with a smoothstep band of width `softness`.
   Coverage = 1 − smoothstep(t − softness/2, t + softness/2, map).

Map coordinates (FaceShadowMap.ts):
- u runs from the map's left edge to its right edge, which is the character's right to its left as seen from the front.
- v runs from top to bottom, as in an image.
- Maps are painted for light from the map's right.
- With `HeadPlanar` mapping, the head origin sits at (0.5, 0.5) and the map square is `faceSize` node-local units
  wide. Points outside the square read the edge texels.

## Threshold maps

- **Loaded**: the head binding's `faceShadowMap` path. `initAsync` loads it, so call `await graph.init()` after
  setting or changing the bindings. The threshold is read from the red channel as linear data. If a path is not
  loaded when the pass executes, it throws a message that names the path.
- **Provided**: `pass.setFaceShadowMapTexture(path, texture)` registers a texture made at run time under the binding's
  path. The pass does not take ownership of the texture.
- **Procedural** (heads without a path): `generateFaceShadowMap(resolution = 256, shape = kDefaultFaceShadowShape)`,
  exported for tests and tools.
  - The map is a sweep from the map's left edge to its right edge.
  - A bend term bows the boundary like a jaw line.
  - Three Gaussian features are painted on top: the nose casts its shadow onto the far cheek first, the eye socket on
    the lit side darkens at grazing light, and the lit cheek stays lit longest.
  - Every feature's slope along u is kept below the sweep's slope. Each row therefore increases strictly along u, so
    each row's shadow boundary is a single point that moves monotonically across the face as the light turns.
  - Values lie in [0.02, 0.98]. A frontal light leaves the face lit and light from behind shadows all of it at the
    default softness.

Heads with different maps are drawn in one full-screen dispatch per map. The dispatch of the procedural slot also
writes every pixel that is not a face pixel of another slot, so every pixel is written exactly once.

## Inputs and outputs

| Port | Kind | Meaning |
|---|---|---|
| `color` | input | Colour to shade |
| `style` | input | `CharacterStyleMask.style`: part in r (Face = 2), head index + 1 in b |
| `posW` | input | GBufferRaster world position; w = 0 without geometry |
| `texC` | optional input | GBufferRaster texture coordinates; required by `TextureCoordinates` |
| `dst` | output | Shadowed face pixels: `color.rgb * lerp(1, shadowColor, strength * coverage)`, alpha kept. Every other pixel, and every lit face pixel, is a bitwise copy of `color` |
| `faceShadow` | optional output | On face pixels: r = coverage (1 = shadow), g = map value, b = light threshold t, a = 1. Elsewhere 0. Independent of `strength` and `shadowColor` |

The graph script passes the same `bindings` to `CharacterStyleMask` and `FaceSdfShadow`.

## Parameters

| Property | Range | Default | Meaning |
|---|---|---|---|
| `bindings` | `CharacterStyleBindings` property form | none | Face materials (`part: "Face"`, `head`) and head bindings |
| `strength` | 0–1 | 1 | Tint weight; 0 is the identity |
| `shadowColor` | [r, g, b], each 0–1, linear | [0.75, 0.6, 0.6] | Multiplier of shadowed face pixels (a warm rose, as in most anime face shadows) |
| `softness` | 0–0.25 | 0.02 | Width of the anti-aliasing band in threshold units; 0 gives a hard step |
| `faceMapping` | `HeadPlanar`, `TextureCoordinates` | `HeadPlanar` | Map coordinates from posW projected on the head's side and up axes (works on any mesh), or from mesh UVs |
| `faceSize` | 0.001–100 node-local units | 0.25 | Edge of the head-planar map square (a head is about 0.22–0.25 m; VRM rigs are in metres) |
| `light` | `SceneKeyLight`, `Explicit` | `SceneKeyLight` | Scene key light: the first active directional or distant light, −dirW. Explicit: `lightDirection` |
| `lightDirection` | non-zero [x, y, z] | [0, 0, 1] | World direction towards the light, used with `Explicit` |
| `elevationFadeStart` | 0–90° | 60 | Elevation where t starts to fade towards 0; 90 turns the fade off |

Updates are validated as a whole. If any value is invalid, the update throws and the pass keeps its previous state.
Unknown names are rejected.

## Pose tracking and the first frame

- While the bindings have heads, the pass turns on the scene's pose tracking with
  `scene.setAnimationPoseTracking(true)`. It does this in `setScene`, `setProperties` and every `execute`. The pass
  never turns tracking off, because other consumers may rely on it.
- Turning tracking on resets the animation cache, so the next `Scene.animate` records a pose even while paused.
- Frame loops (Testbed, Mogwai-style runners) call `Scene.animate` before they execute the graph, so their first
  frame has a pose. `RenderGraph.execute` itself never animates.
- Fallback, deterministic: a head without an evaluated pose is left unshadowed for that frame. Its face pixels are
  copied and its mask is 0. This happens when tracking was just turned on and `animate` has not run since, or when
  the scene has no animation graph. `pass.unposedHeads` lists such heads.
- A scene with no animation graph also logs one warning.
- A head node outside an existing animation graph is a binding error and throws.
- If the scene has no key light under `SceneKeyLight`, faces are left unshadowed as well.
- `pass.headFrames` exposes, per head, the projection, threshold, mirroring and map slot of the last frame.

## Determinism and cost

- The output depends only on the inputs, the node poses, the light and the properties. There is no randomness and
  no history.
- The pass holds the procedural map (256², R32Float, 256 KiB), loaded or provided map textures, and a 48-byte record
  per head that is rewritten every frame.
- Fresh graphs repeat bit for bit.
- Cost per map in use: one full-screen dispatch. Each pixel loads the colour, style and position; face pixels add
  four map texels (manual bilinear, so the CPU mirror reproduces it). The CPU work per head is one 4 × 4 inverse.
  No timing was taken.

## Limits

- A head pose needs an animation graph. Scenes with no animation channels, such as a skinned VRM imported without a
  clip, have none, and their faces stay unshadowed with a warning.
- `HeadPlanar` projects along the head's forward axis. Face points seen at grazing angles, such as the sides of the
  head, read the map at their projected position, and points outside the map square read its edge.
- `TextureCoordinates` mirrors with u → 1 − u, so the face UV layout must be symmetric about u = 0.5.
- One shared `faceSize` for all heads. Loaded maps are sampled bilinearly without mipmaps.

## Tests

- CPU: `packages/render-passes/tests/face-sdf-shadow.test.ts`, 14 tests. They cover the map range and strict
  monotonicity, the lookup, coverage, threshold and mirroring, the elevation fade, the head-frame projection following
  a moved node, and property round-trip and atomic rejection.
- GPU: `tests/gpu/suites/face-sdf-shadow.gpu.test.ts`, 7 tests on an animated ellipsoid head.

Licence: original implementation under the project's licence; no Shadertoy or NC source adapted. References for ideas
only: the Guilty Gear Xrd GDC 2015 talk (background) and the publicly described face-shadow threshold-map technique.
The head binding structure follows three-vrm (MIT) through `CharacterStyleBindings`; no code was taken from it.
