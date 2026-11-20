# World heat haze

`WorldHeatHaze` adds heat shimmer that belongs to a place in the world: the air above a sunlit road, a runway, a hot
plate or an exhaust. Hot air fills an axis-aligned box or ellipsoid. Per pixel, the camera ray is clipped to that
region and to the visible surface (`posW`). The gradient of the region's refractive index is integrated along the
clipped ray, and the colour is read where the deflected ray lands. Unlike a full-screen UV jitter, the haze stays put
when the camera moves and shows parallax. It is weaker where a ray crosses less hot air, and it is hidden behind
anything in front of the region. Place the pass after lighting and before tone mapping.

| Input / output | Format | Meaning |
|---|---|---|
| `color` | RGBA, linear | Lit scene colour |
| `posW` | RGBA32Float | Scene world position from GBufferRaster; `w = 0` where there is no geometry |
| `dst` | RGBA32Float | Colour seen through the haze; alpha = `color` alpha |
| `offset` (optional) | RG32Float | Screen shift in pixels (x right, y down); 0 where no visible ray crosses the region |
| `deflection` (optional) | RGBA32Float | World-space ray deflection θ in radians (xyz); length of the visible ray inside the region (w) |

| Property | Range / default | Meaning |
|---|---|---|
| shape | Box, Ellipsoid / Box | Region shape, axis-aligned in world space |
| center | 3 × ±1e4 / [0, 0.5, 0] | Region centre |
| halfExtent | 3 × 0.001–1e4 / [1, 0.5, 1] | Region half sizes along x, y, z; the bottom (min y) is the hot surface |
| edgeSoftness | 0.001–1 / 0.2 | Share of the normalised radius over which the haze fades in from the boundary |
| verticalFade | 0–1 / 0.75 | Haze lost from the bottom to the top of the region (0 = uniform) |
| strength | 0–0.05 / 2e-3 | Refractive-index contrast of the noise; 0 = identity |
| frequency | 0–64 / 4 | Noise cells per world unit of the coarsest octave |
| octaves | 1–4 / 2 | Fractal octaves (each twice as fine, half as strong) |
| flowVelocity | 3 × ±100 / [0, 0.8, 0] | Drift of the noise in world units per second (rising air) |
| time | ±1e6 s / 0 | Explicit time; set it per frame for clips (`setTime(seconds)` does the same) |
| seed | uint32 / 0 | H09 seed of the noise lattice |
| stepCount | 1–128 / 16 | Midpoint-rule samples along the visible ray inside the region |
| maxOffset | 0–64 px / 16 | Largest screen shift; also bounds how far a refracted lookup reaches |
| shimmerBlur | 0–16 px / 0 | Blur radius for a ray that crosses the region's largest diameter in fully hot air (0 = off) |

The noise must stay within 2^16 cells of the finest octave: frequency × 2^(octaves − 1) × (farthest region coordinate +
1.5 × |flowVelocity| × |time| for the fastest octave) ≤ 65536. An update that leaves this domain is rejected. With the
defaults, `time` can run to about 6800 s; restart `time` per shot for longer runs.

```ts
const haze = new WorldHeatHaze(device, new Properties({ center: [0, 0.6, -4], halfExtent: [6, 0.6, 3], seed: 7 }));
graph.addPass(haze, "Haze");
graph.addEdge("Lighting.color", "Haze.color");
graph.addEdge("GBuffer.posW", "Haze.posW");
graph.addEdge("Haze.dst", "ToneMapper.src");
// Per frame of a clip, e.g. from a ShotTimeline frame:
haze.setTime(frame.presentationTime);
```

**Field.** Inside the region the refractive index is n(x) = 1 + strength · envelope(x) · N(x, t). N is seeded value
noise, a fractal sum over octaves k of 0.5^k · v_k((x − c_k t) · f · 2^k). Octave k has its own H09 lattice (stream k) and
rises at c_k = flowVelocity · (1 + k/2). The different speeds keep the pattern from sliding rigidly, as small eddies of
a plume churn faster than large ones. Lattice values are `seededUniform(seed, x, seededHash(y, z, k))` with cubic
(smoothstep) interpolation; the kernel uses the analytic gradient. The envelope is 1 in the core and ramps smoothly to
0 over `edgeSoftness` of the normalised radius (box: max |q_i|, ellipsoid: |q|). It loses `verticalFade` of its value
from the bottom to the top of the region. The envelope scales the noise gradient but contributes no gradient of its
own, so the region boundary does not act as a lens.

**Refraction.** The pixel-centre ray (Falcor's U/V/W basis, GBufferRaster's centre sample) is clipped to the region and
ends at the visible surface: haze behind an occluder is not integrated. The midpoint rule over that interval sums
θ = Σ (∇n − (∇n · d) d) Δs, the paraxial change of the ray direction. θ is projected onto the screen axes and scaled
by the focal length in pixels (H / 2 · |W| / |V|), then clamped to `maxOffset`. The colour is read bilinearly at the
shifted position, clamped to the frame. The model treats the background as distant: the shift of a nearby background
is overestimated by L / (L − s). This keeps the shift a function of the world-space ray segment alone, so the
deflection of a world ray does not change when the camera moves along it.

**Occluders.** A bilinear tap whose texels show something nearer than the pixel's entry into the region is dropped,
because light refracted in the haze cannot come from in front of it. If the centre tap is dropped, the pixel keeps its
own colour. Pixels whose visible ray misses the region, all pixels when `strength` is 0, and all pixels without a scene
camera copy `color` bit for bit. With `shimmerBlur`, four more taps at the blur radius along the screen axes average
with the centre. The radius scales with the envelope-weighted hot length of the ray over the region's largest diameter.

**Determinism.** The pass keeps no state: every output is a pure function of the inputs, the camera, `time`, `seed` and
the other properties. Cold and consecutive renders are bit-identical, and a camera cut needs no reset. No wall clock
is read.

**Cost.** One compute dispatch. A pixel whose ray crosses the region costs `stepCount` × `octaves` × 8 lattice hashes
plus up to 5 × 4 texture reads; other pixels cost one copy. At the defaults (16 steps, 2 octaves) that is 256 hashes per
hazy pixel. The pass allocates no textures.

**Limits.**
- The region is axis-aligned and "up" is +y: the vertical fade runs along world y.
- The paraxial, distant-background model is an approximation. Rays are not bent through the scene, so the haze cannot
  form a mirage of the sky on a road.
- A shift can only read what is on screen: it is clamped at the frame edge, and it cannot reveal surfaces hidden behind
  an occluder.
- `posW` from a single-sample G-buffer gives one visible distance per pixel. Edges of thin occluders follow its
  aliasing.
- Physically, air 50 K above a 288 K ambient changes n by about 4e-5. The default contrast is about 50 times that, so a
  few metres of haze reads like the long sight lines of real heat shimmer.

Original implementation under the project's licence; no Shadertoy or NC source adapted. The noise is the H09 seeded
utility (PCG hash after Jarzynski and Olano, "Hash Functions for GPU Rendering", JCGT 2020). The refraction is the
paraxial ray equation, dθ/ds = ∇⊥n (Born and Wolf, *Principles of Optics*, ch. 3).
