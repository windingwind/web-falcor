# Subsurface scattering

`SubsurfaceScattering` spreads the diffuse light of skin, wax and other translucent materials under their surface,
in screen space. Light that enters such a material leaves it some distance away. This softens lighting detail, reddens
shadow terminators on skin and keeps faces from looking like painted plaster. The spread follows the Burley normalized
diffusion profile (Christensen and Burley 2015). It is applied as a separable blur, a horizontal then a vertical pass,
as in Jimenez et al.'s Separable Subsurface Scattering (2015). Materials are selected by name with the selector rules
of `CharacterStyleBindings`, so a character's skin materials are chosen without a painted mask. Place the pass after
lighting and before tone mapping.

| Input / output | Format | Meaning |
|---|---|---|
| `color` | RGBA, linear HDR | Lit colour; the result is composited onto it |
| `diffuse` (optional) | RGBA, linear HDR | Diffuse part of `color`, e.g. `DeferredLighting.diffuse`. Without it, all of `color` scatters |
| `albedo` (optional) | RGBA | Diffuse albedo, e.g. `GBufferRaster.diffuseOpacity`. Demodulates the light before the blur |
| `posW` | RGBA32Float | World position from GBufferRaster; `w = 0` where there is no geometry |
| `vbuffer` | GBufferRaster / VBufferRaster | Selects the material of each pixel |
| `dst` | RGBA32Float | `color + strength · (scattered diffuse − diffuse)`; alpha = `color` alpha |

| Property | Range / default | Meaning |
|---|---|---|
| profiles | list / none | Profile bindings (below). Without any, the pass is the identity |
| strength | 0–1 / 1 | Multiplies every profile's strength; 0 is the identity |
| sampleCount | odd, 3–63 / 25 | Taps per blur axis (2 × sampleCount per scattering pixel) |

A profile binding is `{ material, match, scatterDistance, strength }`:

| Field | Range / default | Meaning |
|---|---|---|
| material | index or name / required | Material selector |
| match | `Index`, `Name`, `NameContains` / `Index` for numbers, `Name` for strings | As in `CharacterStyleBindings`; `NameContains` ignores case |
| scatterDistance | 3 × [0, 1] scene units / [0.01, 0.0037, 0.0019] | Burley scatter distance d per channel (red, green, blue) |
| strength | 0–1 / 1 | Blend between unscattered (0) and fully scattered (1) diffuse light |

Later bindings override earlier ones, so a broad `NameContains` binding can be refined by an exact name. Materials no
binding selects do not scatter. A selector that matches no material throws when the pass executes, so a misspelt name
fails loudly.

The default scatter distance targets metre-scaled characters seen from a few metres. Its channel ratios come from
measured skin: Jensen et al. (SIGGRAPH 2001) give skin1 σs' = (0.74, 0.88, 1.01) /mm and σa = (0.032, 0.17, 0.48) /mm.
Their diffuse mean free paths, 1 / √(3 σa (σa + σs')), are (3.67, 1.37, 0.68) mm, so red : green : blue = 1 : 0.37 : 0.19.
The magnitude is art-directed. The physically matching Burley d in red is about 1 mm (the diffuse mean free path over
Christensen and Burley's scaling of about 3.5), which moves light by well under a pixel at gallery distances. 1 cm in
red (a 16 cm kernel reach, about one head) makes the softened terminator read there. The pass conserves energy, so a
larger distance blurs but never brightens; use a smaller one for face close-ups.

```ts
const sss = new SubsurfaceScattering(device, new Properties({
    profiles: [
        { material: "skin", match: "NameContains", scatterDistance: [0.01, 0.0037, 0.0019] },
        { material: "Candle_Wax", scatterDistance: [0.02, 0.015, 0.008], strength: 0.8 },
    ],
}));
graph.addPass(sss, "SSS");
graph.addEdge("Lighting.color", "SSS.color");
graph.addEdge("Lighting.diffuse", "SSS.diffuse");
graph.addEdge("GBuffer.diffuseOpacity", "SSS.albedo");
graph.addEdge("GBuffer.posW", "SSS.posW");
graph.addEdge("GBuffer.vbuffer", "SSS.vbuffer");
graph.addEdge("SSS.dst", "ToneMapper.src");
```

For the animated crowd scenes the character skin materials are bound by name fragment (`"skin"`, `"face"`, `"body"`
with `NameContains`). An exact name binding after them excludes or retunes a single material (for example
`strength: 0` on eyes or teeth whose names contain "face").

**Profile.** `R(r) = (e^(−r/d) + e^(−r/(3d))) / (8π d r)` integrates to 1 over the plane for every d. The 1D kernel is
its marginal (the integral across the blur axis), `M(x) = (K0(|x|/d) + K0(|x|/(3d))) / (4π d)`. The separable product
`M(x) · M(y)` then keeps the profile's energy and its variance along each axis. A 2D radial profile is not separable,
so the separable result is squarer than the true disc; this is the approximation of Jimenez et al.

**Kernel.** There are `sampleCount` taps at world offsets `16 · d_max · t² · sign(t)` for t evenly spaced in [−1, 1].
They are spaced quadratically, so they crowd near the peak, and the three channels share them. A tap weighs the
energy of M over its cell, half-way to the neighbouring taps. The outer cells extend to infinity, so each channel
sums to 1 and the 0.11 % tail beyond 16 d is not lost. A channel with d = 0 keeps all its weight on the centre tap.
The kernel is built on the CPU when the profiles or `sampleCount` change.

**Screen scale.** A world offset x becomes `x · H / (2 tan(fovY / 2) · z)` pixels at the centre pixel's view depth z.
The surface orientation is not used. Taps snap to the nearest pixel (`floor(offset + 0.5)`). When the reach would exceed
128 pixels (extreme close-ups), the kernel is shrunk to 128 pixels instead of spreading its taps further.

**Rejection.** Each step computes `centre + Σ w_i · a_i · (sample_i − centre)`. A tap adds nothing when its pixel lies
outside the frame or does not scatter (another material, background, strength 0). Its acceptance a falls linearly
from 1 at equal depth to 0 at a depth difference equal to the kernel reach (16 · d_max): light under the skin cannot
cross a gap deeper than the profile reaches. Skin over a far surface, or a hand in front of a face, therefore does not
bleed. Different scattering materials at similar depth do exchange light, as skin materials split along a seam
should. Because rejected and equal taps add exactly 0, the weights never need renormalising.

**Demodulation.** With `albedo` connected, the blur spreads `diffuse / albedo` and multiplies the receiving pixel's
albedo back: Jimenez et al.'s post-scatter texturing. Pores and freckles stay sharp while the lighting softens. Without
it, the texture is blurred along with the light.

Demodulation is per channel and only where the albedo is at least 0.01 (linear; 8-bit sRGB 25, below the darkest
channel of real skin and wax textures). A channel below that floor, or not a number, is scattered as plain diffuse
light, exactly as without the `albedo` input. Dividing by a (near-)zero albedo would amplify the light without bound,
and remodulating would remove it again. This happens when the G-buffer reports a zero diffuse albedo while the
lighting's `diffuse` still carries light: DeferredLighting's `Material` model puts the whole analytic BSDF term into
`diffuse`. A tap is accepted per channel only when it carries the same unit as the centre (both demodulated or both
not), so black texels neither darken their neighbours' irradiance nor receive irradiance they would remodulate to
nothing.

**Exactness.** Pixels that do not scatter are copied from `color` bit for bit. Strength 0 (global or per profile) and an
empty profile list are the identity. A constant scattering region is unchanged bit for bit, frame edges included,
with or without a `diffuse` input. With `albedo` connected it is unchanged up to one rounding of `(d / a) · a`. Channels below the albedo floor give the
same bits as without the `albedo` input.
Specular and emission in `color` pass through untouched when `diffuse` is connected.

**Cost.** There are three compute dispatches. The setup decodes the V-buffer and reads two small tables per pixel. Each
blur step reads 2 · sampleCount texels per scattering pixel (surface and light), and a copy elsewhere. At the default
25 taps that is 100 texel reads per scattering pixel, independent of the reach. Estimated from that read count (not
measured): around 1 ms for a frame where a quarter of 1920 × 1080 is skin on a desktop GPU of the RTX 4080 class.
Memory: an RG32Float surface texture and two RGBA32Float light textures, 40 bytes per pixel (≈ 83 MB at 1920 × 1080),
reallocated on resize and freed by `dispose(context)`. The kernel tables hold 16 bytes per tap per profile.

**Determinism.** The pass keeps no history: the output depends only on the inputs, the camera and the properties of the
frame. It uses no random numbers and no atomics, and the loop order is fixed. Cold, consecutive and fresh-graph renders
are bit-identical. Invalid or unknown properties throw and leave the previous state unchanged.

**Limits.** This is diffuse reflectance only: no transmission through thin parts (ears against a back light), because
the pass sees only the front surface. The kernel is not foreshortened on surfaces seen at grazing angles (normals are
not used). Depth rejection is linear in view depth, so a steep surface accepts less of its own kernel. Shading outside
the frame or behind occluders is missing from the blur, as in every screen-space method. Selection is by material,
not by texture region: a material that mixes skin and cloth in one texture scatters everywhere.

Original implementation under the project's licence; no Shadertoy or NC source adapted. Formulas from P. H.
Christensen and B. Burley, "Approximate Reflectance Profiles for Efficient Subsurface Scattering" (Pixar technical
memo, 2015), and the separable structure, quadratic tap spacing, depth fade and post-scatter texturing from J. Jimenez
et al., "Separable Subsurface Scattering" (Computer Graphics Forum, 2015). No code was taken from either.
