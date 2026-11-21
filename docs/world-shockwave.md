# World shockwave

`WorldShockwave` adds an expanding spherical shell in world space that bends, dims and lights what is seen through
it: the blast front of an explosion, a landing impact or a sonic boom. The shell grows from a centre at a start time
with a constant speed and fades out as it reaches `maxRadius`. Its radius at the explicit `time` is
speed × (time − startTime), so a `ShotTimeline` frame drives it. Particles or lights synced to the same event can read
the same radius and fade from `shockwaveState` (ShockwaveShell.ts). Per pixel, the camera ray's crossings of the shell
are clipped to the visible surface (`posW`), and the gradient of the shell's refractive index is integrated along them.
The colour is read through the distortion composite shared with `WorldHeatHaze` (WorldDistortion.slang). Anything in
front of the shell hides it. Place the pass after lighting and before tone mapping. It depends on V01 `WorldHeatHaze`
for the shared composite.

| Input / output | Format | Meaning |
|---|---|---|
| `color` | RGBA, linear | Lit scene colour |
| `posW` | RGBA32Float | Scene world position from GBufferRaster; `w = 0` where there is no geometry |
| `dst` | RGBA32Float | Colour seen through the shell; alpha = `color` alpha |
| `offset` (optional) | RG32Float | Screen shift in pixels (x right, y down); 0 where no visible ray crosses the shell |
| `deflection` (optional) | RGBA32Float | World-space ray deflection θ in radians (xyz); length of the visible ray inside the shell (w) |

| Property | Range / default | Meaning |
|---|---|---|
| center | 3 × ±1e4 / [0, 0, 0] | Centre of the event |
| startTime | ±1e6 s / 0 | Time at which the shell starts as a point |
| speed | 0.001–1e4 units/s / 2 | Growth rate of the radius |
| thickness | 0.001–1e4 / 0.4 | Width of the shell |
| maxRadius | 0.001–1e4 / 6 | Radius at which the shell has faded out and disappears |
| strength | ±0.05 / 5e-3 | Peak refractive-index contrast; the sign selects compression or rarefaction |
| falloff | 0–8 / 1 | Fade exponent: fade = (1 − radius / maxRadius)^falloff (0 = no fade until maxRadius) |
| ringColour | 3 × 0–65504 / [0, 0, 0] | Glow radiance added by a radial crossing at full fade |
| attenuation | 0–16 / 0 | Optical depth of a radial crossing at full fade (dust in the shock front) |
| time | ±1e6 s / 0 | Explicit time; set it per frame for clips (`setTime(seconds)` does the same) |
| stepCount | 1–128 / 16 | Midpoint-rule samples per visible crossing |
| maxOffset | 0–64 px / 16 | Largest screen shift; also bounds how far a refracted lookup reaches |
| shimmerBlur | 0–16 px / 0 | Blur radius for a ray that crosses the shell radially (0 = off) |

```ts
const timeline = new ShotTimeline({ frameRate: 24, seed: 3 });
const blast = new WorldShockwave(device, new Properties({
    center: [0, 0.5, -6],
    startTime: timeline.sample(36).presentationTime,
    speed: 12,
    maxRadius: 18,
    ringColour: [2, 1.2, 0.5],
}));
graph.addPass(blast, "Shockwave");
graph.addEdge("Lighting.color", "Shockwave.color");
graph.addEdge("GBuffer.posW", "Shockwave.posW");
graph.addEdge("Shockwave.dst", "ToneMapper.src");
// Per frame: the pass and anything synced to the same event read the same shell.
const frame = timeline.sample(frameIndex);
blast.setTime(frame.presentationTime);
const { radius, fade } = shockwaveState(blast.settings);
```

**Shell.** At the frame's time the radius is R = speed × (time − startTime), and the fade is
(1 − R / maxRadius)^falloff. The shell exists for 0 ≤ R < maxRadius. Across it the refractive index follows a smooth
compact bump, n(x) = 1 + strength · fade · p(u), with u = (r − R) / (thickness / 2) and p(u) = (1 − u²)² for |u| < 1.
Here r is the distance from the centre. The gradient strength · fade · p′(u) / (thickness / 2) points along the
radius, so a grazing ray is bent the most: the ring of strongest distortion sits at the shell's silhouette. The host
evaluates R and the fade (`shockwaveState`) and binds them, so the kernel sees one frozen shell.

**Refraction.** A pixel-centre ray crosses the shell once if it misses the inner sphere (radius R − thickness/2), and
twice otherwise: a front and a back crossing. Each crossing is clipped to the visible surface, so the back half of the
shell behind a wall is not integrated. Each visible crossing is sampled at `stepCount` midpoints. The deflection
θ = Σ (∇n − (∇n · d) d) Δs goes through WorldHeatHaze's composite: it is projected onto the screen axes and scaled by
the focal length in pixels, clamped to `maxOffset`, and the colour is read bilinearly at the shift. Taps that show
something in front of the shell are dropped, and a dropped centre tap keeps the pixel's own colour. The distant-
background approximation of that composite applies (docs/world-heat-haze.md).

**Glow and dimming.** The density path P = ∫ p ds / (16/15 · thickness/2) is 1 for each radial crossing and larger
along grazing rays, which gives limb brightening. The output is `seen · exp(−attenuation · fade · P) + ringColour · fade · P`.

**Identity.** Pixels whose visible ray misses the shell copy `color` bit for bit. So does every pixel before
`startTime`, from the moment R reaches `maxRadius`, when strength, ringColour and attenuation are all 0, and without a
scene camera.

**Determinism.** The pass keeps no state: every output is a pure function of the inputs, the camera and the properties
(time included). Cold and consecutive renders are bit-identical, frames can be rendered in any order, and a camera
cut needs no reset. No wall clock is read.

**Cost.** One compute dispatch. A pixel whose ray crosses the shell costs up to 2 × `stepCount` samples (one square
root and a few multiplies each) plus up to 5 × 4 texture reads; other pixels cost one copy. The pass allocates no
textures.

**Limits.**
- One shell per pass: chain passes for several events (each pass reads the previous `dst`).
- The shell is a sphere and does not react to geometry: it passes through walls and is not reflected by the ground.
- Rays are not bent through the scene (paraxial, distant-background model); shifts can only read what is on screen.
- With `stepCount` below about 8, a long grazing crossing undersamples the bump and the ring can look banded.

Original implementation under the project's licence; no Shadertoy or NC source adapted. The catalogue lists
JujuAdams/Shockwave (MIT) as a 2D reference; it was not consulted and none of its code is used. The refraction is the paraxial ray
equation dθ/ds = ∇⊥n (Born and Wolf, *Principles of Optics*, ch. 3).
