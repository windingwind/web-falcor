# Light size: point/spot radius and sun angular diameter (A401)

glTF punctual lights are zero-size, and so are Blender's imported point and spot lights (`bpy.data.lights.new` defaults to radius 0; the
importer never sets `shadow_soft_size`). Blender's imported suns are the exception: their default angle is 0.526 deg. Light size is a
capability the scene or the graph sets, not an importer guess: radius and angle are **parameters, default 0** (glTF), and an oracle
graph that must match a Blender import sets the sun to 0.526 deg.

## One definition

`packages/falcor/src/Scene/LightSize.ts` is the only place that defines light size: `kDefaultLightRadius` (0), `kDefaultSunAngularDiameterDeg`
(0), `kCompatSunAngularDiameterDeg` (0.526), `kDistantDefaultAngularDiameterDeg` (0.53), `kMaxAngularDiameterDeg` (180),
`checkLightRadius`, `checkAngularDiameterDeg` (both throw `RangeError`), `angularDiameterDegToHalfAngleRad`,
`halfAngleRadToAngularDiameterDeg`. `SceneLight`, the importers, the pyscene bridge and any light-edit node import it.

* point/spot: `radius`, scene units (metres), finite and >= 0, default 0.
* sun: `angularDiameterDeg`, degrees, the FULL angle (Blender's sun angle), finite and in [0, 180), default 0 (Distant lights: 0.53).

## Properties

| Where | Property | Meaning | Default |
|---|---|---|---|
| `AnalyticLight` / `SceneLight` | `radius` | Point/spot light: radius of the emitting sphere, scene units | 0 (delta light) |
| `AnalyticLight` / `SceneLight` | `angularDiameterDeg` | Sun full angular diameter, degrees. Directional light: delta while 0 or unset | 0 (Directional), 0.53 (Distant) |
| pyscene `PointLight` / `DirectionalLight` / `DistantLight` | `radius`, `angularDiameterDeg` | same | |
| pyscene `DistantLight.angle` | half-angle in radians | Falcor's own name, a converting alias of `angularDiameterDeg` (no storage) | |
| glTF light `extras` | `radius`, `angularDiameterDeg` | the scene records its own size | absent = 0 |
| USD `DistantLight` / `SphereLight` | `inputs:angle` (degrees), `inputs:radius` | taken as `angularDiameterDeg` / the sphere light | |
| scene script, imported lights | `sceneBuilder.getLight(name).radius = r` (also `angularDiameterDeg`; `sceneBuilder.lights` for all) | applied after the import resolves | |

A glTF scene may record a size on the light itself, in the standard `extras` slot of the KHR_lights_punctual light:
`"extras": {"radius": 0.1}` (scene units) for point and spot lights, `"extras": {"angularDiameterDeg": 0.526}` for directional lights.
Absent means 0; the importer never guesses one. An out-of-range or non-finite value is a `RangeError`; the pyscene guard rejects unknown
light properties. Importers take the size when the source format carries it (USD, glTF extras); `KHR_lights_punctual` itself has none,
and pbrt and Mitsuba point lights are delta. There is no Blender importer.

An oracle graph that must match a Blender (COMPAT) import sets the sun angle explicitly:

```python
sceneBuilder.importScene("scene.gltf")
sceneBuilder.lights.angularDiameterDeg = 0.526   # Blender's default sun angle (kCompatSunAngularDiameterDeg)
```

## Packing

`LightData` keeps its 224 B stride (the native scene-stats oracle compares it). A light with a size is packed as the shape it is:

* **Point/spot with `radius` r > 0** is a `Sphere` area light of radius r at `posW`, with radiance `intensity / (pi r^2)` so the far-field
  intensity stays `intensity` (Cycles' sphere light: `invarea = 1 / (4 pi r^2)`, `eval_fac = invarea / pi`). The spot cone, penumbra,
  falloff model and `range` are kept and evaluated at the sphere centre (Cycles' `spot_attenuation`). `tangent.x == 0` marks the sphere
  as a sized point light (`isSizedPointLight`); an analytic `SphereLight` has tangent (1, 0, 0).
* **Directional with `angularDiameterDeg` > 0** is a `Distant` sun with `cosSubtendedAngle = cos(angularDiameterDeg / 2)`.
* A **Distant** light without `angularDiameterDeg` keeps its default 0.53 deg cone and its old behaviour (cascaded shadow map, one visibility ray in the
  deferred pass). A sun with an explicit size > 0 (Directional or Distant) is marked `tangent.x = 1` and is the only kind the deferred pass cone-samples
  (`isSoftSun`); the cascaded shadow map skips it.
* A size of 0 or unset packs the old light, bit for bit.

## Which passes see the size

| Pass | Behaviour |
|---|---|
| PathTracer, MinimalPathTracer, WhittedRayTracer | the sphere is sampled and intersected like any analytic area light (NEE + BSDF MIS; sun cone sampled); light selection power and bounds use the packed shape (`packedLightView`) |
| DeferredLighting | route B: ray-traced visibility over the light's shape, the same `areaGrid` x `areaGrid` stratified samples as area lights; `shadowMode = RayTraced`, and in `ShadowMap` mode the lights the cascaded shadow map does not cover (it covers only suns without a size, `isSoftSun`) |
| SkyVisibility (secondary light samples), LocalSpecular, StyleShade, GlassRefraction, ForwardAlphaBlend, fog, particles | a sized point light is its centre point (`evalLightApproximate`): the same far-field light as before, hard shadows |
| RTXDI | a sized point light is a finite emitter, which RTXDI does not sample (like a `SphereLight`) |
| Light cookies | applied to delta point/spot and directional lights; a sized spot ignores the cookie |

Route C (one hard ray plus occluder distance plus a screen-space filter) is not implemented; it would sit behind the same properties.
