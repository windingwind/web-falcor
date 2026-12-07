# Light size: point/spot radius and sun angle (A401)

glTF punctual lights are zero-size, and so are Blender's imported point and spot lights (`bpy.data.lights.new` defaults to radius 0; the
importer never sets `shadow_soft_size`). Blender's imported suns are the exception: their default angle is 0.526 deg. Light size is a
capability the scene or the graph sets, not an importer guess: radius and angle are **parameters, default 0** (glTF), and an oracle
graph that must match a Blender import sets the sun to 0.526 deg.

## Properties

| Where | Property | Meaning | Default |
|---|---|---|---|
| `AnalyticLight` / `SceneLight` | `radius` | Point/spot light: radius of the emitting sphere, scene units | 0 (delta light) |
| `AnalyticLight` / `SceneLight` | `angle` | Sun half-angle, radians. Directional light: delta while 0 or unset | 0 (Directional), the sun 0.265 deg (Distant) |
| `SceneLight` | `angularDiameter` | Full angular diameter, radians = `2 * angle`; Blender's sun `angle` | |
| pyscene `PointLight` / `DirectionalLight` / `DistantLight` | `radius`, `angle`, `angularDiameter` | same | |
| glTF light `extras` | `radius`, `angularDiameter` | the scene records its own size | absent = 0 |
| scene script, imported lights | `sceneBuilder.getLight(name).radius = r` (also `angle`, `angularDiameter`; `sceneBuilder.lights` for all) | applied after the import resolves | |

A glTF scene may record a size on the light itself, in the standard `extras` slot of the KHR_lights_punctual light:
`"extras": {"radius": 0.1}` (scene units) for point and spot lights, `"extras": {"angularDiameter": 0.00918}` (radians, Blender's
sun angle) for directional lights. Absent means 0; the importer never guesses one. A negative or non-finite value is an error.

Values must be finite and >= 0: a negative, NaN or infinite radius or angle throws `RangeError`; the pyscene guard rejects unknown
light properties. Importers take the radius when the source format carries it: USD `SphereLight` radius and `DistantLight` angle (already
mapped), nothing for glTF (`KHR_lights_punctual` has no size), pbrt and Mitsuba point lights (delta). There is no Blender importer.

An oracle graph that must match a Blender (COMPAT) import sets the sun angle explicitly:

```python
sceneBuilder.importScene("scene.gltf")
sceneBuilder.lights.angularDiameter = 0.00918   # Blender's default sun angle, 0.526 deg
```

## Packing

`LightData` keeps its 224 B stride (the native scene-stats oracle compares it). A light with a size is packed as the shape it is:

* **Point/spot with `radius` r > 0** is a `Sphere` area light of radius r at `posW`, with radiance `intensity / (pi r^2)` so the far-field
  intensity stays `intensity` (Cycles' sphere light: `invarea = 1 / (4 pi r^2)`, `eval_fac = invarea / pi`). The spot cone, penumbra,
  falloff model and `range` are kept and evaluated at the sphere centre (Cycles' `spot_attenuation`). `tangent.x == 0` marks the sphere
  as a sized point light (`isSizedPointLight`); an analytic `SphereLight` has tangent (1, 0, 0).
* **Directional with `angle` > 0** is a `Distant` sun with `cosSubtendedAngle = cos(angle)`.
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
