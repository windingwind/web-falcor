# Animated glTF punctual lights

Stage and club scenes need lights that move and change: moving-head spots that sweep, wash lights that pulse or
change color. glTF expresses the motion as ordinary node animation of the node carrying a KHR_lights_punctual light,
and the photometric changes with KHR_animation_pointer channels that target the light definition.

**What already worked.** A light imported from glTF keeps its node (`nodeID`). `Scene.animate(t)` re-derives its
position and aim from the node's global matrix (glTF lights aim down local -Z), also after
`SceneBuilder.importScene`, which offsets the node indices of imported files.

**What this change adds.**

| Pointer | Effect |
|---|---|
| `/nodes/{n}/translation`, `rotation`, `scale`, `weights` | Same as the equivalent node/path channel |
| `/extensions/KHR_lights_punctual/lights/{i}/color` | RGB color (multiplied by intensity, as for static lights) |
| `/extensions/KHR_lights_punctual/lights/{i}/intensity` | Scalar intensity |
| `/extensions/KHR_lights_punctual/lights/{i}/spot/innerConeAngle`, `outerConeAngle` | Spot cone: opening = outer, penumbra = outer − inner |
| anything else (materials, cameras, `range`, ...) | Skipped with one warning per pointer; the rest of the file imports |

Tracks use the glTF sampler modes LINEAR, STEP and CUBICSPLINE through the same keyframe sampler as morph weights,
hold their end keys outside their range, and are sampled at the scene's looped animation time. Their key range is
folded into the scene's animation start and duration, so a file whose only animation is a light pulse still animates.
Several nodes referencing one light definition share its tracks. Negative samples (cubic overshoot) are clamped to
zero light.

```ts
const scene = await GltfImporter.importFromUrl(device, "/stage/rig.glb");
scene.animate(timeSeconds); // moves, aims and recolors the rig's lights
const spot = scene.getLight(0); // live values: posW, dirW, intensity, openingAngle
```

**Opting out.** `SceneLight.animated = false` (Animatable::setIsAnimated) keeps a light at its load-time pose and
authored photometry; both the node transform and the property tracks are skipped. Drivers that keep legacy FBX scenes
static can do this per light instead of for every light.

**Data.** `AnalyticLight.propertyAnimation` holds the authored color, intensity and spot cone plus the tracks
(`LightPropertyAnimation` in Scene/Animation/LightAnimation.ts). No GPU resources are added; light data is re-uploaded
through the existing `updateLights()` path when a frame changes it.

**Determinism.** Light state is a pure function of the animation time: rendering t, then another time, then t again,
and a fresh import posed at t, give bitwise identical frames (GPU test).

Original implementation under the project's licence; follows the Khronos KHR_animation_pointer and KHR_lights_punctual
specifications; no third-party source adapted.
