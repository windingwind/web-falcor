# Lighting a scene to match a reference

Start with `list_lights()` and the rendered view. Identify which existing light supplies the key, where its shadow falls, and how bright its surroundings are. Keep the camera fixed while you adjust the light.

1. Use `enable_light(light_id, false)` to compare the scene with one lamp switched off. Enable it again if its effect belongs in the reference.
2. Move a lamp with `set_light` and its world-space `position`. Aim a spot with `direction` and choose half-angles for the fully lit centre and feathered edge. Point and spot intensities use candela.
3. For light from a window or softbox, add one `rectangle` using the full width and height, the direction it shines and the up vector of its face. Its intensity is luminance in candela per square metre. Choose `RayTraced` in `DeferredLighting` to capture a partially blocked light source.
4. To change ambient fill, set `env:world` intensity. Rotate it to move the direction of an environment texture, or set `hdri` to one of the preset CC0 HDRIs to replace the environment. Adjust `ToneMapper.exposureCompensation` after light placement.
5. A `PhysicalSky` pass with `sunSource: "sceneSun"` draws its sun where the scene's sun light is, so the sky agrees with the shadows. The default `"fixed"` keeps `sunDir`.

New lighting edits belong in `ir.lighting`. The renderer starts from the imported lights and applies the edits in order. This lets a lamp, its shadows and the volume lighting use the same scene light. A scene can keep a different light at each ID, even if the displayed names are the same.

The frozen lightning graphs keep their existing render path. For new photo tasks, use the scene light tool for steady lights and reserve the lightning pass for lightning effects.

[Scene lighting fields and replay contract](stack5-lighting-protocol.md)
