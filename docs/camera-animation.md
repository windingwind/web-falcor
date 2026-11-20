# Authored camera animation

`CameraAnimation` samples optional position, target, up, vertical-FOV, focal-length,
focus-distance and aperture tracks. It uses the immutable curves described in
`docs/shot-timeline.md`. FOV is vertical **radians**, focal length is millimeters,
and focus distance/aperture radius use the scene's world units. Author either FOV
or focal length. Cubic curves may overshoot; every sampled pose/lens is validated
before any camera property is changed.

```ts
const animation = new CameraAnimation({
    position: new Vector3Curve([
        { time: 0, value: new float3(0, 1.5, 5) },
        { time: 2, value: new float3(0, 1.5, 2.5) },
    ]),
    verticalFovRadians: new ScalarCurve([
        { time: 0, value: 0.8 }, { time: 2, value: 1.2 },
    ]),
});
const binding = bindCameraAnimation(scene, animation);
// The regular scene update loop now applies the tracks before animate/render.
// Release before editing the camera ownership, callback or interactive controls.
binding.dispose();
```

Binding chains the existing update callback, temporarily disables imported camera
animation and interactive controls, and restores their flags on disposal. Scene
and character animations stay enabled. Switching the active camera releases the
binding. Use one owner per camera; release before installing another owner.

Capture tools with their own frame loop can instead call
`animation.apply(scene.camera, frame.presentationTime)` after posing the scene and
before rendering; disable imported camera animation explicitly in that case.
The controller does not call `Camera.beginFrame` or reset history on each sample.
Signal cuts with `Camera.resetHistory` and the graph's history reset as usual.
Continuous FOV changes then produce previous-projection motion vectors normally.

An omitted channel preserves the camera's current value. For order-independent
capture author every externally changing channel, or restore the same baseline
camera before each shot. This hook provides generic tracks, not a dolly-zoom or
rack-focus effect implementation. Original code under the project licence.
