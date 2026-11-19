# Dolly zoom

Authored position/target curves plus a reference focal length. DollyZoom.sample/apply preserves focalLength/targetDistance. Invalid pose or lens range rejects before mutation. Subject plane must face the camera; it does not compensate deformation. Camera frame/history ownership stays with the normal render loop.

Original implementation under the project licence. No Shadertoy/NC code or
protected test material was used. GPU behavior tests are under tests/gpu/suites.
This is a local candidate; no push or PR is authorised.

DollyZoom is a CameraAnimation subtype: use bindCameraAnimation(scene, zoom)
for the regular scene loop, or zoom.apply(camera, presentationTime) in a capture
driver. The shared binding owns input/imported camera animation and releases it
on dispose. Do not reset camera history on continuous dolly frames.
