# Dolly zoom

Authored position/target curves plus a reference focal length. DollyZoom.sample/apply preserves focalLength/targetDistance. Invalid pose or lens range rejects before mutation. Subject plane must face the camera; it does not compensate deformation. Camera frame/history ownership stays with the normal render loop.

Original implementation under the project licence. No Shadertoy/NC code or
protected test material was used. GPU behavior tests are under tests/gpu/suites.
This is a local candidate; no push or PR is authorised.
