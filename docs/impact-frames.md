# Impact frames

ImpactFrames consumes src and optional GBuffer posW for silhouette modes. Explicit frameIndex/eventFrame/durationFrames select WhiteFlash, BlackOnWhite, WhiteOnBlack or Invert. Intensity [0,1]; alpha retained. Outside the event and at zero intensity the pass is an exact source copy. Live updates are validated before mutation.

Original implementation under the project licence. No Shadertoy/NC code or
protected test material was used. GPU behavior tests are under tests/gpu/suites.
This is a local candidate; no push or PR is authorised.

An optional red-channel mask in [0,1] overrides posW coverage, allowing a
character-only matte or anti-aliased graphic silhouette. A subset-only posW
render also works when the scene contains a floor and backdrop.
