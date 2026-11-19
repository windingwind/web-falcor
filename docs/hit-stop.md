# Hit-stop timeline

HitStopTimeline extends ShotTimeline for a bounded shot with disjoint frame/holdFrames events. The impact source pose repeats for holdFrames extra presentation frames, then resumes without skipping source time. Use sourceTime for characters, presentationTime for camera/flash/lines, and sourceDeltaTime to decide solver advance. Seek/cut replay remains caller-owned.

Original implementation under the project licence. No Shadertoy/NC code or
protected test material was used. GPU behavior tests are under tests/gpu/suites.
This is a local candidate; no push or PR is authorised.
