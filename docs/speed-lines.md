# Motion speed lines

MotionSpeedLines consumes src and optional UV motion vectors. Supply frameIndex/eventFrame/durationFrames, seed, Radial or Directional mode, center, widthPixels, lineCount and color. The centre is protected by innerRadius. Motion vectors steer directional lines; radial mode is artist-controlled. No hidden clock/history; live setProperties supports capture replay.

Original implementation under the project licence. No Shadertoy/NC code or
protected test material was used. GPU behavior tests are under tests/gpu/suites.
This is a local candidate; no push or PR is authorised.
