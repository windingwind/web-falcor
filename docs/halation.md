# Film halation

FilmHalation consumes linear HDR src and an optional red-channel extraction mask. Live strength [0,1], threshold/knee, radiusPixels [0.5,16] and tint energy fractions. It redistributes warm highlight energy with two spatial scales; alpha is retained. Three graph-owned RGBA32Float scratch textures cost 48 bytes/pixel, no history.

Original implementation under the project licence. No Shadertoy/NC code or
protected test material was used. GPU behavior tests are under tests/gpu/suites.
This is a local candidate; no push or PR is authorised.
