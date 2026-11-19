# Film light leak

FilmLightLeak consumes linear HDR src. Supply explicit time/startTime/duration, uint32 seed, named edge, radius and HDR color/intensity through setProperties. Outside the envelope or at zero intensity the source is copied exactly. Source coordinates and alpha are unchanged; no history or scene illumination.

Original implementation under the project licence. No Shadertoy/NC code or
protected test material was used. GPU behavior tests are under tests/gpu/suites.
This is a local candidate; no push or PR is authorised.
