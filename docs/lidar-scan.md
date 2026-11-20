# LiDAR scan

`LidarScan` models one sweep of a spinning LiDAR: every beam is a closest-hit ray cast through the scene, and the sweep
is written as a range image, an intensity image and a point buffer — the outputs a perception stack consumes, rendered
from the same scene as the camera. The rays go through the scene's software BVH with `SceneRayQuery`, the traversal
that DeferredLighting's ray-traced shadows and RainLayer's sky occlusion use; there is no screen-space or depth-buffer
approximation, so geometry outside the camera view and behind the sensor is measured.

| Output | Format / size | Meaning |
|---|---|---|
| `range` | R32Float, `columns` × `channels` | Measured range along the beam, world units; **0 = no return** |
| `intensity` | R32Float, `columns` × `channels` | Return intensity (see below); 0 = no return |
| `points` | raw buffer, `channels · columns · 32` bytes | One `LidarPoint` per beam, dense |

There are no inputs besides the scene. The output sizes follow `channels` and `columns`, not the graph's frame size;
changing either one makes the graph recompile and reallocate them.

| Property | Range / default | Meaning |
|---|---|---|
| poseSource | Camera, Explicit / Camera | Sensor at the scene camera (position, view direction, up vector, every frame) or at `position` / `forward` / `up` |
| position | ±1e6 each / [0, 0, 0] | Explicit sensor position (world) |
| forward | [−1, 1] each / [0, 0, −1] | Explicit sensor x axis (normalised; must not be zero) |
| up | [−1, 1] each / [0, 1, 0] | Explicit up hint, made orthogonal to `forward`; must not be parallel to it |
| channels | 1–256 / 32 | Rings = rows of the images |
| elevationMode | Uniform, Table / Uniform | Rings evenly spaced in [elevationMin, elevationMax], or listed in `elevationTable` |
| elevationMin, elevationMax | −90–90° / −30, 10 | Lowest and highest ring (Uniform; both included, row 0 = elevationMax; one ring sits at the midpoint) |
| elevationTable | list of −90–90° / [] | One elevation per ring in row order (Table; length must equal `channels`) |
| columns | 1–8192 / 1024 | Azimuth steps = columns of the images |
| azimuthMin, azimuthMax | −360–360° / −180, 180 | Azimuth range; span in (0°, 360°] |
| minRange, maxRange | 0–1e6 / 0.5, 100 | Returns only for hits in [minRange, maxRange]; minRange < maxRange |
| dropoutProbability | 0–1 / 0 | Probability that a beam returns nothing |
| rangeNoiseSigma | 0–1000 / 0 | Standard deviation of Gaussian range noise (world units) |
| seed | uint32 / 0 | Noise and dropout seed |
| sweepIndex | uint32 / 0 | Sweep counter; each index draws an independent pattern for the same seed |
| intensityModel | Cosine, CosineAlbedo / CosineAlbedo | Intensity model (below) |
| pointFrame | Sensor, World / Sensor | Frame of the point positions |

The default is a 32-ring sensor with the vertical field of view of a Velodyne HDL-32E (about +10° to −30°) and 1024
columns over a full sweep (an Ouster OS1 mode).

```ts
const lidar = new LidarScan(device, new Properties({ channels: 64, columns: 2048, elevationMin: -25, elevationMax: 15,
    rangeNoiseSigma: 0.01, dropoutProbability: 0.02, seed: 7, sweepIndex: frameIndex }));
graph.addPass(lidar, "Lidar");
graph.markOutput("Lidar.range");
graph.markOutput("Lidar.intensity");
graph.markOutput("Lidar.points");
```

**Frames and angles.** The sensor frame follows ROS REP 103: x forward, y left, z up. Elevation is measured from the
sensor's horizontal plane (positive up), azimuth around +z from +x (positive to the left). The beam of ring r and column
c points along (cos e·cos a, cos e·sin a, sin e). Column c sits at the centre of its azimuth step,
`a = azimuthMax − (c + 0.5)·(azimuthMax − azimuthMin)/columns`, so column 0 is the leftmost and a full sweep reads like
a panorama with the sensor's forward direction in the middle. With the camera pose, forward is the view direction and
up the camera's up vector (made orthogonal).

**Returns.** A beam returns when its ray hits geometry at a distance in [minRange, maxRange] and dropout does not remove
it. A hit closer than minRange is no return: the beam does not pass through it, as a real sensor's blind zone. Alpha-
tested geometry is see-through where its alpha test discards (as in DeferredLighting's ray-traced shadows). Beams
without a return write 0 to both images; 0 is never a valid measured range.

**Noise and dropout.** Both are stateless hashes (WebFalcor `SeededNoise`, PCG) of the sweep seed
`seededHash(seed, sweepIndex, 0x5eed)` and the beam index `ring · columns + column`. Dropout removes a beam when
`seededUniform(sweepSeed, beam, 1) < dropoutProbability`, drawn for every beam, so which beams drop does not depend on
the geometry. A return's range gets `rangeNoiseSigma · n` with `n` standard normal by the Box-Muller transform of
streams 2 and 3; a noisy range is clamped at 0 (only relevant when sigma is comparable to the range) and is not
re-checked against the range limits. With sigma 0 the range is the exact ray-cast distance. Image-sensor noise is not
part of this pass.

**Intensity.** A Lambertian proxy without range falloff (sensors report range-compensated reflectivity):
`Cosine` = |cos θ|, θ the angle between the beam and the geometric face normal (either side);
`CosineAlbedo` = |cos θ| × luminance of the material's diffuse reflection albedo at the hit (Rec. 709 weights, texture
level 0). There is no specular, retro-reflective or wavelength-specific term, so mirrors, glass and road markings do not
look like they do to a real 905 nm sensor. Non-triangle hits (curves, SDF grids, displaced meshes) return a range with
intensity 0.

**Point buffer.** Dense: record `ring · columns + column`, 32 bytes, all fields 4 bytes:

| Offset | Field | Meaning |
|---|---|---|
| 0 | float x, y, z | Position in the sensor or world frame (`pointFrame`); 0 without a return |
| 12 | float intensity | As in the intensity image |
| 16 | uint ring | Row of the range image |
| 20 | uint column | Column of the range image |
| 24 | uint returned | 1 = valid return, 0 = miss, out of range or dropped (authoritative) |
| 28 | uint reserved | 0 |

In the sensor frame a point is the beam direction × range; in the world frame it is the sensor position plus the world
beam direction × range. Consumers that need a compact cloud filter on `returned`.

**Determinism.** A sweep is a pure function of the scene, the sensor pose and the properties: no history, no wall clock,
no atomics, one thread per beam writing only its own texel and record. Fresh graphs and repeated executions give the
same bits, and cold and consecutive renders of a shot are bit-identical (no reset needed). For per-frame noise, set
`sweepIndex` from the frame index.

**Cost.** One closest-hit ray per beam plus, in CosineAlbedo, one material evaluation per return: 32 × 1024 = 32 768
rays at the default, 128 × 2048 = 262 144 for a dense sensor — far fewer than one ray per pixel of a 1080p frame.

**Limits.** All beams of a sweep fire at the same instant (no rolling shutter or motion skew), one return per beam
(no dual / strongest-last returns or beam divergence), no atmospheric attenuation or rain/fog returns, and no
per-instance clip (GBufferRaster's `clipBuffer`) on the beams. Scene animation is seen as of the frame the graph
renders. The pass ignores the graph's frame size.

**Licence.** Original implementation under the project's licence; no Shadertoy or NC source adapted. References: ROS
REP 103 (frame conventions); G. E. P. Box and M. E. Muller, "A Note on the Generation of Random Normal Deviates", 1958
(Box-Muller transform); the PCG hash of `SeededNoise` (Jarzynski and Olano, JCGT 2020). Sensor figures (HDL-32E field
of view, OS1 column counts) are public datasheet values used only for defaults.
