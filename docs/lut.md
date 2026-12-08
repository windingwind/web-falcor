# Lut Render Pass (A428 / N2)

3D-LUT colour grading pass supporting both the 10 built-in 17³ looks and custom Adobe/Iridas `.cube` 3D LUTs
(matching Blender/OCIO looks and Unreal Engine colour-grading LUTs).

## Ports

- **Input:** `src` (linear/display RGB colour texture)
- **Output:** `dst` (`RGBA32Float` graded colour)

## Properties

| Property | Type | Default | Range / Validation |
|---|---|---|---|
| `name` | enum string | `"teal_orange"` | `"teal_orange" \| "bleach_bypass" \| "sepia" \| "cross_process" \| "mono" \| "warm" \| "cool" \| "cinematic" \| "golden" \| "neutral"` |
| `strength` | number | `1.0` | `[0, 1]` blend weight between input `src` and LUT output |
| `cubeFile` | string | `""` | Optional URL / media path to a `.cube` 3D LUT file (loaded asynchronously via `initAsync()` / `reloadPromise`, resolved via `AssetResolver`; errors throw loudly on `execute()`, no silent fallback) |
| `cubeData` | string | `""` | Optional inline `.cube` 3D LUT text (parsed and validated synchronously & atomically in `setProperties()`) |

- Specifying both `cubeFile` and `cubeData` is rejected.
- Unknown property keys are rejected atomically without mutating state.
- When neither `cubeFile` nor `cubeData` is set, the built-in `name` look is evaluated.

## `.cube` Format Support (`CubeLut.ts`)

- `LUT_3D_SIZE N`: integer `N` in `[2, 65]` (e.g. 17³, 33³, 65³), R-fastest ordering (`r + N * (g + N * b)`).
- Optional `TITLE "..."`, `DOMAIN_MIN r g b` (default `0 0 0`), `DOMAIN_MAX r g b` (default `1 1 1`, must satisfy `domainMax > domainMin`).
- Unknown header keywords, `LUT_1D_SIZE`, non-finite numbers, and entry counts != `N^3` are rejected.
