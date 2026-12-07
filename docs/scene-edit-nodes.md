# Scene-Edit Render-Graph Nodes: `MaterialEdit` and `LightEdit` (A223 / D146)

`MaterialEdit` and `LightEdit` make material and lighting overrides explicit, composable render-graph nodes instead of driver side arrays (`ir.materials` / `ir.lighting`, which remain only for frozen v1 replay).

## Architecture

- **One target per node, chained via `inState -> state`:** each edit is visible in the graph. Multiple edits chain deterministically (`Edit0.state -> Edit1.inState`, ..., `EditN.state -> DeferredLighting.materialState` / `PathTracer.materialState` / `DeferredLighting.lightingState` / `PathTracer.lightingState` / `CascadedShadowMap.lightingState` / `EnvPrefilterPass.lightingState` / `ForwardTranslucency.*State`).
- **Documented read-only `Scene.importedBaseline`:** `Scene` captures a frozen snapshot of its imported materials, analytic lights (`scene:0..N-1`), and imported environment map at load time (`scene.importedBaseline`). Nodes only read this snapshot; there are no module-level globals. The head node of a chain (no `inState`) restores `scene.importedBaseline` before applying its edit, so disabling (`enabled: false`) or removing any node restores the imported baseline cleanly.
- **Shared light-size definitions (`packages/falcor/src/Scene/LightSize.ts`):** `kDefaultLightRadius = 0`, `kDefaultSunAngularDiameterDeg = 0`, `kCompatSunAngularDiameterDeg = 0.526` (Blender Cycles 4.4 / COMPAT oracle default), `kMaxAngularDiameterDeg = 180`, `angularDiameterDegToHalfAngleRad`, `checkLightRadius`, and `checkAngularDiameterDeg` are shared verbatim across `LightEdit`, `A401`, and scene importers.
- **Legacy v1 converters (`SceneEditConverters.ts`):** `convertMaterialEditsToNodes(edits)` and `convertLightingOpsToNodes(ops)` map frozen v1 `ir.materials` and `ir.lighting` arrays to equivalent chained `MaterialEdit` / `LightEdit` node graphs with identical renders.

## Catalogue Effects Closed (13 Effects)

| Effect | Node & Parameters |
|---|---|
| `clay-look` (previously unsupported) | `MaterialEdit` with `targetMode: "All"`, `preserveTextures: false`, `baseColor: [0.75, 0.75, 0.75]`, `roughness: 0.7`, `metallic: 0` |
| `material-edit` | `MaterialEdit` (`Index` / `Name` / `Object` / `All`, PBR + A408 iridescence/dispersion params) |
| `key-fill-ratio` | Chained `LightEdit` nodes setting key & fill intensities |
| `key-light-direction` | `LightEdit` (`direction`) |
| `light-colour-temperature` | `LightEdit` (`colorTemperatureK` in `[1667, 25000]`) |
| `light-type-placement` | `LightEdit` (`action: "Add"`, `lightType`, `position`, `direction`, `up`, `size`, `radius`) |
| `multi-light` | Chained `LightEdit` (`action: "Add"`, `user:<name>`) |
| `multiple-shadows` | `LightEdit` (`castShadow`) |
| `shadow-direction` | `LightEdit` (`direction` on sun/directional/spot) |
| `shadow-softness` | `LightEdit` (`angularDiameterDeg` on sun, `radius` on point/spot/disc/sphere) |
| `emissive-brightness` | `LightEdit` (`lightId: "emissive:<materialIndex>"`, `intensity`) |
| `environment-hdri` (solid / two-color / rotation / strength) | `LightEdit` (`lightId: "env:world"`, `intensity`, `rotationDeg`, `color`, `groundColor`) |
| `scene-illumination` | `LightEdit` (`scene:N` + `env:world`) |

## `MaterialEdit` Property Table

| Property | Type | Range / Values | Default | Description |
|---|---|---|---|---|
| `enabled` | `boolean` | `true \| false` | `true` | Enables this override; `false` on head node restores baseline. |
| `targetMode` | `string` | `"Index" \| "Name" \| "Object" \| "All"` | `"Index"` | How target material(s) are selected. |
| `materialIndex` | `integer` | `[0, 1000000]` | `0` | 0-based scene material index (`targetMode: "Index"`). |
| `materialName` | `string` | non-empty when `Name` | `""` | Exact scene material name (`targetMode: "Name"`). |
| `objectName` | `string` | non-empty when `Object` | `""` | glTF node / object name (`targetMode: "Object"`). |
| `preserveTextures` | `boolean` | `true \| false` | `true` | `true` preserves imported textures as factors; `false` clears textures on edited channels (`clay-look`). |
| `baseColor` | `float3 \| float4` | `[0, 1]` per channel | unset | Linear base colour override (alpha preserved when `float3`). |
| `metallic` | `number` | `[0, 1]` | unset | Metallic factor override. |
| `roughness` | `number` | `[0, 1]` | unset | Roughness factor override. |
| `ior` | `number` | `[1, 10]` | unset | Dielectric index of refraction. |
| `specularTransmission` | `number` | `[0, 1]` | unset | Specular transmission weight. |
| `diffuseTransmission` | `number` | `[0, 1]` | unset | Diffuse transmission weight. |
| `transmissionColor` | `float3` | `[0, 1]` | unset | Transmission tint colour. |
| `emissiveColor` | `float3` | `[0, 1e6]` | unset | Emissive RGB colour. |
| `emissiveFactor` | `number` | `[0, 1e6]` | unset | Emissive multiplier. |
| `doubleSided` | `boolean` | `true \| false` | unset | Double-sided surface flag. |
| `thinSurface` | `boolean` | `true \| false` | unset | Thin-walled transmission flag. |
| `iridescenceFactor` | `number` | `[0, 1]` | unset | `KHR_materials_iridescence` blend factor. |
| `iridescenceIor` | `number` | `[1, 10]` | unset | `KHR_materials_iridescence` thin-film IOR. |
| `iridescenceThicknessMinimum` | `number` | `[0, 10000]` (nm) | unset | Thin-film minimum thickness. |
| `iridescenceThicknessMaximum` | `number` | `[0, 10000]` (nm) | unset | Thin-film maximum / constant thickness. |
| `dispersion` | `number` | `[0, 100]` | unset | `KHR_materials_dispersion` (`20 / V_d`). |

## `LightEdit` Property Table

| Property | Type | Range / Values | Default | Description |
|---|---|---|---|---|
| `enabled` | `boolean` | `true \| false` | `true` | Enables this node; `false` on head node restores baseline. |
| `lightId` | `string` | `scene:N`, `user:<name>`, `emissive:N`, `env:world` | `"scene:0"` | Stable light identifier. |
| `action` | `string` | `"Set" \| "Add" \| "Remove" \| "Enable"` | `"Set"` | Operation to apply to `lightId`. |
| `lightType` | `string` | `"Point" \| "Spot" \| "Directional" \| "Sun" \| "Rectangle" \| "Disc" \| "Sphere" \| "Emissive" \| "Environment"` | unset | Required on `Add`. |
| `name` | `string` | string | unset | Display name. |
| `active` | `boolean` | `true \| false` | unset (`true` on `Add`) | Whether the light itself is active. |
| `intensity` | `number` | `[0, 1e9]` | unset | Radiant intensity (`cd`, `lx`, `cd/m2`, or multiplier for `emissive`/`env:world`). |
| `color` | `float3` | `[0, 1]` | unset | Linear RGB colour (mutually exclusive with `colorTemperatureK`). |
| `colorTemperatureK` | `number` | `[1667, 25000]` | unset | Correlated colour temperature in Kelvin (mutually exclusive with `color`). |
| `castShadow` | `boolean` | `true \| false` | unset | Shadow casting toggle. |
| `position` | `float3` | `[-1e6, 1e6]` | unset | World-space position. |
| `direction` | `float3` | nonzero | unset | World-space propagation direction (normalized). |
| `up` | `float3` | nonzero, non-collinear | unset | World-space up vector for `Rectangle` / `Disc`. |
| `size` | `float2` | `(0, 1e6]` | unset | Full `[width, height]` for `Rectangle`. |
| `radius` | `number` | `[0, 1e6]` | `0` (punctual) | Emitter radius (`>= 0` for `Point`/`Spot` via `LightSize.ts`; `> 0` for `Disc`/`Sphere`). |
| `range` | `number` | `[0, 1e6]` | unset | Cutoff range (`0` = infinite). |
| `innerConeDeg`, `outerConeDeg` | `number` | `0 <= inner <= outer <= 90` | unset | Spot light cone half-angles (degrees). |
| `angularDiameterDeg` | `number` | `[0, 90]` | `0` (COMPAT `0.526`) | Sun angular diameter in degrees (via `LightSize.ts`). |
| `rotationDeg` | `float3` | `[-3600, 3600]` | unset | Environment map Euler rotation (`env:world`). |
| `groundColor` | `float3` | `[0, 1]` | unset | Lower-hemisphere colour (requires `color` on `env:world`). |
