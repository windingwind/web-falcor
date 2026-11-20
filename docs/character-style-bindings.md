# Character style bindings

`CharacterStyleBindings` records per-material style parameters of stylised characters, and `CharacterStyleMask`
writes them per pixel. Character passes (outlines, hair highlights, face shadows) read these values instead of
hard-coding material ids.

## Purpose

Anime pipelines treat parts of a character differently: hair gets a shifted strand highlight, the face gets an
art-directed shadow shape, outlines are thinner on the face and absent on the eyes. VRM's MToon material and the
Guilty Gear Xrd pipeline keep these values per material. The bindings are plain data and change neither skinning nor
materials.

## API

```ts
const bindings = CharacterStyleBindings.fromValue({
    materials: [
        { material: "skin", match: "NameContains", part: "Body", outlineWidth: 1.5 },
        { material: "N00_000_00_Face_00_SKIN", part: "Face", outlineWidth: 0.5, head: 0 },
        { material: "hair", match: "NameContains", part: "Hair", hairStrandAxis: "Bitangent", hairShift: -0.2 },
        { material: 4, part: "Eye", outlineWidth: 0 },
    ],
    heads: [{ node: 41, origin: [0, 0.08, 0.02], forward: [0, 0, 1], up: [0, 1, 0], faceShadowMap: "face_shadow.png" }],
});
const resolved = bindings.resolve(scene); // one record per scene material
```

Graph scripts pass the same object as the `bindings` property of `CharacterStyleMask`, or of any pass that reads
the bindings through `PropertyReader.structured`.

| Field | Range | Default | Meaning |
|---|---|---|---|
| `match` | `Index`, `Name`, `NameContains` | `Index` for numbers, `Name` for strings | How `material` selects materials; `NameContains` ignores case |
| `part` | `None`, `Body`, `Face`, `Hair`, `Eye` | `None` | Character part |
| `outlineWidth` | 0–8 | 1 | Multiplier of the outline base width; 0 removes the outline |
| `outlineColor` | 0–64 per component, linear | black | Outline colour |
| `hairStrandAxis` | `Tangent`, `Bitangent` | `Tangent` | Mesh direction along the hair strands |
| `hairShift` | −1 to 1 | 0 | Strand highlight shift along the normal |
| `head` | −1 or a head index | −1 | Head binding of the material |
| head `node` | integer ≥ 0 | required | Source scene-graph node carrying the head (as for `Scene.getAnimationNodePose`) |
| head `origin`, `forward`, `up` | node-local; unit, orthogonal axes | 0; +Z; +Y | Head frame |
| head `faceShadowMap` | path | empty | Face shadow map, loaded by the pass that uses it |

Later bindings override earlier ones, so a broad `NameContains` binding can be refined by an exact one. Materials that
no binding selects keep the defaults. A selector that matches no material is an error when the bindings are resolved,
so a misspelt name fails loudly instead of being ignored.

## CharacterStyleMask

Input `vbuffer`. Outputs, all optional, RGBA32Float, 0 on background:

- `style`: part (r), outline width (g), head index + 1 (b, 0 = none), 1 (a);
- `hair`: strand axis (r) and hair shift (g) on hair pixels, alpha 1 there and 0 elsewhere;
- `outlineColor`: linear colour (rgb), 1 (a).

The pass uploads one 32-byte record per material (layout in `CharacterStyle.slang`). It uploads again only when the
bindings, the scene or its material count change. Cost: one full-screen dispatch with a V-buffer decode and one buffer
read per pixel.

## Determinism and limits

The output depends only on the V-buffer and the bindings: there is no randomness and no history. The head frame is
stored but not evaluated here. Passes that need it evaluate it with the scene's animation node poses. Node indices are
source scene-graph indices, so a composed scene's offsets must be taken into account when the bindings are written.

Licence: original implementation under the project's licence. The structure follows the per-material parameters of
three-vrm's MToon (MIT) as a reference only; no code was taken from it. No Shadertoy or NC source was adapted.
