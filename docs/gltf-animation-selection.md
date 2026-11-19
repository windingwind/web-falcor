# glTF animation selection

`SceneBuilder.importScene(path, { animationClip })` and `GltfImporter` accept an
optional glTF clip selection. Omission preserves legacy all-clip behavior;
`null` imports the bind pose; a declaration index or unique name selects one clip.
Invalid indices and ambiguous names throw before channel parsing. Unselected
samplers are not evaluated. Skinning and morph channels follow the chosen clip.

```ts
builder.importScene("/assets/actor.glb", { animationClip: "Walk" });
const scene = await builder.resolve(device, "");
scene.animate(0.5);
```

Direct APIs: `importFromUrl(device, url, lights = [], options = {})` and
`importFromBytes(device, bytes, baseUrl = "", lights = [], options = {})`.
`parseToDescs` takes the same typed options. SceneBuilder also accepts a Python
mapping converted by its bridge. Selection currently requires glTF/GLB; other
import formats keep their existing behavior. This adds import-time selection,
not a live clip mixer. No GPU pass or extra history allocation.

Original MIT implementation. Synthetic two-clip, one-bone triangle fixtures
exercise independent rendered motion without external character assets.
