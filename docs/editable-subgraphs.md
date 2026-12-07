# Editable Render-Graph Subgraphs (A424 / N4)

`StereoViews`, `TrueWideAngleProjection`, and `GlassRefraction` expose their inner pipelines as inspectable,
editable, JSON-serializable render-graph subgraphs with strict validation (matching the A419 property contract).

## Shared `SubgraphSpec` Schema (`packages/falcor/src/RenderGraph/SubgraphSpec.ts`)

```ts
export interface SubgraphPassSpec {
    readonly name: string;
    readonly type: string;
    readonly properties?: Readonly<Record<string, PropertyValue>>;
}

export interface SubgraphSpec {
    readonly passes: readonly SubgraphPassSpec[];
    readonly edges: readonly (readonly [string, string])[];
    readonly outputs: Readonly<Record<string, string>>;
}
```

- Unknown keys on the spec, pass entries, or output channels are rejected.
- Inner pass `properties` are validated atomically via `createPass()` before any parent pass state is mutated.
- Every edge and output reference is checked against declared pass names; required output channels are enforced.

## Pass Contracts

| Pass | Editable Subgraph Surface | Required Outputs | Round-Trip |
|---|---|---|---|
| `StereoViews` | `viewGraph` property (`SubgraphSpec \| null`, default `null` = `eyePipeline` preset) + `getViewGraphSpec()` | `color` | `getProperties()` / `setProperties()` / `exportScript()` |
| `TrueWideAngleProjection` | `viewGraph` property (`SubgraphSpec \| null`, default `null` = default lit face graph) + `getViewGraphSpec()` | `color`, `position` | `getProperties()` / `setProperties()` / `exportScript()` |
| `GlassRefraction` | `getSubgraphSpec(id)` + `RenderGraph.detachPassGroup(id)` / `isPassGroup(id)` | `dst`, `transmission`, `refractedPixel` | Detached members export as normal passes (no `restorePassGroup`) |
