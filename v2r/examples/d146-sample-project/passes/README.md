# Custom Passes (`passes/`)

When `project.json` sets `editableScope.mode` to `"graph_and_passes"`, custom `RenderPass` modules
(`<PassName>.ts` + `<PassName>.cs.slang`) live in this directory, register via `registerRenderPass`,
validate properties with `PropertyReader` + `rejectUnknown()`, and are imported and wired directly
into `../graph.ts`.
