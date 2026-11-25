# GPU physics milestones

| Milestone | Acceptance |
| --- | --- |
| 1. Fixed steps and state | Five CPU tests cover initialization, duplicate samples, skipped steps, rewind, invalidation and time conversion. Driver typecheck and git diff check pass. Reviewed clock separation, callback failure and the opt-in driver path against the web-falcor code standard. |
| 2. GPU particles and a world-space baffle | Apple M1 Pro WebGPU/Metal: five solver GPU tests and eight particle renderer regressions passed. The live sequence has 4,096 particles, moves the box at step 20 and samples step 36. Reverse-X count changes from 4,096 to 17. Raw solver bytes match on a different camera, and raw solver and rendered image bytes match at the same camera after skipping, a cut and rewinding. Targeted CPU checks (16), strict typechecks for the driver and render passes, Prettier, Oxlint and git diff check pass. Reviewed output ownership, deterministic contact ordering, opt-in integration and the standalone lab example against the web-falcor code standard. No scoring targets were generated. |
