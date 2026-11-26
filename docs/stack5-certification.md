# Stack/5 harness pin

Certify the merged physics and renderer commit once. Run the stack item review before handing the pin to the harness.

1. Record the full engine Git commit, tree and build tool versions from the clean integration checkout.
2. Record the gate list on one approved 615-class worker and one approved 620-class worker. Keep the actual GPU model, driver version, browser/WebGPU runtime, adapter and check outcome in the driver matrix. Use the same committed sources, inputs, graph and replay commands on both workers.
3. Save the live runtime pass catalog, then list the exact pass/channel pairs exercised by each approved replay, including type, format, units and background or unavailable values where defined.
4. Record exact-repeat, cold-load, cut and skip receipts for both drivers. Include fixture and command hashes, frame indices and timestamps, reset/skip events and raw per-channel output hashes. Demand exact hashes for the repeat comparisons within each driver. Compare raw channel bytes across the approved 615/620 pair before proposing target entries, using the matching GPU models. Keep both per-driver hashes in the receipts. Include one replay with the renderer controls and lit physics enabled together.
5. Publish the engine commit, the driver matrix, pass/channel manifest and receipt index together. The pin file lists the SHA-256 of each manifest and receipt index. The pin SHA-256 is the digest of the exact published pin bytes. The harness must verify these digests and the engine commit before enabling stack/5.

Collect the combined replay with `node v2r/validation/stack5-joint-replay.mjs FIXTURE.glb RECEIPT.json`. Store the warm and cold records as `615/warm.json`, `615/cold.json` and the equivalent `620` paths. Each driver directory includes `driver.json` with `engine_commit`, `gpu`, `driver_version`, `warm_process`, `cold_process`, `warm_cache`, and `cold_cache`. Use `python3 v2r/validation/assemble-stack5-certificate.py DIRECTORY COMMIT TREE` to check both runs before producing the pin.

Use generated fixtures or authorized development inputs. Store output images and replay artifacts on the NAS. Give the harness the pin and receipt locations after certification.
