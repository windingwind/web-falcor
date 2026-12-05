// A253: Dawn runs in its own plain node process, as ONE batch over a directory of *.wgsl files (named by hash).
// In a vitest worker dawn.node aborts on vp01 (glibc pthread assertion), and an idle Dawn process hangs, so there is no
// request/reply streaming: the process validates the whole directory in a tight loop and exits.
// Output lines: {"adapter"} | {"error"} first, then {"hash","errors"} per module with errors, then {"done":count}.
import { readdirSync, readFileSync } from "node:fs";

const reply = (o) => process.stdout.write(JSON.stringify(o) + "\n");
const dir = process.argv[2];
// gpu, adapter and device stay referenced for the process lifetime: a collected dawn.node object segfaults later calls.
let gpu, adapter, device;
try {
    const dawn = await import("webgpu");
    Object.assign(globalThis, dawn.globals);
    gpu = dawn.create([]);
    adapter = await gpu.requestAdapter();
    if (!adapter) throw new Error("no WebGPU adapter");
    const description = adapter.info.description ?? "unknown adapter";
    reply({ adapter: description });
    // CPU-only by rule: a hardware adapter means the runner env is wrong (the validator must never touch a GPU).
    if (!/llvmpipe|lavapipe/i.test(description) && process.env.WGSL_VALIDATOR_ALLOW_GPU !== "1") {
        reply({ error: `adapter is '${description}', not a CPU adapter (lavapipe)` });
        process.exit(0);
    }
    // The features the gate's device has (uni-diag, vp04 0dbdc479 receipt: Chrome for Testing 149 on the A6000/L40S), not
    // every feature lavapipe offers: a module that needs an extra feature must fail here as it would in the gate.
    // Gate features missing on this adapter are reported ("missing"), and the batch fails if 'subgroups' is one of them.
    const gate = ["timestamp-query", "texture-compression-bc", "texture-compression-bc-sliced-3d", "float32-filterable", "float32-blendable", "indirect-first-instance", "subgroups", "texture-formats-tier1", "chromium-experimental-timestamp-query-inside-passes"];
    const have = gate.filter((f) => adapter.features.has(f));
    const missing = gate.filter((f) => !adapter.features.has(f));
    reply({ features: have, missing });
    device = await adapter.requestDevice({ requiredFeatures: have });
} catch (err) {
    reply({ error: String(err instanceof Error ? err.message.split("\n")[0] : err) });
    process.exit(0);
}
let count = 0;
for (const file of readdirSync(dir).filter((f) => f.endsWith(".wgsl"))) {
    device.pushErrorScope("validation");
    const info = await device.createShaderModule({ code: readFileSync(`${dir}/${file}`, "utf8") }).getCompilationInfo();
    const scopeError = await device.popErrorScope();
    const errors = info.messages.filter((m) => m.type === "error").map((m) => `${m.lineNum}:${m.linePos} ${m.message.split("\n")[0]}`);
    // A validation error outside the compilation messages is an error too (never dropped).
    if (scopeError && errors.length === 0) errors.push(`0:0 ${String(scopeError.message).split("\n")[0]}`);
    if (errors.length) reply({ hash: file.slice(0, -5), errors });
    count++;
}
reply({ done: count });
// dawn.node can segfault in its teardown: exit explicitly, the result is already out.
process.exit(0);
