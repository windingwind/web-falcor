/**
 * A253: WGSL validation with Tint (the validator Chrome/Dawn runs in the GPU gates), no GPU work: modules are compiled by
 * createShaderModule + getCompilationInfo only, on a CPU Vulkan adapter (lavapipe) in the vp01 runner; the child refuses a
 * hardware adapter. Covers module-level errors (type rules such as textureLoad on a write-only storage texture, A196's Resolve);
 * pipeline/layout-level errors (binding counts, workgroup storage, formats) are NOT covered here.
 *
 * Dawn's node bindings are the `webgpu` devDependency (exact version, package-lock.json), run as a batch in a child node
 * process (wgsl-validator-child.mjs). On Oracle Linux 9 (vp01) dawn.node needs a newer libstdc++ than the system's:
 *   LD_LIBRARY_PATH=<dir with ONLY libstdc++.so.6 and libgcc_s.so.1 from the conda-forge libstdcxx-ng env>
 *   VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/lvp_icd.x86_64.json  CUDA_VISIBLE_DEVICES=
 * (docs/a253-wgsl-validator.md; the whole conda env on the path breaks lavapipe's threads).
 */

import { createHash } from "node:crypto";
import { spawn } from "node:child_process";
import { createInterface } from "node:readline";
import { mkdtempSync, writeFileSync, existsSync, rmSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { fileURLToPath } from "node:url";

const kSetupHint =
    "WGSL validation needs Dawn (npm `webgpu`, exact version in package.json) and a CPU adapter. On vp01: " +
    "LD_LIBRARY_PATH=<dir with libstdc++.so.6 + libgcc_s.so.1 of the conda libstdcxx-ng env> VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/lvp_icd.x86_64.json CUDA_VISIBLE_DEVICES= (see docs/a253-wgsl-validator.md)";

/** Collects WGSL modules (deduplicated by text) and validates them all in one Dawn child process. */
export class WgslBatch {
    private readonly dir = mkdtempSync(join(tmpdir(), "wgsl-batch-"));
    private count = 0;

    /** Stores the module; returns its hash (the key of the result). */
    add(wgsl: string): string {
        const hash = createHash("sha1").update(wgsl).digest("hex");
        const file = join(this.dir, `${hash}.wgsl`);
        if (!existsSync(file)) {
            writeFileSync(file, wgsl);
            this.count++;
        }
        return hash;
    }

    get size(): number {
        return this.count;
    }

    /** Tint errors per module hash ("line:col message", type "error" only; modules without errors are absent). */
    async run(): Promise<{ adapter: string; errors: Map<string, string[]>; validated: number; missingFeatures: string[] }> {
        try {
            const child = spawn(process.execPath, [fileURLToPath(new URL("./wgsl-validator-child.mjs", import.meta.url)), this.dir], {
                cwd: fileURLToPath(new URL("../..", import.meta.url)),
                stdio: ["ignore", "pipe", "ignore"],
            });
            const errors = new Map<string, string[]>();
            let adapter = "";
            let failure: string | undefined;
            let validated = -1;
            let missingFeatures: string[] = [];
            createInterface({ input: child.stdout }).on("line", (line) => {
                const m = JSON.parse(line) as { adapter?: string; error?: string; hash?: string; errors?: string[]; done?: number; features?: string[]; missing?: string[] };
                if (m.adapter !== undefined) adapter = m.adapter;
                else if (m.features !== undefined) missingFeatures = m.missing ?? [];
                else if (m.error !== undefined) failure = m.error;
                else if (m.hash !== undefined) errors.set(m.hash, m.errors ?? []);
                else if (m.done !== undefined) validated = m.done;
            });
            const exit = await new Promise<string>((resolve) => child.on("exit", (code, signal) => resolve(`code ${code}, signal ${signal}`)));
            if (failure !== undefined) throw new Error(`cannot validate: ${failure}. ${kSetupHint}`);
            if (missingFeatures.includes("subgroups")) throw new Error(`the adapter lacks the gate's 'subgroups' feature: subgroup modules would be rejected. ${kSetupHint}`);
            if (validated !== this.count) throw new Error(`the Dawn child validated ${validated} of ${this.count} modules (exit: ${exit}). ${kSetupHint}`);
            return { adapter, errors, validated, missingFeatures };
        } finally {
            rmSync(this.dir, { recursive: true, force: true });
        }
    }
}
