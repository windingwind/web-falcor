/**
 * Shared D146 per-round source snapshots, provenance, structured build errors,
 * and `submit [round]` binding (`v2r-project/1`, A462).
 *
 * Pure ESM so both `node v2r/project/cli.mjs` and `v2r/project/tools.ts` share
 * one implementation (inspired by v2rh-v1.1 `program_tools.py` / `state.py` and
 * SWE-bench/Harbor snapshot submission).
 */
import { createHash } from "node:crypto";
import { cpSync, existsSync, mkdirSync, readdirSync, readFileSync, writeFileSync } from "node:fs";
import { dirname, resolve } from "node:path";
import { fileURLToPath } from "node:url";
import { checkProjectRules, ensureBaselineTopology, kBaselineFileRel } from "./rules.mjs";

const kModuleDir = dirname(fileURLToPath(import.meta.url));
const kRepoRoot = resolve(kModuleDir, "../..");

export function sha256Buffer(buf) {
    return createHash("sha256").update(buf).digest("hex");
}

let cachedEngineInfo = null;
/** Resolves engine package version + git commit (best-effort, never throws outside git). */
export function getEngineProvenance() {
    if (cachedEngineInfo) return cachedEngineInfo;
    let packageVersion = null;
    let gitCommit = null;
    try {
        const pkg = JSON.parse(readFileSync(resolve(kRepoRoot, "package.json"), "utf8"));
        if (typeof pkg.version === "string") packageVersion = pkg.version;
    } catch { /* ignore */ }
    try {
        const gitPath = resolve(kRepoRoot, ".git");
        let gitDir = gitPath;
        if (existsSync(gitPath)) {
            try {
                const text = readFileSync(gitPath, "utf8").trim();
                const m = /^gitdir:\s*(.+)$/.exec(text);
                if (m) gitDir = resolve(kRepoRoot, m[1].trim());
            } catch { /* directory, not worktree file */ }
            const head = readFileSync(resolve(gitDir, "HEAD"), "utf8").trim();
            if (head.startsWith("ref:")) {
                const refName = head.slice(4).trim();
                const refFile = resolve(gitDir, refName);
                if (existsSync(refFile)) {
                    gitCommit = readFileSync(refFile, "utf8").trim();
                } else {
                    const commonDirFile = resolve(gitDir, "commondir");
                    const commonDir = existsSync(commonDirFile)
                        ? resolve(gitDir, readFileSync(commonDirFile, "utf8").trim())
                        : gitDir;
                    const packed = resolve(commonDir, "packed-refs");
                    if (existsSync(packed)) {
                        for (const line of readFileSync(packed, "utf8").split("\n")) {
                            if (line.endsWith(` ${refName}`)) {
                                gitCommit = line.split(" ")[0];
                                break;
                            }
                        }
                    }
                }
            } else if (/^[0-9a-f]{7,40}$/i.test(head)) {
                gitCommit = head;
            }
        }
    } catch { /* ignore */ }
    cachedEngineInfo = { packageVersion, gitCommit };
    return cachedEngineInfo;
}

/** Classifies a raw error message + stage into a structured `{ stage, code, text }` record. */
export function makeStructuredError(stage, text, explicitCode) {
    const raw = String(text ?? "");
    let code = explicitCode;
    if (!code) {
        if (stage === "rules") code = "RULE_VIOLATION";
        else if (stage === "scene_load") code = "SCENE_LOAD_ERROR";
        else if (stage === "pass_import") code = "PASS_IMPORT_ERROR";
        else if (stage === "graph_import") code = "GRAPH_IMPORT_ERROR";
        else if (stage === "validation") code = "WEBGPU_VALIDATION_ERROR";
        else if (stage === "readback") code = "READBACK_ERROR";
        else if (stage === "driver") code = "DRIVER_HTTP_ERROR";
        else if (/unknown property|unexpected property/i.test(raw)) code = "UNKNOWN_PROPERTY";
        else if (/slang|wgsl|shader|compile/i.test(raw)) code = "SHADER_COMPILE_ERROR";
        else if (stage === "graph_build") code = "GRAPH_BUILD_ERROR";
        else code = "EXECUTION_ERROR";
    }
    return { stage, code, text: raw };
}

/**
 * Copies `graph.ts` and `passes/*` verbatim into `<roundDir>/src/` and returns
 * per-file SHA-256 hashes + combined `programSha256`.
 */
export function writeSourceSnapshot(rootDir, roundDir, roundRelDir) {
    const srcDir = resolve(roundDir, "src");
    mkdirSync(srcDir, { recursive: true });
    const srcHashes = {};

    const graphPath = resolve(rootDir, "graph.ts");
    if (existsSync(graphPath)) {
        const bytes = readFileSync(graphPath);
        writeFileSync(resolve(srcDir, "graph.ts"), bytes);
        srcHashes["graph.ts"] = sha256Buffer(bytes);
    }

    const passDir = resolve(rootDir, "passes");
    if (existsSync(passDir)) {
        const dstPassDir = resolve(srcDir, "passes");
        for (const entry of readdirSync(passDir, { withFileTypes: true })) {
            if (entry.name.startsWith(".") || !entry.isFile()) continue;
            mkdirSync(dstPassDir, { recursive: true });
            const srcFile = resolve(passDir, entry.name);
            const dstFile = resolve(dstPassDir, entry.name);
            cpSync(srcFile, dstFile);
            srcHashes[`passes/${entry.name}`] = sha256Buffer(readFileSync(dstFile));
        }
    }

    const combined = Object.keys(srcHashes)
        .sort()
        .map((k) => `${k}\0${srcHashes[k]}\n`)
        .join("");
    const programSha256 = sha256Buffer(Buffer.from(combined, "utf8"));
    return {
        snapshotDir: `${roundRelDir}/src`,
        srcHashes,
        programSha256,
    };
}

/** Verifies that `<snapshotAbs>` still matches every recorded SHA-256 in `srcHashes`. */
export function verifySnapshotHashes(snapshotAbs, srcHashes) {
    const errors = [];
    for (const [rel, expected] of Object.entries(srcHashes ?? {})) {
        const abs = resolve(snapshotAbs, rel);
        if (!existsSync(abs)) {
            errors.push(`Snapshot file missing: '${rel}'.`);
            continue;
        }
        const actual = sha256Buffer(readFileSync(abs));
        if (actual !== expected) {
            errors.push(`Snapshot hash mismatch for '${rel}': expected ${expected.slice(0, 12)}, got ${actual.slice(0, 12)}.`);
        }
    }
    return errors;
}

/**
 * Binds a compliant, runnable round snapshot as `artifacts/submission.json`.
 * Defaults to the last compliant, runnable `rNN` round when `roundName` is omitted.
 */
export async function submitRound(rootDir, manifest, roundName) {
    const artRoot = resolve(rootDir, "artifacts");
    const fail = (stage, code, msg, fixes = []) => ({
        ok: false,
        status: "FAIL",
        error: msg,
        errors: [msg],
        structuredErrors: [makeStructuredError(stage, msg, code)],
        fixes,
    });

    if (!existsSync(artRoot)) {
        return fail("submit", "NO_RUNNABLE_ROUND", "No artifacts/ directory found; run at least one compliant round before submitting.", [
            "Run `node v2r/project/cli.mjs <projectDir> run` first.",
        ]);
    }

    let chosenRound = roundName ?? null;
    if (!chosenRound) {
        const candidates = readdirSync(artRoot)
            .filter((d) => /^r\d+$/.test(d))
            .sort((a, b) => Number(b.slice(1)) - Number(a.slice(1)));
        for (const r of candidates) {
            const runJsonPath = resolve(artRoot, r, "run.json");
            if (!existsSync(runJsonPath)) continue;
            try {
                const runData = JSON.parse(readFileSync(runJsonPath, "utf8"));
                if (runData.ok === true && runData.compliant === true && runData.runnable === true) {
                    chosenRound = r;
                    break;
                }
            } catch { /* skip malformed */ }
        }
        if (!chosenRound) {
            return fail(
                "submit",
                "NO_RUNNABLE_ROUND",
                "No compliant runnable round found under artifacts/rNN.",
                ["Fix any rule or build errors and complete a passing `run` before calling `submit`."],
            );
        }
    }

    if (!/^r\d+$/.test(chosenRound)) {
        return fail("submit", "INVALID_ROUND", `Invalid round identifier '${chosenRound}'; expected 'rNN' (previews cannot be submitted).`);
    }

    const roundDir = resolve(artRoot, chosenRound);
    const runJsonPath = resolve(roundDir, "run.json");
    if (!existsSync(runJsonPath)) {
        return fail("submit", "ROUND_NOT_FOUND", `Round '${chosenRound}' has no run.json under artifacts/${chosenRound}/.`);
    }

    let runData;
    try {
        runData = JSON.parse(readFileSync(runJsonPath, "utf8"));
    } catch (e) {
        return fail("submit", "ROUND_CORRUPT", `Failed to parse artifacts/${chosenRound}/run.json: ${String(e)}`);
    }

    if (runData.ok !== true || runData.compliant !== true || runData.runnable !== true) {
        return fail(
            "submit",
            "ROUND_NOT_ELIGIBLE",
            `Round '${chosenRound}' is not compliant and runnable (ok=${runData.ok === true}, compliant=${runData.compliant === true}, runnable=${runData.runnable === true}).`,
            ["Submit a round whose run.json has ok=true, compliant=true, and runnable=true."],
        );
    }

    const snapshotRel = `artifacts/${chosenRound}/src`;
    const snapshotAbs = resolve(rootDir, snapshotRel);
    if (!existsSync(resolve(snapshotAbs, "graph.ts"))) {
        return fail("submit", "SNAPSHOT_MISSING", `Round '${chosenRound}' is missing snapshot '${snapshotRel}/graph.ts'.`);
    }

    if (!runData.srcHashes || typeof runData.srcHashes !== "object" || Object.keys(runData.srcHashes).length === 0) {
        return fail(
            "submit",
            "SNAPSHOT_HASHES_MISSING",
            `Round '${chosenRound}' run.json is missing srcHashes; cannot verify snapshot integrity.`,
            ["Re-run cleanly so run.json records srcHashes for the snapshot."],
        );
    }

    const hashErrors = verifySnapshotHashes(snapshotAbs, runData.srcHashes);
    if (hashErrors.length > 0) {
        return {
            ok: false,
            status: "FAIL",
            error: hashErrors[0],
            errors: hashErrors,
            structuredErrors: hashErrors.map((t) => makeStructuredError("submit", t, "SNAPSHOT_TAMPERED")),
            fixes: ["Re-run cleanly without modifying files inside artifacts/."],
        };
    }

    // Re-run the shared rule check directly on the immutable snapshot directory against the existing baseline.
    // For params_only projects, require the recorded baseline (never capture a modified graph.ts at submit time).
    const baselinePath = resolve(rootDir, kBaselineFileRel);
    let baseline = null;
    if (existsSync(baselinePath)) {
        baseline = JSON.parse(readFileSync(baselinePath, "utf8"));
    } else if (manifest.editableScope?.mode !== "params_only") {
        baseline = await ensureBaselineTopology(rootDir, manifest);
    }
    const ruleCheck = await checkProjectRules(snapshotAbs, manifest, { baseline });
    if (!ruleCheck.ok) {
        return {
            ok: false,
            status: "FAIL",
            error: ruleCheck.errors[0],
            errors: ruleCheck.errors,
            structuredErrors: ruleCheck.errors.map((t) => makeStructuredError("rules", t, "RULE_VIOLATION")),
            fixes: ruleCheck.fixes,
        };
    }

    const submission = {
        schema: "v2r-submission/1",
        projectId: manifest.id,
        round: chosenRound,
        mode: runData.mode ?? "run",
        snapshotDir: snapshotRel,
        programSha256: runData.programSha256 ?? null,
        srcHashes: runData.srcHashes ?? {},
        engine: runData.engine ?? getEngineProvenance(),
        frameIndex: runData.frameIndex ?? (manifest.frames ?? [0])[0] ?? 0,
        resolution: runData.resolution ?? { width: manifest.width, height: manifest.height },
        compliant: true,
        runnable: true,
        submittedAt: new Date().toISOString(),
    };

    const submissionPath = "artifacts/submission.json";
    writeFileSync(resolve(rootDir, submissionPath), `${JSON.stringify(submission, null, 2)}\n`, "utf8");
    return {
        ok: true,
        status: "PASS",
        submissionPath,
        ...submission,
    };
}
