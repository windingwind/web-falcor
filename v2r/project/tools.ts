/**
 * D146 unified harness tools: `edit files`, `run` artifact recorder, and `look`.
 *
 * Standing rules (A432):
 *  - `look` NEVER computes any comparison metric (L1, PSNR, diff) against `refs/`.
 *    It inspects own artifacts + previews (with own-output stats only) and `refs/` (view-only metadata).
 *  - `editableScope` is a pure mechanism from `project.json` (no hard-coded tier -> scope mapping).
 */
import { existsSync, mkdirSync, readdirSync, readFileSync, statSync, writeFileSync } from "node:fs";
import { dirname, relative, resolve } from "node:path";
import { computeOwnImageStats, decodePngToRgba8, encodeRgbaFloatToPng, type OwnImageStats } from "./png.js";
import { parseProjectManifest, type ProjectManifest } from "./schema.js";
import {
    checkTypeScriptSource,
    checkWritePermission,
    normalizeProjectRelPath,
    verifyParamsOnlyTopology,
    type CheckResult,
    type GraphTopologySnapshot,
} from "./scope.js";

export interface FileEntry {
    readonly path: string;
    readonly writable: boolean;
    readonly sizeBytes: number;
}

export interface EditToolResult {
    readonly ok: boolean;
    readonly status: "PASS" | "FAIL";
    readonly path: string;
    readonly errors: readonly string[];
    readonly fixes: readonly string[];
}

export interface LookArtifactResult {
    readonly ok: true;
    readonly kind: "artifact";
    readonly path: string;
    readonly absolutePath: string;
    readonly width: number;
    readonly height: number;
    readonly stats: OwnImageStats;
}

export interface LookRefResult {
    readonly ok: true;
    readonly kind: "ref";
    readonly path: string;
    readonly absolutePath: string;
    readonly width: number;
    readonly height: number;
}

export interface LookErrorResult {
    readonly ok: false;
    readonly error: string;
}

export type LookResult = LookArtifactResult | LookRefResult | LookErrorResult;

export interface RunArtifactOutput {
    readonly name: string;
    readonly width: number;
    readonly height: number;
    readonly rgba: Float32Array;
}

export interface RunArtifactSummary {
    readonly roundDir: string;
    readonly roundName: string;
    readonly ok: boolean;
    readonly wallMs: number;
    readonly outputs: readonly { readonly name: string; readonly path: string; readonly stats: OwnImageStats }[];
    readonly inspect: readonly { readonly name: string; readonly path: string; readonly stats: OwnImageStats }[];
    readonly logs: readonly string[];
    readonly errors: readonly string[];
}

export type GraphTopologyValidator = (graphSource: string) => Promise<GraphTopologySnapshot> | GraphTopologySnapshot;

export class ProjectWorkspace {
    readonly rootDir: string;
    readonly manifest: ProjectManifest;
    private mBaselineTopology: GraphTopologySnapshot | null = null;
    private mTopologyValidator: GraphTopologyValidator | null = null;

    constructor(projectDir: string) {
        this.rootDir = resolve(projectDir);
        const manifestPath = resolve(this.rootDir, "project.json");
        if (!existsSync(manifestPath)) {
            throw new Error(`ProjectWorkspace: missing project.json in '${this.rootDir}'`);
        }
        const raw = JSON.parse(readFileSync(manifestPath, "utf8")) as unknown;
        this.manifest = parseProjectManifest(raw);
    }

    /** Registers a baseline topology snapshot + validator for `params_only` write-time checks. */
    setParamsOnlyValidator(baseline: GraphTopologySnapshot, validator: GraphTopologyValidator): void {
        this.mBaselineTopology = baseline;
        this.mTopologyValidator = validator;
    }

    private resolveSafe(relPath: string): { norm: string; abs: string } {
        const norm = normalizeProjectRelPath(relPath);
        const abs = resolve(this.rootDir, norm);
        const relCheck = relative(this.rootDir, abs);
        if (relCheck.startsWith("..") || relCheck.startsWith("/")) {
            throw new Error(`Path escapes project root: '${relPath}'`);
        }
        return { norm, abs };
    }

    listFiles(subdir?: string): FileEntry[] {
        const startDir = subdir ? this.resolveSafe(subdir).abs : this.rootDir;
        if (!existsSync(startDir)) return [];
        const entries: FileEntry[] = [];
        const walk = (dir: string) => {
            for (const item of readdirSync(dir, { withFileTypes: true })) {
                const abs = resolve(dir, item.name);
                if (item.isDirectory()) {
                    walk(abs);
                } else if (item.isFile()) {
                    const rel = relative(this.rootDir, abs).replace(/\\/g, "/");
                    const perm = checkWritePermission(rel, this.manifest.editableScope);
                    entries.push({
                        path: rel,
                        writable: perm.ok,
                        sizeBytes: statSync(abs).size,
                    });
                }
            }
        };
        walk(startDir);
        return entries.sort((a, b) => a.path.localeCompare(b.path));
    }

    readFile(relPath: string): string {
        const { norm, abs } = this.resolveSafe(relPath);
        if (/\.(png|jpg|jpeg|webp|exr|hdr|glb)$/i.test(norm)) {
            throw new Error(`'${norm}' is a binary asset; use the 'look' tool for images under artifacts/ or refs/.`);
        }
        if (!existsSync(abs)) {
            throw new Error(`File not found: '${norm}'`);
        }
        return readFileSync(abs, "utf8");
    }

    async writeFile(relPath: string, content: string): Promise<EditToolResult> {
        const perm = checkWritePermission(relPath, this.manifest.editableScope);
        if (!perm.ok) {
            return { ok: false, status: "FAIL", path: relPath, errors: perm.errors, fixes: perm.fixes };
        }
        const { norm, abs } = this.resolveSafe(relPath);

        if (norm.endsWith(".ts")) {
            const staticCheck = checkTypeScriptSource(norm, content, this.manifest.editableScope);
            if (!staticCheck.ok) {
                return { ok: false, status: "FAIL", path: norm, errors: staticCheck.errors, fixes: staticCheck.fixes };
            }
        }

        if (norm === "graph.ts" && this.manifest.editableScope.mode === "params_only" && this.mBaselineTopology && this.mTopologyValidator) {
            let candidate: GraphTopologySnapshot;
            try {
                candidate = await this.mTopologyValidator(content);
            } catch (e) {
                return {
                    ok: false,
                    status: "FAIL",
                    path: norm,
                    errors: [`graph.ts failed validation: ${String(e instanceof Error ? e.message : e)}`],
                    fixes: ["Fix the TypeScript or pass-property error in graph.ts and retry."],
                };
            }
            const topoCheck: CheckResult = verifyParamsOnlyTopology(
                this.mBaselineTopology,
                candidate,
                this.manifest.editableScope.editablePassIds,
            );
            if (!topoCheck.ok) {
                return { ok: false, status: "FAIL", path: norm, errors: topoCheck.errors, fixes: topoCheck.fixes };
            }
        }

        mkdirSync(dirname(abs), { recursive: true });
        writeFileSync(abs, content, "utf8");
        return { ok: true, status: "PASS", path: norm, errors: [], fixes: [] };
    }

    async editFile(relPath: string, target: string, replacement: string): Promise<EditToolResult> {
        const perm = checkWritePermission(relPath, this.manifest.editableScope);
        if (!perm.ok) {
            return { ok: false, status: "FAIL", path: relPath, errors: perm.errors, fixes: perm.fixes };
        }
        const { norm, abs } = this.resolveSafe(relPath);
        if (!existsSync(abs)) {
            return {
                ok: false,
                status: "FAIL",
                path: norm,
                errors: [`Cannot edit missing file '${norm}'.`],
                fixes: ["Use writeFile to create a new file, or check the path with listFiles."],
            };
        }
        const current = readFileSync(abs, "utf8");
        if (!current.includes(target)) {
            return {
                ok: false,
                status: "FAIL",
                path: norm,
                errors: [`Target snippet not found in '${norm}'.`],
                fixes: ["Read the file first and supply an exact matching target string."],
            };
        }
        const updated = current.replace(target, () => replacement);
        return this.writeFile(norm, updated);
    }

    /**
     * `look` tool: views own artifacts/previews (`artifacts/...`) or reference images (`refs/...`).
     *
     * Standing rule (A432): NEVER computes any metric against `refs/` (no L1, no diff, no PSNR).
     * Returns own-output stats for `artifacts/` only, and view-only metadata for `refs/`.
     */
    look(relPath: string): LookResult {
        let norm: string;
        let abs: string;
        try {
            ({ norm, abs } = this.resolveSafe(relPath));
        } catch (e) {
            return { ok: false, error: String(e instanceof Error ? e.message : e) };
        }

        const isArtifact = norm.startsWith("artifacts/");
        const isRef = norm.startsWith("refs/");
        if (!isArtifact && !isRef) {
            return {
                ok: false,
                error: `'look' only inspects images under 'artifacts/' or 'refs/', got '${norm}'.`,
            };
        }
        if (!existsSync(abs)) {
            return { ok: false, error: `Image not found: '${norm}'.` };
        }
        if (!norm.toLowerCase().endsWith(".png")) {
            return { ok: false, error: `'look' currently supports PNG images, got '${norm}'.` };
        }

        const decoded = decodePngToRgba8(readFileSync(abs));
        if (isRef) {
            // Strictly view-only metadata: no pixel statistics or comparison metrics against refs/.
            return {
                ok: true,
                kind: "ref",
                path: norm,
                absolutePath: abs,
                width: decoded.width,
                height: decoded.height,
            };
        }

        // A460: prefer pre-conversion float32 stats recorded in sibling run.json so NaN/Inf pixels
        // clamped to black in the 8-bit PNG are still reported accurately by look.
        const recordedStats = this.lookupRecordedArtifactStats(norm, abs);

        return {
            ok: true,
            kind: "artifact",
            path: norm,
            absolutePath: abs,
            width: decoded.width,
            height: decoded.height,
            stats: recordedStats ?? computeOwnImageStats(decoded.data, decoded.width, decoded.height),
        };
    }

    private lookupRecordedArtifactStats(normPath: string, absPath: string): OwnImageStats | null {
        const runJsonPath = resolve(dirname(absPath), "run.json");
        if (!existsSync(runJsonPath)) return null;
        try {
            const parsed = JSON.parse(readFileSync(runJsonPath, "utf8")) as {
                outputs?: readonly { path?: string; stats?: OwnImageStats }[];
                inspect?: readonly { path?: string; stats?: OwnImageStats }[];
            };
            const all = [...(parsed.outputs ?? []), ...(parsed.inspect ?? [])];
            const match = all.find((entry) => entry?.path === normPath && entry.stats);
            return match?.stats ?? null;
        } catch {
            return null;
        }
    }

    /** Persists one `run` round under `artifacts/rNN/` (PNGs + `run.json`, own stats only). */
    recordRunArtifacts(params: {
        ok: boolean;
        wallMs: number;
        outputs: readonly RunArtifactOutput[];
        inspect?: readonly RunArtifactOutput[];
        logs?: readonly string[];
        errors?: readonly string[];
    }): RunArtifactSummary {
        const artifactsRoot = resolve(this.rootDir, "artifacts");
        mkdirSync(artifactsRoot, { recursive: true });
        const existing = readdirSync(artifactsRoot).filter((d) => /^r\d+$/.test(d));
        const nextIdx = existing.length === 0 ? 0 : Math.max(...existing.map((d) => Number(d.slice(1)))) + 1;
        const roundName = `r${String(nextIdx).padStart(2, "0")}`;
        const roundDir = resolve(artifactsRoot, roundName);
        mkdirSync(roundDir, { recursive: true });

        const sanitize = (s: string) => s.replace(/[^A-Za-z0-9._-]/g, "_");

        const savedOutputs = params.outputs.map((o) => {
            const fileName = `output_${sanitize(o.name)}.png`;
            const absPath = resolve(roundDir, fileName);
            writeFileSync(absPath, encodeRgbaFloatToPng(o.rgba, o.width, o.height));
            return {
                name: o.name,
                path: `artifacts/${roundName}/${fileName}`,
                stats: computeOwnImageStats(o.rgba, o.width, o.height),
            };
        });

        const savedInspect = (params.inspect ?? []).map((o) => {
            const fileName = `inspect_${sanitize(o.name)}.png`;
            const absPath = resolve(roundDir, fileName);
            writeFileSync(absPath, encodeRgbaFloatToPng(o.rgba, o.width, o.height));
            return {
                name: o.name,
                path: `artifacts/${roundName}/${fileName}`,
                stats: computeOwnImageStats(o.rgba, o.width, o.height),
            };
        });

        const summary: RunArtifactSummary = {
            roundDir: `artifacts/${roundName}`,
            roundName,
            ok: params.ok,
            wallMs: params.wallMs,
            outputs: savedOutputs,
            inspect: savedInspect,
            logs: params.logs ?? [],
            errors: params.errors ?? [],
        };

        writeFileSync(resolve(roundDir, "run.json"), `${JSON.stringify(summary, null, 2)}\n`, "utf8");
        return summary;
    }
}
