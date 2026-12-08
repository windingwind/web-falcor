/**
 * D146 unified harness tools: `edit files`, `run` artifact recorder, and `look`.
 *
 * Standing rules (A432):
 *  - `look` NEVER computes any comparison metric (L1, PSNR, diff) against `refs/`.
 *    It inspects own artifacts + previews (with own-output stats only) and `refs/` (view-only metadata).
 *  - `editableScope` is a pure mechanism from `project.json` (no hard-coded tier -> scope mapping).
 */
import { createHash } from "node:crypto";
import { appendFileSync, existsSync, mkdirSync, readdirSync, readFileSync, statSync, writeFileSync } from "node:fs";
import { dirname, relative, resolve } from "node:path";
import {
    readCardShortcut,
    readSkillShortcut,
    type CardShortcutResult,
    type SkillShortcutResult,
} from "./library.js";
import { addFixHints, attachSkills, readLibraryPass, type SkillAttachment } from "./guidance.mjs";
import { type CropRect } from "./png-codec.mjs";
import { cropPng, computeOwnImageStats, decodePngToRgba8, encodeRgbaFloatToPng, type OwnImageStats } from "./png.js";
import { parseProjectManifest, type ProjectManifest } from "./schema.js";
import { pictureChecks, pictureWarnings, type PictureWarning } from "./picture-checks.mjs";
import {
    getEngineProvenance,
    submitRound,
    writeSourceSnapshot,
    type EngineProvenance,
    type StructuredRunError,
    type SubmitResult,
} from "./artifacts.mjs";
import {
    checkProjectRules,
    checkWritePermission,
    isAgentHiddenPath,
    normalizeProjectRelPath,
    type GraphTopologySnapshot,
    type ProjectRuleCheckResult,
} from "./rules.mjs";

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

export interface LookOptions {
    readonly crop?: CropRect;
    /** Attach base64-encoded PNG data for API-called vision models. */
    readonly attachImage?: boolean;
    /** Optional tool call ID recorded in `artifacts/look-log.jsonl`. */
    readonly toolCallId?: string;
    /** Append a delivery record to `artifacts/look-log.jsonl` (defaults to `Boolean(attachImage)`). */
    readonly recordLog?: boolean;
}

export interface LookImageAttachment {
    readonly mediaType: "image/png";
    readonly encoding: "base64";
    readonly data: string;
    readonly width: number;
    readonly height: number;
    readonly byteLength: number;
    readonly sha256: string;
}

export interface LookDeliveryRecord {
    readonly timestamp: string;
    readonly path: string;
    readonly kind: "artifact" | "ref";
    readonly attached: boolean;
    readonly width: number;
    readonly height: number;
    readonly byteLength: number;
    readonly sha256: string;
    readonly toolCallId?: string;
}

export interface LookArtifactResult {
    readonly ok: true;
    readonly kind: "artifact";
    readonly path: string;
    readonly absolutePath: string;
    readonly width: number;
    readonly height: number;
    readonly stats: OwnImageStats;
    readonly delivery?: LookDeliveryRecord;
    readonly image?: LookImageAttachment;
}

export interface LookRefResult {
    readonly ok: true;
    readonly kind: "ref";
    readonly path: string;
    readonly absolutePath: string;
    readonly width: number;
    readonly height: number;
    readonly delivery?: LookDeliveryRecord;
    readonly image?: LookImageAttachment;
}

export interface LookErrorResult {
    readonly ok: false;
    readonly error: string;
}

export type LookResult = LookArtifactResult | LookRefResult | LookErrorResult;

export interface ApiChatMessage {
    readonly role: "tool" | "user";
    readonly tool_call_id?: string;
    readonly content:
        | string
        | readonly (
              | { readonly type: "text"; readonly text: string }
              | { readonly type: "image_url"; readonly image_url: { readonly url: string } }
          )[];
}

/**
 * Formats a `look` result into OpenAI-compatible API messages (reusing `eng/v2rh/loop/context.py`'s
 * convention: tool messages carry text/JSON only; attached images follow in a `user` multimodal
 * message so every vision chat template handles them reliably).
 */
export function buildApiLookMessages(toolCallId: string, result: LookResult): ApiChatMessage[] {
    if (!result.ok) {
        return [{ role: "tool", tool_call_id: toolCallId, content: JSON.stringify(result) }];
    }
    const { image, ...metadata } = result;
    const toolMsg: ApiChatMessage = {
        role: "tool",
        tool_call_id: toolCallId,
        content: JSON.stringify(metadata),
    };
    if (!image) return [toolMsg];
    const userMsg: ApiChatMessage = {
        role: "user",
        content: [
            {
                type: "text",
                text: `image of tool call ${toolCallId}: ${result.path} (${image.width}x${image.height}, ${image.byteLength} bytes, sha256:${image.sha256.slice(0, 12)})`,
            },
            {
                type: "image_url",
                image_url: { url: `data:${image.mediaType};base64,${image.data}` },
            },
        ],
    };
    return [toolMsg, userMsg];
}

export interface RunArtifactOutput {
    readonly name: string;
    readonly width: number;
    readonly height: number;
    readonly rgba: Float32Array;
}

export interface RunArtifactSummary {
    readonly schema: "v2r-run/1";
    readonly roundDir: string;
    readonly roundName: string;
    readonly mode: "run" | "preview";
    readonly ok: boolean;
    readonly compliant: boolean;
    readonly runnable: boolean;
    readonly wallMs: number;
    readonly snapshotDir: string;
    readonly srcHashes: Readonly<Record<string, string>>;
    readonly programSha256: string;
    readonly engine: EngineProvenance;
    readonly frameIndex: number;
    readonly frameRate: number;
    readonly resolution: { readonly width: number; readonly height: number };
    /** A471: graph executions per output frame. */
    readonly accumulate: number;
    /** A471: the frame sequence of a `--frames a..b` run (null for a single frame). */
    readonly sequence: unknown;
    /** A471: black / over-exposed / NaN pictures among the outputs (they never change `ok`). */
    readonly warnings: readonly PictureWarning[];
    readonly outputs: readonly { readonly name: string; readonly path: string; readonly stats: OwnImageStats }[];
    readonly inspect: readonly { readonly name: string; readonly path: string; readonly stats: OwnImageStats }[];
    readonly logs: readonly string[];
    readonly errors: readonly string[];
    readonly structuredErrors: readonly StructuredRunError[];
    readonly skills: readonly SkillAttachment[];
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
                if (item.name.startsWith(".")) continue;
                const abs = resolve(dir, item.name);
                if (item.isDirectory()) {
                    walk(abs);
                } else if (item.isFile()) {
                    const rel = relative(this.rootDir, abs).replace(/\\/g, "/");
                    if (isAgentHiddenPath(rel)) continue;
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
        if (isAgentHiddenPath(norm)) {
            throw new Error(`Access denied: '${norm}' is a held-out or answer path and cannot be read by the agent.`);
        }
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
        const check = await checkProjectRules(this.rootDir, this.manifest, {
            fileOverrides: { [norm]: content },
            baseline: this.mBaselineTopology,
            ...(this.mTopologyValidator ? { topologyValidator: this.mTopologyValidator } : {}),
        });
        if (!check.ok) {
            return { ok: false, status: "FAIL", path: norm, errors: check.errors, fixes: check.fixes };
        }

        mkdirSync(dirname(abs), { recursive: true });
        writeFileSync(abs, content, "utf8");
        return { ok: true, status: "PASS", path: norm, errors: [], fixes: [] };
    }

    /** Runs the unified project rule check on the current on-disk workspace (used by `run` and `submit`). */
    checkRules(): Promise<ProjectRuleCheckResult> {
        return checkProjectRules(this.rootDir, this.manifest, {
            baseline: this.mBaselineTopology,
            ...(this.mTopologyValidator ? { topologyValidator: this.mTopologyValidator } : {}),
        });
    }

    /** Submits a compliant runnable round snapshot (default: last compliant runnable `rNN`). */
    submit(roundName?: string): Promise<SubmitResult> {
        return submitRound(this.rootDir, this.manifest, roundName);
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

    /** Thin `card <Type>` shortcut reading from the read-only `library/cards/` directory. */
    card(passType: string): CardShortcutResult {
        return readCardShortcut(this.rootDir, passType);
    }

    readPass(passType: string): CardShortcutResult {
        return readLibraryPass(this.rootDir, passType);
    }

    /** Thin `skill [name]` shortcut listing or reading docs from the read-only `library/` directory. */
    skill(name?: string): SkillShortcutResult {
        return readSkillShortcut(this.rootDir, name);
    }

    /**
     * `look` tool: views own artifacts/previews (`artifacts/...`) or reference images (`refs/...`).
     *
     * Standing rule (A432): NEVER computes any metric against `refs/` (no L1, no diff, no PSNR).
     * Returns own-output stats for `artifacts/` only, and view-only metadata for `refs/`.
     * When `options.attachImage` is true (API-called models), attaches base64 PNG data and logs
     * what was sent (path, dimensions, byteLength, sha256) to `artifacts/look-log.jsonl`.
     */
    look(relPath: string, options?: LookOptions): LookResult {
        let norm: string;
        let abs: string;
        try {
            ({ norm, abs } = this.resolveSafe(relPath));
        } catch (e) {
            return { ok: false, error: String(e instanceof Error ? e.message : e) };
        }
        if (isAgentHiddenPath(norm)) {
            return {
                ok: false,
                error: `Access denied: '${norm}' is a held-out or answer path and cannot be inspected by the agent.`,
            };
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

        const original = readFileSync(abs);
        let decoded: ReturnType<typeof decodePngToRgba8> | ReturnType<typeof cropPng>;
        try {
            decoded = options?.crop ? cropPng(original, options.crop) : decodePngToRgba8(original);
        } catch (e) {
            return { ok: false, error: String(e instanceof Error ? e.message : e) };
        }
        const pngBytes = "bytes" in decoded ? decoded.bytes : original;
        const attached = Boolean(options?.attachImage);
        const shouldLog = options?.recordLog ?? attached;
        let delivery: LookDeliveryRecord | undefined;
        let image: LookImageAttachment | undefined;
        if (attached || shouldLog) {
            const sha256 = createHash("sha256").update(pngBytes).digest("hex");
            delivery = {
                timestamp: new Date().toISOString(),
                path: norm,
                kind: isRef ? "ref" : "artifact",
                attached,
                width: decoded.width,
                height: decoded.height,
                byteLength: pngBytes.byteLength,
                sha256,
                ...(options?.toolCallId ? { toolCallId: options.toolCallId } : {}),
            };
            if (attached) {
                image = {
                    mediaType: "image/png",
                    encoding: "base64",
                    data: pngBytes.toString("base64"),
                    width: decoded.width,
                    height: decoded.height,
                    byteLength: pngBytes.byteLength,
                    sha256,
                };
            }
            if (shouldLog) {
                const artifactsRoot = resolve(this.rootDir, "artifacts");
                mkdirSync(artifactsRoot, { recursive: true });
                appendFileSync(resolve(artifactsRoot, "look-log.jsonl"), `${JSON.stringify(delivery)}\n`, "utf8");
            }
        }

        if (isRef) {
            // Strictly view-only metadata: no pixel statistics or comparison metrics against refs/.
            return {
                ok: true,
                kind: "ref",
                path: norm,
                absolutePath: abs,
                width: decoded.width,
                height: decoded.height,
                ...(delivery ? { delivery } : {}),
                ...(image ? { image } : {}),
            };
        }

        // A460: prefer pre-conversion float32 stats recorded in sibling run.json so NaN/Inf pixels
        // clamped to black in the 8-bit PNG are still reported accurately by look.
        const recordedStats = options?.crop ? undefined : this.lookupRecordedArtifactStats(norm, abs);

        return {
            ok: true,
            kind: "artifact",
            path: norm,
            absolutePath: abs,
            width: decoded.width,
            height: decoded.height,
            stats: recordedStats ?? computeOwnImageStats(decoded.data, decoded.width, decoded.height),
            ...(delivery ? { delivery } : {}),
            ...(image ? { image } : {}),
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

    /** Persists one `run` round under `artifacts/rNN/` (src snapshot + PNGs + `run.json`, own stats only). */
    recordRunArtifacts(params: {
        ok: boolean;
        wallMs: number;
        outputs: readonly RunArtifactOutput[];
        inspect?: readonly RunArtifactOutput[];
        logs?: readonly string[];
        errors?: readonly string[];
        structuredErrors?: readonly StructuredRunError[];
        compliant?: boolean;
        mode?: "run" | "preview";
        frameIndex?: number;
        width?: number;
        height?: number;
        accumulate?: number;
        sequence?: unknown;
    }): RunArtifactSummary {
        const artifactsRoot = resolve(this.rootDir, "artifacts");
        mkdirSync(artifactsRoot, { recursive: true });
        const mode = params.mode ?? "run";
        const prefix = mode === "preview" ? "preview_" : "r";
        const rx = mode === "preview" ? /^preview_(\d+)$/ : /^r(\d+)$/;
        const existing = readdirSync(artifactsRoot).filter((d) => rx.test(d));
        const nextIdx = existing.length === 0 ? 0 : Math.max(...existing.map((d) => Number(rx.exec(d)![1]))) + 1;
        const roundName = `${prefix}${String(nextIdx).padStart(2, "0")}`;
        const roundDir = resolve(artifactsRoot, roundName);
        mkdirSync(roundDir, { recursive: true });

        const snap = writeSourceSnapshot(this.rootDir, roundDir, `artifacts/${roundName}`);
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

        const warnings = params.outputs.flatMap((o) => pictureWarnings(o.name, pictureChecks(o.rgba, o.width, o.height), undefined));
        const compliant = params.compliant === true;
        const structuredErrors = addFixHints(params.structuredErrors ?? [], Object.keys(snap.srcHashes));
        const summary: RunArtifactSummary = {
            schema: "v2r-run/1",
            roundDir: `artifacts/${roundName}`,
            roundName,
            mode,
            ok: params.ok,
            compliant,
            runnable: Boolean(params.ok && compliant),
            wallMs: params.wallMs,
            snapshotDir: snap.snapshotDir,
            srcHashes: snap.srcHashes,
            programSha256: snap.programSha256,
            engine: getEngineProvenance(),
            frameIndex: params.frameIndex ?? (this.manifest.frames[0] ?? 0),
            frameRate: this.manifest.frameRate,
            resolution: {
                width: params.width ?? this.manifest.width,
                height: params.height ?? this.manifest.height,
            },
            accumulate: params.accumulate ?? 1,
            sequence: params.sequence ?? null,
            warnings,
            outputs: savedOutputs,
            inspect: savedInspect,
            logs: params.logs ?? [],
            errors: params.errors ?? [],
            structuredErrors,
            skills: attachSkills(this.rootDir, structuredErrors, roundName),
        };

        writeFileSync(resolve(roundDir, "run.json"), `${JSON.stringify(summary, null, 2)}\n`, "utf8");
        return summary;
    }
}
