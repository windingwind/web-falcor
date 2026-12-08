import type { ProjectManifest } from "./schema.js";

export interface EngineProvenance {
    readonly packageVersion: string | null;
    readonly gitCommit: string | null;
}

export interface StructuredRunError {
    readonly stage: string;
    readonly code: string;
    readonly text: string;
    readonly hint?: string;
    readonly file?: string;
    readonly line?: number;
    readonly column?: number;
}

export interface SourceSnapshotInfo {
    readonly snapshotDir: string;
    readonly srcHashes: Readonly<Record<string, string>>;
    readonly programSha256: string;
}

export interface SubmitSuccessResult {
    readonly ok: true;
    readonly status: "PASS";
    readonly submissionPath: string;
    readonly schema: "v2r-submission/1";
    readonly projectId: string;
    readonly round: string;
    readonly mode: string;
    readonly snapshotDir: string;
    readonly programSha256: string | null;
    readonly srcHashes: Readonly<Record<string, string>>;
    readonly engine: EngineProvenance;
    readonly frameIndex: number;
    readonly resolution: { readonly width: number; readonly height: number };
    readonly compliant: true;
    readonly runnable: true;
    readonly submittedAt: string;
}

export interface SubmitFailureResult {
    readonly ok: false;
    readonly status: "FAIL";
    readonly error: string;
    readonly errors: readonly string[];
    readonly structuredErrors: readonly StructuredRunError[];
    readonly fixes: readonly string[];
}

export type SubmitResult = SubmitSuccessResult | SubmitFailureResult;

export declare function sha256Buffer(buf: Uint8Array): string;
export declare function getEngineProvenance(): EngineProvenance;
export declare function makeStructuredError(stage: string, text: string, explicitCode?: string): StructuredRunError;
export declare function writeSourceSnapshot(rootDir: string, roundDir: string, roundRelDir: string): SourceSnapshotInfo;
export declare function verifySnapshotHashes(snapshotAbs: string, srcHashes: Readonly<Record<string, string>>): string[];
export declare function submitRound(rootDir: string, manifest: ProjectManifest, roundName?: string): Promise<SubmitResult>;
