import type { StructuredRunError } from "./artifacts.mjs";
import type { CardShortcutResult } from "./library.js";

export declare const skillNames: readonly string[];
export declare function readLibraryPass(root: string, type: string): CardShortcutResult;
export declare function addFixHints(errors: readonly StructuredRunError[], sourcePaths: readonly string[]): StructuredRunError[];
export interface SkillAttachment {
    readonly name: string;
    readonly content: string;
}
export declare function attachSkills(root: string, errors: readonly StructuredRunError[], currentRound: string): SkillAttachment[];
