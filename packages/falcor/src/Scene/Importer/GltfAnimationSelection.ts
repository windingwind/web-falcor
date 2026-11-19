/** Import-time glTF clip selection, separate from the existing channel evaluator. */

/** Omitted preserves legacy all-clips import; null imports the bind pose only. */
export type GltfAnimationSelection = string | number | null;

/** Minimal metadata needed to choose a clip without reading channel buffers. */
export interface GltfAnimationInfo {
    readonly name?: string;
}

/**
 * Select exactly one clip by its declaration index or unique name. Requiring a
 * unique name avoids choosing differently when an exporter reorders duplicates.
 */
export function selectGltfAnimationIndices(
    clips: readonly GltfAnimationInfo[],
    selection: GltfAnimationSelection | undefined,
): readonly number[] {
    if (selection === undefined) return clips.map((_, index) => index);
    if (selection === null) return [];
    if (typeof selection === "number") {
        if (!Number.isSafeInteger(selection) || selection < 0 || selection >= clips.length) {
            throw new Error("glTF animationClip index is outside the document's animation list");
        }
        return [selection];
    }
    if (typeof selection !== "string") throw new Error("glTF animationClip must be an index, a unique name or null");
    const matches = clips.flatMap((clip, index) => (clip.name === selection ? [index] : []));
    if (matches.length !== 1) throw new Error(`glTF animationClip '${selection}' must match exactly one animation`);
    return matches;
}
