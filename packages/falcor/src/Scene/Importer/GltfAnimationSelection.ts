/** Import-time glTF clip selection, separate from the existing channel evaluator. */

/** Omitted uses Blender/glTF default selection (first non-conflicting clip per target); null imports the bind pose only. */
export type GltfAnimationSelection = string | number | null;

/** Minimal channel target metadata used to detect overlapping animation clips. */
export interface GltfAnimationChannelTargetInfo {
    readonly node?: number;
    readonly path: string;
    readonly extensions?: {
        readonly KHR_animation_pointer?: { readonly pointer?: string };
    };
}

/** Minimal metadata needed to choose a clip without reading channel buffers. */
export interface GltfAnimationInfo {
    readonly name?: string;
    readonly channels?: readonly { readonly target: GltfAnimationChannelTargetInfo }[];
}

function channelTargetKey(target: GltfAnimationChannelTargetInfo): string | null {
    if (target.path === "pointer") {
        const ptr = target.extensions?.KHR_animation_pointer?.pointer;
        return ptr ? `pointer:${ptr}` : null;
    }
    return target.node !== undefined ? `node:${target.node}` : null;
}

/**
 * Select glTF animation clip indices to import (A439: matches Blender 4.4.3 glTF importer semantics).
 *
 * - `selection === undefined`: selects the first clip (`0`) and any subsequent clips whose animated
 *   targets are completely disjoint from already-selected clips. Mutually exclusive clips targeting
 *   the same skeleton/nodes (e.g. `Fly`, `Walk`, `Run`, `Idle Stand`, `Idle Sit`) never overwrite
 *   or corrupt clip 0. When channel metadata is omitted, returns `[0]` (or `[]` if empty).
 * - `selection === null`: imports the static bind pose (`[]`).
 * - `selection` number or string: selects exactly that clip by index or unique name.
 */
export function selectGltfAnimationIndices(
    clips: readonly GltfAnimationInfo[],
    selection: GltfAnimationSelection | undefined,
): readonly number[] {
    if (selection === undefined) {
        if (clips.length === 0) return [];
        const hasChannelInfo = clips.some((c) => c.channels !== undefined);
        if (!hasChannelInfo) return [0];
        const selected: number[] = [];
        const claimedTargets = new Set<string>();
        for (let index = 0; index < clips.length; index++) {
            const channels = clips[index]!.channels ?? [];
            const clipTargets: string[] = [];
            let conflicts = false;
            for (const ch of channels) {
                const key = channelTargetKey(ch.target);
                if (key === null) continue;
                if (claimedTargets.has(key)) {
                    conflicts = true;
                    break;
                }
                clipTargets.push(key);
            }
            if (conflicts) continue;
            selected.push(index);
            for (const key of clipTargets) claimedTargets.add(key);
        }
        return selected;
    }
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
