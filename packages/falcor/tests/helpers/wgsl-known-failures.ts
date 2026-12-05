/**
 * A253: known Tint errors, kept in fixtures/wgsl-known-failures.json. An error not in the list fails the check; a listed
 * entry that no longer fails ALSO fails it (stale), so the list can only shrink. Entries carry an owner and a reason, and an
 * optional expiry date (YYYY-MM-DD, like the land.sh rows): past it, the entry fails the check too.
 */

export interface KnownWgslFailure {
    /** Program label (file:entry points), as the check prints it. */
    program: string;
    /** The first Tint error line without its "line:col " prefix, digits normalised to N. */
    message: string;
    owner: string;
    reason: string;
    expires: string | null;
}

export interface FoundWgslError {
    program: string;
    defineSet: number;
    /** "line:col message" as the validator returns it. */
    error: string;
}

export const normaliseWgslMessage = (error: string): string => error.replace(/^\d+:\d+\s+/, "").replace(/\d+/g, "N");

export function classifyWgslErrors(
    found: readonly FoundWgslError[],
    known: readonly KnownWgslFailure[],
    today: string,
): { unexpected: string[]; stale: string[]; expired: string[] } {
    const key = (program: string, message: string) => `${program}\u0000${message}`;
    const knownKeys = new Set(known.map((k) => key(k.program, k.message)));
    const seen = new Set<string>();
    const unexpected: string[] = [];
    for (const f of found) {
        const m = normaliseWgslMessage(f.error);
        const k = key(f.program, m);
        if (knownKeys.has(k)) seen.add(k);
        else unexpected.push(`${f.program} [define set ${f.defineSet}]: ${f.error}`);
    }
    const stale = known.filter((k) => !seen.has(key(k.program, k.message))).map((k) => `${k.program}: '${k.message}' no longer fails (owner ${k.owner}): remove the entry`);
    const expired = known.filter((k) => k.expires !== null && k.expires < today).map((k) => `${k.program}: '${k.message}' expired ${k.expires} (owner ${k.owner}, ${k.reason})`);
    return { unexpected, stale, expired };
}
