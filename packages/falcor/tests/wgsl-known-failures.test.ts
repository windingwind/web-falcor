/**
 * A253: known-WGSL-failure classification (pure, no Dawn). The Dawn controls live in tests/wgsl-dawn/ (npm run test:wgsl).
 */

import { describe, expect, it } from "vitest";
import { classifyWgslErrors, normaliseWgslMessage, type KnownWgslFailure } from "./helpers/wgsl-known-failures.js";

describe("known WGSL failures (classifyWgslErrors)", () => {
    const entry = (over: Partial<KnownWgslFailure> = {}): KnownWgslFailure => ({
        program: "A.cs.slang:main",
        message: "texture_storage_Nd<rNfloat, read_write> cannot be used as an element type of an array",
        owner: "uni-engine",
        reason: "by design",
        expires: null,
        ...over,
    });
    const found = (error: string, ds = 1) => ({ program: "A.cs.slang:main", defineSet: ds, error });
    const arrayError = "12:3 texture_storage_2d<r32float, read_write> cannot be used as an element type of an array";

    it("normalises line numbers and digits", () => {
        expect(normaliseWgslMessage(arrayError)).toBe(entry().message);
    });
    it("a listed error is accepted, whatever the define set", () => {
        expect(classifyWgslErrors([found(arrayError, 313), found(arrayError, 315)], [entry()], "2026-12-05")).toEqual({ unexpected: [], stale: [], expired: [] });
    });
    it("an error that is not listed is unexpected, with its program, define set and text", () => {
        const r = classifyWgslErrors([found("4:1 no matching call to 'textureLoad(...)'", 7)], [], "2026-12-05");
        expect(r.unexpected).toEqual(["A.cs.slang:main [define set 7]: 4:1 no matching call to 'textureLoad(...)'"]);
    });
    it("the same message in another program is unexpected", () => {
        const other = { program: "B.cs.slang:main", defineSet: 1, error: arrayError };
        expect(classifyWgslErrors([other], [entry()], "2026-12-05").unexpected).toHaveLength(1);
    });
    it("a listed entry that no longer fails is stale", () => {
        const r = classifyWgslErrors([], [entry()], "2026-12-05");
        expect(r.stale).toEqual(["A.cs.slang:main: 'texture_storage_Nd<rNfloat, read_write> cannot be used as an element type of an array' no longer fails (owner uni-engine): remove the entry"]);
    });
    it("an entry past its expiry fails, one on its expiry day does not", () => {
        expect(classifyWgslErrors([found(arrayError)], [entry({ expires: "2026-12-01" })], "2026-12-05").expired).toHaveLength(1);
        expect(classifyWgslErrors([found(arrayError)], [entry({ expires: "2026-12-05" })], "2026-12-05").expired).toEqual([]);
    });
});
