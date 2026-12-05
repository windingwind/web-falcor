/**
 * A221 receipt fix: PaperOverlay `relief` keeps the pre-A221 domain. Any finite value is accepted and execute() clamps it to
 * [0, kMaxPaperRelief] (documented, and pinned by the GPU test PaperOverlay.reliefScalesTheReliefTerm). Non-finite values are rejected.
 */
import { describe, expect, it } from "vitest";
import { Properties, createPass, type Device } from "@web-falcor/falcor";
import "../src/index.js";

const kStubDevice = { createSampler: () => ({}) } as unknown as Device;
const make = (props: Record<string, unknown>) => createPass(kStubDevice, "PaperOverlay", new Properties(props));

describe("PaperOverlay relief domain", () => {
    it.each([-3, 0, 1, 6, 10, 1e9])("accepts relief %s and reports it back", (relief) => {
        expect(make({ relief }).getProperties().toJSON()["relief"]).toBe(relief);
    });
    it.each([NaN, Infinity, -Infinity, "2", null])("rejects non-numeric or non-finite relief %s", (relief) => {
        expect(() => make({ relief })).toThrow(/relief/);
    });
});
