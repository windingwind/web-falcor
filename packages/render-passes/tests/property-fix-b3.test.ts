/**
 * A221 review fix B3: AccumulatePass.setProperties has the same side effects as the renderUI handlers
 * (precision/format rebuild the kernel, size/format recompile the graph, enabled/maxFrameCount/overflowMode/precision reset).
 */

import { describe, expect, it, vi } from "vitest";
import { Properties, createPass, type PropertyValue } from "@web-falcor/falcor";
import { AccumulatePass } from "../src/AccumulatePass/AccumulatePass.js";
import { kStubDevice } from "./helpers/propertyContract.js";

const make = (props: Record<string, PropertyValue> = {}) => createPass(kStubDevice, "AccumulatePass", new Properties(props)) as AccumulatePass;
const set = (pass: AccumulatePass, props: Record<string, PropertyValue>) => pass.setProperties(new Properties(props));
const SENTINEL = {} as never;

function spied(props: Record<string, PropertyValue> = {}) {
    const pass = make(props);
    const recompile = vi.spyOn(pass, "requestRecompile");
    const reset = vi.spyOn(pass, "reset");
    (pass as unknown as { pass: unknown }).pass = SENTINEL;
    const kernel = () => (pass as unknown as { pass: unknown }).pass;
    return { pass, recompile, reset, kernel };
}

describe("A221 B3 AccumulatePass setProperties side effects", () => {
    it("precisionMode change nulls the kernel and resets, without recompiling", () => {
        const { pass, recompile, reset, kernel } = spied();
        set(pass, { precisionMode: "SingleCompensated" });
        expect(kernel()).toBeNull();
        expect(reset).toHaveBeenCalledTimes(1);
        expect(recompile).not.toHaveBeenCalled();
    });

    it("outputSize change requests a recompile only", () => {
        const { pass, recompile, reset, kernel } = spied();
        set(pass, { outputSize: "Half" });
        expect(recompile).toHaveBeenCalledTimes(1);
        expect(reset).not.toHaveBeenCalled();
        expect(kernel()).toBe(SENTINEL);
    });

    it("fixedOutputSize change requests a recompile", () => {
        const { pass, recompile } = spied({ outputSize: "Fixed" });
        recompile.mockClear();
        set(pass, { outputSize: "Fixed", fixedOutputSize: [64, 32] });
        expect(recompile).toHaveBeenCalledTimes(1);
    });

    it("outputFormat change requests a recompile and nulls the kernel", () => {
        const { pass, recompile, kernel } = spied();
        set(pass, { outputFormat: "RGBA16Float" });
        expect(recompile).toHaveBeenCalledTimes(1);
        expect(kernel()).toBeNull();
    });

    it.each([
        ["enabled", { enabled: false }],
        ["maxFrameCount", { maxFrameCount: 8 }],
        ["overflowMode", { overflowMode: "EMA" }],
    ] as const)("%s change resets without recompiling or rebuilding", (_name, props) => {
        const { pass, recompile, reset, kernel } = spied();
        set(pass, props as Record<string, PropertyValue>);
        expect(reset).toHaveBeenCalledTimes(1);
        expect(recompile).not.toHaveBeenCalled();
        expect(kernel()).toBe(SENTINEL);
    });

    it("an update that changes nothing has no side effect (autoReset alone included)", () => {
        const { pass, recompile, reset, kernel } = spied();
        set(pass, {});
        set(pass, { autoReset: false });
        expect(reset).not.toHaveBeenCalled();
        expect(recompile).not.toHaveBeenCalled();
        expect(kernel()).toBe(SENTINEL);
    });

    it("a rejected update has no side effect", () => {
        const { pass, recompile, reset, kernel } = spied();
        expect(() => set(pass, { precisionMode: "SingleCompensated", bogus: 1 })).toThrow();
        expect(reset).not.toHaveBeenCalled();
        expect(recompile).not.toHaveBeenCalled();
        expect(kernel()).toBe(SENTINEL);
    });
});
