/**
 * A250: RTXDI's surface data and reservoirs share one uint pool (one storage binding), so the pool must fit the
 * device's binding limit; an oversize frame is a named RuntimeError, not a WebGPU validation error.
 */

import { describe, expect, it } from "vitest";
import { rtxdiPoolLayout } from "../src/Rendering/RTXDI/RTXDI.js";
import { RuntimeError } from "../src/Core/Error.js";

const limits = (n: number) => ({ maxBufferSize: n, maxStorageBufferBindingSize: n });

describe("rtxdiPoolLayout (A250)", () => {
    it("1080p: surface data (2 frames x 8 uints/pixel) then 3 reservoir arrays of 6 uints", () => {
        const l = rtxdiPoolLayout([1920, 1080], limits(2 ** 31 - 1));
        expect(l.reservoirBlockRowPitch).toBe(120 * 256);
        expect(l.reservoirArrayPitch).toBe(120 * 256 * 68); // 1080 / 16 rounds up to 68 block rows
        expect(l.surfaceUints).toBe(2 * 1920 * 1080 * 8);
        expect(l.reservoirUints).toBe(2088960 * 3 * 6);
        expect(l.poolBytes).toBe((l.surfaceUints + l.reservoirUints) * 4);
        expect(l.poolBytes).toBe(283115520);
    });

    it("a pool exactly at the limit passes, one byte over throws a named error with frame size, bytes and limit", () => {
        const bytes = rtxdiPoolLayout([64, 64], limits(2 ** 31 - 1)).poolBytes;
        expect(() => rtxdiPoolLayout([64, 64], limits(bytes))).not.toThrow();
        expect(() => rtxdiPoolLayout([64, 64], limits(bytes - 1))).toThrow(RuntimeError);
        expect(() => rtxdiPoolLayout([64, 64], limits(bytes - 1))).toThrow(
            `RTXDI: a 64x64 frame needs ${bytes} bytes for the surface data and reservoir pool; this device binds at most ${bytes - 1}. Lower the frame size.`,
        );
    });

    it("the smaller of maxBufferSize and maxStorageBufferBindingSize is the limit", () => {
        const bytes = rtxdiPoolLayout([64, 64], limits(2 ** 31 - 1)).poolBytes;
        expect(() => rtxdiPoolLayout([64, 64], { maxBufferSize: 2 ** 31, maxStorageBufferBindingSize: bytes - 1 })).toThrow("binds at most");
        expect(() => rtxdiPoolLayout([64, 64], { maxBufferSize: bytes - 1, maxStorageBufferBindingSize: 2 ** 31 })).toThrow("binds at most");
    });
});
