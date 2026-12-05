import { readFileSync } from "node:fs";
import { expect, it } from "vitest";

const kDirectionFile = new URL("../shaders/WebFalcor/Overrides/Utils/Sampling/SobolDirections.slangh", import.meta.url);

it("expands the first and last Joe–Kuo D(6) primitive polynomial rows", () => {
    const columns = [...readFileSync(kDirectionFile, "utf8").matchAll(/0x([0-9a-f]{8})u/g)]
        .map(match => Number.parseInt(match[1]!, 16));
    expect(columns).toHaveLength(64 * 32);
    // Axis 1 is the base-2 radical inverse. Axes 2 and 64 use the pinned
    // new-joe-kuo-6.21201 primitive polynomial coefficients and odd seeds.
    expect(columns.slice(0, 32)).toEqual(Array.from({ length: 32 }, (_, bit) => 2 ** (31 - bit)));
    for (const { axis, coefficients, initial } of [
        { axis: 2, coefficients: 0, initial: [1] },
        { axis: 64, coefficients: 62, initial: [1, 1, 3, 13, 25, 47, 39, 87, 257] },
    ]) {
        const degree = initial.length;
        const expected = initial.map((value, bit) => value * 2 ** (31 - bit));
        for (let bit = degree; bit < 32; bit++) {
            const previous = expected[bit - degree]!;
            let next = previous ^ (previous >>> degree);
            for (let term = 1; term < degree; term++) {
                if ((coefficients & (1 << (degree - 1 - term))) !== 0) next ^= expected[bit - term]!;
            }
            expected.push(next >>> 0);
        }
        expect(columns.slice((axis - 1) * 32, axis * 32)).toEqual(expected);
    }
});
