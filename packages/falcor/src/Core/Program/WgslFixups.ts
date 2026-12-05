import { parenthesizeNegations } from "./SlangCompiler.js";

/**
 * Post-emission WGSL fixups for known Slang emission defects:
 * - '@interpolate' is only valid on IO members with '@location'; Slang keeps it
 *   on internal copies of varying structs (Tint rejects them);
 * - conversely, integral entry-IO varyings lose their required
 *   '@interpolate(flat)' in the flattened IO structs;
 * - vector/matrix negation is emitted as `(vecN<T>(0) - x)` without parenthesizing x,
 *   so `-(a + b)` became `0 - a + b` (see parenthesizeNegations).
 */
export function fixupWgsl(wgsl: string): string {
    return parenthesizeNegations(wgsl)
        .split("\n")
        .map((line) => {
            if (line.includes("@interpolate") && !line.includes("@location") && !line.includes("@builtin")) {
                return line.replace(/@interpolate\([a-z_, ]+\)\s*/g, "");
            }
            if (line.includes("@location") && !line.includes("@interpolate") && /:\s*(vec[234]<)?(u32|i32)>?\s*,?\s*$/.test(line)) {
                return line.replace("@location", "@interpolate(flat) @location");
            }
            return line;
        })
        .join("\n");
}
