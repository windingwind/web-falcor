/**
 * The glTF importer GPU suites must read outputs through gltf-finite-read's invalid-pixel assert (D93): readOutput, or
 * read() with an explicit radiance mode. A direct stylize-helpers read() would skip the assert.
 */
import { readFileSync, readdirSync } from "node:fs";
import { join } from "node:path";
import { describe, expect, it } from "vitest";

const suites = join(__dirname, "../../../tests/gpu/suites");
const files = readdirSync(suites).filter((name) => /^gltf-(khr-materials|material-textures|texture-slots|khronos-transform)\.gpu\.test\.ts$/.test(name));

describe("glTF importer suites use the invalid-pixel readback", () => {
    it("covers the four importer suites", () => expect(files.length).toBe(4));
    for (const file of files)
        it(file, () => {
            const source = readFileSync(join(suites, file), "utf8");
            expect(source, "imports stylize-helpers' unchecked read").not.toMatch(/import\s*\{[^}]*\bread\b[^}]*\}\s*from\s*"\.\/stylize-helpers\.js"/);
            for (const call of source.matchAll(/\bread\(([^()]*(?:\([^()]*\))?[^()]*)\)/g)) expect(call[1]!.split(",").length, `read(${call[1]}) needs an explicit radiance mode`).toBe(3);
        });
});
