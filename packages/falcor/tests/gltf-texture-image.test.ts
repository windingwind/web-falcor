/** Hand-encoded lossless PNG fixtures exercise source RGB, not browser surfaces. */
import { describe, expect, it } from "vitest";
import { decodeGltfPngPixels, decodeGltfTextureImage } from "../src/Scene/Importer/GltfTextureImage.js";

// Tiny independently encoded PNGs: RGBA, grayscale+alpha, RGB16 and indexed+tRNS.
const kFixtures = [
    {
        name: "TransparentRgba",
        base64: "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR4nGP43/CBAQAHYQJwZmEwiwAAAABJRU5ErkJggg==",
        expected: [255, 128, 240, 0],
    },
    {
        name: "GrayAlpha",
        base64: "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR4nGMQPAEAAO0A2ompDWMAAAAASUVORK5CYII=",
        expected: [17, 17, 17, 200],
    },
    {
        name: "Rgb16",
        base64: "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABEAIAAADA54+dAAAAD0lEQVR4nGP4/7+BgYEBAAz8An+jd5TMAAAAAElFTkSuQmCC",
        expected: [255, 128, 0, 255],
    },
    {
        name: "Palette",
        base64: "iVBORw0KGgoAAAANSUhEUgAAAAIAAAABCAMAAADD/I+4AAAABlBMVEX/AAAAAP9sof2OAAAAAnRSTlMA/1uRIrUAAAALSURBVHicY2BgBAAABAACv3o/SgAAAABJRU5ErkJggg==",
        expected: [255, 0, 0, 0, 0, 0, 255, 255],
    },
];

describe("glTF source image decode", () => {
    for (const fixture of kFixtures) {
        it(`retains original samples for ${fixture.name}`, () => {
            const bytes = Uint8Array.from(atob(fixture.base64), (character) => character.charCodeAt(0));
            const decoded = decodeGltfPngPixels(bytes);
            expect(Array.from(decoded.pixels)).toEqual(fixture.expected);
        });
    }

    it("rethrows non-palette PNG decode errors instead of silently falling back (A199 B3)", async () => {
        // Valid 8-byte PNG signature followed by truncated/corrupt chunk data.
        const corruptPng = new Uint8Array([0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a, 0x00, 0x00, 0x00, 0x0d]);
        await expect(decodeGltfTextureImage(new Blob([corruptPng]), "corrupt.png")).rejects.toThrow();
    });
});
