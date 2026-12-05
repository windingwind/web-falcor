/**
 * A249: the USD and assimp (FBX/OBJ) importers throw a TextureLoadError for a texture that is asked for and cannot be loaded
 * (A247's rule for the pyscene path). They used to Logger.warning and continue (USD), or return undefined and skip silently
 * (assimp: HTTP error, undecodable format), after which the material rendered without its texture.
 */

import { afterEach, describe, expect, it, vi } from "vitest";
import { TextureLoadError } from "../src/Scene/SceneBuilder.js";
import { fetchAndDecodeTexture, unusedMaterialReport, usedMaterialIndices } from "../src/Scene/Importer/FbxImporter.js";
import { resolveMaterialTextures } from "../src/Scene/Importer/UsdImporter.js";
import { TextureManager } from "../src/Scene/Material/TextureManager.js";

afterEach(() => vi.unstubAllGlobals());

const stubFetch = (respond: (url: string) => Response | Promise<Response>) => vi.stubGlobal("fetch", vi.fn(async (url: string) => respond(String(url))));
const notFound = () => new Response("nope", { status: 404 });

describe("assimp importer textures (FBX/OBJ)", () => {
    it("an HTTP error is a TextureLoadError naming the file and the status", async () => {
        stubFetch(notFound);
        const run = fetchAndDecodeTexture("/media", "tex/wall.png", true);
        await expect(run).rejects.toBeInstanceOf(TextureLoadError);
        await expect(fetchAndDecodeTexture("/media", "tex/wall.png", true)).rejects.toThrow(
            "FbxImporter: can't load texture 'tex/wall.png': /media/tex/wall.png answered HTTP 404",
        );
    });

    it("a network failure is a TextureLoadError", async () => {
        stubFetch(() => {
            throw new TypeError("Failed to fetch");
        });
        await expect(fetchAndDecodeTexture("", "wall.png", false)).rejects.toThrow("FbxImporter: can't load texture 'wall.png': Failed to fetch");
    });

    it("an undecodable file is a TextureLoadError naming the extension", async () => {
        stubFetch(() => new Response(new Uint8Array([1, 2, 3])));
        vi.stubGlobal("createImageBitmap", async () => {
            throw new Error("The source image could not be decoded.");
        });
        const run = fetchAndDecodeTexture("", "wall.hdrx", false);
        await expect(run).rejects.toBeInstanceOf(TextureLoadError);
        await expect(fetchAndDecodeTexture("", "wall.hdrx", false)).rejects.toThrow("(.hdrx): The source image could not be decoded.");
    });
});

describe("USD importer textures (resolveMaterialTextures)", () => {
    const usd = {} as never; // slots authored in layer text carry no tinyusdz image id
    const inputs = (...slots: string[]) => new Map(slots.map((s) => [s, { file: `${s}.png`, srgb: false, output: "r", texture: s }])) as never;
    const run = (m: Record<string, unknown>, slots: string[]) =>
        resolveMaterialTextures("Wall", usd, m as never, { basic: {}, header: {} } as never, new TextureManager(), "/media", false, inputs(...slots));

    it("a missing normal map is a TextureLoadError naming slot, file and material", async () => {
        stubFetch(notFound);
        await expect(run({}, ["normal"])).rejects.toBeInstanceOf(TextureLoadError);
        await expect(run({}, ["normal"])).rejects.toThrow("UsdImporter: can't load the 'normal' texture 'normal.png' for material 'Wall': fetch '/media/normal.png' (404)");
    });

    it("a missing emissive texture is a TextureLoadError", async () => {
        stubFetch(notFound);
        await expect(run({}, ["emissivecolor"])).rejects.toBeInstanceOf(TextureLoadError);
    });

    it("a missing roughness texture (packed specular texture) is a TextureLoadError", async () => {
        stubFetch(notFound);
        await expect(run({}, ["roughness"])).rejects.toThrow("can't load the roughness/metallic (specular) textures for material 'Wall'");
    });

    it("a missing cutout opacity texture (packed into the base colour alpha) is a TextureLoadError", async () => {
        stubFetch(notFound);
        await expect(run({ opacityThreshold: 0.5 }, ["opacity"])).rejects.toBeInstanceOf(TextureLoadError);
        await expect(run({ opacityThreshold: 0.5 }, ["diffusecolor", "opacity"])).rejects.toThrow(
            "can't load the base colour and opacity textures for material 'Wall'",
        );
    });

    it("a missing opacity texture without a threshold (transmission) is a TextureLoadError", async () => {
        stubFetch(notFound);
        await expect(run({}, ["opacity"])).rejects.toThrow("can't load the opacity (transmission) texture for material 'Wall'");
    });

    it("a material without textures resolves", async () => {
        stubFetch(() => {
            throw new Error("unexpected fetch");
        });
        await expect(run({}, [])).resolves.toBeUndefined();
    });
});

describe("assimp materials no mesh references (A249 N2)", () => {
    const meshes = [
        { materialindex: 2, triangles: { length: 3 } },
        { materialindex: 0, triangles: { length: 0 } }, // a mesh without triangles uses nothing
        { materialindex: 2, triangles: { length: 6 } },
    ];

    it("only materials of meshes with triangles are used", () => {
        expect([...usedMaterialIndices(meshes)]).toEqual([2]);
    });

    it("the others are reported by count and name, and nothing is reported when all are used", () => {
        const used = usedMaterialIndices(meshes);
        expect(unusedMaterialReport(["DefaultMaterial", "Empty", "Wall"], used)).toBe(
            "FbxImporter: 2 material(s) are referenced by no mesh and were not loaded (no textures fetched): 'DefaultMaterial', 'Empty'",
        );
        expect(unusedMaterialReport(["Wall"], new Set([0]))).toBeUndefined();
    });
});
