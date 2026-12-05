/**
 * A247: a material texture that is asked for and cannot be loaded is a named error. It used to be a Logger.warning
 * (decode failure), a silent `continue` (HTTP error) or a "Can't find texture file" warning (`<MIP>` set), after which the
 * material rendered without its texture.
 */

import { afterEach, describe, expect, it, vi } from "vitest";
import { MaterialType, ShadingModel } from "../src/Scene/Material/MaterialData.js";
import { MaterialBridge, TextureLoadError } from "../src/Scene/SceneBuilder.js";
import { TextureManager } from "../src/Scene/Material/TextureManager.js";

afterEach(() => vi.unstubAllGlobals());

const material = (path: string) => {
    const m = new MaterialBridge(MaterialType.Standard, "Wall", ShadingModel.MetalRough);
    m.loadTexture("BaseColor", path);
    return m;
};
const stubFetch = (respond: (url: string) => Response | Promise<Response>) => vi.stubGlobal("fetch", vi.fn(async (url: string) => respond(String(url))));

describe("MaterialBridge.resolveTextures failures (A247)", () => {
    it("an HTTP error is a TextureLoadError naming texture, material, slot and status", async () => {
        stubFetch(() => new Response("nope", { status: 404 }));
        const tm = new TextureManager();
        const run = material("missing/wall.png").resolveTextures("/media", tm);
        await expect(run).rejects.toBeInstanceOf(TextureLoadError);
        await expect(material("missing/wall.png").resolveTextures("/media", tm)).rejects.toThrow(
            "MaterialTextureLoader: can't load texture 'missing/wall.png' for material 'Wall' (slot 'BaseColor'): /media/missing/wall.png answered HTTP 404",
        );
        expect(tm.count).toBe(0);
    });

    it("a network failure is a TextureLoadError with the cause's message", async () => {
        stubFetch(() => {
            throw new TypeError("Failed to fetch");
        });
        await expect(material("wall.png").resolveTextures("/media", new TextureManager())).rejects.toThrow(
            "MaterialTextureLoader: can't load texture 'wall.png' for material 'Wall' (slot 'BaseColor'): Failed to fetch",
        );
    });

    it("bytes that cannot be decoded are a TextureLoadError (no createImageBitmap or unreadable image)", async () => {
        stubFetch(() => new Response(new Uint8Array([1, 2, 3]), { status: 200 }));
        await expect(material("wall.png").resolveTextures("/media", new TextureManager())).rejects.toBeInstanceOf(TextureLoadError);
    });

    it("a `<MIP>` set with no mip0 file is a TextureLoadError", async () => {
        stubFetch(() => new Response("nope", { status: 404 }));
        await expect(material("wall<MIP>.png").resolveTextures("/media", new TextureManager())).rejects.toThrow(
            "MaterialTextureLoader: can't load texture 'wall<MIP>.png' for material 'Wall' (slot 'BaseColor'): no mip0 file could be fetched (missing, HTTP error or network failure)",
        );
    });

    it("a `<MIP>` set whose decode throws is a TextureLoadError with the decode message", async () => {
        stubFetch(() => new Response(new Uint8Array([1, 2, 3]), { status: 200 }));
        // No createImageBitmap in Node: the default decoder throws a ReferenceError inside tm.loadTexture.
        await expect(material("wall<MIP>.png").resolveTextures("/media", new TextureManager())).rejects.toBeInstanceOf(TextureLoadError);
    });

    it("a material with no textures resolves untouched", async () => {
        stubFetch(() => {
            throw new Error("unexpected fetch");
        });
        await expect(new MaterialBridge(MaterialType.Standard, "Plain").resolveTextures("/media", new TextureManager())).resolves.toBeUndefined();
    });
});
