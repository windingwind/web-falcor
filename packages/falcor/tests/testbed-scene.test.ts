import { afterEach, describe, expect, it, vi } from "vitest";
import { AssetResolver } from "../src/Core/AssetResolver.js";
import type { Scene } from "../src/Scene/Scene.js";
import { runSceneScript } from "../src/Utils/Scripting/Scripting.js";
import { Testbed } from "../src/Utils/Scripting/Testbed.js";

vi.mock("../src/Utils/Scripting/Scripting.js", () => ({
    runSceneScript: vi.fn(),
}));

afterEach(() => {
    vi.restoreAllMocks();
    vi.unstubAllGlobals();
    vi.mocked(runSceneScript).mockReset();
});

describe("Testbed.loadScene", () => {
    it("stops before fetching the current page when a relative scene cannot be resolved", async () => {
        vi.spyOn(AssetResolver, "getDefaultResolver").mockReturnValue(new AssetResolver(async () => false));
        const fetch = vi.fn(async () => new Response("<!doctype html>", { headers: { "content-type": "text/html" } }));
        vi.stubGlobal("fetch", fetch);
        const testbed: Testbed = Object.create(Testbed.prototype);

        await expect(testbed.loadScene("missing.pyscene")).rejects.toThrow("Can't find scene file 'missing.pyscene'");
        expect(fetch).not.toHaveBeenCalled();
        expect(runSceneScript).not.toHaveBeenCalled();
    });

    it("rejects a successful HTML fallback for a direct scene URL", async () => {
        const fetch = vi.fn(async () => new Response("<!doctype html>", { headers: { "content-type": "text/html; charset=utf-8" } }));
        vi.stubGlobal("fetch", fetch);
        const testbed: Testbed = Object.create(Testbed.prototype);

        await expect(testbed.loadScene("/fixtures/missing.pyscene")).rejects.toThrow("received HTML");
        expect(fetch).toHaveBeenCalledWith("/fixtures/missing.pyscene");
        expect(runSceneScript).not.toHaveBeenCalled();
    });

    it("loads a resolved scene with its source URL and assigns its base URL", async () => {
        const sceneUrl = "/fixtures/quad.pyscene";
        const source = "# Synthetic scene";
        const resolver = new AssetResolver(async (url) => url === sceneUrl);
        resolver.addSearchPath("/fixtures");
        vi.spyOn(AssetResolver, "getDefaultResolver").mockReturnValue(resolver);
        const fetch = vi.fn(async () => new Response(source, { headers: { "content-type": "text/plain" } }));
        vi.stubGlobal("fetch", fetch);
        const testbed: Testbed = Object.create(Testbed.prototype);
        const scene = {} as Scene;
        vi.mocked(runSceneScript).mockResolvedValue(scene);

        await testbed.loadScene("quad.pyscene", 1);

        expect(fetch).toHaveBeenCalledWith(sceneUrl);
        expect(runSceneScript).toHaveBeenCalledWith(testbed.device, source, "/fixtures", { flags: 1, path: sceneUrl });
        expect(testbed.scene).toBe(scene);
        expect(testbed.sceneBaseUrl).toBe("/fixtures");
    });
});
