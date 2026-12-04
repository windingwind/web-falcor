import { describe, expect, it } from "vitest";
import type { Device } from "../src/Core/API/Device.js";
import {
    createPass,
    getRegisteredRenderPasses,
    loadRenderPassLibrary,
    registerRenderPass,
    type RenderPass,
} from "../src/RenderGraph/RenderPass.js";
import { getRegisteredImporter, registerImporter } from "../src/Scene/Importer/ImporterRegistry.js";

const moduleUrl = (source: string) => `data:text/javascript,${encodeURIComponent(source)}`;

describe("loadRenderPassLibrary", () => {
    it("imports a module that registers passes and reports the new types", async () => {
        const url = moduleUrl(`globalThis.webFalcorPlugins.registerRenderPass("PluginTestPass", () => ({ name: "plugin" }));`);
        expect(await loadRenderPassLibrary(url)).toEqual(["PluginTestPass"]);
        expect(getRegisteredRenderPasses()).toContain("PluginTestPass");
        expect(await loadRenderPassLibrary(url)).toEqual([]);
    });

    it("publishes only successful loads and restores earlier factories after a rejection", async () => {
        const device = {} as Device;
        const original = { name: "original" } as RenderPass;
        const importer = async () => { throw new Error("original"); };
        registerRenderPass("RegistryProtected", () => original, { desc: "", replaceable: false });
        registerRenderPass("RegistryReloadable", () => original);
        registerImporter(["registry-test"], importer, "RegistryImporter");
        // This unrelated importer has priority for the same extension. A failed
        // reload of RegistryImporter must preserve that precedence.
        const laterImporter = async () => { throw new Error("later"); };
        registerImporter(["registry-test"], laterImporter, "RegistryLaterImporter");
        const rejected = loadRenderPassLibrary(moduleUrl(`
            const { registerRenderPass, registerImporter } = globalThis.webFalcorPlugins;
            registerRenderPass("RegistryAddedBeforeError", () => ({}));
            registerRenderPass("RegistryReloadable", () => ({ replacement: true }));
            registerImporter(["registry-test"], async () => ({}), "RegistryImporter");
            await new Promise(resolve => setTimeout(resolve, 1));
            registerRenderPass("RegistryProtected", () => ({}));
        `));
        const successful = loadRenderPassLibrary(moduleUrl(`
            const { registerRenderPass } = globalThis.webFalcorPlugins;
            registerRenderPass("RegistryAdded", () => ({}));
        `));
        await expect(rejected).rejects.toThrow(/RegistryProtected.*cannot be replaced/);
        expect(await successful).toEqual(["RegistryAdded"]);
        expect(getRegisteredRenderPasses()).not.toContain("RegistryAddedBeforeError");
        expect(createPass(device, "RegistryReloadable")).toBe(original);
        expect(getRegisteredImporter("scene.registry-test")).toBe(laterImporter);

        await loadRenderPassLibrary(moduleUrl(`
            globalThis.webFalcorPlugins.registerRenderPass("RegistryReloadable", () => ({ replacement: true }));
        `));
        expect(createPass(device, "RegistryReloadable")).toMatchObject({ replacement: true });
    });
});
