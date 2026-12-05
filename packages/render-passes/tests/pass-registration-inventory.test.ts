import { expect, it, vi } from "vitest";

it("registers every shipped core, V2R app, and plugin pass ID only once", async () => {
    vi.resetModules();
    const { PluginManager, RenderPass } = await import("@web-falcor/falcor");
    const calls = vi.spyOn(PluginManager.prototype, "registerClass");
    try {
        await import("../src/index.js");
        // Import source modules so the audit observes registration calls even
        // for replaceable IDs whose catalog entries would hide a collision.
        const plugins = import.meta.glob("../../../v2r/plugins_*/**/*.ts");
        expect(Object.keys(plugins).length).toBeGreaterThan(0);
        for (const load of Object.values(plugins)) await load();

        // Audit the app entry point without leaving its browser globals or log capture installed.
        const { log, warn, error } = console;
        vi.stubGlobal("window", {});
        try {
            await import("../../../v2r/app.js");
        } finally {
            Object.assign(console, { log, warn, error });
            vi.unstubAllGlobals();
        }

        const ids = calls.mock.calls.filter(([base]) => base === RenderPass).map(([, id]) => id);
        expect(ids).toContain("MaskBlend");
        expect(ids).toContain("RPIMaskBlend");
        expect(ids).toContain("V2RInput");
        const seen = new Set<string>();
        const duplicate = new Set<string>();
        for (const id of ids) {
            if (seen.has(id)) duplicate.add(id);
            seen.add(id);
        }
        expect([...duplicate].sort()).toEqual([]);
    } finally {
        calls.mockRestore();
    }
});
