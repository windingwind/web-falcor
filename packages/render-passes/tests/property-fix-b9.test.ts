/**
 * A221 review fix B9: a failed post-setProperties reload must not silently keep the stale image. While lastReloadError
 * is set, execute() throws a RuntimeError (pass, triggering property, original message) and reloadPromise rejects;
 * a later successful reload clears it.
 */

import { afterEach, describe, expect, it, vi } from "vitest";

vi.mock("@web-falcor/falcor", async (importOriginal) => {
    const original = await importOriginal<typeof import("@web-falcor/falcor")>();
    return { ...original, decodeHdr: () => ({ width: 6, height: 4, data: new Float32Array(6 * 4 * 4) }) };
});

const { AssetResolver, Properties, RuntimeError, createPass } = await import("@web-falcor/falcor");
await import("../src/index.js");

interface FakeTexture {
    width: number;
    height: number;
    mipCount: number;
    arraySize: number;
    name: string;
    generateMips: () => void;
}
const created: FakeTexture[] = [];
const device = {
    createSampler: () => ({}),
    renderContext: {},
    createTexture2D: (width: number, height: number, _f: unknown, _a: number, mips: number) => {
        const t: FakeTexture = { width, height, mipCount: mips === 1 ? 1 : 3, arraySize: 1, name: "", generateMips: () => {} };
        created.push(t);
        return t;
    },
} as never;

const make = (type: string, props: Record<string, never | string | boolean | number> = {}) => createPass(device, type, new Properties(props as never)) as never as Record<string, any>;

function stubIo(): void {
    vi.spyOn(AssetResolver.getDefaultResolver(), "resolvePath").mockImplementation(async (p: string) => `/media/${p}`);
    vi.stubGlobal("fetch", vi.fn(async () => ({ ok: true, status: 200, arrayBuffer: async () => new ArrayBuffer(8) })));
}

afterEach(() => {
    vi.restoreAllMocks();
    vi.unstubAllGlobals();
    created.length = 0;
});


const renderData = { getTexture: () => ({ width: 8, height: 8, format: 0 }) } as never;
const failFetch = () => vi.stubGlobal("fetch", vi.fn(async () => ({ ok: false, status: 404 })));

describe.each([
    ["ImageLoader", "filename", { filename: "a.hdr" }, { filename: "missing.hdr" }, { filename: "b.hdr" }],
    ["ErrorMeasurePass", "ReferenceImagePath", { ReferenceImagePath: "a.hdr" }, { ReferenceImagePath: "missing.hdr" }, { ReferenceImagePath: "b.hdr" }],
] as const)("%s failed reload (B9)", (type, prop, initial, bad, good) => {
    const ready = async () => {
        stubIo();
        const pass = make(type, initial as never);
        await pass.initAsync();
        return pass;
    };

    it("execute throws while the error is set; reloadPromise rejects with the same RuntimeError", async () => {
        const pass = await ready();
        failFetch();
        pass.setProperties(new Properties(bad as never));
        const rejected = await pass.reloadPromise.then(
            () => null,
            (e: unknown) => e,
        );
        expect(rejected).toBeInstanceOf(RuntimeError);
        expect(rejected).toBe(pass.lastReloadError);
        const msg = (rejected as Error).message;
        expect(msg).toContain(type);
        expect(msg).toContain(prop);
        expect(msg).toMatch(/failed to fetch/);
        expect(() => pass.execute({}, renderData)).toThrow(msg);
        expect(() => pass.execute({}, renderData)).toThrow(RuntimeError);
    });

    it("a later successful reload clears the error and execute no longer throws it", async () => {
        const pass = await ready();
        failFetch();
        pass.setProperties(new Properties(bad as never));
        await pass.reloadPromise.catch(() => {});
        expect(pass.lastReloadError).not.toBeNull();
        stubIo();
        pass.setProperties(new Properties(good as never));
        await expect(pass.reloadPromise).resolves.toBeUndefined();
        expect(pass.lastReloadError).toBeNull();
        let thrown: unknown = null;
        try {
            pass.execute({}, renderData);
        } catch (e) {
            thrown = e;
        }
        expect(String(thrown)).not.toMatch(/reload after setProperties/);
    });

    it("a setProperties back to the loadable state clears the error", async () => {
        const pass = await ready();
        failFetch();
        pass.setProperties(new Properties(bad as never));
        await pass.reloadPromise.catch(() => {});
        stubIo();
        pass.setProperties(new Properties(initial as never));
        await expect(pass.reloadPromise).resolves.toBeUndefined();
        expect(pass.lastReloadError).toBeNull();
    });

    it("construction does not load and an unchanged update does not reload", async () => {
        stubIo();
        const pass = make(type, initial as never);
        expect(fetch).not.toHaveBeenCalled();
        pass.setProperties(new Properties(initial as never));
        await pass.reloadPromise;
        expect(fetch).not.toHaveBeenCalled();
    });
});
