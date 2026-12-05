/**
 * A221 review fix B2: ImageLoader / ErrorMeasurePass setProperties must have the effect of the UI path
 * (recompile on reflected I/O change, reload on file/encoding change, CSV header follows the metric).
 */

import { afterEach, describe, expect, it, vi } from "vitest";

vi.mock("@web-falcor/falcor", async (importOriginal) => {
    const original = await importOriginal<typeof import("@web-falcor/falcor")>();
    return { ...original, decodeHdr: () => ({ width: 6, height: 4, data: new Float32Array(6 * 4 * 4) }) };
});

const { AssetResolver, IOSize, Properties, ResourceFormat, createPass } = await import("@web-falcor/falcor");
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

const reflectDst = (pass: Record<string, any>) => {
    const r: import("@web-falcor/falcor").RenderPassReflection = pass.reflect({ defaultTexDims: [64, 48] });
    return r.getField("dst")!;
};

describe("ImageLoader setProperties effect", () => {
    it("outputSize and outputFormat changes request a recompile and reach reflect()", () => {
        const pass = make("ImageLoader", { filename: "a.hdr" });
        expect(pass.recompileRequested).toBe(false);
        expect(reflectDst(pass).format_).toBe(ResourceFormat.Unknown);
        pass.setProperties(new Properties({ filename: "a.hdr", outputFormat: "RGBA16Float" } as never));
        expect(pass.recompileRequested).toBe(true);
        expect(reflectDst(pass).format_).toBe(ResourceFormat.RGBA16Float);
        pass.recompileRequested = false;
        pass.setProperties(new Properties({ filename: "a.hdr", outputFormat: "RGBA16Float", outputSize: "Half" } as never));
        expect(pass.recompileRequested).toBe(true);
        expect(reflectDst(pass).width).toBe(32);
        pass.recompileRequested = false;
        pass.setProperties(new Properties({ filename: "a.hdr", outputFormat: "RGBA16Float", outputSize: "Half", mipLevel: 1 } as never));
        expect(pass.recompileRequested).toBe(false);
        expect(IOSize.Half).toBeDefined();
    });

    it("a changed filename reloads the image and recompiles (Fixed size follows the image)", async () => {
        stubIo();
        const pass = make("ImageLoader", { filename: "a.hdr", outputSize: "Fixed" });
        await pass.initAsync();
        expect(created).toHaveLength(1);
        pass.recompileRequested = false;
        pass.setProperties(new Properties({ filename: "b.hdr", outputSize: "Fixed" } as never));
        await pass.reloadPromise;
        expect(created).toHaveLength(2);
        expect(created[1]!.name).toBe("b.hdr");
        expect(pass.texture).toBe(created[1]);
        expect(pass.recompileRequested).toBe(true);
        expect(pass.lastReloadError).toBeNull();
    });

    it("a changed mips flag reloads, an unchanged update does not", async () => {
        stubIo();
        const pass = make("ImageLoader", { filename: "a.hdr" });
        await pass.initAsync();
        pass.setProperties(new Properties({ filename: "a.hdr" } as never));
        await pass.reloadPromise;
        expect(created).toHaveLength(1);
        pass.setProperties(new Properties({ filename: "a.hdr", mips: true } as never));
        await pass.reloadPromise;
        expect(created).toHaveLength(2);
        expect(pass.texture.mipCount).toBe(3);
    });

    it("a failed reload drops the old texture and records the error", async () => {
        stubIo();
        const pass = make("ImageLoader", { filename: "a.hdr" });
        await pass.initAsync();
        const old = pass.texture;
        vi.stubGlobal("fetch", vi.fn(async () => ({ ok: false, status: 404 })));
        pass.setProperties(new Properties({ filename: "missing.hdr" } as never));
        await pass.reloadPromise.catch(() => {}); // B9: the promise now rejects (see property-fix-b9)
        expect(old).not.toBeNull();
        expect(pass.texture).toBeNull();
        expect(String(pass.lastReloadError)).toMatch(/failed to fetch/);
    });

    it("construction does not schedule a load", () => {
        stubIo();
        make("ImageLoader", { filename: "a.hdr" });
        expect(fetch).not.toHaveBeenCalled();
    });
});

describe("ErrorMeasurePass setProperties effect", () => {
    it("a changed ReferenceImagePath loads the reference like initAsync", async () => {
        stubIo();
        const pass = make("ErrorMeasurePass");
        pass.setProperties(new Properties({ ReferenceImagePath: "ref.hdr" } as never));
        await pass.reloadPromise;
        expect(created).toHaveLength(1);
        expect(pass.referenceTexture).toBe(created[0]);
        expect(pass.getProperties().toJSON()).toMatchObject({ ReferenceImagePath: "ref.hdr", UseLoadedReference: true });
        pass.setProperties(new Properties({ ReferenceImagePath: "ref2.hdr" } as never));
        await pass.reloadPromise;
        expect(pass.referenceTexture).toBe(created[1]);
    });

    it("construction with a path does not load; failures are recorded", async () => {
        stubIo();
        const pass = make("ErrorMeasurePass", { ReferenceImagePath: "ref.hdr" });
        expect(fetch).not.toHaveBeenCalled();
        vi.stubGlobal("fetch", vi.fn(async () => ({ ok: false, status: 404 })));
        pass.setProperties(new Properties({ ReferenceImagePath: "nope.hdr" } as never));
        await pass.reloadPromise.catch(() => {}); // B9: the promise now rejects (see property-fix-b9)
        expect(String(pass.lastReloadError)).toMatch(/failed to fetch/);
    });

    it("the CSV header follows ComputeSquaredDifference when a file path is set", () => {
        const pass = make("ErrorMeasurePass", { MeasurementsFilePath: "m.csv" });
        expect(pass.measurementsCsv).toMatch(/^avg_L2_error/);
        pass.setProperties(new Properties({ MeasurementsFilePath: "m.csv", ComputeSquaredDifference: false } as never));
        expect(pass.measurementsCsv).toMatch(/^avg_L1_error/);
    });
});
