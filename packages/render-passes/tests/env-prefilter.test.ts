import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { describe, expect, it } from "vitest";
import {
    FieldType,
    RenderPassReflection,
    Properties,
    ResourceFormat,
    createPass,
    type Device,
} from "@web-falcor/falcor";
import { DeferredLighting } from "../src/RasterLighting/DeferredLighting.js";
import {
    EnvPrefilterPass,
    kDefaultEnvPrefilterMipLevels,
    kDefaultEnvPrefilterResolution,
    kDefaultEnvPrefilterSampleCount,
    kDefaultEnvPrefilterUpdatePolicy,
    kEnvIrradianceSHBytes,
    lodToPerceptualRoughness,
} from "../src/RasterLighting/EnvPrefilterPass.js";
import "../src/index.js";

const fakeDevice = {} as Device;

describe("EnvPrefilterPass CPU contract (A191 / AUDIT P0-1)", () => {
    it("is registered in the pass factory with expected defaults", () => {
        const pass = createPass(fakeDevice, "EnvPrefilterPass", new Properties());
        expect(pass).toBeInstanceOf(EnvPrefilterPass);
        expect(pass.getProperties().toJSON()).toEqual({
            resolution: kDefaultEnvPrefilterResolution,
            mipLevels: kDefaultEnvPrefilterMipLevels,
            sampleCount: kDefaultEnvPrefilterSampleCount,
            updatePolicy: kDefaultEnvPrefilterUpdatePolicy,
        });
    });

    it("validates resolution, mipLevels, sampleCount, updatePolicy and rejects unknown keys atomically", () => {
        const pass = new EnvPrefilterPass(fakeDevice, new Properties({ resolution: 512, mipLevels: 8, sampleCount: 128 }));
        const snapshot = pass.getProperties().toJSON();

        // Non-power-of-two or out-of-range resolution
        expect(() => pass.setProperties(new Properties({ resolution: 100 }))).toThrow(/power-of-two/i);
        expect(() => pass.setProperties(new Properties({ resolution: 16 }))).toThrow(/resolution/i);
        expect(() => pass.setProperties(new Properties({ resolution: 2048 }))).toThrow(/resolution/i);
        // Out-of-range mipLevels for current resolution
        expect(() => pass.setProperties(new Properties({ mipLevels: 0 }))).toThrow(/mipLevels/i);
        expect(() => pass.setProperties(new Properties({ mipLevels: 11 }))).toThrow(/mipLevels/i);
        // Lowering resolution below existing mipLevels without lowering mipLevels must throw atomically
        expect(() => pass.setProperties(new Properties({ resolution: 32 }))).toThrow(/exceeds maximum mip count/i);
        // Invalid sampleCount and updatePolicy
        expect(() => pass.setProperties(new Properties({ sampleCount: 8 }))).toThrow(/sampleCount/i);
        expect(() => pass.setProperties(new Properties({ updatePolicy: "Manual" }))).toThrow(/updatePolicy/i);
        // Unknown property key
        expect(() => pass.setProperties(new Properties({ resolution: 64, mipLevels: 4, bogusKey: true }))).toThrow(
            /unknown property 'bogusKey'/i,
        );

        expect(pass.getProperties().toJSON()).toEqual(snapshot);

        // Valid joint update succeeds
        pass.setProperties(new Properties({ resolution: 32, mipLevels: 6 }));
        expect(pass.getProperties().toJSON()).toMatchObject({ resolution: 32, mipLevels: 6 });
    });

    it("reflects optional envMap Texture2D input and persistent envPrefiltered + envIrradianceSH outputs", () => {
        const pass = new EnvPrefilterPass(fakeDevice, new Properties({ resolution: 128, mipLevels: 5 }));
        const refl = pass.reflect({ defaultTexDims: [64, 64] });

        const envIn = refl.getField("envMap");
        expect(envIn).toBeDefined();
        expect(envIn!.isInput()).toBe(true);
        expect(envIn!.isOptional()).toBe(true);
        expect(envIn!.type_).toBe(FieldType.Texture2D);
        expect(envIn!.mipCount).toBe(0);
        expect(envIn!.format_).toBe(ResourceFormat.RGBA32Float);

        const cubeOut = refl.getField("envPrefiltered");
        expect(cubeOut).toBeDefined();
        expect(cubeOut!.isOutput()).toBe(true);
        expect(cubeOut!.isPersistent()).toBe(true);
        expect(cubeOut!.type_).toBe(FieldType.TextureCube);
        expect(cubeOut!.width).toBe(128);
        expect(cubeOut!.height).toBe(128);
        expect(cubeOut!.mipCount).toBe(5);
        expect(cubeOut!.format_).toBe(ResourceFormat.RGBA32Float);

        const shOut = refl.getField("envIrradianceSH");
        expect(shOut).toBeDefined();
        expect(shOut!.isOutput()).toBe(true);
        expect(shOut!.isPersistent()).toBe(true);
        expect(shOut!.type_).toBe(FieldType.RawBuffer);
        expect(shOut!.width).toBe(kEnvIrradianceSHBytes);
        expect(kEnvIrradianceSHBytes).toBe(144);

        // Falls back to RGBA16Float when the GPUDevice lacks float32-filterable.
        const noFloat32FilterDevice = { gpuDevice: { features: new Set<string>() } } as unknown as Device;
        const fallbackPass = new EnvPrefilterPass(noFloat32FilterDevice, new Properties());
        const fallbackRefl = fallbackPass.reflect({ defaultTexDims: [64, 64] });
        expect(fallbackRefl.getField("envMap")!.format_).toBe(ResourceFormat.RGBA16Float);
        expect(fallbackRefl.getField("envPrefiltered")!.format_).toBe(ResourceFormat.RGBA16Float);
    });

    it("inverts Filament's quadratic perceptualRoughnessToLod curve across mip levels", () => {
        const maxLod = 6;
        expect(lodToPerceptualRoughness(0, maxLod)).toBe(0);
        expect(lodToPerceptualRoughness(maxLod, maxLod)).toBe(1);
        for (let mip = 0; mip <= maxLod; mip++) {
            const r = lodToPerceptualRoughness(mip, maxLod);
            const lod = maxLod * r * (2 - r);
            expect(lod).toBeCloseTo(mip, 6);
        }
    });

    it("wires optional envPrefiltered and envIrradianceSH inputs on DeferredLighting with unwired L2 SH + directional glossy preserved", () => {
        const dl = new DeferredLighting(fakeDevice, new Properties());
        const refl = dl.reflect({ defaultTexDims: [64, 64] });

        const prefilteredIn = refl.getField("envPrefiltered");
        expect(prefilteredIn).toBeDefined();
        expect(prefilteredIn!.isInput()).toBe(true);
        expect(prefilteredIn!.isOptional()).toBe(true);
        expect(prefilteredIn!.type_).toBe(FieldType.TextureCube);
        expect(prefilteredIn!.mipCount).toBe(0);
        expect(prefilteredIn!.format_).toBe(ResourceFormat.RGBA32Float);

        const shIn = refl.getField("envIrradianceSH");
        expect(shIn).toBeDefined();
        expect(shIn!.isInput()).toBe(true);
        expect(shIn!.isOptional()).toBe(true);
        expect(shIn!.type_).toBe(FieldType.RawBuffer);
        expect(shIn!.width).toBe(kEnvIrradianceSHBytes);

        const bentIn = refl.getField("bentNormal");
        expect(bentIn).toBeDefined();
        expect(bentIn!.isInput()).toBe(true);
        expect(bentIn!.isOptional()).toBe(true);
        expect(bentIn!.type_).toBe(FieldType.Texture2D);
        expect(bentIn!.format_).toBe(ResourceFormat.RGBA32Float);
        const obsolete = new RenderPassReflection();
        obsolete.addInput("bentNormal").texture2D(64, 64).format(ResourceFormat.RGBA32Float);
        expect(() => dl.compile({} as never, { defaultTexDims: [64, 64], connectedResources: obsolete }))
            .toThrow(/unknown specular input 'bentNormal'/);

        const envMapIn = refl.getField("envMap");
        expect(envMapIn).toBeDefined();
        expect(envMapIn!.isInput()).toBe(true);
        expect(envMapIn!.isOptional()).toBe(true);
        expect(envMapIn!.type_).toBe(FieldType.Texture2D);
        expect(envMapIn!.format_).toBe(ResourceFormat.RGBA32Float);

        // Source guard: DeferredLighting must not embed EnvSH.cs.slang, the 512-ray LOD-0 loop, the 16-tap coarse-mip hack,
        // B1 heuristics (initEnvDominantPeak / sEnvHasPeak / evalOccludedBroadSky), or B2 texture-size splits (TEXTURED_ENV_SKY).
        const here = path.dirname(fileURLToPath(import.meta.url));
        const dlTs = fs.readFileSync(path.resolve(here, "../src/RasterLighting/DeferredLighting.ts"), "utf8");
        const dlSlang = fs.readFileSync(path.resolve(here, "../src/RasterLighting/DeferredLighting.cs.slang"), "utf8");
        const envMapTs = fs.readFileSync(path.resolve(here, "../../falcor/src/Scene/Lights/EnvMap.ts"), "utf8");

        expect(dlTs).not.toContain("EnvSH.cs.slang");
        expect(dlTs).not.toContain("LEGACY_DIRECTIONAL_GLOSSY");
        expect(dlTs).not.toContain("TEXTURED_ENV_SKY");
        expect(dlSlang).not.toContain("LEGACY_DIRECTIONAL_GLOSSY");
        expect(dlSlang).not.toContain("integrateLegacyGlossySky");
        expect(dlSlang).not.toContain("M_PI / 16.f");
        expect(dlSlang).not.toContain("initEnvDominantPeak");
        expect(dlSlang).not.toContain("sEnvHasPeak");
        expect(dlSlang).not.toContain("evalOccludedBroadSky");
        expect(dlSlang).not.toContain("evalOccludedPrefilteredBroadSky");
        expect(dlSlang).not.toContain("evalActiveEnvCompact");
        expect(dlSlang).not.toContain("TEXTURED_ENV_SKY");
        expect(dlSlang).not.toContain("evalSceneEnvGGX");
        expect(dlSlang).toContain("initWorkgroupEnvSH");
        expect(dlSlang).toContain("SampledSkyGGX.slangh");
        expect(dlSlang).toContain("resolveSkyLobe(");
        expect(envMapTs).toContain("mipLevels: kMaxPossible");
        expect(envMapTs).toContain("generateMips");
    });

    it("defines the legacy workgroup SH projection only in the shared shader header", () => {
        const src = fileURLToPath(new URL("../src/", import.meta.url));
        const owners: string[] = [];
        for (const file of fs.readdirSync(src, { recursive: true, encoding: "utf8" })) {
            if (!/\.slangh?$/.test(file)) continue;
            const shader = fs.readFileSync(path.join(src, file), "utf8");
            for (const _ of shader.matchAll(/\bvoid\s+initWorkgroupEnvSH\s*\([^)]*\)\s*\{/g)) {
                owners.push(file);
            }
        }
        expect(owners).toEqual([path.join("RasterLighting", "LegacySkySH.slangh")]);
    });

    it("rejects incompatible formats and resource layouts in compile() on EnvPrefilterPass and DeferredLighting (R7)", async () => {
        const dummyCtx = {} as Parameters<EnvPrefilterPass["compile"]>[0];
        const envPass = new EnvPrefilterPass(fakeDevice, new Properties());

        const makeEnvCompileData = (
            type: FieldType,
            format: ResourceFormat,
            sampleCount = 1,
            arraySize = 1,
        ) => {
            const connected = new RenderPassReflection();
            connected
                .addOutput("envMap", "test")
                .resourceType(type, 32, 16, 1, sampleCount, 1, arraySize)
                .format(format);
            return { defaultTexDims: [64, 64] as [number, number], connectedResources: connected };
        };

        // Reject integer, depth, 1/2-channel, Unknown, wrong FieldType, multisampled, and array textures on EnvPrefilterPass.envMap
        for (const badFmt of [
            ResourceFormat.R32Uint,
            ResourceFormat.RGBA32Uint,
            ResourceFormat.RGBA16Sint,
            ResourceFormat.D32Float,
            ResourceFormat.R32Float,
            ResourceFormat.RG16Float,
            ResourceFormat.Unknown,
        ]) {
            expect(() => envPass.compile(dummyCtx, makeEnvCompileData(FieldType.Texture2D, badFmt))).toThrow(/filterable/i);
        }
        expect(() => envPass.compile(dummyCtx, makeEnvCompileData(FieldType.TextureCube, ResourceFormat.RGBA16Float))).toThrow(
            /Texture2D/,
        );
        expect(() => envPass.compile(dummyCtx, makeEnvCompileData(FieldType.Texture2D, ResourceFormat.RGBA16Float, 4, 1))).toThrow(
            /sampleCount/i,
        );
        expect(() => envPass.compile(dummyCtx, makeEnvCompileData(FieldType.Texture2D, ResourceFormat.RGBA16Float, 1, 2))).toThrow(
            /arraySize/i,
        );

        // Reject RGBA32Float when device lacks float32-filterable, while accepting RGBA16Float / R11G11B10Float / RGB9E5Float / RGBA8Unorm
        const noFloat32FilterDevice = { gpuDevice: { features: new Set<string>() } } as unknown as Device;
        const envNoF32 = new EnvPrefilterPass(noFloat32FilterDevice, new Properties());
        expect(() => envNoF32.compile(dummyCtx, makeEnvCompileData(FieldType.Texture2D, ResourceFormat.RGBA32Float))).toThrow(
            /filterable/i,
        );
        for (const goodFmt of [
            ResourceFormat.RGBA16Float,
            ResourceFormat.R11G11B10Float,
            ResourceFormat.RGB9E5Float,
            ResourceFormat.RGBA8Unorm,
        ]) {
            expect(() => envNoF32.compile(dummyCtx, makeEnvCompileData(FieldType.Texture2D, goodFmt))).not.toThrow();
        }
        expect(() => envPass.compile(dummyCtx, makeEnvCompileData(FieldType.Texture2D, ResourceFormat.RGBA32Float))).not.toThrow();

        // DeferredLighting format, type, buffer-size, and paired-connection validation
        const dl = new DeferredLighting(fakeDevice, new Properties({ shadowMode: "None", requirePrefiltered: true }));
        const makeDlCompileData = (opts: {
            prefilterType?: FieldType;
            prefilterFmt?: ResourceFormat;
            prefilterSamples?: number;
            prefilterArray?: number;
            shBytes?: number | null;
            shType?: FieldType;
            skyFmt?: ResourceFormat;
            bentFmt?: ResourceFormat;
        }) => {
            const connected = new RenderPassReflection();
            connected.addOutput("vbuffer", "vb").texture2D(64, 64).format(ResourceFormat.RGBA32Uint);
            const hasPrefilter =
                opts.prefilterFmt !== undefined ||
                opts.prefilterType !== undefined ||
                opts.prefilterSamples !== undefined ||
                opts.prefilterArray !== undefined;
            if (hasPrefilter) {
                const f = connected
                    .addOutput("envPrefiltered", "cube")
                    .resourceType(
                        opts.prefilterType ?? FieldType.TextureCube,
                        64,
                        64,
                        1,
                        opts.prefilterSamples ?? 1,
                        6,
                        opts.prefilterArray ?? 1,
                    )
                    .format(opts.prefilterFmt ?? ResourceFormat.RGBA16Float);
                if (opts.prefilterSamples !== undefined) f.sampleCount = opts.prefilterSamples;
            }
            if (opts.shBytes !== null) {
                const shBytes = opts.shBytes ?? kEnvIrradianceSHBytes;
                if (opts.shType && opts.shType !== FieldType.RawBuffer) {
                    connected.addOutput("envIrradianceSH", "sh").texture2D(shBytes, 1).format(ResourceFormat.RGBA32Float);
                } else if (hasPrefilter || opts.shBytes !== undefined) {
                    connected.addOutput("envIrradianceSH", "sh").rawBuffer(shBytes);
                }
            }
            connected.addOutput("skyIndirect", "sky").texture2D(64, 64).format(opts.skyFmt ?? ResourceFormat.RGBA32Float);
            if (opts.bentFmt !== undefined) {
                connected.addOutput("bentNormal", "bent").texture2D(64, 64).format(opts.bentFmt);
            }
            return { defaultTexDims: [64, 64] as [number, number], connectedResources: connected };
        };

        expect(() => dl.compile(dummyCtx, makeDlCompileData({ prefilterFmt: ResourceFormat.R32Uint }))).toThrow(/filterable/i);
        expect(() => dl.compile(dummyCtx, makeDlCompileData({ prefilterType: FieldType.Texture2D }))).toThrow(/TextureCube/);
        expect(() => dl.compile(dummyCtx, makeDlCompileData({ prefilterSamples: 4 }))).toThrow(/sampleCount/i);
        expect(() => dl.compile(dummyCtx, makeDlCompileData({ prefilterArray: 2 }))).toThrow(/arraySize/i);
        expect(() => dl.compile(dummyCtx, makeDlCompileData({ prefilterFmt: ResourceFormat.RGBA16Float, shBytes: null }))).toThrow(
            /connected together/i,
        );
        expect(() => dl.compile(dummyCtx, makeDlCompileData({ shBytes: kEnvIrradianceSHBytes }))).toThrow(/connected together/i);
        expect(() => dl.compile(dummyCtx, makeDlCompileData({ prefilterFmt: ResourceFormat.RGBA16Float, shBytes: 64 }))).toThrow(
            /144-byte RawBuffer/,
        );
        expect(() => dl.compile(dummyCtx, makeDlCompileData({ skyFmt: ResourceFormat.R32Uint }))).toThrow(/RGBA32Float or RGBA16Float/);
        expect(() => dl.compile(dummyCtx, makeDlCompileData({ bentFmt: ResourceFormat.R32Uint }))).toThrow(/RGBA32Float or RGBA16Float/);

        // Validate DL.envMap full-resolution background override format & paired prefilter requirement
        const badBgConn = new RenderPassReflection();
        badBgConn.addOutput("vbuffer", "vb").texture2D(64, 64).format(ResourceFormat.RGBA32Uint);
        badBgConn.addOutput("envMap", "bg").texture2D(64, 32).format(ResourceFormat.R32Uint);
        expect(() => dl.compile(dummyCtx, { defaultTexDims: [64, 64], connectedResources: badBgConn })).toThrow(/filterable/i);

        const unpairedBgConn = new RenderPassReflection();
        unpairedBgConn.addOutput("vbuffer", "vb").texture2D(64, 64).format(ResourceFormat.RGBA32Uint);
        unpairedBgConn.addOutput("envMap", "bg").texture2D(64, 32).format(ResourceFormat.RGBA16Float);
        expect(() => dl.compile(dummyCtx, { defaultTexDims: [64, 64], connectedResources: unpairedBgConn })).toThrow(
            /requires connected 'envPrefiltered' and 'envIrradianceSH'/i,
        );

        const dlNoF32 = new DeferredLighting(noFloat32FilterDevice, new Properties({ shadowMode: "None", requirePrefiltered: true }));
        expect(() => dlNoF32.compile(dummyCtx, makeDlCompileData({ prefilterFmt: ResourceFormat.RGBA32Float }))).toThrow(
            /filterable/i,
        );
        expect(() => dlNoF32.compile(dummyCtx, makeDlCompileData({ prefilterFmt: ResourceFormat.RGBA16Float }))).not.toThrow();
        expect(() => dl.compile(dummyCtx, makeDlCompileData({ prefilterFmt: ResourceFormat.RGBA32Float }))).not.toThrow();
    });

    it("preserves upstream Google Filament 2015 AOSP copyright notices and full 2023 Apache-2.0 license text", () => {
        const here = path.dirname(fileURLToPath(import.meta.url));
        const repoRoot = path.resolve(here, "../../..");

        const licenseText = fs.readFileSync(path.resolve(repoRoot, "licenses/Filament-Apache-2.0.txt"), "utf8");
        expect(licenseText).toContain("Apache License");
        expect(licenseText).toContain("Version 2.0, January 2004");
        expect(licenseText).toContain("Copyright 2023 The Android Open Source Project");
        expect(licenseText).not.toContain("[yyyy]");
        expect(licenseText).not.toContain("[name of copyright owner]");

        const notices = fs.readFileSync(path.resolve(repoRoot, "THIRD-PARTY-NOTICES.md"), "utf8");
        expect(notices).toContain("Google Filament");
        expect(notices).toContain("Copyright (C) 2015 The Android Open Source Project");
        expect(notices).toContain("Copyright 2023 The Android Open Source Project");

        const adaptedFiles = [
            "packages/render-passes/src/RasterLighting/EnvPrefilter.slangh",
            "packages/render-passes/src/RasterLighting/EnvPrefilterCapture.cs.slang",
            "packages/render-passes/src/RasterLighting/EnvPrefilterDownsample.cs.slang",
            "packages/render-passes/src/RasterLighting/EnvPrefilterSpecular.cs.slang",
            "packages/render-passes/src/RasterLighting/EnvPrefilterSH.cs.slang",
            "packages/render-passes/src/RasterLighting/EnvPrefilterPass.ts",
        ];
        for (const rel of adaptedFiles) {
            const src = fs.readFileSync(path.resolve(repoRoot, rel), "utf8");
            expect(src).toContain("Copyright (C) 2015 The Android Open Source Project");
            expect(src).toContain("Apache License, Version 2.0");
        }
    });

    it("migrates all production raster graph factories to EnvPrefilterPass with explicit properties and paired edges (B4)", async () => {
        const here = path.dirname(fileURLToPath(import.meta.url));
        const repoRoot = path.resolve(here, "../../..");

        // Check StereoViews.ts and TrueWideAngleProjection.ts built-in view graph factories.
        for (const rel of [
            "packages/render-passes/src/Camera/StereoViews.ts",
            "packages/render-passes/src/Lens/TrueWideAngleProjection.ts",
        ]) {
            const src = fs.readFileSync(path.resolve(repoRoot, rel), "utf8");
            expect(src).toContain('"EnvPrefilterPass"');
            expect(src).toMatch(/resolution:\s*256,\s*mipLevels:\s*6,\s*sampleCount:\s*256,\s*updatePolicy:\s*"OnChange"/);
            expect(src).toContain('"ForwardTranslucency"');
            expect(src).not.toContain('"GlassRefraction"');
            expect(src).toContain('addEdge("Env.envPrefiltered", "Lighting.envPrefiltered")');
            expect(src).toContain('addEdge("Env.envIrradianceSH", "Lighting.envIrradianceSH")');
            expect(src).toContain('addEdge("Env.envPrefiltered", "Translucency.envPrefiltered")');
            expect(src).toContain('addEdge("Env.envIrradianceSH", "Translucency.envIrradianceSH")');
        }

        // Check exported physicsRenderGraph() directly.
        const physicsMod = await import(path.resolve(repoRoot, "v2r/examples/physics-replay.mjs"));
        const physIr = physicsMod.physicsRenderGraph();
        const envPass = physIr.passes.find((p: { id: string; type: string }) => p.type === "EnvPrefilterPass");
        expect(envPass).toEqual({
            id: "Env",
            type: "EnvPrefilterPass",
            params: { resolution: 256, mipLevels: 6, sampleCount: 256, updatePolicy: "OnChange" },
        });
        expect(physIr.edges).toContain("Env.envPrefiltered -> Light.envPrefiltered");
        expect(physIr.edges).toContain("Env.envIrradianceSH -> Light.envIrradianceSH");
        expect(physIr.edges).toContain("Env.envPrefiltered -> Translucency.envPrefiltered");
        expect(physIr.edges).toContain("Env.envIrradianceSH -> Translucency.envIrradianceSH");

        // Check all V2R example and validation raster graph definitions.
        const v2rFactories = [
            "v2r/examples/physics-replay.mjs",
            "v2r/examples/particle-baffle.mjs",
            "v2r/validation/renderer-controls.mjs",
            "v2r/validation/imported-renderer-controls.mjs",
            "v2r/validation/imported-light-reference.mjs",
            "v2r/validation/scene-light-replay.mjs",
        ];
        for (const rel of v2rFactories) {
            const src = fs.readFileSync(path.resolve(repoRoot, rel), "utf8");
            expect(src, rel).toContain('type: "EnvPrefilterPass"');
            expect(src, rel).toMatch(/resolution:\s*256,\s*mipLevels:\s*6,\s*sampleCount:\s*256,\s*updatePolicy:\s*"OnChange"/);
            expect(src, rel).toContain('type: "ForwardTranslucency"');
            expect(src, rel).not.toContain('type: "GlassRefraction"');
            expect(src, rel).toContain("Env.envPrefiltered -> Light.envPrefiltered");
            expect(src, rel).toContain("Env.envIrradianceSH -> Light.envIrradianceSH");
            expect(src, rel).toContain("Env.envPrefiltered -> Translucency.envPrefiltered");
            expect(src, rel).toContain("Env.envIrradianceSH -> Translucency.envIrradianceSH");
        }
        // imported-renderer-controls.mjs has both main graph and lensGraph edge arrays.
        const impControls = fs.readFileSync(path.resolve(repoRoot, "v2r/validation/imported-renderer-controls.mjs"), "utf8");
        expect((impControls.match(/Env\.envPrefiltered -> Light\.envPrefiltered/g) ?? []).length).toBe(2);
        expect((impControls.match(/Env\.envIrradianceSH -> Light\.envIrradianceSH/g) ?? []).length).toBe(2);
        expect((impControls.match(/Env\.envPrefiltered -> Translucency\.envPrefiltered/g) ?? []).length).toBe(2);
        expect((impControls.match(/Env\.envIrradianceSH -> Translucency\.envIrradianceSH/g) ?? []).length).toBe(2);

        // Ensure EnvPrefilterSpecular.cs.slang has no tuned horizonMaxLod constant (r2 non-blocking 1).
        const specSrc = fs.readFileSync(
            path.resolve(repoRoot, "packages/render-passes/src/RasterLighting/EnvPrefilterSpecular.cs.slang"),
            "utf8",
        );
        expect(specSrc).not.toContain("horizonMaxLod");

        // A357 (D141 A): GlassRefraction stays registered as an explicit optional named node with EnvSH via EnvPrefilterPass,
        // and ForwardTranslucency supports skyLighting 'SH' only when paired EnvPrefilterPass edges are connected.
        const stubDev = {
            limits: { maxBufferSize: 1e9, maxStorageBufferBindingSize: 1e9 },
            gpuDevice: { features: new Set<string>(["float32-filterable"]) },
        } as unknown as Device;
        const glass = createPass(stubDev, "GlassRefraction", { requirePrefiltered: true });
        const glassExpansion = glass.expandGraph!("Glass", () => {});
        glassExpansion.configure!(new Set(["vbuffer", "color", "envPrefiltered", "envIrradianceSH"]));
        expect(glassExpansion.inputs.envIrradianceSH).toEqual([
            "Glass.envIrradianceSH",
            "Glass__ReceiverShading.envIrradianceSH",
            "Glass__SharpHitLighting.envIrradianceSH",
        ]);
        const glassTs = fs.readFileSync(path.resolve(repoRoot, "packages/render-passes/src/Glass/GlassRefraction.ts"), "utf8");
        expect(glassTs).not.toContain("EnvSH.cs.slang");

        const dummyCtx = {} as Parameters<EnvPrefilterPass["compile"]>[0];
        const pyramid = createPass(stubDev, "SceneColorPyramid", {}).reflect({ defaultTexDims: [8, 8] });
        const opaque = createPass(stubDev, "GBufferRaster", { alphaBlendPolicy: "Exclude", transmissionPolicy: "Exclude" })
            .reflect({ defaultTexDims: [8, 8] });
        const fwdUnwired = createPass(stubDev, "ForwardTranslucency", { skyLighting: "SH" });
        const baseConn = new RenderPassReflection();
        baseConn.addConnectedField("color", pyramid.getField("pyramid")!);
        baseConn.addConnectedField("depth", opaque.getField("depth")!);
        expect(() => fwdUnwired.compile(dummyCtx, { defaultTexDims: [8, 8], connectedResources: baseConn })).toThrow(/envIrradianceSH/);

        const fwdWired = createPass(stubDev, "ForwardTranslucency", { requirePrefiltered: true, skyLighting: "SH" });
        const shConn = new RenderPassReflection();
        shConn.addConnectedField("color", pyramid.getField("pyramid")!);
        shConn.addConnectedField("depth", opaque.getField("depth")!);
        shConn.addOutput("envPrefiltered", "cube").textureCube(32, 32, 6).format(ResourceFormat.RGBA16Float);
        shConn.addOutput("envIrradianceSH", "sh").rawBuffer(kEnvIrradianceSHBytes);
        expect(() => fwdWired.compile(dummyCtx, {
            defaultTexDims: [8, 8],
            connectedResources: shConn,
            inputSource: (port) =>
                port === "envPrefiltered" ? { owner: "Env", type: "EnvPrefilterPass", field: "envPrefiltered" }
                : port === "envIrradianceSH" ? { owner: "Env", type: "EnvPrefilterPass", field: "envIrradianceSH" }
                : undefined,
        })).not.toThrow();
    });
});
