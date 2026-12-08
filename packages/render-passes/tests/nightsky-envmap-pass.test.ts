/**
 * CPU contract tests for A369 (NightSky + HDRI/environment graph nodes):
 *  - ProceduralNightSky `env` output & `envIn` input edges -> EnvPrefilterPass.envMap
 *  - EnvMapPass HDRI graph node (`envIn`, `dst`, `env`, intensity/tint/rotation/backgroundColor)
 */
import { describe, expect, it } from "vitest";
import { FieldType, Properties, RenderData, RenderPass, RenderPassReflection, ResourceFormat, Texture, type Device, type RenderContext } from "@web-falcor/falcor";
import {
    ProceduralNightSky,
    kDefaultNightSky,
    kDefaultNightSkyEnvWidth,
} from "../src/Sky/ProceduralNightSky.js";
import { EnvMapPass, kDefaultEnvMapPass, kDefaultEnvMapPassWidth } from "../src/Sky/EnvMapPass.js";
import { EnvPrefilterPass } from "../src/RasterLighting/EnvPrefilterPass.js";
import { PathTracer } from "../src/PathTracer/PathTracer.js";

const stubDevice = {} as Device;
const noFloat32FilterDevice = {
    gpuDevice: { features: { has: (name: string) => name !== "float32-filterable" } },
} as unknown as Device;

describe("A369: ProceduralNightSky env edge + EnvMapPass HDRI graph node", () => {
    it("ProceduralNightSky reflects optional dst, envIn, and env compatible with EnvPrefilterPass", () => {
        const sky = new ProceduralNightSky(stubDevice, new Properties({ envWidth: 512 }));
        const prefilter = new EnvPrefilterPass(stubDevice, new Properties({ resolution: 64, mipLevels: 5 }));

        const refl = sky.reflect({ defaultTexDims: [640, 360] });
        expect(refl.getField("dst")!.isOptional()).toBe(true);
        expect(refl.getField("envIn")!.isOptional()).toBe(true);

        const envOut = refl.getField("env")!;
        expect(envOut.isOutput()).toBe(true);
        expect(envOut.isOptional()).toBe(true);
        expect(envOut.type_).toBe(FieldType.Texture2D);
        expect(envOut.width).toBe(512);
        expect(envOut.height).toBe(256);
        expect(envOut.format_).toBe(ResourceFormat.RGBA32Float);

        // Connect ProceduralNightSky.env -> EnvPrefilterPass.envMap.
        const connected = prefilter.reflect({ defaultTexDims: [640, 360] });
        connected.getField("envMap")!.texture2D(envOut.width, envOut.height).format(envOut.format_);
        expect(() =>
            prefilter.compile({} as RenderContext, { defaultTexDims: [640, 360], connectedResources: connected }),
        ).not.toThrow();

        // Fallback to RGBA16Float when float32-filterable is unavailable.
        const sky16 = new ProceduralNightSky(noFloat32FilterDevice, new Properties({}));
        const env16 = sky16.reflect({ defaultTexDims: [640, 360] }).getField("env")!;
        expect(env16.format_).toBe(ResourceFormat.RGBA16Float);
        expect(env16.width).toBe(kDefaultNightSkyEnvWidth);
        expect(env16.height).toBe(kDefaultNightSkyEnvWidth >> 1);
    });

    it("ProceduralNightSky validates envWidth atomically and preserves default property serialization", () => {
        const sky = new ProceduralNightSky(stubDevice, new Properties({}));
        expect(sky.envWidth).toBe(kDefaultNightSkyEnvWidth);
        expect(sky.getProperties().toJSON()).toEqual({ ...kDefaultNightSky });

        expect(() => sky.setProperties(new Properties({ envWidth: 127 }))).toThrow(/even/i);
        expect(() => sky.setProperties(new Properties({ envWidth: 16 }))).toThrow(/envWidth/i);
        expect(() => sky.setProperties(new Properties({ envWidth: 4096 }))).toThrow(/envWidth/i);
        expect(() => sky.setProperties(new Properties({ envWidth: 512, bogus: 1 }))).toThrow(/unknown property/i);
        expect(sky.envWidth).toBe(kDefaultNightSkyEnvWidth);

        sky.setProperties(new Properties({ envWidth: 128 }));
        expect(sky.getProperties().toJSON()).toMatchObject({ envWidth: 128 });
        expect(new ProceduralNightSky(stubDevice, sky.getProperties()).envWidth).toBe(128);
    });

    it("EnvMapPass reflects env/dst/envIn, connects to ProceduralNightSky & EnvPrefilterPass, and validates properties atomically", () => {
        const envPass = new EnvMapPass(stubDevice, new Properties({}));
        expect(envPass.params).toEqual(kDefaultEnvMapPass);
        expect(envPass.getProperties().toJSON()).toEqual({
            intensity: 1,
            tint: [1, 1, 1],
            rotation: [0, 0, 0],
            backgroundColor: [0, 0, 0],
        });

        expect(() => envPass.setProperties(new Properties({ intensity: -1 }))).toThrow(/intensity/i);
        expect(() => envPass.setProperties(new Properties({ tint: [-0.1, 1, 1] }))).toThrow(/tint/i);
        expect(() => envPass.setProperties(new Properties({ envWidth: 63 }))).toThrow(/even/i);
        expect(() => envPass.setProperties(new Properties({ intensity: 2, nope: true }))).toThrow(/unknown property/i);
        expect(envPass.params.intensity).toBe(1);

        envPass.setProperties(
            new Properties({
                intensity: 2.5,
                tint: [1, 0.8, 0.6],
                rotation: [10, 90, -5],
                backgroundColor: [0.1, 0.2, 0.3],
                envWidth: 512,
            }),
        );
        const rt = new EnvMapPass(stubDevice, envPass.getProperties());
        expect(rt.params).toEqual({
            intensity: 2.5,
            tint: [1, 0.8, 0.6],
            rotation: [10, 90, -5],
            backgroundColor: [0.1, 0.2, 0.3],
            envWidth: 512,
        });

        // Chain EnvMapPass.env -> ProceduralNightSky.envIn -> EnvPrefilterPass.envMap.
        const envOut = rt.reflect({ defaultTexDims: [640, 360] }).getField("env")!;
        expect(envOut.width).toBe(512);
        expect(envOut.height).toBe(256);

        const night = new ProceduralNightSky(stubDevice, new Properties({ composite: "add", envWidth: 512 }));
        const nightConn = night.reflect({ defaultTexDims: [640, 360] });
        nightConn.getField("envIn")!.texture2D(envOut.width, envOut.height).format(envOut.format_);
        expect(() => night.compile({} as RenderContext, { defaultTexDims: [640, 360], connectedResources: nightConn })).not.toThrow();

        // Reject TextureCube on envIn for both passes.
        nightConn.getField("envIn")!.textureCube(64, 64, 1).format(ResourceFormat.RGBA16Float);
        expect(() => night.compile({} as RenderContext, { defaultTexDims: [640, 360], connectedResources: nightConn })).toThrow(/Texture2D/);

        const envConn = rt.reflect({ defaultTexDims: [640, 360] });
        envConn.getField("envIn")!.textureCube(64, 64, 1).format(ResourceFormat.RGBA16Float);
        expect(() => rt.compile({} as RenderContext, { defaultTexDims: [640, 360], connectedResources: envConn })).toThrow(/Texture2D/);

        // Default width check on non-float32-filterable device.
        const env16 = new EnvMapPass(noFloat32FilterDevice, new Properties({})).reflect({ defaultTexDims: [640, 360] }).getField("env")!;
        expect(env16.width).toBe(kDefaultEnvMapPassWidth);
        expect(env16.format_).toBe(ResourceFormat.RGBA16Float);
    });

    it("A434: ProceduralNightSky reflects optional clock/cameraState and EnvMapPass reflects cameraState + validates envFile", () => {
        const sky = new ProceduralNightSky(stubDevice, new Properties({}));
        const skyRefl = sky.reflect({ defaultTexDims: [320, 180] });
        expect(skyRefl.getField("clock")?.isOptional()).toBe(true);
        expect(skyRefl.getField("cameraState")?.isOptional()).toBe(true);

        const envPass = new EnvMapPass(stubDevice, new Properties({}));
        const envRefl = envPass.reflect({ defaultTexDims: [320, 180] });
        expect(envRefl.getField("cameraState")?.isOptional()).toBe(true);
        expect(envPass.getProperties().has("envFile")).toBe(false);

        expect(() => envPass.setProperties(new Properties({ envFile: 123 as unknown as string }))).toThrow(/envFile/i);
        envPass.setProperties(new Properties({ envFile: "sky/sunset.hdr", intensity: 1.5 }));
        expect(envPass.getProperties().get("envFile")).toBe("sky/sunset.hdr");
        const rt = new EnvMapPass(stubDevice, envPass.getProperties());
        expect(rt.getProperties().get("envFile")).toBe("sky/sunset.hdr");
        expect(rt.params.intensity).toBe(1.5);
    });

    it("A450: EnvMapPass overrides initAsync, fails closed when envFile is unloaded, and PathTracer accepts optional envMap Texture2D", () => {
        const envPass = new EnvMapPass(stubDevice, new Properties({ envFile: "sky/sunset.hdr" }));
        expect(envPass.initAsync).not.toBe(RenderPass.prototype.initAsync);

        // Execute fails closed when envFile is configured without initAsync() having loaded it.
        const fakeDst = Object.assign(Object.create(Texture.prototype), { width: 8, height: 8 }) as Texture;
        const rd = new RenderData(new Map([["dst", fakeDst]]), [8, 8]);
        expect(() => envPass.execute({} as RenderContext, rd)).toThrow(/not loaded yet/i);

        // PathTracer reflects optional envMap Texture2D compatible with EnvMapPass.env / ProceduralNightSky.env.
        const pt = new PathTracer(stubDevice, new Properties({}));
        const ptRefl = pt.reflect({ defaultTexDims: [320, 180] });
        const envField = ptRefl.getField("envMap")!;
        expect(envField.isInput()).toBe(true);
        expect(envField.isOptional()).toBe(true);
        expect(envField.type_).toBe(FieldType.Texture2D);

        const envOut = envPass.reflect({ defaultTexDims: [320, 180] }).getField("env")!;
        const ptConn = new RenderPassReflection();
        ptConn.addInput("envMap", "envMap").texture2D(envOut.width, envOut.height).format(envOut.format_);
        expect(() => pt.compile({} as RenderContext, { defaultTexDims: [320, 180], connectedResources: ptConn })).not.toThrow();

        // Reject TextureCube on PathTracer.envMap.
        const ptCubeConn = new RenderPassReflection();
        ptCubeConn.addInput("envMap", "envMap").textureCube(64, 64, 1).format(ResourceFormat.RGBA16Float);
        expect(() => pt.compile({} as RenderContext, { defaultTexDims: [320, 180], connectedResources: ptCubeConn })).toThrow(/Texture2D/);
    });
});
