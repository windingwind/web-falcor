/**
 * CPU contract tests for A340 G18: PhysicalSky `env` output edge into EnvPrefilterPass `envMap`.
 */
import { describe, expect, it } from "vitest";
import { FieldType, Properties, ResourceFormat, type Device, type RenderContext } from "@web-falcor/falcor";
import { PhysicalSky, kDefaultPhysicalSky, kDefaultPhysicalSkyEnvWidth } from "../src/PhysicalSky/PhysicalSky.js";
import { EnvPrefilterPass } from "../src/RasterLighting/EnvPrefilterPass.js";

const stubDevice = {} as Device;
const noFloat32FilterDevice = {
    gpuDevice: { features: { has: (name: string) => name !== "float32-filterable" } },
} as unknown as Device;

describe("A340 G18: PhysicalSky env output -> EnvPrefilterPass.envMap", () => {
    it("reflects optional lat-long env output compatible with EnvPrefilterPass.compile()", () => {
        const sky = new PhysicalSky(stubDevice, new Properties({ envWidth: 512 }));
        const prefilter = new EnvPrefilterPass(stubDevice, new Properties({ resolution: 128, mipLevels: 5 }));

        const skyRefl = sky.reflect({ defaultTexDims: [640, 360] });
        const envOut = skyRefl.getField("env");
        expect(envOut).toBeDefined();
        expect(envOut!.isOutput()).toBe(true);
        expect(envOut!.isOptional()).toBe(true);
        expect(envOut!.type_).toBe(FieldType.Texture2D);
        expect(envOut!.width).toBe(512);
        expect(envOut!.height).toBe(256);
        expect(envOut!.format_).toBe(ResourceFormat.RGBA32Float);

        // Connecting PhysicalSky.env -> EnvPrefilterPass.envMap must pass compile validation.
        const connected = prefilter.reflect({ defaultTexDims: [640, 360] });
        const envIn = connected.getField("envMap")!;
        envIn.texture2D(envOut!.width, envOut!.height).format(envOut!.format_);
        expect(() => prefilter.compile({} as RenderContext, { defaultTexDims: [640, 360], connectedResources: connected })).not.toThrow();

        // Fallback to RGBA16Float on devices without float32-filterable.
        const sky16 = new PhysicalSky(noFloat32FilterDevice, new Properties({}));
        const envOut16 = sky16.reflect({ defaultTexDims: [640, 360] }).getField("env")!;
        expect(envOut16.format_).toBe(ResourceFormat.RGBA16Float);
        expect(envOut16.width).toBe(kDefaultPhysicalSkyEnvWidth);
        expect(envOut16.height).toBe(kDefaultPhysicalSkyEnvWidth >> 1);
    });

    it("validates envWidth and envWithSun atomically and preserves default property serialization", () => {
        const sky = new PhysicalSky(stubDevice, new Properties({}));
        expect(sky.envWidth).toBe(kDefaultPhysicalSkyEnvWidth);
        expect(sky.envWithSun).toBe(false);
        expect(sky.getProperties().toJSON()).toEqual({ ...kDefaultPhysicalSky });

        expect(() => sky.setProperties(new Properties({ envWidth: 127 }))).toThrow(/even/i);
        expect(() => sky.setProperties(new Properties({ envWidth: 16 }))).toThrow(/envWidth/i);
        expect(() => sky.setProperties(new Properties({ envWidth: 4096 }))).toThrow(/envWidth/i);
        expect(() => sky.setProperties(new Properties({ envWidth: 512, bogus: 1 }))).toThrow(/unknown property/i);
        expect(sky.envWidth).toBe(kDefaultPhysicalSkyEnvWidth);

        sky.setProperties(new Properties({ envWidth: 128, envWithSun: true }));
        expect(sky.getProperties().toJSON()).toMatchObject({ envWidth: 128, envWithSun: true });
        const roundTrip = new PhysicalSky(stubDevice, sky.getProperties());
        expect(roundTrip.envWidth).toBe(128);
        expect(roundTrip.envWithSun).toBe(true);
    });
});
