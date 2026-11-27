/** PhysicalSky sunSource: the default keeps sunDir; "sceneSun" follows the scene's sun light. */
import { describe, expect, it } from "vitest";
import { LightType, Properties, float3, type Device, type Scene } from "@web-falcor/falcor";
import { PhysicalSky, kDefaultPhysicalSky, sceneSunDirection } from "../src/PhysicalSky/PhysicalSky.js";

const device = {} as Device;
const unit = (v: number[]) => { const l = Math.hypot(...v); return v.map((x) => x / l); };
const light = (type: LightType, dir: number[]) => ({ type, dirW: new float3(dir[0]!, dir[1]!, dir[2]!) });
const sceneOf = (lights: unknown[]) => ({ activeLights: lights }) as unknown as Scene;

describe("PhysicalSky sunSource", () => {
    it("defaults to the fixed sunDir and serialises as before", () => {
        const sky = new PhysicalSky(device, new Properties({}));
        expect(sky.sunSource).toBe("fixed");
        expect(sky.getProperties().toJSON()).toEqual({ ...kDefaultPhysicalSky });
        sky.setScene(sceneOf([light(LightType.Distant, [0, -1, 0])]));
        expect(sky.sunDirection).toEqual(unit(kDefaultPhysicalSky.sunDir));
    });

    it("follows the first active sun, then a directional light, then sunDir", () => {
        const sky = new PhysicalSky(device, new Properties({ sunSource: "sceneSun", sunDir: [0, 1, 0] }));
        expect(sky.getProperties().toJSON()).toMatchObject({ sunSource: "sceneSun" });
        sky.setScene(sceneOf([light(LightType.Point, [1, 0, 0]), light(LightType.Directional, [0, 0, -1]), light(LightType.Distant, [-1, -1, 0])]));
        sky.sunDirection.forEach((v, i) => expect(v).toBeCloseTo(unit([1, 1, 0])[i]!, 6));
        sky.setScene(sceneOf([light(LightType.Directional, [0, 0, -1])]));
        expect(sky.sunDirection).toEqual([-0, -0, 1]);
        sky.setScene(sceneOf([]));
        expect(sky.sunDirection).toEqual([0, 1, 0]);
        expect(sceneSunDirection(null)).toBeNull();
    });

    it("round-trips and rejects unknown sources", () => {
        const sky = new PhysicalSky(device, new Properties({ sunSource: "sceneSun" }));
        expect(new PhysicalSky(device, sky.getProperties()).sunSource).toBe("sceneSun");
        expect(() => new PhysicalSky(device, new Properties({ sunSource: "keyLight" }))).toThrow(/sunSource/);
    });
});
