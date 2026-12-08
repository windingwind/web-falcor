/** A444 piece 2: CPU contract tests for rerouting pixel-art, bloom, chromatic-aberration, film-grain, and vignette to existing engine nodes. */
import { afterAll, describe, expect, it, vi } from "vitest";
import { ComputePass, Properties, createPass } from "@web-falcor/falcor";
import { kStubDevice } from "./helpers/propertyContract.js";
import { kReroutedEngineEffects } from "../../../v2r/project/effect-routes.js";
import "../src/index.js";

vi.spyOn(ComputePass, "create").mockImplementation(() => ({}) as ComputePass);
afterAll(() => vi.restoreAllMocks());

describe("A444 piece 2: 5 rerouted effects use conforming engine nodes", () => {
    it("canonical route map targets PixelateV2, SimplePostFX, and SensorNoise with valid default params", () => {
        expect(Object.keys(kReroutedEngineEffects).sort()).toEqual([
            "bloom",
            "chromatic-aberration",
            "film-grain",
            "pixel-art",
            "vignette",
        ]);
        for (const route of Object.values(kReroutedEngineEffects)) {
            const pass = createPass(kStubDevice, route.enginePassType, new Properties(route.defaultParams as never));
            expect(pass).toBeDefined();
            expect(() => pass.setProperties(new Properties({ bogusA444Key: 1 }))).toThrow(/unknown/i);
        }
    });
});
