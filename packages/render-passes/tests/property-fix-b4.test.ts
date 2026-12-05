/** A221 review fix B4: a changed Composite/CrossFade outputFormat requests a recompile and reaches reflect(). */

import { describe, expect, it } from "vitest";
import { Properties, ResourceFormat, createPass } from "@web-falcor/falcor";
import { kStubDevice } from "./helpers/propertyContract.js";

const make = (type: string, props: Record<string, unknown> = {}) => createPass(kStubDevice, type, new Properties(props as never));
const outFormat = (pass: ReturnType<typeof make>) => pass.reflect({} as never).getField("out")!.format_;

describe.each(["Composite", "CrossFade"])("%s outputFormat update", (type) => {
    it("requests a recompile and reflects the new format", () => {
        const pass = make(type);
        pass.recompileRequested = false;
        expect(outFormat(pass)).toBe(ResourceFormat.RGBA32Float);
        pass.setProperties(new Properties({ outputFormat: "RGBA16Float" } as never));
        expect(pass.recompileRequested).toBe(true);
        expect(outFormat(pass)).toBe(ResourceFormat.RGBA16Float);
        expect(pass.getProperties().toJSON().outputFormat).toBe("RGBA16Float");
    });

    it("accepts a numeric format and requests no recompile for an unchanged format or other properties", () => {
        const pass = make(type);
        pass.recompileRequested = false;
        pass.setProperties(new Properties({ outputFormat: "RGBA32Float" } as never));
        pass.setProperties(new Properties({ outputFormat: ResourceFormat.RGBA32Float } as never));
        expect(pass.recompileRequested).toBe(false);
        pass.setProperties(new Properties({ outputFormat: ResourceFormat.RGBA16Float } as never));
        expect(pass.recompileRequested).toBe(true);
        expect(pass.getProperties().toJSON().outputFormat).toBe("RGBA16Float");
    });

    it("a rejected update neither changes the format nor requests a recompile", () => {
        const pass = make(type);
        pass.recompileRequested = false;
        expect(() => pass.setProperties(new Properties({ outputFormat: "Nope" } as never))).toThrow();
        expect(pass.recompileRequested).toBe(false);
        expect(outFormat(pass)).toBe(ResourceFormat.RGBA32Float);
    });
});
