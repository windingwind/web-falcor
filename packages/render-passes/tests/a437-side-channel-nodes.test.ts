/** A437: CPU property, reflection, and atomic-update contract tests for LightAnimation, physics solver clock/actions, and PhysicsMeshWriteback. */
import { describe, expect, it } from "vitest";
import { FieldFlags, FieldType, Properties, ResourceFormat, createPass, type CompileData } from "@web-falcor/falcor";
import { describePropertyContract, kStubDevice } from "./helpers/propertyContract.js";
import "../src/index.js";

const kCompileData: CompileData = {
    defaultTexDims: [64, 64],
    defaultTexFormat: ResourceFormat.RGBA32Float,
};

describePropertyContract("LightAnimation", {
    enabled: false,
    mode: "LoadPose",
    time: 2.5,
    timeScale: 0.5,
    timeOffset: -0.25,
    loop: false,
});

describePropertyContract(
    "PhysicsMeshWriteback",
    {
        enabled: false,
        bindings: [{ mesh: 0, stride: 12, previous: 4, body: 0 }],
        resetMotion: true,
    },
    { anyTyped: ["bindings"] },
);

describe("A437 side-channel nodes: reflection and validation", () => {
    it("LightAnimation reflects optional clock/inState inputs and state output, and rejects invalid mode", () => {
        const pass = createPass(kStubDevice, "LightAnimation", new Properties());
        const refl = pass.reflect(kCompileData);
        for (const name of ["clock", "inState"] as const) {
            const f = refl.getField(name);
            expect(f, `missing optional input ${name}`).toBeDefined();
            expect((f!.flags_ & FieldFlags.Optional) !== 0).toBe(true);
        }
        expect(refl.getField("state")).toBeDefined();

        expect(() => pass.setProperties(new Properties({ mode: "InvalidMode" }))).toThrow(/mode/);
        expect(pass.getProperties().get("mode")).toBe("ExplicitTime");
    });

    it("PhysicsMeshWriteback reflects buffer/clock/inState inputs and deformState output, and rejects bad bindings", () => {
        const pass = createPass(kStubDevice, "PhysicsMeshWriteback", new Properties());
        const refl = pass.reflect(kCompileData);
        const buf = refl.getField("buffer");
        expect(buf).toBeDefined();
        expect(buf!.type_).toBe(FieldType.RawBuffer);
        for (const name of ["clock", "inState"] as const) {
            const f = refl.getField(name);
            expect(f, `missing optional input ${name}`).toBeDefined();
            expect((f!.flags_ & FieldFlags.Optional) !== 0).toBe(true);
        }
        expect(refl.getField("deformState")).toBeDefined();

        expect(() => pass.setProperties(new Properties({ bindings: [{ mesh: 0, stride: 12, bogus: 1 }] }))).toThrow(/unknown key/);
        expect(() => pass.setProperties(new Properties({ bindings: [{ mesh: 0, stride: 2 }] }))).toThrow(/stride/);
        expect(() => pass.setProperties(new Properties({ bindings: [{ mesh: 0, stride: 12, orientation: [4, 8] }] }))).toThrow(/orientation/);
        expect(pass.getProperties().get("bindings")).toEqual([]);
    });

    it("All 6 stepped physics solvers reflect an optional clock input", () => {
        for (const type of [
            "RigidBodies",
            "XPBDCloth",
            "XPBDSoftBody",
            "SPHLiquid",
            "SmokeFireGrid",
            "WorldParticlePhysics",
        ] as const) {
            const pass = createPass(kStubDevice, type, new Properties());
            const refl = pass.reflect(kCompileData);
            const clock = refl.getField("clock");
            expect(clock, `${type} missing optional clock input`).toBeDefined();
            expect((clock!.flags_ & FieldFlags.Optional) !== 0).toBe(true);
        }
    });

    it("Action-bearing physics solvers validate actions via setProperties atomically", () => {
        const rigid = createPass(kStubDevice, "RigidBodies", new Properties());
        rigid.setProperties(new Properties({
            actions: [{ step: 2, value: { kind: "impulse", body: 0, momentum: [5, 0, 0] } }],
        }));
        expect(rigid.getProperties().get("actions")).toEqual([
            { step: 2, value: { kind: "impulse", body: 0, momentum: [5, 0, 0] } },
        ]);
        expect(() => rigid.setProperties(new Properties({
            actions: [{ step: 0, value: { kind: "impulse", body: 0, momentum: [1, 0, 0] } }],
        }))).toThrow(/Physics step/);
        // Previous valid actions remain intact after throwing update.
        expect(rigid.getProperties().get("actions")).toEqual([
            { step: 2, value: { kind: "impulse", body: 0, momentum: [5, 0, 0] } },
        ]);

        const cloth = createPass(kStubDevice, "XPBDCloth", new Properties({
            actions: [{ step: 3, value: { kind: "wind", acceleration: [2, 0, 0] } }],
        }));
        expect(cloth.getProperties().get("actions")).toEqual([
            { step: 3, value: { kind: "wind", acceleration: [2, 0, 0] } },
        ]);

        const soft = createPass(kStubDevice, "XPBDSoftBody", new Properties({
            actions: [{ step: 4, value: { kind: "platen", height: 0.8 } }],
        }));
        expect(soft.getProperties().get("actions")).toEqual([
            { step: 4, value: { kind: "platen", height: 0.8 } },
        ]);

        const sph = createPass(kStubDevice, "SPHLiquid", new Properties({
            actions: [{ step: 5, value: { kind: "gate" } }],
        }));
        expect(sph.getProperties().get("actions")).toEqual([
            { step: 5, value: { kind: "gate" } },
        ]);

        const smoke = createPass(kStubDevice, "SmokeFireGrid", new Properties({
            actions: [{ step: 6, value: { kind: "emitter", enabled: false } }],
        }));
        expect(smoke.getProperties().get("actions")).toEqual([
            { step: 6, value: { kind: "emitter", enabled: false } },
        ]);
    });
});
