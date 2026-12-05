/** CPU unit tests for Mitsuba 3 Core (<default>, <include>, shapegroup/instance, principled/blendbsdf/normalmap/mask/null, directional/point/spot emitters). */
import { describe, expect, it } from "vitest";
import { parseMitsubaToBuilder } from "../src/Scene/Importer/MitsubaImporter.js";
import { LightType } from "../src/Scene/SceneData.js";

describe("MitsubaImporter Mitsuba 3 Core: <default> and <include>", () => {
    it("substitutes <default> parameters ($name / ${name}), respects caller overrides, and splices <include> files", async () => {
        const subXml = `
            <scene version="3.0.0">
                <emitter type="point" id="subLight">
                    <point name="position" x="$lx" y="2" z="0"/>
                    <rgb name="intensity" value="5, 4, 3"/>
                </emitter>
            </scene>
        `;
        const mainXml = `
            <scene version="3.0.0">
                <default name="lx" value="1.5"/>
                <default name="rough" value="0.25"/>
                <include filename="lights.xml"/>
                <shape type="sphere" id="s1">
                    <float name="radius" value="1"/>
                    <bsdf type="principled" id="gold">
                        <rgb name="base_color" value="0.9, 0.7, 0.2"/>
                        <float name="metallic" value="0.95"/>
                        <float name="roughness" value="\${rough}"/>
                        <float name="eta" value="1.5"/>
                    </bsdf>
                </shape>
            </scene>
        `;
        const builder = await parseMitsubaToBuilder(mainXml, "", {
            defaults: { lx: "3.0" }, // caller override must win over <default name="lx" value="1.5"/>
            readInclude: async (fn) => {
                if (fn === "lights.xml") return subXml;
                throw new Error(`unexpected include ${fn}`);
            },
        });
        expect(builder.lights).toHaveLength(1);
        expect(builder.lights[0]!.lightType).toBe(LightType.Point);
        expect(builder.lights[0]!.position.x).toBeCloseTo(3.0, 5);
        expect(builder.lights[0]!.intensity.x).toBeCloseTo(5, 5);

        const mats = (builder as unknown as { meshMaterials: Array<{ metallic?: number; roughness?: number; baseColor?: { x: number; y: number; z: number } }> }).meshMaterials;
        expect(mats).toHaveLength(1);
        expect(mats[0]!.metallic).toBeCloseTo(0.95, 5);
        expect(mats[0]!.roughness).toBeCloseTo(0.25, 5);
        expect(mats[0]!.baseColor!.x).toBeCloseTo(0.9, 5);
    });

    it("rejects undefined <default> variables and circular <include> cycles (R7)", async () => {
        await expect(
            parseMitsubaToBuilder('<scene version="3.0.0"><shape type="sphere"><float name="radius" value="$missing"/></shape></scene>'),
        ).rejects.toThrow(/undefined <default>/);

        await expect(
            parseMitsubaToBuilder('<scene version="3.0.0"><include filename="a.xml"/></scene>', "", {
                readInclude: async (fn) => (fn === "a.xml" ? '<scene version="3.0.0"><include filename="b.xml"/></scene>' : '<scene version="3.0.0"><include filename="a.xml"/></scene>'),
            }),
        ).rejects.toThrow(/circular <include>/);
    });
});

describe("MitsubaImporter Mitsuba 3 Core: shapegroup & instance", () => {
    it("instantiates one shapegroup mesh across multiple world transforms and rejects missing targets (R7)", async () => {
        const xml = `
            <scene version="3.0.0">
                <shape type="shapegroup" id="unitBox">
                    <shape type="cube" id="c0">
                        <bsdf type="diffuse"><rgb name="reflectance" value="0.2, 0.6, 0.8"/></bsdf>
                    </shape>
                </shape>
                <shape type="instance" id="instA">
                    <ref id="unitBox"/>
                    <transform name="to_world"><translate x="-2" y="0" z="0"/></transform>
                </shape>
                <shape type="instance" id="instB">
                    <ref id="unitBox"/>
                    <transform name="to_world"><translate x="4" y="1" z="0"/></transform>
                </shape>
            </scene>
        `;
        const builder = await parseMitsubaToBuilder(xml);
        const internal = builder as unknown as {
            meshGeometry: unknown[];
            meshInstanced: Map<number, { transform: unknown; nodeID: number }[]>;
        };
        expect(internal.meshGeometry).toHaveLength(1);
        expect(internal.meshInstanced.get(0)).toHaveLength(2);

        await expect(
            parseMitsubaToBuilder('<scene version="3.0.0"><shape type="instance" id="bad"><ref id="nope"/></shape></scene>'),
        ).rejects.toThrow(/missing or non-shapegroup/);
    });
});

describe("MitsubaImporter Mitsuba 3 Core: BSDFs & directional/point/spot emitters", () => {
    it("builds blendbsdf, mask, null, and directional/spot emitters with strict R7 validation", async () => {
        const xml = `
            <scene version="3.0.0">
                <emitter type="directional" id="sun">
                    <vector name="direction" x="0" y="-1" z="0"/>
                    <rgb name="irradiance" value="3, 2.8, 2.5"/>
                </emitter>
                <emitter type="spot" id="spot1">
                    <transform name="to_world"><translate x="0" y="4" z="0"/></transform>
                    <rgb name="intensity" value="10, 10, 10"/>
                    <float name="cutoff_angle" value="30"/>
                    <float name="beam_width" value="20"/>
                </emitter>
                <shape type="sphere" id="sBlend">
                    <bsdf type="blendbsdf" id="b1">
                        <float name="weight" value="0.5"/>
                        <bsdf type="principled"><rgb name="base_color" value="1, 0, 0"/><float name="metallic" value="0"/><float name="roughness" value="0.8"/></bsdf>
                        <bsdf type="principled"><rgb name="base_color" value="0, 0, 1"/><float name="metallic" value="1"/><float name="roughness" value="0.2"/></bsdf>
                    </bsdf>
                </shape>
                <shape type="sphere" id="sNull">
                    <bsdf type="null" id="n1"/>
                </shape>
            </scene>
        `;
        const builder = await parseMitsubaToBuilder(xml);
        expect(builder.lights).toHaveLength(2);
        expect(builder.lights[0]!.lightType).toBe(LightType.Directional);
        expect(builder.lights[0]!.direction.y).toBeCloseTo(-1, 5);
        expect(builder.lights[1]!.lightType).toBe(LightType.Point);
        expect(builder.lights[1]!.openingAngle).toBeCloseTo((30 * Math.PI) / 180, 5);
        expect(builder.lights[1]!.penumbraAngle).toBeCloseTo((10 * Math.PI) / 180, 5);

        const mats = (builder as unknown as { meshMaterials: Array<{ metallic?: number; roughness?: number; specularTransmission?: number; thinSurface?: boolean }> }).meshMaterials;
        expect(mats).toHaveLength(2);
        expect(mats[0]!.metallic).toBeCloseTo(0.5, 5);
        expect(mats[0]!.roughness).toBeCloseTo(0.5, 5);
        expect(mats[1]!.specularTransmission).toBe(1);
        expect(mats[1]!.thinSurface).toBe(true);

        // R7 validation checks
        await expect(
            parseMitsubaToBuilder('<scene version="3.0.0"><emitter type="directional"><vector name="direction" x="0" y="0" z="0"/></emitter></scene>'),
        ).rejects.toThrow(/non-zero/);
        await expect(
            parseMitsubaToBuilder('<scene version="3.0.0"><emitter type="spot"><float name="cutoff_angle" value="120"/></emitter></scene>'),
        ).rejects.toThrow(/cutoff_angle/);
        await expect(
            parseMitsubaToBuilder('<scene version="3.0.0"><shape type="sphere"><bsdf type="principled"><float name="metallic" value="2.0"/></bsdf></shape></scene>'),
        ).rejects.toThrow(/metallic/);
    });
});
