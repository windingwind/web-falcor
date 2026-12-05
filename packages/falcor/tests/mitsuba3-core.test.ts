/** CPU unit tests for Mitsuba 3 Core (<default>, <include>, shapegroup/instance, principled/blendbsdf/normalmap/mask/null, directional/point/spot emitters). */
import { describe, expect, it } from "vitest";
import { parseMitsubaToBuilder } from "../src/Scene/Importer/MitsubaImporter.js";
import { AlphaMode } from "../src/Scene/Material/MaterialData.js";
import { LightType } from "../src/Scene/SceneData.js";

describe("MitsubaImporter Mitsuba 3 Core: <default> and <include>", () => {
    it("substitutes <default> parameters ($name / ${name}), respects caller overrides, and resolves nested <include> relative to includer (B6)", async () => {
        const subDirXml = `
            <scene version="3.0.0">
                <include filename="nested_light.xml"/>
            </scene>
        `;
        const nestedLightXml = `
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
                <include filename="sub/dir_include.xml"/>
                <shape type="sphere" id="s1">
                    <float name="radius" value="1"/>
                    <bsdf type="principled" id="gold">
                        <rgb name="base_color" value="0.9, 0.7, 0.2"/>
                        <float name="metallic" value="0.95"/>
                        <float name="roughness" value="\${rough}"/>
                        <float name="eta" value="1.5"/>
                        <float name="clearcoat" value="0"/>
                    </bsdf>
                </shape>
            </scene>
        `;
        const seenPaths: string[] = [];
        const builder = await parseMitsubaToBuilder(mainXml, "root", {
            defaults: { lx: "3.0" },
            readInclude: async (canonical) => {
                seenPaths.push(canonical);
                if (canonical === "root/sub/dir_include.xml") return subDirXml;
                if (canonical === "root/sub/nested_light.xml") return nestedLightXml;
                throw new Error(`unexpected include ${canonical}`);
            },
        });
        expect(seenPaths).toEqual(["root/sub/dir_include.xml", "root/sub/nested_light.xml"]);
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

    it("rejects undefined <default> variables, canonical <include> cycles (./a.xml, sub/../a.xml), and excessive include depth (B6/R7)", async () => {
        await expect(
            parseMitsubaToBuilder('<scene version="3.0.0"><shape type="sphere"><float name="radius" value="$missing"/></shape></scene>'),
        ).rejects.toThrow(/undefined <default>/);

        // ./a.xml and sub/../a.xml must canonicalize to the same cycle key
        await expect(
            parseMitsubaToBuilder('<scene version="3.0.0"><include filename="a.xml"/></scene>', "", {
                readInclude: async (fn) =>
                    fn === "a.xml"
                        ? '<scene version="3.0.0"><include filename="sub/b.xml"/></scene>'
                        : '<scene version="3.0.0"><include filename=".././a.xml"/></scene>',
            }),
        ).rejects.toThrow(/circular <include>/);

        // Depth cap (> 32 distinct nested includes)
        let idx = 0;
        await expect(
            parseMitsubaToBuilder('<scene version="3.0.0"><include filename="n0.xml"/></scene>', "", {
                readInclude: async () => `<scene version="3.0.0"><include filename="n${++idx}.xml"/></scene>`,
            }),
        ).rejects.toThrow(/maximum <include> depth/);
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

describe("MitsubaImporter Mitsuba 3 Core: strict BSDFs (B1-B5) & emitters", () => {
    it("builds blendbsdf, mask (0/1), null (AlphaMode.Mask alpha=0), and directional/spot emitters", async () => {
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
                <shape type="sphere" id="sMask0">
                    <bsdf type="mask" id="m0">
                        <float name="opacity" value="0"/>
                        <bsdf type="diffuse"><rgb name="reflectance" value="0.8, 0.2, 0.2"/></bsdf>
                    </bsdf>
                </shape>
                <shape type="sphere" id="sMaskTex0">
                    <bsdf type="mask" id="mTex0">
                        <float name="opacity" value="0"/>
                        <bsdf type="diffuse"><texture name="reflectance" type="bitmap"><string name="filename" value="albedo.png"/></texture></bsdf>
                    </bsdf>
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

        const mats = (builder as unknown as {
            meshMaterials: Array<{
                metallic?: number;
                roughness?: number;
                alphaMode?: number;
                baseColor?: { w: number };
                textures?: Map<string, unknown>;
            }>;
        }).meshMaterials;
        expect(mats).toHaveLength(4);
        expect(mats[0]!.metallic).toBeCloseTo(0.5, 5);
        expect(mats[0]!.roughness).toBeCloseTo(0.5, 5);
        // B5: null BSDF is fully masked (alpha 0, AlphaMode.Mask) so shadow/visibility rays pass through
        expect(mats[1]!.alphaMode).toBe(AlphaMode.Mask);
        expect(mats[1]!.baseColor!.w).toBe(0);
        // B4: mask opacity=0 sets AlphaMode.Mask and baseColor.w=0
        expect(mats[2]!.alphaMode).toBe(AlphaMode.Mask);
        expect(mats[2]!.baseColor!.w).toBe(0);
        // B4r: mask opacity=0 over textured diffuse strips BaseColor texture so alpha=0 is never overridden
        expect(mats[3]!.alphaMode).toBe(AlphaMode.Mask);
        expect(mats[3]!.baseColor!.w).toBe(0);
        expect(mats[3]!.textures?.size ?? 0).toBe(0);
    });

    it("enforces strict R7 validation on principled (B1), blendbsdf (B2), bumpmap/normalmap (B3), mask (B4), and emitters", async () => {
        // B1: unmapped principled params, textured roughness, out-of-range specular
        await expect(
            parseMitsubaToBuilder('<scene version="3.0.0"><shape type="sphere"><bsdf type="principled"><float name="clearcoat" value="0.5"/></bsdf></shape></scene>'),
        ).rejects.toThrow(/clearcoat.*not supported/);
        await expect(
            parseMitsubaToBuilder('<scene version="3.0.0"><shape type="sphere"><bsdf type="principled"><texture name="roughness" type="bitmap"><string name="filename" value="r.png"/></texture></bsdf></shape></scene>'),
        ).rejects.toThrow(/textured principled parameter 'roughness'/);
        await expect(
            parseMitsubaToBuilder('<scene version="3.0.0"><shape type="sphere"><bsdf type="principled"><float name="specular" value="1.5"/></bsdf></shape></scene>'),
        ).rejects.toThrow(/specular must be in \[0, 1\]/);

        // B2 / B2r: blendbsdf rejects textured, conductor/roughconductor, and thindielectric children
        await expect(
            parseMitsubaToBuilder('<scene version="3.0.0"><shape type="sphere"><bsdf type="blendbsdf"><float name="weight" value="0.5"/><bsdf type="diffuse"><texture name="reflectance" type="bitmap"><string name="filename" value="a.png"/></texture></bsdf><bsdf type="diffuse"/></bsdf></shape></scene>'),
        ).rejects.toThrow(/blendbsdf with textured child BSDFs/);
        await expect(
            parseMitsubaToBuilder('<scene version="3.0.0"><shape type="sphere"><bsdf type="blendbsdf"><float name="weight" value="0.5"/><bsdf type="conductor"><rgb name="eta" value="0.2, 0.4, 1.4"/><rgb name="k" value="3.9, 2.4, 1.7"/></bsdf><bsdf type="diffuse"/></bsdf></shape></scene>'),
        ).rejects.toThrow(/conductor\/roughconductor/);
        await expect(
            parseMitsubaToBuilder('<scene version="3.0.0"><shape type="sphere"><bsdf type="blendbsdf"><float name="weight" value="0.5"/><bsdf type="thindielectric"/><bsdf type="diffuse"/></bsdf></shape></scene>'),
        ).rejects.toThrow(/thindielectric/);

        // B3: bumpmap throws; normalmap without inner BSDF throws
        await expect(
            parseMitsubaToBuilder('<scene version="3.0.0"><shape type="sphere"><bsdf type="bumpmap"><texture name="map" type="bitmap"><string name="filename" value="h.png"/></texture><bsdf type="diffuse"/></bsdf></shape></scene>'),
        ).rejects.toThrow(/bumpmap.*not supported/);
        await expect(
            parseMitsubaToBuilder('<scene version="3.0.0"><shape type="sphere"><bsdf type="normalmap"><texture name="normalmap" type="bitmap"><string name="filename" value="n.png"/></texture></bsdf></shape></scene>'),
        ).rejects.toThrow(/normalmap.*requires a nested BSDF/);

        // B4: mask constant fractional opacity throws; textured opacity throws
        await expect(
            parseMitsubaToBuilder('<scene version="3.0.0"><shape type="sphere"><bsdf type="mask"><float name="opacity" value="0.4"/><bsdf type="diffuse"/></bsdf></shape></scene>'),
        ).rejects.toThrow(/fractional opacity/);
        await expect(
            parseMitsubaToBuilder('<scene version="3.0.0"><shape type="sphere"><bsdf type="mask"><texture name="opacity" type="bitmap"><string name="filename" value="m.png"/></texture><bsdf type="diffuse"/></bsdf></shape></scene>'),
        ).rejects.toThrow(/textured opacity/);

        // B5r: null BSDF combined with an interior medium throws (cannot silently drop volume boundary)
        await expect(
            parseMitsubaToBuilder('<scene version="3.0.0"><shape type="sphere"><bsdf type="null"/><medium name="interior" type="homogeneous"><rgb name="sigma_s" value="0.5, 0.5, 0.5"/><rgb name="sigma_a" value="0.1, 0.1, 0.1"/></medium></shape></scene>'),
        ).rejects.toThrow(/null.*interior medium/);

        // Emitters & S1 principled metallic range: directional with both direction & to_world throws; zero direction throws; spot cutoff_angle > 90 throws; metallic > 1 throws
        await expect(
            parseMitsubaToBuilder('<scene version="3.0.0"><emitter type="directional"><vector name="direction" x="0" y="-1" z="0"/><transform name="to_world"><translate x="1"/></transform></emitter></scene>'),
        ).rejects.toThrow(/cannot specify both/);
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
