/** CPU unit tests for pbrt-v4 completeness (B2-B7: point/spot power+luminance, mix material/texture guards, bilinearmesh, v3 aliases). */
import { describe, expect, it } from "vitest";
import { parsePbrtToBuilder } from "../src/Scene/Importer/PbrtImporter.js";
import { LightType } from "../src/Scene/SceneData.js";

describe("PbrtImporter v4 completeness: point & spot lights (B2, B3)", () => {
    it("applies point/spot power multipliers, normalizes spectral I to unit luminance, and records spot falloff note", async () => {
        const notes: Record<string, number> = {};
        const src = `
            WorldBegin
            AttributeBegin
                Translate 1 2 3
                LightSource "point" "point3 from" [ 0 1 0 ] "rgb I" [ 4 2 1 ] "float scale" [ 2.5 ]
            AttributeEnd
            LightSource "point" "point3 from" [ -2 0 0 ] "rgb I" [ 2 1 0.5 ] "float power" [ 12.566370614 ]
            LightSource "point" "point3 from" [ 0 0 0 ] "blackbody I" [ 6500 ] "float scale" [ 10 ]
            LightSource "spot" "point3 from" [ 0 5 0 ] "point3 to" [ 0 0 0 ] "rgb I" [ 1 1 1 ] "float coneangle" [ 45 ] "float conedeltaangle" [ 10 ] "float power" [ 20 ]
        `;
        const builder = await parsePbrtToBuilder(src, "", { importNotes: notes });
        const lights = builder.lights;
        expect(lights).toHaveLength(4);

        // Point 1: translated (1,3,3), I*scale = (10, 5, 2.5)
        expect(lights[0]!.lightType).toBe(LightType.Point);
        expect([lights[0]!.position.x, lights[0]!.position.y, lights[0]!.position.z]).toEqual([1, 3, 3]);
        expect(lights[0]!.intensity.x).toBeCloseTo(10, 5);
        expect(lights[0]!.intensity.y).toBeCloseTo(5, 5);
        expect(lights[0]!.openingAngle).toBeCloseTo(Math.PI, 5);

        // Point 2 (B2): BOTH I=[2,1,0.5] and power=4*pi -> I * (power / 4pi) = [2, 1, 0.5]
        expect(lights[1]!.intensity.x).toBeCloseTo(2, 4);
        expect(lights[1]!.intensity.y).toBeCloseTo(1, 4);
        expect(lights[1]!.intensity.z).toBeCloseTo(0.5, 4);

        // Point 3 (B2): blackbody I=6500K normalized to unit Rec.709 luminance * scale(10) -> Y == 10
        const bb = lights[2]!.intensity;
        const lum = 0.2126 * bb.x + 0.7152 * bb.y + 0.0722 * bb.z;
        expect(lum).toBeCloseTo(10, 3);

        // Spot 4 (B3): power=20 divided by k_e = 2*pi * ((1 - cos(35)) + 0.5*(cos(35) - cos(45)))
        const cosTotal = Math.cos((45 * Math.PI) / 180);
        const cosFalloff = Math.cos((35 * Math.PI) / 180);
        const ke = 2 * Math.PI * (1 - cosFalloff + 0.5 * (cosFalloff - cosTotal));
        expect(lights[3]!.lightType).toBe(LightType.Point);
        expect([lights[3]!.direction.x, lights[3]!.direction.y, lights[3]!.direction.z]).toEqual([0, -1, 0]);
        expect(lights[3]!.intensity.x).toBeCloseTo(20 / ke, 4);
        expect(lights[3]!.openingAngle).toBeCloseTo((45 * Math.PI) / 180, 5);
        expect(lights[3]!.penumbraAngle).toBeCloseTo((10 * Math.PI) / 180, 5);
        expect(notes.pbrtSpotCosFalloffApprox).toBe(1);
    });

    it("rejects invalid spot/point light parameters (R7)", async () => {
        await expect(
            parsePbrtToBuilder('WorldBegin\nLightSource "spot" "point3 from" [0 0 0] "point3 to" [0 0 0]\n'),
        ).rejects.toThrow(/distinct/);
        await expect(
            parsePbrtToBuilder('WorldBegin\nLightSource "spot" "float coneangle" [200]\n'),
        ).rejects.toThrow(/coneangle/);
        await expect(
            parsePbrtToBuilder('WorldBegin\nLightSource "point" "float scale" [-1]\n'),
        ).rejects.toThrow(/scale/);
    });
});

describe("PbrtImporter v4 completeness: mix material (B4), mix/bilerp textures (B6), and v3 aliases (B7)", () => {
    it("parses scalar mix material, v3 aliases with dropped-param importNotes, and mix/bilerp textures", async () => {
        const notes: Record<string, number> = {};
        const src = `
            WorldBegin
            Texture "redTex" "spectrum" "constant" "rgb value" [ 1 0 0 ]
            Texture "blueTex" "spectrum" "constant" "rgb value" [ 0 0 1 ]
            Texture "purpleMix" "spectrum" "mix" "texture tex1" "redTex" "texture tex2" "blueTex" "float amount" [ 0.25 ]
            Texture "quadBilerp" "spectrum" "bilerp" "rgb v00" [ 0 0 0 ] "rgb v01" [ 1 0 0 ] "rgb v10" [ 0 1 0 ] "rgb v11" [ 1 1 0 ]

            MakeNamedMaterial "baseMatte" "string type" "matte" "texture Kd" "purpleMix" "float sigma" [ 20 ]
            MakeNamedMaterial "chrome" "string type" "mirror" "rgb Kr" [ 0.9 0.9 0.9 ]
            MakeNamedMaterial "blended" "string type" "mix" "string materials" [ "baseMatte" "chrome" ] "float amount" [ 0.5 ]
            MakeNamedMaterial "clearGlass" "string type" "glass" "float index" [ 1.52 ] "rgb Kt" [ 0.9 1.0 0.95 ]
            MakeNamedMaterial "disneyGold" "string type" "disney" "rgb color" [ 1 0.8 0.2 ] "float metallic" [ 0.9 ] "float roughness" [ 0.2 ] "float clearcoat" [ 0.5 ]
            MakeNamedMaterial "bilerpMat" "string type" "diffuse" "texture reflectance" "quadBilerp"

            NamedMaterial "blended"
            Shape "sphere" "float radius" [ 1 ]
            NamedMaterial "clearGlass"
            Shape "sphere" "float radius" [ 1 ]
            NamedMaterial "disneyGold"
            Shape "sphere" "float radius" [ 1 ]
            NamedMaterial "bilerpMat"
            Shape "sphere" "float radius" [ 1 ]
        `;
        const builder = await parsePbrtToBuilder(src, "", { importNotes: notes });
        const mats = (builder as unknown as {
            meshMaterials: Array<{
                baseColor?: { x: number; y: number; z: number };
                metallic?: number;
                roughness?: number;
                specularTransmission?: number;
                indexOfRefraction?: number;
            }>;
        }).meshMaterials;
        expect(mats).toHaveLength(4);

        // blended = 0.5 * matte(0.75, 0, 0.25, m=0, r=1) + 0.5 * mirror(0.9, 0.9, 0.9, m=1, r=0)
        expect(mats[0]!.metallic).toBeCloseTo(0.5, 5);
        expect(mats[0]!.roughness).toBeCloseTo(0.5, 5);
        expect(mats[0]!.baseColor!.x).toBeCloseTo(0.825, 5);
        expect(mats[0]!.baseColor!.z).toBeCloseTo(0.575, 5);

        // clearGlass
        expect(mats[1]!.specularTransmission).toBe(1);
        expect(mats[1]!.indexOfRefraction).toBeCloseTo(1.52, 5);

        // disneyGold
        expect(mats[2]!.metallic).toBeCloseTo(0.9, 5);
        expect(mats[2]!.roughness).toBeCloseTo(0.2, 5);

        // bilerpMat mean of (0,0,0), (1,0,0), (0,1,0), (1,1,0) = (0.5, 0.5, 0)
        expect(mats[3]!.baseColor!.x).toBeCloseTo(0.5, 5);
        expect(mats[3]!.baseColor!.y).toBeCloseTo(0.5, 5);
        expect(mats[3]!.baseColor!.z).toBeCloseTo(0, 5);

        expect(notes.pbrtMixMaterialLerpApprox).toBe(1);
        // matte.sigma + disney.clearcoat dropped and recorded (B7)
        expect(notes.pbrtV3DroppedParams).toBeGreaterThanOrEqual(2);
    });

    it("enforces strict guards on mix material (B4) and mix texture (B6)", async () => {
        // R7: unknown mix material & out-of-range mix material amount
        await expect(
            parsePbrtToBuilder('WorldBegin\nMaterial "mix" "string materials" ["missingA" "missingB"]\nShape "sphere"\n'),
        ).rejects.toThrow(/unknown material/);
        await expect(
            parsePbrtToBuilder('WorldBegin\nMakeNamedMaterial "a" "string type" "diffuse"\nMaterial "mix" "string materials" ["a" "a"] "float amount" [1.5]\nShape "sphere"\n'),
        ).rejects.toThrow(/amount/);
        // B4: cycle guard
        await expect(
            parsePbrtToBuilder(
                'WorldBegin\nMakeNamedMaterial "a" "string type" "mix" "string materials" ["b" "b"]\nMakeNamedMaterial "b" "string type" "mix" "string materials" ["a" "a"]\nNamedMaterial "a"\nShape "sphere"\n',
            ),
        ).rejects.toThrow(/circular mix material/);
        // B4: textured constituent
        await expect(
            parsePbrtToBuilder(
                'WorldBegin\nTexture "img" "spectrum" "imagemap" "string filename" "a.png"\nMakeNamedMaterial "t" "string type" "diffuse" "texture reflectance" "img"\nMakeNamedMaterial "c" "string type" "diffuse"\nMaterial "mix" "string materials" ["t" "c"] "float amount" [0.5]\nShape "sphere"\n',
            ),
        ).rejects.toThrow(/textured, normal-mapped, or emissive/);
        // B4: textured amount
        await expect(
            parsePbrtToBuilder(
                'WorldBegin\nTexture "mask" "float" "constant" "float value" [0.5]\nMakeNamedMaterial "c" "string type" "diffuse"\nMaterial "mix" "string materials" ["c" "c"] "texture amount" "mask"\nShape "sphere"\n',
            ),
        ).rejects.toThrow(/textured 'amount'/);
        // B6: mix texture out-of-range amount & image operand
        await expect(
            parsePbrtToBuilder(
                'WorldBegin\nTexture "m" "spectrum" "mix" "rgb tex1" [1 0 0] "rgb tex2" [0 1 0] "float amount" [1.5]\nMaterial "diffuse" "texture reflectance" "m"\nShape "sphere"\n',
            ),
        ).rejects.toThrow(/amount must be in \[0, 1\]/);
        await expect(
            parsePbrtToBuilder(
                'WorldBegin\nTexture "img" "spectrum" "imagemap" "string filename" "a.png"\nTexture "m" "spectrum" "mix" "texture tex1" "img" "rgb tex2" [0 1 0] "float amount" [0.5]\nMaterial "diffuse" "texture reflectance" "m"\nShape "sphere"\n',
            ),
        ).rejects.toThrow(/image texture operand/);
    });
});

describe("PbrtImporter v4 completeness: cylinder, cone, and bilinearmesh shapes (B5)", () => {
    it("tessellates cylinder, cone, and multi-patch bilinearmesh with strict index validation (B5/R7)", async () => {
        const src = `
            WorldBegin
            Shape "cylinder" "float radius" [ 2 ] "float zmin" [ -1 ] "float zmax" [ 3 ] "float phimax" [ 180 ]
            Shape "cone" "float radius" [ 1.5 ] "float height" [ 4 ]
            Shape "bilinearmesh" "point3 P" [ 0 0 0  1 0 0  0 1 0  1 1 0  2 0 0  2 1 0 ] "integer indices" [ 0 1 2 3  1 4 3 5 ]
        `;
        const builder = await parsePbrtToBuilder(src);
        const geos = (builder as unknown as { meshGeometry: Array<{ vertices: unknown[]; indices: Uint32Array }> }).meshGeometry;
        expect(geos).toHaveLength(3);
        expect(geos[0]!.indices.length).toBe(64 * 6);
        expect(geos[1]!.indices.length).toBe(64 * 3);
        // 2 bilinear patches -> 4 triangles (12 indices)
        expect(geos[2]!.vertices).toHaveLength(6);
        expect(Array.from(geos[2]!.indices)).toEqual([0, 1, 3, 0, 3, 2, 1, 4, 5, 1, 5, 3]);

        await expect(
            parsePbrtToBuilder('WorldBegin\nShape "cylinder" "float zmin" [ 2 ] "float zmax" [ 1 ]\n'),
        ).rejects.toThrow(/zmax > zmin/);
        await expect(
            parsePbrtToBuilder('WorldBegin\nShape "cone" "float height" [ 0 ]\n'),
        ).rejects.toThrow(/height/);
        await expect(
            parsePbrtToBuilder('WorldBegin\nShape "bilinearmesh" "point3 P" [ 0 0 0  1 0 0  0 1 0  1 1 0 ] "integer indices" [ 0 1 2 ]\n'),
        ).rejects.toThrow(/multiple of 4/);
        await expect(
            parsePbrtToBuilder('WorldBegin\nShape "bilinearmesh" "point3 P" [ 0 0 0  1 0 0  0 1 0  1 1 0 ] "integer indices" [ 0 1 2 9 ]\n'),
        ).rejects.toThrow(/out of range/);
    });
});
