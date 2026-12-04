/** CPU unit tests for pbrt-v4 completeness (point/spot lights, mix & v3 materials, cylinder/cone/bilinear shapes, mix/bilerp textures). */
import { describe, expect, it } from "vitest";
import { parsePbrtToBuilder } from "../src/Scene/Importer/PbrtImporter.js";
import { LightType } from "../src/Scene/SceneData.js";

describe("PbrtImporter v4 completeness: point & spot lights", () => {
    it("parses point (I*scale and power/4pi) and spot lights with world transforms and cone angles", async () => {
        const src = `
            WorldBegin
            AttributeBegin
                Translate 1 2 3
                LightSource "point" "point3 from" [ 0 1 0 ] "rgb I" [ 4 2 1 ] "float scale" [ 2.5 ]
            AttributeEnd
            LightSource "point" "point3 from" [ -2 0 0 ] "float power" [ 12.566370614 ]
            LightSource "spot" "point3 from" [ 0 5 0 ] "point3 to" [ 0 0 0 ] "rgb I" [ 10 8 6 ] "float coneangle" [ 45 ] "float conedeltaangle" [ 10 ]
        `;
        const builder = await parsePbrtToBuilder(src);
        const lights = builder.lights;
        expect(lights).toHaveLength(3);

        // Point light 1: translated (1,2,3) + (0,1,0) = (1,3,3), I*scale = (10,5,2.5)
        expect(lights[0]!.lightType).toBe(LightType.Point);
        expect([lights[0]!.position.x, lights[0]!.position.y, lights[0]!.position.z]).toEqual([1, 3, 3]);
        expect(lights[0]!.intensity.x).toBeCloseTo(10, 5);
        expect(lights[0]!.intensity.y).toBeCloseTo(5, 5);
        expect(lights[0]!.openingAngle).toBeCloseTo(Math.PI, 5);

        // Point light 2: power = 4*pi -> I = (1, 1, 1)
        expect(lights[1]!.intensity.x).toBeCloseTo(1, 5);

        // Spot light: dir = (0, -1, 0), openingAngle = 45 deg, penumbraAngle = 10 deg
        expect(lights[2]!.lightType).toBe(LightType.Point);
        expect([lights[2]!.direction.x, lights[2]!.direction.y, lights[2]!.direction.z]).toEqual([0, -1, 0]);
        expect(lights[2]!.openingAngle).toBeCloseTo((45 * Math.PI) / 180, 5);
        expect(lights[2]!.penumbraAngle).toBeCloseTo((10 * Math.PI) / 180, 5);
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

describe("PbrtImporter v4 completeness: mix & pbrt-v3 material aliases + mix/bilerp textures", () => {
    it("parses mix material and pbrt-v3 aliases (matte, mirror, glass, disney, translucent) with mix/bilerp textures", async () => {
        const src = `
            WorldBegin
            Texture "redTex" "spectrum" "constant" "rgb value" [ 1 0 0 ]
            Texture "blueTex" "spectrum" "constant" "rgb value" [ 0 0 1 ]
            Texture "purpleMix" "spectrum" "mix" "texture tex1" "redTex" "texture tex2" "blueTex" "float amount" [ 0.25 ]
            Texture "quadBilerp" "spectrum" "bilerp" "rgb v00" [ 0 0 0 ] "rgb v01" [ 1 0 0 ] "rgb v10" [ 0 1 0 ] "rgb v11" [ 1 1 0 ]

            MakeNamedMaterial "baseMatte" "string type" "matte" "texture Kd" "purpleMix"
            MakeNamedMaterial "chrome" "string type" "mirror" "rgb Kr" [ 0.9 0.9 0.9 ]
            MakeNamedMaterial "blended" "string type" "mix" "string materials" [ "baseMatte" "chrome" ] "float amount" [ 0.5 ]
            MakeNamedMaterial "clearGlass" "string type" "glass" "float index" [ 1.52 ] "rgb Kt" [ 0.9 1.0 0.95 ]
            MakeNamedMaterial "disneyGold" "string type" "disney" "rgb color" [ 1 0.8 0.2 ] "float metallic" [ 0.9 ] "float roughness" [ 0.2 ]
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
        const builder = await parsePbrtToBuilder(src);
        // Inspect the 4 distinct MaterialBridges created in order via builder internal materials
        const mats = (builder as unknown as { meshMaterials: Array<{ name: string; baseColor?: { x: number; y: number; z: number }; metallic?: number; roughness?: number; specularTransmission?: number; indexOfRefraction?: number }> }).meshMaterials;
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
    });

    it("rejects invalid mix material parameters (R7)", async () => {
        await expect(
            parsePbrtToBuilder('WorldBegin\nMaterial "mix" "string materials" ["missingA" "missingB"]\nShape "sphere"\n'),
        ).rejects.toThrow(/unknown material/);
        await expect(
            parsePbrtToBuilder('WorldBegin\nMakeNamedMaterial "a" "string type" "diffuse"\nMaterial "mix" "string materials" ["a" "a"] "float amount" [1.5]\nShape "sphere"\n'),
        ).rejects.toThrow(/amount/);
    });
});

describe("PbrtImporter v4 completeness: cylinder, cone, and bilinear shapes", () => {
    it("tessellates cylinder, cone, and bilinear patches with valid geometry and validates bounds (R7)", async () => {
        const src = `
            WorldBegin
            Shape "cylinder" "float radius" [ 2 ] "float zmin" [ -1 ] "float zmax" [ 3 ] "float phimax" [ 180 ]
            Shape "cone" "float radius" [ 1.5 ] "float height" [ 4 ]
            Shape "bilinear" "point3 P" [ 0 0 0  2 0 0  0 2 0  2 2 0 ]
        `;
        const builder = await parsePbrtToBuilder(src);
        const geos = (builder as unknown as { meshGeometry: Array<{ vertices: unknown[]; indices: number[] }> }).meshGeometry;
        expect(geos).toHaveLength(3);
        expect(geos[0]!.indices.length).toBe(64 * 6); // 64 quads = 128 tris
        expect(geos[1]!.indices.length).toBe(64 * 3); // 64 cone tris
        expect(geos[2]!.vertices).toHaveLength(4);
        expect(Array.from(geos[2]!.indices)).toEqual([0, 1, 3, 0, 3, 2]);

        await expect(
            parsePbrtToBuilder('WorldBegin\nShape "cylinder" "float zmin" [ 2 ] "float zmax" [ 1 ]\n'),
        ).rejects.toThrow(/zmax > zmin/);
        await expect(
            parsePbrtToBuilder('WorldBegin\nShape "cone" "float height" [ 0 ]\n'),
        ).rejects.toThrow(/height/);
        await expect(
            parsePbrtToBuilder('WorldBegin\nShape "bilinear" "point3 P" [ 0 0 0  1 0 0 ]\n'),
        ).rejects.toThrow(/4 points/);
    });
});
