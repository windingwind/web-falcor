/** CPU unit tests for pbrt-v4 participating media import (A362 / D139 I5 -> A355 PathTracer GridVolume path). */
import { describe, expect, it } from "vitest";
import { parsePbrtToBuilder } from "../src/Scene/Importer/PbrtImporter.js";
import { parsedGridStats, parsedGridValue } from "../src/Scene/Volume/VDBLoader.js";

const UNIT_BOX_SHAPE = `
    Shape "trianglemesh"
        "integer indices" [
            0 1 2  0 2 3
            4 6 5  4 7 6
            0 4 5  0 5 1
            2 6 7  2 7 3
            0 3 7  0 7 4
            1 5 6  1 6 2
        ]
        "point3 P" [ -1 -1 -1  1 -1 -1  1 1 -1  -1 1 -1  -1 -1 1  1 -1 1  1 1 1  -1 1 1 ]
`;

describe("PbrtImporter participating media (A362)", () => {
    it("imports a homogeneous medium with chromatic albedo (achromatic sigma_t) bounded by a Material interface box", async () => {
        const src = `
            WorldBegin
            MakeNamedMedium "fog"
                "string type" [ "homogeneous" ]
                "rgb sigma_a" [ 0.2 0.4 0.6 ]
                "rgb sigma_s" [ 0.8 0.6 0.4 ]
                "float scale" [ 2.0 ]
                "float g" [ 0.35 ]
                "rgb Le" [ 0.5 0.5 0.5 ]
                "float Lescale" [ 3.0 ]
            AttributeBegin
                Material "interface"
                MediumInterface "fog" ""
                ${UNIT_BOX_SHAPE}
            AttributeEnd
        `;
        const builder = await parsePbrtToBuilder(src, "");
        expect(builder.gridVolumes).toHaveLength(1);
        expect((builder as unknown as { meshMaterials: unknown[] }).meshMaterials).toHaveLength(0);

        const vol = builder.getGridVolume("fog")!;
        expect(vol).toBeDefined();
        expect(vol.densityScale).toBeCloseTo(2.0, 5);
        expect(vol.albedo.x).toBeCloseTo(0.8, 5);
        expect(vol.albedo.y).toBeCloseTo(0.6, 5);
        expect(vol.albedo.z).toBeCloseTo(0.4, 5);
        expect(vol.anisotropy).toBeCloseTo(0.35, 5);
        expect(vol.emissionScale).toBeCloseTo(1.5, 5);
        expect(vol.nodeID).toBeDefined();

        // Both density and emission procedural grids emitted, with background=1 for exact boundary lookup.
        expect(vol.proceduralGrids.map((g) => g.slot)).toEqual(["density", "emission"]);
        const dGrid = vol.proceduralGrids[0]!.parsed;
        expect(dGrid.background).toBe(1);
        const stats = parsedGridStats(dGrid);
        expect(stats.voxelCount).toBe(8);
        expect(stats.minIndex).toEqual([0, 0, 0]);
        expect(stats.maxIndex).toEqual([1, 1, 1]);
        expect(stats.minValue).toBe(1);
        expect(stats.maxValue).toBe(1);
    });

    it("imports a uniformgrid medium with z-major density layout and explicit bounds", async () => {
        const src = `
            WorldBegin
            MakeNamedMedium "cloud"
                "string type" [ "uniformgrid" ]
                "integer nx" [ 2 ] "integer ny" [ 2 ] "integer nz" [ 2 ]
                "float density" [ 0.1 0.2 0.3 0.4 0.5 0.6 0.7 0.8 ]
                "point3 p0" [ -0.5 -0.5 -0.5 ]
                "point3 p1" [ 0.5 0.5 0.5 ]
                "rgb sigma_a" [ 0.5 0.5 0.5 ]
                "rgb sigma_s" [ 0.5 0.5 0.5 ]
                "float g" [ -0.25 ]
            AttributeBegin
                Material "none"
                MediumInterface "cloud" ""
                ${UNIT_BOX_SHAPE}
            AttributeEnd
        `;
        const builder = await parsePbrtToBuilder(src, "");
        expect(builder.gridVolumes).toHaveLength(1);
        const vol = builder.getGridVolume("cloud")!;
        expect(vol.densityScale).toBeCloseTo(1.0, 5);
        expect(vol.albedo.x).toBeCloseTo(0.5, 5);
        expect(vol.anisotropy).toBeCloseTo(-0.25, 5);
        expect(vol.proceduralGrids).toHaveLength(1);

        const g = vol.proceduralGrids[0]!.parsed;
        expect(g.background).toBe(0);
        // pbrt uniformgrid indexing: density[i + nx * (j + ny * k)]
        expect(parsedGridValue(g, 0, 0, 0)).toBeCloseTo(0.1, 6);
        expect(parsedGridValue(g, 1, 0, 0)).toBeCloseTo(0.2, 6);
        expect(parsedGridValue(g, 0, 1, 0)).toBeCloseTo(0.3, 6);
        expect(parsedGridValue(g, 1, 1, 0)).toBeCloseTo(0.4, 6);
        expect(parsedGridValue(g, 0, 0, 1)).toBeCloseTo(0.5, 6);
        expect(parsedGridValue(g, 1, 1, 1)).toBeCloseTo(0.8, 6);
    });

    it("imports a nanovdb medium referencing an external grid file", async () => {
        const src = `
            WorldBegin
            MakeNamedMedium "plume"
                "string type" [ "nanovdb" ]
                "string filename" [ "volumes/smoke.nvdb" ]
                "rgb sigma_a" [ 0.1 0.1 0.1 ]
                "rgb sigma_s" [ 0.9 0.9 0.9 ]
            AttributeBegin
                Material "interface"
                MediumInterface "plume" ""
                ${UNIT_BOX_SHAPE}
            AttributeEnd
        `;
        const builder = await parsePbrtToBuilder(src, "");
        expect(builder.gridVolumes).toHaveLength(1);
        const vol = builder.getGridVolume("plume")!;
        expect(vol.grids).toEqual([{ slot: "density", path: "volumes/smoke.nvdb", gridname: "density" }]);
        expect(vol.albedo.x).toBeCloseTo(0.9, 5);
        expect(vol.enclosingBounds).toEqual({ min: [-1, -1, -1], max: [1, 1, 1] });
    });

    it("emits multiple GridVolumes and scopes MediumInterface across AttributeBegin/End", async () => {
        const src = `
            LookAt 0 0 -5  0 0 0  0 1 0
            Camera "perspective" "float fov" [ 45 ]
            WorldBegin
            MakeNamedMedium "slabA" "string type" [ "homogeneous" ] "rgb sigma_a" [ 0.5 0.5 0.5 ] "rgb sigma_s" [ 0 0 0 ]
            MakeNamedMedium "slabB" "string type" [ "homogeneous" ] "rgb sigma_a" [ 1.0 1.0 1.0 ] "rgb sigma_s" [ 0 0 0 ]

            AttributeBegin
                Material "interface"
                MediumInterface "slabA" ""
                Translate 0 0 -1
                ${UNIT_BOX_SHAPE}
            AttributeEnd

            # Outside AttributeBegin/End: MediumInterface must be reset to empty, so this disk emits no medium.
            Material "diffuse" "rgb reflectance" [ 0.5 0.5 0.5 ]
            Shape "disk" "float radius" [ 1 ] "float height" [ 3 ]

            AttributeBegin
                Material "interface"
                MediumInterface "slabB" ""
                Translate 0 0 1
                ${UNIT_BOX_SHAPE}
            AttributeEnd
        `;
        const builder = await parsePbrtToBuilder(src, "");
        expect(builder.gridVolumes.map((v) => v.name)).toEqual(["slabA", "slabB"]);
        expect(builder.getGridVolume("slabA")!.densityScale).toBeCloseTo(0.5, 5);
        expect(builder.getGridVolume("slabB")!.densityScale).toBeCloseTo(1.0, 5);
    });

    it("fails explicitly for unrepresentable boundaries (sphere/rotated box), non-vacuum outside media, and chromatic sigma_t/Le", async () => {
        // 1. Sphere boundary (would attenuate corner-miss rays if approximated by AABB)
        await expect(
            parsePbrtToBuilder(
                `WorldBegin
                 MakeNamedMedium "m" "string type" [ "homogeneous" ] "rgb sigma_a" [ 0.5 0.5 0.5 ] "rgb sigma_s" [ 0 0 0 ]
                 Material "interface"
                 MediumInterface "m" ""
                 Shape "sphere" "float radius" [ 1 ]`,
                "",
            ),
        ).rejects.toThrow(/non-box shape 'sphere'/);

        // 2. Rotated box (world AABB is strictly larger than the rotated box)
        await expect(
            parsePbrtToBuilder(
                `WorldBegin
                 MakeNamedMedium "m" "string type" [ "homogeneous" ] "rgb sigma_a" [ 0.5 0.5 0.5 ] "rgb sigma_s" [ 0 0 0 ]
                 Material "interface"
                 MediumInterface "m" ""
                 Rotate 45 0 0 1
                 ${UNIT_BOX_SHAPE}`,
                "",
            ),
        ).rejects.toThrow(/non-box shape/);

        // 2b. Cube with a hole + duplicate triangle on +z (hits all 6 planes & 36 indices, but not a closed box)
        await expect(
            parsePbrtToBuilder(
                `WorldBegin
                 MakeNamedMedium "m" "string type" [ "homogeneous" ] "rgb sigma_a" [ 0.5 0.5 0.5 ] "rgb sigma_s" [ 0 0 0 ]
                 Material "interface"
                 MediumInterface "m" ""
                 Shape "trianglemesh"
                     "integer indices" [
                         0 1 2  0 2 3
                         4 6 5  4 6 5
                         0 4 5  0 5 1
                         2 6 7  2 7 3
                         0 3 7  0 7 4
                         1 5 6  1 6 2
                     ]
                     "point3 P" [ -1 -1 -1  1 -1 -1  1 1 -1  -1 1 -1  -1 -1 1  1 -1 1  1 1 1  -1 1 1 ]`,
                "",
            ),
        ).rejects.toThrow(/non-box shape/);

        // 2c. Out-of-bound uniformgrid (effective support including 1-voxel halo extends outside the closed box)
        await expect(
            parsePbrtToBuilder(
                `WorldBegin
                 MakeNamedMedium "g" "string type" [ "uniformgrid" ]
                     "integer nx" [ 2 ] "integer ny" [ 2 ] "integer nz" [ 2 ]
                     "float density" [ 1 1 1 1 1 1 1 1 ]
                     "point3 p0" [ -1 -1 -1 ] "point3 p1" [ 1 1 1 ]
                     "rgb sigma_a" [ 0.5 0.5 0.5 ] "rgb sigma_s" [ 0 0 0 ]
                 Material "interface"
                 MediumInterface "g" ""
                 ${UNIT_BOX_SHAPE}`,
                "",
            ),
        ).rejects.toThrow(/extends outside bounding box/);

        // 2d. Order-independent rejection of a named uniformgrid/nanovdb bound to two distinct boxes (large-then-small and small-then-large)
        const uniformGridDecl = `
            MakeNamedMedium "g" "string type" [ "uniformgrid" ]
                "integer nx" [ 2 ] "integer ny" [ 2 ] "integer nz" [ 2 ]
                "float density" [ 1 1 1 1 1 1 1 1 ]
                "point3 p0" [ -0.5 -0.5 -0.5 ] "point3 p1" [ 0.5 0.5 0.5 ]
                "rgb sigma_a" [ 0.5 0.5 0.5 ] "rgb sigma_s" [ 0 0 0 ]
        `;
        const largeBox = `AttributeBegin Material "interface" MediumInterface "g" "" Scale 2 2 2 ${UNIT_BOX_SHAPE} AttributeEnd`;
        const smallBox = `AttributeBegin Material "interface" MediumInterface "g" "" Scale 0.5 0.5 0.5 ${UNIT_BOX_SHAPE} AttributeEnd`;
        await expect(parsePbrtToBuilder(`WorldBegin ${uniformGridDecl} ${largeBox} ${smallBox}`, "")).rejects.toThrow(
            /multiple distinct bounding boxes/,
        );
        await expect(parsePbrtToBuilder(`WorldBegin ${uniformGridDecl} ${smallBox} ${largeBox}`, "")).rejects.toThrow(
            /extends outside bounding box/,
        );

        const nanovdbDecl = `
            MakeNamedMedium "g" "string type" [ "nanovdb" ]
                "string filename" [ "volumes/smoke.nvdb" ]
                "rgb sigma_a" [ 0.5 0.5 0.5 ] "rgb sigma_s" [ 0 0 0 ]
        `;
        const disjointBox = `AttributeBegin Material "interface" MediumInterface "g" "" Translate 5 0 0 ${UNIT_BOX_SHAPE} AttributeEnd`;
        await expect(parsePbrtToBuilder(`WorldBegin ${nanovdbDecl} ${largeBox} ${disjointBox}`, "")).rejects.toThrow(
            /multiple distinct bounding boxes/,
        );
        await expect(parsePbrtToBuilder(`WorldBegin ${nanovdbDecl} ${disjointBox} ${largeBox}`, "")).rejects.toThrow(
            /multiple distinct bounding boxes/,
        );
        // Repeating the exact same bounding box deduplicates cleanly to 1 volume.
        const dedup = await parsePbrtToBuilder(`WorldBegin ${uniformGridDecl} ${largeBox} ${largeBox}`, "");
        expect(dedup.gridVolumes).toHaveLength(1);

        // 2e. Close distinct boxes within containment tolerance (0.00015 vs 0.00025): rejected in BOTH orders for uniformgrid & nanovdb.
        const boxAt = (x0: number) => `
            AttributeBegin
                Material "interface"
                MediumInterface "g" ""
                Shape "trianglemesh"
                    "integer indices" [
                        0 1 2  0 2 3  4 6 5  4 7 6  0 4 5  0 5 1
                        2 6 7  2 7 3  0 3 7  0 7 4  1 5 6  1 6 2
                    ]
                    "point3 P" [
                        ${x0} 0 0  2 0 0  2 2 0  ${x0} 2 0
                        ${x0} 0 2  2 0 2  2 2 2  ${x0} 2 2
                    ]
            AttributeEnd
        `;
        const closeGridDecl = `
            MakeNamedMedium "g" "string type" [ "uniformgrid" ]
                "integer nx" [ 2 ] "integer ny" [ 2 ] "integer nz" [ 2 ]
                "float density" [ 1 1 1 1 1 1 1 1 ]
                "point3 p0" [ 0.5 0.5 0.5 ] "point3 p1" [ 1.5 1.5 1.5 ]
                "rgb sigma_a" [ 0.5 0.5 0.5 ] "rgb sigma_s" [ 0 0 0 ]
        `;
        await expect(parsePbrtToBuilder(`WorldBegin ${closeGridDecl} ${boxAt(0.00015)} ${boxAt(0.00025)}`, "")).rejects.toThrow(
            /multiple distinct bounding boxes/,
        );
        await expect(parsePbrtToBuilder(`WorldBegin ${closeGridDecl} ${boxAt(0.00025)} ${boxAt(0.00015)}`, "")).rejects.toThrow(
            /extends outside bounding box/,
        );
        await expect(parsePbrtToBuilder(`WorldBegin ${nanovdbDecl} ${boxAt(0.00015)} ${boxAt(0.00025)}`, "")).rejects.toThrow(
            /multiple distinct bounding boxes/,
        );
        await expect(parsePbrtToBuilder(`WorldBegin ${nanovdbDecl} ${boxAt(0.00025)} ${boxAt(0.00015)}`, "")).rejects.toThrow(
            /multiple distinct bounding boxes/,
        );

        // 3. Medium transition with non-vacuum outside (additive GridVolumes cannot replace exterior medium)
        await expect(
            parsePbrtToBuilder(
                `WorldBegin
                 MakeNamedMedium "inner" "string type" [ "homogeneous" ] "rgb sigma_a" [ 0.5 0.5 0.5 ] "rgb sigma_s" [ 0 0 0 ]
                 MakeNamedMedium "outer" "string type" [ "homogeneous" ] "rgb sigma_a" [ 0.2 0.2 0.2 ] "rgb sigma_s" [ 0 0 0 ]
                 MediumInterface "inner" "outer"`,
                "",
            ),
        ).rejects.toThrow(/non-vacuum outside medium/);

        // 4. Unbounded exterior medium (MediumInterface "" "outer")
        await expect(
            parsePbrtToBuilder(
                `WorldBegin
                 MakeNamedMedium "outer" "string type" [ "homogeneous" ] "rgb sigma_a" [ 0.2 0.2 0.2 ] "rgb sigma_s" [ 0 0 0 ]
                 MediumInterface "" "outer"`,
                "",
            ),
        ).rejects.toThrow(/non-vacuum outside medium/);

        // 5. Distinct RGB absorption (chromatic sigma_t)
        await expect(
            parsePbrtToBuilder(
                `WorldBegin
                 MakeNamedMedium "redAbs" "string type" [ "homogeneous" ] "rgb sigma_a" [ 1.0 0.2 0.1 ] "rgb sigma_s" [ 0 0 0 ]`,
                "",
            ),
        ).rejects.toThrow(/chromatic extinction/);

        // 6. Distinct RGB emission (chromatic Le)
        await expect(
            parsePbrtToBuilder(
                `WorldBegin
                 MakeNamedMedium "orangeEmit" "string type" [ "homogeneous" ] "rgb sigma_a" [ 0.5 0.5 0.5 ] "rgb sigma_s" [ 0 0 0 ] "rgb Le" [ 1.0 0.3 0.1 ]`,
                "",
            ),
        ).rejects.toThrow(/chromatic emission/);
    });

    it("rejects invalid medium definitions and unknown MediumInterface names (R7)", async () => {
        await expect(
            parsePbrtToBuilder('WorldBegin\nMakeNamedMedium "bad" "string type" [ "cloud" ]\n', ""),
        ).rejects.toThrow(/unsupported medium type/);

        await expect(
            parsePbrtToBuilder('WorldBegin\nMediumInterface "missing" ""\n', ""),
        ).rejects.toThrow(/unknown inside medium/);

        await expect(
            parsePbrtToBuilder('WorldBegin\nMediumInterface "" "missing"\n', ""),
        ).rejects.toThrow(/unknown outside medium/);

        await expect(
            parsePbrtToBuilder('WorldBegin\nMakeNamedMedium "m" "string type" [ "homogeneous" ] "float scale" [ -1 ]\n', ""),
        ).rejects.toThrow(/scale/);

        await expect(
            parsePbrtToBuilder('WorldBegin\nMakeNamedMedium "m" "string type" [ "homogeneous" ] "float g" [ 1.0 ]\n', ""),
        ).rejects.toThrow(/anisotropy g/);

        await expect(
            parsePbrtToBuilder('WorldBegin\nMakeNamedMedium "m" "string type" [ "homogeneous" ] "rgb sigma_a" [ -0.1 0 0 ]\n', ""),
        ).rejects.toThrow(/sigma_a/);

        const neutral = '"rgb sigma_a" [ 0.5 0.5 0.5 ] "rgb sigma_s" [ 0.5 0.5 0.5 ]';

        await expect(
            parsePbrtToBuilder(
                `WorldBegin\nMakeNamedMedium "m" "string type" [ "uniformgrid" ] ${neutral} "integer nx" [ 2 ] "integer ny" [ 2 ] "integer nz" [ 2 ] "float density" [ 1 2 3 ]\n`,
                "",
            ),
        ).rejects.toThrow(/expects 8 density values, got 3/);

        await expect(
            parsePbrtToBuilder(
                `WorldBegin\nMakeNamedMedium "m" "string type" [ "uniformgrid" ] ${neutral} "integer nx" [ 1 ] "integer ny" [ 1 ] "integer nz" [ 1 ] "float density" [ -0.5 ]\n`,
                "",
            ),
        ).rejects.toThrow(/density\[0\]/);

        await expect(
            parsePbrtToBuilder(
                `WorldBegin\nMakeNamedMedium "m" "string type" [ "uniformgrid" ] ${neutral} "integer nx" [ 1 ] "integer ny" [ 1 ] "integer nz" [ 1 ] "float density" [ 1 ] "point3 p0" [ 1 0 0 ] "point3 p1" [ 0 1 1 ]\n`,
                "",
            ),
        ).rejects.toThrow(/p1 > p0/);

        await expect(
            parsePbrtToBuilder(`WorldBegin\nMakeNamedMedium "m" "string type" [ "nanovdb" ] ${neutral}\n`, ""),
        ).rejects.toThrow(/filename/);
    });
});
