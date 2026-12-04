/** CPU unit tests for A216 Fix 3: Stanford PLY 1.0 point-cloud importer (ASCII, binary LE/BE, RGB & 3DGS SH0). */
import { describe, expect, it } from "vitest";
import {
    PlyImporter,
    isPointCloudPly,
    parsePlyPointCloud,
} from "../src/Scene/Importer/PlyImporter.js";

const enc = new TextEncoder();

describe("A216 Fix 3: Point-cloud PLY importer", () => {
    it("distinguishes faceless point-cloud PLY from triangle-mesh PLY", () => {
        const cloudPly = enc.encode(
            [
                "ply",
                "format ascii 1.0",
                "element vertex 2",
                "property float x",
                "property float y",
                "property float z",
                "end_header",
                "0 0 0",
                "1 0 0",
            ].join("\n") + "\n",
        );
        const meshPly = enc.encode(
            [
                "ply",
                "format ascii 1.0",
                "element vertex 3",
                "property float x",
                "property float y",
                "property float z",
                "element face 1",
                "property list uchar int vertex_indices",
                "end_header",
                "0 0 0",
                "1 0 0",
                "0 1 0",
                "3 0 1 2",
            ].join("\n") + "\n",
        );
        expect(isPointCloudPly(cloudPly)).toBe(true);
        expect(isPointCloudPly(meshPly)).toBe(false);
    });

    it("parses ASCII PLY with positions, normals, and uchar RGB colors", async () => {
        const ascii = enc.encode(
            [
                "ply",
                "format ascii 1.0",
                "comment test point cloud",
                "element vertex 2",
                "property float x",
                "property float y",
                "property float z",
                "property float nx",
                "property float ny",
                "property float nz",
                "property uchar red",
                "property uchar green",
                "property uchar blue",
                "end_header",
                "-1 0 0 0 0 1 255 0 0",
                "1 2 3 0 1 0 0 128 255",
            ].join("\n") + "\n",
        );
        const cloud = parsePlyPointCloud(ascii);
        expect(cloud.count).toBe(2);
        expect(Array.from(cloud.positions)).toEqual([-1, 0, 0, 1, 2, 3]);
        expect(Array.from(cloud.normals!)).toEqual([0, 0, 1, 0, 1, 0]);
        expect(Array.from(cloud.colors!)).toEqual([255, 0, 0, 255, 0, 128, 255, 255]);

        const desc = await PlyImporter.parseToDescs(ascii, "test.ply");
        expect(desc.meshes).toHaveLength(1);
        expect(desc.meshes[0]!.vertices).toHaveLength(8); // 4 vertices per surfel quad
        expect(desc.meshes[0]!.indices).toHaveLength(12); // 2 triangles per surfel quad
        expect(desc.materials).toHaveLength(1);
        expect(desc.materials[0]!.header?.doubleSided).toBe(true);
    });

    it("parses binary_little_endian 3DGS PLY with f_dc_0..2 SH0 colors and scale_0..2", () => {
        const header = enc.encode(
            [
                "ply",
                "format binary_little_endian 1.0",
                "element vertex 1",
                "property float x",
                "property float y",
                "property float z",
                "property float f_dc_0",
                "property float f_dc_1",
                "property float f_dc_2",
                "property float scale_0",
                "property float scale_1",
                "property float scale_2",
                "end_header",
            ].join("\n") + "\n",
        );
        const payload = new ArrayBuffer(9 * 4);
        const dv = new DataView(payload);
        // position (1, 2, 3)
        dv.setFloat32(0, 1, true);
        dv.setFloat32(4, 2, true);
        dv.setFloat32(8, 3, true);
        // f_dc: +1.772 -> 0.5 + 0.28209 * 1.772 ~= 1.0 (255); 0 -> 0.5 (128); -1.772 -> 0.0 (0)
        dv.setFloat32(12, 1.77245, true);
        dv.setFloat32(16, 0.0, true);
        dv.setFloat32(20, -1.77245, true);
        // log-scale = ln(0.05)
        const s = Math.log(0.05);
        dv.setFloat32(24, s, true);
        dv.setFloat32(28, s, true);
        dv.setFloat32(32, s, true);

        const bytes = new Uint8Array(header.length + payload.byteLength);
        bytes.set(header, 0);
        bytes.set(new Uint8Array(payload), header.length);

        const cloud = parsePlyPointCloud(bytes);
        expect(cloud.count).toBe(1);
        expect(cloud.colors![0]).toBe(255);
        expect(cloud.colors![1]).toBe(128);
        expect(cloud.colors![2]).toBe(0);
        expect(cloud.radii![0]).toBeCloseTo(0.05, 5);
    });

    it("parses binary_big_endian PLY and rejects invalid headers (P9)", () => {
        const header = enc.encode(
            [
                "ply",
                "format binary_big_endian 1.0",
                "element vertex 1",
                "property float x",
                "property float y",
                "property float z",
                "end_header",
            ].join("\n") + "\n",
        );
        const payload = new ArrayBuffer(12);
        const dv = new DataView(payload);
        dv.setFloat32(0, 4.5, false);
        dv.setFloat32(4, -2.0, false);
        dv.setFloat32(8, 1.25, false);
        const bytes = new Uint8Array(header.length + 12);
        bytes.set(header, 0);
        bytes.set(new Uint8Array(payload), header.length);

        const cloud = parsePlyPointCloud(bytes);
        expect(Array.from(cloud.positions)).toEqual([4.5, -2.0, 1.25]);

        expect(() => parsePlyPointCloud(enc.encode("not a ply file at all"))).toThrow();
    });
});
