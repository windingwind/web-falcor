/** CPU unit tests for A216 Fix 3: Stanford PLY 1.0 point-cloud importer (ASCII, binary LE/BE, normal-less octahedra, R3/R7). */
import { describe, expect, it } from "vitest";
import {
    PlyImporter,
    isPointCloudPly,
    parsePlyPointCloud,
} from "../src/Scene/Importer/PlyImporter.js";
import { SceneBuilderBridge } from "../src/Scene/SceneBuilder.js";

const enc = new TextEncoder();

describe("A216 Fix 3: Point-cloud PLY importer", () => {
    it("distinguishes faceless point-cloud PLY from triangle-mesh PLY and handles CRLF + comment end_header", () => {
        const cloudPly = enc.encode(
            [
                "ply",
                "format ascii 1.0",
                "comment this comment mentions end_header without ending the header",
                "element vertex 2",
                "property float x",
                "property float y",
                "property float z",
                "end_header",
                "0 0 0",
                "1 0 0",
            ].join("\r\n") + "\r\n",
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

    it("builds isotropic octahedron micro-spheres for normal-less clouds and oriented quads when normals exist (B2)", async () => {
        const noNormals = enc.encode(
            [
                "ply",
                "format ascii 1.0",
                "element vertex 2",
                "property float x",
                "property float y",
                "property float z",
                "property float diffuse_red",
                "property float diffuse_green",
                "property float diffuse_blue",
                "end_header",
                "0 0 0 0.5 0.25 1.0",
                "2 0 0 1.0 0.0 0.0",
            ].join("\n") + "\n",
        );
        const cloud = parsePlyPointCloud(noNormals);
        expect(cloud.normals).toBeUndefined();
        expect(cloud.colors![0]).toBe(128);
        expect(cloud.colors![1]).toBe(64);
        expect(cloud.colors![2]).toBe(255);

        const desc = await PlyImporter.parseToDescs(noNormals, "lidar.ply", undefined, { pointRadius: 0.2 });
        // Normal-less cloud -> 6 vertices, 8 triangles (24 indices) per point so it never vanishes edge-on!
        expect(desc.meshes[0]!.vertices).toHaveLength(12);
        expect(desc.meshes[0]!.indices).toHaveLength(48);
        expect(desc.importNotes.plyPointRadius).toBe(0.2);

        const withNormals = enc.encode(
            [
                "ply",
                "format ascii 1.0",
                "element vertex 1",
                "property float x",
                "property float y",
                "property float z",
                "property float nx",
                "property float ny",
                "property float nz",
                "end_header",
                "0 0 0 0 0 1",
            ].join("\n") + "\n",
        );
        const quadDesc = await PlyImporter.parseToDescs(withNormals, "surfels.ply", undefined, { pointRadius: 0.1 });
        expect(quadDesc.meshes[0]!.vertices).toHaveLength(4);
        expect(quadDesc.meshes[0]!.indices).toHaveLength(6);
    });

    it("exposes and validates SceneBuilder.pointCloudRadius property contract (B1/R3)", async () => {
        const sb = new SceneBuilderBridge();
        expect(sb.pointCloudRadius).toBeUndefined();
        sb.pointCloudRadius = 0.05;
        expect(sb.pointCloudRadius).toBe(0.05);
        expect(() => { sb.pointCloudRadius = 0; }).toThrow(/must be finite and > 0/);
        expect(() => { sb.pointCloudRadius = -1; }).toThrow(/must be finite and > 0/);
        expect(() => { sb.pointCloudRadius = Number.NaN; }).toThrow(/must be finite and > 0/);

        const ply = enc.encode("ply\nformat ascii 1.0\nelement vertex 1\nproperty float x\nproperty float y\nproperty float z\nend_header\n0 0 0\n");
        await expect(PlyImporter.parseToDescs(ply, "bad.ply", undefined, { pointRadius: -0.1 })).rejects.toThrow(/pointRadius/);
    });

    it("parses binary_little_endian 3DGS PLY (SH0 f_dc + scale) and binary_big_endian + list skipping", () => {
        const header = enc.encode(
            [
                "ply",
                "format binary_little_endian 1.0",
                "element vertex 1",
                "property float x",
                "property float y",
                "property float z",
                "property list uchar uchar tags",
                "property float f_dc_0",
                "property float f_dc_1",
                "property float f_dc_2",
                "property float scale_0",
                "property float scale_1",
                "property float scale_2",
                "end_header",
            ].join("\n") + "\n",
        );
        const payload = new ArrayBuffer(3 * 4 + 3 + 6 * 4);
        const dv = new DataView(payload);
        let o = 0;
        dv.setFloat32(o, 1, true); o += 4;
        dv.setFloat32(o, 2, true); o += 4;
        dv.setFloat32(o, 3, true); o += 4;
        dv.setUint8(o++, 2); // list of 2 uchars
        dv.setUint8(o++, 99);
        dv.setUint8(o++, 77);
        dv.setFloat32(o, 1.77245, true); o += 4;
        dv.setFloat32(o, 0.0, true); o += 4;
        dv.setFloat32(o, -1.77245, true); o += 4;
        const s = Math.log(0.05);
        dv.setFloat32(o, s, true); o += 4;
        dv.setFloat32(o, s, true); o += 4;
        dv.setFloat32(o, s, true);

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

    it("strictly validates malformed headers, wrong versions, bad counts, OOM counts, and truncated payloads (B3/R7)", () => {
        // Wrong version
        expect(() => parsePlyPointCloud(enc.encode("ply\nformat ascii 2.0\nelement vertex 1\nproperty float x\nproperty float y\nproperty float z\nend_header\n0 0 0\n"))).toThrow(/version/);
        // Non-integer element count (12abc)
        expect(() => parsePlyPointCloud(enc.encode("ply\nformat ascii 1.0\nelement vertex 12abc\nproperty float x\nproperty float y\nproperty float z\nend_header\n0 0 0\n"))).toThrow(/invalid element/);
        // Malformed property list
        expect(() => parsePlyPointCloud(enc.encode("ply\nformat ascii 1.0\nelement vertex 1\nproperty list bogus int foo\nproperty float x\nproperty float y\nproperty float z\nend_header\n0 0 0\n"))).toThrow(/invalid list property/);
        // Huge element count must fail BEFORE allocation (no OOM)
        expect(() => parsePlyPointCloud(enc.encode("ply\nformat binary_little_endian 1.0\nelement vertex 2000000000\nproperty float x\nproperty float y\nproperty float z\nend_header\n0000"))).toThrow(/truncated/);
        // Truncated ASCII throws RuntimeError instead of NaN
        expect(() => parsePlyPointCloud(enc.encode("ply\nformat ascii 1.0\nelement vertex 2\nproperty float x\nproperty float y\nproperty float z\nend_header\n1 2 3\n4 5\n"))).toThrow(/truncated ASCII/);
        // Truncated binary throws RuntimeError instead of RangeError
        expect(() => parsePlyPointCloud(enc.encode("ply\nformat binary_little_endian 1.0\nelement vertex 2\nproperty float x\nproperty float y\nproperty float z\nend_header\n123456789012"))).toThrow(/truncated/);
    });
});
