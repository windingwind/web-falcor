/**
 * Stanford PLY 1.0 point-cloud importer (ASCII, binary_little_endian, binary_big_endian) (A216 Fix 3).
 *
 * Handles faceless point-cloud `.ply` assets (with x/y/z positions, optional nx/ny/nz normals,
 * optional RGB/RGBA or 3DGS SH0 `f_dc_0..2` vertex colors, and optional per-point radius/scale)
 * by building oriented micro-surfel quads with a 1-texel-per-point color atlas texture on a single
 * StandardMaterial — requiring zero hidden passes and rendering natively in every RenderGraph
 * (GBufferRT, GBufferRaster, VBufferRT, PathTracer, DeferredLighting, PointCloudLayer).
 *
 * Mesh `.ply` files with faces (`element face M > 0`) continue through FbxImporter/Assimp.
 */

import { RuntimeError } from "../../Core/Error.js";
import { float2, float3, float4, normalize3, cross } from "../../Utils/Math/Vector.js";
import { ShadingModel, TextureHandleMode, packTextureHandle } from "../Material/MaterialData.js";
import type { TextureManager } from "../Material/TextureManager.js";
import type { SceneMaterialDesc, SceneMeshDesc } from "../Scene.js";
import type { StaticVertex } from "../SceneData.js";
import type { ImporterResult } from "./ImporterRegistry.js";

/** Spherical harmonics L=0 constant C0 = 1 / (2 * sqrt(pi)) used by 3D Gaussian Splatting PLY files. */
const kShC0 = 0.28209479177387814;

export interface PlyProperty {
    readonly name: string;
    readonly type: string;
    readonly isList?: boolean;
    readonly countType?: string;
}

export interface PlyElement {
    readonly name: string;
    readonly count: number;
    readonly props: PlyProperty[];
}

export interface PlyHeader {
    readonly format: "ascii" | "binary_little_endian" | "binary_big_endian";
    readonly elements: readonly PlyElement[];
    readonly dataOffset: number;
}

export interface PlyPointCloud {
    readonly count: number;
    /** Packed xyz positions (length = count * 3). */
    readonly positions: Float32Array;
    /** Packed unit normals (length = count * 3), if nx/ny/nz were present. */
    readonly normals?: Float32Array;
    /** Packed sRGB RGBA8 colors (length = count * 4), if color properties were present. */
    readonly colors?: Uint8Array;
    /** Per-point surfel radius (length = count), if radius or scale_0..2 were present. */
    readonly radii?: Float32Array;
}

/** Parses only the ASCII header of a PLY 1.0 file; throws RuntimeError on invalid PLY headers. */
export function parsePlyHeader(bytes: Uint8Array): PlyHeader {
    if (bytes.byteLength < 14) throw new RuntimeError("PlyImporter: file too small to be a valid PLY");
    // Locate "end_header" followed by LF or CRLF (scan only header region, up to 64 KiB).
    const scanLimit = Math.min(bytes.byteLength, 65536);
    let headerEnd = -1;
    for (let i = 0; i <= scanLimit - 10; i++) {
        if (
            bytes[i] === 0x65 && // 'e'
            bytes[i + 1] === 0x6e && // 'n'
            bytes[i + 2] === 0x64 && // 'd'
            bytes[i + 3] === 0x5f && // '_'
            bytes[i + 4] === 0x68 && // 'h'
            bytes[i + 5] === 0x65 && // 'e'
            bytes[i + 6] === 0x61 && // 'a'
            bytes[i + 7] === 0x64 && // 'd'
            bytes[i + 8] === 0x65 && // 'e'
            bytes[i + 9] === 0x72 // 'r'
        ) {
            const after = bytes[i + 10];
            if (after === 0x0a) {
                headerEnd = i + 11;
                break;
            }
            if (after === 0x0d && bytes[i + 11] === 0x0a) {
                headerEnd = i + 12;
                break;
            }
        }
    }
    if (headerEnd < 0) throw new RuntimeError("PlyImporter: missing 'end_header' terminator");

    const lines = new TextDecoder()
        .decode(bytes.subarray(0, headerEnd))
        .split(/\r?\n/)
        .map((l) => l.trim())
        .filter((l) => l.length > 0);
    if (lines[0] !== "ply") throw new RuntimeError("PlyImporter: missing 'ply' magic header");

    let format: PlyHeader["format"] | undefined;
    const elements: PlyElement[] = [];
    for (let i = 1; i < lines.length; i++) {
        const line = lines[i]!;
        if (line === "end_header") break;
        const toks = line.split(/\s+/);
        const kw = toks[0];
        if (kw === "comment" || kw === "obj_info") continue;
        if (kw === "format") {
            const f = toks[1];
            if (f !== "ascii" && f !== "binary_little_endian" && f !== "binary_big_endian") {
                throw new RuntimeError(`PlyImporter: unsupported PLY format '${f ?? ""}'`);
            }
            format = f;
        } else if (kw === "element") {
            const count = Number.parseInt(toks[2] ?? "", 10);
            if (!toks[1] || !Number.isFinite(count) || count < 0) {
                throw new RuntimeError(`PlyImporter: invalid element declaration '${line}'`);
            }
            elements.push({ name: toks[1], count, props: [] });
        } else if (kw === "property") {
            const el = elements[elements.length - 1];
            if (!el) throw new RuntimeError(`PlyImporter: property before element ('${line}')`);
            if (toks[1] === "list") {
                el.props.push({ name: toks[4]!, type: toks[3]!, isList: true, countType: toks[2]! });
            } else {
                el.props.push({ name: toks[2]!, type: toks[1]! });
            }
        }
    }
    if (!format) throw new RuntimeError("PlyImporter: missing 'format' header line");
    return { format, elements, dataOffset: headerEnd };
}

/**
 * Fast header-only predicate: true when `bytes` is a valid PLY file with vertices and zero faces
 * (a point cloud, as opposed to a triangle/polygon mesh).
 */
export function isPointCloudPly(bytes: Uint8Array): boolean {
    try {
        const hdr = parsePlyHeader(bytes);
        const vertexEl = hdr.elements.find((e) => e.name === "vertex");
        if (!vertexEl || vertexEl.count === 0) return false;
        const faceEl = hdr.elements.find((e) => e.name === "face");
        return !faceEl || faceEl.count === 0;
    } catch {
        return false;
    }
}

function readBinaryScalar(dv: DataView, offset: number, type: string, le: boolean): [number, number] {
    switch (type) {
        case "char":
        case "int8":
            return [dv.getInt8(offset), 1];
        case "uchar":
        case "uint8":
            return [dv.getUint8(offset), 1];
        case "short":
        case "int16":
            return [dv.getInt16(offset, le), 2];
        case "ushort":
        case "uint16":
            return [dv.getUint16(offset, le), 2];
        case "int":
        case "int32":
            return [dv.getInt32(offset, le), 4];
        case "uint":
        case "uint32":
            return [dv.getUint32(offset, le), 4];
        case "float":
        case "float32":
            return [dv.getFloat32(offset, le), 4];
        case "double":
        case "float64":
            return [dv.getFloat64(offset, le), 8];
        default:
            throw new RuntimeError(`PlyImporter: unsupported scalar type '${type}'`);
    }
}

function colorToByte(value: number, type: string): number {
    if (type === "uchar" || type === "uint8") return Math.max(0, Math.min(255, Math.round(value)));
    if (type === "ushort" || type === "uint16") return Math.max(0, Math.min(255, Math.round((value / 65535) * 255)));
    // Float / double colors are normalized [0, 1].
    return Math.max(0, Math.min(255, Math.round(Math.max(0, Math.min(1, value)) * 255)));
}

/** Parses a PLY 1.0 point cloud into typed arrays (positions, optional normals, colors, radii). */
export function parsePlyPointCloud(bytes: Uint8Array): PlyPointCloud {
    const hdr = parsePlyHeader(bytes);
    const vertexEl = hdr.elements.find((e) => e.name === "vertex");
    if (!vertexEl || vertexEl.count === 0) throw new RuntimeError("PlyImporter: PLY has no vertices");

    const propIndex = new Map<string, number>();
    vertexEl.props.forEach((p, idx) => propIndex.set(p.name, idx));
    const ix = propIndex.get("x");
    const iy = propIndex.get("y");
    const iz = propIndex.get("z");
    if (ix === undefined || iy === undefined || iz === undefined) {
        throw new RuntimeError("PlyImporter: vertex element missing required x/y/z properties");
    }

    const inx = propIndex.get("nx");
    const iny = propIndex.get("ny");
    const inz = propIndex.get("nz");
    const hasNormals = inx !== undefined && iny !== undefined && inz !== undefined;

    const ir = propIndex.get("red") ?? propIndex.get("r");
    const ig = propIndex.get("green") ?? propIndex.get("g");
    const ib = propIndex.get("blue") ?? propIndex.get("b");
    const ia = propIndex.get("alpha") ?? propIndex.get("a");
    const hasRgb = ir !== undefined && ig !== undefined && ib !== undefined;

    const idc0 = propIndex.get("f_dc_0");
    const idc1 = propIndex.get("f_dc_1");
    const idc2 = propIndex.get("f_dc_2");
    const hasShDc = !hasRgb && idc0 !== undefined && idc1 !== undefined && idc2 !== undefined;
    const hasColors = hasRgb || hasShDc;

    const iRad = propIndex.get("radius");
    const is0 = propIndex.get("scale_0");
    const is1 = propIndex.get("scale_1");
    const is2 = propIndex.get("scale_2");
    const hasRadii = iRad !== undefined || (is0 !== undefined && is1 !== undefined && is2 !== undefined);

    const n = vertexEl.count;
    const positions = new Float32Array(n * 3);
    const normals = hasNormals ? new Float32Array(n * 3) : undefined;
    const colors = hasColors ? new Uint8Array(n * 4) : undefined;
    const radii = hasRadii ? new Float32Array(n) : undefined;

    const rType = hasRgb ? vertexEl.props[ir!]!.type : "float";
    const gType = hasRgb ? vertexEl.props[ig!]!.type : "float";
    const bType = hasRgb ? vertexEl.props[ib!]!.type : "float";
    const aType = ia !== undefined ? vertexEl.props[ia]!.type : "uchar";

    const consumeVertex = (i: number, vals: number[]) => {
        positions[i * 3] = vals[ix]!;
        positions[i * 3 + 1] = vals[iy]!;
        positions[i * 3 + 2] = vals[iz]!;
        if (normals) {
            const nx = vals[inx!]!, ny = vals[iny!]!, nz = vals[inz!]!;
            const len = Math.hypot(nx, ny, nz);
            if (len > 1e-8) {
                normals[i * 3] = nx / len;
                normals[i * 3 + 1] = ny / len;
                normals[i * 3 + 2] = nz / len;
            } else {
                normals[i * 3 + 1] = 1;
            }
        }
        if (colors) {
            if (hasRgb) {
                colors[i * 4] = colorToByte(vals[ir!]!, rType);
                colors[i * 4 + 1] = colorToByte(vals[ig!]!, gType);
                colors[i * 4 + 2] = colorToByte(vals[ib!]!, bType);
                colors[i * 4 + 3] = ia !== undefined ? colorToByte(vals[ia]!, aType) : 255;
            } else if (hasShDc) {
                colors[i * 4] = Math.max(0, Math.min(255, Math.round((0.5 + kShC0 * vals[idc0!]!) * 255)));
                colors[i * 4 + 1] = Math.max(0, Math.min(255, Math.round((0.5 + kShC0 * vals[idc1!]!) * 255)));
                colors[i * 4 + 2] = Math.max(0, Math.min(255, Math.round((0.5 + kShC0 * vals[idc2!]!) * 255)));
                colors[i * 4 + 3] = 255;
            }
        }
        if (radii) {
            if (iRad !== undefined) {
                radii[i] = Math.max(1e-5, vals[iRad]!);
            } else {
                radii[i] = Math.max(1e-5, Math.exp((vals[is0!]! + vals[is1!]! + vals[is2!]!) / 3));
            }
        }
    };

    if (hdr.format === "ascii") {
        const body = new TextDecoder().decode(bytes.subarray(hdr.dataOffset));
        const toks = body.trim().split(/\s+/);
        let cursor = 0;
        for (const el of hdr.elements) {
            const vals = new Array<number>(el.props.length);
            for (let e = 0; e < el.count; e++) {
                for (let p = 0; p < el.props.length; p++) {
                    const prop = el.props[p]!;
                    if (prop.isList) {
                        const cnt = Number.parseInt(toks[cursor++]!, 10);
                        cursor += cnt;
                    } else {
                        vals[p] = Number.parseFloat(toks[cursor++]!);
                    }
                }
                if (el.name === "vertex") consumeVertex(e, vals);
            }
        }
    } else {
        const le = hdr.format === "binary_little_endian";
        const dv = new DataView(bytes.buffer, bytes.byteOffset + hdr.dataOffset, bytes.byteLength - hdr.dataOffset);
        let off = 0;
        for (const el of hdr.elements) {
            const vals = new Array<number>(el.props.length);
            for (let e = 0; e < el.count; e++) {
                for (let p = 0; p < el.props.length; p++) {
                    const prop = el.props[p]!;
                    if (prop.isList) {
                        const [cnt, cs] = readBinaryScalar(dv, off, prop.countType!, le);
                        off += cs;
                        for (let c = 0; c < cnt; c++) {
                            const [, is] = readBinaryScalar(dv, off, prop.type, le);
                            off += is;
                        }
                    } else {
                        const [v, sz] = readBinaryScalar(dv, off, prop.type, le);
                        off += sz;
                        vals[p] = v;
                    }
                }
                if (el.name === "vertex") consumeVertex(e, vals);
            }
        }
    }

    return { count: n, positions, normals, colors, radii };
}

/** Estimates a visually clean default surfel radius from the cloud's bounding box and point count. */
function estimateSurfelRadius(positions: Float32Array, count: number): number {
    let minX = Infinity, minY = Infinity, minZ = Infinity;
    let maxX = -Infinity, maxY = -Infinity, maxZ = -Infinity;
    for (let i = 0; i < count; i++) {
        const x = positions[i * 3]!, y = positions[i * 3 + 1]!, z = positions[i * 3 + 2]!;
        if (x < minX) minX = x; if (x > maxX) maxX = x;
        if (y < minY) minY = y; if (y > maxY) maxY = y;
        if (z < minZ) minZ = z; if (z > maxZ) maxZ = z;
    }
    const dx = Math.max(0, maxX - minX);
    const dy = Math.max(0, maxY - minY);
    const dz = Math.max(0, maxZ - minZ);
    const diag = Math.hypot(dx, dy, dz);
    if (diag <= 1e-6) return 0.01;
    // Approximate surface area from the two largest extents, then target ~1.25x nearest-neighbor spacing.
    const extents = [dx, dy, dz].sort((a, b) => b - a);
    const area = Math.max(extents[0]! * extents[1]!, diag * diag * 0.01);
    const spacing = Math.sqrt(area / Math.max(1, count));
    return Math.max(diag * 0.001, Math.min(diag * 0.05, spacing * 0.75));
}

/**
 * Builds oriented micro-surfel quads (4 vertices, 2 triangles per point) and a 1-texel-per-point
 * sRGB RGBA8 color atlas when vertex colors are present.
 */
export async function buildPlyPointCloudDescs(
    cloud: PlyPointCloud,
    textureManager?: TextureManager,
    options?: { surfelRadius?: number; name?: string },
): Promise<ImporterResult> {
    const n = cloud.count;
    const defaultRadius = options?.surfelRadius ?? estimateSurfelRadius(cloud.positions, n);

    // Pack per-point colors into a square power-of-two RGBA8 atlas (1 texel per point, zero neighbor bleed).
    let atlasW = 1;
    let atlasH = 1;
    let texBaseColor: number | undefined;
    if (cloud.colors && textureManager) {
        const side = Math.ceil(Math.sqrt(n));
        atlasW = 1 << Math.ceil(Math.log2(Math.max(1, side)));
        atlasH = 1 << Math.ceil(Math.log2(Math.max(1, Math.ceil(n / atlasW))));
        const atlasBytes = new Uint8ClampedArray(atlasW * atlasH * 4);
        atlasBytes.set(cloud.colors, 0);
        // Fill unused tail texels with opaque white.
        for (let i = n * 4; i < atlasBytes.length; i += 4) {
            atlasBytes[i] = 255;
            atlasBytes[i + 1] = 255;
            atlasBytes[i + 2] = 255;
            atlasBytes[i + 3] = 255;
        }
        if (typeof createImageBitmap === "function" && typeof ImageData === "function") {
            const bitmap = await createImageBitmap(new ImageData(atlasBytes, atlasW, atlasH), {
                premultiplyAlpha: "none",
                colorSpaceConversion: "none",
            });
            texBaseColor = packTextureHandle(TextureHandleMode.Texture, textureManager.addTexture({ bitmap, srgb: true }));
        }
    }

    const vertices: StaticVertex[] = new Array(n * 4);
    const indices = new Uint32Array(n * 6);

    for (let i = 0; i < n; i++) {
        const px = cloud.positions[i * 3]!;
        const py = cloud.positions[i * 3 + 1]!;
        const pz = cloud.positions[i * 3 + 2]!;
        const nx = cloud.normals ? cloud.normals[i * 3]! : 0;
        const ny = cloud.normals ? cloud.normals[i * 3 + 1]! : 0;
        const nz = cloud.normals ? cloud.normals[i * 3 + 2]! : 1;
        const normal = normalize3(new float3(nx, ny, nz));
        // Build orthonormal tangent basis (t, b) perpendicular to normal.
        const helper = Math.abs(normal.y) < 0.99 ? new float3(0, 1, 0) : new float3(1, 0, 0);
        const tangent = normalize3(cross(helper, normal));
        const bitangent = normalize3(cross(normal, tangent));
        const r = cloud.radii ? cloud.radii[i]! : defaultRadius;

        const u = ((i % atlasW) + 0.5) / atlasW;
        const v = (Math.floor(i / atlasW) + 0.5) / atlasH;
        const texCrd = new float2(u, v);
        const tan4 = new float4(tangent.x, tangent.y, tangent.z, 1);

        const baseV = i * 4;
        const corners: [number, number][] = [[-r, -r], [r, -r], [r, r], [-r, r]];
        for (let c = 0; c < 4; c++) {
            const [su, sv] = corners[c]!;
            vertices[baseV + c] = {
                position: new float3(
                    px + tangent.x * su + bitangent.x * sv,
                    py + tangent.y * su + bitangent.y * sv,
                    pz + tangent.z * su + bitangent.z * sv,
                ),
                normal,
                tangent: tan4,
                texCrd,
            };
        }
        const baseI = i * 6;
        indices[baseI] = baseV;
        indices[baseI + 1] = baseV + 1;
        indices[baseI + 2] = baseV + 2;
        indices[baseI + 3] = baseV;
        indices[baseI + 4] = baseV + 2;
        indices[baseI + 5] = baseV + 3;
    }

    const material: SceneMaterialDesc = {
        name: options?.name ?? "PlyPointCloudMaterial",
        header: { doubleSided: true },
        basic: {
            shadingModel: ShadingModel.MetalRough,
            baseColor: new float4(texBaseColor !== undefined ? 1 : 0.7, texBaseColor !== undefined ? 1 : 0.7, texBaseColor !== undefined ? 1 : 0.7, 1),
            specular: new float4(0, 0.85, 0, 0),
            ...(texBaseColor !== undefined && { texBaseColor }),
        },
    };
    const mesh: SceneMeshDesc = { materialID: 0, vertices, indices };
    return {
        meshes: [mesh],
        materials: [material],
        nodes: [],
        animations: [],
        weightTracks: [],
        lights: [],
        importNotes: {},
    };
}

export class PlyImporter {
    static async parseToDescs(
        bytes: Uint8Array,
        _url: string,
        textureManager?: TextureManager,
        options?: { surfelRadius?: number; name?: string },
    ): Promise<ImporterResult> {
        const cloud = parsePlyPointCloud(bytes);
        return buildPlyPointCloudDescs(cloud, textureManager, options);
    }
}
