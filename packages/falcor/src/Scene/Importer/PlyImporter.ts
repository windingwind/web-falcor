/**
 * Stanford PLY 1.0 point-cloud importer (ASCII, binary_little_endian, binary_big_endian) (A216 Fix 3).
 *
 * Handles faceless point-cloud `.ply` assets (with x/y/z positions, optional nx/ny/nz normals,
 * optional RGB/RGBA (`red/green/blue`, `r/g/b`, `diffuse_red/green/blue`) or 3DGS SH0 `f_dc_0..2`
 * vertex colors, and optional per-point `radius`/`scale_0..2`):
 *  - Points with normals (`nx, ny, nz`) build oriented micro-surfel quads (4 vertices, 2 triangles).
 *  - Points without normals build isotropic octahedron micro-spheres (6 vertices, 8 triangles) so
 *    normal-less LiDAR/photogrammetry clouds never vanish edge-on from any view direction (B2).
 *  - Per-point colors pack into a 1-texel-per-point sRGB RGBA8 color atlas on a single
 *    StandardMaterial (zero hidden passes; renders natively in all RenderGraphs).
 *  - Point radius is exposed via `options.pointRadius` (and `SceneBuilder.pointCloudRadius`),
 *    validated strictly (> 0, finite), logged via `Logger.info`, and recorded in `importNotes.plyPointRadius` (B1/R3).
 *  - Strict PLY 1.0 header & payload validation rejects malformed headers, wrong versions, bad counts,
 *    oversized allocations before allocation, and truncated ASCII/binary payloads with `RuntimeError` (B3/R7).
 *
 * Mesh `.ply` files with faces (`element face M > 0`) continue through FbxImporter/Assimp.
 */

import { RuntimeError } from "../../Core/Error.js";
import { Logger } from "../../Utils/Logger.js";
import { float2, float3, float4, normalize3, cross } from "../../Utils/Math/Vector.js";
import { ShadingModel, TextureHandleMode, packTextureHandle } from "../Material/MaterialData.js";
import type { TextureManager } from "../Material/TextureManager.js";
import type { SceneMaterialDesc, SceneMeshDesc } from "../Scene.js";
import type { StaticVertex } from "../SceneData.js";
import type { ImporterResult } from "./ImporterRegistry.js";

/** Spherical harmonics L=0 constant C0 = 1 / (2 * sqrt(pi)) used by 3D Gaussian Splatting PLY files. */
const kShC0 = 0.28209479177387814;

/** Byte sizes of all official Stanford PLY 1.0 scalar types. */
const kPlyScalarSize: Readonly<Record<string, number>> = {
    char: 1,
    int8: 1,
    uchar: 1,
    uint8: 1,
    short: 2,
    int16: 2,
    ushort: 2,
    uint16: 2,
    int: 4,
    int32: 4,
    uint: 4,
    uint32: 4,
    float: 4,
    float32: 4,
    double: 8,
    float64: 8,
};

/** Max texture atlas dimension supported by standard WebGPU devices (8192 x 8192 = 67M points). */
const kMaxAtlasDim = 8192;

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
    /** Per-point radius (length = count), if radius or scale_0..2 were present. */
    readonly radii?: Float32Array;
}

/** Parses and strictly validates the ASCII header of a Stanford PLY 1.0 file; throws RuntimeError on any violation (R7). */
export function parsePlyHeader(bytes: Uint8Array): PlyHeader {
    if (bytes.byteLength < 14) throw new RuntimeError("PlyImporter: file too small to be a valid PLY");

    // Scan line-by-line (up to 64 KiB) so "end_header" only matches on its own full line, never inside comments.
    const scanLimit = Math.min(bytes.byteLength, 65536);
    const dec = new TextDecoder();
    const lines: string[] = [];
    let lineStart = 0;
    let headerEnd = -1;
    for (let i = 0; i < scanLimit; i++) {
        if (bytes[i] === 0x0a) {
            const lineEnd = i > lineStart && bytes[i - 1] === 0x0d ? i - 1 : i;
            const line = dec.decode(bytes.subarray(lineStart, lineEnd)).trim();
            lineStart = i + 1;
            if (line === "end_header") {
                headerEnd = i + 1;
                break;
            }
            if (line.length > 0) lines.push(line);
        }
    }
    if (headerEnd < 0) throw new RuntimeError("PlyImporter: missing 'end_header' line terminator");
    if (lines[0] !== "ply") throw new RuntimeError("PlyImporter: missing 'ply' magic header");

    let format: PlyHeader["format"] | undefined;
    const elements: PlyElement[] = [];
    const seenElementNames = new Set<string>();

    for (let i = 1; i < lines.length; i++) {
        const line = lines[i]!;
        const toks = line.split(/\s+/);
        const kw = toks[0];
        if (kw === "comment" || kw === "obj_info") continue;
        if (kw === "format") {
            const f = toks[1];
            const ver = toks[2];
            if (toks.length !== 3 || (f !== "ascii" && f !== "binary_little_endian" && f !== "binary_big_endian")) {
                throw new RuntimeError(`PlyImporter: unsupported PLY format '${line}'`);
            }
            if (ver !== "1.0") {
                throw new RuntimeError(`PlyImporter: unsupported PLY version '${ver ?? ""}' (expected 1.0)`);
            }
            format = f;
        } else if (kw === "element") {
            if (toks.length !== 3 || !toks[1] || !/^\d+$/.test(toks[2]!)) {
                throw new RuntimeError(`PlyImporter: invalid element declaration '${line}'`);
            }
            const count = Number(toks[2]!);
            if (!Number.isSafeInteger(count) || count < 0) {
                throw new RuntimeError(`PlyImporter: invalid element count in '${line}'`);
            }
            if (seenElementNames.has(toks[1])) {
                throw new RuntimeError(`PlyImporter: duplicate element '${toks[1]}'`);
            }
            seenElementNames.add(toks[1]);
            elements.push({ name: toks[1], count, props: [] });
        } else if (kw === "property") {
            const el = elements[elements.length - 1];
            if (!el) throw new RuntimeError(`PlyImporter: property before element ('${line}')`);
            if (toks[1] === "list") {
                if (toks.length !== 5 || kPlyScalarSize[toks[2]!] === undefined || kPlyScalarSize[toks[3]!] === undefined || !toks[4]) {
                    throw new RuntimeError(`PlyImporter: invalid list property '${line}'`);
                }
                el.props.push({ name: toks[4], type: toks[3]!, isList: true, countType: toks[2]! });
            } else {
                if (toks.length !== 3 || kPlyScalarSize[toks[1]!] === undefined || !toks[2]) {
                    throw new RuntimeError(`PlyImporter: invalid scalar property '${line}'`);
                }
                el.props.push({ name: toks[2], type: toks[1]! });
            }
        } else {
            throw new RuntimeError(`PlyImporter: unrecognized header keyword '${kw ?? ""}'`);
        }
    }
    if (!format) throw new RuntimeError("PlyImporter: missing 'format' header line");
    return { format, elements, dataOffset: headerEnd };
}

/**
 * Fast header-only predicate: true when `bytes` is a valid PLY 1.0 file with vertices and zero
 * connectivity elements (faces/tristrips/edges) — i.e., a point cloud rather than a mesh.
 */
export function isPointCloudPly(bytes: Uint8Array): boolean {
    try {
        const hdr = parsePlyHeader(bytes);
        const vertexEl = hdr.elements.find((e) => e.name === "vertex");
        if (!vertexEl || vertexEl.count === 0) return false;
        const hasConnectivity = hdr.elements.some(
            (e) => (e.name === "face" || e.name === "tristrips" || e.name === "edge") && e.count > 0,
        );
        return !hasConnectivity;
    } catch {
        return false;
    }
}

function readBinaryScalar(dv: DataView, offset: number, type: string, le: boolean): [number, number] {
    const size = kPlyScalarSize[type];
    if (size === undefined) throw new RuntimeError(`PlyImporter: unsupported scalar type '${type}'`);
    if (offset + size > dv.byteLength) {
        throw new RuntimeError(`PlyImporter: truncated binary payload at byte offset ${offset} (need ${size}, remaining ${dv.byteLength - offset})`);
    }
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
    if (type === "char" || type === "int8") return Math.max(0, Math.min(255, Math.round(((value + 128) / 255) * 255)));
    if (type === "ushort" || type === "uint16") return Math.max(0, Math.min(255, Math.round((value / 65535) * 255)));
    if (type === "short" || type === "int16") return Math.max(0, Math.min(255, Math.round(((value + 32768) / 65535) * 255)));
    // Float / double colors are normalized [0, 1].
    return Math.max(0, Math.min(255, Math.round(Math.max(0, Math.min(1, value)) * 255)));
}

/** Validates minimum byte budget before allocating arrays so malicious/corrupt counts fail cleanly instead of OOM (R7). */
function validateBinaryByteBudget(hdr: PlyHeader, payloadBytes: number): void {
    let minRequired = 0;
    for (const el of hdr.elements) {
        let rowMin = 0;
        for (const p of el.props) {
            rowMin += p.isList ? kPlyScalarSize[p.countType!]! : kPlyScalarSize[p.type]!;
        }
        minRequired += el.count * rowMin;
        if (minRequired > payloadBytes) {
            throw new RuntimeError(
                `PlyImporter: binary payload truncated for element '${el.name}' (need >= ${minRequired} bytes, have ${payloadBytes})`,
            );
        }
    }
}

/** Parses a PLY 1.0 point cloud into typed arrays (positions, optional normals, colors, radii). */
export function parsePlyPointCloud(bytes: Uint8Array): PlyPointCloud {
    const hdr = parsePlyHeader(bytes);
    const vertexEl = hdr.elements.find((e) => e.name === "vertex");
    if (!vertexEl || vertexEl.count === 0) throw new RuntimeError("PlyImporter: PLY has no vertices");

    const payloadBytes = bytes.byteLength - hdr.dataOffset;
    if (hdr.format !== "ascii") {
        validateBinaryByteBudget(hdr, payloadBytes);
    } else {
        // Each ASCII vertex needs at least 5 bytes ("0 0 0") before allocation.
        if (vertexEl.count * 5 > payloadBytes + 1) {
            throw new RuntimeError(
                `PlyImporter: ASCII payload truncated for ${vertexEl.count} vertices (only ${payloadBytes} bytes remaining)`,
            );
        }
    }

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

    const ir = propIndex.get("red") ?? propIndex.get("r") ?? propIndex.get("diffuse_red");
    const ig = propIndex.get("green") ?? propIndex.get("g") ?? propIndex.get("diffuse_green");
    const ib = propIndex.get("blue") ?? propIndex.get("b") ?? propIndex.get("diffuse_blue");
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
        const px = vals[ix]!, py = vals[iy]!, pz = vals[iz]!;
        if (!Number.isFinite(px) || !Number.isFinite(py) || !Number.isFinite(pz)) {
            throw new RuntimeError(`PlyImporter: non-finite vertex position at index ${i}`);
        }
        positions[i * 3] = px;
        positions[i * 3 + 1] = py;
        positions[i * 3 + 2] = pz;
        if (normals) {
            const nx = vals[inx!]!, ny = vals[iny!]!, nz = vals[inz!]!;
            const len = Math.hypot(nx, ny, nz);
            if (Number.isFinite(len) && len > 1e-8) {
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
            const rVal = iRad !== undefined ? vals[iRad]! : Math.exp((vals[is0!]! + vals[is1!]! + vals[is2!]!) / 3);
            if (!Number.isFinite(rVal) || rVal <= 0) {
                throw new RuntimeError(`PlyImporter: invalid non-positive point radius at vertex ${i} (${rVal})`);
            }
            radii[i] = rVal;
        }
    };

    if (hdr.format === "ascii") {
        const body = new TextDecoder().decode(bytes.subarray(hdr.dataOffset)).trim();
        const toks = body.length > 0 ? body.split(/\s+/) : [];
        let cursor = 0;
        const nextFloat = (ctx: string): number => {
            if (cursor >= toks.length) throw new RuntimeError(`PlyImporter: truncated ASCII payload while reading ${ctx}`);
            const v = Number(toks[cursor++]!);
            if (!Number.isFinite(v)) throw new RuntimeError(`PlyImporter: invalid ASCII number '${toks[cursor - 1]}' in ${ctx}`);
            return v;
        };
        for (const el of hdr.elements) {
            const vals = new Array<number>(el.props.length);
            for (let e = 0; e < el.count; e++) {
                for (let p = 0; p < el.props.length; p++) {
                    const prop = el.props[p]!;
                    if (prop.isList) {
                        const cnt = nextFloat(`${el.name}[${e}].${prop.name}.count`);
                        if (!Number.isInteger(cnt) || cnt < 0 || cursor + cnt > toks.length) {
                            throw new RuntimeError(`PlyImporter: invalid or truncated ASCII list in ${el.name}[${e}].${prop.name}`);
                        }
                        cursor += cnt;
                    } else {
                        vals[p] = nextFloat(`${el.name}[${e}].${prop.name}`);
                    }
                }
                if (el.name === "vertex") consumeVertex(e, vals);
            }
        }
    } else {
        const le = hdr.format === "binary_little_endian";
        const dv = new DataView(bytes.buffer, bytes.byteOffset + hdr.dataOffset, payloadBytes);
        let off = 0;
        for (const el of hdr.elements) {
            const vals = new Array<number>(el.props.length);
            for (let e = 0; e < el.count; e++) {
                for (let p = 0; p < el.props.length; p++) {
                    const prop = el.props[p]!;
                    if (prop.isList) {
                        const [cnt, cs] = readBinaryScalar(dv, off, prop.countType!, le);
                        off += cs;
                        const itemSize = kPlyScalarSize[prop.type]!;
                        if (cnt < 0 || off + cnt * itemSize > dv.byteLength) {
                            throw new RuntimeError(`PlyImporter: truncated binary list in ${el.name}[${e}].${prop.name}`);
                        }
                        off += cnt * itemSize;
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

/**
 * Default point-radius convention when neither `options.pointRadius` nor per-point `radius`/`scale_*`
 * is provided: half the mean surface spacing `0.5 * sqrt(bboxArea / N)` (0.01 for degenerate clouds).
 * Always logged and recorded in `importNotes.plyPointRadius` (A216 B1/R3).
 */
export function defaultPlyPointRadius(positions: Float32Array, count: number): number {
    let minX = Infinity, minY = Infinity, minZ = Infinity;
    let maxX = -Infinity, maxY = -Infinity, maxZ = -Infinity;
    for (let i = 0; i < count; i++) {
        const x = positions[i * 3]!, y = positions[i * 3 + 1]!, z = positions[i * 3 + 2]!;
        if (x < minX) minX = x; if (x > maxX) maxX = x;
        if (y < minY) minY = y; if (y > maxY) maxY = y;
        if (z < minZ) minZ = z; if (z > maxZ) maxZ = z;
    }
    const extents = [Math.max(0, maxX - minX), Math.max(0, maxY - minY), Math.max(0, maxZ - minZ)].sort((a, b) => b - a);
    const area = extents[0]! * extents[1]!;
    if (area <= 1e-12) return 0.01;
    return 0.5 * Math.sqrt(area / Math.max(1, count));
}

// Unit octahedron vertices & outward triangles for normal-less point clouds (6 verts, 8 tris; isotropic from all view directions, B2).
const kOctaVerts: readonly [number, number, number][] = [
    [1, 0, 0],
    [-1, 0, 0],
    [0, 1, 0],
    [0, -1, 0],
    [0, 0, 1],
    [0, 0, -1],
];
const kOctaTris: readonly [number, number, number][] = [
    [0, 2, 4], [2, 1, 4], [1, 3, 4], [3, 0, 4],
    [2, 0, 5], [1, 2, 5], [3, 1, 5], [0, 3, 5],
];

export interface PlyImportOptions {
    /** Explicit point radius in scene units (validated > 0, finite). Overrides automatic spacing convention. */
    pointRadius?: number;
    name?: string;
}

/**
 * Builds renderable point-cloud geometry:
 *  - Oriented micro-surfel quads (4 verts, 2 tris) when per-point normals are authored.
 *  - Isotropic octahedron micro-spheres (6 verts, 8 tris) when normals are absent (never vanishes edge-on, B2).
 * Packs per-point RGB into a 1-texel-per-point sRGB RGBA8 color atlas when vertex colors are present.
 */
export async function buildPlyPointCloudDescs(
    cloud: PlyPointCloud,
    textureManager?: TextureManager,
    options?: PlyImportOptions,
): Promise<ImporterResult> {
    if (options?.pointRadius !== undefined && (!Number.isFinite(options.pointRadius) || options.pointRadius <= 0)) {
        throw new RuntimeError(`PlyImporter: pointRadius must be finite and > 0 (got ${options.pointRadius})`);
    }
    const n = cloud.count;
    const resolvedRadius = options?.pointRadius ?? (cloud.radii ? cloud.radii[0]! : defaultPlyPointRadius(cloud.positions, n));
    if (!cloud.radii && options?.pointRadius === undefined) {
        Logger.info(`PlyImporter: using default pointRadius=${resolvedRadius.toPrecision(4)} for ${n} points (override via SceneBuilder.pointCloudRadius)`);
    }

    // Pack per-point colors into a square power-of-two RGBA8 atlas (1 texel per point).
    let atlasW = 1;
    let atlasH = 1;
    let texBaseColor: number | undefined;
    if (cloud.colors) {
        const side = Math.ceil(Math.sqrt(n));
        atlasW = 1 << Math.ceil(Math.log2(Math.max(1, side)));
        atlasH = 1 << Math.ceil(Math.log2(Math.max(1, Math.ceil(n / atlasW))));
        if (atlasW > kMaxAtlasDim || atlasH > kMaxAtlasDim) {
            throw new RuntimeError(`PlyImporter: point count ${n} exceeds max color atlas capacity (${kMaxAtlasDim}x${kMaxAtlasDim})`);
        }
        if (textureManager && typeof createImageBitmap === "function" && typeof ImageData === "function") {
            const atlasBytes = new Uint8ClampedArray(atlasW * atlasH * 4);
            atlasBytes.set(cloud.colors, 0);
            for (let i = n * 4; i < atlasBytes.length; i += 4) {
                atlasBytes[i] = 255;
                atlasBytes[i + 1] = 255;
                atlasBytes[i + 2] = 255;
                atlasBytes[i + 3] = 255;
            }
            const bitmap = await createImageBitmap(new ImageData(atlasBytes, atlasW, atlasH), {
                premultiplyAlpha: "none",
                colorSpaceConversion: "none",
            });
            texBaseColor = packTextureHandle(TextureHandleMode.Texture, textureManager.addTexture({ bitmap, srgb: true }));
        } else {
            Logger.warning(`PlyImporter: vertex colors present (${n} points) but no TextureManager/ImageBitmap available; using neutral base color`);
        }
    }

    const hasNormals = cloud.normals !== undefined;
    const vertsPerPoint = hasNormals ? 4 : 6;
    const indicesPerPoint = hasNormals ? 6 : 24;
    const vertices: StaticVertex[] = new Array(n * vertsPerPoint);
    const indices = new Uint32Array(n * indicesPerPoint);

    for (let i = 0; i < n; i++) {
        const px = cloud.positions[i * 3]!;
        const py = cloud.positions[i * 3 + 1]!;
        const pz = cloud.positions[i * 3 + 2]!;
        const r = options?.pointRadius ?? (cloud.radii ? cloud.radii[i]! : resolvedRadius);
        const u = ((i % atlasW) + 0.5) / atlasW;
        const v = (Math.floor(i / atlasW) + 0.5) / atlasH;
        const texCrd = new float2(u, v);
        const baseV = i * vertsPerPoint;
        const baseI = i * indicesPerPoint;

        if (hasNormals) {
            const normal = normalize3(new float3(cloud.normals![i * 3]!, cloud.normals![i * 3 + 1]!, cloud.normals![i * 3 + 2]!));
            const helper = Math.abs(normal.y) < 0.99 ? new float3(0, 1, 0) : new float3(1, 0, 0);
            const tangent = normalize3(cross(helper, normal));
            const bitangent = normalize3(cross(normal, tangent));
            const tan4 = new float4(tangent.x, tangent.y, tangent.z, 1);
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
            indices[baseI] = baseV;
            indices[baseI + 1] = baseV + 1;
            indices[baseI + 2] = baseV + 2;
            indices[baseI + 3] = baseV;
            indices[baseI + 4] = baseV + 2;
            indices[baseI + 5] = baseV + 3;
        } else {
            // Isotropic octahedron micro-sphere (6 vertices, 8 triangles, outward unit normals).
            for (let c = 0; c < 6; c++) {
                const [ox, oy, oz] = kOctaVerts[c]!;
                const normal = new float3(ox, oy, oz);
                const tan = Math.abs(oy) < 0.99 ? normalize3(cross(new float3(0, 1, 0), normal)) : new float3(1, 0, 0);
                vertices[baseV + c] = {
                    position: new float3(px + ox * r, py + oy * r, pz + oz * r),
                    normal,
                    tangent: new float4(tan.x, tan.y, tan.z, 1),
                    texCrd,
                };
            }
            for (let t = 0; t < 8; t++) {
                const [a, b, c] = kOctaTris[t]!;
                indices[baseI + t * 3] = baseV + a;
                indices[baseI + t * 3 + 1] = baseV + b;
                indices[baseI + t * 3 + 2] = baseV + c;
            }
        }
    }

    const material: SceneMaterialDesc = {
        name: options?.name ?? "PlyPointCloudMaterial",
        header: { doubleSided: hasNormals },
        basic: {
            shadingModel: ShadingModel.MetalRough,
            baseColor: new float4(1, 1, 1, 1),
            specular: new float4(0, 1, 0, 0), // matte diffuse per-point splats (roughness=1, metallic=0)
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
        importNotes: { plyPointCount: n, plyPointRadius: resolvedRadius },
    };
}

export class PlyImporter {
    static async parseToDescs(
        bytes: Uint8Array,
        _url: string,
        textureManager?: TextureManager,
        options?: PlyImportOptions,
    ): Promise<ImporterResult> {
        const cloud = parsePlyPointCloud(bytes);
        return buildPlyPointCloudDescs(cloud, textureManager, options);
    }
}
