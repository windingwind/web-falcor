/**
 * pbrt-v4 scene importer (Scene/Importer) — mirrors upstream Falcor's
 * plugins/importers/PBRTImporter, which itself supports only a limited subset
 * of pbrt-v4. A `.pbrt` file is a *whole scene* (camera + lights + geometry),
 * so unlike the mesh-only glTF/FBX importers this drives a full SceneBuilder
 * and produces a Scene, more like a .pyscene.
 *
 * Coverage (matching the upstream importer's README):
 *   - Camera: perspective (fov, lensradius, focaldistance)
 *   - Materials -> StandardMaterial: diffuse, coateddiffuse, conductor,
 *     coatedconductor, dielectric, thindielectric, diffusetransmission, mix;
 *     plus pbrt-v3 compatibility aliases (matte, mirror, metal, glass, plastic,
 *     substrate, translucent, uber, disney) following pbrt-v4's --upgrade semantics.
 *   - Shapes: trianglemesh, plymesh, sphere, disk, cylinder, bilinearmesh, curve,
 *     plus pbrt-v3 compatibility shape `cone`.
 *   - Lights: distant (-> DirectionalLight), point, spot, infinite w/ filename (-> env map),
 *     area light diffuse (-> emissive StandardMaterial). Point/spot power & k_e formulas
 *     and MixMaterial semantics follow pbrt-v4 (Apache-2.0, Matt Pharr et al.).
 *   - Transforms: Transform/ConcatTransform/Translate/Rotate/Scale/LookAt/Identity
 *   - Structure: WorldBegin, AttributeBegin/End, TransformBegin/End,
 *     MakeNamedMaterial/NamedMaterial/Material, AreaLightSource,
 *     ReverseOrientation, Include/Import
 *
 * Coordinate handling follows upstream exactly: geometry is kept in pbrt's
 * (left-handed) coordinates verbatim; only the camera is z-flipped (kInvertZ)
 * to look correctly in Falcor's right-handed space.
 *
 * Materials map to StandardMaterial by default; with the Settings option
 * `PBRTImporter:usePBRTMaterials` (same key as native) diffuse/coateddiffuse/
 * conductor/coatedconductor/dielectric/diffusetransmission map to the
 * dedicated PBRT material classes instead (area lights stay Standard, like
 * native). Spectral parameters (named, sampled and blackbody) convert to RGB
 * through the CIE curves exactly as native does (Utils/Color/Spectrum.ts), and
 * `infinite` lights take native's two paths: a constant `L` becomes a one-pixel
 * env map, a `filename` an equal-area-octahedral map converted to lat-long.
 * Documented divergence: non-constant/anisotropic roughness is not supported.
 */

import type { Device } from "../../Core/API/Device.js";
import type { Scene } from "../Scene.js";
import type { StaticVertex } from "../SceneData.js";
import { LightType, createPackedVertices, kPackedVertexFloats } from "../SceneData.js";
import { MaterialType } from "../Material/MaterialData.js";
import { float2, float3, float4, normalize3, sub3, cross, dot3 } from "../../Utils/Math/Vector.js";
import {
    float4x4,
    mulMat,
    inverse,
    matrixFromTranslation,
    matrixFromScaling,
    matrixFromRotationAxisAngle,
    transformPoint,
    transformVector,
    extractEulerAngleXYZ,
} from "../../Utils/Math/Matrix.js";
import { fovYToFocalLength } from "../Camera/Camera.js";
import { BlackbodySpectrum, PiecewiseLinearSpectrum, Spectra, spectrumToRGB } from "../../Utils/Color/Spectrum.js";
import { RuntimeError } from "../../Core/Error.js";
import { AssetCategory, resolveAssetUrl, withScriptSearchPath } from "../../Core/AssetResolver.js";
import { getGlobalSettings } from "../../Utils/Scripting/Scripting.js";
import {
    SceneBuilderBridge,
    SceneBuilderFlags,
    CameraBridge,
    GridVolumeBridge,
    LightBridge,
    MaterialBridge,
    TriangleMesh,
    type TriangleMeshDesc,
} from "../SceneBuilder.js";
import type { ParsedFloatGrid } from "../Volume/VDBLoader.js";
import { convertToLinearSweptSphere, convertToPolytube } from "../Curves/CurveTessellation.js";

// pbrt is left-handed; Falcor is right-handed. Upstream flips only the camera's
// z axis (geometry is loaded verbatim). Mirrors PBRTImporter.cpp `kInvertZ`.
const kInvertZ = matrixFromScaling(new float3(1, 1, -1));
const radians = (deg: number) => (deg * Math.PI) / 180;

// -------------------------------------------------------------------------
// Tokenizer
// -------------------------------------------------------------------------

interface Token {
    kind: "string" | "lbracket" | "rbracket" | "word";
    text: string;
}

/** Splits pbrt source into tokens (quoted strings, brackets, bare words). */
function tokenize(src: string): Token[] {
    const tokens: Token[] = [];
    let i = 0;
    const n = src.length;
    while (i < n) {
        const c = src[i]!;
        if (c === "#") {
            // Comment to end of line.
            while (i < n && src[i] !== "\n") i++;
        } else if (c === " " || c === "\t" || c === "\r" || c === "\n") {
            i++;
        } else if (c === '"') {
            let j = i + 1;
            while (j < n && src[j] !== '"') j++;
            tokens.push({ kind: "string", text: src.slice(i + 1, j) });
            i = j + 1;
        } else if (c === "[") {
            tokens.push({ kind: "lbracket", text: "[" });
            i++;
        } else if (c === "]") {
            tokens.push({ kind: "rbracket", text: "]" });
            i++;
        } else {
            let j = i;
            while (j < n && !" \t\r\n[]\"#".includes(src[j]!)) j++;
            tokens.push({ kind: "word", text: src.slice(i, j) });
            i = j;
        }
    }
    return tokens;
}

// -------------------------------------------------------------------------
// Parameter lists  ("type name" [ values ])
// -------------------------------------------------------------------------

interface Param {
    type: string;
    values: string[];
}
type Params = Map<string, Param>;

/** Typed accessors over a parsed parameter dictionary. */
const P = {
    float(p: Params, name: string, def: number): number {
        const v = p.get(name);
        return v && v.values.length ? parseFloat(v.values[0]!) : def;
    },
    has(p: Params, name: string): boolean {
        return p.has(name);
    },
    bool(p: Params, name: string, def: boolean): boolean {
        const v = p.get(name);
        if (!v || !v.values.length) return def;
        return v.values[0] === "true";
    },
    string(p: Params, name: string, def = ""): string {
        const v = p.get(name);
        return v && v.values.length ? v.values[0]! : def;
    },
    ints(p: Params, name: string): number[] {
        const v = p.get(name);
        return v ? v.values.map((s) => Math.trunc(parseFloat(s))) : [];
    },
    floats(p: Params, name: string): number[] {
        const v = p.get(name);
        return v ? v.values.map(parseFloat) : [];
    },
    /**
     * rgb/color -> float3; single float -> gray; blackbody, named and sampled
     * spectra -> RGB through the CIE curves (mirrors getSpectrumAsRGB).
     */
    rgb(p: Params, name: string, def: float3): float3 {
        const v = p.get(name);
        if (!v || !v.values.length) return def;
        if (v.type === "rgb" || v.type === "color" || v.type === "vector3" || v.type === "point3") {
            const f = v.values.map(parseFloat);
            return new float3(f[0]!, f[1] ?? f[0]!, f[2] ?? f[0]!);
        }
        if (v.type === "float") {
            const g = parseFloat(v.values[0]!);
            return new float3(g, g, g);
        }
        return spectrumParamToRGB(v, name) ?? def;
    },
    /** Mirrors ParameterDictionary::hasSpectrum. */
    hasSpectrum(p: Params, name: string): boolean {
        const t = p.get(name)?.type;
        return t === "rgb" || t === "blackbody" || t === "spectrum";
    },
};

/**
 * Mirrors ParameterDictionary::extractSpectrumArray + spectrumToRGB for the
 * spectral parameter types: `blackbody [T]`, `spectrum "named"` and
 * `spectrum [lambda value ...]`. Returns undefined for anything else.
 */
function spectrumParamToRGB(v: Param, name: string): float3 | undefined {
    if (v.type === "blackbody") return spectrumToRGB(new BlackbodySpectrum(parseFloat(v.values[0]!)));
    if (v.type !== "spectrum") return undefined;
    const first = v.values[0]!;
    if (Number.isFinite(Number(first))) {
        const f = v.values.map(parseFloat);
        if (f.length % 2 !== 0) throw new RuntimeError(`pbrt: found odd number of values for '${name}'`);
        const wavelengths: number[] = [];
        const values: number[] = [];
        for (let i = 0; i < f.length; i += 2) {
            if (i > 0 && f[i]! <= wavelengths[wavelengths.length - 1]!) {
                throw new RuntimeError(`pbrt: spectrum '${name}' wavelengths aren't increasing`);
            }
            wavelengths.push(f[i]!);
            values.push(f[i + 1]!);
        }
        return spectrumToRGB(new PiecewiseLinearSpectrum(wavelengths, values));
    }
    const named = Spectra.getNamedSpectrum(first);
    // Native falls back to reading a spectrum file, which it leaves unimplemented.
    if (!named) throw new RuntimeError(`pbrt: unable to read spectrum file '${first}'`);
    return spectrumToRGB(named);
}

/** RGB of one of native's named spectra (they are always present). */
function namedSpectrumRGB(name: string): float3 {
    return spectrumToRGB(Spectra.getNamedSpectrum(name)!);
}

// -------------------------------------------------------------------------
// Material / light intermediate + conductor helpers
// -------------------------------------------------------------------------

interface MaterialDef {
    type: string;
    name: string;
    params: Params;
}

/** A `Texture` directive: `Texture "name" "spectrum|float" "class" params`. */
interface TextureDef {
    /** "spectrum" or "float". */
    kind: string;
    /** pbrt texture class: imagemap, constant, scale, mix, checkerboard, ... */
    textureClass: string;
    params: Params;
}

// Native's default conductor is copper: the "metal-Cu" eta/k spectra in RGB.
const copperEta = () => namedSpectrumRGB("metal-Cu-eta");
const copperK = () => namedSpectrumRGB("metal-Cu-k");

/** Fresnel reflectance of a conductor (mirrors fresnelDieletricConductor). */
function fresnelConductor(eta: float3, k: float3, cosTheta: number): float3 {
    const c2 = cosTheta * cosTheta;
    const s2 = 1 - c2;
    const out = (e: number, kk: number): number => {
        const eta2 = e * e;
        const k2 = kk * kk;
        const t0 = eta2 - k2 - s2;
        const a2b2 = Math.sqrt(Math.max(0, t0 * t0 + 4 * eta2 * k2));
        const t1 = a2b2 + c2;
        const a = Math.sqrt(Math.max(0, 0.5 * (a2b2 + t0)));
        const t2 = 2 * a * cosTheta;
        const Rs = (t1 - t2) / (t1 + t2);
        const t3 = c2 * a2b2 + s2 * s2;
        const t4 = t2 * s2;
        const Rp = (Rs * (t3 - t4)) / (t3 + t4);
        return 0.5 * (Rp + Rs);
    };
    return new float3(out(eta.x, k.x), out(eta.y, k.y), out(eta.z, k.z));
}

/** getRoughness -> NDF alpha (replicates upstream, incl. the u+v sum). */
function scalarRoughnessAlpha(p: Params, rName = "roughness", uName = "uroughness", vName = "vroughness"): number {
    const uc = P.has(p, uName) ? P.float(p, uName, 0) : P.float(p, rName, 0);
    const vc = P.has(p, vName) ? P.float(p, vName, 0) : P.float(p, rName, 0);
    // Native quirk kept: getRoughness builds float2{u + v} (a broadcast of the sum).
    let alpha = uc + vc;
    if (P.bool(p, "remaproughness", true)) alpha = Math.sqrt(alpha);
    return alpha;
}

/** Mirrors getScalarEta: a spectral eta collapses to the mean of its RGB. */
function scalarEta(p: Params, name = "eta"): number {
    if (P.hasSpectrum(p, name)) {
        const rgb = P.rgb(p, name, new float3(1.5, 1.5, 1.5));
        return (rgb.x + rgb.y + rgb.z) / 3;
    }
    return P.float(p, name, 1.5);
}

/** Mirrors getConductorEtaK: reflectance -> (eta=1, k from Fresnel inversion), else eta/k (copper default). */
function conductorEtaK(p: Params, rName = "reflectance", etaName = "eta", kName = "k"): { eta: float3; k: float3 } {
    if (P.has(p, rName)) {
        const r = P.rgb(p, rName, new float3(0.5, 0.5, 0.5));
        const cl = (x: number) => Math.min(0.9999, Math.max(0, x));
        const rc = new float3(cl(r.x), cl(r.y), cl(r.z));
        const k = new float3(
            (2 * Math.sqrt(rc.x)) / Math.sqrt(1 - rc.x),
            (2 * Math.sqrt(rc.y)) / Math.sqrt(1 - rc.y),
            (2 * Math.sqrt(rc.z)) / Math.sqrt(1 - rc.z),
        );
        return { eta: new float3(1, 1, 1), k };
    }
    return {
        eta: P.has(p, etaName) ? P.rgb(p, etaName, copperEta()) : copperEta(),
        k: P.has(p, kName) ? P.rgb(p, kName, copperK()) : copperK(),
    };
}

function conductorSpecularAlbedo(p: Params, rName = "reflectance", etaName = "eta", kName = "k"): float3 {
    const { eta, k } = conductorEtaK(p, rName, etaName, kName);
    return fresnelConductor(eta, k, 1);
}

// -------------------------------------------------------------------------
// Minimal PLY loader (ascii + binary_little_endian), for `plymesh`.
// -------------------------------------------------------------------------

const kPlyTypeSize: Record<string, number> = {
    char: 1, uchar: 1, int8: 1, uint8: 1,
    short: 2, ushort: 2, int16: 2, uint16: 2,
    int: 4, uint: 4, int32: 4, uint32: 4, float: 4, float32: 4,
    double: 8, float64: 8,
};

function parsePly(buf: ArrayBuffer): TriangleMeshDesc {
    const bytes = new Uint8Array(buf);
    // Read the ascii header (terminated by "end_header\n").
    let headerEnd = -1;
    for (let i = 0; i < bytes.length - 10; i++) {
        if (bytes[i] === 0x65 /*e*/ && String.fromCharCode(...bytes.slice(i, i + 10)) === "end_header") {
            let j = i + 10;
            while (j < bytes.length && bytes[j] !== 0x0a) j++;
            headerEnd = j + 1;
            break;
        }
    }
    if (headerEnd < 0) throw new RuntimeError("PLY: no end_header");
    const header = new TextDecoder().decode(bytes.slice(0, headerEnd));
    const lines = header.split("\n").map((l) => l.trim()).filter(Boolean);

    let format = "ascii";
    interface Prop { name: string; type: string; isList?: boolean; countType?: string; }
    interface Elem { name: string; count: number; props: Prop[]; }
    const elems: Elem[] = [];
    for (const line of lines) {
        const t = line.split(/\s+/);
        if (t[0] === "format") format = t[1]!;
        else if (t[0] === "element") elems.push({ name: t[1]!, count: parseInt(t[2]!), props: [] });
        else if (t[0] === "property") {
            const el = elems[elems.length - 1]!;
            if (t[1] === "list") el.props.push({ name: t[4]!, type: t[3]!, isList: true, countType: t[2]! });
            else el.props.push({ name: t[2]!, type: t[1]! });
        }
    }

    const positions: float3[] = [];
    const normals: float3[] = [];
    const uvs: float2[] = [];
    const indices: number[] = [];

    if (format === "ascii") {
        const body = new TextDecoder().decode(bytes.slice(headerEnd));
        const toks = body.split(/\s+/).filter(Boolean);
        let k = 0;
        for (const el of elems) {
            for (let e = 0; e < el.count; e++) {
                const vals: Record<string, number> = {};
                const face: number[] = [];
                for (const pr of el.props) {
                    if (pr.isList) {
                        const cnt = parseFloat(toks[k++]!);
                        for (let c = 0; c < cnt; c++) face.push(Math.trunc(parseFloat(toks[k++]!)));
                    } else vals[pr.name] = parseFloat(toks[k++]!);
                }
                consumeElem(el.name, vals, face);
            }
        }
    } else {
        const le = format !== "binary_big_endian";
        const dv = new DataView(buf, headerEnd);
        let off = 0;
        const read = (type: string): number => {
            let v = 0;
            switch (type) {
                case "char": case "int8": v = dv.getInt8(off); off += 1; break;
                case "uchar": case "uint8": v = dv.getUint8(off); off += 1; break;
                case "short": case "int16": v = dv.getInt16(off, le); off += 2; break;
                case "ushort": case "uint16": v = dv.getUint16(off, le); off += 2; break;
                case "int": case "int32": v = dv.getInt32(off, le); off += 4; break;
                case "uint": case "uint32": v = dv.getUint32(off, le); off += 4; break;
                case "float": case "float32": v = dv.getFloat32(off, le); off += 4; break;
                case "double": case "float64": v = dv.getFloat64(off, le); off += 8; break;
                default: off += kPlyTypeSize[type] ?? 4; break;
            }
            return v;
        };
        for (const el of elems) {
            for (let e = 0; e < el.count; e++) {
                const vals: Record<string, number> = {};
                const face: number[] = [];
                for (const pr of el.props) {
                    if (pr.isList) {
                        const cnt = read(pr.countType!);
                        for (let c = 0; c < cnt; c++) face.push(read(pr.type));
                    } else vals[pr.name] = read(pr.type);
                }
                consumeElem(el.name, vals, face);
            }
        }
    }

    function consumeElem(elem: string, vals: Record<string, number>, face: number[]): void {
        if (elem === "vertex") {
            positions.push(new float3(vals.x ?? 0, vals.y ?? 0, vals.z ?? 0));
            if ("nx" in vals) normals.push(new float3(vals.nx!, vals.ny ?? 0, vals.nz ?? 0));
            const u = vals.u ?? vals.s;
            const v = vals.v ?? vals.t;
            if (u !== undefined) uvs.push(new float2(u, v ?? 0));
        } else if (elem === "face") {
            // Fan-triangulate polygons.
            for (let f = 2; f < face.length; f++) indices.push(face[0]!, face[f - 1]!, face[f]!);
        }
    }

    return assembleMesh(positions, indices, normals.length === positions.length ? normals : [], uvs.length === positions.length ? uvs : []);
}

// -------------------------------------------------------------------------
// Mesh assembly (shared by trianglemesh + plymesh)
// -------------------------------------------------------------------------


/** Builds a TriangleMeshDesc; computes smooth normals if none are supplied. */
function assembleMesh(positions: float3[], indices: number[], normals: float3[], uvs: float2[]): TriangleMeshDesc {
    let N = normals;
    if (N.length !== positions.length) {
        // Area-weighted smooth normals.
        const acc = positions.map(() => new float3(0, 0, 0));
        for (let i = 0; i + 2 < indices.length; i += 3) {
            const a = positions[indices[i]!]!;
            const b = positions[indices[i + 1]!]!;
            const c = positions[indices[i + 2]!]!;
            const n = cross(sub3(b, a), sub3(c, a));
            for (const idx of [indices[i]!, indices[i + 1]!, indices[i + 2]!]) {
                acc[idx]!.x += n.x; acc[idx]!.y += n.y; acc[idx]!.z += n.z;
            }
        }
        N = acc.map((n) => {
            const l = Math.hypot(n.x, n.y, n.z);
            return l > 0 ? new float3(n.x / l, n.y / l, n.z / l) : new float3(0, 1, 0);
        });
    }
    // Packed f32 vertices (native stores f32 from the start): large scenes stay within the JS heap.
    const data = new Float32Array(positions.length * kPackedVertexFloats);
    positions.forEach((p, i) => {
        const [n, uv] = [N[i]!, uvs[i]];
        data.set([p.x, p.y, p.z, n.x, n.y, n.z, 0, 0, 0, 0, uv?.x ?? 0, uv?.y ?? 0], i * kPackedVertexFloats);
    });
    return { vertices: createPackedVertices(positions.length, data), indices: new Uint32Array(indices) };
}

// -------------------------------------------------------------------------
// Parser / interpreter
// -------------------------------------------------------------------------

interface GfxState {
    ctm: float4x4;
    reverseOrientation: boolean;
    material: MaterialDef | null; // current (named or inline)
    areaLight: Params | null;
    mediumInside: string;
    mediumOutside: string;
}

interface PbrtNamedMedium {
    readonly name: string;
    readonly type: "homogeneous" | "uniformgrid" | "nanovdb";
    readonly densityScale: number;
    readonly albedo: float3;
    readonly anisotropy: number;
    readonly emissionScale: number;
    readonly ctm: float4x4;
    // uniformgrid
    readonly gridDims?: [number, number, number];
    readonly gridDensity?: Float32Array;
    readonly p0?: [number, number, number];
    readonly p1?: [number, number, number];
    // nanovdb
    readonly filename?: string;
}

/** Builds a NanoVDB-compatible ParsedFloatGrid of size [nx, ny, nz] in index space [0, nx] x [0, ny] x [0, nz] (scale = 1). */
function buildPbrtFloatGrid(
    dims: [number, number, number],
    valueAt: (i: number, j: number, k: number) => number,
    background = 0,
    pad = 0,
): ParsedFloatGrid {
    const kLeafDim = 8;
    const leaves = new Map<string, { origin: [number, number, number]; mask: Uint8Array; values: Float32Array }>();
    for (let i = -pad; i < dims[0] + pad; i++) {
        for (let j = -pad; j < dims[1] + pad; j++) {
            for (let k = -pad; k < dims[2] + pad; k++) {
                const origin: [number, number, number] = [
                    Math.floor(i / kLeafDim) * kLeafDim,
                    Math.floor(j / kLeafDim) * kLeafDim,
                    Math.floor(k / kLeafDim) * kLeafDim,
                ];
                const key = `${origin[0]},${origin[1]},${origin[2]}`;
                let leaf = leaves.get(key);
                if (!leaf) {
                    const values = new Float32Array(512);
                    if (background !== 0) values.fill(background);
                    leaf = { origin, mask: new Uint8Array(64), values };
                    leaves.set(key, leaf);
                }
                const inside = i >= 0 && j >= 0 && k >= 0 && i < dims[0] && j < dims[1] && k < dims[2];
                const n = ((i - origin[0]) << 6) | ((j - origin[1]) << 3) | (k - origin[2]);
                leaf.values[n] = inside ? valueAt(i, j, k) : background;
                leaf.mask[n >> 3]! |= 1 << (n & 7);
            }
        }
    }
    const list = [...leaves.values()];
    return {
        translation: [0, 0, 0],
        scale: 1,
        background,
        leafOrigins: list.map((l) => l.origin),
        leafMasks: list.map((l) => l.mask),
        leafValues: list.map((l) => l.values),
    };
}

interface CurveAggregate {
    key: string;
    transform: float4x4;
    material: MaterialBridge;
    splitDepth: number;
    /** Point count per strand. */
    strands: number[];
    /** xyz per point, concatenated over strands. */
    points: number[];
    widths: number[];
}

/** Returns true when all three RGB channels are equal within relative tolerance 1e-4. */
function isAchromatic(c: float3): boolean {
    const spread = Math.max(Math.abs(c.x - c.y), Math.abs(c.y - c.z), Math.abs(c.x - c.z));
    return spread <= 1e-4 * Math.max(1, Math.abs(c.x), Math.abs(c.y), Math.abs(c.z));
}

/**
 * Proves that `mesh` transformed by `ctm` is a complete, hole-free, duplicate-free closed world-space axis-aligned
 * box: every triangle has positive area and lies on one of the 6 outer AABB planes, outward-oriented directed edges
 * form a closed 2-manifold (`count(u->v) === 1` and `count(v->u) === 1` for every edge), and each face's positive
 * area equals the exact face rectangle area. Returns `[min, max]` or null.
 */
function extractWorldBoxBounds(
    mesh: TriangleMeshDesc,
    ctm: float4x4,
): { min: [number, number, number]; max: [number, number, number] } | null {
    if (mesh.vertices.length < 8 || mesh.indices.length < 36 || mesh.indices.length % 3 !== 0) return null;
    const worldPos: float3[] = new Array(mesh.vertices.length);
    const min: [number, number, number] = [Infinity, Infinity, Infinity];
    const max: [number, number, number] = [-Infinity, -Infinity, -Infinity];
    for (let i = 0; i < mesh.vertices.length; i++) {
        const p = transformPoint(ctm, mesh.vertices[i]!.position);
        worldPos[i] = p;
        min[0] = Math.min(min[0], p.x); max[0] = Math.max(max[0], p.x);
        min[1] = Math.min(min[1], p.y); max[1] = Math.max(max[1], p.y);
        min[2] = Math.min(min[2], p.z); max[2] = Math.max(max[2], p.z);
    }
    const sx = max[0] - min[0], sy = max[1] - min[1], sz = max[2] - min[2];
    if (!(sx > 1e-6 && sy > 1e-6 && sz > 1e-6)) return null;
    const maxExtent = Math.max(sx, sy, sz);
    const tol = 1e-4 * maxExtent;
    const vKey = (p: float3): string =>
        `${Math.round((p.x - min[0]) / tol)},${Math.round((p.y - min[1]) / tol)},${Math.round((p.z - min[2]) / tol)}`;
    const faceExpectedArea = [sy * sz, sy * sz, sx * sz, sx * sz, sx * sy, sx * sy];
    const faceNormal: [number, number, number][] = [
        [-1, 0, 0], [1, 0, 0],
        [0, -1, 0], [0, 1, 0],
        [0, 0, -1], [0, 0, 1],
    ];
    const faceArea = [0, 0, 0, 0, 0, 0];
    const directedEdges = new Map<string, number>();

    for (let t = 0; t < mesh.indices.length; t += 3) {
        const p0 = worldPos[mesh.indices[t]!]!;
        const p1 = worldPos[mesh.indices[t + 1]!]!;
        const p2 = worldPos[mesh.indices[t + 2]!]!;
        const c0 = [p0.x, p0.y, p0.z], c1 = [p1.x, p1.y, p1.z], c2 = [p2.x, p2.y, p2.z];
        let matchedFace = -1;
        for (let a = 0; a < 3; a++) {
            if (Math.abs(c0[a]! - min[a]!) <= tol && Math.abs(c1[a]! - min[a]!) <= tol && Math.abs(c2[a]! - min[a]!) <= tol) {
                matchedFace = a * 2;
                break;
            }
            if (Math.abs(c0[a]! - max[a]!) <= tol && Math.abs(c1[a]! - max[a]!) <= tol && Math.abs(c2[a]! - max[a]!) <= tol) {
                matchedFace = a * 2 + 1;
                break;
            }
        }
        if (matchedFace < 0) return null;

        const n = cross(sub3(p1, p0), sub3(p2, p0));
        const fn = faceNormal[matchedFace]!;
        const signedDoubleArea = n.x * fn[0] + n.y * fn[1] + n.z * fn[2];
        const triArea = 0.5 * Math.abs(signedDoubleArea);
        if (!(triArea > 1e-8 * faceExpectedArea[matchedFace]!)) return null;
        faceArea[matchedFace]! += triArea;

        const k0 = vKey(p0);
        let k1 = vKey(p1);
        let k2 = vKey(p2);
        if (signedDoubleArea < 0) [k1, k2] = [k2, k1];
        if (k0 === k1 || k1 === k2 || k2 === k0) return null;

        for (const [u, v] of [[k0, k1], [k1, k2], [k2, k0]] as const) {
            const ek = `${u}->${v}`;
            const next = (directedEdges.get(ek) ?? 0) + 1;
            if (next > 1) return null; // duplicate / overlapping triangle
            directedEdges.set(ek, next);
        }
    }

    for (let f = 0; f < 6; f++) {
        if (Math.abs(faceArea[f]! - faceExpectedArea[f]!) > 1e-4 * faceExpectedArea[f]!) return null;
    }
    for (const edgeKey of directedEdges.keys()) {
        const sep = edgeKey.indexOf("->");
        const revKey = `${edgeKey.slice(sep + 2)}->${edgeKey.slice(0, sep)}`;
        if (directedEdges.get(revKey) !== 1) return null; // unclosed boundary edge / hole
    }
    return { min, max };
}

class PbrtScene {
    private builder: SceneBuilderBridge;
    private curveAggregates: CurveAggregate[] = [];
    private namedMaterials = new Map<string, MaterialDef>();
    private namedMedia = new Map<string, PbrtNamedMedium>();
    private emittedGridBounds = new Map<string, { min: [number, number, number]; max: [number, number, number] }>();
    /** Named `Texture` declarations, referenced by material parameters. */
    private textures = new Map<string, TextureDef>();
    private matCache = new Map<MaterialDef, MaterialBridge>();
    private state: GfxState = { ctm: float4x4.identity(), reverseOrientation: false, material: null, areaLight: null, mediumInside: "", mediumOutside: "" };
    private stack: GfxState[] = [];
    private cameraFromWorld: float4x4 | null = null;
    private cameraParams: Params | null = null;
    private warned = new Set<string>();
    /** Recorded importer approximations and dropped v3 parameters (R3/R6). */
    readonly importNotes: Record<string, number> = {};

    constructor(private device: Device | null, private baseUrl: string, flags: SceneBuilderFlags = SceneBuilderFlags.Default) {
        this.builder = new SceneBuilderBridge(flags);
    }

    private note(key: string): void {
        this.importNotes[key] = (this.importNotes[key] ?? 0) + 1;
    }

    private warn(msg: string): void {
        if (!this.warned.has(msg)) {
            this.warned.add(msg);
            console.warn(`[pbrt] ${msg}`);
        }
    }

    /** Parses a pbrt scene into the SceneBuilderBridge without requiring a GPU Device (used by load() and CPU tests). */
    async parseToBuilder(source: string): Promise<SceneBuilderBridge> {
        await this.run(tokenize(source));
        // Curves are aggregated while reading and emitted after all other shapes.
        this.emitCurveAggregates();
        // Apply the captured camera now that all transforms are known.
        if (this.cameraFromWorld && this.cameraParams) this.applyCamera(this.cameraFromWorld, this.cameraParams);
        return this.builder;
    }

    async load(source: string): Promise<Scene> {
        if (!this.device) throw new RuntimeError("pbrt: Device is required to resolve a Scene");
        await this.parseToBuilder(source);
        return this.builder.resolve(this.device, this.baseUrl);
    }

    /** Reads a parameter list starting at cursor `c` (a mutable {i}). */
    private readParams(tokens: Token[], c: { i: number }): Params {
        const params: Params = new Map();
        while (c.i < tokens.length && tokens[c.i]!.kind === "string" && tokens[c.i]!.text.includes(" ")) {
            const decl = tokens[c.i++]!.text.trim().split(/\s+/);
            const type = decl[0]!;
            const name = decl.slice(1).join(" ");
            const values: string[] = [];
            if (c.i < tokens.length && tokens[c.i]!.kind === "lbracket") {
                c.i++;
                while (c.i < tokens.length && tokens[c.i]!.kind !== "rbracket") values.push(tokens[c.i++]!.text);
                c.i++; // consume ']'
            } else if (c.i < tokens.length) {
                values.push(tokens[c.i++]!.text);
            }
            params.set(name, { type, values });
        }
        return params;
    }

    private nextString(tokens: Token[], c: { i: number }): string {
        const t = tokens[c.i];
        if (!t || t.kind !== "string") throw new RuntimeError(`pbrt: expected string at token ${c.i}`);
        c.i++;
        return t.text;
    }

    private nextFloats(tokens: Token[], c: { i: number }, count: number): number[] {
        const out: number[] = [];
        // Optionally wrapped in brackets.
        const bracketed = tokens[c.i]?.kind === "lbracket";
        if (bracketed) c.i++;
        while (out.length < count && c.i < tokens.length && tokens[c.i]!.kind === "word") out.push(parseFloat(tokens[c.i++]!.text));
        if (bracketed && tokens[c.i]?.kind === "rbracket") c.i++;
        return out;
    }

    private async run(tokens: Token[]): Promise<void> {
        const c = { i: 0 };
        while (c.i < tokens.length) {
            const tok = tokens[c.i++]!;
            if (tok.kind !== "word") continue; // stray value
            const d = tok.text;
            switch (d) {
                // --- Options block (mostly ignored) ---
                case "Integrator": case "Sampler": case "PixelFilter": case "Film":
                case "Accelerator": case "ColorSpace": case "Option": case "Filter":
                    if (tokens[c.i]?.kind === "string") this.nextString(tokens, c);
                    this.readParams(tokens, c);
                    break;
                case "Camera": {
                    this.cameraParams = new Map();
                    const type = this.nextString(tokens, c);
                    const params = this.readParams(tokens, c);
                    if (type !== "perspective") this.warn(`unsupported camera type '${type}'`);
                    this.cameraFromWorld = this.state.ctm.clone();
                    this.cameraParams = params;
                    break;
                }
                // --- Transforms ---
                case "Identity": this.state.ctm = float4x4.identity(); break;
                case "Transform": this.state.ctm = this.readMatrix(tokens, c); break;
                case "ConcatTransform": this.state.ctm = mulMat(this.state.ctm, this.readMatrix(tokens, c)); break;
                case "Translate": {
                    const [x, y, z] = this.nextFloats(tokens, c, 3);
                    this.state.ctm = mulMat(this.state.ctm, matrixFromTranslation(new float3(x!, y!, z!)));
                    break;
                }
                case "Scale": {
                    const [x, y, z] = this.nextFloats(tokens, c, 3);
                    this.state.ctm = mulMat(this.state.ctm, matrixFromScaling(new float3(x!, y!, z!)));
                    break;
                }
                case "Rotate": {
                    const [a, x, y, z] = this.nextFloats(tokens, c, 4);
                    this.state.ctm = mulMat(this.state.ctm, matrixFromRotationAxisAngle(radians(a!), new float3(x!, y!, z!)));
                    break;
                }
                case "LookAt": {
                    const f = this.nextFloats(tokens, c, 9);
                    this.state.ctm = mulMat(this.state.ctm, lookAtLH(new float3(f[0]!, f[1]!, f[2]!), new float3(f[3]!, f[4]!, f[5]!), new float3(f[6]!, f[7]!, f[8]!)));
                    break;
                }
                case "CoordinateSystem": case "CoordSysTransform": this.nextString(tokens, c); break;
                // --- State scoping ---
                case "WorldBegin": this.state.ctm = float4x4.identity(); break;
                case "WorldEnd": break;
                case "AttributeBegin": case "TransformBegin": case "ObjectBegin":
                    if (d === "ObjectBegin") { this.nextString(tokens, c); this.warn("ObjectBegin/instancing not supported; shapes are inlined"); }
                    this.stack.push({ ...this.state, ctm: this.state.ctm.clone() });
                    break;
                case "AttributeEnd": case "TransformEnd": case "ObjectEnd": {
                    const s = this.stack.pop();
                    if (s) this.state = s;
                    break;
                }
                case "ObjectInstance": this.nextString(tokens, c); break;
                case "ReverseOrientation": this.state.reverseOrientation = !this.state.reverseOrientation; break;
                case "Attribute": this.nextString(tokens, c); this.readParams(tokens, c); break;
                // --- Materials ---
                case "MakeNamedMaterial": {
                    const name = this.nextString(tokens, c);
                    const params = this.readParams(tokens, c);
                    this.namedMaterials.set(name, { type: P.string(params, "type", "diffuse"), name, params });
                    break;
                }
                case "Material": {
                    const type = this.nextString(tokens, c);
                    const params = this.readParams(tokens, c);
                    this.state.material = { type, name: "", params };
                    break;
                }
                case "NamedMaterial": {
                    const name = this.nextString(tokens, c);
                    const m = this.namedMaterials.get(name);
                    if (!m) this.warn(`unknown named material '${name}'`);
                    this.state.material = m ?? null;
                    break;
                }
                case "Texture": {
                    const name = this.nextString(tokens, c);
                    const kind = this.nextString(tokens, c);
                    const textureClass = this.nextString(tokens, c);
                    this.textures.set(name, { kind, textureClass, params: this.readParams(tokens, c) });
                    break;
                }
                case "MakeNamedMedium": {
                    const name = this.nextString(tokens, c);
                    const params = this.readParams(tokens, c);
                    this.defineMedium(name, params);
                    break;
                }
                case "MediumInterface": {
                    const inside = this.nextString(tokens, c);
                    const outside = tokens[c.i]?.kind === "string" ? this.nextString(tokens, c) : "";
                    if (inside && !this.namedMedia.has(inside)) {
                        throw new RuntimeError(`pbrt: MediumInterface references unknown inside medium '${inside}'`);
                    }
                    if (outside) {
                        if (!this.namedMedia.has(outside)) {
                            throw new RuntimeError(`pbrt: MediumInterface references unknown outside medium '${outside}'`);
                        }
                        throw new RuntimeError(
                            `pbrt: MediumInterface '${inside}' / '${outside}' with non-vacuum outside medium is unsupported ` +
                                "(additive GridVolumes cannot represent unbounded exterior media or medium-to-medium transitions)",
                        );
                    }
                    this.state.mediumInside = inside;
                    this.state.mediumOutside = "";
                    break;
                }
                // --- Lights ---
                case "AreaLightSource": {
                    const type = this.nextString(tokens, c);
                    const params = this.readParams(tokens, c);
                    if (type !== "diffuse") this.warn(`unsupported area light '${type}'`);
                    this.state.areaLight = params;
                    break;
                }
                case "LightSource": {
                    const type = this.nextString(tokens, c);
                    const params = this.readParams(tokens, c);
                    this.addLight(type, params);
                    break;
                }
                // --- Shapes ---
                case "Shape": {
                    const type = this.nextString(tokens, c);
                    const params = this.readParams(tokens, c);
                    await this.addShape(type, params);
                    break;
                }
                // --- Includes ---
                case "Include": case "Import": {
                    const file = this.nextString(tokens, c);
                    const text = await this.fetchText(file);
                    await this.run(tokenize(text));
                    break;
                }
                default:
                    this.warn(`ignoring unknown directive '${d}'`);
                    break;
            }
        }
    }

    private readMatrix(tokens: Token[], c: { i: number }): float4x4 {
        const v = this.nextFloats(tokens, c, 16);
        // pbrt matrices are column-major; float4x4 is row-major -> transpose on read.
        const m = float4x4.identity();
        for (let col = 0; col < 4; col++) for (let row = 0; row < 4; row++) m.set(row, col, v[col * 4 + row]!);
        return m;
    }

    private async fetchText(rel: string): Promise<string> {
        const url = await resolveAssetUrl(rel, this.baseUrl, AssetCategory.Scene);
        const res = await fetch(url);
        if (!res.ok) throw new RuntimeError(`pbrt: failed to fetch '${url}' (${res.status})`);
        return res.text();
    }

    // ---- Participating media (pbrt-v4 -> GridVolume, A362 / A355) ----

    private defineMedium(name: string, params: Params): void {
        if (!name) throw new RuntimeError("pbrt: MakeNamedMedium requires a non-empty name");
        const type = P.string(params, "type", "");
        if (type !== "homogeneous" && type !== "uniformgrid" && type !== "nanovdb") {
            throw new RuntimeError(`pbrt: unsupported medium type '${type}' for medium '${name}' (supported: homogeneous, uniformgrid, nanovdb)`);
        }

        const scale = P.float(params, "scale", 1);
        if (!Number.isFinite(scale) || scale < 0) {
            throw new RuntimeError(`pbrt: medium '${name}' scale must be finite and >= 0 (got ${scale})`);
        }
        const g = P.float(params, "g", 0);
        if (!Number.isFinite(g) || Math.abs(g) >= 1) {
            throw new RuntimeError(`pbrt: medium '${name}' anisotropy g must be in (-1, 1) (got ${g})`);
        }
        const sigmaA = P.rgb(params, "sigma_a", new float3(0.0011, 0.0024, 0.014));
        const sigmaS = P.rgb(params, "sigma_s", new float3(2.55, 3.21, 3.77));
        for (const [label, c] of [["sigma_a", sigmaA], ["sigma_s", sigmaS]] as const) {
            if (!Number.isFinite(c.x) || !Number.isFinite(c.y) || !Number.isFinite(c.z) || c.x < 0 || c.y < 0 || c.z < 0) {
                throw new RuntimeError(`pbrt: medium '${name}' ${label} must be finite and >= 0`);
            }
        }
        const sigmaT = new float3(scale * (sigmaA.x + sigmaS.x), scale * (sigmaA.y + sigmaS.y), scale * (sigmaA.z + sigmaS.z));
        if (!isAchromatic(sigmaT)) {
            throw new RuntimeError(
                `pbrt: medium '${name}' has chromatic extinction sigma_t=[${sigmaT.x}, ${sigmaT.y}, ${sigmaT.z}] ` +
                    "which is unsupported by scalar-extinction GridVolume (sigma_a + sigma_s must be achromatic)",
            );
        }
        const densityScale = sigmaT.x;
        const albedo = new float3(
            sigmaT.x > 1e-12 ? Math.min(1, Math.max(0, (scale * sigmaS.x) / sigmaT.x)) : 0,
            sigmaT.y > 1e-12 ? Math.min(1, Math.max(0, (scale * sigmaS.y) / sigmaT.y)) : 0,
            sigmaT.z > 1e-12 ? Math.min(1, Math.max(0, (scale * sigmaS.z) / sigmaT.z)) : 0,
        );
        const leScale = P.float(params, "Lescale", 1);
        if (!Number.isFinite(leScale) || leScale < 0) {
            throw new RuntimeError(`pbrt: medium '${name}' Lescale must be finite and >= 0 (got ${leScale})`);
        }
        const le = P.rgb(params, "Le", new float3(0, 0, 0));
        if (!Number.isFinite(le.x) || !Number.isFinite(le.y) || !Number.isFinite(le.z) || le.x < 0 || le.y < 0 || le.z < 0) {
            throw new RuntimeError(`pbrt: medium '${name}' Le must be finite and >= 0`);
        }
        if (leScale > 0 && !isAchromatic(le)) {
            throw new RuntimeError(
                `pbrt: medium '${name}' has chromatic emission Le=[${le.x}, ${le.y}, ${le.z}] ` +
                    "which is unsupported by scalar-emission GridVolume",
            );
        }
        const emissionScale = leScale * le.x;

        if (type === "uniformgrid") {
            const nx = P.ints(params, "nx")[0] ?? 0;
            const ny = P.ints(params, "ny")[0] ?? 0;
            const nz = P.ints(params, "nz")[0] ?? 0;
            if (!Number.isInteger(nx) || !Number.isInteger(ny) || !Number.isInteger(nz) || nx < 1 || ny < 1 || nz < 1) {
                throw new RuntimeError(`pbrt: uniformgrid medium '${name}' requires positive integer nx, ny, nz (got ${nx}x${ny}x${nz})`);
            }
            const rawDensity = P.floats(params, "density");
            if (rawDensity.length !== nx * ny * nz) {
                throw new RuntimeError(`pbrt: uniformgrid medium '${name}' expects ${nx * ny * nz} density values, got ${rawDensity.length}`);
            }
            const gridDensity = new Float32Array(rawDensity.length);
            for (let i = 0; i < rawDensity.length; i++) {
                const v = rawDensity[i]!;
                if (!Number.isFinite(v) || v < 0) {
                    throw new RuntimeError(`pbrt: uniformgrid medium '${name}' density[${i}] must be finite and >= 0 (got ${v})`);
                }
                gridDensity[i] = v;
            }
            const p0Arr = P.floats(params, "p0");
            const p1Arr = P.floats(params, "p1");
            const p0: [number, number, number] = p0Arr.length >= 3 ? [p0Arr[0]!, p0Arr[1]!, p0Arr[2]!] : [0, 0, 0];
            const p1: [number, number, number] = p1Arr.length >= 3 ? [p1Arr[0]!, p1Arr[1]!, p1Arr[2]!] : [1, 1, 1];
            if (!(p1[0] > p0[0] && p1[1] > p0[1] && p1[2] > p0[2])) {
                throw new RuntimeError(`pbrt: uniformgrid medium '${name}' requires p1 > p0 on all axes`);
            }
            this.namedMedia.set(name, {
                name, type, densityScale, albedo, anisotropy: g, emissionScale, ctm: this.state.ctm.clone(),
                gridDims: [nx, ny, nz], gridDensity, p0, p1,
            });
            return;
        }

        if (type === "nanovdb") {
            const filename = P.string(params, "filename", "");
            if (!filename) throw new RuntimeError(`pbrt: nanovdb medium '${name}' requires a non-empty filename`);
            this.namedMedia.set(name, {
                name, type, densityScale, albedo, anisotropy: g, emissionScale, ctm: this.state.ctm.clone(), filename,
            });
            return;
        }

        this.namedMedia.set(name, {
            name, type, densityScale, albedo, anisotropy: g, emissionScale, ctm: this.state.ctm.clone(),
        });
    }

    private emitMediumForBounds(med: PbrtNamedMedium, minP: [number, number, number], maxP: [number, number, number]): void {
        if (med.type === "uniformgrid" || med.type === "nanovdb") {
            const prev = this.emittedGridBounds.get(med.name);
            if (prev) {
                const tol = 1e-4 * Math.max(
                    1,
                    prev.max[0] - prev.min[0], prev.max[1] - prev.min[1], prev.max[2] - prev.min[2],
                    maxP[0] - minP[0], maxP[1] - minP[1], maxP[2] - minP[2],
                );
                for (let a = 0; a < 3; a++) {
                    if (Math.abs(minP[a]! - prev.min[a]!) > tol || Math.abs(maxP[a]! - prev.max[a]!) > tol) {
                        throw new RuntimeError(
                            `pbrt: ${med.type} medium '${med.name}' cannot be bound to multiple distinct bounding boxes ` +
                                `([${prev.min.join(",")}]..[${prev.max.join(",")}] vs [${minP.join(",")}]..[${maxP.join(",")}])`,
                        );
                    }
                }
                return;
            }
            const vol = new GridVolumeBridge(med.name);
            vol.densityScale = med.densityScale;
            vol.albedo = { x: med.albedo.x, y: med.albedo.y, z: med.albedo.z };
            vol.anisotropy = med.anisotropy;
            vol.emissionScale = med.emissionScale;
            if (med.type === "uniformgrid") {
                const [nx, ny, nz] = med.gridDims!;
                const d = med.gridDensity!;
                const p0 = med.p0!;
                const p1 = med.p1!;
                const kHalo = 1;
                const localToBox = mulMat(
                    matrixFromTranslation(new float3(p0[0], p0[1], p0[2])),
                    matrixFromScaling(new float3((p1[0] - p0[0]) / nx, (p1[1] - p0[1]) / ny, (p1[2] - p0[2]) / nz)),
                );
                const gridToWorld = mulMat(med.ctm, localToBox);
                // Verify effective support (including 1-voxel halo) is provably contained in the closed boundary box.
                const effMin: [number, number, number] = [Infinity, Infinity, Infinity];
                const effMax: [number, number, number] = [-Infinity, -Infinity, -Infinity];
                for (const ix of [-kHalo, nx + kHalo]) {
                    for (const iy of [-kHalo, ny + kHalo]) {
                        for (const iz of [-kHalo, nz + kHalo]) {
                            const wp = transformPoint(gridToWorld, new float3(ix, iy, iz));
                            effMin[0] = Math.min(effMin[0], wp.x); effMax[0] = Math.max(effMax[0], wp.x);
                            effMin[1] = Math.min(effMin[1], wp.y); effMax[1] = Math.max(effMax[1], wp.y);
                            effMin[2] = Math.min(effMin[2], wp.z); effMax[2] = Math.max(effMax[2], wp.z);
                        }
                    }
                }
                const boundTol = 1e-4 * Math.max(1, maxP[0] - minP[0], maxP[1] - minP[1], maxP[2] - minP[2]);
                for (let a = 0; a < 3; a++) {
                    if (effMin[a]! < minP[a]! - boundTol || effMax[a]! > maxP[a]! + boundTol) {
                        throw new RuntimeError(
                            `pbrt: uniformgrid medium '${med.name}' effective support (including 1-voxel halo) ` +
                                `[${effMin.join(",")}]..[${effMax.join(",")}] extends outside bounding box ` +
                                `[${minP.join(",")}]..[${maxP.join(",")}]`,
                        );
                    }
                }
                // 1-voxel zero halo keeps stochastic trilinear boundary ramps inside grid bounds for exact optical depth.
                const grid = buildPbrtFloatGrid([nx, ny, nz], (i, j, k) => d[i + nx * (j + ny * k)]!, 0, kHalo);
                vol.densityGrid = { _proceduralGrid: grid };
                if (med.emissionScale > 0) vol.emissionGrid = { _proceduralGrid: grid };
                vol.enclosingBounds = { min: [...minP], max: [...maxP] };
                const nodeID = this.builder.addNode(`medium:${med.name}`, gridToWorld);
                this.builder.addGridVolume(vol, nodeID);
            } else {
                vol.loadGrid("density", med.filename!, "density");
                vol.enclosingBounds = { min: [...minP], max: [...maxP] };
                const nodeID = this.builder.addNode(`medium:${med.name}`, med.ctm.clone());
                this.builder.addGridVolume(vol, nodeID);
            }
            this.emittedGridBounds.set(med.name, { min: [...minP], max: [...maxP] });
            return;
        }

        // Homogeneous medium bounded by the enclosing shape's world AABB.
        if (!Number.isFinite(minP[0])) return;
        const sx = maxP[0] - minP[0];
        const sy = maxP[1] - minP[1];
        const sz = maxP[2] - minP[2];
        if (!(sx > 1e-6 && sy > 1e-6 && sz > 1e-6)) return;
        const vol = new GridVolumeBridge(med.name);
        vol.densityScale = med.densityScale;
        vol.albedo = { x: med.albedo.x, y: med.albedo.y, z: med.albedo.z };
        vol.anisotropy = med.anisotropy;
        vol.emissionScale = med.emissionScale;
        // Background = 1 keeps stochastic trilinear lookups exact right up to the AABB boundary (PathTracer clips to vol.getBounds()).
        const unitGrid = buildPbrtFloatGrid([2, 2, 2], () => 1, 1);
        vol.densityGrid = { _proceduralGrid: unitGrid };
        if (med.emissionScale > 0) vol.emissionGrid = { _proceduralGrid: unitGrid };
        const boxTransform = mulMat(
            matrixFromTranslation(new float3(minP[0], minP[1], minP[2])),
            matrixFromScaling(new float3(sx / 2, sy / 2, sz / 2)),
        );
        const nodeID = this.builder.addNode(`medium:${med.name}`, boxTransform);
        this.builder.addGridVolume(vol, nodeID);
    }

    // ---- Camera ----

    private applyCamera(cameraFromWorld: float4x4, params: Params): void {
        const fov = P.float(params, "fov", 90);
        const node = mulMat(inverse(cameraFromWorld), kInvertZ); // worldFromCamera * invertZ
        const cam = new CameraBridge();
        cam.position = transformPoint(node, new float3(0, 0, 0));
        cam.target = transformPoint(node, new float3(0, 0, -1)); // Falcor looks down -z
        cam.up = normalize3(transformVector(node, new float3(0, 1, 0)));
        cam.focalLength = fovYToFocalLength(radians(fov), 24);
        this.builder.addCamera(cam);
    }

    // ---- Lights ----

    private addLight(type: string, params: Params): void {
        if (type === "distant") {
            // Native defaults L to the D65 illuminant (unit luminance).
            const L = P.rgb(params, "L", namedSpectrumRGB("stdillum-D65"));
            const scale = P.float(params, "scale", 1);
            const from = P.has(params, "from") ? P.rgb(params, "from", new float3(0, 0, 0)) : new float3(0, 0, 0);
            const to = P.has(params, "to") ? P.rgb(params, "to", new float3(0, 0, 1)) : new float3(0, 0, 1);
            const dir = normalize3(transformVector(this.state.ctm, sub3(to, from)));
            const light = new LightBridge(LightType.Directional, "DirectionalLight");
            light.intensity = new float3(L.x * scale, L.y * scale, L.z * scale);
            light.direction = dir;
            this.builder.addLight(light);
        } else if (type === "point") {
            // pbrt-v4 PointLight::Create (Apache-2.0): sc = scale / SpectrumToPhotometric(I); if (power > 0) sc *= power / (4*pi).
            const from = P.rgb(params, "from", new float3(0, 0, 0));
            const scale = P.float(params, "scale", 1);
            if (!Number.isFinite(scale) || scale < 0) throw new RuntimeError(`pbrt: point light scale must be finite and >= 0 (got ${scale})`);
            const I = this.resolveLightSpectrum(params, "I", new float3(1, 1, 1));
            let sc = scale;
            if (P.has(params, "power")) {
                const power = P.float(params, "power", 0);
                if (!Number.isFinite(power) || power < 0) throw new RuntimeError(`pbrt: point light power must be finite and >= 0 (got ${power})`);
                if (power > 0) sc *= power / (4 * Math.PI);
            }
            const light = new LightBridge(LightType.Point, "PointLight");
            light.position = transformPoint(this.state.ctm, from);
            light.intensity = new float3(I.x * sc, I.y * sc, I.z * sc);
            light.openingAngle = Math.PI;
            this.builder.addLight(light);
        } else if (type === "spot") {
            // pbrt-v4 SpotLight::Create (Apache-2.0): k_e = 2*pi * ((1 - cos(cone-delta)) + 0.5*(cos(cone-delta) - cos(cone))), sc *= power / k_e.
            const from = P.rgb(params, "from", new float3(0, 0, 0));
            const to = P.rgb(params, "to", new float3(0, 0, 1));
            const delta = sub3(to, from);
            if (Math.hypot(delta.x, delta.y, delta.z) <= 1e-8) {
                throw new RuntimeError("pbrt: spot light 'from' and 'to' must be distinct points");
            }
            const scale = P.float(params, "scale", 1);
            const coneAngle = P.float(params, "coneangle", 30);
            const coneDelta = P.float(params, "conedeltaangle", 5);
            if (!Number.isFinite(scale) || scale < 0) throw new RuntimeError(`pbrt: spot light scale must be finite and >= 0 (got ${scale})`);
            if (!Number.isFinite(coneAngle) || coneAngle <= 0 || coneAngle > 180) {
                throw new RuntimeError(`pbrt: spot light coneangle must be in (0, 180] (got ${coneAngle})`);
            }
            if (!Number.isFinite(coneDelta) || coneDelta < 0 || coneDelta > coneAngle) {
                throw new RuntimeError(`pbrt: spot light conedeltaangle must be in [0, coneangle] (got ${coneDelta})`);
            }
            const I = this.resolveLightSpectrum(params, "I", new float3(1, 1, 1));
            let sc = scale;
            if (P.has(params, "power")) {
                const power = P.float(params, "power", 0);
                if (!Number.isFinite(power) || power < 0) throw new RuntimeError(`pbrt: spot light power must be finite and >= 0 (got ${power})`);
                if (power > 0) {
                    const cosTotal = Math.cos(radians(coneAngle));
                    const cosFalloff = Math.cos(radians(coneAngle - coneDelta));
                    const ke = 2 * Math.PI * (1 - cosFalloff + 0.5 * (cosFalloff - cosTotal));
                    if (ke > 0) sc *= power / ke;
                }
            }
            // Documented approximation (B3b): Falcor LightHelpers uses angle-space smoothstep vs pbrt-v4 cosine-space smoothstep.
            this.warn("spot light uses Falcor angle-space smoothstep rather than pbrt-v4 cosine-space smoothstep");
            this.note("pbrtSpotCosFalloffApprox");
            const light = new LightBridge(LightType.Point, "SpotLight");
            light.position = transformPoint(this.state.ctm, from);
            light.direction = normalize3(transformVector(this.state.ctm, delta));
            light.intensity = new float3(I.x * sc, I.y * sc, I.z * sc);
            light.openingAngle = radians(coneAngle);
            light.penumbraAngle = radians(coneDelta);
            this.builder.addLight(light);
        } else if (type === "infinite") {
            const filename = P.string(params, "filename", "");
            const scale = P.float(params, "scale", 1);
            const hasL = P.has(params, "L");
            if (hasL && filename) throw new RuntimeError("pbrt: can't specify both emission 'L' and 'filename' for infinite light");
            if (hasL) {
                // Falcor has no constant environment emitter: native builds a
                // one-pixel env map (and leaves `scale` unapplied there).
                const L = P.rgb(params, "L", new float3(1, 1, 1));
                this.builder.envMap = { path: "", intensity: 1, constantColor: [L.x, L.y, L.z] };
            } else if (filename) {
                // pbrt-v4 stores env maps equal-area octahedral; native converts
                // them to lat-long and orients them by the light's transform.
                const rotation = extractEulerAngleXYZ(this.state.ctm);
                const degrees = (r: number) => (r * 180) / Math.PI;
                this.builder.envMap = {
                    path: filename,
                    intensity: scale,
                    equalAreaOctahedral: true,
                    rotation: { x: degrees(rotation.x), y: degrees(rotation.y), z: degrees(rotation.z) },
                };
            }
        } else {
            this.warn(`unsupported light type '${type}'`);
        }
    }

    // ---- Shapes ----

    private async addShape(type: string, params: Params): Promise<void> {
        let mesh: TriangleMeshDesc | null = null;
        switch (type) {
            case "trianglemesh": {
                const P3 = P.floats(params, "P");
                let indices = P.ints(params, "indices");
                const positions: float3[] = [];
                for (let i = 0; i + 2 < P3.length; i += 3) positions.push(new float3(P3[i]!, P3[i + 1]!, P3[i + 2]!));
                if (indices.length === 0 && positions.length === 3) indices = [0, 1, 2];
                while (indices.length % 3 !== 0) indices.pop();
                if (positions.length === 0 || indices.length === 0) { this.warn("trianglemesh missing P or indices"); return; }
                const nFlat = P.floats(params, "N");
                const normals: float3[] = [];
                if (nFlat.length === positions.length * 3) for (let i = 0; i < nFlat.length; i += 3) normals.push(new float3(nFlat[i]!, nFlat[i + 1]!, nFlat[i + 2]!));
                const uvFlat = P.floats(params, "uv");
                const uvs: float2[] = [];
                if (uvFlat.length === positions.length * 2) for (let i = 0; i < uvFlat.length; i += 2) uvs.push(new float2(uvFlat[i]!, uvFlat[i + 1]!));
                mesh = assembleMesh(positions, indices, normals, uvs);
                break;
            }
            case "plymesh": {
                const file = P.string(params, "filename", "");
                if (!file) { this.warn("plymesh missing filename"); return; }
                const url = await resolveAssetUrl(file, this.baseUrl);
                const res = await fetch(url);
                if (!res.ok) { this.warn(`plymesh fetch failed '${url}' (${res.status})`); return; }
                mesh = parsePly(await res.arrayBuffer());
                break;
            }
            case "sphere": {
                mesh = TriangleMesh.createSphere(P.float(params, "radius", 1));
                break;
            }
            case "disk": {
                // pbrt disk lies in the XY plane at z=height (Falcor uses XZ + kYtoZ).
                mesh = this.makeDisk(P.float(params, "radius", 1), P.float(params, "height", 0));
                break;
            }
            case "cylinder": {
                mesh = this.makeCylinder(
                    P.float(params, "radius", 1),
                    P.float(params, "zmin", -1),
                    P.float(params, "zmax", 1),
                    P.float(params, "phimax", 360),
                );
                break;
            }
            case "cone": {
                mesh = this.makeCone(
                    P.float(params, "radius", 1),
                    P.float(params, "height", 1),
                    P.float(params, "phimax", 360),
                );
                break;
            }
            case "bilinearmesh": {
                mesh = this.makeBilinearMesh(params);
                break;
            }
            case "curve":
                this.addCurve(params);
                return;
            default:
                this.warn(`unsupported shape '${type}'`);
                return;
        }
        if (!mesh) return;

        if (this.state.mediumInside) {
            const med = this.namedMedia.get(this.state.mediumInside);
            if (med) {
                const box = extractWorldBoxBounds(mesh, this.state.ctm);
                if (!box) {
                    throw new RuntimeError(
                        `pbrt: medium '${med.name}' on non-box shape '${type}' is unsupported ` +
                            "(GridVolume clips to a world axis-aligned box and cannot represent arbitrary boundary shapes without attenuating corner-miss rays)",
                    );
                }
                this.emitMediumForBounds(med, box.min, box.max);
            }
        }

        // Pure medium boundary (`Material "interface"` or `"none"` with no area light): do not emit an opaque surface mesh.
        const isMediumBoundaryOnly =
            !this.state.areaLight &&
            this.state.material !== null &&
            (this.state.material.type === "interface" || this.state.material.type === "none");
        if (isMediumBoundaryOnly) return;

        const materialDef = this.state.material ?? { type: "diffuse", name: "", params: new Map() };
        let mb: MaterialBridge;
        if (this.state.areaLight) {
            mb = this.translateMaterial(materialDef, true);
            const L = P.rgb(this.state.areaLight, "L", new float3(1, 1, 1));
            mb.emissiveColor = L;
            // Native reads `scale` for diffuse area lights but never applies it.
            mb.emissiveFactor = 1;
        } else {
            const cached = this.matCache.get(materialDef);
            if (cached) mb = cached;
            else { mb = this.translateMaterial(materialDef); this.matCache.set(materialDef, mb); }
        }

        const meshID = this.builder.addTriangleMesh(mesh, mb);
        const nodeID = this.builder.addNode(type, this.state.ctm.clone());
        this.builder.addMeshInstance(nodeID, meshID);
    }

    /** The material a plain (non-emissive) shape gets, shared per definition. */
    private shapeMaterial(): MaterialBridge {
        const materialDef = this.state.material ?? { type: "diffuse", name: "", params: new Map() };
        const cached = this.matCache.get(materialDef);
        if (cached) return cached;
        const mb = this.translateMaterial(materialDef);
        this.matCache.set(materialDef, mb);
        return mb;
    }

    /**
     * Mirrors the `curve` shape: strands collect into one aggregate per
     * (transform, material), emitted once the whole scene is read.
     */
    private addCurve(params: Params): void {
        for (const unsupported of ["degree", "N"]) if (P.has(params, unsupported)) this.warn(`Parameter '${unsupported}' is currently not supported and ignored.`);
        const splitDepth = P.ints(params, "splitdepth")[0] ?? 1;
        const width = P.float(params, "width", 1);
        const width0 = P.has(params, "width0") ? P.float(params, "width0", width) : width;
        const width1 = P.has(params, "width1") ? P.float(params, "width1", width) : width;
        const basis = P.string(params, "basis", "bezier");
        if (basis !== "bspline") this.warn(`Basis '${basis}' is not supported. Using 'bspline' basis instead.`);
        const curveType = P.string(params, "type", "flat");
        if (curveType !== "cylinder") this.warn(`Curve type '${curveType}' is not supported. Using 'cylinder' type instead.`);
        const points = P.floats(params, "P");
        const pointCount = Math.floor(points.length / 3);
        if (pointCount < 2) {
            this.warn("curve needs at least two control points");
            return;
        }

        const material = this.shapeMaterial();
        const transform = this.state.ctm.clone();
        const key = `${Array.from(transform.data).join(",")}`;
        let aggregate = this.curveAggregates.find((a) => a.key === key && a.material === material);
        if (!aggregate) {
            aggregate = { key, transform, material, splitDepth, strands: [], points: [], widths: [] };
            this.curveAggregates.push(aggregate);
        }
        aggregate.strands.push(pointCount);
        for (let i = 0; i < pointCount; i++) {
            aggregate.points.push(points[i * 3]!, points[i * 3 + 1]!, points[i * 3 + 2]!);
            // Native interpolates the width over i / pointCount (not / (count - 1)).
            const t = i / pointCount;
            aggregate.widths.push(width0 + (width1 - width0) * t);
        }
    }

    /** Mirrors createCurveGeometry for every aggregate: swept spheres, or poly tubes under the flag. */
    private emitCurveAggregates(): void {
        const polytube = (this.builder.getFlags() & SceneBuilderFlags.TessellateCurvesIntoPolyTubes) !== 0;
        for (const aggregate of this.curveAggregates) {
            const nodeID = this.builder.addNode("curves", aggregate.transform);
            const subdiv = 1 << aggregate.splitDepth;
            if (polytube) {
                const tube = convertToPolytube(aggregate.strands.length, aggregate.strands, aggregate.points, aggregate.widths, null, subdiv, 1, 1, 1, 4);
                const vertices: StaticVertex[] = [];
                for (let v = 0; v < tube.radii.length; v++) {
                    vertices.push({
                        position: new float3(tube.vertices[v * 3]!, tube.vertices[v * 3 + 1]!, tube.vertices[v * 3 + 2]!),
                        normal: new float3(tube.normals[v * 3]!, tube.normals[v * 3 + 1]!, tube.normals[v * 3 + 2]!),
                        tangent: new float4(tube.tangents[v * 4]!, tube.tangents[v * 4 + 1]!, tube.tangents[v * 4 + 2]!, tube.tangents[v * 4 + 3]!),
                        texCrd: new float2(0, 0),
                        curveRadius: tube.radii[v]!,
                    });
                }
                const meshID = this.builder.addTriangleMesh({ vertices, indices: tube.faceVertexIndices }, aggregate.material);
                this.builder.addMeshInstance(nodeID, meshID);
            } else {
                const r = convertToLinearSweptSphere(aggregate.strands.length, aggregate.strands, aggregate.points, aggregate.widths, null, 1, subdiv, 1, 1, 1, float4x4.identity());
                const positionsRadii = new Float32Array(r.points.length * 4);
                r.points.forEach((pnt, i) => positionsRadii.set([pnt.x, pnt.y, pnt.z, r.radius[i]!], i * 4));
                this.builder.addCurveInstance(nodeID, { positionsRadii, indices: r.indices }, aggregate.material);
            }
        }
        this.curveAggregates = [];
    }

    private makeDisk(radius: number, height: number): TriangleMeshDesc {
        const segs = 64;
        const positions: float3[] = [new float3(0, 0, height)];
        for (let i = 0; i < segs; i++) {
            const a = (i / segs) * 2 * Math.PI;
            positions.push(new float3(radius * Math.cos(a), radius * Math.sin(a), height));
        }
        const indices: number[] = [];
        for (let i = 1; i <= segs; i++) indices.push(0, i, (i % segs) + 1);
        return assembleMesh(positions, indices, [], []);
    }

    /** pbrt-v4 §6.2 cylinder along Z from zmin to zmax, swept over [0, phimax] degrees. */
    private makeCylinder(radius: number, zmin: number, zmax: number, phimaxDeg: number): TriangleMeshDesc {
        if (!Number.isFinite(radius) || radius <= 0) throw new RuntimeError(`pbrt: cylinder radius must be > 0 (got ${radius})`);
        if (!Number.isFinite(zmin) || !Number.isFinite(zmax) || zmax <= zmin) {
            throw new RuntimeError(`pbrt: cylinder requires zmax > zmin (got [${zmin}, ${zmax}])`);
        }
        if (!Number.isFinite(phimaxDeg) || phimaxDeg <= 0 || phimaxDeg > 360) {
            throw new RuntimeError(`pbrt: cylinder phimax must be in (0, 360] (got ${phimaxDeg})`);
        }
        const segs = 64;
        const phiMax = radians(phimaxDeg);
        const positions: float3[] = [];
        const normals: float3[] = [];
        const uvs: float2[] = [];
        const indices: number[] = [];
        for (let i = 0; i <= segs; i++) {
            const u = i / segs;
            const phi = u * phiMax;
            const c = Math.cos(phi);
            const s = Math.sin(phi);
            positions.push(new float3(radius * c, radius * s, zmin), new float3(radius * c, radius * s, zmax));
            normals.push(new float3(c, s, 0), new float3(c, s, 0));
            uvs.push(new float2(u, 0), new float2(u, 1));
        }
        for (let i = 0; i < segs; i++) {
            const b = i * 2;
            indices.push(b, b + 2, b + 3, b, b + 3, b + 1);
        }
        return assembleMesh(positions, indices, normals, uvs);
    }

    /** pbrt-v4 §6.3 cone with base at z=0 and apex at z=height, swept over [0, phimax] degrees. */
    private makeCone(radius: number, height: number, phimaxDeg: number): TriangleMeshDesc {
        if (!Number.isFinite(radius) || radius <= 0) throw new RuntimeError(`pbrt: cone radius must be > 0 (got ${radius})`);
        if (!Number.isFinite(height) || height <= 0) throw new RuntimeError(`pbrt: cone height must be > 0 (got ${height})`);
        if (!Number.isFinite(phimaxDeg) || phimaxDeg <= 0 || phimaxDeg > 360) {
            throw new RuntimeError(`pbrt: cone phimax must be in (0, 360] (got ${phimaxDeg})`);
        }
        const segs = 64;
        const phiMax = radians(phimaxDeg);
        const slopeLen = Math.hypot(radius, height);
        const nz = radius / slopeLen;
        const nr = height / slopeLen;
        const positions: float3[] = [];
        const normals: float3[] = [];
        const uvs: float2[] = [];
        const indices: number[] = [];
        for (let i = 0; i <= segs; i++) {
            const u = i / segs;
            const phi = u * phiMax;
            const c = Math.cos(phi);
            const s = Math.sin(phi);
            const n = new float3(nr * c, nr * s, nz);
            positions.push(new float3(radius * c, radius * s, 0), new float3(0, 0, height));
            normals.push(n, n);
            uvs.push(new float2(u, 0), new float2(u, 1));
        }
        for (let i = 0; i < segs; i++) {
            const b = i * 2;
            indices.push(b, b + 2, b + 1);
        }
        return assembleMesh(positions, indices, normals, uvs);
    }

    /**
     * Resolves a light spectrum parameter per pbrt-v4 (Apache-2.0): non-RGB spectra (blackbody, named, sampled)
     * are normalized to unit Rec.709 luminance (SpectrumToPhotometric), while RGB spectra are kept as-is (B2).
     */
    private resolveLightSpectrum(params: Params, name: string, def: float3): float3 {
        const param = params.get(name);
        const rgb = P.rgb(params, name, def);
        if (!param || param.type === "rgb" || param.type === "color") return rgb;
        const lum = 0.2126 * rgb.x + 0.7152 * rgb.y + 0.0722 * rgb.z;
        return lum > 1e-12 ? new float3(rgb.x / lum, rgb.y / lum, rgb.z / lum) : rgb;
    }

    /**
     * pbrt-v4 §6.4 `bilinearmesh`: arbitrary number of 4-vertex patches (`P`, `indices` multiple of 4, optional `N`/`uv`).
     * Each quad (i0, i1, i2, i3) = (p00, p10, p01, p11) splits into 2 triangles (planar approximation for non-planar patches).
     */
    private makeBilinearMesh(params: Params): TriangleMeshDesc {
        const P3 = P.floats(params, "P");
        if (P3.length < 12 || P3.length % 3 !== 0) {
            throw new RuntimeError(`pbrt: bilinearmesh requires at least 4 vertices (multiple of 3 floats), got ${P3.length}`);
        }
        const vertCount = P3.length / 3;
        const positions: float3[] = [];
        for (let i = 0; i < P3.length; i += 3) positions.push(new float3(P3[i]!, P3[i + 1]!, P3[i + 2]!));
        let quadIndices = P.ints(params, "indices");
        if (quadIndices.length === 0) {
            if (vertCount !== 4) throw new RuntimeError(`pbrt: bilinearmesh with ${vertCount} vertices requires 'indices'`);
            quadIndices = [0, 1, 2, 3];
        }
        if (quadIndices.length % 4 !== 0) {
            throw new RuntimeError(`pbrt: bilinearmesh 'indices' length must be a multiple of 4 (got ${quadIndices.length})`);
        }
        const triIndices: number[] = [];
        for (let q = 0; q < quadIndices.length; q += 4) {
            const i0 = quadIndices[q]!, i1 = quadIndices[q + 1]!, i2 = quadIndices[q + 2]!, i3 = quadIndices[q + 3]!;
            for (const idx of [i0, i1, i2, i3]) {
                if (!Number.isInteger(idx) || idx < 0 || idx >= vertCount) {
                    throw new RuntimeError(`pbrt: bilinearmesh index ${idx} out of range [0, ${vertCount - 1}]`);
                }
            }
            // p00=i0, p10=i1, p01=i2, p11=i3 -> triangles (i0, i1, i3) and (i0, i3, i2)
            triIndices.push(i0, i1, i3, i0, i3, i2);
        }
        const nFlat = P.floats(params, "N");
        const normals: float3[] = [];
        if (nFlat.length === vertCount * 3) {
            for (let i = 0; i < nFlat.length; i += 3) normals.push(new float3(nFlat[i]!, nFlat[i + 1]!, nFlat[i + 2]!));
        }
        const uvFlat = P.floats(params, "uv");
        const uvs: float2[] = [];
        if (uvFlat.length === vertCount * 2) {
            for (let i = 0; i < uvFlat.length; i += 2) uvs.push(new float2(uvFlat[i]!, uvFlat[i + 1]!));
        } else if (vertCount === 4) {
            uvs.push(new float2(0, 0), new float2(1, 0), new float2(0, 1), new float2(1, 1));
        }
        return assembleMesh(positions, triIndices, normals, uvs);
    }

    /**
     * Mirrors getSpectrumTexture: a material parameter may name a `Texture`
     * instead of holding a constant. Image textures are bound to the material
     * slot; the constant ones fold into a value (native does the same).
     *
     * @returns The constant to use, plus the image file when one should be bound.
     */
    private resolveTextureParam(p: Params, name: string, def: float3): { value: float3; filename?: string } {
        const v = p.get(name);
        if (!v || v.type !== "texture" || !v.values.length) return { value: P.rgb(p, name, def) };

        const seen = new Set<string>();
        let scale = new float3(1, 1, 1);
        let texture = this.textures.get(v.values[0]!);
        // `scale` textures wrap another texture with a multiplier; follow the chain.
        while (texture && texture.textureClass === "scale") {
            const factor = P.rgb(texture.params, "scale", new float3(1, 1, 1));
            scale = new float3(scale.x * factor.x, scale.y * factor.y, scale.z * factor.z);
            const inner = texture.params.get("tex");
            if (!inner || inner.type !== "texture" || !inner.values.length) {
                const constant = P.rgb(texture.params, "tex", def);
                return { value: new float3(constant.x * scale.x, constant.y * scale.y, constant.z * scale.z) };
            }
            if (seen.has(inner.values[0]!)) break; // guard against cycles
            seen.add(inner.values[0]!);
            texture = this.textures.get(inner.values[0]!);
        }
        if (!texture) {
            this.warn(`cannot find texture named '${v.values[0]}' for parameter '${name}'`);
            return { value: def };
        }
        if (texture.textureClass === "constant") {
            const constant = P.rgb(texture.params, "value", new float3(1, 1, 1));
            return { value: new float3(constant.x * scale.x, constant.y * scale.y, constant.z * scale.z) };
        }
        if (texture.textureClass === "imagemap") {
            const filename = P.string(texture.params, "filename", "");
            if (!filename) {
                this.warn(`imagemap texture '${v.values[0]}' has no filename`);
                return { value: def };
            }
            // The image modulates the constant; pbrt's own scale parameter folds in too.
            const imageScale = P.float(texture.params, "scale", 1);
            return { value: new float3(scale.x * imageScale, scale.y * imageScale, scale.z * imageScale), filename };
        }
        if (texture.textureClass === "mix") {
            const amountParam = texture.params.get("amount");
            if (amountParam?.type === "texture") {
                throw new RuntimeError(`pbrt: mix texture '${v.values[0]}' with textured 'amount' is not supported`);
            }
            const amount = P.float(texture.params, "amount", 0.5);
            if (!Number.isFinite(amount) || amount < 0 || amount > 1) {
                throw new RuntimeError(`pbrt: mix texture '${v.values[0]}' amount must be in [0, 1] (got ${amount})`);
            }
            const r1 = this.resolveTextureParam(texture.params, "tex1", new float3(0, 0, 0));
            const r2 = this.resolveTextureParam(texture.params, "tex2", new float3(1, 1, 1));
            if (amount === 0) return { value: new float3(r1.value.x * scale.x, r1.value.y * scale.y, r1.value.z * scale.z), ...(r1.filename && { filename: r1.filename }) };
            if (amount === 1) return { value: new float3(r2.value.x * scale.x, r2.value.y * scale.y, r2.value.z * scale.z), ...(r2.filename && { filename: r2.filename }) };
            if (r1.filename || r2.filename) {
                throw new RuntimeError(`pbrt: mix texture '${v.values[0]}' cannot blend image texture operand with intermediate amount ${amount}`);
            }
            const blended = new float3(
                (r1.value.x * (1 - amount) + r2.value.x * amount) * scale.x,
                (r1.value.y * (1 - amount) + r2.value.y * amount) * scale.y,
                (r1.value.z * (1 - amount) + r2.value.z * amount) * scale.z,
            );
            return { value: blended };
        }
        if (texture.textureClass === "bilerp") {
            const v00 = P.rgb(texture.params, "v00", new float3(0, 0, 0));
            const v01 = P.rgb(texture.params, "v01", new float3(1, 1, 1));
            const v10 = P.rgb(texture.params, "v10", new float3(0, 0, 0));
            const v11 = P.rgb(texture.params, "v11", new float3(1, 1, 1));
            this.warn(`pbrt bilerp texture '${v.values[0]}' folded to mean constant color`);
            return {
                value: new float3(
                    (v00.x + v01.x + v10.x + v11.x) * 0.25 * scale.x,
                    (v00.y + v01.y + v10.y + v11.y) * 0.25 * scale.y,
                    (v00.z + v01.z + v10.z + v11.z) * 0.25 * scale.z,
                ),
            };
        }
        // checkerboard/noise textures have no Falcor equivalent (native warns too).
        this.warn(`pbrt texture class '${texture.textureClass}' is not supported (parameter '${name}')`);
        return { value: def };
    }

    /** Warns and records `importNotes.pbrtV3DroppedParams` for any non-default dropped v3 compatibility parameter (B7). */
    private warnDroppedV3Params(aliasName: string, p: Params, supported: ReadonlySet<string>): void {
        for (const [key] of p.entries()) {
            if (key === "type" || key === "normalmap" || supported.has(key)) continue;
            this.warn(`pbrt-v3 material '${aliasName}' parameter '${key}' is not supported and dropped (v3 upgrade compatibility)`);
            this.note("pbrtV3DroppedParams");
        }
    }

    private translateMaterial(def: MaterialDef, isAreaLight = false, mixStack: Set<string> = new Set()): MaterialBridge {
        const p = def.params;
        const normalMap = P.string(p, "normalmap", "");
        // Mirrors the native Settings option; area-light materials always take
        // the StandardMaterial path (as in native createMaterial).
        const usePBRT = !isAreaLight && getGlobalSettings().getOption<boolean>("PBRTImporter:usePBRTMaterials", false) === true;
        const m = new MaterialBridge(MaterialType.Standard, def.name);
        m.doubleSided = true;
        switch (def.type) {
            case "":
            case "none":
            case "interface":
            case "diffuse": {
                const reflectance = this.resolveTextureParam(p, "reflectance", new float3(0.5, 0.5, 0.5));
                const refl = reflectance.value;
                if (reflectance.filename) {
                    m.loadTexture("BaseColor", reflectance.filename);
                    if (usePBRT) this.warn("textured reflectance falls back to StandardMaterial (PBRT material classes take constants)");
                }
                if (usePBRT && def.type === "diffuse" && !reflectance.filename) {
                    const pm = new MaterialBridge(MaterialType.PBRTDiffuse, def.name);
                    pm.baseColor = new float4(refl.x, refl.y, refl.z, 1);
                    pm.doubleSided = true;
                    return pm;
                }
                m.metallic = 0;
                m.roughness = 1;
                m.baseColor = new float4(refl.x, refl.y, refl.z, 1);
                break;
            }
            case "coateddiffuse": {
                const coated = this.resolveTextureParam(p, "reflectance", new float3(0.5, 0.5, 0.5));
                const refl = coated.value;
                if (coated.filename) m.loadTexture("BaseColor", coated.filename);
                if (usePBRT && !coated.filename) {
                    const a = scalarRoughnessAlpha(p);
                    const pm = new MaterialBridge(MaterialType.PBRTCoatedDiffuse, def.name);
                    pm.roughness = { x: a, y: a }; // setRoughness(float2) -> specular.rg
                    pm.baseColor = new float4(refl.x, refl.y, refl.z, 1);
                    pm.doubleSided = true;
                    return pm;
                }
                m.metallic = 0;
                m.roughness = Math.sqrt(scalarRoughnessAlpha(p));
                m.baseColor = new float4(refl.x, refl.y, refl.z, 1);
                break;
            }
            case "conductor": {
                if (usePBRT) {
                    const { eta, k } = conductorEtaK(p);
                    const a = scalarRoughnessAlpha(p);
                    const pm = new MaterialBridge(MaterialType.PBRTConductor, def.name);
                    pm.baseColor = new float4(eta.x, eta.y, eta.z, 1);
                    pm.transmissionColor = k;
                    pm.roughness = { x: a, y: a };
                    pm.doubleSided = true;
                    return pm;
                }
                const albedo = conductorSpecularAlbedo(p);
                m.baseColor = new float4(albedo.x, albedo.y, albedo.z, 1);
                m.metallic = 1;
                m.roughness = Math.sqrt(scalarRoughnessAlpha(p));
                break;
            }
            case "coatedconductor": {
                // Native uses the conductor.*-prefixed parameter names for this type.
                if (usePBRT) {
                    const ia = scalarRoughnessAlpha(p, "interface.roughness", "interface.uroughness", "interface.vroughness");
                    const ca = scalarRoughnessAlpha(p, "conductor.roughness", "conductor.uroughness", "conductor.vroughness");
                    const { eta, k } = conductorEtaK(p, "conductor.reflectance", "conductor.eta", "conductor.k");
                    const pm = new MaterialBridge(MaterialType.PBRTCoatedConductor, def.name);
                    pm.baseColor = new float4(eta.x, eta.y, eta.z, 1);
                    pm.transmissionColor = k;
                    pm.specularParams = new float4(ia, ia, ca, ca); // (interfaceRoughness, conductorRoughness)
                    pm.indexOfRefraction = scalarEta(p, "interface.eta");
                    pm.doubleSided = true;
                    return pm;
                }
                const albedo = conductorSpecularAlbedo(p, "conductor.reflectance", "conductor.eta", "conductor.k");
                m.baseColor = new float4(albedo.x, albedo.y, albedo.z, 1);
                m.metallic = 1;
                m.roughness = Math.sqrt(scalarRoughnessAlpha(p, "conductor.roughness", "conductor.uroughness", "conductor.vroughness"));
                break;
            }
            case "dielectric": {
                if (usePBRT) {
                    const a = scalarRoughnessAlpha(p);
                    const pm = new MaterialBridge(MaterialType.PBRTDielectric, def.name);
                    pm.roughness = { x: a, y: a };
                    pm.indexOfRefraction = scalarEta(p);
                    return pm; // native leaves doubleSided false here
                }
                m.metallic = 0;
                m.roughness = Math.sqrt(scalarRoughnessAlpha(p));
                m.indexOfRefraction = scalarEta(p);
                m.specularTransmission = 1;
                break;
            }
            case "thindielectric": {
                // No PBRT-material branch natively either.
                m.metallic = 0;
                m.roughness = 0;
                m.indexOfRefraction = scalarEta(p);
                m.specularTransmission = 1;
                m.thinSurface = true;
                break;
            }
            case "diffusetransmission": {
                const refl = P.rgb(p, "reflectance", new float3(0.25, 0.25, 0.25));
                const trans = P.rgb(p, "transmittance", new float3(0.25, 0.25, 0.25));
                if (usePBRT) {
                    const pm = new MaterialBridge(MaterialType.PBRTDiffuseTransmission, def.name);
                    pm.baseColor = new float4(refl.x, refl.y, refl.z, 1);
                    pm.transmissionColor = trans;
                    pm.doubleSided = true;
                    return pm;
                }
                m.metallic = 0;
                m.roughness = 1;
                m.diffuseTransmission = 0.5;
                m.baseColor = new float4(refl.x, refl.y, refl.z, 1);
                m.transmissionColor = trans;
                break;
            }
            case "mix": {
                // pbrt-v4 MixMaterial (Apache-2.0): cycle guard + strict rejection of textured/emissive/normal-mapped constituents or textured amount (B4).
                if (def.name && mixStack.has(def.name)) {
                    throw new RuntimeError(`pbrt: circular mix material reference '${def.name}'`);
                }
                const nextStack = new Set(mixStack);
                if (def.name) nextStack.add(def.name);
                const matsParam = p.get("materials");
                const matNames = matsParam ? matsParam.values : [];
                if (matNames.length !== 2) {
                    throw new RuntimeError(`pbrt: mix material '${def.name}' requires exactly 2 named materials`);
                }
                if (p.get("amount")?.type === "texture") {
                    throw new RuntimeError(`pbrt: mix material '${def.name}' with textured 'amount' is not supported`);
                }
                const amount = P.float(p, "amount", 0.5);
                if (!Number.isFinite(amount) || amount < 0 || amount > 1) {
                    throw new RuntimeError(`pbrt: mix material '${def.name}' amount must be in [0, 1] (got ${amount})`);
                }
                const m1Def = this.namedMaterials.get(matNames[0]!);
                const m2Def = this.namedMaterials.get(matNames[1]!);
                if (!m1Def || !m2Def) {
                    throw new RuntimeError(`pbrt: mix material '${def.name}' references unknown material '${!m1Def ? matNames[0] : matNames[1]}'`);
                }
                if (nextStack.has(matNames[0]!) || nextStack.has(matNames[1]!)) {
                    throw new RuntimeError(`pbrt: circular mix material reference in '${def.name}'`);
                }
                if (amount === 0) return this.translateMaterial(m1Def, isAreaLight, nextStack);
                if (amount === 1) return this.translateMaterial(m2Def, isAreaLight, nextStack);
                const b1 = this.translateMaterial(m1Def, true, nextStack);
                const b2 = this.translateMaterial(m2Def, true, nextStack);
                const hasTexOrEmit = (mb: MaterialBridge) => {
                    const internal = mb as unknown as { _textures?: unknown[]; _bitmaps?: unknown[] };
                    const hasTex = (internal._textures?.length ?? 0) > 0 || (internal._bitmaps?.length ?? 0) > 0;
                    const em = mb.emissiveColor;
                    const hasEmit = em !== undefined && (em.x !== 0 || em.y !== 0 || em.z !== 0);
                    return hasTex || hasEmit;
                };
                if (hasTexOrEmit(b1) || hasTexOrEmit(b2)) {
                    throw new RuntimeError(`pbrt: mix material '${def.name}' with textured, normal-mapped, or emissive constituents is not supported`);
                }
                this.warn(`mix material '${def.name}' approximates stochastic BSDF choice (1-a)*f1 + a*f2 via scalar PBR parameter lerp`);
                this.note("pbrtMixMaterialLerpApprox");
                const lerp = (a: number, b: number) => a * (1 - amount) + b * amount;
                const c1 = b1.baseColor ?? new float4(0.5, 0.5, 0.5, 1);
                const c2 = b2.baseColor ?? new float4(0.5, 0.5, 0.5, 1);
                m.baseColor = new float4(lerp(c1.x, c2.x), lerp(c1.y, c2.y), lerp(c1.z, c2.z), lerp(c1.w, c2.w));
                m.metallic = lerp(b1.metallic ?? 0, b2.metallic ?? 0);
                m.roughness = lerp(typeof b1.roughness === "number" ? b1.roughness : 1, typeof b2.roughness === "number" ? b2.roughness : 1);
                m.specularTransmission = lerp(b1.specularTransmission ?? 0, b2.specularTransmission ?? 0);
                m.diffuseTransmission = lerp(b1.diffuseTransmission ?? 0, b2.diffuseTransmission ?? 0);
                m.indexOfRefraction = lerp(b1.indexOfRefraction ?? 1.5, b2.indexOfRefraction ?? 1.5);
                break;
            }
            // Official pbrt-v3 material aliases (per pbrt-v3 -> v4 --upgrade semantics; dropped params warn + record importNotes, B7)
            case "matte": {
                this.warnDroppedV3Params("matte", p, new Set(["Kd"]));
                const kd = this.resolveTextureParam(p, "Kd", new float3(0.5, 0.5, 0.5));
                if (kd.filename) m.loadTexture("BaseColor", kd.filename);
                m.metallic = 0;
                m.roughness = 1;
                m.baseColor = new float4(kd.value.x, kd.value.y, kd.value.z, 1);
                break;
            }
            case "mirror": {
                this.warnDroppedV3Params("mirror", p, new Set(["Kr"]));
                const kr = this.resolveTextureParam(p, "Kr", new float3(0.9, 0.9, 0.9));
                if (kr.filename) m.loadTexture("BaseColor", kr.filename);
                m.metallic = 1;
                m.roughness = 0;
                m.baseColor = new float4(kr.value.x, kr.value.y, kr.value.z, 1);
                break;
            }
            case "metal": {
                this.warnDroppedV3Params("metal", p, new Set(["eta", "k", "roughness", "uroughness", "vroughness", "remaproughness"]));
                const albedo = conductorSpecularAlbedo(p);
                m.baseColor = new float4(albedo.x, albedo.y, albedo.z, 1);
                m.metallic = 1;
                m.roughness = Math.sqrt(scalarRoughnessAlpha(p));
                break;
            }
            case "glass": {
                this.warnDroppedV3Params("glass", p, new Set(["Kt", "index", "eta", "roughness", "uroughness", "vroughness", "remaproughness"]));
                m.metallic = 0;
                m.roughness = Math.sqrt(scalarRoughnessAlpha(p));
                m.indexOfRefraction = P.has(p, "index") ? P.float(p, "index", 1.5) : scalarEta(p);
                m.specularTransmission = 1;
                const kt = P.rgb(p, "Kt", new float3(1, 1, 1));
                m.transmissionColor = kt;
                break;
            }
            case "plastic":
            case "substrate": {
                this.warnDroppedV3Params(def.type, p, new Set(["Kd", "roughness", "uroughness", "vroughness", "remaproughness"]));
                const kd = this.resolveTextureParam(p, "Kd", new float3(0.25, 0.25, 0.25));
                if (kd.filename) m.loadTexture("BaseColor", kd.filename);
                m.metallic = 0;
                m.roughness = Math.sqrt(scalarRoughnessAlpha(p));
                m.baseColor = new float4(kd.value.x, kd.value.y, kd.value.z, 1);
                break;
            }
            case "translucent": {
                this.warnDroppedV3Params("translucent", p, new Set(["Kd", "reflect", "transmit"]));
                const kd = P.rgb(p, "Kd", new float3(0.25, 0.25, 0.25));
                const reflect = P.rgb(p, "reflect", new float3(0.5, 0.5, 0.5));
                const transmit = P.rgb(p, "transmit", new float3(0.5, 0.5, 0.5));
                m.metallic = 0;
                m.roughness = 1;
                m.diffuseTransmission = 0.5;
                m.baseColor = new float4(kd.x * reflect.x, kd.y * reflect.y, kd.z * reflect.z, 1);
                m.transmissionColor = new float3(kd.x * transmit.x, kd.y * transmit.y, kd.z * transmit.z);
                break;
            }
            case "uber": {
                this.warnDroppedV3Params("uber", p, new Set(["Kd", "Kt", "roughness", "uroughness", "vroughness", "remaproughness", "index"]));
                const kd = this.resolveTextureParam(p, "Kd", new float3(0.25, 0.25, 0.25));
                if (kd.filename) m.loadTexture("BaseColor", kd.filename);
                const kt = P.rgb(p, "Kt", new float3(0, 0, 0));
                const ktMax = Math.max(kt.x, kt.y, kt.z);
                m.metallic = 0;
                m.roughness = Math.sqrt(scalarRoughnessAlpha(p));
                m.baseColor = new float4(kd.value.x, kd.value.y, kd.value.z, 1);
                if (P.has(p, "index")) m.indexOfRefraction = P.float(p, "index", 1.5);
                if (ktMax > 0) {
                    m.specularTransmission = Math.min(ktMax, 1);
                    m.transmissionColor = kt;
                }
                break;
            }
            case "disney": {
                this.warnDroppedV3Params("disney", p, new Set(["color", "metallic", "roughness", "eta", "specTrans"]));
                const col = this.resolveTextureParam(p, "color", new float3(0.5, 0.5, 0.5));
                if (col.filename) m.loadTexture("BaseColor", col.filename);
                m.baseColor = new float4(col.value.x, col.value.y, col.value.z, 1);
                m.metallic = Math.min(Math.max(P.float(p, "metallic", 0), 0), 1);
                m.roughness = Math.min(Math.max(P.float(p, "roughness", 0.5), 0), 1);
                m.indexOfRefraction = P.float(p, "eta", 1.5);
                const specTrans = Math.min(Math.max(P.float(p, "specTrans", 0), 0), 1);
                if (specTrans > 0) m.specularTransmission = specTrans;
                break;
            }
            default: {
                this.warn(`unsupported material '${def.type}' -> diffuse`);
                m.metallic = 0;
                m.roughness = 1;
                m.baseColor = new float4(0.5, 0.5, 0.5, 1);
                break;
            }
        }
        // Mirrors the native importer binding "normalmap" to the Normal slot.
        if (normalMap) m.loadTexture("Normal", normalMap);
        return m;
    }
}

/** Left-handed lookAt matrix (pbrt `LookAt`, mirrors math::matrixFromLookAt LH). */
function lookAtLH(eye: float3, center: float3, up: float3): float4x4 {
    const f = normalize3(sub3(center, eye));
    const r = normalize3(cross(up, f));
    const u = cross(f, r);
    const m = float4x4.identity();
    m.set(0, 0, r.x); m.set(0, 1, r.y); m.set(0, 2, r.z);
    m.set(1, 0, u.x); m.set(1, 1, u.y); m.set(1, 2, u.z);
    m.set(2, 0, f.x); m.set(2, 1, f.y); m.set(2, 2, f.z);
    m.set(0, 3, -dot3(r, eye));
    m.set(1, 3, -dot3(u, eye));
    m.set(2, 3, -dot3(f, eye));
    return m;
}

/**
 * Parses a pbrt-v4 scene file into a SceneBuilderBridge + importNotes (CPU-only, no Device required).
 */
export async function parsePbrtToBuilder(
    source: string,
    baseUrl = "",
    options: { flags?: SceneBuilderFlags; importNotes?: Record<string, number> } = {},
): Promise<SceneBuilderBridge> {
    return withScriptSearchPath(baseUrl, async () => {
        const pbrt = new PbrtScene(null, baseUrl, options.flags);
        const builder = await pbrt.parseToBuilder(source);
        if (options.importNotes) Object.assign(options.importNotes, pbrt.importNotes);
        return builder;
    });
}

/**
 * Parses a pbrt-v4 scene file and builds a Scene (assets fetched relative to
 * baseUrl). Parallels runSceneScript for .pyscene.
 */
export async function runPbrtScene(device: Device, source: string, baseUrl: string, options: { flags?: SceneBuilderFlags } = {}): Promise<Scene> {
    return withScriptSearchPath(baseUrl, () => new PbrtScene(device, baseUrl, options.flags).load(source));
}
