/**
 * Host-side packers for GPU scene structures (Scene/SceneTypes.slang layouts
 * transcribed from upstream).
 */

import { RuntimeError } from "../Core/Error.js";
import { float2, float3, float4, length3 } from "../Utils/Math/Vector.js";
import { float4x4, inverse, matrixFromRotationAxisAngle, transformPoint, transformVector, transpose } from "../Utils/Math/Matrix.js";
import { f32tof16 } from "./Material/MaterialData.js";
import type { LightPropertyAnimation } from "./Animation/LightAnimation.js";
import { angularDiameterDegToHalfAngleRad, checkAngularDiameterDeg, checkLightRadius } from "./LightSize.js";

export interface StaticVertex {
    position: float3;
    normal: float3;
    /** xyz = tangent, w = sign (0 if invalid). */
    tangent: float4;
    texCrd: float2;
    curveRadius?: number;
}

/** Floats per packed vertex: position 3, normal 3, tangent 4, texCrd 2 (f32, as native stores them). */
export const kPackedVertexFloats = 12;

/**
 * A StaticVertex stored in a shared Float32Array (about 70 bytes per vertex instead of ~280 for plain
 * objects). Getters return fresh vectors and setters write through; spread (`{...v}`) doesn't copy
 * the attributes, use copyVertex.
 */
export class PackedVertex implements StaticVertex {
    constructor(
        /** The shared store and this vertex's first float in it. */
        readonly data: Float32Array,
        readonly offset: number,
    ) {}
    get position(): float3 { const d = this.data, o = this.offset; return new float3(d[o]!, d[o + 1]!, d[o + 2]!); }
    set position(v: float3) { const d = this.data, o = this.offset; d[o] = v.x; d[o + 1] = v.y; d[o + 2] = v.z; }
    get normal(): float3 { const d = this.data, o = this.offset + 3; return new float3(d[o]!, d[o + 1]!, d[o + 2]!); }
    set normal(v: float3) { const d = this.data, o = this.offset + 3; d[o] = v.x; d[o + 1] = v.y; d[o + 2] = v.z; }
    get tangent(): float4 { const d = this.data, o = this.offset + 6; return new float4(d[o]!, d[o + 1]!, d[o + 2]!, d[o + 3]!); }
    set tangent(v: float4) { const d = this.data, o = this.offset + 6; d[o] = v.x; d[o + 1] = v.y; d[o + 2] = v.z; d[o + 3] = v.w; }
    get texCrd(): float2 { const d = this.data, o = this.offset + 10; return new float2(d[o]!, d[o + 1]!); }
    set texCrd(v: float2) { const d = this.data, o = this.offset + 10; d[o] = v.x; d[o + 1] = v.y; }
    /** Serializes like a plain vertex (not the shared store). */
    toJSON(): StaticVertex {
        return copyVertex(this);
    }
}

/** `count` packed vertices over one Float32Array (zeroed, or `data` of count * kPackedVertexFloats floats). */
export function createPackedVertices(count: number, data = new Float32Array(count * kPackedVertexFloats)): StaticVertex[] {
    const out = new Array<StaticVertex>(count);
    for (let i = 0; i < count; i++) out[i] = new PackedVertex(data, i * kPackedVertexFloats);
    return out;
}

/** A copy of a vertex array; one packed store (as createPackedVertices makes) is copied as a store. */
export function copyVertexArray(vertices: StaticVertex[]): StaticVertex[] {
    const first = vertices[0];
    if (first instanceof PackedVertex && first.data.length === vertices.length * kPackedVertexFloats && vertices.every((v, i) => v instanceof PackedVertex && v.data === first.data && v.offset === i * kPackedVertexFloats)) {
        return createPackedVertices(vertices.length, first.data.slice());
    }
    return vertices.map((v) => copyVertex(v));
}

/** `{...v, ...overrides}` for plain and packed vertices alike (the result is a plain vertex). */
export function copyVertex(v: StaticVertex, overrides: Partial<StaticVertex> = {}): StaticVertex {
    const out: StaticVertex = { position: v.position, normal: v.normal, tangent: v.tangent, texCrd: v.texCrd, ...overrides };
    if (v.curveRadius !== undefined && !("curveRadius" in overrides)) out.curveRadius = v.curveRadius;
    return out;
}

/** Octahedral snorm2x16 encode (Utils/Math/PackedFormats.slang encodeNormal2x16). */
export function encodeNormal2x16(n: float3): number {
    return encodeNormalXYZ(n.x, n.y, n.z);
}

/** encodeNormal2x16 from components (no vector allocation). */
export function encodeNormalXYZ(nx: number, ny: number, nz: number): number {
    // Inputs round to f32 first (native holds f32 vertices; keeps the packed
    // output identical whether values arrive as f64 imports or cached f32).
    const x = Math.fround(nx);
    const y = Math.fround(ny);
    const z = Math.fround(nz);
    const l1 = Math.abs(x) + Math.abs(y) + Math.abs(z) || 1;
    let ox = x / l1;
    let oy = y / l1;
    if (z < 0) {
        const tx = (1 - Math.abs(oy)) * (ox >= 0 ? 1 : -1);
        const ty = (1 - Math.abs(ox)) * (oy >= 0 ? 1 : -1);
        ox = tx;
        oy = ty;
    }
    const sx = Math.round(Math.min(Math.max(ox, -1), 1) * 32767) & 0xffff;
    const sy = Math.round(Math.min(Math.max(oy, -1), 1) * 32767) & 0xffff;
    return (sy << 16) | sx;
}

/**
 * WGSL address-space layout: vec3 members align to 16 bytes, so the packed
 * vertex struct is 48 bytes on the web (native Falcor packs it into 32).
 * Element offsets: position@0, packedNormalTangentCurveRadius@16, texCrd@32.
 */
export const kPackedStaticVertexSize = 48;

/** Packs vertices into PackedStaticVertexData layout (SceneTypes.slang pack()). */
export function packStaticVertices(vertices: StaticVertex[]): ArrayBuffer {
    const buffer = new ArrayBuffer(vertices.length * kPackedStaticVertexSize);
    const dv = new DataView(buffer);
    // One read per attribute (packed stores directly): the getters allocate a vector per access.
    const a = new Float64Array(kPackedVertexFloats);
    for (let i = 0; i < vertices.length; i++) {
        const v = vertices[i]!;
        if (v instanceof PackedVertex) for (let k = 0; k < kPackedVertexFloats; k++) a[k] = v.data[v.offset + k]!;
        else {
            const [p, n, t, uv] = [v.position, v.normal, v.tangent, v.texCrd];
            a[0] = p.x; a[1] = p.y; a[2] = p.z; a[3] = n.x; a[4] = n.y; a[5] = n.z;
            a[6] = t.x; a[7] = t.y; a[8] = t.z; a[9] = t.w; a[10] = uv.x; a[11] = uv.y;
        }
        const base = i * kPackedStaticVertexSize;
        dv.setFloat32(base + 0, a[0]!, true);
        dv.setFloat32(base + 4, a[1]!, true);
        dv.setFloat32(base + 8, a[2]!, true);

        const nx = f32tof16(a[3]!);
        const ny = f32tof16(a[4]!);
        const nz = f32tof16(a[5]!);
        let packedTangentSign = Math.fround(a[9]!);
        const curveRadius = (v as StaticVertex).curveRadius ?? 0;
        if (curveRadius > 0) packedTangentSign *= Math.fround(curveRadius);
        const tw = f32tof16(packedTangentSign);

        dv.setUint32(base + 16, ((ny << 16) | nx) >>> 0, true);
        dv.setUint32(base + 20, ((tw << 16) | nz) >>> 0, true);
        dv.setUint32(base + 24, encodeNormalXYZ(a[6]!, a[7]!, a[8]!) >>> 0, true);

        dv.setFloat32(base + 32, a[10]!, true);
        dv.setFloat32(base + 36, a[11]!, true);
    }
    return buffer;
}

/** Packs PrevVertexData (float3 position; WGSL std430 stride 16). */
export function packPrevVertices(vertices: { position: { x: number; y: number; z: number } }[]): Float32Array {
    const out = new Float32Array(vertices.length * 4);
    for (let i = 0; i < vertices.length; i++) {
        const p = vertices[i]!.position;
        out[i * 4] = p.x;
        out[i * 4 + 1] = p.y;
        out[i * 4 + 2] = p.z;
    }
    return out;
}

/** Mirrors GeometryType (SceneDefines.slangh GEOMETRY_TYPE_* values). */
export enum GeometryType {
    None = 0,
    TriangleMesh = 1,
    DisplacedTriangleMesh = 2,
    Curve = 3,
    SDFGrid = 5,
    Custom = 6,
}

export const kGeometryInstanceSize = 32; // 8 uints

export interface GeometryInstance {
    type: GeometryType;
    globalMatrixID: number;
    materialID: number;
    geometryID: number;
    vbOffset: number;
    ibOffset: number;
    instanceIndex: number;
    geometryIndex: number;
    flags?: number;
    instanceMask?: number;
}

export function packGeometryInstances(instances: GeometryInstance[]): Uint32Array {
    const out = new Uint32Array(instances.length * 8);
    for (let i = 0; i < instances.length; i++) {
        const inst = instances[i]!;
        const mask = inst.instanceMask ?? 0xff;
        if (!Number.isInteger(mask) || mask < 0 || mask > 0xff)
            throw new RuntimeError(`Scene instance ${i} has an invalid 8-bit ray mask: ${mask}`);
        // The type occupies bits 29–31; the software ray instance mask occupies bits 8–15.
        out[i * 8 + 0] = (((inst.type & 0x7) << 29) | ((inst.flags ?? 0) & 0x1fff00ff) | (mask << 8)) >>> 0;
        out[i * 8 + 1] = inst.globalMatrixID;
        out[i * 8 + 2] = inst.materialID;
        out[i * 8 + 3] = inst.geometryID;
        out[i * 8 + 4] = inst.vbOffset;
        out[i * 8 + 5] = inst.ibOffset;
        out[i * 8 + 6] = inst.instanceIndex;
        out[i * 8 + 7] = inst.geometryIndex;
    }
    return out;
}

export const kMeshDescSize = 32; // 8 uints

export interface MeshDescData {
    vbOffset: number;
    ibOffset: number;
    vertexCount: number;
    indexCount: number;
    skinningVbOffset?: number;
    prevVbOffset?: number;
    materialID: number;
    flags?: number; // MeshFlags: bit0 = Use16BitIndices, bit1 = IsSkinned, ...
}

export function packMeshDescs(meshes: MeshDescData[]): Uint32Array {
    const out = new Uint32Array(meshes.length * 8);
    for (let i = 0; i < meshes.length; i++) {
        const m = meshes[i]!;
        out.set(
            [m.vbOffset, m.ibOffset, m.vertexCount, m.indexCount, m.skinningVbOffset ?? 0, m.prevVbOffset ?? 0, m.materialID, m.flags ?? 0],
            i * 8,
        );
    }
    return out;
}

/** Mirrors LightType (LightData.slang). */
export enum LightType {
    Point = 0,
    Directional = 1,
    Distant = 2,
    Rect = 3,
    Disc = 4,
    Sphere = 5,
}

export enum SpotFalloff {
    Falcor = 0,
    Khronos = 1,
}

export interface AnalyticLight {
    type: LightType;
    /** Light::isActive / Animatable::isAnimated (default true). */
    active?: boolean;
    animated?: boolean;
    /** Light name (pyscene ctor arg); used by Scene.getLight(name). */
    name?: string;
    /** Position (point lights) in world space. */
    posW?: float3;
    /** Direction (directional/spot), normalized. */
    dirW?: float3;
    /** Punctual light range in scene units. Zero or undefined means unbounded. */
    range?: number;
    castShadow?: boolean;
    /** Emitted radiance/intensity. */
    intensity: float3;
    /**
     * Full angular diameter of a sun in degrees (Blender's sun angle; see LightSize.ts). Distant lights always use it (default: the
     * sun, 0.53 deg). A Directional light is a delta light while it is 0 or unset and becomes a cone-sampled sun (packed as
     * Distant) when it is positive.
     */
    angularDiameterDeg?: number;
    /**
     * Point/spot light: radius of the emitting sphere in scene units (A401). 0 or unset keeps the delta light. With radius
     * r > 0 the light is packed as a Sphere area light of radiance intensity / (pi r^2), so the far-field intensity stays
     * `intensity`, as Cycles' sphere lights (Blender point/spot `shadow_soft_size`).
     */
    radius?: number;
    /** Point/spot light: cutoff half-angle (radians); PI = omnidirectional point. */
    openingAngle?: number;
    /** Point/spot light: penumbra half-angle (radians) for soft cutoff. */
    penumbraAngle?: number;
    /** Spot angular attenuation model. Native lights default to Falcor. */
    readonly spotFalloff?: SpotFalloff;
    /** UsdLuxShapingAPI shaping:focus exponent (>= 0; concentrates emission along axis as max(cosTheta, 0)^focus; default 0). */
    spotFocus?: number;
    /** Area lights (Rect/Disc/Sphere): local->world transform incl. scaling.
     *  Local shapes live in the z=0 xy-plane ([-1,1]^2), unit disc, or unit sphere. */
    transMat?: float4x4;
    /** Animated scenes: node whose global matrix drives this light each frame
     *  (Animatable::updateFromAnimation). Position/direction/transform follow it. */
    nodeID?: number;
    /** Keyframed color/intensity/cone (glTF KHR_animation_pointer); sampled with the scene animation. */
    propertyAnimation?: LightPropertyAnimation;
}

/**
 * A scene's analytic light: the AnalyticLight record plus native's Light python properties
 * (name, active, animated, intensity, position, direction, angles). Edits mark the scene's
 * light buffer dirty; it is repacked before the next bind (native Scene::updateLights).
 */
export class SceneLight implements AnalyticLight {
    type: LightType;
    name?: string;
    range?: number;
    castShadow?: boolean;
    nodeID?: number;
    /** Mirrors Animatable::setIsAnimated: whether the scene's animation drives this light. */
    animated = true;
    /** Keyframed color/intensity/cone; applied while `animated` is true. */
    readonly propertyAnimation?: LightPropertyAnimation;
    readonly spotFalloff: SpotFalloff;
    private _spotFocus?: number;
    private _active = true;
    private _posW?: float3;
    private _dirW?: float3;
    private _intensity: float3;
    private _angularDiameterDeg?: number;
    private _radius?: number;
    private _openingAngle?: number;
    private _penumbraAngle?: number;
    private _transMat?: float4x4;

    constructor(desc: AnalyticLight, private readonly changed: () => void = () => {}) {
        this.type = desc.type;
        this.name = desc.name;
        this.nodeID = desc.nodeID;
        this.range = desc.range;
        this.castShadow = desc.castShadow;
        this.propertyAnimation = desc.propertyAnimation;
        this.spotFalloff = desc.spotFalloff ?? SpotFalloff.Falcor;
        this._spotFocus = desc.spotFocus;
        this._posW = desc.posW;
        this._dirW = desc.dirW;
        this._intensity = desc.intensity;
        this._angularDiameterDeg = checkAngularDiameterDeg(desc.angularDiameterDeg);
        this._radius = checkLightRadius(desc.radius);
        this._openingAngle = desc.openingAngle;
        this._penumbraAngle = desc.penumbraAngle;
        this._transMat = desc.transMat;
        this._active = desc.active !== false;
        this.animated = desc.animated !== false;
    }

    get posW(): float3 | undefined { return this._posW; }
    set posW(v: float3 | undefined) { this._posW = v; this.changed(); }
    get dirW(): float3 | undefined { return this._dirW; }
    set dirW(v: float3 | undefined) { this._dirW = v; this.changed(); }
    get intensity(): float3 { return this._intensity; }
    set intensity(v: float3) { this._intensity = vec3(v); this.changed(); }
    get angularDiameterDeg(): number | undefined { return this._angularDiameterDeg; }
    /** Falcor's own name for the sun size, half-angle in radians: a read-only view of `angularDiameterDeg` (native scene-parity oracle), not a second definition. */
    get angle(): number | undefined { return this._angularDiameterDeg === undefined ? undefined : angularDiameterDegToHalfAngleRad(this._angularDiameterDeg); }
    set angularDiameterDeg(v: number | undefined) { this._angularDiameterDeg = checkAngularDiameterDeg(v); this.changed(); }
    get radius(): number | undefined { return this._radius; }
    set radius(v: number | undefined) { this._radius = checkLightRadius(v); this.changed(); }
    get openingAngle(): number | undefined { return this._openingAngle; }
    set openingAngle(v: number | undefined) { this._openingAngle = v; this.changed(); }
    get penumbraAngle(): number | undefined { return this._penumbraAngle; }
    set penumbraAngle(v: number | undefined) { this._penumbraAngle = v; this.changed(); }
    get spotFocus(): number | undefined { return this._spotFocus; }
    set spotFocus(v: number | undefined) { this._spotFocus = v; this.changed(); }
    get transMat(): float4x4 | undefined { return this._transMat; }
    set transMat(v: float4x4 | undefined) { this._transMat = v; this.changed(); }

    /** Mirrors Light::setActive (inactive lights are left out of the light buffer). */
    get active(): boolean { return this._active; }
    set active(v: boolean) { this._active = Boolean(v); this.changed(); }
    /** Mirrors PointLight::setWorldPosition. */
    get position(): float3 | undefined { return this._posW; }
    set position(v: float3 | undefined) { this.posW = v ? vec3(v) : v; }
    /** Mirrors setWorldDirection (normalized, as natively). */
    get direction(): float3 | undefined { return this._dirW; }
    set direction(v: float3 | undefined) {
        if (!v) return;
        const l = Math.hypot(v.x, v.y, v.z) || 1;
        this.dirW = new float3(v.x / l, v.y / l, v.z / l);
    }
    /** Mirrors Animatable::hasAnimation. */
    get hasAnimation(): boolean { return this.nodeID !== undefined; }
}

const vec3 = (v: { x: number; y: number; z: number }) => new float3(Number(v.x), Number(v.y), Number(v.z));

/**
 * The type the light is packed as (A401): a Point/spot light with a radius is a Sphere area light, a Directional light with an
 * angle is a Distant (cone-sampled) sun; everything else keeps its type. A zero size keeps the delta light bit-exact.
 */
export function effectiveLightType(light: Pick<AnalyticLight, "type" | "radius" | "angularDiameterDeg">): LightType {
    if (light.type === LightType.Point && (light.radius ?? 0) > 0) return LightType.Sphere;
    if (light.type === LightType.Directional && (light.angularDiameterDeg ?? 0) > 0) return LightType.Distant;
    return light.type;
}

/**
 * A sun with an explicit angular size (> 0): a Distant or Directional light given `angularDiameterDeg` > 0. A Distant light without one keeps its
 * default cone but its old hard-shadow behaviour (cascaded shadow map, one visibility ray), so zero/unset size changes nothing (A401).
 */
export function isSoftSun(light: Pick<AnalyticLight, "type" | "radius" | "angularDiameterDeg">): boolean {
    return effectiveLightType(light) === LightType.Distant && (light.angularDiameterDeg ?? 0) > 0;
}

/** Local-to-world matrix of the sphere a sized point/spot light is packed as: uniform scale `radius`, translation `posW`. */
function sizedPointMatrix(posW: float3, radius: number): float4x4 {
    const m = float4x4.identity();
    m.set(0, 0, radius);
    m.set(1, 1, radius);
    m.set(2, 2, radius);
    m.set(0, 3, posW.x);
    m.set(1, 3, posW.y);
    m.set(2, 3, posW.z);
    return m;
}

/**
 * The light as the shaders see it (A401): a sized point/spot light as the Sphere area light it is packed as, a sized Directional
 * light as a Distant sun; every other light is returned unchanged. Host-side consumers that reason about emitters (the path light
 * sampler's power and bounds, RTXDI's categories) read this view so they agree with the packed buffer.
 */
export function packedLightView(light: AnalyticLight): AnalyticLight {
    const type = effectiveLightType(light);
    if (type === light.type) return light;
    if (type === LightType.Distant) {
        return { type, name: light.name, dirW: light.dirW, intensity: light.intensity, castShadow: light.castShadow, angularDiameterDeg: light.angularDiameterDeg, active: light.active, nodeID: light.nodeID };
    }
    const radius = light.radius ?? 0;
    const posW = light.posW ?? new float3(0, 0, 0);
    const k = 1 / (Math.PI * radius * radius);
    return {
        type, name: light.name, posW, dirW: light.dirW,
        intensity: new float3(light.intensity.x * k, light.intensity.y * k, light.intensity.z * k),
        openingAngle: light.openingAngle, penumbraAngle: light.penumbraAngle, range: light.range, castShadow: light.castShadow,
        spotFalloff: light.spotFalloff, spotFocus: light.spotFocus, transMat: sizedPointMatrix(posW, radius), active: light.active, nodeID: light.nodeID,
    };
}

export const kLightDataSize = 224; // 6x16B rows + 2x 64B float4x4 (rows at 96/160)

/** Packs LightData (LightData.slang layout; 16-byte rows, matrices identity). */
export function packLights(lights: AnalyticLight[]): ArrayBuffer {
    const buffer = new ArrayBuffer(Math.max(lights.length, 1) * kLightDataSize);
    const dv = new DataView(buffer);
    lights.forEach((light, i) => {
        const base = i * kLightDataSize;
        const posW = light.posW ?? new float3(0, 0, 0);
        let dirW = light.dirW ?? new float3(0, -1, 0);
        if (light.type === LightType.Directional || light.type === LightType.Distant) {
            // Native setWorldDirection normalizes.
            const len = Math.hypot(dirW.x, dirW.y, dirW.z) || 1;
            dirW = new float3(dirW.x / len, dirW.y / len, dirW.z / len);
        }
        const type = effectiveLightType(light);
        const isArea = type === LightType.Rect || type === LightType.Disc || type === LightType.Sphere;
        // A401: a point/spot light with a radius is a sphere of that radius at posW.
        const radius = checkLightRadius(light.radius) ?? 0;
        checkAngularDiameterDeg(light.angularDiameterDeg);
        const sizedPoint = light.type === LightType.Point && type === LightType.Sphere;
        // Area lights derive posW from the transform's translation (shader samples
        // the shape via transMat; posW is only used for culling/UI).
        let areaMat = light.transMat ?? float4x4.identity();
        if (sizedPoint) areaMat = sizedPointMatrix(posW, radius);
        const areaPos = isArea ? transformPoint(areaMat, new float3(0, 0, 0)) : posW;
        dv.setFloat32(base + 0, areaPos.x, true);
        dv.setFloat32(base + 4, areaPos.y, true);
        dv.setFloat32(base + 8, areaPos.z, true);
        dv.setUint32(base + 12, type, true);
        dv.setFloat32(base + 16, dirW.x, true);
        dv.setFloat32(base + 20, dirW.y, true);
        dv.setFloat32(base + 24, dirW.z, true);
        // openingAngle: PI (full sphere) unless a spot cutoff is given.
        const openingAngle = light.type === LightType.Point && light.openingAngle !== undefined ? light.openingAngle : Math.PI;
        dv.setFloat32(base + 28, openingAngle, true);
        // A sized point light keeps its far-field intensity: sphere radiance = intensity / (pi r^2) (Cycles invarea).
        const radiance = sizedPoint ? 1 / (Math.PI * radius * radius) : 1;
        dv.setFloat32(base + 32, light.intensity.x * radiance, true);
        dv.setFloat32(base + 36, light.intensity.y * radiance, true);
        dv.setFloat32(base + 40, light.intensity.z * radiance, true);
        dv.setFloat32(base + 44, Math.cos(openingAngle), true); // cosOpeningAngle
        // cosSubtendedAngle: distant lights use cos(half-angle); default = sun.
        const cosSubtended = type === LightType.Distant && light.angularDiameterDeg !== undefined ? Math.cos(angularDiameterDegToHalfAngleRad(light.angularDiameterDeg)) : 0.9999893;
        dv.setFloat32(base + 48, cosSubtended, true);
        dv.setFloat32(base + 52, light.penumbraAngle ?? 0, true); // penumbraAngle

        dv.setFloat32(base + 56, light.range ?? 0, true);
        dv.setUint32(base + 60, light.castShadow === false ? 1 : 0, true);

        const spotFalloff = light.spotFalloff ?? SpotFalloff.Falcor;
        if (spotFalloff !== SpotFalloff.Falcor && spotFalloff !== SpotFalloff.Khronos) {
            throw new RangeError(`Unknown spot falloff model: ${spotFalloff}`);
        }
        dv.setUint32(base + 92, spotFalloff, true);

        // Area-light shape params (tangent/bitangent are the local axes; surfaceArea
        // per Light.cpp {Rect,Disc,Sphere}Light::update using the transformed axes).
        if (isArea) {
            const rx = length3(transformVector(areaMat, new float3(1, 0, 0)));
            const ry = length3(transformVector(areaMat, new float3(0, 1, 0)));
            const rz = length3(transformVector(areaMat, new float3(0, 0, 1)));
            let surfaceArea = 4 * rx * ry;
            if (type === LightType.Disc) surfaceArea = Math.PI * rx * ry;
            else if (sizedPoint) surfaceArea = 4 * Math.PI * radius * radius;
            else if (type === LightType.Sphere)
                surfaceArea = 4 * Math.PI * Math.pow(Math.pow(rx * ry, 1.6) + Math.pow(ry * rz, 1.6) + Math.pow(rx * rz, 1.6) / 3, 1 / 1.6);
            // tangent = (1,0,0); (0,0,0) marks a sphere that stands for a sized point/spot light (isSizedPointLight).
            dv.setFloat32(base + 64, sizedPoint ? 0 : 1, true);
            dv.setFloat32(base + 68, 0, true);
            dv.setFloat32(base + 72, 0, true);
            dv.setFloat32(base + 76, surfaceArea, true);
            dv.setFloat32(base + 80, 0, true); // bitangent = (0,1,0)
            dv.setFloat32(base + 84, 1, true);
            dv.setFloat32(base + 88, 0, true);
        }
        const spotFocus = light.type === LightType.Point && light.spotFocus !== undefined ? light.spotFocus : 0;
        if (!Number.isFinite(spotFocus) || spotFocus < 0) {
            throw new RangeError(`spotFocus must be finite and >= 0, got ${spotFocus}`);
        }
        if (spotFocus > 0) dv.setFloat32(base + 80, spotFocus, true);

        // A sun with an explicit size is marked by tangent.x = 1 (the deferred pass cone-samples only those; isSoftSun).
        if (type === LightType.Distant && (light.angularDiameterDeg ?? 0) > 0) dv.setFloat32(base + 64, 1, true);

        // transMat/transMatIT at 96/160. Area lights use the shape's local->world
        // matrix; distant lights orient the sampling disk (DistantLight::update):
        // rotation aligning up=(0,0,1) with -dirW.
        let transMat = isArea ? areaMat : float4x4.identity();
        if (type === LightType.Distant) {
            const nd = [-dirW.x, -dirW.y, -dirW.z];
            const len = Math.hypot(nd[0]!, nd[1]!, nd[2]!) || 1;
            const d = [nd[0]! / len, nd[1]! / len, nd[2]! / len];
            const axis = [0 * d[2]! - 1 * d[1]!, 1 * d[0]! - 0 * d[2]!, 0 * d[1]! - 0 * d[0]!]; // cross(up=(0,0,1), d)
            const sinTheta = Math.hypot(axis[0]!, axis[1]!, axis[2]!);
            if (sinTheta > 0) {
                const cosTheta = d[2]!; // dot(up, d)
                transMat = matrixFromRotationAxisAngle(Math.acos(cosTheta), new float3(axis[0]!, axis[1]!, axis[2]!));
            } else if (d[2]! < 0) {
                transMat = matrixFromRotationAxisAngle(Math.PI, new float3(1, 0, 0));
            }
        }
        const transMatIT = inverse(transpose(transMat));
        const writeMat = (offset: number, m: float4x4) => {
            const a = m.toArray();
            for (let k = 0; k < 16; k++) dv.setFloat32(base + offset + k * 4, a[k]!, true);
        };
        writeMat(96, transMat);
        writeMat(160, transMatIT);
    });
    return buffer;
}
