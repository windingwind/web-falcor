// Keyframe animation eval: samples per-node translation/rotation/scale channels
// (lerp/slerp) over a retained scene graph and composes global matrices down the
// hierarchy. Ports the core of Falcor's Animation::animate + AnimationController.
import { float3, float4, lerp3, add3, mul3, normalize3 } from "../../Utils/Math/Vector.js";
import { quatf, slerp, matrixFromQuat } from "../../Utils/Math/Quaternion.js";
import { type float4x4, mulMat, matrixFromTranslation, matrixFromScaling, transformPoint, transformVector } from "../../Utils/Math/Matrix.js";
import type { StaticVertex } from "../SceneData.js";
import { perpStark } from "../TangentSpace.js";
import type { KeyframeAnimation } from "./KeyframeAnimation.js";

/** "transform": a scripted KeyframeAnimation driving the whole local TRS (native Animation). */
export type AnimationPath = "translation" | "rotation" | "scale" | "transform";

/** Mirrors Animation::Behavior (native enum order; the pyscene bridge passes the ints). */
export enum AnimationBehavior {
    Constant = 0,
    Linear = 1,
    Cycle = 2,
    Oscillate = 3,
}

export interface AnimationChannel {
    nodeID: number;
    path: AnimationPath;
    times: Float32Array; // seconds, ascending
    values: Float32Array; // flattened vec3 (translation/scale) or vec4 xyzw quat (rotation).
    // CUBICSPLINE stores 3 blocks per keyframe: [inTangent, value, outTangent].
    interp: "LINEAR" | "STEP" | "CUBICSPLINE";
    /** Import clip ordinal (native: one Animation per assimp node-anim); pyscene
     *  behavior writes target this index. */
    clip?: number;
    /** Pre/post-infinity behaviors outside the key range (default Constant). */
    preInfinity?: AnimationBehavior;
    postInfinity?: AnimationBehavior;
    /** path "transform": the keyframes (times then only span [0, duration] for the loop length). */
    keyframes?: KeyframeAnimation;
}

/** Retained scene-graph node with its bind-pose local TRS. Parents precede children. */
export interface SceneNode {
    parent: number; // parent node index, or -1 for a root
    /** Optional authored node name (glTF / FBX / SceneBuilder), used for object-level material queries. */
    name?: string;
    t: float3;
    r: quatf;
    s: float3;
    /** The exact local matrix (TRS loses shear and mirroring); used unless an animation overrides the node. */
    matrix?: float4x4;
}

/** Decomposes a local matrix into TRS (for retaining animatable nodes whose
 *  transform is given as a matrix; animation channels override the components). */
export function decomposeTRS(m: float4x4): { t: float3; r: quatf; s: float3; matrix: float4x4 } {
    const t = new float3(m.get(0, 3), m.get(1, 3), m.get(2, 3));
    const col = (c: number) => [m.get(0, c), m.get(1, c), m.get(2, c)] as [number, number, number];
    const c0 = col(0);
    const c1 = col(1);
    const c2 = col(2);
    const sx = Math.hypot(...c0) || 1;
    const sy = Math.hypot(...c1) || 1;
    const sz = Math.hypot(...c2) || 1;
    const R = [
        [c0[0] / sx, c1[0] / sy, c2[0] / sz],
        [c0[1] / sx, c1[1] / sy, c2[1] / sz],
        [c0[2] / sx, c1[2] / sy, c2[2] / sz],
    ];
    const tr = R[0]![0]! + R[1]![1]! + R[2]![2]!;
    let x: number, y: number, z: number, w: number;
    if (tr > 0) {
        const s = Math.sqrt(tr + 1) * 2;
        w = s / 4; x = (R[2]![1]! - R[1]![2]!) / s; y = (R[0]![2]! - R[2]![0]!) / s; z = (R[1]![0]! - R[0]![1]!) / s;
    } else if (R[0]![0]! > R[1]![1]! && R[0]![0]! > R[2]![2]!) {
        const s = Math.sqrt(1 + R[0]![0]! - R[1]![1]! - R[2]![2]!) * 2;
        w = (R[2]![1]! - R[1]![2]!) / s; x = s / 4; y = (R[0]![1]! + R[1]![0]!) / s; z = (R[0]![2]! + R[2]![0]!) / s;
    } else if (R[1]![1]! > R[2]![2]!) {
        const s = Math.sqrt(1 + R[1]![1]! - R[0]![0]! - R[2]![2]!) * 2;
        w = (R[0]![2]! - R[2]![0]!) / s; x = (R[0]![1]! + R[1]![0]!) / s; y = s / 4; z = (R[1]![2]! + R[2]![1]!) / s;
    } else {
        const s = Math.sqrt(1 + R[2]![2]! - R[0]![0]! - R[1]![1]!) * 2;
        w = (R[1]![0]! - R[0]![1]!) / s; x = (R[0]![2]! + R[2]![0]!) / s; y = (R[1]![2]! + R[2]![1]!) / s; z = s / 4;
    }
    return { t, r: new quatf(x, y, z, w), s: new float3(sx, sy, sz), matrix: m.clone() };
}

/** Morph (blend-shape) animation of a node's weights (glTF path === "weights"). */
export interface WeightTrack {
    nodeID: number;
    times: Float32Array;
    values: Float32Array; // numTargets weights per keyframe (CUBICSPLINE: 3 blocks/keyframe)
    numTargets: number;
    interp: "LINEAR" | "STEP" | "CUBICSPLINE";
}

export interface SceneAnimations {
    nodes: SceneNode[];
    channels: AnimationChannel[];
    start: number; // seconds (min first-keyframe time; clips needn't start at 0, e.g. FBX)
    duration: number; // seconds (max last-keyframe time across channels)
    weightTracks?: WeightTrack[];
}

/** Morph-target binding for one mesh: per-target position/normal/tangent deltas, blended
 *  by the node's weights (from a WeightTrack, or baseWeights when unanimated). */
export interface MorphDesc {
    /** Per-target deltas, 3 floats per vertex each. `tangent` holds glTF TANGENT target deltas (xyz only; glTF
     *  morph targets never change the handedness). GltfImporter does not read them yet (see docs/skinned-vertex-tangents.md). */
    targets: { position: Float32Array; normal?: Float32Array; tangent?: Float32Array }[];
    nodeID: number;
    baseWeights: number[];
}

/** Samples the morph weight vector for `nodeID` at `time` (default when no track). */
export function sampleMorphWeights(morph: MorphDesc, tracks: WeightTrack[] | undefined, time: number): number[] {
    const track = tracks?.find((t) => t.nodeID === morph.nodeID);
    if (!track) return morph.baseWeights;
    return sampleKeyframes(track.times, track.values, track.numTargets, track.interp, time);
}

/** glTF keyframe interpolation modes (animation sampler `interpolation`). */
export type KeyframeInterpolation = "LINEAR" | "STEP" | "CUBICSPLINE";

/**
 * Samples a `components`-wide keyframe track at `time`, clamped to its first and last key (glTF samplers hold their
 * end values). LINEAR interpolates per component, STEP holds the earlier key, CUBICSPLINE evaluates the glTF Hermite
 * spline from the [inTangent, value, outTangent] blocks stored per key.
 */
export function sampleKeyframes(times: Float32Array, values: Float32Array, components: number, interp: KeyframeInterpolation, time: number): number[] {
    const { i0, i1, f } = findSpan(times, time);
    if (interp === "CUBICSPLINE") return cubicSplineN(values, times, i0, i1, f, components);
    const at = (k: number) => Array.from({ length: components }, (_v, c) => values[k * components + c]!);
    const a = at(i0);
    if (interp === "STEP" || i0 === i1) return a;
    const b = at(i1);
    return a.map((v, c) => v + (b[c]! - v) * f);
}

/**
 * Applies morph deltas to bind-pose vertices: v' = v + Σ wᵢ·deltaᵢ for position, normal and (when the
 * targets carry them) tangent. The tangent of a vertex that has one is then re-orthonormalised against
 * the morphed normal (deformTangent); vertices without a tangent keep theirs unchanged.
 */
export function applyMorph(bind: StaticVertex[], morph: MorphDesc, weights: number[]): StaticVertex[] {
    return bind.map((v, vi) => {
        let px = v.position.x, py = v.position.y, pz = v.position.z;
        let nx = v.normal.x, ny = v.normal.y, nz = v.normal.z;
        const tangent = v.tangent;
        const hasTangent = hasVertexTangent(tangent);
        let tx = tangent.x, ty = tangent.y, tz = tangent.z;
        for (let ti = 0; ti < morph.targets.length; ti++) {
            const w = weights[ti] ?? 0;
            if (w === 0) continue;
            const t = morph.targets[ti]!;
            px += w * t.position[vi * 3]!; py += w * t.position[vi * 3 + 1]!; pz += w * t.position[vi * 3 + 2]!;
            if (t.normal) { nx += w * t.normal[vi * 3]!; ny += w * t.normal[vi * 3 + 1]!; nz += w * t.normal[vi * 3 + 2]!; }
            if (t.tangent && hasTangent) { tx += w * t.tangent[vi * 3]!; ty += w * t.tangent[vi * 3 + 1]!; tz += w * t.tangent[vi * 3 + 2]!; }
        }
        const normal = normalize3(new float3(nx, ny, nz));
        return { position: new float3(px, py, pz), normal, tangent: hasTangent ? deformTangent(tx, ty, tz, tangent, normal) : tangent, texCrd: v.texCrd };
    });
}

/** Skinning binding for one mesh (joints reference scene-graph nodes). */
export interface SkinDesc {
    boneNodeIDs: number[]; // scene node index per joint
    inverseBind: float4x4[]; // inverse bind matrix per joint
    boneIDs: Uint32Array; // 4 joint indices per vertex (into boneNodeIDs)
    weights: Float32Array; // 4 blend weights per vertex
}

/** Per-joint skinning matrix = jointGlobal · inverseBind (the mesh-node transform
 *  cancels out for glTF/Assimp skinning, so skinned verts land directly in world). */
export function computeSkinMatrices(skin: SkinDesc, globals: float4x4[]): float4x4[] {
    return skin.boneNodeIDs.map((nodeID, j) => mulMat(globals[nodeID]!, skin.inverseBind[j]!));
}

/**
 * Linear-blend-skins bind-pose vertices to world space: position and normal, and the tangent of every
 * vertex that has one (hasVertexTangent). The tangent direction is blended with the upper 3x3 of the skin
 * matrices like Falcor's Skinning.slang does (tangents are surface directions, so they transform with the
 * matrix itself), then re-orthonormalised against the skinned normal (deformTangent). Normals use the same
 * upper 3x3 (not its inverse transpose); this is exact for rotations and uniform scale, which is what
 * skeletons carry.
 */
export function skinVertices(bind: StaticVertex[], skin: SkinDesc, skinMats: float4x4[]): StaticVertex[] {
    return bind.map((v, vi) => {
        let pos = new float3(0, 0, 0);
        let nrm = new float3(0, 0, 0);
        const tangent = v.tangent;
        const hasTangent = hasVertexTangent(tangent);
        let tx = 0, ty = 0, tz = 0;
        for (let k = 0; k < 4; k++) {
            const w = skin.weights[vi * 4 + k]!;
            if (w === 0) continue;
            const M = skinMats[skin.boneIDs[vi * 4 + k]!]!;
            pos = add3(pos, mul3(transformPoint(M, v.position), w));
            nrm = add3(nrm, mul3(transformVector(M, v.normal), w));
            if (hasTangent) {
                // transformVector inlined (row-major float4x4 data, w = 0): no temporaries per joint.
                const m = M.data;
                tx += w * (m[0]! * tangent.x + m[1]! * tangent.y + m[2]! * tangent.z);
                ty += w * (m[4]! * tangent.x + m[5]! * tangent.y + m[6]! * tangent.z);
                tz += w * (m[8]! * tangent.x + m[9]! * tangent.y + m[10]! * tangent.z);
            }
        }
        const normal = normalize3(nrm);
        return { position: pos, normal, tangent: hasTangent ? deformTangent(tx, ty, tz, tangent, normal) : tangent, texCrd: v.texCrd };
    });
}

/**
 * Smallest sine of the angle between a deformed tangent and the deformed normal that still defines a
 * tangent direction. Below it the Gram-Schmidt residual is mostly rounding (float32 vertex data carries
 * ~1e-7 relative error), so deformTangent switches to the deterministic fallback. 1e-3 (~0.06 degrees) is far
 * above that noise and far below any tangent a real deformation produces from an orthogonal bind frame.
 */
export const kMinTangentNormalSine = 1e-3;

/**
 * True when a vertex carries a tangent: StaticVertex stores w = 0 for "no tangent" (and meshes without
 * texture coordinates keep all-zero tangents, TangentSpaceMode "noTexCrds"); such tangents are left as they are.
 */
export function hasVertexTangent(tangent: float4): boolean {
    return tangent.w !== 0 && (tangent.x !== 0 || tangent.y !== 0 || tangent.z !== 0);
}

/**
 * The tangent of a deformed vertex: the deformed direction (x, y, z) made orthogonal to the unit `normal`
 * (Gram-Schmidt) and normalised, with the bind tangent's handedness `bind.w` kept. The sign is not flipped
 * for mirroring deformations (negative determinant): the normal path does not handle mirroring either, and
 * Falcor's Skinning.slang keeps w too. When the direction is (nearly) parallel to the normal or zero, the
 * result is perp_stark(normal), the tangent SceneBuilder invents for degenerate MikkTSpace corners; with a
 * zero normal the bind tangent is returned unchanged.
 */
export function deformTangent(x: number, y: number, z: number, bind: float4, normal: float3): float4 {
    const along = x * normal.x + y * normal.y + z * normal.z;
    const ox = x - along * normal.x, oy = y - along * normal.y, oz = z - along * normal.z;
    const orthogonalSq = ox * ox + oy * oy + oz * oz;
    const lengthSq = x * x + y * y + z * z;
    if (orthogonalSq > kMinTangentNormalSine * kMinTangentNormalSine * lengthSq && orthogonalSq > 0) {
        const inv = 1 / Math.sqrt(orthogonalSq);
        return new float4(ox * inv, oy * inv, oz * inv, bind.w);
    }
    if (normal.x === 0 && normal.y === 0 && normal.z === 0) return bind;
    const [fx, fy, fz] = perpStark(normal);
    return new float4(fx, fy, fz, bind.w);
}

/** Bracketing keyframe indices + interpolation fraction for `t`. */
function findSpan(times: Float32Array, t: number): { i0: number; i1: number; f: number } {
    const n = times.length;
    if (n === 0 || t <= times[0]!) return { i0: 0, i1: 0, f: 0 };
    if (t >= times[n - 1]!) return { i0: n - 1, i1: n - 1, f: 0 };
    let lo = 0;
    let hi = n - 1;
    while (lo + 1 < hi) {
        const mid = (lo + hi) >> 1;
        if (times[mid]! <= t) lo = mid;
        else hi = mid;
    }
    const t0 = times[lo]!;
    const t1 = times[lo + 1]!;
    return { i0: lo, i1: lo + 1, f: t1 > t0 ? (t - t0) / (t1 - t0) : 0 };
}

/**
 * glTF CUBICSPLINE Hermite eval. Output stores 3 blocks per keyframe
 * ([inTangent, value, outTangent], each `C` components); tangents are scaled by
 * the segment duration (glTF spec). Returns the `C`-component interpolated value.
 */
function cubicSplineN(values: Float32Array, times: Float32Array, i0: number, i1: number, f: number, C: number): number[] {
    const val = (k: number, slot: number, c: number) => values[(3 * k + slot) * C + c]!; // slot 0=in,1=value,2=out
    const dt = times[i1]! - times[i0]!;
    if (i0 === i1 || dt <= 0) return Array.from({ length: C }, (_v, c) => val(i0, 1, c));
    const t = f, t2 = t * t, t3 = t2 * t;
    const h00 = 2 * t3 - 3 * t2 + 1;
    const h10 = t3 - 2 * t2 + t;
    const h01 = -2 * t3 + 3 * t2;
    const h11 = t3 - t2;
    return Array.from({ length: C }, (_v, c) => h00 * val(i0, 1, c) + h10 * dt * val(i0, 2, c) + h01 * val(i1, 1, c) + h11 * dt * val(i1, 0, c));
}

function cubicSpline(ch: AnimationChannel, i0: number, i1: number, f: number, C: number): number[] {
    return cubicSplineN(ch.values, ch.times, i0, i1, f, C);
}

// Mirrors Animation.cpp kEpsilonTime (the edge-segment span Linear behavior extrapolates).
const kEpsilonTime = 1e-5;

/**
 * Maps a sample time outside the key range per the channel's infinity behavior
 * (mirrors Animation::calcSampleTime); Linear returns an extrapolation recipe
 * instead (mirrors the isLinearPre/PostInfinity paths in Animation::animate).
 */
function behaviorSampleTime(ch: AnimationChannel, time: number): { time: number; linear?: { from: number; to: number; t: number } } {
    const n = ch.times.length;
    if (n === 0) return { time };
    const t0 = ch.times[0]!;
    const tn = ch.times[n - 1]!;
    if (time >= t0 && time <= tn) return { time };
    const behavior = time < t0 ? (ch.preInfinity ?? AnimationBehavior.Constant) : (ch.postInfinity ?? AnimationBehavior.Constant);
    const duration = tn - t0;
    if (duration <= 0) return { time: t0 };
    switch (behavior) {
        case AnimationBehavior.Linear: {
            if (n < 2) return { time: Math.min(Math.max(time, t0), tn) };
            return time < t0
                ? { time, linear: { from: t0, to: t0 + kEpsilonTime, t: (time - t0) / kEpsilonTime } }
                : { time, linear: { from: tn - kEpsilonTime, to: tn, t: (time - (tn - kEpsilonTime)) / kEpsilonTime } };
        }
        case AnimationBehavior.Cycle: {
            let m = t0 + ((time - t0) % duration);
            if (m < t0) m += duration;
            return { time: m };
        }
        case AnimationBehavior.Oscillate: {
            let off = (time - t0) % (2 * duration);
            if (off < 0) off += 2 * duration;
            if (off > duration) off = 2 * duration - off;
            return { time: t0 + off };
        }
        default:
            return { time: Math.min(Math.max(time, t0), tn) };
    }
}

function sampleVec3At(ch: AnimationChannel, time: number): float3 {
    const { i0, i1, f } = findSpan(ch.times, time);
    if (ch.interp === "CUBICSPLINE") {
        const c = cubicSpline(ch, i0, i1, f, 3);
        return new float3(c[0]!, c[1]!, c[2]!);
    }
    const a = new float3(ch.values[i0 * 3]!, ch.values[i0 * 3 + 1]!, ch.values[i0 * 3 + 2]!);
    if (ch.interp === "STEP" || i0 === i1) return a;
    const b = new float3(ch.values[i1 * 3]!, ch.values[i1 * 3 + 1]!, ch.values[i1 * 3 + 2]!);
    return lerp3(a, b, f);
}

function sampleVec3(ch: AnimationChannel, time: number): float3 {
    const bt = behaviorSampleTime(ch, time);
    if (bt.linear) {
        // Native interpolateLinear with t outside [0,1]: extrapolate the edge slope.
        const a = sampleVec3At(ch, bt.linear.from);
        const b = sampleVec3At(ch, bt.linear.to);
        const t = bt.linear.t;
        return new float3(a.x + (b.x - a.x) * t, a.y + (b.y - a.y) * t, a.z + (b.z - a.z) * t);
    }
    return sampleVec3At(ch, bt.time);
}

function sampleQuatAt(ch: AnimationChannel, time: number): quatf {
    const { i0, i1, f } = findSpan(ch.times, time);
    if (ch.interp === "CUBICSPLINE") {
        const c = cubicSpline(ch, i0, i1, f, 4);
        const len = Math.hypot(c[0]!, c[1]!, c[2]!, c[3]!) || 1; // Hermite output isn't unit-length
        return new quatf(c[0]! / len, c[1]! / len, c[2]! / len, c[3]! / len);
    }
    const a = new quatf(ch.values[i0 * 4]!, ch.values[i0 * 4 + 1]!, ch.values[i0 * 4 + 2]!, ch.values[i0 * 4 + 3]!);
    if (ch.interp === "STEP" || i0 === i1) return a;
    const b = new quatf(ch.values[i1 * 4]!, ch.values[i1 * 4 + 1]!, ch.values[i1 * 4 + 2]!, ch.values[i1 * 4 + 3]!);
    return slerp(a, b, f);
}

function sampleQuat(ch: AnimationChannel, time: number): quatf {
    const bt = behaviorSampleTime(ch, time);
    if (bt.linear) {
        // Native interpolateLinear slerps with the extrapolation factor.
        return slerp(sampleQuatAt(ch, bt.linear.from), sampleQuatAt(ch, bt.linear.to), bt.linear.t);
    }
    return sampleQuatAt(ch, bt.time);
}

/**
 * Per-node animation time quantisation ("on twos/threes"): the node's pose is held for `hold`
 * seconds and then jumps, while unquantised nodes keep animating every frame. `phase` shifts
 * the hold boundaries (seconds, default 0).
 */
export interface TimeQuantization {
    hold: number;
    phase?: number;
}

/** Start of the hold that contains `t`: phase + floor((t - phase) / hold) * hold; `hold <= 0` returns `t` unchanged. */
export function quantizeTime(t: number, q: TimeQuantization): number {
    if (!(q.hold > 0)) return t;
    const phase = q.phase ?? 0;
    // The epsilon keeps t = k * hold (e.g. frame / fps with hold = 2 / fps) in hold k despite float rounding.
    return phase + Math.floor((t - phase) / q.hold + 1e-6) * q.hold;
}

/**
 * Effective quantisation of every node: its own entry, else the nearest quantised ancestor's,
 * else undefined (the node animates at full rate).
 */
export function resolveNodeQuantization(nodes: readonly SceneNode[], q: ReadonlyMap<number, TimeQuantization>): (TimeQuantization | undefined)[] {
    const out: (TimeQuantization | undefined)[] = new Array(nodes.length);
    const done = new Uint8Array(nodes.length);
    const resolve = (i: number): TimeQuantization | undefined => {
        if (done[i]) return out[i];
        const p = nodes[i]!.parent;
        out[i] = q.get(i) ?? (p >= 0 ? resolve(p) : undefined);
        done[i] = 1;
        return out[i];
    };
    for (let i = 0; i < nodes.length; i++) resolve(i);
    return out;
}

/**
 * Every node's global matrix at `time`: animation channels override the bind-pose
 * local TRS component they target; unanimated components keep the bind value. Nodes
 * are composed parents-first (the array is required to be in that order).
 * `nodeTime`, if given, overrides the sample time per animated node (time quantisation);
 * without it every channel samples `time`.
 */
export function evaluateGlobals(anim: SceneAnimations, time: number, nodeTime?: (nodeID: number) => number): float4x4[] {
    const n = anim.nodes.length;
    const locals = anim.nodes.map((nd) => ({ t: nd.t, r: nd.r, s: nd.s }));
    const animated = new Uint8Array(n);
    for (const ch of anim.channels) {
        const t = nodeTime ? nodeTime(ch.nodeID) : time;
        if (ch.path === "transform") {
            if (ch.keyframes && ch.keyframes.getKeyframes().length > 0) {
                const k = ch.keyframes.animate(t);
                locals[ch.nodeID] = { t: k.translation, r: k.rotation, s: k.scaling };
                animated[ch.nodeID] = 1;
            }
            continue;
        }
        animated[ch.nodeID] = 1;
        if (ch.path === "translation") locals[ch.nodeID]!.t = sampleVec3(ch, t);
        else if (ch.path === "scale") locals[ch.nodeID]!.s = sampleVec3(ch, t);
        else locals[ch.nodeID]!.r = sampleQuat(ch, t);
    }
    // Resolve parents-first via memoized recursion (node order isn't guaranteed
    // topological; glTF is a forest so there are no cycles).
    const global: (float4x4 | undefined)[] = new Array(n);
    const resolve = (i: number): float4x4 => {
        const cached = global[i];
        if (cached) return cached;
        const l = locals[i]!;
        const exact = animated[i] ? undefined : anim.nodes[i]!.matrix;
        const localM = exact ?? mulMat(matrixFromTranslation(l.t), mulMat(matrixFromQuat(l.r), matrixFromScaling(l.s)));
        const p = anim.nodes[i]!.parent;
        const g = p >= 0 ? mulMat(resolve(p), localM) : localM;
        global[i] = g;
        return g;
    };
    for (let i = 0; i < n; i++) resolve(i);
    return global as float4x4[];
}
