import { Properties, conjugateQuat, cross, float3, quatf, rotateVector, type PropertyValue } from "@web-falcor/falcor";
import { PropertyReader, type Vector3 } from "../Utils/PropertyReader.js";
import { readAction } from "./PhysicsActions.js";

const kName = "RigidBodies joint";
export const kMaxJoints = 32;
export const kJointParameterBytes = 160;
export const kJointObservationBytes = 16;

// These values are part of the joint-buffer layout read by RigidJointSolve.slangh.
enum JointKind {
    Ball = 0,
    Hinge = 1,
    Slider = 2,
    Spring = 3,
}

export enum JointMotorMode {
    Off = 0,
    Position = 1,
    Velocity = 2,
}

type Motor = {
    mode: "Off" | "Position" | "Velocity";
    target: number;
    maximumEffort: number;
};

type JointBase = {
    bodyA: number;
    bodyB: number;
    anchorA: Vector3;
    anchorB: Vector3;
    collideConnected: boolean;
};

type Joint = JointBase & (
    | { kind: "Ball" }
    | { kind: "Hinge" | "Slider"; axis: Vector3; limits?: [number, number]; motor?: Motor }
    | { kind: "Spring"; restLength: number; stiffness: number; damping: number }
);

type JointBody = { center: Vector3; orientation: number[]; mass: number };
type Quaternion = [number, number, number, number];

function normalize(v: Vector3): Vector3 {
    const length = Math.hypot(...v);
    if (length < 1e-6) throw new Error("The joint axis must have nonzero length.");
    return [v[0] / length, v[1] / length, v[2] / length];
}

function subtract(a: Vector3, b: Vector3): Vector3 {
    return [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
}

function inverseRotate(q: Quaternion, v: Vector3): Vector3 {
    return rotateVector(conjugateQuat(new quatf(...q)), new float3(...v)).toArray();
}

function readMotor(value: unknown): Motor {
    const reader = new PropertyReader(kName, new Properties(readAction(value) as Record<string, PropertyValue>));
    const mode = reader.enumeration("mode", JointMotorMode.Off, JointMotorMode);
    const target = reader.number("target", 0, -40, 40);
    const maximumEffort = reader.number("maximumEffort", 10, 0, 10000);
    reader.rejectUnknown();
    return { mode: JointMotorMode[mode] as Motor["mode"], target, maximumEffort };
}

function readJoint(value: unknown, bodies: readonly JointBody[]): Joint {
    const reader = new PropertyReader(kName, new Properties(readAction(value) as Record<string, PropertyValue>));
    const kind = reader.enumeration("kind", JointKind.Ball, JointKind);
    const bodyA = reader.integer("bodyA", -1, -1, bodies.length - 1);
    const bodyB = reader.integer("bodyB", 0, 0, bodies.length - 1);
    if (bodyA === bodyB || (!(bodies[bodyA]?.mass ?? 0) && !bodies[bodyB]!.mass))
        throw new Error("A joint needs two distinct endpoints, including at least one movable body.");
    const anchorA = reader.vector3("anchorA", bodies[bodyB]!.center, -1000, 1000);
    const anchorB = reader.vector3("anchorB", anchorA, -1000, 1000);
    const collideConnected = reader.boolean("collideConnected", false);
    const base = { bodyA, bodyB, anchorA, anchorB, collideConnected };
    let joint: Joint;
    if (kind === JointKind.Ball) {
        joint = { ...base, kind: "Ball" };
    } else if (kind === JointKind.Spring) {
        const restLength = reader.number("restLength", Math.hypot(...subtract(anchorB, anchorA)), 0, 40);
        const stiffness = reader.number("stiffness", 80, 0.1, 30000);
        const damping = reader.number("damping", 2, 0, 1500);
        joint = { ...base, kind: "Spring", restLength, stiffness, damping };
    } else {
        const axis = normalize(reader.vector3("axis", [0, 1, 0], -1, 1));
        const cap = kind === JointKind.Hinge ? Math.PI : 40;
        const limits = reader.structured<[number, number] | undefined>("limits", undefined, (value) => {
            if (!Array.isArray(value) || value.length !== 2 ||
                !value.every((v) => typeof v === "number" && Number.isFinite(v) && Math.abs(v) <= cap) ||
                value[0] > value[1]) {
                throw new Error(`Expected ascending minimum and maximum between ${-cap} and ${cap}.`);
            }
            return [value[0], value[1]];
        });
        const motor = reader.structured<Motor | undefined>("motor", undefined, readMotor);
        joint = { ...base, kind: kind === JointKind.Hinge ? "Hinge" : "Slider", axis, limits, motor };
    }
    reader.rejectUnknown();
    return joint;
}

export function readRigidJoints(reader: PropertyReader, bodies: readonly JointBody[]): Joint[] {
    return reader.structured<Joint[]>("joints", [], (values) => {
        if (!Array.isArray(values) || values.length > kMaxJoints) throw new Error("Provide up to 32 joints.");
        return values.map((value) => readJoint(value, bodies));
    });
}

export function packRigidJoints(joints: readonly Joint[], bodies: readonly JointBody[]): ArrayBuffer {
    const bytes = new ArrayBuffer(kJointParameterBytes * joints.length);
    const words = new Uint32Array(bytes);
    const floats = new Float32Array(bytes);
    joints.forEach((joint, id) => {
        const first = id * (kJointParameterBytes / 4);
        const a = bodies[joint.bodyA];
        const b = bodies[joint.bodyB]!;
        const qa = (a?.orientation ?? [0, 0, 0, 1]) as Quaternion;
        const qb = b.orientation as Quaternion;
        const axis: Vector3 = "axis" in joint ? joint.axis : [0, 1, 0];
        const reference = normalize(cross(new float3(...axis), Math.abs(axis[0]) < 0.8 ? new float3(1, 0, 0) : new float3(0, 1, 0)).toArray());
        const motor = "motor" in joint ? joint.motor : undefined;
        const limits = "limits" in joint ? joint.limits : undefined;
        words.set([
            joint.bodyA >>> 0, joint.bodyB, JointKind[joint.kind],
            motor ? JointMotorMode[motor.mode] : JointMotorMode.Off,
        ], first);
        floats.set(inverseRotate(qa, a ? subtract(joint.anchorA, a.center) : joint.anchorA), first + 4);
        floats.set(inverseRotate(qb, subtract(joint.anchorB, b.center)), first + 8);
        floats.set(inverseRotate(qa, axis), first + 12);
        floats.set(inverseRotate(qb, axis), first + 16);
        floats.set(inverseRotate(qa, reference), first + 20);
        floats.set(inverseRotate(qb, reference), first + 24);
        if (limits) floats.set([...limits, 1], first + 28);
        if (joint.kind === "Spring") floats.set([joint.restLength, joint.stiffness, joint.damping], first + 32);
        if (motor) floats.set([motor.target, motor.maximumEffort], first + 36);
    });
    return bytes;
}

export function rigidJointCollisionMasks(joints: readonly Joint[], bodyCount: number): Uint32Array {
    const masks = new Uint32Array(bodyCount);
    for (const { bodyA, bodyB, collideConnected } of joints) {
        if (bodyA === -1 || collideConnected) continue;
        masks[bodyA] = (masks[bodyA]! | (1 << bodyB)) >>> 0;
        masks[bodyB] = (masks[bodyB]! | (1 << bodyA)) >>> 0;
    }
    return masks;
}

export type RigidJointAction = { kind: "motor"; joint: number; mode: JointMotorMode; target: number };

export function readRigidJointAction(reader: PropertyReader, joints: readonly Joint[]): RigidJointAction {
    const joint = reader.integer("joint", -1, 0, Math.max(0, joints.length - 1));
    const config = joints[joint];
    if (!config || !("motor" in config) || !config.motor)
        throw new Error("Motor actions require a hinge or slider with a configured motor.");
    const target = reader.number("target", config.motor.target, -40, 40);
    const mode = reader.enumeration("mode", JointMotorMode[config.motor.mode], JointMotorMode);
    reader.rejectUnknown();
    return { kind: "motor", joint, mode, target };
}

export function updateRigidJointMotor(bytes: ArrayBuffer, { joint, mode, target }: RigidJointAction): void {
    const first = joint * (kJointParameterBytes / 4);
    new Uint32Array(bytes)[first + 3] = mode;
    new Float32Array(bytes)[first + 36] = target;
}
