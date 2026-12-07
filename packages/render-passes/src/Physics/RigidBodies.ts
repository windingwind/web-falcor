import {
    ComputePass,
    Properties,
    RenderPass,
    RenderPassReflection,
    ResourceBindFlags,
    registerRenderPass,
    type Buffer,
    type Device,
    type PropertyValue,
    type RenderContext,
    type RenderData,
} from "@web-falcor/falcor";
import { PropertyReader, type Vector3 } from "../Utils/PropertyReader.js";
import { FixedStepTimeline, physicsStepAtTime, type PhysicsStepPass } from "./FixedStepTimeline.js";
import {
    PhysicsActions,
    addPhysicsClockInput,
    boundedPhysicsStep,
    extractActionsProperty,
    parsePhysicsActionsProperty,
    readAction,
    resolvePhysicsStep,
    type PhysicsActionSpec,
} from "./PhysicsActions.js";
import { prepareConvexHull, readConvexHull, type ConvexHullInput } from "./ConvexHull.js";
import {
    kJointObservationBytes,
    packRigidJoints,
    readRigidJointAction,
    readRigidJoints,
    rigidJointCollisionMasks,
    updateRigidJointMotor,
    type RigidJointAction,
} from "./RigidJoints.js";

const kName = "RigidBodies";
const kMaxBodies = 32;
const kContactBytesPerPair = 4 * 64;
const kMaxStaticTriangles = 512;
const kRotatingShader = "RenderPasses/Physics/RotatingRigidBodies.cs.slang";
const kStorage = ResourceBindFlags.UnorderedAccess | ResourceBindFlags.ShaderResource;
const kDefaultBody = { shape: "sphere", extent: [0.25, 0.25, 0.25], center: [0, 1, 0], velocity: [0, 0, 0], mass: 1 };

function readBody(value: unknown) {
    const { shape, ...fields } = readAction(value);
    if (shape !== "sphere" && shape !== "box" && shape !== "hull")
        throw new Error("Each body needs a sphere, box or hull shape.");
    const reader = new PropertyReader(kName, new Properties(fields as Record<string, PropertyValue>));
    const extent = reader.vector3("extent", [0.25, 0.25, 0.25], 0.005, 10);
    const hull = reader.structured<ConvexHullInput | undefined>("hull", undefined, readConvexHull);
    if ((shape === "hull") !== (hull !== undefined))
        throw new Error("A hull-shaped body needs a convex hull mesh.");
    const center = reader.vector3("center", [0, 1, 0], -1000, 1000);
    const velocity = reader.vector3("velocity", [0, 0, 0], -100, 100);
    const angularVelocity = reader.vector3("angularVelocity", [0, 0, 0], -100, 100);
    const orientation = reader.numberList("orientation", [0, 0, 0, 1], -1, 1, 4, 4);
    const length = Math.hypot(...orientation);
    if (length < 1e-6) throw new Error("A body needs a nonzero orientation quaternion.");
    const mass = reader.number("mass", 1, 0, 1000);
    reader.rejectUnknown();
    if (shape === "sphere" && !extent.every((axis) => axis === extent[0]))
        throw new Error("A sphere needs equal extents.");
    if (mass !== 0 && mass < 0.01) throw new Error("A moving body must weigh at least 0.01 kg.");
    return {
        shape,
        extent,
        center,
        velocity,
        mass,
        angularVelocity,
        orientation: orientation.map((axis) => axis / length),
        ...(hull && { hull }),
    };
}

function readStaticTriangles(value: unknown): Vector3[][] {
    if (!Array.isArray(value) || value.length > kMaxStaticTriangles)
        throw new Error("RigidBodies: provide at most 512 static triangles.");
    return value.map((triangle) => {
        if (!Array.isArray(triangle) || triangle.length !== 3)
            throw new Error("RigidBodies: each static triangle needs three world-space vertices.");
        const vertices = triangle.map((vertex) => {
            if (!Array.isArray(vertex) || vertex.length !== 3 ||
                !vertex.every((axis) => typeof axis === "number" && Number.isFinite(axis) && Math.abs(axis) <= 1000))
                throw new Error("RigidBodies: static triangle vertices must be finite metre coordinates in ±1000 m.");
            return vertex.map(Math.fround) as Vector3;
        });
        const [a, b, c] = vertices as [Vector3, Vector3, Vector3];
        const u = b.map((v, axis) => v - a[axis]!);
        const v = c.map((v, axis) => v - a[axis]!);
        const area = Math.hypot(u[1]! * v[2]! - u[2]! * v[1]!,
            u[2]! * v[0]! - u[0]! * v[2]!, u[0]! * v[1]! - u[1]! * v[0]!);
        if (area < 1e-8) throw new Error("RigidBodies: a static triangle is degenerate.");
        return vertices;
    });
}

function readSettings(properties: Properties) {
    const reader = new PropertyReader(kName, properties);
    const bodies = reader.structured("bodies", [readBody(kDefaultBody)], (values: unknown) => {
        if (!Array.isArray(values) || values.length < 1 || values.length > kMaxBodies)
            throw new Error("Provide 1 to 32 bodies.");
        return values.map(readBody);
    });
    const solver = reader.structured<"legacy" | "xpbd">("solver", "legacy", (value) => {
        if (value === "legacy" || value === "xpbd") return value;
        throw new Error("RigidBodies: solver must be legacy or xpbd.");
    });
    const settings = {
        solver,
        bodies,
        joints: readRigidJoints(reader, bodies),
        staticTriangles: reader.structured<Vector3[][]>("staticTriangles", [], readStaticTriangles),
        rotation: reader.boolean("rotation", false),
        contactManifold: reader.boolean("contactManifold", false),
        stepSeconds: reader.number("stepSeconds", 1 / 60, 0.001, 0.05),
        substeps: reader.integer("substeps", 4, 1, 12),
        iterations: reader.integer("iterations", 8, 1, 16),
        floor: reader.number("floor", 0, -1000, 1000),
        gravity: reader.vector3("gravity", [0, -9.81, 0], -100, 100),
        restitution: reader.number("restitution", 0.25, 0, 1),
        friction: reader.number("friction", 0.35, 0, 1),
    };
    reader.rejectUnknown();
    if (settings.contactManifold && !settings.rotation)
        throw new Error("Contact manifolds require rotation.");
    if (settings.solver === "xpbd" && (!settings.rotation || !settings.contactManifold))
        throw new Error("XPBD requires rotating bodies and contact manifolds.");
    if (bodies.some((body) => body.hull) && settings.solver !== "xpbd")
        throw new Error("RigidBodies: a convex hull needs the XPBD solver.");
    if (settings.staticTriangles.length > 0 && settings.solver !== "xpbd")
        throw new Error("RigidBodies: static triangle meshes require XPBD.");
    if (settings.staticTriangles.length > 0 && bodies.some((body) => body.mass > 0 && body.shape !== "sphere"))
        throw new Error("RigidBodies: only moving spheres can currently collide with static triangles.");
    if (settings.joints.length > 0 && !settings.contactManifold)
        throw new Error("Rigid joints require rotation and contact manifolds.");
    return settings;
}

type RigidAction = { kind: "impulse"; body: number; momentum: Vector3; arm: Vector3 } | RigidJointAction;
type JointBuffers = { parameters: Buffer; masks: Buffer; impulses: Buffer; observations: Buffer };
type HullBuffers = { vertices: Buffer; faces: Buffer; edges: Buffer };

function buildRigidState(settings: ReturnType<typeof readSettings>) {
    const { bodies, joints, staticTriangles } = settings;
    const mStaticTriangles = new Float32Array(staticTriangles.flatMap((triangle) =>
        triangle.flatMap((vertex) => [...vertex, 0])));
    const mInitialJoints = packRigidJoints(joints, bodies);
    const mActiveJoints = mInitialJoints.slice(0);
    const mJointMasks = rigidJointCollisionMasks(joints, bodies.length);
    const mInitial = new Float32Array(
        bodies.flatMap(({ center, velocity, mass, angularVelocity, orientation }) => {
            const linear = [...center, 1, ...center, 1, ...(mass > 0 ? velocity : [0, 0, 0]), 0];
            if (!settings.rotation) return linear;
            return [...linear, ...orientation, ...orientation, ...(mass > 0 ? angularVelocity : [0, 0, 0]), 0];
        }),
    );
    const vertices: number[] = [];
    const faces: number[] = [];
    const edges: number[] = [];
    const hullsEnabled = bodies.some((body) => body.hull);
    const mShapes = new Float32Array(bodies.flatMap((body) => {
        const invMass = body.mass === 0 ? 0 : 1 / body.mass;
        const [x, y, z] = body.extent;
        const sphere = body.shape === "sphere";
        const rotational = sphere
            ? Array<number>(3).fill((2.5 * invMass) / (x * x))
            : [y * y + z * z, x * x + z * z, x * x + y * y].map((sum) => (3 * invMass) / sum);
        if (!body.hull)
            return [x, y, z, Number(sphere), invMass, ...rotational,
                ...(hullsEnabled ? Array<number>(32).fill(0) : [])];

        const hull = prepareConvexHull(body.hull, body.mass);
        const firstVertex = vertices.length / 4;
        const firstFace = faces.length / 4;
        const firstEdge = edges.length / 2;
        for (const vertex of hull.vertices) vertices.push(...vertex, 0);
        for (const face of hull.faces) faces.push(...face.map((v) => v + firstVertex), 0);
        for (const edge of hull.edges) edges.push(...edge.map((v) => v + firstVertex));
        return [
            ...hull.extent, 2, invMass, 0, 0, 0,
            firstVertex, hull.vertices.length, firstFace, hull.faces.length,
            firstEdge, hull.edges.length, 0, 0,
            ...hull.inverseInertia.flatMap((row) => [...row, 0]),
            ...hull.inertia.flatMap((row) => [...row, 0]),
        ];
    }));
    const mHullGeometry = hullsEnabled
        ? { vertices: new Float32Array(vertices), faces: new Uint32Array(faces), edges: new Uint32Array(edges) }
        : undefined;
    return { mStaticTriangles, mInitialJoints, mActiveJoints, mJointMasks, mInitial, mShapes, mHullGeometry };
}

/** Ordered contacts in one GPU invocation, with an optional oriented-body solver. */
export class RigidBodies extends RenderPass implements PhysicsStepPass {
    private mSettings: ReturnType<typeof readSettings>;
    private readonly mTimeline = new FixedStepTimeline();
    private readonly mActions = new PhysicsActions<RigidAction>(this.mTimeline);
    private mPropertyActions: PhysicsActionSpec[] = [];
    private mShapes: Float32Array;
    private mStaticTriangles: Float32Array;
    private mHullGeometry?: { vertices: Float32Array; faces: Uint32Array; edges: Uint32Array };
    private mInitial: Float32Array;
    private mInitialJoints: ArrayBuffer;
    private mJointMasks: Uint32Array;
    private mActiveJoints: ArrayBuffer;
    private mJointPublish?: ComputePass;
    private mState: Buffer | undefined;
    private mIntegrate: ComputePass | undefined;
    private mStep = 0;

    constructor(device: Device, properties: Properties) {
        super(device);
        const { hasActions, actionsRaw, rest } = extractActionsProperty(properties);
        this.mSettings = readSettings(rest);
        const state = buildRigidState(this.mSettings);
        this.mStaticTriangles = state.mStaticTriangles;
        this.mInitialJoints = state.mInitialJoints;
        this.mActiveJoints = state.mActiveJoints;
        this.mJointMasks = state.mJointMasks;
        this.mInitial = state.mInitial;
        this.mShapes = state.mShapes;
        this.mHullGeometry = state.mHullGeometry;
        if (hasActions) {
            const parsed = parsePhysicsActionsProperty(kName, actionsRaw, (v) => this.parseActionValue(v, this.mSettings));
            this.mPropertyActions = parsed.specs;
            this.mActions.replaceAll(parsed.entries);
        }
    }

    private parseActionValue(value: unknown, cfg: ReturnType<typeof readSettings>): RigidAction {
        const { kind, ...fields } = readAction(value);
        const reader = new PropertyReader(kName, new Properties(fields as Record<string, PropertyValue>));
        if (kind === "motor") {
            if (fields.mode === undefined || fields.target === undefined)
                throw new Error("RigidBodies: motor actions require mode and target.");
            return readRigidJointAction(reader, cfg.joints);
        }
        if (kind !== "impulse" || fields.body === undefined || fields.momentum === undefined) {
            throw new Error("RigidBodies: provide the body index and momentum for an impulse.");
        }
        const body = reader.integer("body", 0, 0, cfg.bodies.length - 1);
        if (cfg.bodies[body]!.mass === 0) throw new Error("Cannot apply an impulse to a static body.");
        const momentum = reader.vector3("momentum", [0, 0, 0], -100, 100);
        const arm = cfg.rotation ? reader.vector3("arm", [0, 0, 0], -10, 10) : ([0, 0, 0] as Vector3);
        reader.rejectUnknown();
        return { kind, body, momentum, arm };
    }

    override getProperties(): Properties {
        const { joints, solver, staticTriangles, ...legacy } = this.mSettings;
        const settings = solver === "legacy" ? legacy : { ...legacy, solver };
        return new Properties(structuredClone({
            ...settings,
            ...(joints.length > 0 && { joints }),
            ...(staticTriangles.length > 0 && { staticTriangles }),
            ...(this.mPropertyActions.length > 0 && { actions: this.mPropertyActions }),
        }) as unknown as Record<string, PropertyValue>);
    }

    override setProperties(properties: Properties): void {
        const { hasActions, actionsRaw, rest } = extractActionsProperty(properties);
        const { actions: _prevActions, ...curRest } = this.getProperties().toJSON();
        const next = readSettings(new Properties({ ...curRest, ...rest.toJSON() }));
        const state = buildRigidState(next);
        const parsedActions = hasActions
            ? parsePhysicsActionsProperty(kName, actionsRaw, (v) => this.parseActionValue(v, next))
            : null;
        this.mSettings = next;
        this.mStaticTriangles = state.mStaticTriangles;
        this.mInitialJoints = state.mInitialJoints;
        this.mActiveJoints = state.mActiveJoints;
        this.mJointMasks = state.mJointMasks;
        this.mInitial = state.mInitial;
        this.mShapes = state.mShapes;
        this.mHullGeometry = state.mHullGeometry;
        if (parsedActions) {
            this.mPropertyActions = parsedActions.specs;
            this.mActions.replaceAll(parsedActions.entries);
        }
        this.mState = undefined;
        this.mIntegrate = undefined;
        this.mJointPublish = undefined;
        this.mTimeline.invalidate();
        this.requestRecompile();
    }

    schedulePhysicsAction(step: number, value: unknown): void {
        this.mActions.add(step, this.parseActionValue(value, this.mSettings));
    }

    get physicsStepSeconds(): number {
        return this.mSettings.stepSeconds;
    }

    setPhysicsStep(step: number): void {
        this.mStep = boundedPhysicsStep(step);
    }

    setTime(time: number): void {
        this.setPhysicsStep(physicsStepAtTime(time, this.mSettings.stepSeconds));
    }

    temporalState() {
        return { step: this.mTimeline.completedStep, bodies: this.mSettings.bodies.length };
    }

    override reflect(): RenderPassReflection {
        const reflection = new RenderPassReflection();
        addPhysicsClockInput(reflection);
        reflection
            .addOutput("bodies", "Current and previous rigid poses and velocities")
            .rawBuffer(this.mInitial.byteLength)
            .bindFlags(kStorage);
        reflection
            .addInternal("shapes", "Fixed collider shapes and masses")
            .rawBuffer(this.mShapes.byteLength)
            .bindFlags(kStorage);
        if (this.mSettings.contactManifold)
            reflection
                .addInternal("contacts", "Contact points and previously accumulated impulses")
                .rawBuffer(kContactBytesPerPair * this.mSettings.bodies.length ** 2)
                .bindFlags(kStorage);
        if (this.mHullGeometry) {
            for (const [name, array] of Object.entries(this.mHullGeometry))
                reflection.addInternal("hull" + name, "Convex hull " + name)
                    .rawBuffer(array.byteLength).bindFlags(ResourceBindFlags.ShaderResource);
        }
        if (this.mStaticTriangles.length > 0)
            reflection.addInternal("staticTriangles", "World-space static collision mesh")
                .rawBuffer(this.mStaticTriangles.byteLength).bindFlags(ResourceBindFlags.ShaderResource);
        const jointCount = this.mSettings.joints.length;
        if (jointCount > 0) {
            const summaryBytes = jointCount * kJointObservationBytes;
            reflection.addOutput("joints", "Joint coordinate, rate, anchor error and motor impulse")
                .rawBuffer(summaryBytes).bindFlags(kStorage);
            reflection.addInternal("jointParameters", "Joint endpoint frames, springs, stops and drives")
                .rawBuffer(this.mInitialJoints.byteLength).bindFlags(ResourceBindFlags.ShaderResource);
            reflection.addInternal("jointMasks", "Body pairs excluded from collisions by joints")
                .rawBuffer(this.mJointMasks.byteLength).bindFlags(ResourceBindFlags.ShaderResource);
            reflection.addInternal("jointImpulses", "Accumulated limit, motor and spring impulses")
                .rawBuffer(summaryBytes).bindFlags(kStorage);
        }
        return reflection;
    }

    override execute(context: RenderContext, data: RenderData): void {
        const state = data.getBuffer("bodies");
        const shapes = data.getBuffer("shapes");
        if (!state || !shapes) return;
        const hulls = this.mHullGeometry ? {
            vertices: data.getBuffer("hullvertices")!,
            faces: data.getBuffer("hullfaces")!,
            edges: data.getBuffer("hulledges")!,
        } : undefined;
        const staticTriangles = this.mStaticTriangles.length ? data.getBuffer("staticTriangles") : undefined;
        if (this.mStaticTriangles.length && !staticTriangles) throw new Error("Missing static collision mesh.");
        const joints: JointBuffers | undefined = this.mSettings.joints.length > 0
            ? {
                parameters: data.getBuffer("jointParameters")!,
                masks: data.getBuffer("jointMasks")!,
                impulses: data.getBuffer("jointImpulses")!,
                observations: data.getBuffer("joints")!,
            }
            : undefined;
        if (this.mState !== state) {
            this.mState = state;
            this.mTimeline.invalidate();
            shapes.setBlob(this.mShapes);
            staticTriangles?.setBlob(this.mStaticTriangles);
            if (hulls) {
                const geometry = this.mHullGeometry!;
                hulls.vertices.setBlob(geometry.vertices);
                hulls.faces.setBlob(geometry.faces);
                hulls.edges.setBlob(geometry.edges);
            }
            joints?.masks.setBlob(this.mJointMasks);
        }
        const contacts = this.mSettings.contactManifold ? data.getBuffer("contacts") : undefined;
        if (this.mSettings.contactManifold && !contacts) throw new Error("Missing rigid contact cache.");
        const targetStep = resolvePhysicsStep(data, kName, this.mStep, this.mSettings.stepSeconds);
        this.mTimeline.advanceTo(
            targetStep,
            () => {
                state.setBlob(this.mInitial);
                if (contacts) context.clearBuffer(contacts);
                if (joints) {
                    this.mActiveJoints = this.mInitialJoints.slice(0);
                    joints.parameters.setBlob(this.mActiveJoints);
                    context.clearBuffer(joints.impulses);
                    this.publishJoints(context, state, joints);
                }
            },
            (step) => {
                this.integrate(context, state, shapes, contacts, staticTriangles, hulls, joints, step);
                if (joints) this.publishJoints(context, state, joints);
            },
        );
    }

    private publishJoints(context: RenderContext, state: Buffer, buffers: JointBuffers): void {
        this.mJointPublish ??= ComputePass.create(this.device, {
            path: kRotatingShader,
            csEntry: "publishJoints",
            defines: { JOLT_CONTACTS: 1, RIGID_JOINTS: 1 },
        });
        const root = this.mJointPublish.getRootVar();
        root["gBodies"] = state;
        root["gJoints"] = buffers.parameters;
        root["gJointImpulse"] = buffers.impulses;
        root["gJointObservations"] = buffers.observations;
        root["CB"]!["gJointCount"] = this.mSettings.joints.length;
        this.mJointPublish.execute(context, this.mSettings.joints.length);
    }

    private integrate(
        context: RenderContext,
        state: Buffer,
        shapes: Buffer,
        contacts: Buffer | undefined,
        staticTriangles: Buffer | undefined,
        hulls: HullBuffers | undefined,
        joints: JointBuffers | undefined,
        step: number,
    ): void {
        const s = this.mSettings;
        const actions = this.mActions.at(step);
        const pass = (this.mIntegrate ??= ComputePass.create(this.device, {
            path: s.rotation
                ? kRotatingShader
                : "RenderPasses/Physics/RigidBodies.cs.slang",
            csEntry: "integrate",
            defines: {
                JOLT_CONTACTS: Number(s.contactManifold),
                ...(s.solver === "xpbd" && { XPBD_CONTACTS: 1 }),
                ...(staticTriangles && { STATIC_MESH_CONTACTS: 1 }),
                ...(hulls && { HULL_CONTACTS: 1 }),
                ...(joints && { RIGID_JOINTS: 1 }),
            },
        }));
        const root = pass.getRootVar();
        root["gShapes"] = shapes;
        root["gBodies"] = state;
        if (contacts) root["gContacts"] = contacts;
        const cb = root["CB"]!;
        if (hulls) {
            root["gHullVertices"] = hulls.vertices;
            root["gHullFaces"] = hulls.faces;
            root["gHullEdges"] = hulls.edges;
        }
        if (staticTriangles) {
            root["gStaticTriangles"] = staticTriangles;
            cb["gTriangleCount"] = s.staticTriangles.length;
        }
        if (joints) {
            root["gJoints"] = joints.parameters;
            root["gJointCollisionMasks"] = joints.masks;
            root["gJointImpulse"] = joints.impulses;
            cb["gJointCount"] = s.joints.length;
        }
        cb["gCount"] = s.bodies.length;
        cb["gGravity"] = s.gravity;
        cb["gFloor"] = s.floor;
        cb["gRestitution"] = s.restitution;
        cb["gFriction"] = s.friction;
        // Dispatch queued impulses in submission order; zero substeps change only the selected velocity.
        cb["gSubsteps"] = 0;
        cb["gIterations"] = 0;
        cb["gDt"] = 0;
        let motorsChanged = false;
        for (const action of actions) {
            if (action.kind === "motor") {
                updateRigidJointMotor(this.mActiveJoints, action);
                motorsChanged = true;
                continue;
            }
            cb["gImpulseBody"] = action.body;
            cb["gImpulse"] = action.momentum;
            if (s.rotation) cb["gArm"] = action.arm;
            pass.execute(context, 1);
        }
        if (motorsChanged) joints!.parameters.setBlob(this.mActiveJoints);
        if (s.rotation) cb["gArm"] = [0, 0, 0];
        cb["gImpulseBody"] = 0xffffffff;
        cb["gImpulse"] = [0, 0, 0];
        cb["gSubsteps"] = s.substeps;
        cb["gIterations"] = s.iterations;
        cb["gDt"] = s.stepSeconds;
        pass.execute(context, 1);
    }
}

registerRenderPass(kName, (device, properties) => new RigidBodies(device, properties), {
    desc: "Ordered sphere and box dynamics with timed impulses and optional joints",
});
