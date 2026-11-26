import assert from "node:assert/strict";
import { boxProp } from "../physics-scene.mjs";
import { kStepSeconds, stateBytes } from "../physics-replay.mjs";

const kBodies = "Bodies.bodies";
const kJoints = "Bodies.joints";
const kLidCenter = [3.51, 1.432, -1.74];
const kLidArm = -0.206;
const kDrawerCenter = [-2.03, 0.966, 0.66];

function buildRig(props, settings, moving) {
    const graph = {
        passes: [{
            id: "Bodies", type: "RigidBodies",
            params: {
                rotation: true, contactManifold: true, stepSeconds: kStepSeconds, substeps: 8, iterations: 12,
                restitution: 0, friction: 0.4, ...settings,
            },
        }],
        edges: [],
        outputs: [kBodies, kJoints],
    };
    return (instances) => ({
        graph,
        bindings: moving.map((mesh) => ({
            mesh: instances - props.length + mesh,
            output: kBodies,
            stride: 24,
            previous: 4,
            body: 0,
            orientation: [12, 16],
        })),
    });
}

export function jointObservation(frame, fixture) {
    const state = stateBytes(frame, kJoints);
    assert.equal(state.length, 16, "one joint in the DEV recipe");
    const body = stateBytes(frame, kBodies);
    assert.equal(body.length, 96, "one rigid body in the DEV recipe");
    const [x, y, z] = [0, 4, 8].map((offset) => body.readFloatLE(offset));
    let fixtureError;
    if (fixture.kind === "hinge") {
        const [qx, qy, qz, qw] = [48, 52, 56, 60].map((offset) => body.readFloatLE(offset));
        const arm = fixture.localAnchorX;
        const anchor = [
            x + arm * (1 - 2 * (qy * qy + qz * qz)),
            y + arm * 2 * (qx * qy + qz * qw),
            z + arm * 2 * (qx * qz - qy * qw),
        ];
        fixtureError = Math.hypot(...anchor.map((value, axis) => value - fixture.position[axis]));
    } else {
        fixtureError = Math.hypot(y - fixture.position[1], z - fixture.position[2]);
    }
    const observation = {
        fixtureError,
        coordinate: state.readFloatLE(0),
        coordinateSpeed: state.readFloatLE(4),
        anchorError: state.readFloatLE(8),
        motorImpulse: state.readFloatLE(12),
    };
    assert.ok(Object.values(observation).every(Number.isFinite), "finite joint observations");
    return observation;
}

function controls(step, target) {
    return [["Bodies", { kind: "motor", joint: 0, mode: "Position", target }, step]];
}

function compare(before, after, partial, expected, fixture) {
    const summary = [before, partial, after].map((frame) => jointObservation(frame, fixture));
    const [control, weak, correct] = summary;
    assert.ok(control.coordinate < weak.coordinate && weak.coordinate < correct.coordinate,
        "partial opening has to be between untouched and target");
    assert.ok(Math.abs(correct.coordinate - expected) < 0.025, "joint should reach the selected opening");
    assert.ok(summary.every(({ anchorError, fixtureError }) => Math.max(anchorError, fixtureError) < 0.005),
        "the joint must stay attached to its original fixture");
    return { control, partial: weak, target: correct };
}

function bistroLid() {
    const [x, lidY, z] = kLidCenter;
    const tabletop = 1.245;
    const wood = [0.36, 0.19, 0.075];
    const brass = [0.51, 0.29, 0.065];
    const props = [
        boxProp("Cutlery chest bottom", [x, tabletop + 0.018, z], [0.218, 0.018, 0.184], wood),
        boxProp("Cutlery chest left wall", [x, tabletop + 0.091, z - 0.176], [0.218, 0.075, 0.012], wood),
        boxProp("Cutlery chest right wall", [x, tabletop + 0.091, z + 0.176], [0.218, 0.075, 0.012], wood),
        boxProp("Cutlery chest front wall", [x + 0.204, tabletop + 0.091, z], [0.014, 0.075, 0.166], wood),
        boxProp("Cutlery chest back wall", [x - 0.204, tabletop + 0.091, z], [0.014, 0.075, 0.166], wood),
        boxProp("Chest hinged lid", [0, 0, 0], [0.22, 0.017, 0.19], [0.57, 0.32, 0.12]),
        boxProp("Chest lid handle", [0.126, 0.034, 0], [0.020, 0.017, 0.071], brass),
        boxProp("Chest interior liner", [x, tabletop + 0.044, z], [0.186, 0.008, 0.148], [0.15, 0.13, 0.09]),
    ];
    const step = 12;
    const target = 1.1;
    return {
        props,
        lightScale: 0.065,
        sky: [2.8, 2.3, 1.9],
        exposureCompensation: -2.5,
        camera: { origin: [2.42, 1.91, -2.42], target: [3.51, 1.48, -1.74], fov: 37 },
        otherCamera: { origin: [4.64, 1.98, -2.48], target: [3.51, 1.48, -1.74], fov: 38 },
        makePhysics: buildRig(props, {
            floor: tabletop,
            bodies: [{ shape: "box", extent: [0.22, 0.017, 0.19], center: [x, lidY, z], mass: 0.48 }],
            joints: [{
                kind: "Hinge", anchorA: [x + kLidArm, lidY, z], axis: [0, 0, 1], limits: [-0.015, 1.2],
                motor: { mode: "Off", maximumEffort: 3.6 },
            }],
        }, [5, 6]),
        at: step,
        end: 58,
        actions: controls(step, target),
        partialActions: controls(step, 0.62),
        evaluate: (before, after, _followups, partial) => compare(before, after, partial, target, {
            kind: "hinge", localAnchorX: kLidArm, position: [x + kLidArm, lidY, z],
        }),
    };
}

function replicaDrawer() {
    const [x, centerY, z] = kDrawerCenter;
    const counter = 0.859;
    const shell = [0.32, 0.25, 0.17];
    const front = [0.24, 0.39, 0.41];
    const props = [
        boxProp("Drawer case left side", [x, centerY, z - 0.194], [0.218, 0.108, 0.014], shell),
        boxProp("Drawer case right side", [x, centerY, z + 0.194], [0.218, 0.108, 0.014], shell),
        boxProp("Drawer case back", [x - 0.204, centerY, z], [0.014, 0.108, 0.192], shell),
        boxProp("Drawer case top", [x, centerY + 0.102, z], [0.218, 0.012, 0.208], [0.44, 0.34, 0.23]),
        boxProp("Drawer tray", [0, -0.046, 0], [0.183, 0.014, 0.174], [0.47, 0.37, 0.25]),
        boxProp("Drawer teal face", [0.19, 0, 0], [0.017, 0.079, 0.181], front),
        boxProp("Drawer pull", [0.221, 0, 0], [0.017, 0.015, 0.081], [0.45, 0.43, 0.36]),
        boxProp("Drawer tray left", [0, 0, -0.169], [0.185, 0.050, 0.009], front),
        boxProp("Drawer tray right", [0, 0, 0.169], [0.185, 0.050, 0.009], front),
    ];
    const step = 10;
    const limit = 0.26;
    return {
        props,
        lightScale: 0.006,
        sky: [1.2, 1.15, 1.05],
        exposureCompensation: -1.35,
        camera: { origin: [-1.17, 1.34, 0.26], target: [-1.95, 0.98, 0.67], fov: 38 },
        otherCamera: { origin: [-1.13, 1.41, 1.12], target: [-1.95, 0.98, 0.67], fov: 40 },
        makePhysics: buildRig(props, {
            floor: counter,
            bodies: [{ shape: "box", extent: [0.2, 0.077, 0.181], center: [x, centerY, z], mass: 0.9 }],
            joints: [{
                kind: "Slider", anchorA: [x, centerY, z], axis: [1, 0, 0], limits: [0, limit],
                motor: { mode: "Off", maximumEffort: 9 },
            }],
        }, [4, 5, 6, 7, 8]),
        at: step,
        end: 48,
        actions: controls(step, 0.31),
        partialActions: controls(step, 0.15),
        evaluate: (before, after, _followups, partial) =>
            compare(before, after, partial, limit, { kind: "rail", position: kDrawerCenter }),
    };
}

export function jointTemplates(sources) {
    const attached = {
        channel: kBodies, extractor: "fixtureError", units: "m",
        failureRule: { detachedMetres: 0.018, rationale: "A nearly two centimetre gap visibly detaches the moving part." },
    };
    return {
        "bistro-hinged-lid": {
            source: sources.G02,
            title: "打开餐具箱的铰接盖",
            instruction: "从第 12 步开始用马达打开盖子，让盖子保持和箱体相连并停在约 63 度。",
            edit: "timed-actions",
            checks: "核对开盖角度和铰接点的间隙。",
            observations: [
                {
                    channel: kJoints, extractor: "coordinate", units: "rad",
                    failureRule: { minimumOpening: 0.35, rationale: "An opening under about 20 degrees leaves little usable access." },
                },
                {
                    ...attached, fixture: {
                        kind: "hinge", localAnchorX: kLidArm,
                        position: [kLidCenter[0] + kLidArm, kLidCenter[1], kLidCenter[2]],
                    },
                },
            ],
            build: bistroLid,
        },
        "replica-slider-drawer": {
            source: sources.I10,
            title: "把厨房抽屉拉到滑轨止挡",
            instruction: "第 10 步开始沿滑轨拉出抽屉，拉到止挡时保持抽屉不脱轨。",
            edit: "timed-actions",
            checks: "量抽屉沿轨道的行程和它偏离轨道的距离。",
            observations: [
                {
                    channel: kJoints, extractor: "coordinate", units: "m",
                    failureRule: { minimumOpening: 0.075, rationale: "An opening under 7.5 cm leaves too little access to the tray." },
                },
                { ...attached, fixture: { kind: "rail", position: kDrawerCenter } },
            ],
            build: replicaDrawer,
        },
    };
}
