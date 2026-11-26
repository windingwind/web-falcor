import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { bistroDemo, revolve } from "../bistro-physics.mjs";
import { boxProp } from "../physics-scene.mjs";
import { kStepSeconds, stateBytes } from "../physics-replay.mjs";

import { smokeTemplates } from "./smoke-templates.mjs";
import { jointTemplates } from "./joint-templates.mjs";

const sources = JSON.parse(readFileSync(new URL("./scenes.json", import.meta.url), "utf8"));
const kitchenLight = { lightScale: 0.006, sky: [1.2, 1.15, 1.05], exposureCompensation: -1.5 };
const bistroLight = { lightScale: 0.065, sky: [2.8, 2.3, 1.9], exposureCompensation: -2.7 };

function rigidGraph(params, name = "Bodies", type = "RigidBodies") {
    return { passes: [{ id: name, type, params }], edges: [], outputs: [name + ".bodies"] };
}

function bodyGraph(params, props, actors, { name = "Bodies", type = "RigidBodies", rotating = true } = {}) {
    const graph = rigidGraph(params, name, type);
    return (instances) => ({
        graph,
        bindings: actors.map(([prop, body]) => ({
            mesh: instances - props.length + prop,
            output: graph.outputs[0],
            stride: rotating ? 24 : 12,
            previous: 4,
            body,
            ...(rotating ? { orientation: [12, 16] } : {}),
        })),
    });
}

function rigidSettings(bodies, floor, friction) {
    return {
        bodies,
        floor,
        friction,
        restitution: 0.06,
        rotation: true,
        contactManifold: true,
        stepSeconds: kStepSeconds,
        substeps: 6,
        iterations: 10,
    };
}

function rigidPosition(sample, actor) {
    const bytes = stateBytes(sample, "Bodies.bodies");
    return [0, 4, 8].map((axis) => bytes.readFloatLE(96 * actor + axis));
}

function mergeProp(name, parts, color) {
    const positions = [],
        indices = [];
    for (const part of parts) {
        const base = positions.length / 3;
        positions.push(...part.positions);
        indices.push(...part.indices.map((index) => index + base));
    }
    return { name, positions: Float32Array.from(positions), indices: Uint32Array.from(indices), color };
}

function chair() {
    const foot = 0.405;
    const frame = [
        boxProp("Wooden seat", [0, -0.12, 0], [0.27, 0.033, 0.26], []),
        boxProp("Backrest top", [0, 0.42, 0.22], [0.27, 0.05, 0.025], []),
        boxProp("Backrest lower", [0, 0.15, 0.22], [0.26, 0.042, 0.022], []),
    ];
    for (const x of [-0.23, 0.23]) {
        frame.push(boxProp("Back leg", [x, -0.04, 0.22], [0.029, 0.51, 0.024], []));
        frame.push(boxProp("Front leg", [x, -0.35, -0.21], [0.027, 0.22, 0.025], []));
    }
    const props = [
        mergeProp("Live bistro chair frame", frame, [0.36, 0.17, 0.075]),
        boxProp("Ochre bistro seat pad", [0, -0.071, 0], [0.247, 0.018, 0.229], [0.73, 0.34, 0.08]),
    ];
    const extent = [0.27, 0.57, 0.265];
    const center = [3.14, foot + extent[1] + 0.003, -0.74];
    const body = { shape: "box", extent, center, mass: 3.6 };
    const rig = (velocity) =>
        bodyGraph(rigidSettings([{ ...body, velocity }], foot, 0.29), props, [
            [0, 0],
            [1, 0],
        ]);
    return {
        ...bistroLight,
        props,
        removeActors: /__2390$/,
        camera: { origin: [1.86, 1.71, 0.13], target: [3.12, 1.01, -0.48], fov: 56 },
        otherCamera: { origin: [4.53, 1.55, 0.13], target: [3.15, 0.9, -0.44], fov: 48 },
        makePhysics: rig([0, 0, 1.68]),
        makeControlPhysics: rig([0, 0, 0]),
        at: 1,
        end: 23,
        evaluate(before, after) {
            const travel = rigidPosition(after, 0)[2] - rigidPosition(before, 0)[2];
            assert.ok(travel > 0.23, `the chair should slide toward the aisle: ${travel}`);
            return { chairTravelMetres: travel };
        },
    };
}

function cups() {
    const floor = 0.859;
    const profile = [
        [-0.078, 0],
        [-0.078, 0.061],
        [-0.068, 0.065],
        [0.074, 0.077],
        [0.081, 0.076],
        [0.081, 0.067],
        [-0.059, 0.054],
        [-0.059, 0],
    ];
    const props = [
        revolve("Coral ceramic cup", profile, [0.71, 0.09, 0.045], 0.32),
        revolve("Teal ceramic cup", profile, [0.036, 0.5, 0.5], 0.28),
    ];
    const body = (z) => ({
        shape: "box",
        extent: [0.071, 0.081, 0.071],
        center: [-2.035, floor + 0.083, z],
        mass: 0.32,
    });
    const settings = rigidSettings([body(0.47), body(0.7)], floor, 0.43);
    return {
        ...kitchenLight,
        props,
        camera: { origin: [-1.18, 1.32, 0.28], target: [-2.05, 0.94, 0.66], fov: 48 },
        otherCamera: { origin: [-1.24, 1.41, 1.25], target: [-2.05, 0.94, 0.68], fov: 49 },
        makePhysics: bodyGraph(settings, props, [
            [0, 0],
            [1, 1],
        ]),
        at: 8,
        end: 19,
        actions: [["Bodies", { kind: "impulse", body: 0, momentum: [0, 0, 0.57], arm: [0, 0.035, 0] }]],
        evaluate(before, after) {
            const secondCupTravel = rigidPosition(after, 1)[2] - rigidPosition(before, 1)[2];
            assert.ok(secondCupTravel > 0.035, `the second cup should receive the push: ${secondCupTravel}`);
            return { secondCupTravelMetres: secondCupTravel };
        },
    };
}

function carton() {
    const tabletop = 0.758;
    const extent = [0.125, 0.115, 0.135];
    const props = [
        boxProp("Ochre delivery carton", [0, 0, 0], extent, [0.68, 0.38, 0.14]),
        boxProp("Carton paper tape", [0.015, 0.115, 0], [0.026, 0.0015, 0.136], [0.83, 0.72, 0.49]),
        boxProp("White carton label", [0.125, 0.008, 0], [0.0015, 0.058, 0.069], [0.86, 0.85, 0.78]),
    ];
    const bodies = [
        { shape: "box", extent, center: [-1.835, tabletop + extent[1] + 0.002, 3.03], mass: 0.8 },
        { shape: "box", extent: [0.412, 0.044, 0.67], center: [-2.062, tabletop - 0.044, 3.184], mass: 0 },
    ];
    return {
        ...kitchenLight,
        props,
        camera: { origin: [-0.4, 1.4, 2.21], target: [-1.61, 0.56, 3.03], fov: 50 },
        otherCamera: { origin: [-0.8, 1.25, 3.92], target: [-1.61, 0.61, 3.05], fov: 50 },
        makePhysics: bodyGraph(rigidSettings(bodies, 0.018, 0.34), props, [
            [0, 0],
            [1, 0],
            [2, 0],
        ]),
        at: 7,
        end: 26,
        actions: [["Bodies", { kind: "impulse", body: 0, momentum: [1.47, 0, 0], arm: [0, 0.042, 0] }]],
        evaluate(before, after) {
            const base = rigidPosition(before, 0),
                fallen = rigidPosition(after, 0);
            const drop = base[1] - fallen[1];
            assert.ok(fallen[0] > -1.53 && drop > 0.15, `carton has to clear the platform and fall: ${fallen}`);
            return { dropMetres: drop, outwardsMetres: fallen[0] - base[0] };
        },
    };
}

function sink() {
    const low = [-2.329, 0.756, 0.992],
        high = [-2.023, 0.855, 1.365],
        gate = -2.193;
    const water = {
        width: 4,
        height: 3,
        depth: 9,
        spacing: 0.027,
        smoothing: 0.064,
        restDensity: 5.5,
        pressure: 380,
        dfsph: true,
        substeps: 2,
        low,
        high,
        gateX: gate,
        viscosity: 4,
        origin: [-2.314, 0.771, 1.028],
    };
    const surface = {
        x: 17,
        y: 7,
        z: 18,
        origin: [-2.35, 0.732, 0.972],
        cellSize: [0.021, 0.021, 0.024],
        radius: 0.064,
        iso: 0.22,
        splashsurf: true,
        meshReconstruction: true,
        featureMinWeight: 0.42,
    };
    const vertexCount = surface.x * surface.y * surface.z * 15;
    const positions = new Float32Array(vertexCount * 3);
    for (let i = 0; i < vertexCount; i++) {
        const cell = Math.floor(i / 15);
        positions.set(
            [
                surface.origin[0] + (cell % surface.x) * surface.cellSize[0] + (i % 15) * 0.0003,
                surface.origin[1] +
                    (Math.floor(cell / surface.x) % surface.y) * surface.cellSize[1] +
                    (i % 3 === 1 ? 0.003 : 0),
                surface.origin[2] +
                    Math.floor(cell / (surface.x * surface.y)) * surface.cellSize[2] +
                    (i % 3 === 2 ? 0.003 : 0),
            ],
            i * 3,
        );
    }
    const props = [
        boxProp("Removable sink divider", [0, 0, 0], [0.008, 0.039, 0.176], [0.21, 0.29, 0.33]),
        {
            name: "Live water in ReplicaCAD basin",
            positions,
            indices: Uint32Array.from({ length: vertexCount }, (_, i) => i),
            color: [0.028, 0.31, 0.43],
            metallic: 0.18,
            roughness: 0.2,
        },
    ];
    const positionsName = "Water.particles",
        gateName = "Water.gate",
        surfaceName = "Surface.vertices";
    return {
        ...kitchenLight,
        props,
        camera: { origin: [-1.48, 1.42, 1.07], target: [-2.19, 0.84, 1.198], fov: 41 },
        otherCamera: { origin: [-1.66, 1.48, 1.64], target: [-2.18, 0.83, 1.17], fov: 43 },
        makePhysics: (instances) => ({
            graph: {
                passes: [
                    { id: "Water", type: "SPHLiquid", params: water },
                    { id: "Surface", type: "LiquidSurface", params: surface },
                ],
                edges: [`${positionsName} -> Surface.particles`],
                outputs: [positionsName, gateName, surfaceName],
            },
            bindings: [
                { mesh: instances - 2, output: gateName, stride: 8, previous: 4, body: 0 },
                { mesh: instances - 1, output: surfaceName, stride: 8, previous: 4, normalOct: 7 },
            ],
        }),
        at: 7,
        end: 26,
        actions: [
            ["Water", { kind: "gate" }, 7],
            ["Water", { kind: "viscosity", value: 12 }, 13],
        ],
        evaluate(before, after) {
            const crossing = (frame) => {
                const data = stateBytes(frame, positionsName);
                let count = 0;
                for (let at = 0; at < data.length; at += 48) if (data.readFloatLE(at) > gate + 0.006) count++;
                return count;
            };
            const crossed = crossing(after);
            assert.equal(crossing(before), 0);
            assert.ok(crossed > 4, `water should spread across the divider: ${crossed}`);
            return { particlesPastDivider: crossed };
        },
    };
}

function spring() {
    const center = [-148.1, 0.27, 56.6];
    const [x, y, z] = center;
    const props = [
        boxProp("Low loading-dock base", [x + 0.17, 0.084, z], [0.84, 0.08, 0.4], [0.26, 0.31, 0.33]),
        boxProp("Spring enclosure", [x + 0.45, y + 0.01, z], [0.16, 0.17, 0.31], [0.35, 0.42, 0.46]),
        boxProp("Sliding amber buffer pad", [0, 0, 0], [0.081, 0.15, 0.31], [0.91, 0.39, 0.046]),
        boxProp("Buffer marker", [-0.083, 0.025, 0], [0.003, 0.049, 0.25], [0.035, 0.042, 0.045]),
    ];
    const opts = { name: "Dock", rotating: false };
    const stationary = {
        floor: 0,
        gravity: [0, 0, 0],
        bodies: [{ shape: "box", extent: [0.081, 0.15, 0.31], center, mass: 0 }],
    };
    const target = { origin: center };
    return {
        props,
        sky: [0.45, 0.53, 0.68],
        exposureCompensation: 0.7,
        camera: { origin: [x - 1.68, 1.28, z + 1.75], target: [x + 0.11, 0.32, z], fov: 51 },
        otherCamera: { origin: [x - 0.66, 1.33, z - 1.98], target: [x + 0.12, 0.32, z], fov: 48 },
        customGraph: rigidGraph(target, "Dock", "DevSpringBuffer"),
        makePhysics: bodyGraph(
            target,
            props,
            [
                [2, 0],
                [3, 0],
            ],
            { ...opts, type: "DevSpringBuffer" },
        ),
        makeControlPhysics: bodyGraph(
            stationary,
            props,
            [
                [2, 0],
                [3, 0],
            ],
            opts,
        ),
        at: 10,
        end: 21,
        followupSteps: [36],
        evaluate(before, after, followups) {
            const read = (frame, offset) => stateBytes(frame, "Dock.bodies").readFloatLE(offset);
            const compression = read(after, 0) - read(before, 0);
            assert.ok(compression > 0.16 && read(after, 32) > 0, `spring should be compressing: ${compression}`);
            const returned = read(followups.get(36), 0) - read(before, 0);
            assert.ok(compression - returned > 0.12 && read(followups.get(36), 32) < 0, "the spring should rebound");
            return { compressionMetres: compression, recoveredMetres: compression - returned };
        },
    };
}

function recipe(scene, title, edit, instruction, checks, build) {
    return { source: sources[scene], title, edit, instruction, checks, build };
}

export const templates = {
    ...smokeTemplates(sources),
    ...jointTemplates(sources),
    "bistro-curtain": recipe(
        "G02",
        "松开布帘右角",
        "timed-actions",
        "第 13 步松开右角并给布帘吹风。左角留在原位。",
        "右角下降至少 0.25 米，左角高度保持。",
        () => bistroDemo("cloth"),
    ),
    "bistro-bottles": recipe(
        "G02",
        "推倒绿瓶",
        "timed-actions",
        "第 10 步从绿瓶瓶颈一侧推它，看看瓶身怎样转倒。",
        "绿瓶转过至少 45 度。",
        () => bistroDemo("rigid"),
    ),
    "bistro-chair": recipe(
        "G02",
        "把椅子推向过道",
        "initial-parameters",
        "修改椅子的初速度，让它沿过道滑动。",
        "第 23 步椅子在 +Z 方向移动至少 0.23 米。",
        chair,
    ),
    "replica-cups": recipe(
        "I10",
        "推一只杯子撞另一只",
        "timed-actions",
        "第 8 步只推珊瑚色的杯子，让它碰到蓝绿色杯子。",
        "第二只杯子向 +Z 移动至少 0.035 米。",
        cups,
    ),
    "replica-carton": recipe(
        "I10",
        "把纸箱推下台面",
        "timed-actions",
        "从纸箱靠上的位置侧推。纸箱越过台沿后掉落。",
        "纸箱越出台沿并下降至少 0.15 米。",
        carton,
    ),
    "replica-sink": recipe(
        "I10",
        "打开水槽隔板",
        "ordered-timed-actions",
        "第 7 步提起水槽隔板，第 13 步提高水的黏度。",
        "关闭对照没有粒子越线。打开后应有水跨过隔板。",
        sink,
    ),
    "town-spring": recipe(
        "D03",
        "给街边缓冲板加弹簧",
        "new-physics-pass",
        "新增一个计算弹簧压缩的阶段，第 10 步接触后让缓冲板向后移动并回弹。",
        "第 21 步压缩超过 0.16 米，第 36 步回弹超过 0.12 米。",
        spring,
    ),
};
