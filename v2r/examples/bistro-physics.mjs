import assert from "node:assert/strict";
import { join } from "node:path";
import { pathToFileURL } from "node:url";
import { boxProp, clothProp, writePhysicsScene } from "./physics-scene.mjs";
import { kStepSeconds, runPhysicsDemo, stateBytes } from "./physics-replay.mjs";

function curtain(solver) {
    const settings = {
        origin: [-0.33, 2.59, -3.12],
        columns: 21,
        ...(solver === "newton" && {
            newton: true, arealDensity: 0.24, stretchDamping: 8, bendDamping: 0.04,
            compliance: 7e-5,
        }),
        rows: 17,
        spacing: 0.071,
        stepSeconds: kStepSeconds,
        iterations: 16,
        substeps: 2,
        bending: true,
        bendCompliance: 0.028,
        selfThickness: 0.023,
        edgeContacts: true,
        pinSpan: 4,
        damping: 0.97,
        wind: [0, 0, 0],
        floor: 0.42,
    };
    const name = "Cloth.vertices";
    const field = clothProp(settings);
    const rail = boxProp("Brass curtain rail", [0.4, 2.635, -3.12], [0.83, 0.025, 0.025], [0.61, 0.37, 0.15]);
    const posts = [-0.428, 1.228].map((x) =>
        boxProp("Brass divider post", [x, 1.53, -3.12], [0.021, 1.1, 0.021], [0.41, 0.25, 0.11]),
    );
    const attachments = [-0.33, -0.188, 0.948, 1.09].map((x) =>
        boxProp("Curtain attachment", [x, 2.602, -3.12], [0.012, 0.019, 0.014], [0.55, 0.33, 0.13]),
    );
    return {
        props: [
            ...posts,
            rail,
            ...attachments,
            { ...field, name: "Bistro curtain", color: [0.042, 0.24, 0.31], roughness: 0.78 },
        ],

        camera: { origin: [2.9, 1.94, -0.91], target: [0.35, 1.77, -3.12], fov: 47 },
        otherCamera: { origin: [0.3, 1.7, -0.88], target: [0.36, 1.78, -3.12], fov: 48 },
        makePhysics: (instances) => ({
            graph: { passes: [{ id: "Cloth", type: "XPBDCloth", params: settings }], edges: [], outputs: [name] },
            bindings: [{ mesh: instances - 1, output: name, stride: 12, previous: 4 }],
        }),
        at: 13,
        end: 46,
        actions: [
            ["Cloth", { kind: "pins", mask: 1 }],
            ["Cloth", { kind: "wind", acceleration: [0.2, 0, 4.2] }],
        ],
        evaluate(before, after) {
            const cornerY = (sample) => stateBytes(sample, name).readFloatLE((settings.columns - 1) * 48 + 4);
            const cornerDropMetres = cornerY(before) - cornerY(after);
            assert.equal(
                stateBytes(before, name).readFloatLE(4),
                stateBytes(after, name).readFloatLE(4),
                "the opposite attachment must stay fixed",
            );
            assert.ok(cornerDropMetres > 0.25, `released corner must fall, got ${cornerDropMetres}`);
            return { vertices: settings.rows * settings.columns, cornerDropMetres };
        },
    };
}

export function revolve(name, profile, color, roughness) {
    const sides = 32;
    const positions = [];
    const indices = [];
    for (const [row, [height, radius]] of profile.entries()) {
        for (let side = 0; side < sides; side++) {
            const a = (2 * Math.PI * side) / sides;
            positions.push(radius * Math.cos(a), height, radius * Math.sin(a));
            if (row === 0) continue;
            const bottom = (row - 1) * sides + side;
            const next = (row - 1) * sides + ((side + 1) % sides);
            indices.push(bottom, bottom + sides, next, next, bottom + sides, next + sides);
        }
    }
    return { name, positions: Float32Array.from(positions), indices: Uint32Array.from(indices), color, roughness };
}

function bottles(solver) {
    const extent = [0.056, 0.19, 0.056];
    const tableY = 1.244;
    const body = (x, z) => ({
        shape: "box",
        extent,
        center: [x, tableY + extent[1] + 0.001, z],
        mass: 0.55,
    });
    const settings = {
        bodies: [body(3.28, -1.62), body(3.73, -1.82)],
        ...(solver !== undefined && { solver }),
        rotation: true,
        contactManifold: true,
        stepSeconds: kStepSeconds,
        substeps: 8,
        iterations: 12,
        floor: tableY,
        friction: 0.65,
        restitution: 0.07,
    };
    const profile = [
        [-0.189, 0],
        [-0.189, 0.047],
        [-0.181, 0.054],
        [0.031, 0.054],
        [0.064, 0.046],
        [0.093, 0.023],
        [0.159, 0.022],
        [0.165, 0.026],
        [0.188, 0.026],
        [0.19, 0],
    ];
    const makeBottle = (name, tint, label) => [
        revolve(name, profile, tint, 0.23),
        revolve(
            name + " paper label",
            [
                [-0.111, 0.055],
                [-0.022, 0.055],
            ],
            label,
            0.73,
        ),
        revolve(
            name + " neck band",
            [
                [0.113, 0.0225],
                [0.164, 0.0225],
            ],
            label,
            0.57,
        ),
    ];
    const props = [
        ...makeBottle("Olive bottle", [0.028, 0.13, 0.037], [0.9, 0.64, 0.25]),
        ...makeBottle("Amber bottle", [0.23, 0.08, 0.023], [0.7, 0.76, 0.48]),
    ];
    const name = "Bodies.bodies";
    return {
        props,
        removeActors: /(?:__3046|__3066|__1708|__1728|__1890|__1910|__1954|__1974)$/,
        camera: { origin: [2.04, 1.95, -2.61], target: [3.49, 1.42, -1.68], fov: 43 },
        otherCamera: { origin: [2.9, 2.13, -0.55], target: [3.5, 1.39, -1.71], fov: 46 },
        makePhysics: (instances) => ({
            graph: { passes: [{ id: "Bodies", type: "RigidBodies", params: settings }], edges: [], outputs: [name] },
            bindings: props.map((_, i) => ({
                mesh: instances - props.length + i,
                output: name,
                stride: 24,
                previous: 4,
                body: Math.floor(i / 3),
                orientation: [12, 16],
            })),
        }),
        at: 10,
        end: 40,
        actions: [["Bodies", { kind: "impulse", body: 0, momentum: [0.34, 0, -0.12], arm: [0, 0.16, 0] }]],
        evaluate(before, after) {
            const angle = (sample) =>
                (2 * Math.acos(Math.min(1, Math.abs(stateBytes(sample, name).readFloatLE(60)))) * 180) / Math.PI;
            const bottleTurnDegrees = angle(after);
            assert.ok(angle(before) < 0.1 && bottleTurnDegrees > 45, `expected tipping, got ${bottleTurnDegrees}°`);
            return { bottleTurnDegrees };
        },
    };
}

export function bistroDemo(kind, solver) {
    if (kind !== "cloth" && kind !== "rigid") throw new Error("Unknown Bistro physics demo.");
    return {
        ...(kind === "cloth" ? curtain(solver) : bottles(solver)),
        lightScale: 0.065,
        sky: [2.8, 2.3, 1.9],
        exposureCompensation: -2.7,
        ...(kind === "cloth" && { lightOptions: { envSpecularOcclusionMaxRoughness: 0.75 } }),
    };
}

if (process.argv[1] && import.meta.url === pathToFileURL(process.argv[1]).href) {
    const [kind, output, backgroundPath, solver] = process.argv.slice(2);
    if (!output || !backgroundPath) throw new Error("Usage: bistro-physics.mjs <cloth|rigid> <output> <G02.glb>");
    if (solver !== undefined && solver !== (kind === "rigid" ? "xpbd" : "newton"))
        throw new Error("Choose xpbd for the rigid demo or newton for the cloth demo.");
    const { props, removeActors, lightScale, ...demo } = bistroDemo(kind, solver);
    const sceneUrl = await writePhysicsScene(backgroundPath, join(output, "scene.glb"), props, {
        removeActors,
        lightScale,
    });
    await runPhysicsDemo({ ...demo, output, sceneUrl });
}
