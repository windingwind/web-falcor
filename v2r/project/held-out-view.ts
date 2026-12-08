/**
 * A464: held-out scoring views for D146 items.
 *
 * The scorer renders the submitted program (and the answer program) from cameras the agent never saw.
 * A view replaces the camera: every `CameraEdit` node the program built is disabled and the scene camera
 * is set to the view. Whatever camera the program tried to set is therefore irrelevant at scoring time,
 * and camera-moving shortcuts cannot change the held-out render. Nodes downstream of the camera
 * (`CameraShake`, `DollyZoom`, ...) still apply, because they are part of the effect.
 */
import { Properties, float3, fovYToFocalLength, type RenderGraph, type Scene } from "@web-falcor/falcor";
import { CameraEdit } from "@web-falcor/render-passes";

export interface HeldOutView {
    readonly origin: readonly [number, number, number];
    readonly target: readonly [number, number, number];
    readonly up: readonly [number, number, number];
    /** Vertical field of view in degrees, (0, 180). */
    readonly fovY: number;
}

const kDegreesToRad = Math.PI / 180;

function vec3(v: unknown, label: string): [number, number, number] {
    if (!Array.isArray(v) || v.length !== 3 || v.some((x) => typeof x !== "number" || !Number.isFinite(x))) {
        throw new Error(`scoring view: ${label} must be three finite numbers`);
    }
    return [v[0] as number, v[1] as number, v[2] as number];
}

export function parseHeldOutView(raw: unknown, label: string): HeldOutView {
    if (typeof raw !== "object" || raw === null || Array.isArray(raw)) {
        throw new Error(`scoring view ${label}: must be an object {origin, target, up, fovY}`);
    }
    const o = raw as Record<string, unknown>;
    const unknown = Object.keys(o).filter((k) => !["origin", "target", "up", "fovY"].includes(k));
    if (unknown.length > 0) throw new Error(`scoring view ${label}: unknown key(s) ${unknown.join(", ")}`);
    const origin = vec3(o["origin"], `${label}.origin`);
    const target = vec3(o["target"], `${label}.target`);
    const up = o["up"] === undefined ? ([0, 1, 0] as [number, number, number]) : vec3(o["up"], `${label}.up`);
    const fovY = o["fovY"];
    if (typeof fovY !== "number" || !Number.isFinite(fovY) || fovY <= 0 || fovY >= 180) {
        throw new Error(`scoring view ${label}: fovY must be a number in (0, 180) degrees`);
    }
    const d = [target[0] - origin[0], target[1] - origin[1], target[2] - origin[2]] as const;
    const cross = Math.hypot(
        d[1] * up[2] - d[2] * up[1],
        d[2] * up[0] - d[0] * up[2],
        d[0] * up[1] - d[1] * up[0],
    );
    if (cross < 1e-9) throw new Error(`scoring view ${label}: origin, target and up must not be collinear`);
    return { origin, target, up, fovY };
}

/** Disables the program's own camera nodes and puts the scene camera on `view`. Returns the number of nodes disabled. */
export function applyHeldOutView(graph: RenderGraph, scene: Scene, view: HeldOutView): number {
    let disabled = 0;
    for (const { pass } of graph.getPasses()) {
        if (pass instanceof CameraEdit) {
            pass.setProperties(new Properties({ enabled: false }));
            disabled++;
        }
    }
    const cam = scene.camera;
    cam.setPosition(new float3(view.origin[0], view.origin[1], view.origin[2]));
    cam.setTarget(new float3(view.target[0], view.target[1], view.target[2]));
    cam.setUpVector(new float3(view.up[0], view.up[1], view.up[2]));
    cam.setPerspective();
    cam.setFocalLength(fovYToFocalLength(view.fovY * kDegreesToRad, cam.getFrameHeight()));
    return disabled;
}
