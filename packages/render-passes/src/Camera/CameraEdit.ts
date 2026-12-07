/**
 * Graph-controlled camera pose & optics override node (`CameraEdit`, A418 / D146).
 *
 * Non-destructively overrides camera pose (`origin`, `target`, `up`) and/or optics (`fov`, `fovY`,
 * `focalLength`, `depthRange`, `projectionShift`, `focalDistance`, `apertureRadius`) on `scene.camera`.
 * Chains deterministically via `inCameraState -> cameraState` into downstream geometry/shading/DOF passes
 * (ordering via graph edges, not hard-coded pass order). Pre-chain camera state is captured by `Scene`
 * and restored at outermost `RenderGraph.execute()` so removing/disabling the node or running an unedited
 * graph cleanly restores the prior camera (including any unrelated live/API camera edits).
 */
import {
    FieldFlags, Properties, RenderData, RenderPass, RenderPassReflection, ResourceBindFlags, ResourceFormat,
    float3, fovYToFocalLength, registerRenderPass,
    type Device, type PropertyValue, type RenderContext, type Scene,
} from "@web-falcor/falcor";
import { PropertyReader, type Vector3 } from "../Utils/PropertyReader.js";

const kPassName = "CameraEdit";
const kMaxCoord = 1e6;
const kMaxFocalLength = 1e4;
const kMinFocalDistance = 1e-6;
const kDegreesToRad = Math.PI / 180;

interface CameraEditParams {
    enabled: boolean;
    origin?: [number, number, number];
    target?: [number, number, number];
    up?: [number, number, number];
    /** Horizontal field of view in degrees, (0, 180). */
    fov?: number;
    /** Vertical field of view in degrees, (0, 180). */
    fovY?: number;
    /** Focal length in millimetres, (0, 10000]. */
    focalLength?: number;
    /** [near, far] clip distances with 0 < near < far. */
    depthRange?: [number, number];
    /** Principal-point offset in NDC [x, y]. */
    projectionShift?: [number, number];
    focalDistance?: number;
    apertureRadius?: number;
}

const kDefaults: CameraEditParams = {
    enabled: true,
};

function readOptionalNumber(
    reader: PropertyReader,
    props: Properties,
    key: string,
    current: number | undefined,
    min: number,
    max: number,
): number | undefined {
    if (!props.has(key)) return current;
    return reader.number(key, current ?? min, min, max);
}

function readOptionalVec3(
    reader: PropertyReader,
    props: Properties,
    key: string,
    current: [number, number, number] | undefined,
): [number, number, number] | undefined {
    if (!props.has(key)) return current;
    return [...reader.vector3(key, (current ?? [0, 0, 0]) as Vector3, -kMaxCoord, kMaxCoord)] as [number, number, number];
}

function readOptionalVec2(
    reader: PropertyReader,
    props: Properties,
    key: string,
    current: [number, number] | undefined,
    min: number,
    max: number,
): [number, number] | undefined {
    if (!props.has(key)) return current;
    const v = reader.vector2(key, (current ?? [0, 0]) as [number, number], min, max);
    return [v[0], v[1]];
}

export class CameraEdit extends RenderPass {
    private mScene: Scene | null = null;
    private mParams: CameraEditParams = { ...kDefaults };

    constructor(device: Device, properties: Properties) {
        super(device);
        this.setProperties(properties);
    }

    override setScene(scene: Scene | null): void {
        this.mScene = scene;
    }

    override setProperties(properties: Properties): void {
        const reader = new PropertyReader(kPassName, properties);
        const cur = this.mParams;
        const enabled = reader.boolean("enabled", cur.enabled);
        const origin = readOptionalVec3(reader, properties, "origin", cur.origin);
        const target = readOptionalVec3(reader, properties, "target", cur.target);
        const up = readOptionalVec3(reader, properties, "up", cur.up);
        const fov = readOptionalNumber(reader, properties, "fov", cur.fov, 1e-4, 180 - 1e-4);
        const fovY = readOptionalNumber(reader, properties, "fovY", cur.fovY, 1e-4, 180 - 1e-4);
        const focalLength = readOptionalNumber(reader, properties, "focalLength", cur.focalLength, 1e-4, kMaxFocalLength);
        const depthRange = readOptionalVec2(reader, properties, "depthRange", cur.depthRange, 1e-6, kMaxCoord);
        const projectionShift = readOptionalVec2(reader, properties, "projectionShift", cur.projectionShift, -100, 100);
        const focalDistance = readOptionalNumber(reader, properties, "focalDistance", cur.focalDistance, kMinFocalDistance, kMaxCoord);
        const apertureRadius = readOptionalNumber(reader, properties, "apertureRadius", cur.apertureRadius, 0, kMaxCoord);
        reader.rejectUnknown();

        const lensCount = (fov !== undefined ? 1 : 0) + (fovY !== undefined ? 1 : 0) + (focalLength !== undefined ? 1 : 0);
        if (lensCount > 1) {
            throw new Error(`${kPassName}: specify at most one of 'fov', 'fovY', or 'focalLength'`);
        }
        if (depthRange !== undefined && !(depthRange[0] > 0 && depthRange[1] > depthRange[0])) {
            throw new Error(`${kPassName}: depthRange must satisfy 0 < near < far, got [${depthRange[0]}, ${depthRange[1]}]`);
        }
        if (origin && target && up) {
            const dx = target[0] - origin[0];
            const dy = target[1] - origin[1];
            const dz = target[2] - origin[2];
            const crossLen = Math.hypot(dy * up[2] - dz * up[1], dz * up[0] - dx * up[2], dx * up[1] - dy * up[0]);
            if (crossLen < 1e-9) {
                throw new Error(`${kPassName}: origin, target, and up must define a nondegenerate viewing frame`);
            }
        }

        this.mParams = {
            enabled,
            ...(origin && { origin }),
            ...(target && { target }),
            ...(up && { up }),
            ...(fov !== undefined && { fov }),
            ...(fovY !== undefined && { fovY }),
            ...(focalLength !== undefined && { focalLength }),
            ...(depthRange && { depthRange }),
            ...(projectionShift && { projectionShift }),
            ...(focalDistance !== undefined && { focalDistance }),
            ...(apertureRadius !== undefined && { apertureRadius }),
        };
    }

    override getProperties(): Properties {
        const out: Record<string, PropertyValue> = { enabled: this.mParams.enabled };
        if (this.mParams.origin) out["origin"] = [...this.mParams.origin];
        if (this.mParams.target) out["target"] = [...this.mParams.target];
        if (this.mParams.up) out["up"] = [...this.mParams.up];
        if (this.mParams.fov !== undefined) out["fov"] = this.mParams.fov;
        if (this.mParams.fovY !== undefined) out["fovY"] = this.mParams.fovY;
        if (this.mParams.focalLength !== undefined) out["focalLength"] = this.mParams.focalLength;
        if (this.mParams.depthRange) out["depthRange"] = [...this.mParams.depthRange];
        if (this.mParams.projectionShift) out["projectionShift"] = [...this.mParams.projectionShift];
        if (this.mParams.focalDistance !== undefined) out["focalDistance"] = this.mParams.focalDistance;
        if (this.mParams.apertureRadius !== undefined) out["apertureRadius"] = this.mParams.apertureRadius;
        return new Properties(out);
    }

    override reflect(): RenderPassReflection {
        const r = new RenderPassReflection();
        r.addInput("inCameraState", "Optional upstream camera-edit ordering dependency")
            .bindFlags(ResourceBindFlags.ShaderResource)
            .flags(FieldFlags.Optional);
        r.addOutput("cameraState", "Camera state ordering token (wire to GBufferRaster/PathTracer/DepthOfField/ApertureBokeh)")
            .format(ResourceFormat.RGBA8Unorm)
            .bindFlags(ResourceBindFlags.ShaderResource)
            .texture2D(1, 1);
        return r;
    }

    override execute(_ctx: RenderContext, _renderData: RenderData): void {
        if (!this.mParams.enabled || !this.mScene) return;
        this.mScene.markCameraEditApplied();
        const cam = this.mScene.camera;
        const p = this.mParams;
        const pos = p.origin ? new float3(p.origin[0], p.origin[1], p.origin[2]) : cam.getPosition();
        const tgt = p.target ? new float3(p.target[0], p.target[1], p.target[2]) : cam.getTarget();
        const up = p.up ? new float3(p.up[0], p.up[1], p.up[2]) : cam.getUpVector();
        if (p.origin || p.target || p.up) {
            const dx = tgt.x - pos.x;
            const dy = tgt.y - pos.y;
            const dz = tgt.z - pos.z;
            const crossLen = Math.hypot(dy * up.z - dz * up.y, dz * up.x - dx * up.z, dx * up.y - dy * up.x);
            if (crossLen < 1e-9) {
                throw new Error(`${kPassName}: resulting camera pose has degenerate view/up frame`);
            }
            if (p.origin) cam.setPosition(pos);
            if (p.target) cam.setTarget(tgt);
            if (p.up) cam.setUpVector(up);
        }
        if (p.fov !== undefined) {
            cam.setPerspective();
            const aspect = Math.max(cam.getAspectRatio(), 1e-6);
            const fovX = p.fov * kDegreesToRad;
            const fovY = 2 * Math.atan(Math.tan(fovX / 2) / aspect);
            cam.setFocalLength(fovYToFocalLength(fovY, cam.getFrameHeight()));
        } else if (p.fovY !== undefined) {
            cam.setPerspective();
            cam.setFocalLength(fovYToFocalLength(p.fovY * kDegreesToRad, cam.getFrameHeight()));
        } else if (p.focalLength !== undefined) {
            cam.setPerspective();
            cam.setFocalLength(p.focalLength);
        }
        if (p.depthRange) cam.setDepthRange(p.depthRange[0], p.depthRange[1]);
        if (p.projectionShift) cam.setProjectionShift(p.projectionShift[0], p.projectionShift[1]);
        if (p.focalDistance !== undefined) cam.setFocalDistance(p.focalDistance);
        if (p.apertureRadius !== undefined) cam.setApertureRadius(p.apertureRadius);
        cam.commitEditedPose();
    }
}

registerRenderPass(kPassName, (d, p) => new CameraEdit(d, p), {
    desc: "Non-destructive camera pose and optics override node chained via inCameraState -> cameraState.",
});
