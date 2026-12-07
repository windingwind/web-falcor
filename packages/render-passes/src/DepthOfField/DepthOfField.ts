/**
 * DepthOfField: gather-based thin-lens depth of field in one compute dispatch: an area-normalised "scatter as gather"
 * over a golden-angle spiral (sampling pattern and background clamp after D. Gustafsson 2018, "Bokeh depth of field
 * in a single pass").
 * Native Falcor 8 only has ray-traced DoF (thin-lens camera rays in GBufferRT / the path tracers); this raster
 * counterpart uses the same camera model, so it can be checked against GBufferRT with apertureRadius > 0.
 *
 * Inputs : color (linear colour), posW (GBuffer posW, w = 0: no geometry); depth z = (posW - camera position) . camera forward.
 *          GBufferRaster.linearZ stores native clip-space Z (fragment posH.z / posH.w). DoF needs view depth.
 * Outputs: dst (RGBA32Float).
 * Circle of confusion, in pixels, for Falcor's thin-lens camera (lens radius A, focal plane at distance zf):
 *     coc(z) = A * |z - zf| / (z * zf) * H / (2 tan(fovY / 2)),   clamped to maxCoC.
 * With useCamera (default) A and zf are the scene camera's apertureRadius and focalDistance; otherwise the
 * apertureRadius / focalDistance properties. Background pixels use farDepth.
 * Each pixel sums taps on a spiral out to maxCoC; a tap contributes if its own CoC reaches the pixel (coverage ramp over
 * one pixel) with weight 1 / (its CoC disk area), as if every pixel scattered its colour over its disk; taps behind
 * the pixel have their CoC clamped to twice the centre's (limits background bleeding into sharp foreground). Sample density: the spiral radius grows by radiusScale / r per tap
 * (about (maxCoC / radiusScale)^2 / 2 taps).
 */

import {
    ComputePass,
    FieldFlags,
    Properties,
    RenderData,
    RenderPass,
    RenderPassReflection,
    ResourceBindFlags,
    ResourceFormat,
    registerRenderPass,
    type CompileData,
    type Device,
    type RenderContext,
    type UIWidgets,
} from "@web-falcor/falcor";
import { PropertyReader } from "../Utils/PropertyReader.js";

/** Camera position and unit forward vector ([0,0,0], [0,0,-1] without a scene). */
export function cameraFrame(scene: { camera: { getPosition(): { x: number; y: number; z: number }; getTarget(): { x: number; y: number; z: number } } } | null): [number[], number[]] {
    if (!scene) return [[0, 0, 0], [0, 0, -1]];
    const p = scene.camera.getPosition(), t = scene.camera.getTarget();
    const f = [t.x - p.x, t.y - p.y, t.z - p.z];
    const l = Math.hypot(f[0]!, f[1]!, f[2]!) || 1;
    return [[p.x, p.y, p.z], f.map((v) => v / l)];
}

const kShaderFile = "RenderPasses/DepthOfField/DepthOfField.cs.slang";

export class DepthOfField extends RenderPass {
    private p = { useCamera: true, apertureRadius: 0.05, focalDistance: 5.0, maxCoC: 24, radiusScale: 1.0, farDepth: 1e6, fovY: 45 };
    private pass: ComputePass | null = null;

    constructor(device: Device, props: Properties) {
        super(device);
        this.setProperties(props);
    }

    override setProperties(props: Properties): void {
        const reader = new PropertyReader("DepthOfField", props);
        const useCamera = reader.boolean("useCamera", this.p.useCamera);
        const apertureRadius = reader.number("apertureRadius", this.p.apertureRadius, 0, Number.MAX_SAFE_INTEGER);
        const focalDistance = reader.number("focalDistance", this.p.focalDistance, 0, Number.MAX_SAFE_INTEGER);
        const maxCoC = reader.number("maxCoC", this.p.maxCoC, 0, 512);
        const radiusScale = reader.number("radiusScale", this.p.radiusScale, 0, 100);
        const farDepth = reader.number("farDepth", this.p.farDepth, 0, Number.MAX_SAFE_INTEGER);
        const fovY = reader.number("fovY", this.p.fovY, 0, 180);
        reader.rejectUnknown();

        this.p = { useCamera, apertureRadius, focalDistance, maxCoC, radiusScale, farDepth, fovY };
    }

    override getProperties(): Properties {
        return new Properties({ ...this.p });
    }

    override renderUI(ui: UIWidgets): void {
        ui.checkbox("Use camera lens", this.p.useCamera, (v) => (this.p.useCamera = v));
        ui.slider("Aperture radius", this.p.apertureRadius, 0, 1, 0.001, (v) => (this.p.apertureRadius = v));
        ui.slider("Focal distance", this.p.focalDistance, 0.01, 1000, 0.01, (v) => (this.p.focalDistance = v));
        ui.slider("Max CoC (px)", this.p.maxCoC, 1, 64, 1, (v) => (this.p.maxCoC = v));
        ui.slider("Radius scale", this.p.radiusScale, 0.25, 4, 0.01, (v) => (this.p.radiusScale = v));
    }

    /** Lens parameters in effect: [apertureRadius, focalDistance, fovY (rad)]. */
    lens(): [number, number, number] {
        const cam = this.scene?.camera;
        const fovY = cam ? cam.getFovY() : (this.p.fovY * Math.PI) / 180;
        if (this.p.useCamera && cam) return [cam.getApertureRadius(), cam.getFocalDistance(), fovY];
        return [this.p.apertureRadius, this.p.focalDistance, fovY];
    }

    override reflect(compileData: CompileData): RenderPassReflection {
        const r = new RenderPassReflection();
        const [w, h] = compileData.defaultTexDims;
        r.addInput("color", "Linear colour").bindFlags(ResourceBindFlags.ShaderResource);
        r.addInput("posW", "World position (w = 0: background)").bindFlags(ResourceBindFlags.ShaderResource);
        r.addInput("cameraState", "CameraEdit / CameraShake / DollyZoom ordering dependency")
            .bindFlags(ResourceBindFlags.ShaderResource)
            .flags(FieldFlags.Optional);
        r.addOutput("dst", "Colour with depth of field")
            .texture2D(w, h)
            .format(ResourceFormat.RGBA32Float)
            .bindFlags(ResourceBindFlags.UnorderedAccess | ResourceBindFlags.ShaderResource);
        return r;
    }

    override execute(ctx: RenderContext, rd: RenderData): void {
        const color = rd.getTexture("color");
        const posW = rd.getTexture("posW");
        const dst = rd.getTexture("dst");
        if (!color || !posW || !dst) return;
        if (!this.pass) this.pass = ComputePass.create(this.device, { path: kShaderFile });
        const [A, zf, fovY] = this.lens();
        const W = dst.width, H = dst.height;
        const cb = this.pass.getRootVar()["CB"]!;
        cb["gFrameDim"] = [W, H];
        cb["gCocScale"] = (A * H) / (2 * Math.tan(0.5 * fovY) * Math.max(zf, 1e-6)); // coc = scale * |z - zf| / z
        cb["gFocalDistance"] = zf;
        cb["gMaxCoC"] = this.p.maxCoC;
        cb["gRadiusScale"] = Math.max(0.05, this.p.radiusScale);
        cb["gFarDepth"] = this.p.farDepth;
        const [camPos, camFwd] = cameraFrame(this.scene);
        cb["gCamPos"] = camPos;
        cb["gCamFwd"] = camFwd;
        const root = this.pass.getRootVar();
        root["gColor"] = color;
        root["gPosW"] = posW;
        root["gDst"] = dst;
        this.pass.execute(ctx, W, H);
    }
}

registerRenderPass("DepthOfField", (device, props) => new DepthOfField(device, props), { desc: "Gather-based thin-lens depth of field" });
