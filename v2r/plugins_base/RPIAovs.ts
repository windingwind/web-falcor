/// <reference types="vite/client" />
/** RPIAovs: live RPI v1 AOVs (shading, ao, shadow, depth, normal, diffuse, specular) computed from the scene with
 *  software ray queries; stochastic sky terms accumulate over frames (reset when the camera moves or params change). */
import { ComputePass, Properties, RenderData, RenderPass, RenderPassReflection, ResourceBindFlags, ResourceFormat, ResourceType, Texture,
    SAMPLE_GENERATOR_UNIFORM, SampleGenerator, registerRenderPass, type CompileData, type Device, type RenderContext } from "@web-falcor/falcor";
import shaderSource from "./RPIAovs.cs.slang?raw";

const kOutputs = ["shading", "ao", "shadow", "depth", "normal", "diffuse", "specular"] as const;
const cap = (s: string) => "g" + s[0]!.toUpperCase() + s.slice(1);

export class RPIAovs extends RenderPass {
    private p = { sunDir: [0, -1, 0], sunE: 3, sky: [0.35, 0.45, 0.6], far: 20, shadingK: 1, exposureK: 1, rays: 64, sunScale: 1, skyScale: 1 };
    private pass: ComputePass | null = null;
    private sampleGenerator: SampleGenerator;
    private acc: Texture[] = [];
    private frame = 0;
    private lastCam = "";
    constructor(device: Device, props: Properties) {
        super(device);
        for (const k of Object.keys(this.p) as (keyof typeof this.p)[]) (this.p as Record<string, unknown>)[k] = props.get(k, this.p[k]);
        this.sampleGenerator = SampleGenerator.create(device, SAMPLE_GENERATOR_UNIFORM);
    }
    override getProperties(): Properties { return new Properties({ ...this.p }); }
    override setScene(scene: typeof this.scene): void { super.setScene(scene); this.pass = null; this.frame = 0; }
    override reflect(cd: CompileData): RenderPassReflection {
        const r = new RenderPassReflection();
        const [w, h] = cd.defaultTexDims;
        r.addInput("vbuffer", "packed hit info").bindFlags(ResourceBindFlags.ShaderResource);
        r.addInput("albedo", "GBuffer diffuseOpacity").bindFlags(ResourceBindFlags.ShaderResource);
        r.addInput("specRough", "GBuffer specRough").bindFlags(ResourceBindFlags.ShaderResource);
        for (const o of kOutputs) r.addOutput(o, `RPI AOV ${o}`).texture2D(w, h).format(ResourceFormat.RGBA32Float)
            .bindFlags(ResourceBindFlags.UnorderedAccess | ResourceBindFlags.ShaderResource);
        return r;
    }
    override execute(ctx: RenderContext, rd: RenderData): void {
        if (!this.scene) return;
        const out = Object.fromEntries(kOutputs.map((o) => [o, rd.getTexture(o)])) as Record<string, Texture | null>;
        const vb = rd.getTexture("vbuffer"), alb = rd.getTexture("albedo"), sr = rd.getTexture("specRough");
        if (!vb || !alb || !sr || kOutputs.some((o) => !out[o])) return;
        const W = vb.width, H = vb.height;
        if (!this.acc.length || this.acc[0]!.width !== W || this.acc[0]!.height !== H) {
            this.acc = [0, 1].map((i) => new Texture(this.device, { type: ResourceType.Texture2D, width: W, height: H, format: ResourceFormat.RGBA32Float,
                bindFlags: ResourceBindFlags.UnorderedAccess | ResourceBindFlags.ShaderResource, name: `RPIAovs::acc${i}` } as never));
            this.frame = 0;
        }
        if (!this.pass) {
            const defines = this.scene.getSceneDefines();
            defines.addAll(this.sampleGenerator.getDefines());
            this.pass = ComputePass.create(this.device, { modules: [{ sources: [{ string: shaderSource, path: "Plugins/RPIAovs/RPIAovs.cs.slang" }] }], defines });
        }
        const cam = this.scene.camera;
        const pos = cam.getPosition(), tgt = cam.getTarget();
        const key = JSON.stringify([pos, tgt, this.p]);
        if (key !== this.lastCam) { this.frame = 0; this.lastCam = key; }
        const f = [tgt.x - pos.x, tgt.y - pos.y, tgt.z - pos.z]; const fl = Math.hypot(...f); const fwd = f.map((x) => x / fl);
        let right = [fwd[1]! * 0 - fwd[2]! * 1, fwd[2]! * 0 - fwd[0]! * 0, fwd[0]! * 1 - fwd[1]! * 0]; // fwd x (0,1,0)
        const rl = Math.hypot(...right); right = right.map((x) => x / rl);
        const up = [right[1]! * fwd[2]! - right[2]! * fwd[1]!, right[2]! * fwd[0]! - right[0]! * fwd[2]!, right[0]! * fwd[1]! - right[1]! * fwd[0]!];
        const root = this.pass.getRootVar();
        this.scene.bindShaderData(root);
        const cb = root["CB"];
        cb["gFrameDim"] = [W, H]; cb["gFrameCount"] = this.frame; cb["gRays"] = this.p.rays;
        cb["gSunDir"] = this.p.sunDir; cb["gSunE"] = this.p.sunE; cb["gSky"] = this.p.sky; cb["gFar"] = this.p.far;
        cb["gCamPos"] = [pos.x, pos.y, pos.z]; cb["gShadingK"] = this.p.shadingK; cb["gExposureK"] = this.p.exposureK;
        cb["gSunScale"] = this.p.sunScale; cb["gSkyScale"] = this.p.skyScale;
        cb["gCamRight"] = right; cb["gCamUp"] = up; cb["gCamFwd"] = fwd;
        const [aIn, aOut] = this.frame % 2 === 0 ? [this.acc[0]!, this.acc[1]!] : [this.acc[1]!, this.acc[0]!];
        root["gVBuffer"] = vb; root["gAlbedo"] = alb; root["gSpecRough"] = sr; root["gAccIn"] = aIn; root["gAccOut"] = aOut;
        for (const o of kOutputs) root[cap(o)] = out[o]!;
        this.pass.execute(ctx, W, H);
        this.frame++;
    }
}
registerRenderPass("RPIAovs", (d, p) => new RPIAovs(d, p), { desc: "live RPI v1 AOVs from the scene (ray-traced sun/sky terms)" });
