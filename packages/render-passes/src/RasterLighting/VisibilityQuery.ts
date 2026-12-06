/**
 * VisibilityQuery: per-pixel visibility of one analytic light at the visible surface, through the shared visibility
 * service (Visibility.slangh / VisibilityService.ts). Doubles as an AOV source (shadow mask) and as the reference user of
 * the service.
 *
 * Inputs : vbuffer (GBufferRaster/VBuffer), shadowMap (optional: CascadedShadowMap.shadowMap, for mode ShadowMap).
 * Outputs: visibility (RGBA32Float): x = visibility, y = dot(oriented face normal, L), z = distance to the light,
 *          w = 1 on geometry with a valid light sample.
 * Params : mode (None | ShadowMap | RayTraced), lightIndex (-1 = the shadow-map light in ShadowMap mode, else the first
 *          directional light), depthBias, normalBias, pcfRadius (ShadowMap mode; DeferredLighting's defaults).
 */

import {
    ComputePass,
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
import { kCascadeDataField } from "./CascadedShadowMap.js";
import { VisibilityService, kDefaultVisibilityParams, kVisibilityModes, type VisibilityMode } from "./VisibilityService.js";

const kShaderFile = "RenderPasses/RasterLighting/VisibilityQuery.cs.slang";

/** Generous upper bounds (the UI sliders: depth bias 0.1 world units, normal bias 8 texels, PCF radius 4). */
const kLightIndexMax = 1023;
const kDepthBiasMax = 10;
const kNormalBiasMax = 64;
const kPcfRadiusMax = 16;

export class VisibilityQuery extends RenderPass {
    private pass: ComputePass | null = null;
    private passKey = "";
    private mode: VisibilityMode = "ShadowMap";
    private p = { lightIndex: -1, ...kDefaultVisibilityParams };

    constructor(device: Device, props: Properties) {
        super(device);
        this.setProperties(props);
    }

    /** Reads and validates every property, then assigns; an invalid or unknown property leaves the pass unchanged. */
    override setProperties(props: Properties): void {
        const reader = new PropertyReader("VisibilityQuery", props);
        const modeName = reader.structured<string>("mode", this.mode, (v) => {
            if (typeof v !== "string") throw new Error(`expected one of ${kVisibilityModes.join(", ")}, got ${JSON.stringify(v)}`);
            return VisibilityService.parseMode("VisibilityQuery", v);
        });
        const lightIndex = reader.integer("lightIndex", this.p.lightIndex, -1, kLightIndexMax);
        const depthBias = reader.number("depthBias", this.p.depthBias, 0, kDepthBiasMax);
        const normalBias = reader.number("normalBias", this.p.normalBias, 0, kNormalBiasMax);
        const pcfRadius = reader.integer("pcfRadius", this.p.pcfRadius, 0, kPcfRadiusMax);
        reader.rejectUnknown();
        this.mode = modeName as VisibilityMode;
        this.p = { lightIndex, depthBias, normalBias, pcfRadius };
    }

    override getProperties(): Properties {
        return new Properties({ mode: this.mode, ...this.p });
    }

    override renderUI(ui: UIWidgets): void {
        ui.dropdown("Mode", [...kVisibilityModes], this.mode, (v) => (this.mode = v as VisibilityMode));
        ui.slider("Depth bias (world)", this.p.depthBias, 0, 0.1, 0.0005, (v) => (this.p.depthBias = v));
        ui.slider("Normal bias (texels)", this.p.normalBias, 0, 8, 0.1, (v) => (this.p.normalBias = v));
        ui.slider("PCF radius", this.p.pcfRadius, 0, 4, 1, (v) => (this.p.pcfRadius = Math.round(v)));
    }

    override reflect(compileData: CompileData): RenderPassReflection {
        const r = new RenderPassReflection();
        const [w, h] = compileData.defaultTexDims;
        r.addInput("vbuffer", "Packed hit information (V-buffer)").bindFlags(ResourceBindFlags.ShaderResource);
        VisibilityService.addInputs(r);
        r.addOutput("visibility", "x = visibility, y = N.L, z = light distance, w = valid")
            .texture2D(w, h)
            .format(ResourceFormat.RGBA32Float)
            .bindFlags(ResourceBindFlags.UnorderedAccess | ResourceBindFlags.ShaderResource);
        return r;
    }

    override compile(_ctx: RenderContext, compileData: CompileData): void {
        VisibilityService.validateCompile("VisibilityQuery", this.mode, compileData);
    }

    override setScene(scene: typeof this.scene): void {
        super.setScene(scene);
        this.pass = null;
        this.passKey = "";
    }

    override execute(ctx: RenderContext, renderData: RenderData): void {
        const out = renderData.getTexture("visibility")!;
        if (!this.scene) {
            ctx.clearTexture(out, [1, 0, 0, 0]);
            return;
        }
        const vis = VisibilityService.resolve(this.mode, renderData, this.scene, this.p.lightIndex, "shadowMap", kCascadeDataField, "VisibilityQuery");
        const defines = this.scene.getSceneDefines().addAll(vis.defines);
        const key = defines.key();
        if (!this.pass || key !== this.passKey) {
            this.pass = ComputePass.create(this.device, { path: kShaderFile, defines });
            this.passKey = key;
        }
        const root = this.pass.getRootVar();
        this.scene.bindShaderData(root);
        root["CB"]!["gFrameDim"] = [out.width, out.height];
        root["CB"]!["gLightIndex"] = vis.lightIndex;
        vis.bind(root, this.p);
        root["gVBuffer"] = renderData.getTexture("vbuffer")!;
        root["gOutput"] = out;
        this.pass.execute(ctx, out.width, out.height);
    }
}

registerRenderPass("VisibilityQuery", (device, props) => new VisibilityQuery(device, props), {
    desc: "Per-pixel light visibility through the shared visibility service (shadow map or BVH rays)",
});
