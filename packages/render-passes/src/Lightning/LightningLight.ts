/**
 * A transient analytic point light driven by LightningLayer.flash. Surface
 * orientation, diffuse albedo, distance attenuation and BVH visibility determine
 * its contribution. The pass does not approximate illumination by changing EV.
 */
import {
    ComputePass, Properties, RenderData, RenderPass, RenderPassReflection,
    registerRenderPass, type CompileData, type Device, type RenderContext,
} from "@web-falcor/falcor";
import { addColorOutput, addTexInput } from "../Stylize/StyleCommon.js";

const kShaderFile = "RenderPasses/Lightning/LightningLight.cs.slang";
// Scene-scaled position/radius are overridden by each graph recipe.
const kDefaults = { position: [0, 18, -18], colour: [0.65, 0.78, 1], intensity: 80, radius: 12, shadowed: true };

/** Add geometry-aware lightning illumination before atmospheric composition. */
export class LightningLight extends RenderPass {
    private mParameters = { ...kDefaults };
    private mPass: ComputePass | null = null;

    constructor(device: Device, properties: Properties) {
        super(device);
        for (const key of Object.keys(kDefaults) as (keyof typeof kDefaults)[]) {
            (this.mParameters as Record<string, unknown>)[key] = properties.get(key, kDefaults[key]);
        }
    }

    override getProperties(): Properties { return new Properties({ ...this.mParameters }); }

    override setScene(scene: typeof this.scene): void {
        super.setScene(scene);
        this.mPass = null;
    }

    override reflect(compileData: CompileData): RenderPassReflection {
        const reflection = new RenderPassReflection();
        for (const [name, description] of [
            ["color", "Base HDR illumination"], ["posW", "World position"], ["normW", "World normal"],
            ["albedo", "Diffuse albedo"], ["flash", "LightningLayer flash envelope"],
        ]) addTexInput(reflection, name!, description!);
        addColorOutput(reflection, "dst", "Lit surface colour", ...compileData.defaultTexDims);
        addColorOutput(reflection, "illumination", "Added direct lightning illumination", ...compileData.defaultTexDims);
        return reflection;
    }

    override execute(context: RenderContext, data: RenderData): void {
        if (!this.scene) throw new Error("LightningLight requires the scene BVH.");
        const destination = data.getTexture("dst");
        if (!destination) return;
        const defines = this.scene.getSceneDefines().add("VIS_MODE", this.mParameters.shadowed ? 2 : 0);
        this.mPass ??= ComputePass.create(this.device, { path: kShaderFile, defines });
        const root = this.mPass.getRootVar();
        this.scene.bindShaderData(root);
        root["CB"]!["gFrameDim"] = [destination.width, destination.height];
        root["CB"]!["gLightPosition"] = this.mParameters.position;
        root["CB"]!["gLightColour"] = this.mParameters.colour;
        root["CB"]!["gIntensity"] = this.mParameters.intensity;
        root["CB"]!["gRadius"] = this.mParameters.radius;
        for (const name of ["color", "posW", "normW", "albedo", "flash"]) {
            root[`g${name[0]!.toUpperCase()}${name.slice(1)}`] = data.getTexture(name)!;
        }
        root["gDst"] = destination;
        const illumination = data.getTexture("illumination");
        if (!illumination) throw new Error("LightningLight illumination output must be connected or marked.");
        root["gIllumination"] = illumination;
        this.mPass.execute(context, destination.width, destination.height);
    }
}

registerRenderPass("LightningLight", (device, properties) => new LightningLight(device, properties), {
    desc: "Flash-driven scene point light with albedo, normals, attenuation and BVH shadows",
});
