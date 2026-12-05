/** Co-registered metric depth and integer IDs from the same G-buffer sample. */

import {
    ComputePass, Properties, RenderPass, RenderPassReflection, ResourceBindFlags, ResourceFormat, normalize3, registerRenderPass,
    sub3, type CompileData, type Device, type RenderContext, type RenderData,
} from "@web-falcor/falcor";

import { PropertyReader } from "../Utils/PropertyReader.js";

const kName = "SensorAOV";
const kShader = "RenderPasses/SensorAOV/SensorAOV.cs.slang";
const kOutputs = [
    ["viewDepth", ResourceFormat.R32Float, "Depth along the camera forward axis in scene units; -1 on background"],
    ["rayDistance", ResourceFormat.R32Float, "Distance from the camera position in scene units; -1 on background"],
    ["instanceId", ResourceFormat.R32Uint, "Geometry instance index plus one; zero on background"],
    ["materialId", ResourceFormat.R32Uint, "Material index plus one; zero on background"],
] as const;
const kShaderOutputs = ["gViewDepth", "gRayDistance", "gInstanceId", "gMaterialId"] as const;

/** Outputs paired depth and labels for visible triangles. Use the same G-buffer for both inputs. */
export class SensorAOV extends RenderPass {
    private mKernel: ComputePass | null = null;
    private mDefinesKey = "";

    constructor(device: Device, props: Properties) {
        super(device);
        this.setProperties(props);
    }

    /** SensorAOV has no properties; any key is rejected. */
    override setProperties(props: Properties): void {
        new PropertyReader(kName, props).rejectUnknown();
    }

    override reflect(compileData: CompileData): RenderPassReflection {
        const reflection = new RenderPassReflection();
        reflection.addInput("vbuffer", "Packed scene hit").bindFlags(ResourceBindFlags.ShaderResource);
        reflection.addInput("posW", "Position in scene units").bindFlags(ResourceBindFlags.ShaderResource);
        for (const [name, format, description] of kOutputs) {
            reflection.addOutput(name, description)
                .texture2D(...compileData.defaultTexDims)
                .format(format)
                .bindFlags(ResourceBindFlags.UnorderedAccess | ResourceBindFlags.ShaderResource);
        }
        return reflection;
    }

    override execute(context: RenderContext, data: RenderData): void {
        const scene = this.scene;
        if (!scene) throw new Error(`${kName} needs a scene.`);
        const defines = scene.getSceneDefines();
        const key = defines.key();
        if (!this.mKernel || this.mDefinesKey !== key) {
            this.mKernel = ComputePass.create(this.device, { path: kShader, defines });
            this.mDefinesKey = key;
        }
        const root = this.mKernel.getRootVar();
        scene.bindShaderData(root);
        const camera = scene.camera;
        const eye = camera.getPosition();
        const forward = normalize3(sub3(camera.getTarget(), eye));
        const output = data.getTexture("viewDepth")!;
        root["CB"]!["gFrameDim"] = [output.width, output.height];
        root["CB"]!["gCameraPosition"] = [eye.x, eye.y, eye.z];
        root["CB"]!["gCameraForward"] = [forward.x, forward.y, forward.z];
        root["gVBuffer"] = data.getTexture("vbuffer")!;
        root["gPosW"] = data.getTexture("posW")!;
        for (const [index, [name]] of kOutputs.entries()) root[kShaderOutputs[index]!] = data.getTexture(name)!;
        this.mKernel.execute(context, output.width, output.height);
    }
}

registerRenderPass(kName, (device, props) => new SensorAOV(device, props), {
    desc: "Co-registered view depth, ray distance, instance ID and material ID",
});
