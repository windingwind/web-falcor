import {
    ComputePass,
    RenderPass,
    RenderPassReflection,
    ResourceBindFlags,
    registerRenderPass,
    type Device,
    type Properties,
    type RenderContext,
    type RenderData,
} from "@web-falcor/falcor";

const kName = "DevSpringBuffer";
const kShader = "V2R/DevSpringBuffer.cs.slang";
const response = await fetch(new URL("./DevSpringBuffer.cs.slang", import.meta.url));
if (!response.ok) throw new Error("Could not fetch the spring shader.");
const source = await response.text();

class DevSpringBuffer extends RenderPass {
    private readonly origin: number[];
    private step = 0;
    private kernel?: ComputePass;

    constructor(device: Device, properties: Properties) {
        super(device);
        const origin = properties.get<unknown>("origin", []);
        if (!Array.isArray(origin) || origin.length !== 3 || !origin.every(Number.isFinite))
            throw new Error("A spring needs a finite world-space origin.");
        this.origin = origin;
    }

    setPhysicsStep(step: number): void {
        if (!Number.isSafeInteger(step) || step < 0 || step > 3600)
            throw new Error("The spring expects an absolute step in [0, 3600].");
        this.step = step;
    }

    override reflect(): RenderPassReflection {
        const r = new RenderPassReflection();
        r.addOutput("bodies", "Position, prior position and velocity")
            .rawBuffer(48)
            .bindFlags(ResourceBindFlags.ShaderResource | ResourceBindFlags.UnorderedAccess);
        return r;
    }

    override execute(context: RenderContext, data: RenderData): void {
        if (!this.kernel) {
            this.device.programManager.addShaderFiles({ [kShader]: source });
            this.kernel = ComputePass.create(this.device, { path: kShader, csEntry: "main" });
        }
        const root = this.kernel.getRootVar();
        root["gBodies"] = data.getBuffer("bodies");
        const cb = root["CB"]!;
        cb["gOrigin"] = this.origin;
        cb["gStep"] = this.step;
        this.kernel.execute(context, 1);
    }
}

registerRenderPass(kName, (device, properties) => new DevSpringBuffer(device, properties));
