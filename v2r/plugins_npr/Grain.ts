/**
 * A444: Deprecated compatibility shim for the legacy RPI `Grain` plugin — reroutes directly
 * to the conforming engine `SensorNoise` node with zero custom shader.
 */
import {
    Properties,
    RenderData,
    RenderPass,
    RenderPassReflection,
    createPass,
    registerRenderPass,
    type CompileData,
    type Device,
    type RenderContext,
} from "@web-falcor/falcor";
import "@web-falcor/render-passes";

const kAllowedKeys = new Set(["amount", "size", "noiseSource"]);

export class Grain extends RenderPass {
    private p = { amount: 0.05, size: 1.5, noiseSource: "hash" };
    private readonly inner: RenderPass;

    constructor(device: Device, props: Properties) {
        super(device);
        this.inner = createPass(device, "SensorNoise", new Properties({ readNoise: 0.05, shotNoise: 0.025, chroma: 0 }));
        this.setProperties(props);
    }

    override setProperties(props: Properties): void {
        const json = props.toJSON();
        for (const k of Object.keys(json)) {
            if (!kAllowedKeys.has(k)) throw new Error(`Grain: unknown property '${k}'`);
        }
        const amount = json.amount !== undefined ? Number(json.amount) : this.p.amount;
        const size = json.size !== undefined ? Number(json.size) : this.p.size;
        const noiseSource = json.noiseSource !== undefined ? String(json.noiseSource) : this.p.noiseSource;
        if (!Number.isFinite(amount) || amount < 0) throw new Error(`Grain: invalid amount ${amount}`);
        if (!Number.isFinite(size) || size <= 0) throw new Error(`Grain: invalid size ${size}`);
        if (noiseSource !== "hash" && noiseSource !== "input") {
            throw new Error(`Grain: noiseSource must be 'hash' or 'input', got ${JSON.stringify(noiseSource)}`);
        }
        this.p = { amount, size, noiseSource };
        this.inner.setProperties(new Properties({ readNoise: amount, shotNoise: amount * 0.5, chroma: 0 }));
    }

    override getProperties(): Properties {
        return new Properties({ ...this.p });
    }

    override reflect(cd: CompileData): RenderPassReflection {
        return this.inner.reflect(cd);
    }

    override compile(ctx: RenderContext, cd: CompileData): void {
        this.inner.compile(ctx, cd);
    }

    override execute(ctx: RenderContext, rd: RenderData): void {
        this.inner.execute(ctx, rd);
    }
}

registerRenderPass("Grain", (d, p) => new Grain(d, p), {
    desc: "Deprecated compatibility shim rerouting Grain to engine SensorNoise",
});
