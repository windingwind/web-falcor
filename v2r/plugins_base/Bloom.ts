/**
 * A444: Deprecated compatibility shim for the legacy RPI `Bloom` plugin — reroutes directly
 * to the conforming engine `SimplePostFX` node (`bloomAmount`) with zero custom shader.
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

const kAllowedKeys = new Set(["threshold", "intensity", "radius"]);

export class Bloom extends RenderPass {
    private p = { threshold: 0.8, intensity: 0.5, radius: 10 };
    private readonly inner: RenderPass;

    constructor(device: Device, props: Properties) {
        super(device);
        this.inner = createPass(device, "SimplePostFX", new Properties({ bloomAmount: 0.5 }));
        this.setProperties(props);
    }

    override setProperties(props: Properties): void {
        const json = props.toJSON();
        for (const k of Object.keys(json)) {
            if (!kAllowedKeys.has(k)) throw new Error(`Bloom: unknown property '${k}'`);
        }
        const threshold = json.threshold !== undefined ? Number(json.threshold) : this.p.threshold;
        const intensity = json.intensity !== undefined ? Number(json.intensity) : this.p.intensity;
        const radius = json.radius !== undefined ? Number(json.radius) : this.p.radius;
        if (!Number.isFinite(threshold) || threshold < 0) throw new Error(`Bloom: invalid threshold ${threshold}`);
        if (!Number.isFinite(intensity) || intensity < 0) throw new Error(`Bloom: invalid intensity ${intensity}`);
        if (!Number.isFinite(radius) || radius < 0) throw new Error(`Bloom: invalid radius ${radius}`);
        this.p = { threshold, intensity, radius };
        this.inner.setProperties(new Properties({ bloomAmount: Math.min(1, Math.max(0, intensity)) }));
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

registerRenderPass("Bloom", (d, p) => new Bloom(d, p), {
    desc: "Deprecated compatibility shim rerouting Bloom to engine SimplePostFX (bloomAmount)",
});
