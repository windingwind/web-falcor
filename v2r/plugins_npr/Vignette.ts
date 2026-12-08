/**
 * A444: Deprecated compatibility shim for the legacy RPI `Vignette` plugin — reroutes directly
 * to the conforming engine `SimplePostFX` node (`vignetteAmount`) with zero custom shader.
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

const kAllowedKeys = new Set(["strength", "radius", "softness"]);

export class Vignette extends RenderPass {
    private p = { strength: 0.5, radius: 0.6, softness: 0.5 };
    private readonly inner: RenderPass;

    constructor(device: Device, props: Properties) {
        super(device);
        this.inner = createPass(device, "SimplePostFX", new Properties({ vignetteAmount: 0.5 }));
        this.setProperties(props);
    }

    override setProperties(props: Properties): void {
        const json = props.toJSON();
        for (const k of Object.keys(json)) {
            if (!kAllowedKeys.has(k)) throw new Error(`Vignette: unknown property '${k}'`);
        }
        const strength = json.strength !== undefined ? Number(json.strength) : this.p.strength;
        const radius = json.radius !== undefined ? Number(json.radius) : this.p.radius;
        const softness = json.softness !== undefined ? Number(json.softness) : this.p.softness;
        if (!Number.isFinite(strength) || strength < 0) throw new Error(`Vignette: invalid strength ${strength}`);
        if (!Number.isFinite(radius) || radius < 0) throw new Error(`Vignette: invalid radius ${radius}`);
        if (!Number.isFinite(softness) || softness < 0) throw new Error(`Vignette: invalid softness ${softness}`);
        this.p = { strength, radius, softness };
        this.inner.setProperties(new Properties({ vignetteAmount: Math.min(1, Math.max(0, strength)) }));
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

registerRenderPass("Vignette", (d, p) => new Vignette(d, p), {
    desc: "Deprecated compatibility shim rerouting Vignette to engine SimplePostFX (vignetteAmount)",
});
