/**
 * A444: Deprecated compatibility shim for the legacy RPI `ChromaticAberration` plugin — reroutes
 * directly to the conforming engine `SimplePostFX` node (`chromaticAberrationAmount`) with zero custom shader.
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

export class ChromaticAberration extends RenderPass {
    private shift = 2.0;
    private readonly inner: RenderPass;

    constructor(device: Device, props: Properties) {
        super(device);
        this.inner = createPass(device, "SimplePostFX", new Properties({ chromaticAberrationAmount: 0.2 }));
        this.setProperties(props);
    }

    override setProperties(props: Properties): void {
        const json = props.toJSON();
        for (const k of Object.keys(json)) {
            if (k !== "shift") throw new Error(`ChromaticAberration: unknown property '${k}'`);
        }
        const shift = json.shift !== undefined ? Number(json.shift) : this.shift;
        if (!Number.isFinite(shift) || shift < 0) {
            throw new Error(`ChromaticAberration: invalid shift ${shift}`);
        }
        this.shift = shift;
        this.inner.setProperties(new Properties({ chromaticAberrationAmount: Math.min(1, Math.max(0, shift / 10)) }));
    }

    override getProperties(): Properties {
        return new Properties({ shift: this.shift });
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

registerRenderPass("ChromaticAberration", (d, p) => new ChromaticAberration(d, p), {
    desc: "Deprecated compatibility shim rerouting ChromaticAberration to engine SimplePostFX (chromaticAberrationAmount)",
});
