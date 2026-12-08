/**
 * A444: Deprecated compatibility shim for the legacy RPI `Pixelate` plugin — reroutes directly
 * to the conforming engine `PixelateV2` node (`mode: "avg"`) with zero custom shader.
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

export class Pixelate extends RenderPass {
    private block = 4;
    private readonly inner: RenderPass;

    constructor(device: Device, props: Properties) {
        super(device);
        this.inner = createPass(device, "PixelateV2", new Properties({ block: 4, mode: "avg" }));
        this.setProperties(props);
    }

    override setProperties(props: Properties): void {
        const json = props.toJSON();
        for (const k of Object.keys(json)) {
            if (k !== "block") throw new Error(`Pixelate: unknown property '${k}'`);
        }
        const block = json.block !== undefined ? Number(json.block) : this.block;
        if (!Number.isFinite(block) || block < 1 || block > 32) {
            throw new Error(`Pixelate: block must be in [1, 32], got ${block}`);
        }
        this.block = block;
        this.inner.setProperties(new Properties({ block, mode: "avg" }));
    }

    override getProperties(): Properties {
        return new Properties({ block: this.block });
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

registerRenderPass("Pixelate", (d, p) => new Pixelate(d, p), {
    desc: "Deprecated compatibility shim rerouting Pixelate to engine PixelateV2",
});
