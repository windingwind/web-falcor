import {
    RenderPass, RenderPassReflection, ResourceBindFlags, ResourceFormat, registerRenderPass,
    type CompileData, type Device, type Properties, type RenderContext, type RenderData,
} from "@web-falcor/falcor";
import { PropertyReader } from "../Utils/PropertyReader.js";

export function mipPyramidLevels(width: number, height: number): number {
    return 1 + Math.floor(Math.log2(Math.max(width, height, 1)));
}

/** Publisher for scene-linear opaque color at progressively lower resolutions. */
export class SceneColorPyramid extends RenderPass {
    constructor(device: Device, props: Properties) {
        super(device);
        this.setProperties(props);
    }

    override setProperties(props: Properties): void {
        new PropertyReader("SceneColorPyramid", props).rejectUnknown();
    }

    override reflect({ defaultTexDims: [width, height] }: CompileData): RenderPassReflection {
        const reflection = new RenderPassReflection();
        reflection.addInput("color", "Linear opaque scene radiance")
            .texture2D(width, height, 1, 0)
            .format(ResourceFormat.RGBA32Float)
            .bindFlags(ResourceBindFlags.ShaderResource);
        reflection.addOutput("pyramid", "Scene color mip pyramid; level zero is the opaque scene")
            .texture2D(width, height, 1, mipPyramidLevels(width, height))
            .format(ResourceFormat.RGBA32Float)
            .bindFlags(ResourceBindFlags.RenderTarget | ResourceBindFlags.ShaderResource);
        return reflection;
    }

    override execute(ctx: RenderContext, data: RenderData): void {
        const color = data.getTexture("color")!;
        const pyramid = data.getTexture("pyramid")!;
        ctx.copySubresource(pyramid, 0, 0, color, 0, 0);
        pyramid.generateMips(ctx);
    }
}

registerRenderPass("SceneColorPyramid", (device, props) => new SceneColorPyramid(device, props));
