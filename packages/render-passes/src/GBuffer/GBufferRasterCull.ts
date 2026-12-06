import {
    CullMode, RasterizerState, RasterizerStateDesc, type GraphicsState, type Scene,
} from "@web-falcor/falcor";

const kNoCull = RasterizerState.create(new RasterizerStateDesc().setCullMode(CullMode.None));
const kFrontCull = RasterizerState.create(new RasterizerStateDesc().setCullMode(CullMode.Front));
const kBackCull = RasterizerState.create(new RasterizerStateDesc().setCullMode(CullMode.Back));

/** Keep the hardware winding rule, except for draws whose material keeps both faces. */
export function bindGBufferCullMode(
    pass: GPURenderPassEncoder,
    state: GraphicsState,
    layout: GPUPipelineLayout,
    scene: Scene,
    cullMode: CullMode,
): ((instanceID: number) => void) | undefined {
    const forcedState = cullMode === CullMode.Front ? kFrontCull : kBackCull;
    state.setRasterizerState(cullMode === CullMode.None ? kNoCull : forcedState);
    const forcedPipeline = state.getGSO(layout).gpuPipeline;
    pass.setPipeline(forcedPipeline);
    if (cullMode === CullMode.None) return undefined;

    let currentPipeline = forcedPipeline;
    let doubleSidedPipeline: GPURenderPipeline | undefined;
    return (instanceID) => {
        let pipeline = forcedPipeline;
        if (scene.isDoubleSidedInstance(instanceID)) {
            doubleSidedPipeline ??= state.setRasterizerState(kNoCull).getGSO(layout).gpuPipeline;
            pipeline = doubleSidedPipeline;
        }
        if (pipeline !== currentPipeline) {
            pass.setPipeline(pipeline);
            currentPipeline = pipeline;
        }
    };
}
