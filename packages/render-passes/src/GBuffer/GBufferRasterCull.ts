import {
    CullMode, RasterizerState, RasterizerStateDesc, type GraphicsState, type Scene,
} from "@web-falcor/falcor";

const kNoCull = RasterizerState.create(new RasterizerStateDesc().setCullMode(CullMode.None));
const kFrontCull = RasterizerState.create(new RasterizerStateDesc().setCullMode(CullMode.Front));
const kBackCull = RasterizerState.create(new RasterizerStateDesc().setCullMode(CullMode.Back));

/**
 * Keep the hardware winding rule, except for draws whose material keeps both faces.
 * When `cullMode` is `CullMode.None` (unforced default), front faces and double-sided instances draw first,
 * followed by single-sided back faces (`bindSingleSidedBackFaces`) so quantized equal-depth `D32Float` ties
 * under `ComparisonFunc.Less` deterministically retain front faces while preserving back-face coverage.
 */
export function bindGBufferCullMode(
    pass: GPURenderPassEncoder,
    state: GraphicsState,
    layout: GPUPipelineLayout,
    scene: Scene,
    cullMode: CullMode,
): ((instanceID: number) => void) | undefined {
    const effective = cullMode === CullMode.None ? CullMode.Back : cullMode;
    const forcedState = effective === CullMode.Front ? kFrontCull : kBackCull;
    state.setRasterizerState(forcedState);
    const forcedPipeline = state.getGSO(layout).gpuPipeline;
    pass.setPipeline(forcedPipeline);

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

export function bindSingleSidedBackFaces(
    pass: GPURenderPassEncoder,
    state: GraphicsState,
    layout: GPUPipelineLayout,
): void {
    pass.setPipeline(state.setRasterizerState(kFrontCull).getGSO(layout).gpuPipeline);
}
