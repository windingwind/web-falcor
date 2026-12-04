import type { RenderData, Texture } from "@web-falcor/falcor";

// Only producers that execute in the current graph run can publish a policy for a V-buffer.
const normalPolicyKey = "vbufferNormalPolicy";

export function setVBufferNormalPolicy(renderData: RenderData, adjust: boolean): void {
    const vbuffer = renderData.getTexture("vbuffer");
    if (!vbuffer) return;
    let policies = renderData.executionDictionary.get(normalPolicyKey) as WeakMap<Texture, boolean> | undefined;
    if (!policies) {
        policies = new WeakMap<Texture, boolean>();
        renderData.executionDictionary.set(normalPolicyKey, policies);
    }
    policies.set(vbuffer, adjust);
}

export function getVBufferNormalPolicy(renderData: RenderData, vbuffer: Texture): boolean {
    const policies = renderData.executionDictionary.get(normalPolicyKey) as WeakMap<Texture, boolean> | undefined;
    return policies?.get(vbuffer) === true;
}
