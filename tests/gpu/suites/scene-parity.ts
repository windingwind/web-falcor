import { initScripting, Testbed, type Device } from "@web-falcor/falcor";

// The default public kit supplies Falcor's test_scenes. The archived corpus
// also includes separately staged production and inverse-rendering scenes.
// EXTRA_QUERY=sceneCorpus=1 selects that archive; bigScenes=1 selects the large scenes.
const query = new URLSearchParams(location.search);
const bigScenes = query.get("bigScenes") === "1";
const fullCorpus = query.get("sceneCorpus") === "1";

export async function* loadSceneParityCases<T>(device: Device, oracle: "content" | "stats") {
    const path = `/tests/oracle/out-native/scene-${oracle}${bigScenes ? "-big" : ""}.json`;
    const response = await fetch(path);
    if (!response.ok) throw new Error(`Could not load scene parity reference '${path}' (HTTP ${response.status})`);
    const native = await response.json() as Record<string, T>;
    const cases = Object.entries(native).filter(([scenePath]) =>
        bigScenes || fullCorpus || scenePath.startsWith("test_scenes/"));
    if (!cases.length) throw new Error(`No reference scenes selected from '${path}'`);

    await initScripting("/node_modules/pyodide");
    const testbed = new Testbed(device, { width: 64, height: 64, showFPS: false });
    testbed.clock.pause();
    for (const [scenePath, want] of cases) {
        // Both archived bunny entries describe one mesh and the Box material.
        // The current public media script also adds a Floor quad.
        const input = scenePath === "test_scenes/bunny.pyscene"
            ? "/tests/oracle/assets/scene-parity-bunny.pyscene"
            : scenePath;
        try {
            await testbed.loadScene(input);
            const scene = testbed.scene;
            if (!scene) throw new Error(`Testbed did not create scene '${scenePath}'`);
            await testbed.frame();
            yield { path: scenePath, want, scene, url: `${testbed.sceneBaseUrl}/${input.split("/").at(-1)}` };
        } finally {
            testbed.scene?.destroy();
            testbed.scene = null;
        }
    }
}
