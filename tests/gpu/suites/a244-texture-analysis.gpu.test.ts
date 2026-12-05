/**
 * A244: material texture analysis is one GPU path, so the same scene folds the same textures on every load.
 * Arcade has 15 non-constant PNGs; before A244 the VideoFrame/canvas analysis made a load keep 15, 11 or 9.
 */

import { LogLevel, Logger, initScripting, runSceneScript, type TextureAnalysis } from "@web-falcor/falcor";
import { gpuTest, expectEq } from "../harness/registry.js";

gpuTest("TextureAnalysis.arcadeTextureCountAndFoldedSetAreStable", async ({ device }) => {
    await initScripting("/node_modules/pyodide");
    const script = await (await fetch("/Falcor/media/Arcade/Arcade.pyscene")).text();
    const seen: string[] = [];
    const level = Logger.level;
    const originalDebug = Logger.debug;
    Logger.level = LogLevel.Debug;
    Logger.debug = (msg: string) => {
        // Analysis lines only: A246 also logs "read on the GPU for CPU integration" for emissive textures.
        if (msg.startsWith("TextureManager: texture ") && msg.includes("analysed on the GPU")) seen.push(msg);
    };
    const loads: { count: number; folded: string }[] = [];
    try {
        for (let i = 0; i < 3; i++) {
            const scene = await runSceneScript(device, script, "/Falcor/media/Arcade");
            const tm = scene.textureManager;
            const summary: string[] = [];
            for (let id = 0; id < tm.count; id++) {
                const a = tm.analyze(id) as TextureAnalysis;
                // The folded set: which channel masks (R 1, G 2, B 4, A 8) are constant per texture.
                summary.push(`${id}:${[1, 2, 4, 8].map((m) => (a.isConstant(m) ? "c" : "v")).join("")}:${a.path}`);
            }
            loads.push({ count: tm.count, folded: summary.join(" ") });
        }
    } finally {
        Logger.level = level;
        Logger.debug = originalDebug;
    }
    expectEq(loads[0]!.count, 15, "Arcade texture count");
    // Exact, not just stable: uni-diag's CPU decode of the 15 Arcade PNGs (A244 review N1). Every texture varies; only
    // CheckerTile_Specular and Wall_Specular have constant R and B (G varies); alpha is constant in all 15.
    const patterns = new Map<string, number>();
    for (const entry of loads[0]!.folded.split(" ")) {
        const pattern = entry.split(":")[1]!;
        patterns.set(pattern, (patterns.get(pattern) ?? 0) + 1);
    }
    expectEq([...patterns.entries()].sort(), [["cvcc", 2], ["vvvc", 13]], "per-texture constancy masks (R,G,B,A) match the CPU decode");
    expectEq(loads[1]!, loads[0]!, "second load: same count and folded set");
    expectEq(loads[2]!, loads[0]!, "third load: same count and folded set");
    expectEq(seen.length >= 45, true, `one analysis log per texture and load (${seen.length} lines)`);
    expectEq(
        seen.every((m) => m.endsWith("(gpu-rgba8)") || m.endsWith("(gpu-bc)")),
        true,
        "every texture logged a GPU path",
    );
});
