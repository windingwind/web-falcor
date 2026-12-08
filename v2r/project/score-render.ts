/**
 * Renders the scoring set of one D146 item (answer, start, base, submitted snapshot on the held-out views).
 *
 *   npx vite-node v2r/project/score-render.ts -- --project DIR --bundle DIR --out DIR [--round r03] [--driver URL]
 *
 * Then: python3 v2r/project/score_d146.py --renders OUT   (distances and effect-score/3).
 */
import { renderScoringSet } from "./scoring.js";

const args = process.argv.slice(2).filter((a) => a !== "--");
const flag = (name: string): string | undefined => {
    const i = args.indexOf(name);
    return i >= 0 ? args[i + 1] : undefined;
};
const project = flag("--project");
const bundle = flag("--bundle");
const out = flag("--out");
if (!project || !bundle || !out) {
    console.error("usage: score-render.ts --project DIR --bundle DIR --out DIR [--round r03] [--driver URL]");
    process.exit(2);
}
const round = flag("--round");
const driver = flag("--driver");
const result = await renderScoringSet({
    projectDir: project,
    bundleDir: bundle,
    outDir: out,
    ...(round !== undefined ? { round } : {}),
    ...(driver !== undefined ? { driverUrl: driver } : {}),
});
const bad = Object.entries(result.programs).filter(([, p]) => p && !p.runnable);
console.log(JSON.stringify({ ok: bad.length === 0, out, programs: Object.fromEntries(Object.entries(result.programs).map(([k, p]) => [k, p?.runnable])) }));
process.exit(bad.some(([k]) => k !== "submitted") ? 1 : 0);
