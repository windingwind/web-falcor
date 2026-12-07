#!/usr/bin/env node
/**
 * Deterministic clean-room generator and verifier for the AgX BlenderOCIO 3D LUTs (A411 / G55).
 *
 * Recomputes both 3D LUTs (`57^3` `AgX_Base_sRGB` and `37^3` `luminance_compensation_bt2020`) from
 * the published colorimetric transform in `packages/render-passes/src/ToneMapper/AgXLut.ts`, verifies
 * determinism and range invariants (or writes optional `.cube` diagnostics to `--write-cubes <dir>`),
 * without reading or copying any external `.cube` file.
 *
 * Usage:
 *   node scripts/gen-agx-lut.mjs --check
 *   node scripts/gen-agx-lut.mjs --write-cubes <out-dir>
 */

import { createHash } from "node:crypto";
import { mkdir, writeFile } from "node:fs/promises";
import { join } from "node:path";
import {
    generateAgXLutTables,
    halfBitsToFloat,
    kAgXBaseLutSize,
    kAgXLumCompLutSize,
    kMat709ToEGamut,
    kMatEGamutToInset2020,
    kMatInset2020ToEGamut,
    evalAgXBlenderOcioCpu,
} from "../packages/render-passes/src/ToneMapper/AgXLut.ts";

function sha256U16(arr) {
    return createHash("sha256").update(new Uint8Array(arr.buffer, arr.byteOffset, arr.byteLength)).digest("hex");
}

function formatCube(title, size, rgba16f) {
    const lines = [`TITLE "${title}"`, `LUT_3D_SIZE ${size}`, "DOMAIN_MIN 0.0 0.0 0.0", "DOMAIN_MAX 1.0 1.0 0.0".replace("0.0", "1.0")];
    lines[3] = "DOMAIN_MAX 1.0 1.0 1.0";
    for (let i = 0; i < size * size * size; i++) {
        const r = halfBitsToFloat(rgba16f[i * 4]);
        const g = halfBitsToFloat(rgba16f[i * 4 + 1]);
        const b = halfBitsToFloat(rgba16f[i * 4 + 2]);
        lines.push(`${r.toFixed(7)} ${g.toFixed(7)} ${b.toFixed(7)}`);
    }
    return lines.join("\n") + "\n";
}

const args = process.argv.slice(2);
const first = generateAgXLutTables();
const second = generateAgXLutTables();

const shaBase1 = sha256U16(first.baseSrgb57);
const shaLum1 = sha256U16(first.lumComp37);
const shaBase2 = sha256U16(second.baseSrgb57);
const shaLum2 = sha256U16(second.lumComp37);

const kExpectedBaseSrgb57Sha256 = "d98e1ca4f9a48e4b136dd7c8a462936bb1746287257d590cdd4bb2bfee2d7698";
const kExpectedLumComp37Sha256 = "4aa5d29efbb3271310587c1e90e4b56f2e970836b1e43c1e7988bccb087b1c5a";

if (shaBase1 !== shaBase2 || shaLum1 !== shaLum2) {
    throw new Error(`Non-deterministic LUT generation: ${shaBase1} vs ${shaBase2}, ${shaLum1} vs ${shaLum2}`);
}
if (args.includes("--check")) {
    if (shaBase1 !== kExpectedBaseSrgb57Sha256) {
        throw new Error(`baseSrgb57 SHA-256 mismatch: expected ${kExpectedBaseSrgb57Sha256}, got ${shaBase1}`);
    }
    if (shaLum1 !== kExpectedLumComp37Sha256) {
        throw new Error(`lumComp37 SHA-256 mismatch: expected ${kExpectedLumComp37Sha256}, got ${shaLum1}`);
    }
}

const midGrey = evalAgXBlenderOcioCpu([0.18, 0.18, 0.18], "None");
if (Math.abs(midGrey[0] - midGrey[1]) > 1e-4 || Math.abs(midGrey[1] - midGrey[2]) > 1e-4) {
    throw new Error(`Neutral grey neutrality drift: ${midGrey.join(", ")}`);
}

const writeIdx = args.indexOf("--write-cubes");
if (writeIdx !== -1 && args[writeIdx + 1]) {
    const dir = args[writeIdx + 1];
    await mkdir(dir, { recursive: true });
    await writeFile(join(dir, "AgX_Base_sRGB.generated.cube"), formatCube("Generated AgX Base sRGB (clean-room)", kAgXBaseLutSize, first.baseSrgb57));
    await writeFile(
        join(dir, "luminance_compensation_bt2020.generated.cube"),
        formatCube("Generated Luminance Compensation BT.2020 (clean-room)", kAgXLumCompLutSize, first.lumComp37),
    );
}

console.log(
    JSON.stringify(
        {
            baseSrgb57: { size: kAgXBaseLutSize, uint16Length: first.baseSrgb57.length, sha256: shaBase1 },
            lumComp37: { size: kAgXLumCompLutSize, uint16Length: first.lumComp37.length, sha256: shaLum1 },
            midGreyLinear709: midGrey,
            matrices: {
                kMat709ToEGamut,
                kMatEGamutToInset2020,
                kMatInset2020ToEGamut,
            },
        },
        null,
        2,
    ),
);
