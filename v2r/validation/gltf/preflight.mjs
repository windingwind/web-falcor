/** Run Khronos glTF 2.0 preflight with local external resources and no network fetches. */

import { readFile, realpath } from "node:fs/promises";
import { basename, dirname, isAbsolute, relative, resolve, sep } from "node:path";
import validator from "gltf-validator";

/** Validate a local asset and bound all referenced local files to its own directory. */
async function preflight(file) {
    const asset = await realpath(file);
    const directory = dirname(asset);
    return validator.validateBytes(new Uint8Array(await readFile(asset)), {
        uri: basename(asset),
        writeTimestamp: false,
        externalResourceFunction: async (uri) => {
            const decoded = decodeURIComponent(uri);
            if (isAbsolute(decoded) || /^[a-z][a-z0-9+.-]*:/i.test(decoded)) {
                throw new Error("External resources must be local relative files.");
            }
            const path = await realpath(resolve(directory, decoded));
            const within = relative(directory, path);
            if (!within || within === ".." || within.startsWith(".." + sep) || isAbsolute(within)) {
                throw new Error("External resource is outside the asset directory.");
            }
            return new Uint8Array(await readFile(path));
        },
    });
}

const [input, ...unused] = process.argv.slice(2);
if (!input || unused.length) throw new Error("Usage: node v2r/validation/gltf/preflight.mjs ASSET.glb|ASSET.gltf");
const result = await preflight(input);
console.log(JSON.stringify(result, null, 2));
if (result.issues.numErrors) process.exitCode = 1;
