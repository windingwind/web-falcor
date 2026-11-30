/** Named glTF objects and the scene material indices their triangle primitives use (glTF material index = engine material
 *  ID on the glTF path; a primitive without a material uses ID 0, as GltfImporter does). Pure: parses only the JSON. */

interface GltfNode { name?: string; mesh?: number; children?: number[] }
interface GltfPrimitive { mode?: number; material?: number; attributes?: Record<string, number> }
interface GltfDoc {
    scene?: number;
    scenes?: { nodes?: number[] }[];
    nodes?: GltfNode[];
    meshes?: { primitives?: GltfPrimitive[] }[];
    materials?: { name?: string }[];
}

export interface ObjectMaterials {
    /** Node name -> sorted unique material IDs. Nodes without a name are not addressable. */
    readonly objects: ReadonlyMap<string, readonly number[]>;
    /** Material ID -> how many named or unnamed mesh nodes use it (> 1 means an edit also changes other objects). */
    readonly users: ReadonlyMap<number, number>;
}

function parseJson(bytes: Uint8Array): GltfDoc {
    if (bytes[0] === 0x67 && bytes[1] === 0x6c && bytes[2] === 0x54 && bytes[3] === 0x46) {
        const dv = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
        for (let offset = 12; offset + 8 <= bytes.byteLength;) {
            const length = dv.getUint32(offset, true);
            if (dv.getUint32(offset + 4, true) === 0x4e4f534a) {
                return JSON.parse(new TextDecoder().decode(bytes.subarray(offset + 8, offset + 8 + length))) as GltfDoc;
            }
            offset += 8 + length + ((4 - (length % 4)) % 4);
        }
        throw new Error("GLB has no JSON chunk.");
    }
    return JSON.parse(new TextDecoder().decode(bytes)) as GltfDoc;
}

export function gltfObjectMaterials(bytes: Uint8Array): ObjectMaterials {
    const doc = parseJson(bytes);
    const nodes = doc.nodes ?? [];
    const roots = doc.scenes?.[doc.scene ?? 0]?.nodes ?? [];
    const objects = new Map<string, Set<number>>();
    const users = new Map<number, number>();
    const seen = new Set<number>();
    const visit = (index: number) => {
        if (seen.has(index)) return;
        seen.add(index);
        const node = nodes[index];
        if (!node) return;
        if (node.mesh !== undefined) {
            const ids = new Set<number>();
            for (const prim of doc.meshes?.[node.mesh]?.primitives ?? []) {
                if ((prim.mode ?? 4) !== 4 || prim.attributes?.POSITION === undefined) continue;
                ids.add(prim.material ?? 0);
            }
            for (const id of ids) users.set(id, (users.get(id) ?? 0) + 1);
            if (node.name && ids.size) {
                const entry = objects.get(node.name) ?? new Set<number>();
                for (const id of ids) entry.add(id);
                objects.set(node.name, entry);
            }
        }
        for (const child of node.children ?? []) visit(child);
    };
    for (const root of roots) visit(root);
    return {
        objects: new Map([...objects].map(([name, ids]) => [name, [...ids].sort((a, b) => a - b)])),
        users,
    };
}
