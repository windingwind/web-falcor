/**
 * Builds small glTF 2.0 documents (JSON with one embedded base64 buffer) for the animated-light tests: a white floor,
 * KHR_lights_punctual lights on nodes, and animation channels addressed either by node/path or by KHR_animation_pointer.
 * Shared by the CPU tests (GltfImporter.parseToDescs) and the GPU tests (GltfImporter.importFromBytes).
 */

/** A KHR_lights_punctual light definition. */
export interface FixtureLight {
    readonly type: "point" | "spot" | "directional";
    readonly color?: readonly [number, number, number];
    readonly intensity?: number;
    readonly spot?: { readonly innerConeAngle: number; readonly outerConeAngle: number };
}

/** A node carrying a light (index into `lights`) at a translation/rotation. */
export interface FixtureNode {
    readonly light?: number;
    readonly translation?: readonly [number, number, number];
    readonly rotation?: readonly [number, number, number, number];
}

/** One animation channel: either a node/path target or a KHR_animation_pointer string. */
export interface FixtureChannel {
    readonly node?: number;
    readonly path?: "translation" | "rotation" | "scale";
    readonly pointer?: string;
    readonly times: readonly number[];
    /** Flattened output values; CUBICSPLINE carries [inTangent, value, outTangent] per key. */
    readonly values: readonly number[];
    readonly interpolation?: "LINEAR" | "STEP" | "CUBICSPLINE";
}

export interface FixtureOptions {
    readonly lights: readonly FixtureLight[];
    readonly nodes: readonly FixtureNode[];
    readonly channels: readonly FixtureChannel[];
    /** Half extent of the square white floor at y = 0 (metres, default 1); the importer needs at least one mesh. */
    readonly floorHalfSize?: number;
}

// glTF accessor enums (glTF 2.0 specification, section 5.1).
const kFloat = 5126;
const kUnsignedInt = 5125;
const kAccessorTypes: Readonly<Record<number, string>> = { 1: "SCALAR", 2: "VEC2", 3: "VEC3", 4: "VEC4" };

/** Encodes the fixture as a .gltf JSON document in UTF-8 bytes. */
export function buildLightAnimationGltf(options: FixtureOptions): Uint8Array {
    const chunks: Uint8Array[] = [];
    const bufferViews: { buffer: number; byteOffset: number; byteLength: number }[] = [];
    const accessors: Record<string, unknown>[] = [];
    let byteLength = 0;

    const addAccessor = (data: Float32Array | Uint32Array, components: number, extra: Record<string, unknown> = {}): number => {
        const bytes = new Uint8Array(data.buffer.slice(0));
        bufferViews.push({ buffer: 0, byteOffset: byteLength, byteLength: bytes.byteLength });
        chunks.push(bytes);
        byteLength += bytes.byteLength;
        accessors.push({
            bufferView: bufferViews.length - 1,
            componentType: data instanceof Float32Array ? kFloat : kUnsignedInt,
            count: data.length / components,
            type: kAccessorTypes[components],
            ...extra,
        });
        return accessors.length - 1;
    };

    const nodes: Record<string, unknown>[] = options.nodes.map((node) => ({
        ...(node.translation ? { translation: [...node.translation] } : {}),
        ...(node.rotation ? { rotation: [...node.rotation] } : {}),
        ...(node.light !== undefined ? { extensions: { KHR_lights_punctual: { light: node.light } } } : {}),
    }));
    const meshes: Record<string, unknown>[] = [];
    const floor = options.floorHalfSize ?? 1;
    if (floor > 0) {
        const positions = new Float32Array([-floor, 0, -floor, floor, 0, -floor, floor, 0, floor, -floor, 0, floor]);
        const normals = new Float32Array([0, 1, 0, 0, 1, 0, 0, 1, 0, 0, 1, 0]);
        // Counter-clockwise seen from +y, so the floor faces the lights above it.
        const indices = new Uint32Array([0, 2, 1, 0, 3, 2]);
        const position = addAccessor(positions, 3, { min: [-floor, 0, -floor], max: [floor, 0, floor] });
        const normal = addAccessor(normals, 3);
        const index = addAccessor(indices, 1);
        meshes.push({ primitives: [{ attributes: { POSITION: position, NORMAL: normal }, indices: index, material: 0 }] });
        nodes.push({ mesh: 0 });
    }

    const samplers: Record<string, unknown>[] = [];
    const channels: Record<string, unknown>[] = [];
    for (const channel of options.channels) {
        const interpolation = channel.interpolation ?? "LINEAR";
        const blocks = interpolation === "CUBICSPLINE" ? 3 : 1;
        const components = channel.values.length / (channel.times.length * blocks);
        const input = addAccessor(Float32Array.from(channel.times), 1, {
            min: [Math.min(...channel.times)],
            max: [Math.max(...channel.times)],
        });
        const output = addAccessor(Float32Array.from(channel.values), components);
        samplers.push({ input, output, interpolation });
        const target = channel.pointer
            ? { path: "pointer", extensions: { KHR_animation_pointer: { pointer: channel.pointer } } }
            : { node: channel.node, path: channel.path };
        channels.push({ sampler: samplers.length - 1, target });
    }

    const buffer = new Uint8Array(byteLength);
    let offset = 0;
    for (const chunk of chunks) {
        buffer.set(chunk, offset);
        offset += chunk.byteLength;
    }
    const document = {
        asset: { version: "2.0" },
        extensionsUsed: ["KHR_lights_punctual", "KHR_animation_pointer"],
        extensions: { KHR_lights_punctual: { lights: options.lights.map((light) => ({ ...light })) } },
        scene: 0,
        scenes: [{ nodes: nodes.map((_node, index) => index) }],
        nodes,
        meshes,
        materials: [{ pbrMetallicRoughness: { baseColorFactor: [0.8, 0.8, 0.8, 1], metallicFactor: 0, roughnessFactor: 1 } }],
        accessors,
        bufferViews,
        buffers: [{ byteLength, uri: `data:application/octet-stream;base64,${toBase64(buffer)}` }],
        animations: channels.length > 0 ? [{ samplers, channels }] : [],
    };
    return new TextEncoder().encode(JSON.stringify(document));
}

/** Quaternion product a × b (x, y, z, w), used to compose authored light orientations. */
export function multiplyQuaternions(a: readonly number[], b: readonly number[]): [number, number, number, number] {
    const [ax, ay, az, aw] = a as [number, number, number, number];
    const [bx, by, bz, bw] = b as [number, number, number, number];
    return [
        aw * bx + ax * bw + ay * bz - az * by,
        aw * by - ax * bz + ay * bw + az * bx,
        aw * bz + ax * by - ay * bx + az * bw,
        aw * bw - ax * bx - ay * by - az * bz,
    ];
}

/** Rotation of `angle` radians about a unit axis, as an (x, y, z, w) quaternion. */
export function axisAngleQuaternion(axis: readonly [number, number, number], angle: number): [number, number, number, number] {
    const half = 0.5 * angle;
    const sine = Math.sin(half);
    return [axis[0] * sine, axis[1] * sine, axis[2] * sine, Math.cos(half)];
}

function toBase64(bytes: Uint8Array): string {
    let text = "";
    for (const byte of bytes) text += String.fromCharCode(byte);
    return btoa(text);
}
