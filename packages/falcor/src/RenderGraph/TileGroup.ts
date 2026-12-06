import { RuntimeError } from "../Core/Error.js";

export interface TileGroup {
    members: string[];
    extent: [number, number];
    order: "row-major";
}

export interface RenderTile {
    origin: [number, number];
    width: number;
    height: number;
}

export function readTileGroup(dict: Record<string, unknown>, known: ReadonlyMap<string, unknown>): TileGroup {
    const allowed = new Set(["members", "extent", "order"]);
    for (const key of Object.keys(dict)) {
        if (!allowed.has(key)) throw new RuntimeError(`GlassTileScopeMismatch: unknown tile group property '${key}'.`);
    }
    const { members, extent, order } = dict;
    if (!Array.isArray(members) || !members.length || members.some(n => typeof n !== "string" || !known.has(n))
        || new Set(members).size !== members.length || !Array.isArray(extent) || extent.length !== 2
        || extent.some(v => !Number.isSafeInteger(v) || v <= 0) || order !== "row-major")
        throw new RuntimeError("GlassTileScopeMismatch: expected distinct member nodes, positive tile extent and row-major order.");
    return { members: [...members], extent: [extent[0], extent[1]], order };
}

export function* frameTiles([w,h]: readonly [number,number], [tw,th]: readonly [number,number]): Generator<RenderTile> {
    for (let y = 0; y < h; y += th) {
        for (let x = 0; x < w; x += tw) {
            yield { origin: [x,y], width: Math.min(tw, w - x), height: Math.min(th, h - y) };
        }
    }
}
