type Hinge = [number, number, number, number];

/** Interior edges of the regular grid, bucketed into disjoint groups in mesh order. */
export function clothHinges(columns: number, rows: number): Uint32Array {
    const first = new Map<number, { from: number; to: number; opposite: number }>();
    const colours: { vertices: Set<number>; hinges: Hinge[] }[] = [];
    const count = columns * rows;

    function addTriangle(triangle: [number, number, number]) {
        for (let i = 0; i < 3; i++) {
            const from = triangle[i]!;
            const to = triangle[(i + 1) % 3]!;
            const opposite = triangle[(i + 2) % 3]!;
            const key = Math.min(from, to) * count + Math.max(from, to);
            const earlier = first.get(key);
            if (!earlier) {
                first.set(key, { from, to, opposite });
                continue;
            }
            const hinge: Hinge = [earlier.opposite, opposite, earlier.from, earlier.to];
            let colour = colours.find(({ vertices }) => hinge.every((index) => !vertices.has(index)));
            if (!colour) {
                colour = { vertices: new Set(), hinges: [] };
                colours.push(colour);
            }
            colour.hinges.push(hinge);
            for (const index of hinge) colour.vertices.add(index);
        }
    }

    for (let y = 0; y + 1 < rows; y++) {
        for (let x = 0; x + 1 < columns; x++) {
            const i = y * columns + x;
            addTriangle([i, i + columns, i + 1]);
            addTriangle([i + 1, i + columns, i + columns + 1]);
        }
    }
    const total = colours.reduce((sum, { hinges }) => sum + hinges.length, 0);
    const records = [colours.length, total, 0, 0];
    let firstHinge = 0;
    for (const { hinges } of colours) {
        records.push(firstHinge, hinges.length, 0, 0);
        firstHinge += hinges.length;
    }
    for (const { hinges } of colours) {
        for (const hinge of hinges) records.push(...hinge);
    }
    return Uint32Array.from(records);
}
