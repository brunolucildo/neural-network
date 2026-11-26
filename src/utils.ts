import { Tensor } from "./tensor.ts";

export function randomMatrix(rows: number, cols: number, seed: number): Tensor{    
    let state = seed;
    const data: number[] = [];

    for (let i = 0; i < rows * cols; i++) {
        state = (state * 1664525 + 1013904223) % 4294967296; // Linear congruential generator
        const u = state / 4294967296; // Normalize to [0, 1)
        data.push((u - 0.5) * 2); // Scale to [-1, 1]
    }
    return new Tensor(new Float64Array(data), [rows, cols]);
}