import { Neuron } from "./neuron.ts";

export type Example = {
    inputs: number[]; // pistas - feature verctor
    target: number;
    name?: string; // resultado esperado - ground truth value
}

export function accuracy(
    neuron: Neuron,
    examples: Example[],
    threshold = 0.5
) {
    let correct = 0;

    for (const example of examples) {
        const prediction = neuron.forward(example.inputs);
        const guess = prediction >= threshold ? 1 : 0;
        if (guess === example.target) {
            correct++;
        }
    }

    return correct / examples.length;
}

export function clamp(x: number, lo: number, hi: number) {
    return Math.max(lo, Math.min(hi, x));
}