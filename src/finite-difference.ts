import { Neuron } from "./neuron.ts";
import { BinaryCrossEntropy } from "./bce.ts";
import { Tensor } from "./tensor.ts";

type Output = {
    weightGrads: number[];
    biasGrad: number;
}

const EPSILON = 1e-5; // 0.00001

const bce = new BinaryCrossEntropy();

export function numericalGradientForNeuron(neuron: Neuron, inputs: number[], target: number): Output {
    const lossFn = (n: Neuron) => {
        const prediction = n.forward(inputs);
        const predictionTensor = new Tensor(new Float64Array([prediction]), [1, 1]);
        const targetTensor = new Tensor(new Float64Array([target]), [1, 1]);
        return bce.forward(predictionTensor, targetTensor);
    }

    const weightGrads: number[] = [];

    for (let i = 0; i < neuron.weights.length; i++) {
        const originalWeight = neuron.weights[i];        
        neuron.weights[i] = originalWeight + EPSILON;
        const lossPlus = lossFn(neuron);

        neuron.weights[i] = originalWeight - EPSILON;
        const lossMinus = lossFn(neuron);

        const grad = (lossPlus - lossMinus) / (2 * EPSILON);

        weightGrads.push(grad);
    }

    
    const originalBias = neuron.bias;
    neuron.bias = originalBias + EPSILON;
    const lossPlus = lossFn(neuron);

    neuron.bias = originalBias - EPSILON;
    const lossMinus = lossFn(neuron);

    const biasGrad = (lossPlus - lossMinus) / (2 * EPSILON); 

    return {
        weightGrads,
        biasGrad: biasGrad
    };
}