import { Neuron } from "./neuron";
import { BinaryCrossEntropy } from "./bce";
import { Tensor } from "./tensor";

const bce = new BinaryCrossEntropy();

export function backPropagation(
    neuron: Neuron,
    inputs: number[],
    target: number
) {
    const prediction = neuron.forward(inputs);
    const predictionTensor = new Tensor(new Float64Array([prediction]), [1, 1]);
    const targetTensor = new Tensor(new Float64Array([target]), [1, 1]);
    const loss = bce.forward(predictionTensor, targetTensor);

    const dLoss_dPrediction = (prediction - target) / (prediction * (1 - prediction) + 1e-15);

    const dPred_DZ = prediction * (1 - prediction);
    const dl_dZ = dLoss_dPrediction * dPred_DZ;

    const weightGrads = inputs.map(input => dl_dZ * input);
    const biasGrad = dl_dZ;

    return {
        prediction,
        loss,
        weightGrads,
        biasGrad
    }
} 