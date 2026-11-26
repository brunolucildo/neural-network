import { Tensor } from "./tensor.ts";

export class Dense {
    private lastInput?: Tensor; // Armazena as entradas da camada para uso no backward pass
    gradWeights?: Tensor; // Armazena os gradientes dos pesos para uso no backward pass
    gradBias?: Tensor; // Armazena os gradientes do bias para uso no backward pass

    constructor(
        public weights: Tensor,
        public bias: Tensor
    ) {}

    forward(input: Tensor): Tensor {
        this.lastInput = input;
        // Cada neuronio de saide é a soma ponderada de TODAS as entredas
        // Pesos no formato [entradas, saídas]: weights[i * outFeatures + o]
        const outFeatures = this.weights.shape[1];
        const output = new Float64Array(outFeatures);

        for (let o = 0; o < outFeatures; o++) {
            let sum = this.bias.data[o]; //Começa com o valor do bias para o neurônio

            for (let i = 0; i < input.data.length; i++) {
                // soma ponderada das entradas com os pesos do neurônio
                sum += input.data[i] * this.weights.data[i * outFeatures + o];
            }

            output[o] = sum; // armazena a soma ponderada no output
        }

        return new Tensor(output, [output.length]);
    }

    backward(gradOutput: Tensor): Tensor {
        const input = this.lastInput!;
        const inFeatures = input.data.length;
        const outFeatures = gradOutput.data.length;

        this.gradWeights = Tensor.zeros(this.weights.shape);
        this.gradBias = Tensor.zeros(this.bias.shape);
        const gradInput = new Float64Array(inFeatures);

        for (let o = 0; o < outFeatures; o++) {
            this.gradBias.data[o] += gradOutput.data[o];

            for (let i = 0; i < inFeatures; i++) {
                const wIdx = i * outFeatures + o;
                this.gradWeights.data[wIdx] += input.data[i] * gradOutput.data[o];
                gradInput[i] += gradOutput.data[o] * this.weights.data[wIdx];
            }
            
        }
        return new Tensor(gradInput, [inFeatures]);

    }
}