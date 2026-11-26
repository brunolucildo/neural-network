import { Tensor } from "./tensor.ts";

export class ReLU {
    private lastInput?: Tensor;

    forward(input: Tensor): Tensor {
        this.lastInput = input;
        
        return input.map(value => Math.max(0, value));
    }

    backward(grad: Tensor): Tensor {
        return grad.map((g, i) => this.lastInput!.data[i] > 0 ? g : 0);
    }
}

export class Sigmoid {
    private lastInput?: Tensor;

    forward(input: Tensor): Tensor {
        this.lastInput = input;
        return input.map(value => 1 / (1 + Math.exp(-value)));
    }

    backward(grad: Tensor): Tensor {
        return grad.map((g, i) => {
            const sigmoid = 1 / (1 + Math.exp(-this.lastInput!.data[i]));
            return g * sigmoid * (1 - sigmoid);
        });
    }
}