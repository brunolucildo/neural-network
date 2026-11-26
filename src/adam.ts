// ADAM - Adaptive Moment Estimation optimizer
import { Tensor } from "./tensor.ts";
import type { Parameter } from "./types.ts";

export class Adam {
    // m = média de movimento exponencial dos gradientes
    private m: Map<string, Tensor> = new Map();
    // v = taxa de variação exponencial dos gradientes ao quadrado
    private v: Map<string, Tensor> = new Map();
    private t = 0;

    constructor(private learningRate: number, private beta1: number = 0.9, private beta2: number = 0.999, private epsilon: number = 1e-8) {}

    step(params: Parameter[]) {
        this.t++;

        for (const param of params) {
            if (param.grad == null) {
                throw new Error(`Gradient for parameter ${param.name} is null`);
            }

            // Cria entradas iniciais para m e v se não existirem ainda
            if (!this.m.has(param.name)){
                this.m.set(param.name, Tensor.zeros(param.data.shape));
                this.v.set(param.name, Tensor.zeros(param.data.shape));
            }

            const m = this.m.get(param.name)!;
            const v = this.v.get(param.name)!;
            const g = param.grad;

            for (let i = 0; i < param.data.data.length; i++) {
                const gi = g.data[i];

                m.data[i] = this.beta1 * m.data[i] + (1 - this.beta1) * gi;
                v.data[i] = this.beta2 * v.data[i] + (1 - this.beta2) * gi * gi;

                const mHat = m.data[i] / (1 - Math.pow(this.beta1, this.t));
                const vHat = v.data[i] / (1 - Math.pow(this.beta2, this.t));

                param.data.data[i] = param.data.data[i] - (this.learningRate * mHat / (Math.sqrt(vHat) + this.epsilon));
            }
        }

    }
}