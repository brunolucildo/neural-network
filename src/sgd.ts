import type { Parameter } from "./types.ts";

export class SGD {
    constructor(private learningRate: number) {}
    
    step(params: Parameter[]) {
        for (const param of params) {
            if (param.grad == null) {
                throw new Error(`Gradient for parameter ${param.name} is null`);
            }
            
            for (let i = 0; i < param.data.data.length; i++) {
                param.data.data[i] = param.data.data[i] - this.learningRate * param.grad.data[i];
            }
        }
    }    
}