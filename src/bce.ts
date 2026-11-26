import { Tensor } from "./tensor";
import { clamp } from "./maths";

const EPS = 1e-15; // 0.000000000000001

export class BinaryCrossEntropy {
    lastPrediction?: Tensor;
    lastTarget?: Tensor;

    forward(prediction: Tensor, target: Tensor) {
        this.lastPrediction = prediction;
        this.lastTarget = target;

        let total = 0;
        for (let i = 0; i < prediction.data.length; i++) {
            const p = clamp(prediction.data[i], EPS, 1 - EPS);
            const y = target.data[i];
            total += - (y * Math.log(p) + (1 - y) * Math.log(1 - p));
        }

        return total / prediction.data.length;
    }

    backward(): Tensor {
        if (this.lastPrediction === null || this.lastTarget === null) {
            throw new Error("No forward pass has been computed.");
        }

        const pred = this.lastPrediction!;
        const target = this.lastTarget!;
        const n = pred?.data.length;

        return pred.map((p, i) => {
            const y = target.data[i];
            const clampedP = clamp(p, EPS, 1 - EPS);
            return (clampedP - y) / (clampedP * (1 - clampedP) * n);
        });
    }
}