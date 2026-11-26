import { Tensor } from "./tensor.ts";
import { defaultCnnConfig, TinyCNN } from "./tiny-cnn.ts";

const model = new TinyCNN(defaultCnnConfig());
console.log(model.summary);

const image = Tensor.zeros([3, 32, 32]);
const pred = model.forward(image, true);

for (const a of model.activations) {
    console.log(a.name, a.shape);
}