import { Tensor } from "./tensor.ts";

export type Example = {
    inputs: Tensor; // pistas - feature verctor
    target: Tensor; // resultado esperado - ground truth value
}

export type Parameter = {
    name: string;
    data: Tensor; // valor do parâmetro (peso ou bias)
    grad: Tensor; // gradiente do parâmetro (peso ou bias)
};

export type Nullable<T> = T | null;