import { TinyCNN, defaultCnnConfig } from "./tiny-cnn.ts";
import path from "node:path"
import * as fs from "fs";

type TrainedModelArtifact = {
    config: ReturnType<typeof defaultCnnConfig>,
    parameters: Record<string, number[]>
};

export function saveModel(model: TinyCNN, filePath: string) {
    const artifact: TrainedModelArtifact = {
        config: { ...model.config },
        parameters: {}
    };

    for (const p of model.parameters()) {
        artifact.parameters[p.name] = [...p.data.data];
    }

    fs.mkdirSync(path.dirname(filePath), { recursive: true });
    fs.writeFileSync(filePath, JSON.stringify(artifact));
}

export function loadModel(filePath: string): TinyCNN {
    const artifact = JSON.parse(
        fs.readFileSync(filePath, "utf-8"),
    ) as TrainedModelArtifact
    const model = new TinyCNN(artifact.config);

    for (const p of model.parameters()) {
        const values = artifact.parameters[p.name]

        if (!values) {
            throw new Error(`Missing parameter ${p.name} in ${filePath}`);
        }

        for (let i = 0; i < values.length; i++) {
            p.data.data[i] = values[i]
        }
    }

    return model;
}