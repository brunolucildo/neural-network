import { ImageDataset } from "./dataset.ts";
import { saveModel } from "./io.ts";
import { defaultCnnConfig, TinyCNN } from "./tiny-cnn.ts";
import { evaluate, trainCnn } from "./training-loop.ts";
import { loadImageAsTensor } from "./image-loader.ts";

export async function trainDayVsNight(
    options: {
        datasetRoot: string,
        epochs?: number,
        learningRate?: number,
        imageSize?: number,
        modelPath?: string
    }
) {
    const dataset = new ImageDataset(options.datasetRoot, options.imageSize ?? 32);
    const train = dataset.list("train").samples;
    const val = dataset.list("validation").samples;

    const config = defaultCnnConfig();
    const model = new TinyCNN(config);

    await trainCnn(model, dataset, train, val, {
        epochs: options.epochs ?? 0,
        learningRate: options.learningRate ?? 0.001
    });

    const test = dataset.list("test").samples;
    if (test.length > 0) {
        const testStats = await evaluate(model, dataset, test);
        console.log(`Test accuracy: ${(testStats.accuracy * 100).toFixed(1)}%`);
    }

    if (options.modelPath) {
        await saveModel(model, options.modelPath);
    }

    return model;
}

export async function predictDayVsNight(
    model: TinyCNN,
    imagePath: string,
    imageSize = 32
) {
    const image = await loadImageAsTensor(imagePath, imageSize);

    // A rede foi treinada com label 1 = night, então a saída é P(night).
    const night = model.forward(image).get(0, 0);
    const day = 1 - night;

    return {
        night,
        day,
        label: night >= 0.5 ? "Night" : "Day"
    };
}