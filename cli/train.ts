import path from "node:path"
import ps from "node:process";
import { trainDayVsNight } from "../src/train.ts";

const root = ps.cwd();

trainDayVsNight({
    datasetRoot: path.join(root, "dataset"),
    modelPath: path.join(root, "models", "day-vs-night.json"),
    epochs: 50,
    learningRate: 0.001,
    imageSize: 32,
}).then(() => {
    console.log("Training completed");
});