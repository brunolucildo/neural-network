import path from "node:path";
import { loadModel } from "../src/io";
import { predictDayVsNight } from "../src/train";

const imagePath = process.argv[2];

if (!imagePath) {
    console.error("Uso: npx tsx cli/predict.ts <caminho-da-imagem>");
    process.exit(1);
}

const model = loadModel(path.join(process.cwd(), "models", "day-vs-night.json"));

predictDayVsNight(model, imagePath, 32).then(result => {
    console.log(`Based on my prediction: Day (${(result.day * 100).toFixed(4)}%) vs Night (${(result.night * 100).toFixed(4)}%)`);
    console.log(`I have detected a ${result.label.toLowerCase()}`);
});
