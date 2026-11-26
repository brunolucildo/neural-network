# Neural Network from Scratch — Dia vs Noite

Uma rede neural convolucional (CNN) escrita do zero em TypeScript, **sem bibliotecas de machine learning**, que classifica uma foto como **dia** ou **noite**.

Tensores, convolução, max-pooling, camadas densas, backpropagation, função de perda e otimizador foram implementados à mão com fins educacionais. As únicas dependências são para ler imagens (`pngjs`, `jpeg-js`, `heic-decode`).

## Requisitos

- Node.js 18 ou superior (desenvolvido com Node 24)
- npm

## Instalação

```powershell
npm install
```

## Como usar

### Treinar

```powershell
npx tsx cli/train.ts
```

Treina com as imagens de `dataset/train`, mostra a loss e a acurácia de treino e validação a cada época, avisa quando detecta overfitting, avalia em `dataset/test` e salva o modelo em `models/day-vs-night.json`.

Os parâmetros (épocas, taxa de aprendizado, tamanho da imagem) ficam em [cli/train.ts](cli/train.ts).

### Prever

```powershell
npx tsx cli/predict.ts caminho\da\imagem.jpg
```

Exemplo de saída:

```
Based on my prediction: Day (99.9997%) vs Night (0.0003%)
I have detected a day
```

Aceita `.jpg`, `.jpeg`, `.png`, `.heic` e `.heif`. É preciso treinar antes, para existir o arquivo `models/day-vs-night.json`.

## Dataset

```
dataset/
  train/        day/  night/
  validation/   day/  night/
  test/         day/  night/
```

| Divisão | Papel | Day | Night |
|---|---|---|---|
| `train` | ajusta os pesos | 105 | 105 |
| `validation` | acompanha o overfitting a cada época | 22 | 22 |
| `test` | avaliação final, usada uma vez | 23 | 23 |

O rótulo é **0 = day** e **1 = night**, e a saída da rede é a probabilidade de noite.

As fotos vêm da [Wikimedia Commons](https://commons.wikimedia.org/) (licenças Creative Commons ou domínio público) e de capturas de tela feitas pelo autor. Autor, licença e link de cada imagem da Commons estão em [dataset/CREDITS.md](dataset/CREDITS.md).

Para usar suas próprias fotos, coloque-as nas pastas `day` e `night` de cada divisão. Os nomes dos arquivos não importam.

## Arquitetura

Entrada: `3 × 32 × 32` (RGB, normalizado entre 0 e 1; as imagens são redimensionadas por vizinho mais próximo).

```
Conv2D (4 filtros 3×3, padding 1) → ReLU → MaxPool 2×2
Conv2D (8 filtros 3×3, padding 1) → ReLU → MaxPool 2×2
Flatten (512)
Dense (32) → ReLU
Dense (1) → Sigmoid
```

- **Perda:** Binary Cross-Entropy
- **Otimizador:** Adam (taxa de aprendizado 0,001)
- **Treino:** uma imagem por passo (sem mini-batch), com as amostras embaralhadas a cada época

## Estrutura do código

| Arquivo | O que faz |
|---|---|
| [src/tensor.ts](src/tensor.ts) | Tensor multidimensional (`get`, `set`, `reshape`, `matmul`...) |
| [src/convolve2d.ts](src/convolve2d.ts) | Convolução 2D, camada `Conv2D` e seu backward |
| [src/max-pool-2x2-window.ts](src/max-pool-2x2-window.ts) | Camada `MaxPool2D` |
| [src/dense.ts](src/dense.ts) | Camada totalmente conectada |
| [src/activation.ts](src/activation.ts) | ReLU e Sigmoid |
| [src/bce.ts](src/bce.ts) | Binary Cross-Entropy |
| [src/adam.ts](src/adam.ts), [src/sgd.ts](src/sgd.ts) | Otimizadores |
| [src/tiny-cnn.ts](src/tiny-cnn.ts) | A CNN completa (forward, backward, parâmetros) |
| [src/dataset.ts](src/dataset.ts), [src/image-loader.ts](src/image-loader.ts) | Leitura das imagens e das divisões do dataset |
| [src/training-loop.ts](src/training-loop.ts) | Loop de treino, avaliação e detecção de overfitting |
| [src/io.ts](src/io.ts) | Salvar e carregar o modelo (JSON) |
| [src/train.ts](src/train.ts) | `trainDayVsNight` e `predictDayVsNight` |
| [cli/](cli) | Scripts de linha de comando (`train` e `predict`) |

Os demais arquivos de `src/` (`neuron.ts`, `back-propagation.ts`, `finite-difference.ts`, `trainable-mlp.ts`, `index.ts`) são experimentos anteriores com neurônios e uma MLP pequena.

## Limitações

- O dataset é pequeno (210 imagens de treino). Há risco de overfitting, e o próprio treino avisa quando acontece.
- As fotos de noite são, em boa parte, cenas urbanas (skylines). O modelo pode ter aprendido "cidade escura" em vez de "noite" em geral, então pode errar em ambientes diferentes, como interiores ou noites claras.
- É uma implementação didática, sem GPU nem mini-batches. Treinos longos são lentos.
