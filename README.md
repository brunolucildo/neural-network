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

Aceita `.jpg`, `.jpeg`, `.png`, `.heic` e `.heif`. É preciso treinar antes, para existir o arquivo `models/day-vs-night.json` (o repositório já inclui um).

## Reproduzindo (passo a passo)

Saídas reais, geradas neste repositório com Node 24 no Windows.

**1. Instalar**

```powershell
npm install
```

**2. Treinar** (50 épocas, cerca de 3m40s)

```powershell
npx tsx cli/train.ts
```

Saída esperada (resumida; o log completo, época por época, está em [logs/train-output.txt](logs/train-output.txt)):

```
Epoch 1/50
  train loss=0.3236  acc=89.5%
  val   loss=0.3483  acc=86.4%
Epoch 2/50
  train loss=0.1291  acc=96.7%
  val   loss=0.2109  acc=93.2%
...
Epoch 50/50
  train loss=0.0000  acc=100.0%
  val   loss=0.1433  acc=97.7%
Model has overfitted!
Test accuracy: 95.7%
Training completed
```

O treino é **determinístico**: pesos iniciais e ordem de embaralhamento usam sementes fixas. Retreinar com o mesmo código e o mesmo dataset gera um modelo idêntico ao de `models/day-vs-night.json` (verificado comparando os 16.857 parâmetros: diferença máxima 0). Se você mudar o dataset, os números mudam.

**3. Prever**

```powershell
npx tsx cli/predict.ts dataset/test/day/commons-day-128.jpg
```

```
Based on my prediction: Day (99.9997%) vs Night (0.0003%)
I have detected a day
```

```powershell
npx tsx cli/predict.ts dataset/test/night/commons-night-116.jpg
```

```
Based on my prediction: Day (0.0012%) vs Night (99.9988%)
I have detected a night
```

## Resultados

| Conjunto | Imagens | Acurácia |
|---|---|---|
| Treino | 210 | 100,0% |
| Validação | 44 | 97,7% (43/44) |
| Teste | 46 | 95,7% (44/46) |

A loss de treino chega a ~0 já perto da época 20, enquanto a loss de validação para de melhorar em ~0,10 (mínimo de 0,0808 na época 7). Isso é overfitting: o modelo memoriza o treino, e o treino avisa com `Model has overfitted!`. Por isso o modelo salvo é o da época 50, e não o melhor da validação. Parar mais cedo (por volta da época 7) seria uma melhoria simples.

Atenção: o conjunto de teste vem da mesma fonte do treino (Commons), então 95,7% provavelmente é otimista para fotos de outros ambientes.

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

- O dataset é pequeno (210 imagens de treino). Há overfitting, como mostra o log em [logs/train-output.txt](logs/train-output.txt).
- As fotos de noite são, em boa parte, cenas urbanas (skylines). O modelo pode ter aprendido "cidade escura" em vez de "noite" em geral, então pode errar em ambientes diferentes, como interiores ou noites claras.
- É uma implementação didática, sem GPU nem mini-batches. Treinos longos são lentos.
