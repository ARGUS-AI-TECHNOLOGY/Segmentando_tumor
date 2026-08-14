# Segmentação Binária de Tumores Ovarianos — MMOTU

Pipeline para treinar e avaliar modelos de segmentação binária (tumor vs. fundo) em imagens de ultrassom ovariano, usando o subconjunto **OTU_2d** da base [MMOTU](https://github.com/cv516Buaa/MMOTU_DS2Net). Objetivo: servir de benchmark reprodutível para comparação de arquiteturas nessa tarefa.

## Estrutura do repositório

```
.
├── dataset.py           # Dataset PyTorch (lê images/ + annotations/ + split .txt)
├── transforms.py        # Pipeline de data augmentation (albumentations)
├── split_train_val.py   # Divide o train.txt original em train/val, gera test.txt
├── train.py              # Treino (U-Net + ResNet34), salva checkpoint e histórico
├── evaluate.py            # Avaliação final no teste: métricas + gráficos
├── requirements.txt
└── .gitignore
```

## Pré-requisitos

- Python 3.10+
- GPU com CUDA é recomendado (o pipeline roda em CPU também, só que bem mais devagar)

## Instalação

```bash
git clone git@github.com:ARGUS-AI-TECHNOLOGY/Segmentando_tumor.git
cd Segmentando_tumor

python3 -m venv venv
source venv/bin/activate      # Linux/Mac

pip install -r requirements.txt
```

> Se precisar de uma versão específica do PyTorch com suporte à sua GPU/CUDA, veja o instalador oficial em [pytorch.org](https://pytorch.org/get-started/locally/) antes de rodar o `pip install -r requirements.txt`.

## Preparando a base de dados

Os dados **não estão neste repositório** (são grandes e têm termos de uso próprios do hospital que os coletou). Baixe pelo repositório oficial ou pelo espelho no Kaggle:

- Repositório oficial (código + link pros dados): https://github.com/cv516Buaa/MMOTU_DS2Net
- Artigo original: https://arxiv.org/pdf/2207.06799
- Espelho no Kaggle: https://www.kaggle.com/datasets/orvile/mmotu-ovarian-ultrasound-images-dataset

Depois de baixar e extrair, a estrutura esperada é:

```
OTU_2d/
├── images/           # 1469 imagens .JPG
├── annotations/       # máscaras .PNG (usamos o sufixo _binary_binary.PNG)
├── train.txt
└── val.txt
```

Coloque a pasta `OTU_2d/` na raiz do repositório (ela já está no `.gitignore`, então não será commitada).

### Gerando os splits de treino/validação/teste

```bash
python3 create_splits.py --root_dir ./OTU_2d --train_frac 0.70 --val_frac 0.15 --test_frac 0.15
```

Isso lê a lista de imagens em `images/` e gera, de forma reprodutível (seed fixa):
- `train.txt` — 1028 imagens (70%)
- `val.txt` — 220 imagens (15%) — usado durante o treino, pra salvar o melhor checkpoint
- `test.txt` — 221 imagens (15%) — usado **uma única vez**, na avaliação final

> **Limitação metodológica a documentar no artigo**: esse split é feito em nível de *imagem*, não de *paciente* — a base pública não disponibiliza ID de paciente, então não é possível garantir que imagens do mesmo paciente não fiquem espalhadas entre treino/val/teste.

## Treinando

```bash
python3 train.py --root_dir ./OTU_2d --epochs 50 --batch_size 8 --img_size 512
```

**Se sua GPU tiver pouca VRAM** (≤4GB), comece mais conservador:

```bash
python3 train.py --root_dir ./OTU_2d --epochs 50 --batch_size 2 --img_size 256
```

Principais argumentos:

| Argumento | Padrão | Descrição |
|---|---|---|
| `--root_dir` | *(obrigatório)* | Caminho pra pasta `OTU_2d` |
| `--epochs` | 50 | Número de épocas |
| `--batch_size` | 8 | Reduza se der `CUDA out of memory` |
| `--img_size` | 512 | Resolução de entrada (reduza pra treinar mais rápido/leve) |
| `--lr` | 1e-4 | Taxa de aprendizado |
| `--encoder` | resnet34 | Encoder do U-Net (qualquer um suportado pelo `segmentation-models-pytorch`) |
| `--out_dir` | ./checkpoints | Onde salvar checkpoint, config e histórico |

Ao final, ficam salvos em `--out_dir`:
- `best_<encoder>.pth` — pesos do melhor modelo (maior IoU de validação)
- `config.json` — hiperparâmetros usados no treino
- `history.json` — loss/IoU/Dice por época

## Avaliando (conjunto de teste)

Rodar **uma única vez**, depois que o treino terminar, usando o melhor checkpoint:

```bash
python3 evaluate.py \
  --root_dir ./OTU_2d \
  --checkpoint ./checkpoints/best_resnet34.pth \
  --history ./checkpoints/history.json \
  --img_size 256
```

Gera em `--out_dir` (padrão `./results`):

| Arquivo | Conteúdo |
|---|---|
| `metrics_summary.md` / `.json` | IoU, Dice, Precisão, Recall, Especificidade, Acurácia, AUC-ROC |
| `training_curves.png` | Loss e IoU/Dice por época |
| `confusion_matrix.png` | Matriz de confusão em nível de pixel |
| `roc_curve.png` | Curva ROC com AUC |
| `iou_dice_boxplot.png` | Distribuição de IoU/Dice por imagem no teste |
| `qualitative_examples.png` | Imagem original / máscara real / predição, lado a lado |

## Resultados

*(preencher depois de rodar o treino completo)*

| Modelo | IoU | Dice | AUC-ROC |
|---|---|---|---|
| U-Net (ResNet34) | — | — | — |

## Citação

Se for usar a base MMOTU, cite o trabalho original:

```
Zhao et al. "A Multi-Modality Ovarian Tumor Ultrasound Image Dataset for Unsupervised
Cross-Domain Semantic Segmentation." arXiv:2207.06799, 2022.
```

## Licença

O código deste repositório é disponibilizado conforme a licença definida em `LICENSE` (adicione uma se ainda não tiver — ex: MIT). A base de dados MMOTU segue os termos de uso definidos pelos autores originais, independentes deste repositório.