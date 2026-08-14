"""
Avaliação final no conjunto de TESTE (rodar uma única vez, depois do treino terminar).

Gera em --out_dir:
    metrics_summary.json / metrics_summary.md  -> tabela de métricas
    training_curves.png                        -> loss e IoU/Dice por época
    confusion_matrix.png                        -> matriz de confusão (nível de pixel)
    roc_curve.png                               -> curva ROC + AUC
    iou_dice_boxplot.png                        -> distribuição de IoU/Dice por imagem
    qualitative_examples.png                     -> imagem | máscara real | predição

Uso:
    python3 evaluate.py --root_dir ~/Empresa/MMOTU/OTU_2d \
        --checkpoint ./checkpoints/best_resnet34.pth \
        --history ./checkpoints/history.json
"""

import argparse
import json
import random
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import segmentation_models_pytorch as smp
import torch
from torch.utils.data import DataLoader
from torchmetrics.classification import BinaryROC, BinaryAUROC, BinaryConfusionMatrix

from dataset import MMOTUSegDataset
from transforms import get_val_transform

ARCHITECTURES = {
    "unet": smp.Unet,
    "pspnet": smp.PSPNet,
    "deeplabv3plus": smp.DeepLabV3Plus,
}

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406])
IMAGENET_STD = np.array([0.229, 0.224, 0.225])


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--root_dir", type=str, required=True)
    p.add_argument("--checkpoint", type=str, required=True)
    p.add_argument("--architecture", type=str, default="unet", choices=list(ARCHITECTURES.keys()))
    p.add_argument("--history", type=str, default=None, help="Caminho pro history.json do treino")
    p.add_argument("--split", type=str, default="test", help="Nome do arquivo .txt a avaliar")
    p.add_argument("--encoder", type=str, default="resnet34")
    p.add_argument("--img_size", type=int, default=512)
    p.add_argument("--batch_size", type=int, default=4)
    p.add_argument("--num_workers", type=int, default=2)
    p.add_argument("--out_dir", type=str, default="./results")
    p.add_argument("--n_qualitative", type=int, default=6, help="Quantos exemplos mostrar no grid")
    p.add_argument("--roc_pixels_per_image", type=int, default=2000,
                    help="Amostragem de pixels por imagem pra curva ROC (evita estourar memória)")
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()


def denormalize(img_tensor):
    """(C,H,W) normalizado -> (H,W,C) uint8, pra visualização."""
    img = img_tensor.cpu().numpy().transpose(1, 2, 0)
    img = img * IMAGENET_STD + IMAGENET_MEAN
    return np.clip(img * 255, 0, 255).astype(np.uint8)


def overlay_mask(img, mask, color, alpha=0.45):
    """Desenha a máscara (0/1) sobre a imagem, na cor indicada."""
    overlay = img.copy().astype(np.float32)
    color_layer = np.zeros_like(overlay)
    color_layer[..., 0], color_layer[..., 1], color_layer[..., 2] = color
    mask_bool = mask.astype(bool)
    overlay[mask_bool] = (1 - alpha) * overlay[mask_bool] + alpha * color_layer[mask_bool]
    return overlay.astype(np.uint8)


def plot_training_curves(history_path, out_dir):
    if history_path is None or not Path(history_path).exists():
        print("Aviso: history.json não encontrado -- pulando gráfico de curvas de treino.")
        return
    with open(history_path) as f:
        h = json.load(f)

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))

    axes[0].plot(h["epoch"], h["train_loss"], label="Treino")
    axes[0].plot(h["epoch"], h["val_loss"], label="Validação")
    axes[0].set_xlabel("Época")
    axes[0].set_ylabel("Loss (Dice + BCE)")
    axes[0].set_title("Curva de perda")
    axes[0].legend()
    axes[0].grid(alpha=0.3)

    axes[1].plot(h["epoch"], h["val_iou"], label="IoU (val)")
    axes[1].plot(h["epoch"], h["val_dice"], label="Dice (val)")
    axes[1].set_xlabel("Época")
    axes[1].set_ylabel("Score")
    axes[1].set_title("Métricas de validação")
    axes[1].legend()
    axes[1].grid(alpha=0.3)

    fig.tight_layout()
    fig.savefig(out_dir / "training_curves.png", dpi=150)
    plt.close(fig)
    print(f"Salvo: {out_dir / 'training_curves.png'}")


def main():
    args = parse_args()
    random.seed(args.seed)
    torch.manual_seed(args.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Usando device: {device}")

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # -------------------- dados --------------------
    test_ds = MMOTUSegDataset(
        root_dir=args.root_dir, split=args.split, transform=get_val_transform(args.img_size)
    )
    test_loader = DataLoader(
        test_ds, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers
    )
    print(f"Avaliando em {len(test_ds)} imagens do split '{args.split}'")

    # -------------------- modelo --------------------
    model_class = ARCHITECTURES[args.architecture]
    model = model_class(
        encoder_name=args.encoder, encoder_weights=None, in_channels=3, classes=1
    )
    state_dict = torch.load(args.checkpoint, map_location=device)
    model.load_state_dict(state_dict)
    model.to(device)
    model.eval()

    # -------------------- métricas agregadas (nível de pixel) --------------------
    conf_matrix_metric = BinaryConfusionMatrix(threshold=0.5).to(device)
    roc_metric = BinaryROC().to(device)
    auroc_metric = BinaryAUROC().to(device)

    per_image_iou, per_image_dice = [], []
    qualitative_samples = []  # (img_uint8, gt_mask, pred_mask)

    with torch.no_grad():
        for batch_idx, (images, masks) in enumerate(test_loader):
            images = images.to(device).float()
            masks = masks.to(device).float().unsqueeze(1)

            logits = model(images)
            probs = torch.sigmoid(logits)
            preds = (probs > 0.5).float()

            # métricas por imagem (pra boxplot de variância)
            for i in range(images.size(0)):
                p, t = preds[i, 0], masks[i, 0]
                intersection = (p * t).sum()
                union = p.sum() + t.sum() - intersection
                iou = (intersection / union.clamp(min=1e-7)).item() if union > 0 else 1.0
                dice = (2 * intersection / (p.sum() + t.sum()).clamp(min=1e-7)).item() \
                    if (p.sum() + t.sum()) > 0 else 1.0
                per_image_iou.append(iou)
                per_image_dice.append(dice)

            # acumula pra matriz de confusão global (todos os pixels)
            conf_matrix_metric.update(probs.flatten(), masks.flatten().long())

            # amostra pixels aleatórios de cada imagem pra curva ROC (senão estoura memória)
            for i in range(images.size(0)):
                flat_probs = probs[i, 0].flatten()
                flat_targets = masks[i, 0].flatten().long()
                n_pixels = flat_probs.numel()
                n_sample = min(args.roc_pixels_per_image, n_pixels)
                idx = torch.randperm(n_pixels, device=device)[:n_sample]
                roc_metric.update(flat_probs[idx], flat_targets[idx])
                auroc_metric.update(flat_probs[idx], flat_targets[idx])

            # guarda alguns exemplos pro grid qualitativo
            if len(qualitative_samples) < args.n_qualitative:
                for i in range(images.size(0)):
                    if len(qualitative_samples) >= args.n_qualitative:
                        break
                    img_np = denormalize(images[i])
                    gt_np = masks[i, 0].cpu().numpy().astype(np.uint8)
                    pred_np = preds[i, 0].cpu().numpy().astype(np.uint8)
                    qualitative_samples.append((img_np, gt_np, pred_np))

    # -------------------- consolida métricas --------------------
    cm = conf_matrix_metric.compute().cpu().numpy()  # [[TN, FP], [FN, TP]]
    tn, fp, fn, tp = cm[0, 0], cm[0, 1], cm[1, 0], cm[1, 1]

    pixel_iou = tp / (tp + fp + fn + 1e-7)
    pixel_dice = 2 * tp / (2 * tp + fp + fn + 1e-7)
    precision = tp / (tp + fp + 1e-7)
    recall = tp / (tp + fn + 1e-7)          # sensibilidade
    specificity = tn / (tn + fp + 1e-7)
    accuracy = (tp + tn) / (tp + tn + fp + fn + 1e-7)
    auc = auroc_metric.compute().item()

    metrics_summary = {
        "architecture": args.architecture,
        "encoder": args.encoder,
        "n_test_images": len(test_ds),
        "pixel_level": {
            "IoU": round(float(pixel_iou), 4),
            "Dice_F1": round(float(pixel_dice), 4),
            "Precision": round(float(precision), 4),
            "Recall_Sensitivity": round(float(recall), 4),
            "Specificity": round(float(specificity), 4),
            "Accuracy": round(float(accuracy), 4),
            "AUC_ROC": round(float(auc), 4),
        },
        "per_image_mean": {
            "IoU_mean": round(float(np.mean(per_image_iou)), 4),
            "IoU_std": round(float(np.std(per_image_iou)), 4),
            "Dice_mean": round(float(np.mean(per_image_dice)), 4),
            "Dice_std": round(float(np.std(per_image_dice)), 4),
        },
    }

    with open(out_dir / "metrics_summary.json", "w") as f:
        json.dump(metrics_summary, f, indent=2)

    md_lines = [
        "| Métrica | Valor |",
        "|---|---|",
        f"| IoU (nível de pixel) | {metrics_summary['pixel_level']['IoU']:.4f} |",
        f"| Dice / F1 (nível de pixel) | {metrics_summary['pixel_level']['Dice_F1']:.4f} |",
        f"| Precisão | {metrics_summary['pixel_level']['Precision']:.4f} |",
        f"| Recall (Sensibilidade) | {metrics_summary['pixel_level']['Recall_Sensitivity']:.4f} |",
        f"| Especificidade | {metrics_summary['pixel_level']['Specificity']:.4f} |",
        f"| Acurácia | {metrics_summary['pixel_level']['Accuracy']:.4f} |",
        f"| AUC-ROC | {metrics_summary['pixel_level']['AUC_ROC']:.4f} |",
        f"| IoU médio por imagem (± dp) | {metrics_summary['per_image_mean']['IoU_mean']:.4f} "
        f"± {metrics_summary['per_image_mean']['IoU_std']:.4f} |",
        f"| Dice médio por imagem (± dp) | {metrics_summary['per_image_mean']['Dice_mean']:.4f} "
        f"± {metrics_summary['per_image_mean']['Dice_std']:.4f} |",
    ]
    with open(out_dir / "metrics_summary.md", "w") as f:
        f.write("\n".join(md_lines))

    print("\n===== Métricas no conjunto de teste =====")
    for line in md_lines:
        print(line)

    # -------------------- gráficos --------------------
    plot_training_curves(args.history, out_dir)

    # matriz de confusão
    fig, ax = plt.subplots(figsize=(4.5, 4))
    cm_norm = cm / cm.sum(axis=1, keepdims=True)
    im = ax.imshow(cm_norm, cmap="Blues", vmin=0, vmax=1)
    for (i, j), val in np.ndenumerate(cm):
        ax.text(j, i, f"{int(val):,}\n({cm_norm[i, j]*100:.1f}%)",
                ha="center", va="center", fontsize=9)
    ax.set_xticks([0, 1]); ax.set_xticklabels(["Fundo", "Tumor"])
    ax.set_yticks([0, 1]); ax.set_yticklabels(["Fundo", "Tumor"])
    ax.set_xlabel("Predito"); ax.set_ylabel("Real")
    ax.set_title("Matriz de confusão (pixels)")
    fig.colorbar(im, fraction=0.046, pad=0.04)
    fig.tight_layout()
    fig.savefig(out_dir / "confusion_matrix.png", dpi=150)
    plt.close(fig)
    print(f"Salvo: {out_dir / 'confusion_matrix.png'}")

    # curva ROC
    fpr, tpr, _ = roc_metric.compute()
    fpr, tpr = fpr.cpu().numpy(), tpr.cpu().numpy()
    fig, ax = plt.subplots(figsize=(5, 5))
    ax.plot(fpr, tpr, label=f"AUC = {auc:.4f}")
    ax.plot([0, 1], [0, 1], linestyle="--", color="gray", label="Aleatório")
    ax.set_xlabel("Taxa de falso positivo")
    ax.set_ylabel("Taxa de verdadeiro positivo")
    ax.set_title("Curva ROC (nível de pixel)")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_dir / "roc_curve.png", dpi=150)
    plt.close(fig)
    print(f"Salvo: {out_dir / 'roc_curve.png'}")

    # boxplot de IoU/Dice por imagem
    fig, ax = plt.subplots(figsize=(5, 4.5))
    ax.boxplot([per_image_iou, per_image_dice], tick_labels=["IoU", "Dice"], showmeans=True)
    ax.set_ylabel("Score")
    ax.set_title("Distribuição por imagem (conjunto de teste)")
    ax.grid(alpha=0.3, axis="y")
    fig.tight_layout()
    fig.savefig(out_dir / "iou_dice_boxplot.png", dpi=150)
    plt.close(fig)
    print(f"Salvo: {out_dir / 'iou_dice_boxplot.png'}")

    # grid qualitativo
    n = len(qualitative_samples)
    if n > 0:
        fig, axes = plt.subplots(n, 3, figsize=(9, 3 * n))
        if n == 1:
            axes = axes[np.newaxis, :]
        col_titles = ["Imagem original", "Máscara real (verde)", "Predição (vermelho)"]
        for row, (img, gt, pred) in enumerate(qualitative_samples):
            axes[row, 0].imshow(img)
            axes[row, 1].imshow(overlay_mask(img, gt, color=(0, 255, 0)))
            axes[row, 2].imshow(overlay_mask(img, pred, color=(255, 0, 0)))
            for col in range(3):
                axes[row, col].axis("off")
                if row == 0:
                    axes[row, col].set_title(col_titles[col], fontsize=11)
        fig.tight_layout()
        fig.savefig(out_dir / "qualitative_examples.png", dpi=150)
        plt.close(fig)
        print(f"Salvo: {out_dir / 'qualitative_examples.png'}")

    print(f"\nTudo salvo em: {out_dir.resolve()}")


if __name__ == "__main__":
    main()
