"""
Treino de modelos de segmentação binária (tumor vs. fundo) no MMOTU/OTU_2d.
Suporta múltiplas arquiteturas (Unet, PSPNet, DeepLabV3Plus) pra montar um benchmark comparativo.

Uso:
    python3 train.py --root_dir ~/Empresa/MMOTU/OTU_2d --architecture unet --epochs 50
    python3 train.py --root_dir ~/Empresa/MMOTU/OTU_2d --architecture pspnet --epochs 50
    python3 train.py --root_dir ~/Empresa/MMOTU/OTU_2d --architecture deeplabv3plus --epochs 50
"""

import argparse
import json
import time
from pathlib import Path

import segmentation_models_pytorch as smp
import torch
from torch.utils.data import DataLoader
from torchmetrics.classification import BinaryJaccardIndex, BinaryF1Score

from dataset import MMOTUSegDataset
from transforms import get_train_transform, get_val_transform

ARCHITECTURES = {
    "unet": smp.Unet,
    "pspnet": smp.PSPNet,
    "deeplabv3plus": smp.DeepLabV3Plus,
}


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--root_dir", type=str, required=True, help="Caminho para OTU_2d")
    p.add_argument("--architecture", type=str, default="unet", choices=list(ARCHITECTURES.keys()))
    p.add_argument("--epochs", type=int, default=50)
    p.add_argument("--batch_size", type=int, default=8)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--img_size", type=int, default=512)
    p.add_argument("--num_workers", type=int, default=4)
    p.add_argument("--out_dir", type=str, default="./checkpoints",
                   help="Cada arquitetura/encoder gera sua própria subpasta aqui")
    p.add_argument("--encoder", type=str, default="resnet34")
    return p.parse_args()


def build_model(architecture: str, encoder: str):
    model_class = ARCHITECTURES[architecture]
    return model_class(
        encoder_name=encoder,
        encoder_weights="imagenet",
        in_channels=3,
        classes=1,  # segmentação binária: 1 canal de saída (logit)
    )


def run_epoch(model, loader, criterion, device, optimizer=None, metrics=None):
    is_train = optimizer is not None
    model.train() if is_train else model.eval()

    total_loss = 0.0
    if metrics:
        for m in metrics.values():
            m.reset()

    context = torch.enable_grad() if is_train else torch.no_grad()
    with context:
        for images, masks in loader:
            images = images.to(device).float()
            masks = masks.to(device).float().unsqueeze(1)  # (B,1,H,W)

            logits = model(images)
            loss = criterion(logits, masks)

            if is_train:
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

            total_loss += loss.item() * images.size(0)

            if metrics:
                preds = (torch.sigmoid(logits) > 0.5).long()
                target = masks.long()
                for m in metrics.values():
                    m.update(preds, target)

    avg_loss = total_loss / len(loader.dataset)
    results = {"loss": avg_loss}
    if metrics:
        for name, m in metrics.items():
            results[name] = m.compute().item()
    return results


def main():
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Usando device: {device}")

    run_name = f"{args.architecture}_{args.encoder}"
    out_dir = Path(args.out_dir) / run_name
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"Modelo: {run_name} -- salvando em {out_dir}")

    # salva os hiperparâmetros usados -- importante pra reprodutibilidade no artigo
    with open(out_dir / "config.json", "w") as f:
        json.dump(vars(args), f, indent=2)

    train_ds = MMOTUSegDataset(
        root_dir=args.root_dir, split="train", transform=get_train_transform(args.img_size)
    )
    val_ds = MMOTUSegDataset(
        root_dir=args.root_dir, split="val", transform=get_val_transform(args.img_size)
    )

    train_loader = DataLoader(
        train_ds, batch_size=args.batch_size, shuffle=True,
        num_workers=args.num_workers, pin_memory=True, drop_last=True,
    )
    val_loader = DataLoader(
        val_ds, batch_size=args.batch_size, shuffle=False,
        num_workers=args.num_workers, pin_memory=True,
    )

    model = build_model(args.architecture, args.encoder).to(device)

    dice_loss = smp.losses.DiceLoss(mode="binary")
    bce_loss = torch.nn.BCEWithLogitsLoss()

    def criterion(logits, target):
        return dice_loss(logits, target) + bce_loss(logits, target)

    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="max", factor=0.5, patience=5
    )

    metrics = {
        "iou": BinaryJaccardIndex().to(device),
        "dice": BinaryF1Score().to(device),
    }

    best_iou = 0.0
    history = {"epoch": [], "train_loss": [], "val_loss": [], "val_iou": [], "val_dice": []}

    for epoch in range(1, args.epochs + 1):
        t0 = time.time()
        train_stats = run_epoch(model, train_loader, criterion, device, optimizer=optimizer)
        val_stats = run_epoch(model, val_loader, criterion, device, metrics=metrics)
        scheduler.step(val_stats["iou"])
        dt = time.time() - t0

        history["epoch"].append(epoch)
        history["train_loss"].append(train_stats["loss"])
        history["val_loss"].append(val_stats["loss"])
        history["val_iou"].append(val_stats["iou"])
        history["val_dice"].append(val_stats["dice"])

        print(
            f"[{epoch:03d}/{args.epochs}] "
            f"train_loss={train_stats['loss']:.4f} | "
            f"val_loss={val_stats['loss']:.4f} val_iou={val_stats['iou']:.4f} "
            f"val_dice={val_stats['dice']:.4f} | {dt:.1f}s"
        )

        if val_stats["iou"] > best_iou:
            best_iou = val_stats["iou"]
            ckpt_path = out_dir / "best_model.pth"
            torch.save(model.state_dict(), ckpt_path)
            print(f"  -> novo melhor modelo salvo (IoU={best_iou:.4f}) em {ckpt_path}")

        # salva o histórico a cada época (não só no final) -- se o treino cair
        # no meio da noite você não perde os dados já treinados
        with open(out_dir / "history.json", "w") as f:
            json.dump(history, f, indent=2)

    print(f"Treino finalizado ({run_name}). Melhor IoU de validação: {best_iou:.4f}")
    print(f"Histórico salvo em: {out_dir / 'history.json'}")
    print(f"\nPróximo passo -- avaliação final no conjunto de TESTE:")
    print(
        f"  python3 evaluate.py --root_dir {args.root_dir} "
        f"--architecture {args.architecture} --encoder {args.encoder} "
        f"--checkpoint {out_dir / 'best_model.pth'} "
        f"--history {out_dir / 'history.json'} "
        f"--out_dir ./results/{run_name}"
    )


if __name__ == "__main__":
    main()
