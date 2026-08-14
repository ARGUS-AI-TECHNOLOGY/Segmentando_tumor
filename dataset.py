"""
Dataset PyTorch para segmentação binária (tumor vs. fundo) no MMOTU / OTU_2d.

Estrutura esperada:
    OTU_2d/
        images/           1000.JPG, 1001.JPG, ...
        annotations/      1000_binary_binary.PNG, ...
        train.txt         IDs de treino (um por linha, sem extensão)
        val.txt           IDs de validação (um por linha, sem extensão)
"""

from pathlib import Path

import numpy as np
from PIL import Image
from torch.utils.data import Dataset


class MMOTUSegDataset(Dataset):
    def __init__(self, root_dir, split="train", transform=None):
        """
        root_dir: caminho para OTU_2d (ex: '~/Empresa/MMOTU/OTU_2d')
        split: 'train' ou 'val'
        transform: transform do albumentations (aplicado em image + mask juntos)
        """
        self.root_dir = Path(root_dir).expanduser()
        self.img_dir = self.root_dir / "images"
        self.ann_dir = self.root_dir / "annotations"
        self.transform = transform

        split_file = self.root_dir / f"{split}.txt"
        with open(split_file) as f:
            self.ids = [line.strip() for line in f if line.strip()]

        # checagem rápida de sanidade: garante que todo ID tem imagem e máscara
        missing = []
        for img_id in self.ids:
            img_path = self.img_dir / f"{img_id}.JPG"
            mask_path = self.ann_dir / f"{img_id}_binary_binary.PNG"
            if not img_path.exists() or not mask_path.exists():
                missing.append(img_id)
        if missing:
            raise FileNotFoundError(
                f"{len(missing)} IDs sem imagem/máscara correspondente. "
                f"Primeiros exemplos: {missing[:5]}"
            )

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, idx):
        img_id = self.ids[idx]

        img_path = self.img_dir / f"{img_id}.JPG"
        mask_path = self.ann_dir / f"{img_id}_binary_binary.PNG"

        image = np.array(Image.open(img_path).convert("RGB"))
        mask = np.array(Image.open(mask_path))  # já vem em {0, 1}

        if self.transform is not None:
            augmented = self.transform(image=image, mask=mask)
            image, mask = augmented["image"], augmented["mask"]

        # após ToTensorV2, mask já é um torch.Tensor; sem transform, ainda é np.ndarray
        if isinstance(mask, np.ndarray):
            mask = mask.astype(np.int64)
        else:
            mask = mask.long()

        return image, mask


if __name__ == "__main__":
    # teste rápido -- ajuste o caminho pro seu ambiente
    ds = MMOTUSegDataset(root_dir="~/Empresa/MMOTU/OTU_2d", split="train")
    print(f"Total de imagens no split 'train': {len(ds)}")

    img, mask = ds[0]
    print("shape imagem:", img.shape, img.dtype)
    print("shape mascara:", mask.shape, mask.dtype)
    print("valores unicos na mascara:", np.unique(mask))