"""
Divide o train.txt original (1000 imagens) em:
    - novo train.txt (85%)
    - novo val.txt   (15%)

O val.txt original (469 imagens) NÃO é tocado — ele passa a ser o test.txt.

Uso:
    python3 split_train_val.py --root_dir ~/Empresa/MMOTU/OTU_2d
"""

import argparse
import random
import shutil
from pathlib import Path


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root_dir", type=str, required=True)
    p.add_argument("--val_frac", type=float, default=0.15)
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()

    root = Path(args.root_dir).expanduser()

    orig_train = root / "train.txt"
    orig_val = root / "val.txt"

    backup_train = root / "train_full_original.txt"
    if not backup_train.exists():
        shutil.copy(orig_train, backup_train)
        print(f"Backup do train.txt original salvo em: {backup_train}")

    with open(backup_train) as f:
        ids = [line.strip() for line in f if line.strip()]

    random.seed(args.seed)
    random.shuffle(ids)

    n_val = int(len(ids) * args.val_frac)
    new_val_ids = sorted(ids[:n_val])
    new_train_ids = sorted(ids[n_val:])

    with open(root / "train.txt", "w") as f:
        f.write("\n".join(new_train_ids) + "\n")
    with open(root / "val.txt", "w") as f:
        f.write("\n".join(new_val_ids) + "\n")

    # o val.txt original vira o test.txt, sem nenhuma alteração
    shutil.copy(orig_val, root / "test.txt")

    print(f"\nNovo train.txt: {len(new_train_ids)} imagens")
    print(f"Novo val.txt:   {len(new_val_ids)} imagens")
    print("test.txt:       cópia do val.txt original (não alterado)")
    print(f"\nSeed usada: {args.seed} (reproduzível — rode de novo e dá o mesmo split)")


if __name__ == "__main__":
    main()