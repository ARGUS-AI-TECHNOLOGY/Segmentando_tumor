"""
Gera os splits train/val/test (70/10/20 por padrão) diretamente a partir da
lista de imagens em images/, de uma vez só -- substitui o split_train_val.py antigo.

ATENÇÃO -- limitação metodológica importante:
    Este split é feito em nível de IMAGEM, não de PACIENTE. A base MMOTU pública
    não disponibiliza ID de paciente junto das imagens, então não é possível
    garantir que imagens do mesmo paciente não fiquem espalhadas entre
    treino/val/teste. O split oficial da base (train.txt/val.txt originais)
    é separado por paciente -- se isso for essencial pro seu artigo, prefira
    manter o split oficial (use o split_train_val.py) em vez deste.
    Documente essa limitação na seção de metodologia do artigo.

Uso:
    python3 create_splits.py --root_dir ~/Empresa/MMOTU/OTU_2d
    python3 create_splits.py --root_dir ~/Empresa/MMOTU/OTU_2d --train_frac 0.7 --val_frac 0.1 --test_frac 0.2
"""

import argparse
import random
from pathlib import Path


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root_dir", type=str, required=True)
    p.add_argument("--train_frac", type=float, default=0.70)
    p.add_argument("--val_frac", type=float, default=0.10)
    p.add_argument("--test_frac", type=float, default=0.20)
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()

    assert abs(args.train_frac + args.val_frac + args.test_frac - 1.0) < 1e-6, \
        "As frações precisam somar 1.0"

    root = Path(args.root_dir).expanduser()
    img_dir = root / "images"

    all_ids = sorted(
        [f.stem for f in img_dir.iterdir() if f.suffix.upper() == ".JPG"],
        key=lambda x: int(x) if x.isdigit() else x,
    )
    print(f"Total de imagens encontradas em images/: {len(all_ids)}")

    random.seed(args.seed)
    ids = all_ids.copy()
    random.shuffle(ids)

    n = len(ids)
    n_train = int(n * args.train_frac)
    n_val = int(n * args.val_frac)
    # o teste pega o resto, pra garantir que a soma bate com o total exato
    n_test = n - n_train - n_val

    train_ids = sorted(ids[:n_train], key=lambda x: int(x) if x.isdigit() else x)
    val_ids = sorted(ids[n_train:n_train + n_val], key=lambda x: int(x) if x.isdigit() else x)
    test_ids = sorted(ids[n_train + n_val:], key=lambda x: int(x) if x.isdigit() else x)

    # checagem de sanidade -- garante que não há sobreposição entre os splits
    assert len(set(train_ids) & set(val_ids)) == 0
    assert len(set(train_ids) & set(test_ids)) == 0
    assert len(set(val_ids) & set(test_ids)) == 0
    assert len(train_ids) + len(val_ids) + len(test_ids) == n

    for name, split_ids in [("train.txt", train_ids), ("val.txt", val_ids), ("test.txt", test_ids)]:
        with open(root / name, "w") as f:
            f.write("\n".join(split_ids) + "\n")

    print(f"\ntrain.txt: {len(train_ids)} imagens ({len(train_ids)/n*100:.1f}%)")
    print(f"val.txt:   {len(val_ids)} imagens ({len(val_ids)/n*100:.1f}%)")
    print(f"test.txt:  {len(test_ids)} imagens ({len(test_ids)/n*100:.1f}%)")
    print(f"\nSeed usada: {args.seed} (reproduzível -- rode de novo e dá o mesmo split)")
    print("\nLimitação a documentar no artigo: split em nível de imagem, não de paciente")
    print("(a base pública não disponibiliza ID de paciente).")


if __name__ == "__main__":
    main()