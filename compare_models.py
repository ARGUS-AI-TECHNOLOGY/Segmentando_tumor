"""
Consolida os metrics_summary.json de vários modelos (gerados pelo evaluate.py)
numa tabela comparativa única + gráfico de barras -- pra usar direto no artigo.

Uso:
    python3 compare_models.py --results_dir ./results
    (espera subpastas dentro de --results_dir, uma por modelo, cada uma com
     metrics_summary.json -- é exatamente o que o evaluate.py já gera)
"""

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--results_dir", type=str, required=True,
                    help="Pasta contendo uma subpasta por modelo (cada uma com metrics_summary.json)")
    p.add_argument("--out_dir", type=str, default=None,
                    help="Padrão: salva dentro do próprio --results_dir")
    return p.parse_args()


def main():
    args = parse_args()
    results_dir = Path(args.results_dir)
    out_dir = Path(args.out_dir) if args.out_dir else results_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    summaries = []
    for summary_path in sorted(results_dir.glob("*/metrics_summary.json")):
        with open(summary_path) as f:
            data = json.load(f)
        model_name = summary_path.parent.name
        data["_model_name"] = model_name
        summaries.append(data)

    if not summaries:
        raise FileNotFoundError(
            f"Nenhum metrics_summary.json encontrado em subpastas de {results_dir}. "
            "Confira se cada modelo foi avaliado com --out_dir ./results/<nome_do_modelo>."
        )

    print(f"Modelos encontrados: {[s['_model_name'] for s in summaries]}")

    # -------------------- tabela --------------------
    header = ["Modelo", "IoU", "Dice/F1", "Precisão", "Recall", "Especificidade", "Acurácia", "AUC-ROC"]
    rows = []
    for s in summaries:
        pl = s["pixel_level"]
        rows.append([
            s["_model_name"],
            f"{pl['IoU']:.4f}",
            f"{pl['Dice_F1']:.4f}",
            f"{pl['Precision']:.4f}",
            f"{pl['Recall_Sensitivity']:.4f}",
            f"{pl['Specificity']:.4f}",
            f"{pl['Accuracy']:.4f}",
            f"{pl['AUC_ROC']:.4f}",
        ])

    md_lines = [
        "| " + " | ".join(header) + " |",
        "|" + "---|" * len(header),
    ]
    for row in rows:
        md_lines.append("| " + " | ".join(row) + " |")

    with open(out_dir / "comparison_table.md", "w") as f:
        f.write("\n".join(md_lines))

    print("\n===== Tabela comparativa =====")
    for line in md_lines:
        print(line)
    print(f"\nSalvo: {out_dir / 'comparison_table.md'}")

    # -------------------- gráfico de barras --------------------
    model_names = [s["_model_name"] for s in summaries]
    metric_keys = [("IoU", "IoU"), ("Dice_F1", "Dice"), ("AUC_ROC", "AUC-ROC")]

    x = np.arange(len(model_names))
    width = 0.25

    fig, ax = plt.subplots(figsize=(max(6, 2 * len(model_names)), 5))
    for i, (key, label) in enumerate(metric_keys):
        values = [s["pixel_level"][key] for s in summaries]
        bars = ax.bar(x + (i - 1) * width, values, width, label=label)
        ax.bar_label(bars, fmt="%.3f", fontsize=8, padding=2)

    ax.set_xticks(x)
    ax.set_xticklabels(model_names, rotation=15, ha="right")
    ax.set_ylabel("Score")
    ax.set_ylim(0, 1.05)
    ax.set_title("Comparação entre modelos (conjunto de teste)")
    ax.legend()
    ax.grid(alpha=0.3, axis="y")
    fig.tight_layout()
    fig.savefig(out_dir / "comparison_barplot.png", dpi=150)
    plt.close(fig)
    print(f"Salvo: {out_dir / 'comparison_barplot.png'}")


if __name__ == "__main__":
    main()
