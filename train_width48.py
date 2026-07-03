"""
train_width48.py

Treina apenas a largura intermediaria de 48 filtros, para os quatro vocabularios,
reaproveitando train_one() de train_width.py (mesmo protocolo: 100 epocas, etc.).

Nao retreina 32/16 e NAO sobrescreve results/width_sweep.csv: grava em
results/width48_sweep.csv. Os modelos saem em models/width_<vocab>w_48f.keras.

Rodar no mesmo ambiente do train_width.py:
    python train_width48.py
"""

import os
import csv
from train_width import train_one, VOCABS, RESULTS_DIR

FILTERS = 48
CSV_PATH = os.path.join(RESULTS_DIR, "width48_sweep.csv")
FIELDS = ["vocab", "filters", "params", "test_acc", "test_loss", "path"]


def main():
    os.makedirs(RESULTS_DIR, exist_ok=True)
    rows = []
    for vocab in VOCABS:
        print(f"\n===== Vocab {vocab} | {FILTERS} filtros =====")
        r = train_one(vocab, FILTERS)
        rows.append(r)
        with open(CSV_PATH, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=FIELDS)
            w.writeheader()
            w.writerows(rows)
        print(f"-> {r['path']}  params={r['params']}  test_acc={r['test_acc']}%")
    print(f"\nGrade de 48 filtros salva em {CSV_PATH}")


if __name__ == "__main__":
    main()