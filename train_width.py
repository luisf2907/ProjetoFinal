"""
train_width.py

Escalonamento de largura — SEGUNDO EIXO do experimento.
Treina variantes ESTREITAS da DS-CNN (menos filtros) para cada vocabulario,
reaproveitando EXATAMENTE o protocolo do train.py (mesmo otimizador, LR,
callbacks, seed). Os baselines de 64 filtros ja existem; aqui treinamos 32 e 16.

Para cada (vocabulario, num_filtros): treina, avalia no test set, salva o modelo
em models/width_<vocab>w_<filters>f.keras e registra params + acuracia em
results/width_sweep.csv (gravado a cada iteracao, resiliente a interrupcao).

Depois, aponte analyze_baselines.py / ptq_int8.py para esses .keras para obter
as 3 acuracias, MACs e o INT8 de cada ponto da grade.

Pré-requisito: aplicar a mudanca de 'filters' em src/model.build_ds_cnn.
"""

import os
import csv
import tensorflow as tf

SEED = 42

from src.data import get_datasets
from src.model import build_ds_cnn

# ---- grade do experimento (64 ja existe como baseline) ----
VOCABS = [5, 10, 20, 35]
FILTERS = [32, 16]
# ---- protocolo identico ao train.py ----
EPOCHS = 100
BATCH_SIZE = 128
LEARNING_RATE = 5e-4
UNKNOWN_CAP_RATIO = 1.0
OUTPUT_DIR = "models"
RESULTS_DIR = "results"
CSV_PATH = os.path.join(RESULTS_DIR, "width_sweep.csv")
FIELDS = ["vocab", "filters", "params", "test_acc", "test_loss", "path"]


def train_one(vocab, filters):
    tf.keras.utils.set_random_seed(SEED)  # mesma reprodutibilidade dos baselines

    train_ds, val_ds, test_ds, label_map = get_datasets(
        vocab_size=vocab, batch_size=BATCH_SIZE, unknown_cap_ratio=UNKNOWN_CAP_RATIO,
    )
    num_classes = len(label_map)

    model = build_ds_cnn(num_classes=num_classes, filters=filters)
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=LEARNING_RATE),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )

    out_path = f"{OUTPUT_DIR}/width_{vocab}w_{filters}f.keras"
    callbacks = [
        tf.keras.callbacks.ReduceLROnPlateau(
            monitor="val_accuracy", patience=3, factor=0.5,
            min_lr=1e-5, mode="max", verbose=0),
        tf.keras.callbacks.EarlyStopping(
            monitor="val_accuracy", patience=16, mode="max",
            restore_best_weights=True, verbose=1),
        tf.keras.callbacks.ModelCheckpoint(
            out_path, monitor="val_accuracy", mode="max",
            save_best_only=True, verbose=0),
    ]

    model.fit(train_ds, validation_data=val_ds, epochs=EPOCHS,
              callbacks=callbacks, verbose=2)
    test_loss, test_acc = model.evaluate(test_ds, verbose=0)

    return {
        "vocab": vocab,
        "filters": filters,
        "params": model.count_params(),
        "test_acc": round(test_acc * 100, 2),
        "test_loss": round(test_loss, 4),
        "path": out_path,
    }


def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    os.makedirs(RESULTS_DIR, exist_ok=True)

    rows = []
    for vocab in VOCABS:
        for filters in FILTERS:
            print(f"\n===== Vocab {vocab} | {filters} filtros =====")
            r = train_one(vocab, filters)
            rows.append(r)
            print(f"  -> params={r['params']}  test_acc={r['test_acc']}%  "
                  f"(salvo em {r['path']})")
            # grava incremental (nao perde progresso se interromper)
            with open(CSV_PATH, "w", newline="") as f:
                w = csv.DictWriter(f, fieldnames=FIELDS)
                w.writeheader()
                w.writerows(rows)

    print(f"\nGrade de largura salva em {CSV_PATH}")
    print("Proximo: rodar analyze_baselines.py / ptq_int8.py nesses modelos")
    print("para as 3 acuracias, MACs e INT8 de cada ponto da grade.")


if __name__ == "__main__":
    main()