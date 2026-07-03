"""
prune_structured.py

Poda ESTRUTURADA (channel pruning) MANUAL — sem tensorflow_model_optimization
(que faz poda nao-estruturada e e incompativel com Keras 3).

Para cada baseline de 64 filtros e cada largura-alvo T (ex.: 32, 16):
  1. ranqueia os canais de cada conv produtora pela norma L1 dos pesos;
  2. mantem os T canais mais importantes;
  3. reconstroi uma DS-CNN de T filtros transferindo os pesos dos canais
     escolhidos, re-encadeando os consumidores (depthwise, BN, proxima pointwise);
  4. faz um fine-tuning curto.

Compare 'pruned_<V>w_<T>f.keras' (este script) com 'width_<V>w_<T>f.keras'
(treinado do zero): se o podado for melhor, e um ponto novo na fronteira.

Pré-requisito: src.model.build_ds_cnn deve aceitar o parametro 'filters'.
Saidas: models/pruned_<V>w_<T>f.keras  e  results/pruned_sweep.csv
"""

import os
import csv
import numpy as np
import tensorflow as tf
from tensorflow.keras import layers

SEED = 42

from src.data import get_datasets
from src.model import build_ds_cnn

# ---- configuracao ----
VOCABS = [5, 10, 20, 35]
TARGET_FILTERS = [48, 32, 16]
BASELINE_TPL = "models/baseline_fp32_{v}w.keras"
EPOCHS_FT = 100           # orçamento casado com o treino do zero (train_width.py)
BATCH_SIZE = 128
FT_LR = 3e-4               # LR de fine-tuning (menor: parte de bom init)
OUTPUT_DIR = "models"
RESULTS_DIR = "results"
CSV_PATH = os.path.join(RESULTS_DIR, "pruned_sweep.csv")
FIELDS = ["vocab", "filters", "params", "test_acc", "test_loss", "path"]


def channel_l1(conv_layer):
    """Importancia de cada canal de SAIDA = norma L1 do filtro (axes kh,kw,in)."""
    W = conv_layer.get_weights()[0]           # (kh, kw, in, out)
    return np.sum(np.abs(W), axis=(0, 1, 2))  # (out,)


def topk_idx(importance, k):
    idx = np.argsort(importance)[::-1][:k]
    return np.sort(idx)                        # ascendente, para slicing limpo


def transfer_pruned_weights(base_model, target_model, keep_per_stage):
    """
    Copia os pesos do baseline para o modelo estreito, mantendo apenas os canais
    selecionados em cada estagio. keep_per_stage[k] = indices mantidos do estagio k
    (k=0: saida da conv inicial; k=1..4: saida de cada pointwise).
    """
    current_keep = None       # canais que estao "fluindo" (None = entrada, 1 canal)
    stage_ptr = 0

    for bl, tl in zip(base_model.layers, target_model.layers):
        # DepthwiseConv2D antes de Conv2D (pode ser subclasse)
        if isinstance(bl, layers.DepthwiseConv2D):
            W = bl.get_weights()[0]            # (kh, kw, C, 1)
            tl.set_weights([W[:, :, current_keep, :]])

        elif isinstance(bl, layers.Conv2D):
            W = bl.get_weights()[0]            # (kh, kw, in, out)
            out_keep = keep_per_stage[stage_ptr]
            in_idx = np.arange(W.shape[2]) if current_keep is None else current_keep
            Wn = W[:, :, :, out_keep][:, :, in_idx, :]
            tl.set_weights([Wn])
            current_keep = out_keep
            stage_ptr += 1

        elif isinstance(bl, layers.BatchNormalization):
            ws = bl.get_weights()              # [gamma, beta, mean, var]
            tl.set_weights([w[current_keep] for w in ws])

        elif isinstance(bl, layers.Dense):
            Wk, b = bl.get_weights()           # (C, num_classes), (num_classes,)
            tl.set_weights([Wk[current_keep, :], b])

        # demais (Input, ReLU, Dropout, GAP): sem pesos


def prune_one(vocab, target_filters, train_ds, val_ds, test_ds, label_map):
    tf.keras.utils.set_random_seed(SEED)
    num_classes = len(label_map)

    base_path = BASELINE_TPL.format(v=vocab)
    base = tf.keras.models.load_model(base_path)

    # convs produtoras de canais: conv inicial + 4 pointwise (exclui depthwise)
    convs = [l for l in base.layers
             if isinstance(l, layers.Conv2D) and not isinstance(l, layers.DepthwiseConv2D)]
    keep_per_stage = [topk_idx(channel_l1(c), target_filters) for c in convs]

    target = build_ds_cnn(num_classes=num_classes, filters=target_filters)
    transfer_pruned_weights(base, target, keep_per_stage)

    target.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=FT_LR),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )

    out_path = f"{OUTPUT_DIR}/pruned_{vocab}w_{target_filters}f.keras"
    callbacks = [
        tf.keras.callbacks.ReduceLROnPlateau(
            monitor="val_accuracy", patience=5, factor=0.5,
            min_lr=1e-5, mode="max", verbose=0),
        tf.keras.callbacks.EarlyStopping(
            monitor="val_accuracy", patience=16, mode="max",
            restore_best_weights=True, verbose=1),
        tf.keras.callbacks.ModelCheckpoint(
            out_path, monitor="val_accuracy", mode="max",
            save_best_only=True, verbose=0),
    ]

    # acuracia logo apos a transferencia, ANTES do fine-tuning (diagnostico)
    _, acc_before = target.evaluate(test_ds, verbose=0)
    print(f"    acuracia pos-transferencia (sem fine-tuning): {acc_before*100:.2f}%")

    target.fit(train_ds, validation_data=val_ds, epochs=EPOCHS_FT,
               callbacks=callbacks, verbose=2)
    test_loss, test_acc = target.evaluate(test_ds, verbose=0)

    return {
        "vocab": vocab,
        "filters": target_filters,
        "params": target.count_params(),
        "test_acc": round(test_acc * 100, 2),
        "test_loss": round(test_loss, 4),
        "path": out_path,
    }


def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    os.makedirs(RESULTS_DIR, exist_ok=True)

    rows = []
    for vocab in VOCABS:
        base_path = BASELINE_TPL.format(v=vocab)
        if not os.path.exists(base_path):
            print(f"!! baseline ausente: {base_path} - pulando vocab {vocab}")
            continue
        print(f"\n##### Vocab {vocab}: datasets (uma vez) #####")
        train_ds, val_ds, test_ds, label_map = get_datasets(
            vocab, batch_size=BATCH_SIZE, unknown_cap_ratio=1.0)

        for T in TARGET_FILTERS:
            print(f"\n  --- podando vocab {vocab}: 64 -> {T} filtros ---")
            r = prune_one(vocab, T, train_ds, val_ds, test_ds, label_map)
            rows.append(r)
            print(f"  -> params={r['params']}  test_acc={r['test_acc']}%  ({r['path']})")
            with open(CSV_PATH, "w", newline="") as f:
                w = csv.DictWriter(f, fieldnames=FIELDS)
                w.writeheader()
                w.writerows(rows)
            tf.keras.backend.clear_session()

    print(f"\nGrade de poda salva em {CSV_PATH}")
    print("Compare test_acc com results/width_sweep.csv (treino do zero) "
          "para ver se a poda supera a rede estreita.")


if __name__ == "__main__":
    main()