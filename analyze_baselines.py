"""
analyze_baselines.py

Avaliacao extra dos baselines FP32 JA TREINADOS (nao re-treina nada).
Para cada vocabulario calcula:
  - tamanho do .keras (KB)
  - n. de parametros
  - MACs / FLOPs teoricos
  - acuracia simples
  - acuracia balanceada (media do recall por classe)
  - acuracia so das palavras reais (exclui _unknown_ e _silence_)
  - matriz de confusao normalizada por linha (salva PNG)
Gera tambem results/baselines_fp32.csv com tudo consolidado.

Dependencias: pip install scikit-learn matplotlib
"""

import os
import csv
import numpy as np
import tensorflow as tf
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    ConfusionMatrixDisplay,
)
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def load_test_data(vocab_size):
    """
    Devolve (test_ds, class_names) a partir de src/data.py.

    O cache (~/PF2/cache/) nomeia os arquivos so por split, sem o vocabulario.
    Rodando varios vocabularios em sequencia, o test.cache de um vocab seria
    reaproveitado pelos outros -> labels errados. Por isso limpamos o cache
    antes de cada vocab.
    """
    import shutil
    from src.data import get_datasets, CACHE_DIR

    if CACHE_DIR.exists():
        shutil.rmtree(CACHE_DIR)

    _, _, test_ds, label_map = get_datasets(
        vocab_size, batch_size=128, unknown_cap_ratio=1.0,
    )

    # label_map e {nome_classe: indice}; invertemos para a ordem dos indices
    class_names = [None] * len(label_map)
    for name, idx in label_map.items():
        class_names[idx] = name
    return test_ds, class_names


INPUT_SHAPE = (98, 40, 1)
RESULTS_DIR = "results"

MODELS = {
    5:  "models/baseline_fp32_5w.keras",
    10: "models/baseline_fp32_10w.keras",
    20: "models/baseline_fp32_20w.keras",
    35: "models/baseline_fp32_35w.keras",
}

SPECIAL = {"_unknown_", "_silence_"}


def count_macs(model, input_shape=INPUT_SHAPE):
    """FLOPs via profiler do TF (funciona com Keras 3). MACs ~= FLOPs / 2."""
    from tensorflow.python.profiler.model_analyzer import profile
    from tensorflow.python.profiler.option_builder import ProfileOptionBuilder

    @tf.function
    def forward(x):
        return model(x)

    concrete = forward.get_concrete_function(
        tf.TensorSpec((1,) + tuple(input_shape), tf.float32)
    )
    opts = ProfileOptionBuilder.float_operation()
    opts["output"] = "none"
    info = profile(concrete.graph, options=opts)
    flops = int(info.total_float_ops)
    return flops, flops // 2


def collect_predictions(model, test_ds):
    """Roda o test set e devolve (y_true, y_pred) alinhados."""
    y_true, y_pred = [], []
    for x, y in test_ds:
        probs = model.predict(x, verbose=0)
        y_pred.extend(np.argmax(probs, axis=1))
        y = y.numpy()
        if y.ndim > 1 and y.shape[-1] > 1:   # one-hot -> inteiro
            y = np.argmax(y, axis=1)
        y_true.extend(np.asarray(y).astype(int).ravel())
    return np.array(y_true), np.array(y_pred)


def plot_confusion(y_true, y_pred, class_names, vocab_size):
    cm = confusion_matrix(y_true, y_pred,
                          labels=list(range(len(class_names))),
                          normalize="true")
    n = len(class_names)
    show_vals = n <= 12                       # anota números só quando cabe (5 e 10)
    side = max(6, n * (0.5 if show_vals else 0.42))
    fig, ax = plt.subplots(figsize=(side, side))
    disp = ConfusionMatrixDisplay(cm, display_labels=class_names)
    disp.plot(ax=ax, cmap="Blues",
              colorbar=not show_vals,         # barra de cor quando não há números (20 e 35)
              xticks_rotation=90,
              values_format=".2f",
              include_values=show_vals)        # desliga as anotações quando não cabem
    ax.set_title(f"Matriz de confusao - {vocab_size} palavras (normalizada por linha)")
    plt.tight_layout()
    out = os.path.join(RESULTS_DIR, f"confusion_{vocab_size}w.png")
    plt.savefig(out, dpi=150)
    plt.close(fig)
    return out


def evaluate_model(vocab_size, model_path):
    print(f"\n=== Vocab {vocab_size} ===")
    model = tf.keras.models.load_model(model_path)

    size_kb = os.path.getsize(model_path) / 1024
    n_params = model.count_params()

    try:
        flops, macs = count_macs(model)
    except Exception as e:
        print(f"  (MACs falhou: {e})")
        flops, macs = None, None

    test_ds, class_names = load_test_data(vocab_size)
    y_true, y_pred = collect_predictions(model, test_ds)

    acc = accuracy_score(y_true, y_pred)
    bal_acc = balanced_accuracy_score(y_true, y_pred)

    real_idx = [i for i, c in enumerate(class_names) if c not in SPECIAL]
    mask = np.isin(y_true, real_idx)
    acc_real = accuracy_score(y_true[mask], y_pred[mask]) if mask.any() else float("nan")

    png = plot_confusion(y_true, y_pred, class_names, vocab_size)

    print(f"  params             : {n_params}")
    print(f"  tamanho .keras     : {size_kb:.1f} KB")
    if macs is not None:
        print(f"  MACs (teoricos)    : {macs:,}   (FLOPs {flops:,})")
    print(f"  acuracia simples   : {acc*100:.2f}%")
    print(f"  acuracia balanceada: {bal_acc*100:.2f}%")
    print(f"  acuracia (so reais): {acc_real*100:.2f}%")
    print(f"  matriz salva em    : {png}")

    return {
        "vocab": vocab_size,
        "params": n_params,
        "size_kb": round(size_kb, 1),
        "macs": macs,
        "flops": flops,
        "acc": round(acc * 100, 2),
        "bal_acc": round(bal_acc * 100, 2),
        "acc_real": round(acc_real * 100, 2),
    }


def main():
    os.makedirs(RESULTS_DIR, exist_ok=True)
    rows = []
    for vocab, path in MODELS.items():
        if not os.path.exists(path):
            print(f"!! modelo nao encontrado: {path} - pulando")
            continue
        rows.append(evaluate_model(vocab, path))

    csv_path = os.path.join(RESULTS_DIR, "baselines_fp32.csv")
    with open(csv_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["vocab", "params", "size_kb", "macs",
                                          "flops", "acc", "bal_acc", "acc_real"])
        w.writeheader()
        w.writerows(rows)
    print(f"\nResumo consolidado salvo em {csv_path}")


if __name__ == "__main__":
    main()