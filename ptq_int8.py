"""
ptq_int8.py

Quantizacao pos-treino (PTQ) full-integer INT8 dos baselines FP32.
Para cada vocabulario:
  - exporta o modelo Keras e converte para TFLite INT8 (entrada/saida int8),
    calibrando com um representative dataset extraido do conjunto de validacao
    (sem augmentation);
  - salva o .tflite e mede o tamanho;
  - avalia no test set pelo TFLite Interpreter, com as MESMAS tres metricas
    dos baselines (acuracia simples, balanceada e so palavras reais);
  - compara contra a linha FP32 (lida de results/baselines_fp32.csv, se existir).

Saidas:
  models_tflite/int8_<vocab>w.tflite
  results/optimized_int8.csv

Dependencias: pip install scikit-learn
Observacao: a avaliacao roda amostra a amostra pelo interpreter; para o test
set completo pode levar alguns minutos por vocabulario.
"""

import os
import csv
import shutil
import tempfile
import numpy as np
import tensorflow as tf
from sklearn.metrics import accuracy_score, balanced_accuracy_score

from src.data import get_datasets

RESULTS_DIR = "results"
TFLITE_DIR = "models_tflite"
N_CALIB = 200                      # amostras de calibracao (representative dataset)
SPECIAL = {"_unknown_", "_silence_"}

# ajuste se os nomes dos seus .keras forem outros (padrao do train.py):
MODELS = {
    5:  "models/baseline_fp32_5w.keras",
    10: "models/baseline_fp32_10w.keras",
    20: "models/baseline_fp32_20w.keras",
    35: "models/baseline_fp32_35w.keras",
}


def class_names_from_label_map(label_map):
    names = [None] * len(label_map)
    for name, idx in label_map.items():
        names[idx] = name
    return names


def make_rep_dataset(val_ds, n=N_CALIB):
    """Generator de calibracao: amostras sem augmentation, uma a uma."""
    def gen():
        count = 0
        for x, _ in val_ds.unbatch().batch(1):
            yield [tf.cast(x, tf.float32)]
            count += 1
            if count >= n:
                break
    return gen


def convert_int8(model, rep_gen):
    """Converte um modelo Keras 3 para TFLite full-integer INT8."""
    export_dir = tempfile.mkdtemp()
    try:
        model.export(export_dir)                      # Keras 3 -> SavedModel
        conv = tf.lite.TFLiteConverter.from_saved_model(export_dir)
        conv.optimizations = [tf.lite.Optimize.DEFAULT]
        conv.representative_dataset = rep_gen
        conv.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
        conv.inference_input_type = tf.int8
        conv.inference_output_type = tf.int8
        return conv.convert()
    finally:
        shutil.rmtree(export_dir, ignore_errors=True)


def eval_tflite_int8(tflite_path, test_ds, class_names):
    """Roda o test set pelo interpreter INT8 e devolve (acc, bal_acc, acc_real)."""
    interp = tf.lite.Interpreter(model_path=tflite_path)
    interp.allocate_tensors()
    inp = interp.get_input_details()[0]
    out = interp.get_output_details()[0]
    in_scale, in_zp = inp["quantization"]

    y_true, y_pred = [], []
    for x, y in test_ds.unbatch():
        # quantiza a feature float para o int8 esperado na entrada
        xq = np.round(x.numpy() / in_scale + in_zp).astype(inp["dtype"])
        interp.set_tensor(inp["index"], np.expand_dims(xq, 0))
        interp.invoke()
        logits = interp.get_tensor(out["index"])[0]
        y_pred.append(int(np.argmax(logits)))
        y_true.append(int(y.numpy()))

    y_true = np.array(y_true)
    y_pred = np.array(y_pred)
    acc = accuracy_score(y_true, y_pred)
    bal = balanced_accuracy_score(y_true, y_pred)
    real_idx = [i for i, c in enumerate(class_names) if c not in SPECIAL]
    mask = np.isin(y_true, real_idx)
    acc_real = accuracy_score(y_true[mask], y_pred[mask]) if mask.any() else float("nan")
    return acc, bal, acc_real


def load_fp32_ref():
    """Le results/baselines_fp32.csv para comparar deltas (se existir)."""
    path = os.path.join(RESULTS_DIR, "baselines_fp32.csv")
    ref = {}
    if os.path.exists(path):
        with open(path) as f:
            for row in csv.DictReader(f):
                ref[int(row["vocab"])] = {
                    "acc": float(row["acc"]),
                    "size_kb": float(row["size_kb"]),
                }
    return ref


def main():
    os.makedirs(RESULTS_DIR, exist_ok=True)
    os.makedirs(TFLITE_DIR, exist_ok=True)
    ref = load_fp32_ref()
    rows = []

    for vocab, kpath in MODELS.items():
        if not os.path.exists(kpath):
            print(f"!! {kpath} nao encontrado - pulando")
            continue

        print(f"\n=== Vocab {vocab}: PTQ INT8 ===")
        model = tf.keras.models.load_model(kpath)
        _, val_ds, test_ds, label_map = get_datasets(
            vocab, batch_size=128, unknown_cap_ratio=1.0,
        )
        class_names = class_names_from_label_map(label_map)

        print("  convertendo (calibrando com validacao)...")
        tfl = convert_int8(model, make_rep_dataset(val_ds))
        tpath = os.path.join(TFLITE_DIR, f"int8_{vocab}w.tflite")
        with open(tpath, "wb") as f:
            f.write(tfl)
        size_kb = os.path.getsize(tpath) / 1024

        print("  avaliando no test set (interpreter int8)...")
        acc, bal, acc_real = eval_tflite_int8(tpath, test_ds, class_names)

        fp = ref.get(vocab, {})
        d_acc = (acc * 100 - fp["acc"]) if "acc" in fp else None
        ratio = (fp["size_kb"] / size_kb) if "size_kb" in fp else None

        print(f"  tamanho .tflite   : {size_kb:.1f} KB"
              + (f"  ({ratio:.1f}x menor que FP32)" if ratio else ""))
        print(f"  acuracia simples  : {acc*100:.2f}%"
              + (f"  (delta {d_acc:+.2f} pp vs FP32)" if d_acc is not None else ""))
        print(f"  acuracia balanc.  : {bal*100:.2f}%")
        print(f"  acuracia (so reais): {acc_real*100:.2f}%")

        rows.append({
            "vocab": vocab,
            "size_kb": round(size_kb, 1),
            "compress_x": round(ratio, 2) if ratio else "",
            "acc": round(acc * 100, 2),
            "bal_acc": round(bal * 100, 2),
            "acc_real": round(acc_real * 100, 2),
            "delta_acc_pp": round(d_acc, 2) if d_acc is not None else "",
        })

    csv_path = os.path.join(RESULTS_DIR, "optimized_int8.csv")
    with open(csv_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["vocab", "size_kb", "compress_x",
                                          "acc", "bal_acc", "acc_real",
                                          "delta_acc_pp"])
        w.writeheader()
        w.writerows(rows)
    print(f"\nResumo salvo em {csv_path}")


if __name__ == "__main__":
    main()