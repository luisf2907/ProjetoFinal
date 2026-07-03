"""
fp32_tflite.py

Gera o .tflite FP32 (sem quantizacao) de cada baseline e monta uma comparacao
de tamanho honesta:  .keras  x  .tflite FP32  x  .tflite INT8.

A compressao relevante da quantizacao e .tflite-FP32 / .tflite-INT8 (mesmo
formato dos dois lados); o .keras entra apenas como "tamanho do modelo Python".

Pre-requisito: os .tflite INT8 ja gerados em models_tflite/int8_<vocab>w.tflite
(rode ptq_int8.py antes). Saida: results/size_comparison.csv
"""

import os
import csv
import shutil
import tempfile
import tensorflow as tf

TFLITE_DIR = "models_tflite"
RESULTS_DIR = "results"

MODELS = {
    5:  "models/baseline_fp32_5w.keras",
    10: "models/baseline_fp32_10w.keras",
    20: "models/baseline_fp32_20w.keras",
    35: "models/baseline_fp32_35w.keras",
}


def convert_fp32(model):
    """Converte um modelo Keras 3 para TFLite FP32 (sem otimizacoes)."""
    export_dir = tempfile.mkdtemp()
    try:
        model.export(export_dir)
        conv = tf.lite.TFLiteConverter.from_saved_model(export_dir)
        return conv.convert()
    finally:
        shutil.rmtree(export_dir, ignore_errors=True)


def kb(path):
    return os.path.getsize(path) / 1024 if os.path.exists(path) else None


def main():
    os.makedirs(TFLITE_DIR, exist_ok=True)
    os.makedirs(RESULTS_DIR, exist_ok=True)
    rows = []

    for vocab, kpath in MODELS.items():
        if not os.path.exists(kpath):
            print(f"!! {kpath} nao encontrado - pulando")
            continue

        print(f"\n=== Vocab {vocab} ===")
        model = tf.keras.models.load_model(kpath)

        fp32_path = os.path.join(TFLITE_DIR, f"fp32_{vocab}w.tflite")
        with open(fp32_path, "wb") as f:
            f.write(convert_fp32(model))

        keras_kb = kb(kpath)
        fp32_kb = kb(fp32_path)
        int8_kb = kb(os.path.join(TFLITE_DIR, f"int8_{vocab}w.tflite"))

        quant_x = (fp32_kb / int8_kb) if (fp32_kb and int8_kb) else None

        print(f"  .keras        : {keras_kb:.1f} KB")
        print(f"  .tflite FP32  : {fp32_kb:.1f} KB")
        if int8_kb:
            print(f"  .tflite INT8  : {int8_kb:.1f} KB")
            print(f"  compressao quant (FP32/INT8 tflite): {quant_x:.2f}x")
        else:
            print("  .tflite INT8  : (nao encontrado - rode ptq_int8.py)")

        rows.append({
            "vocab": vocab,
            "keras_kb": round(keras_kb, 1),
            "tflite_fp32_kb": round(fp32_kb, 1),
            "tflite_int8_kb": round(int8_kb, 1) if int8_kb else "",
            "quant_compress_x": round(quant_x, 2) if quant_x else "",
        })

    csv_path = os.path.join(RESULTS_DIR, "size_comparison.csv")
    with open(csv_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["vocab", "keras_kb", "tflite_fp32_kb",
                                          "tflite_int8_kb", "quant_compress_x"])
        w.writeheader()
        w.writerows(rows)
    print(f"\nComparacao salva em {csv_path}")


if __name__ == "__main__":
    main()