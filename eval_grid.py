"""
eval_grid.py

Avaliacao CONSOLIDADA da grade vocabulario x largura.
Descobre sozinho todos os modelos em models/:
  - baseline_fp32_<V>w.keras   -> 64 filtros (origem: baseline)
  - width_<V>w_<F>f.keras       -> F filtros, treino do zero (origem: width)
  - pruned_<V>w_<F>f.keras      -> F filtros, poda estruturada (origem: pruned)
e para cada um calcula, num unico passo:
  - params, tamanho .keras, MACs
  - FP32 : acuracia simples, balanceada, so-palavras-reais
  - INT8 (PTQ): tamanho .tflite, acuracia simples, balanceada, so-reais

Gera results/grid_pareto.csv (uma linha por modelo), gravado a cada modelo
(resiliente a interrupcao). Pronto para plotar acuracia x custo (MACs/tamanho).

Dependencias: pip install scikit-learn
Obs.: a avaliacao INT8 roda amostra a amostra pelo interpreter; com a grade
inteira pode levar varios minutos. Os datasets sao construidos UMA vez por
vocabulario (reaproveitados pelas 3 larguras).
"""

import os
import re
import csv
import glob
import shutil
import tempfile
from itertools import groupby

import numpy as np
import tensorflow as tf
from sklearn.metrics import accuracy_score, balanced_accuracy_score

from src.data import get_datasets

INPUT_SHAPE = (98, 40, 1)
MODELS_DIR = "models"
TFLITE_DIR = "models_tflite"
RESULTS_DIR = "results"
CSV_PATH = os.path.join(RESULTS_DIR, "grid_pareto.csv")
N_CALIB = 200
SPECIAL = {"_unknown_", "_silence_"}

FIELDS = ["vocab", "filters", "origin", "params", "keras_kb", "macs",
          "fp32_acc", "fp32_bal", "fp32_real",
          "int8_kb", "int8_acc", "int8_bal", "int8_real"]


def discover_models():
    items = []
    for p in glob.glob(os.path.join(MODELS_DIR, "baseline_fp32_*w.keras")):
        m = re.search(r"baseline_fp32_(\d+)w\.keras$", p)
        if m:
            items.append((int(m.group(1)), 64, "baseline", p))
    for p in glob.glob(os.path.join(MODELS_DIR, "width_*w_*f.keras")):
        m = re.search(r"width_(\d+)w_(\d+)f\.keras$", p)
        if m:
            items.append((int(m.group(1)), int(m.group(2)), "width", p))
    for p in glob.glob(os.path.join(MODELS_DIR, "pruned_*w_*f.keras")):
        m = re.search(r"pruned_(\d+)w_(\d+)f\.keras$", p)
        if m:
            items.append((int(m.group(1)), int(m.group(2)), "pruned", p))
    items.sort(key=lambda x: (x[0], x[2], -x[1]))   # vocab, origem, largura desc
    return items


def class_names_from_label_map(lm):
    names = [None] * len(lm)
    for n, i in lm.items():
        names[i] = n
    return names


def count_macs(model):
    from tensorflow.python.profiler.model_analyzer import profile
    from tensorflow.python.profiler.option_builder import ProfileOptionBuilder

    @tf.function
    def fwd(x):
        return model(x)

    cf = fwd.get_concrete_function(tf.TensorSpec((1,) + INPUT_SHAPE, tf.float32))
    opts = ProfileOptionBuilder.float_operation()
    opts["output"] = "none"
    info = profile(cf.graph, options=opts)
    return int(info.total_float_ops) // 2   # MACs ~ FLOPs / 2


def three_accs(y_true, y_pred, class_names):
    acc = accuracy_score(y_true, y_pred)
    bal = balanced_accuracy_score(y_true, y_pred)
    real_idx = [i for i, c in enumerate(class_names) if c not in SPECIAL]
    mask = np.isin(y_true, real_idx)
    real = accuracy_score(y_true[mask], y_pred[mask]) if mask.any() else float("nan")
    return acc, bal, real


def eval_fp32(model, test_ds):
    y_true, y_pred = [], []
    for x, y in test_ds:
        p = model.predict(x, verbose=0)
        y_pred.extend(np.argmax(p, axis=1))
        y_true.extend(np.asarray(y).astype(int).ravel())
    return np.array(y_true), np.array(y_pred)


def make_rep(val_ds, n=N_CALIB):
    def gen():
        c = 0
        for x, _ in val_ds.unbatch().batch(1):
            yield [tf.cast(x, tf.float32)]
            c += 1
            if c >= n:
                break
    return gen


def to_int8(model, rep):
    d = tempfile.mkdtemp()
    try:
        model.export(d)
        c = tf.lite.TFLiteConverter.from_saved_model(d)
        c.optimizations = [tf.lite.Optimize.DEFAULT]
        c.representative_dataset = rep
        c.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
        c.inference_input_type = tf.int8
        c.inference_output_type = tf.int8
        return c.convert()
    finally:
        shutil.rmtree(d, ignore_errors=True)


def eval_int8(path, test_ds):
    it = tf.lite.Interpreter(model_path=path)
    it.allocate_tensors()
    inp = it.get_input_details()[0]
    out = it.get_output_details()[0]
    scale, zp = inp["quantization"]
    y_true, y_pred = [], []
    for x, y in test_ds.unbatch():
        xq = np.round(x.numpy() / scale + zp).astype(inp["dtype"])
        it.set_tensor(inp["index"], np.expand_dims(xq, 0))
        it.invoke()
        y_pred.append(int(np.argmax(it.get_tensor(out["index"])[0])))
        y_true.append(int(y.numpy()))
    return np.array(y_true), np.array(y_pred)


def pct(x):
    return round(x * 100, 2)


def main():
    os.makedirs(TFLITE_DIR, exist_ok=True)
    os.makedirs(RESULTS_DIR, exist_ok=True)

    items = discover_models()
    if not items:
        print("Nenhum modelo encontrado em models/. Rode train.py / train_width.py antes.")
        return
    print("Modelos encontrados:")
    for v, f, origin, p in items:
        print(f"  vocab {v:>2} | {f:>2} filtros | {origin:<8} | {os.path.basename(p)}")

    rows = []
    for vocab, group in groupby(items, key=lambda x: x[0]):
        group = list(group)
        print(f"\n##### Vocab {vocab}: construindo datasets (uma vez) #####")
        _, val_ds, test_ds, label_map = get_datasets(
            vocab, batch_size=128, unknown_cap_ratio=1.0)
        class_names = class_names_from_label_map(label_map)

        for v, filters, origin, path in group:
            print(f"\n  --- vocab {vocab} | {filters} filtros | {origin} ---")
            model = tf.keras.models.load_model(path)
            params = model.count_params()
            keras_kb = os.path.getsize(path) / 1024
            try:
                macs = count_macs(model)
            except Exception as e:
                print(f"    (MACs falhou: {e})")
                macs = None

            # FP32
            yt, yp = eval_fp32(model, test_ds)
            f_acc, f_bal, f_real = three_accs(yt, yp, class_names)

            # INT8 (PTQ)
            tfl = to_int8(model, make_rep(val_ds))
            tpath = os.path.join(TFLITE_DIR, f"int8_{origin}_{vocab}w_{filters}f.tflite")
            with open(tpath, "wb") as fh:
                fh.write(tfl)
            int8_kb = os.path.getsize(tpath) / 1024
            yt8, yp8 = eval_int8(tpath, test_ds)
            i_acc, i_bal, i_real = three_accs(yt8, yp8, class_names)

            print(f"    params={params}  MACs={macs}  "
                  f".keras={keras_kb:.1f}KB  INT8={int8_kb:.1f}KB")
            print(f"    FP32  acc={pct(f_acc):.2f}  bal={pct(f_bal):.2f}  real={pct(f_real):.2f}")
            print(f"    INT8  acc={pct(i_acc):.2f}  bal={pct(i_bal):.2f}  real={pct(i_real):.2f}")

            rows.append({
                "vocab": vocab, "filters": filters, "origin": origin, "params": params,
                "keras_kb": round(keras_kb, 1),
                "macs": macs if macs is not None else "",
                "fp32_acc": pct(f_acc), "fp32_bal": pct(f_bal), "fp32_real": pct(f_real),
                "int8_kb": round(int8_kb, 1),
                "int8_acc": pct(i_acc), "int8_bal": pct(i_bal), "int8_real": pct(i_real),
            })

            with open(CSV_PATH, "w", newline="") as fh:
                w = csv.DictWriter(fh, fieldnames=FIELDS)
                w.writeheader()
                w.writerows(rows)

            del model
            tf.keras.backend.clear_session()

    print(f"\nGrade consolidada salva em {CSV_PATH}")


if __name__ == "__main__":
    main()