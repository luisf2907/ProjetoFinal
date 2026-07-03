"""
fix_gap_to_avgpool.py

Corrige a divergencia de inferencia no ESP32 causada pela operacao MEAN
(GlobalAveragePooling2D) no TFLite Micro.

Estrategia: reconstruir o modelo trocando GlobalAveragePooling2D por um
AveragePooling2D de janela total seguido de Flatten. Matematicamente e a mesma
media, mas gera o operador AVERAGE_POOL_2D (bem suportado e alinhado ao PC no
TFLite Micro) em vez de MEAN. Os pesos treinados sao transferidos sem alteracao,
entao a acuracia no PC permanece identica.

Saida:
  models_tflite/int8_baseline_10w_64f_avgpool.tflite

Uso:
  python fix_gap_to_avgpool.py
"""

import os
import shutil
import tempfile
import numpy as np
import tensorflow as tf
from tensorflow.keras import layers, Model

from src.data import get_datasets

VOCAB = 10
SRC_KERAS = "models/baseline_fp32_10w.keras"
OUT_TFLITE = "models_tflite/int8_baseline_10w_64f_avgpool.tflite"
N_CALIB = 200


def build_with_avgpool(num_classes, input_shape=(98, 40, 1)):
    """Mesma DS-CNN, mas com AveragePooling2D de janela total no lugar do GAP."""
    inputs = layers.Input(shape=input_shape)
    x = layers.Conv2D(64, (10, 4), strides=(2, 2), padding="same",
                      use_bias=False)(inputs)
    x = layers.BatchNormalization()(x)
    x = layers.ReLU()(x)
    for _ in range(4):
        x = layers.DepthwiseConv2D((3, 3), padding="same", use_bias=False)(x)
        x = layers.BatchNormalization()(x)
        x = layers.ReLU()(x)
        x = layers.Conv2D(64, (1, 1), use_bias=False)(x)
        x = layers.BatchNormalization()(x)
        x = layers.ReLU()(x)
    x = layers.Dropout(0.2)(x)
    # --- troca cirurgica: media via AveragePooling2D de janela total ---
    h, w = x.shape[1], x.shape[2]
    x = layers.AveragePooling2D(pool_size=(h, w))(x)   # (1,1,64)
    x = layers.Flatten()(x)                            # (64,)
    # -------------------------------------------------------------------
    x = layers.Dropout(0.5)(x)
    outputs = layers.Dense(num_classes, activation="softmax")(x)
    return Model(inputs, outputs, name=f"ds_cnn_avgpool_{num_classes}c")


def make_rep_dataset(val_ds, n=N_CALIB):
    def gen():
        count = 0
        for x, _ in val_ds.unbatch().batch(1):
            yield [tf.cast(x, tf.float32)]
            count += 1
            if count >= n:
                break
    return gen


def main():
    os.makedirs("models_tflite", exist_ok=True)

    src = tf.keras.models.load_model(SRC_KERAS)
    num_classes = src.output_shape[-1]
    print(f"modelo origem: {SRC_KERAS}  ({num_classes} classes)")

    dst = build_with_avgpool(num_classes)

    # transfere pesos camada a camada; GAP/AvgPool/Flatten/Dropout nao tem pesos,
    # entao as camadas com peso aparecem na mesma ordem nos dois modelos.
    src_w = [l for l in src.layers if l.get_weights()]
    dst_w = [l for l in dst.layers if l.get_weights()]
    assert len(src_w) == len(dst_w), (len(src_w), len(dst_w))
    for ls, ld in zip(src_w, dst_w):
        ld.set_weights(ls.get_weights())
    print(f"pesos transferidos em {len(dst_w)} camadas")

    # sanidade no PC: as duas devem prever igual
    _, val_ds, test_ds, label_map = get_datasets(VOCAB, batch_size=128,
                                                 unknown_cap_ratio=1.0)
    xb, _ = next(iter(test_ds))
    p_src = np.argmax(src.predict(xb, verbose=0), axis=1)
    p_dst = np.argmax(dst.predict(xb, verbose=0), axis=1)
    agree = float(np.mean(p_src == p_dst))
    print(f"concordancia PC origem-vs-avgpool no 1o batch: {agree*100:.1f}%")

    # quantiza INT8
    rep = make_rep_dataset(val_ds)
    export_dir = tempfile.mkdtemp()
    try:
        dst.export(export_dir)
        conv = tf.lite.TFLiteConverter.from_saved_model(export_dir)
        conv.optimizations = [tf.lite.Optimize.DEFAULT]
        conv.representative_dataset = rep
        conv.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
        conv.inference_input_type = tf.int8
        conv.inference_output_type = tf.int8
        tflite = conv.convert()
    finally:
        shutil.rmtree(export_dir, ignore_errors=True)

    with open(OUT_TFLITE, "wb") as f:
        f.write(tflite)
    print(f"salvo: {OUT_TFLITE}  ({len(tflite)} bytes)")
    print("Agora gere os arrays C deste .tflite e teste no ESP32.")


if __name__ == "__main__":
    main()