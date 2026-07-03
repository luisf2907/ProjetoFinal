"""
export_c_arrays.py

Gera os arrays C necessarios para o deploy no ESP32-S3, sem precisar do
microfone nem do frontend em C:

  model_data.h / .cc    -> o .tflite INT8 como array C (g_model)
  golden_input.h / .cc  -> UMA feature log-mel de referencia, quantizada para
                           int8 com a escala/zero-point de entrada do modelo
                           (g_golden_input), mais o rotulo previsto pelo modelo
                           no PC (para conferir on-device).

Uso:
  python export_c_arrays.py \
      --tflite models_tflite/int8_baseline_10w_64f.tflite \
      --feature reference_features/exemplo_logmel.npy \
      --out_dir deploy_arrays

A --feature deve ser um .npy com o espectrograma log-mel ja pronto (o mesmo
formato do golden reference em reference_features/), com 98x40 valores float.
"""

import argparse
import os
import numpy as np
import tensorflow as tf


def emit_c_array(var_type, var_name, flat_bytes_or_ints, header_path, source_path,
                 extra_defines=None):
    n = len(flat_bytes_or_ints)
    with open(header_path, "w") as h:
        guard = os.path.basename(header_path).upper().replace(".", "_")
        h.write(f"#ifndef {guard}\n#define {guard}\n\n")
        h.write(f"extern const {var_type} {var_name}[];\n")
        h.write(f"extern const unsigned int {var_name}_len;\n")
        if extra_defines:
            for k, v in extra_defines.items():
                h.write(f"#define {k} {v}\n")
        h.write(f"\n#endif\n")
    with open(source_path, "w") as c:
        c.write(f'#include "{os.path.basename(header_path)}"\n\n')
        c.write(f"const {var_type} {var_name}[] = {{\n")
        for i in range(0, n, 12):
            chunk = flat_bytes_or_ints[i:i + 12]
            c.write("  " + ", ".join(str(int(x)) for x in chunk) + ",\n")
        c.write("};\n")
        c.write(f"const unsigned int {var_name}_len = {n};\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tflite", required=True)
    ap.add_argument("--feature", required=True, help=".npy com log-mel 98x40")
    ap.add_argument("--out_dir", default="deploy_arrays")
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    # ---- modelo como array C ----
    with open(args.tflite, "rb") as f:
        model_bytes = f.read()
    emit_c_array(
        "unsigned char", "g_model", list(model_bytes),
        os.path.join(args.out_dir, "model_data.h"),
        os.path.join(args.out_dir, "model_data.cc"),
        extra_defines={"G_MODEL_SIZE": len(model_bytes)},
    )
    print(f"modelo: {len(model_bytes)} bytes -> model_data.cc")

    # ---- interpretador para ler escala/zero-point e prever ----
    interp = tf.lite.Interpreter(model_path=args.tflite)
    interp.allocate_tensors()
    inp = interp.get_input_details()[0]
    out = interp.get_output_details()[0]
    in_scale, in_zp = inp["quantization"]
    print(f"entrada: shape={inp['shape']} dtype={inp['dtype']} "
          f"scale={in_scale} zero_point={in_zp}")

    # ---- carrega a feature e quantiza ----
    feat = np.load(args.feature).astype(np.float32)
    feat = feat.reshape(inp["shape"])               # ex.: (1, 98, 40, 1)
    if inp["dtype"] == np.int8:
        q = np.round(feat / in_scale + in_zp)
        q = np.clip(q, -128, 127).astype(np.int8)
    else:
        q = feat.astype(inp["dtype"])

    # ---- roda no PC para obter o rotulo esperado ----
    interp.set_tensor(inp["index"], q.astype(inp["dtype"]))
    interp.invoke()
    logits = interp.get_tensor(out["index"])[0]
    pred = int(np.argmax(logits))
    print(f"classe prevista no PC: {pred}  (saida bruta: {logits.tolist()})")

    emit_c_array(
        "signed char", "g_golden_input", q.flatten().tolist(),
        os.path.join(args.out_dir, "golden_input.h"),
        os.path.join(args.out_dir, "golden_input.cc"),
        extra_defines={
            "G_GOLDEN_INPUT_LEN": int(q.size),
            "G_GOLDEN_EXPECTED_CLASS": pred,
            "G_NUM_CLASSES": int(out["shape"][-1]),
        },
    )
    print(f"feature golden -> golden_input.cc (classe esperada = {pred})")
    print(f"\nArrays em {args.out_dir}/  ->  copie para main/ do projeto ESP-IDF")


if __name__ == "__main__":
    main()
