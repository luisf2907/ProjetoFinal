"""
gen_multi_model.py

Embute varios modelos .tflite num unico par models_data.cc/.h, para o ESP32
medir latencia e arena de cada um automaticamente (sem gravar um por um).

O flash por modelo NAO precisa ser medido no chip: e o proprio tamanho do
.tflite (impresso aqui).

Uso:
  python gen_multi_model.py --out_dir deploy_arrays
"""

import argparse
import os

# (rotulo curto, caminho do .tflite).
MODELS = [
    ("base_5w_64f",   "models_tflite/int8_baseline_5w_64f.tflite"),
    ("base_10w_64f",  "models_tflite/int8_baseline_10w_64f.tflite"),
    ("base_20w_64f",  "models_tflite/int8_baseline_20w_64f.tflite"),
    ("base_35w_64f",  "models_tflite/int8_baseline_35w_64f.tflite"),
    ("width_5w_48f",  "models_tflite/int8_width_5w_48f.tflite"),
    ("w_5w_32f",      "models_tflite/int8_5w_32f.tflite"),
    ("w_5w_16f",      "models_tflite/int8_5w_16f.tflite"),
    ("pruned_10w_32f","models_tflite/int8_pruned_10w_32f.tflite"),
    ("scratch_10w_32f","models_tflite/int8_10w_32f.tflite"),
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out_dir", default="deploy_arrays")
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    cc = os.path.join(args.out_dir, "models_data.cc")
    h = os.path.join(args.out_dir, "models_data.h")

    entries = []
    with open(cc, "w") as f:
        f.write('#include "models_data.h"\n\n')
        for i, (label, path) in enumerate(MODELS):
            if not os.path.exists(path):
                print(f"AVISO: nao encontrei {path} -- pulando")
                continue
            with open(path, "rb") as mf:
                data = mf.read()
            print(f"{label:18s} {len(data):>7d} bytes  ({path})")
            f.write(f"static const unsigned char model_{i}[] = {{\n")
            for j in range(0, len(data), 12):
                f.write("  " + ", ".join(str(b) for b in data[j:j+12]) + ",\n")
            f.write("};\n\n")
            entries.append((label, f"model_{i}", len(data)))

        f.write("const ModelEntry g_models[] = {\n")
        for label, var, n in entries:
            f.write(f'  {{ "{label}", {var}, {n} }},\n')
        f.write("};\n")
        f.write(f"const int g_num_models = {len(entries)};\n")

    with open(h, "w") as f:
        f.write("#ifndef MODELS_DATA_H\n#define MODELS_DATA_H\n\n")
        f.write("struct ModelEntry { const char* name; "
                "const unsigned char* data; unsigned int len; };\n\n")
        f.write("extern const ModelEntry g_models[];\n")
        f.write("extern const int g_num_models;\n\n#endif\n")

    print(f"\nGerado: {cc} e {h}  ({len(entries)} modelos)")


if __name__ == "__main__":
    main()