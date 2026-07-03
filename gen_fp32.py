"""
gen_fp32.py — embute o INT8 e o FP32 do modelo de 10 palavras para
comparacao lado a lado no chip (ganho da quantizacao).
Uso: python gen_fp32.py --out_dir deploy_arrays
"""
import argparse, os

MODELS = [
    ("int8_10w_64f", "models_tflite/int8_baseline_10w_64f.tflite"),
    ("fp32_10w_64f", "models_tflite/fp32_10w.tflite"),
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
                print(f"AVISO: nao encontrei {path} -- pulando"); continue
            data = open(path, "rb").read()
            print(f"{label:16s} {len(data):>7d} bytes  ({path})")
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