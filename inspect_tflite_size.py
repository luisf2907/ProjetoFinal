"""
inspect_tflite_size.py

Decompoe o tamanho de cada modelo .tflite por categoria:
  - pesos       : dados de tensores constantes multidimensionais (kernels)
  - bias        : dados de tensores constantes 1-D (vies; em INT8 ficam em int32)
  - estrutura   : tudo que NAO e dado bruto de tensor (grafo, metadados e os
                  parametros de quantizacao escala/zero-point) = arquivo - dados
  - (estimativa) parametros de quantizacao: subconjunto da estrutura, estimado
                  somando escala (float32) e zero-point (int64) por canal.

Compara FP32 vs INT8 lado a lado, por vocabulario.
Le os arquivos em models_tflite/{fp32,int8}_<vocab>w.tflite.

Usa tensorflow.lite.tools.flatbuffer_utils (vem com o TF). Os bytes de pesos e
bias sao exatos (lidos dos buffers do flatbuffer); 'estrutura' e o restante exato
do arquivo, e os parametros de quantizacao sao uma estimativa dentro dela.
"""

import os

VOCABS = [5, 10, 20, 35]
TFLITE_DIR = "models_tflite"

# TFLite TensorType -> bytes por elemento (para info; o tamanho real vem do buffer)
TYPE_NAME = {0: "float32", 1: "float16", 2: "int32", 3: "uint8",
             4: "int64", 6: "bool", 7: "int16", 9: "int8"}


def analyze(path):
    from tensorflow.lite.tools import flatbuffer_utils
    model = flatbuffer_utils.read_model(path)
    file_bytes = os.path.getsize(path)

    weights = bias = 0
    qparams_est = 0
    wtype = btype = None
    sub = model.subgraphs[0]

    for t in sub.tensors:
        buf = model.buffers[t.buffer]
        data = getattr(buf, "data", None)
        nbytes = 0 if data is None else len(data)
        shape = list(t.shape) if t.shape is not None else []
        if nbytes > 0:
            if len(shape) >= 2:
                weights += nbytes
                wtype = TYPE_NAME.get(t.type, str(t.type))
            else:
                bias += nbytes
                btype = TYPE_NAME.get(t.type, str(t.type))
        # estimativa dos parametros de quantizacao (ficam fora dos buffers)
        q = t.quantization
        if q is not None and getattr(q, "scale", None) is not None:
            qparams_est += len(q.scale) * 4
            if getattr(q, "zeroPoint", None) is not None:
                qparams_est += len(q.zeroPoint) * 8

    data_total = weights + bias
    structure = file_bytes - data_total
    return {
        "file": file_bytes, "weights": weights, "bias": bias,
        "structure": structure, "qparams_est": qparams_est,
        "wtype": wtype, "btype": btype,
    }


def kb(n):
    return f"{n/1024:6.1f} KB"


def pct(part, whole):
    return f"{100*part/whole:4.1f}%" if whole else "  -  "


def print_one(label, a):
    f = a["file"]
    print(f"  {label}")
    print(f"    pesos     ({a['wtype']:>7}): {kb(a['weights'])}  ({pct(a['weights'], f)})")
    print(f"    bias      ({a['btype']:>7}): {kb(a['bias'])}  ({pct(a['bias'], f)})")
    print(f"    estrutura          : {kb(a['structure'])}  ({pct(a['structure'], f)})")
    print(f"      dos quais ~quant : {kb(a['qparams_est'])}  (estimativa)")
    print(f"    TOTAL              : {kb(f)}")


def main():
    for v in VOCABS:
        fp32 = os.path.join(TFLITE_DIR, f"fp32_{v}w.tflite")
        int8 = os.path.join(TFLITE_DIR, f"int8_{v}w.tflite")
        print(f"\n===== Vocab {v} =====")
        if os.path.exists(fp32):
            print_one("FP32", analyze(fp32))
        else:
            print(f"  (faltando {fp32} - rode fp32_tflite.py)")
        if os.path.exists(int8):
            a8 = analyze(int8)
            print_one("INT8", a8)
        else:
            print(f"  (faltando {int8} - rode ptq_int8.py)")

        # resumo da compressao por categoria
        if os.path.exists(fp32) and os.path.exists(int8):
            af, a8 = analyze(fp32), analyze(int8)
            def ratio(x, y):
                return f"{x/y:.2f}x" if y else "-"
            print("    --- compressao FP32 -> INT8 por categoria ---")
            print(f"    pesos: {ratio(af['weights'], a8['weights'])}   "
                  f"arquivo: {ratio(af['file'], a8['file'])}")


if __name__ == "__main__":
    main()
