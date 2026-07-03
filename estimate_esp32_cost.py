"""
estimate_esp32_cost.py

Estima o custo de executar cada modelo INT8 no ESP32-S3, a partir do .tflite.

Valores exatos (derivados do grafo do modelo):
  - Flash : tamanho do modelo.
  - RAM   : tensor arena = pico de ativacoes simultaneas vivas. O valor real
            on-device (arena_used_bytes()) costuma ficar um pouco acima por
            causa de buffers de scratch por operacao.

Valores aproximados (dependem do hardware/ESP-NN), apenas ordem de grandeza:
  - Latencia e energia : calculados a partir dos MACs e de um throughput
            assumido. Calibrar THROUGHPUT_MMAC_S_RANGE apos medir uma inferencia
            real no device.

Le models_tflite/int8_<vocab>w.tflite. Usa flatbuffer_utils (vem com o TF).
"""

import os

VOCABS = [5, 10, 20, 35]
TFLITE_DIR = "models_tflite"

# ---- parametros da estimativa de latencia/energia (calibrar apos medir no device) ----
MACS_PER_INFERENCE = 21_400_000      # ~21,4 M (medido); ~constante entre vocabs
THROUGHPUT_MMAC_S_RANGE = (15, 60)   # MMAC/s efetivos assumidos p/ int8 + ESP-NN
ACTIVE_POWER_MW = 130                # potencia ativa tipica do S3 @240MHz, WiFi off
# --------------------------------------------------------------------------------

TYPE_BYTES = {0: 4, 1: 2, 2: 4, 3: 1, 4: 8, 5: 1, 6: 1, 7: 2, 8: 8, 9: 1}


def tensor_bytes(t):
    if t.shape is None:
        return 0
    n = 1
    for d in t.shape:
        n *= int(d)
    return n * TYPE_BYTES.get(t.type, 1)


def is_variable(model, t):
    """Ativacao (vai pra arena) = tensor sem dados constantes em buffer."""
    buf = model.buffers[t.buffer]
    data = getattr(buf, "data", None)
    return data is None or len(data) == 0


def estimate_arena(path):
    from tensorflow.lite.tools import flatbuffer_utils
    model = flatbuffer_utils.read_model(path)
    sub = model.subgraphs[0]
    tensors = sub.tensors
    ops = sub.operators
    num_ops = len(ops)

    var_idx = [i for i, t in enumerate(tensors) if is_variable(model, t)]
    size = {i: tensor_bytes(tensors[i]) for i in var_idx}

    births, deaths = {}, {}
    for i, op in enumerate(ops):
        outs = [] if op.outputs is None else [int(x) for x in op.outputs]
        ins = [] if op.inputs is None else [int(x) for x in op.inputs]
        for o in outs:
            if o >= 0 and o not in births:
                births[o] = i
        for inp in ins:
            if inp >= 0:
                deaths[inp] = i  # ultima consumacao

    sub_inputs = [] if sub.inputs is None else [int(x) for x in sub.inputs]
    sub_outputs = [] if sub.outputs is None else [int(x) for x in sub.outputs]
    for inp in sub_inputs:
        births[inp] = 0
    for outp in sub_outputs:
        deaths[outp] = num_ops - 1

    # pico de ativacoes simultaneas
    peak = 0
    for s in range(num_ops):
        cur = 0
        for i in var_idx:
            b = births.get(i)
            if b is None:
                continue
            d = deaths.get(i, b)
            if b <= s <= d:
                cur += size[i]
        peak = max(peak, cur)

    largest = max(size.values()) if size else 0
    return {
        "num_ops": num_ops,
        "largest_activation": largest,
        "arena_working_set": peak,
        "arena_recommended": int(peak * 1.3),  # folga p/ scratch + bookkeeping
    }


def kb(n):
    return f"{n/1024:.1f} KB"


def main():
    lo, hi = THROUGHPUT_MMAC_S_RANGE
    for v in VOCABS:
        path = os.path.join(TFLITE_DIR, f"int8_{v}w.tflite")
        if not os.path.exists(path):
            print(f"\n=== Vocab {v}: {path} nao encontrado ===")
            continue

        flash = os.path.getsize(path)
        a = estimate_arena(path)

        # palpite de latencia (NAO preciso)
        lat_hi = MACS_PER_INFERENCE / (lo * 1e6) * 1000  # ms (throughput baixo -> lento)
        lat_lo = MACS_PER_INFERENCE / (hi * 1e6) * 1000
        e_lo = ACTIVE_POWER_MW * lat_lo / 1000  # mJ = mW * s
        e_hi = ACTIVE_POWER_MW * lat_hi / 1000

        print(f"\n=== Vocab {v} ===")
        print("  [PRECISO]")
        print(f"    Flash (modelo)          : {kb(flash)}")
        print(f"    Maior ativacao unica    : {kb(a['largest_activation'])}")
        print(f"    Arena (working set)     : {kb(a['arena_working_set'])}   ({a['num_ops']} ops)")
        print(f"    Arena recomendada (+30%): {kb(a['arena_recommended'])}")
        print(f"    RAM total (modelo le da flash; arena na SRAM): ~{kb(a['arena_recommended'])}")
        print("  [ORDEM DE GRANDEZA - calibrar no device]")
        print(f"    Latencia estimada       : {lat_lo:.0f}-{lat_hi:.0f} ms/inferencia")
        print(f"    Energia estimada        : {e_lo:.1f}-{e_hi:.1f} mJ/inferencia")

    print("\nNota: a arena real on-device (arena_used_bytes()) costuma ficar um")
    print("pouco acima do working set por causa de buffers de scratch por op.")
    print("Latencia/energia sao palpites: meca UMA inferencia real e ajuste")
    print("THROUGHPUT_MMAC_S_RANGE no topo do script para fechar os numeros.")


if __name__ == "__main__":
    main()