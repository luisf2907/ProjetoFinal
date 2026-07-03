"""Inferência ao vivo do modelo KWS — escuta contínua via microfone.

Escuta o microfone continuamente, roda o modelo sobre uma janela
deslizante de 1s, e imprime a palavra detectada quando a confiança
ultrapassa o limiar.

Uso:
  python live_infer.py --model models/baseline_fp32_10w.keras --vocab 10
  python live_infer.py --vocab 10 --threshold 0.7

Ctrl+C para sair.
"""

import argparse
import time
import collections
import numpy as np
import tensorflow as tf

from src.preprocessing import audio_to_logmel, SAMPLE_RATE, WINDOW_SAMPLES
from src.vocab import get_vocab
from src.data import build_label_map


def load_label_names(vocab_size):
    label_map = build_label_map(get_vocab(vocab_size))
    return {idx: name for name, idx in label_map.items()}


def waveform_to_input(waveform):
    waveform = tf.convert_to_tensor(waveform, dtype=tf.float32)
    log_mel = audio_to_logmel(waveform)
    log_mel = tf.expand_dims(log_mel, axis=-1)
    log_mel = tf.expand_dims(log_mel, axis=0)
    return log_mel


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="models/baseline_fp32_35w.keras")
    ap.add_argument("--vocab", type=int, default=35)
    ap.add_argument("--threshold", type=float, default=0.6,
                    help="confiança mínima para reportar uma palavra")
    ap.add_argument("--hop_ms", type=int, default=200,
                    help="intervalo entre inferências (ms)")
    args = ap.parse_args()

    try:
        import sounddevice as sd
    except ImportError:
        print("Instale: sudo apt install libportaudio2 && pip install sounddevice")
        return

    print(f"Carregando modelo: {args.model}")
    model = tf.keras.models.load_model(args.model)
    idx_to_name = load_label_names(args.vocab)
    print(f"Classes: {list(idx_to_name.values())}")
    print(f"\nLimiar de confiança: {args.threshold}")
    print("Escutando... fale uma palavra (em inglês). Ctrl+C para sair.\n")

    # Buffer circular de 1 segundo de áudio
    ring = collections.deque(maxlen=WINDOW_SAMPLES)
    ring.extend(np.zeros(WINDOW_SAMPLES, dtype=np.float32))

    last_reported = None
    last_report_time = 0.0

    def audio_callback(indata, frames, time_info, status):
        ring.extend(indata[:, 0])

    # Abre o stream do microfone
    with sd.InputStream(samplerate=SAMPLE_RATE, channels=1,
                        dtype="float32", callback=audio_callback,
                        blocksize=int(SAMPLE_RATE * args.hop_ms / 1000)):
        try:
            while True:
                time.sleep(args.hop_ms / 1000)

                window = np.array(ring, dtype=np.float32)
                if len(window) < WINDOW_SAMPLES:
                    continue

                # Pula se for quase silêncio (energia baixa) — evita rodar à toa
                if np.sqrt(np.mean(window ** 2)) < 0.01:
                    continue

                probs = model(waveform_to_input(window), training=False).numpy()[0]
                idx = int(np.argmax(probs))
                conf = float(probs[idx])
                name = idx_to_name[idx]

                # Ignora silêncio/unknown e baixa confiança
                if name in ("_silence_", "_unknown_") or conf < args.threshold:
                    continue

                # Evita reportar a mesma palavra repetidamente em sequência
                now = time.time()
                if name == last_reported and (now - last_report_time) < 1.0:
                    continue

                bar = "#" * int(conf * 30)
                print(f"  {name:12s} {conf*100:5.1f}%  {bar}")
                last_reported = name
                last_report_time = now

        except KeyboardInterrupt:
            print("\nEncerrado.")


if __name__ == "__main__":
    main()