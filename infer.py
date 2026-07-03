"""Inferência do modelo KWS — testa com voz própria.

Modos:
  python infer.py --wav audio.wav            # classifica um arquivo WAV
  python infer.py --folder pasta/            # classifica todos os WAV de uma pasta
  python infer.py --mic                      # grava do microfone (pode não funcionar no WSL2)

Sempre informe --vocab e --model coerentes com o modelo treinado.
"""

import argparse
import glob
import os
import numpy as np
import tensorflow as tf
import librosa

from src.preprocessing import audio_to_logmel, SAMPLE_RATE
from src.vocab import get_vocab
from src.data import build_label_map


def load_label_names(vocab_size):
    """Reconstrói o mapa index -> nome da classe, igual ao do treino."""
    label_map = build_label_map(get_vocab(vocab_size))
    return {idx: name for name, idx in label_map.items()}


def waveform_to_input(waveform):
    """waveform (np ou tensor) -> tensor (1, 98, 40, 1) pronto pro modelo."""
    waveform = tf.convert_to_tensor(waveform, dtype=tf.float32)
    log_mel = audio_to_logmel(waveform)          # (98, 40)
    log_mel = tf.expand_dims(log_mel, axis=-1)   # (98, 40, 1)
    log_mel = tf.expand_dims(log_mel, axis=0)    # (1, 98, 40, 1)
    return log_mel


def preprocess_wav(path):
    """Carrega WAV (resample p/ 16kHz mono automático) e converte em input."""
    waveform, _ = librosa.load(path, sr=SAMPLE_RATE, mono=True)
    return waveform_to_input(waveform)


def predict(model, model_input, idx_to_name, topk=3):
    probs = model(model_input, training=False).numpy()[0]
    top = np.argsort(probs)[::-1][:topk]
    return [(idx_to_name[int(i)], float(probs[i])) for i in top]


def show(results, label=""):
    print(f"\n  >>> {label}")
    for rank, (name, p) in enumerate(results, 1):
        bar = "#" * int(p * 30)
        marker = "  <-- predição" if rank == 1 else ""
        print(f"    {rank}. {name:12s} {p*100:5.1f}%  {bar}{marker}")


def run_mic_loop(model, idx_to_name):
    try:
        import sounddevice as sd
    except ImportError:
        print("\nMódulo 'sounddevice' não instalado. Para usar o microfone:")
        print("  sudo apt install libportaudio2")
        print("  pip install sounddevice")
        print("\n(No WSL2 o microfone pode não funcionar — use --wav ou --folder.)")
        return

    print("\n=== Modo microfone ===")
    print("ENTER para gravar 1 segundo (fale IMEDIATAMENTE). Ctrl+C para sair.\n")
    try:
        while True:
            input("ENTER para gravar...")
            print("  >>> GRAVANDO 1s — fale agora!")
            audio = sd.rec(int(SAMPLE_RATE), samplerate=SAMPLE_RATE,
                           channels=1, dtype="float32")
            sd.wait()
            model_input = waveform_to_input(audio.flatten())
            show(predict(model, model_input, idx_to_name), label="resultado")
    except KeyboardInterrupt:
        print("\nEncerrado.")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="models/baseline_fp32_10w.keras")
    ap.add_argument("--vocab", type=int, default=10,
                    help="tamanho do vocabulário do modelo (5/10/20/35)")
    ap.add_argument("--wav", help="caminho de um arquivo WAV")
    ap.add_argument("--folder", help="pasta com arquivos WAV")
    ap.add_argument("--mic", action="store_true", help="grava do microfone")
    args = ap.parse_args()

    print(f"Carregando modelo: {args.model}")
    model = tf.keras.models.load_model(args.model)
    idx_to_name = load_label_names(args.vocab)
    print(f"Classes ({args.vocab}+especiais): {list(idx_to_name.values())}")

    if args.wav:
        show(predict(model, preprocess_wav(args.wav), idx_to_name),
             label=os.path.basename(args.wav))
    elif args.folder:
        wavs = sorted(glob.glob(os.path.join(args.folder, "*.wav")))
        if not wavs:
            print(f"Nenhum .wav encontrado em {args.folder}")
        for path in wavs:
            show(predict(model, preprocess_wav(path), idx_to_name),
                 label=os.path.basename(path))
    elif args.mic:
        run_mic_loop(model, idx_to_name)
    else:
        print("Informe um modo: --wav arquivo.wav | --folder pasta/ | --mic")


if __name__ == "__main__":
    main()