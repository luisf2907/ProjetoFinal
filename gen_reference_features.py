"""
gen_reference_features.py

Gera um "golden reference" do frontend log-mel para validar, na semana 3,
que o codigo C do ESP32 reproduz EXATAMENTE o pre-processamento do Python.

Para cada WAV escolhido, salva em reference_features/:
  - ref_<nome>_input.npy        : 16000 amostras float32 (pos pad_or_trim)
  - ref_<nome>_input_int16.h    : mesmo sinal em PCM int16, como header C
                                  (cole no firmware pra alimentar o frontend C)
  - ref_<nome>_logmel.npy       : saida (98, 40) float32 do audio_to_logmel
  - ref_<nome>_logmel.csv       : mesma saida, legivel, para diff numerico

USO NA SEMANA 3:
  1) No ESP32, alimente o frontend C com ref_<nome>_input_int16.h
     (NAO releia o WAV — use exatamente essas amostras).
  2) Faca o C imprimir/salvar o log-mel resultante (98 x 40).
  3) Compare contra ref_<nome>_logmel.csv. Se a diferenca maxima absoluta
     for pequena (~1e-3 ou menos), o frontend esta correto.
     Se divergir, o bug esta na extracao de features, nao no modelo.
"""

import numpy as np
import tensorflow as tf
from pathlib import Path

from src.preprocessing import load_wav, pad_or_trim, audio_to_logmel

DATASET_ROOT = Path.home() / "PF2" / "data" / "speech_commands"
OUT_DIR = Path("reference_features")

# Palavras de teste (1 WAV por palavra). Variadas de proposito:
# comandos curtos/longos para exercitar bem o frontend.
WORDS = ["yes", "no", "go", "stop", "left"]


def pick_first_wav(word):
    folder = DATASET_ROOT / word
    wavs = sorted(folder.glob("*.wav"))
    return wavs[0] if wavs else None


def save_int16_c_header(waveform_f32, name, path):
    """Salva o waveform como PCM int16 num header C (o que o mic do ESP32 entrega)."""
    pcm = np.clip(np.round(waveform_f32 * 32768.0), -32768, 32767).astype(np.int16)
    with open(path, "w") as f:
        f.write(f"// Golden reference input - {name}\n")
        f.write(f"// {len(pcm)} amostras PCM int16 @ 16 kHz (pos pad_or_trim)\n")
        f.write(f"#define REF_{name.upper()}_LEN {len(pcm)}\n")
        f.write(f"const short ref_{name}_input[REF_{name.upper()}_LEN] = {{\n")
        for i in range(0, len(pcm), 16):
            row = ", ".join(str(v) for v in pcm[i:i + 16])
            f.write(f"  {row},\n")
        f.write("};\n")


def main():
    OUT_DIR.mkdir(exist_ok=True)
    print(f"Salvando golden reference em: {OUT_DIR.resolve()}\n")

    for word in WORDS:
        wav_path = pick_first_wav(word)
        if wav_path is None:
            print(f"  !! nenhum WAV encontrado para '{word}' — pulando")
            continue
        name = word  # nome do fixture

        # 1) carrega e fixa em exatamente 16000 amostras
        waveform = load_wav(str(wav_path))
        waveform = pad_or_trim(waveform).numpy().astype(np.float32)

        # 2) gera a feature de referencia (98, 40)
        log_mel = audio_to_logmel(tf.convert_to_tensor(waveform)).numpy().astype(np.float32)

        # 3) salva tudo
        np.save(OUT_DIR / f"ref_{name}_input.npy", waveform)
        save_int16_c_header(waveform, name, OUT_DIR / f"ref_{name}_input_int16.h")
        np.save(OUT_DIR / f"ref_{name}_logmel.npy", log_mel)
        np.savetxt(OUT_DIR / f"ref_{name}_logmel.csv", log_mel,
                   delimiter=",", fmt="%.6f")

        print(f"  [{name}]  arquivo: {wav_path.name}")
        print(f"           log-mel shape={log_mel.shape}  "
              f"min={log_mel.min():.3f}  max={log_mel.max():.3f}  "
              f"mean={log_mel.mean():.3f}")

    print("\nPronto. Guarde a pasta reference_features/ — ela e o gabarito "
          "imutavel do frontend para a validacao no ESP32 (semana 3).")


if __name__ == "__main__":
    main()