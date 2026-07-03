"""Pipeline tf.data para o Speech Commands v2 (Opção 2).

Estratégia:
- Log-mels computados UMA vez e cacheados em disco (sem re-extração por epoch).
- Augmentation via SpecAugment aplicada sobre o log-mel cacheado (varia por epoch,
  é barata, não exige reprocessar áudio).
- Silêncio sem generator Python (evita vazamento de memória).
"""

import os
import random
import tensorflow as tf
from pathlib import Path

from src.preprocessing import (
    audio_to_logmel, load_wav, pad_or_trim,
    SAMPLE_RATE, WINDOW_SAMPLES, NUM_MEL_BINS, EXPECTED_FRAMES,
)

DATASET_ROOT = Path.home() / "PF2" / "data" / "speech_commands"
BACKGROUND_DIR = DATASET_ROOT / "_background_noise_"
CACHE_DIR = Path.home() / "PF2" / "cache"
AUTOTUNE = tf.data.AUTOTUNE

# SpecAugment (aplicado no log-mel, só no treino)
FREQ_MASK_MAX = 8          # nº máx de mel bins mascarados de uma vez (de 40)
TIME_MASK_MAX = 12         # nº máx de frames mascarados de uma vez (de 98)
N_FREQ_MASKS = 2           # quantas máscaras de frequência
N_TIME_MASKS = 2           # quantas máscaras de tempo
P_SPECAUG = 0.8            # probabilidade de aplicar SpecAugment

RANDOM_SEED = 42


def read_split_list(filename: str) -> set:
    path = DATASET_ROOT / filename
    with open(path) as f:
        return set(line.strip() for line in f if line.strip())


def list_all_wavs() -> list:
    wavs = []
    for word_dir in DATASET_ROOT.iterdir():
        if not word_dir.is_dir() or word_dir.name.startswith("_"):
            continue
        for wav in word_dir.glob("*.wav"):
            relative = f"{word_dir.name}/{wav.name}"
            wavs.append((str(wav), relative, word_dir.name))
    return wavs


def build_label_map(vocab: list) -> dict:
    real_words = [w for w in vocab if not w.startswith("_")]
    label_map = {word: i for i, word in enumerate(real_words)}
    label_map["_unknown_"] = len(real_words)
    label_map["_silence_"] = len(real_words) + 1
    return label_map


def split_examples(vocab: list, unknown_cap_ratio: float = 1.0):
    val_set = read_split_list("validation_list.txt")
    test_set = read_split_list("testing_list.txt")
    label_map = build_label_map(vocab)
    real_words = set(w for w in vocab if not w.startswith("_"))
    unknown_label = label_map["_unknown_"]

    train, val, test = [], [], []
    unknown_pool = {"train": [], "val": [], "test": []}

    for path, relative, word in list_all_wavs():
        if word in real_words:
            label = label_map[word]
            if relative in test_set:
                test.append((path, label))
            elif relative in val_set:
                val.append((path, label))
            else:
                train.append((path, label))
        else:
            if relative in test_set:
                unknown_pool["test"].append((path, unknown_label))
            elif relative in val_set:
                unknown_pool["val"].append((path, unknown_label))
            else:
                unknown_pool["train"].append((path, unknown_label))

    num_real_words = max(len(real_words), 1)
    random.seed(RANDOM_SEED)
    for split_name, target_list in [("train", train), ("val", val), ("test", test)]:
        avg_per_class = len(target_list) // num_real_words
        cap = max(int(avg_per_class * unknown_cap_ratio), 1)
        pool = unknown_pool[split_name]
        random.shuffle(pool)
        capped = pool[:cap]
        target_list.extend(capped)
        print(f"  [{split_name}] _unknown_: {len(pool)} disponíveis "
              f"-> {len(capped)} usados (cap={cap})")

    return train, val, test, label_map


def load_background_noise() -> tf.Tensor:
    chunks = []
    for wav in BACKGROUND_DIR.glob("*.wav"):
        chunks.append(load_wav(str(wav)))
    return tf.concat(chunks, axis=0)


# ---------- Extração de log-mel (computada UMA vez, depois cacheada) ----------

def _wav_to_logmel(path, label):
    """Lê WAV e gera log-mel (98, 40, 1). SEM augmentation — será cacheado."""
    waveform = load_wav(path)
    waveform = pad_or_trim(waveform)
    log_mel = audio_to_logmel(waveform)
    log_mel = tf.expand_dims(log_mel, axis=-1)
    return log_mel, label


def _silence_logmels(num_samples: int, label: int, background: tf.Tensor):
    """Gera log-mels de silêncio SEM generator (vetorizado)."""
    bg_length = tf.shape(background)[0]
    max_offset = bg_length - WINDOW_SAMPLES
    offsets = tf.random.uniform([num_samples], 0, max_offset, dtype=tf.int32)
    scales = tf.random.uniform([num_samples], 0.0, 0.1)
    labels = tf.fill([num_samples], label)

    ds = tf.data.Dataset.from_tensor_slices((offsets, scales, labels))

    def _extract(offset, scale, lbl):
        chunk = tf.slice(background, [offset], [WINDOW_SAMPLES]) * scale
        log_mel = audio_to_logmel(chunk)
        log_mel = tf.expand_dims(log_mel, axis=-1)
        return log_mel, lbl

    return ds.map(_extract, num_parallel_calls=AUTOTUNE)


# ---------- SpecAugment (aplicado no log-mel cacheado, só no treino) ----------

def _spec_augment(log_mel, label):
    """Mascara faixas de tempo e frequência no log-mel. Varia a cada epoch."""
    def apply(x):
        # x: (98, 40, 1)
        n_frames = tf.shape(x)[0]
        n_mels = tf.shape(x)[1]

        # Máscaras de frequência
        for _ in range(N_FREQ_MASKS):
            f = tf.random.uniform([], 0, FREQ_MASK_MAX + 1, dtype=tf.int32)
            f0 = tf.random.uniform([], 0, tf.maximum(n_mels - f, 1), dtype=tf.int32)
            mask = tf.concat([
                tf.ones([n_frames, f0, 1]),
                tf.zeros([n_frames, f, 1]),
                tf.ones([n_frames, n_mels - f0 - f, 1]),
            ], axis=1)
            x = x * mask

        # Máscaras de tempo
        for _ in range(N_TIME_MASKS):
            t = tf.random.uniform([], 0, TIME_MASK_MAX + 1, dtype=tf.int32)
            t0 = tf.random.uniform([], 0, tf.maximum(n_frames - t, 1), dtype=tf.int32)
            mask = tf.concat([
                tf.ones([t0, n_mels, 1]),
                tf.zeros([t, n_mels, 1]),
                tf.ones([n_frames - t0 - t, n_mels, 1]),
            ], axis=0)
            x = x * mask

        return x

    log_mel = tf.cond(
        tf.random.uniform([]) < P_SPECAUG,
        lambda: apply(log_mel),
        lambda: log_mel,
    )
    return log_mel, label


# ---------- Construção dos datasets ----------

def build_dataset(examples, label_map, split_name, background,
                  batch_size=128, shuffle=True, augment=False):
    """Pipeline: paths embaralhados -> log-mel (cache) -> [SpecAug] -> shuffle -> batch."""
    examples = list(examples)

    # 1) Embaralha os EXEMPLOS em Python antes de montar o dataset.
    #    Garante mistura total de classes, independente do buffer do tf.data.
    if shuffle:
        rng = random.Random(RANDOM_SEED)
        rng.shuffle(examples)

    paths, labels = zip(*examples)
    ds_real = tf.data.Dataset.from_tensor_slices((list(paths), list(labels)))
    ds_real = ds_real.map(_wav_to_logmel, num_parallel_calls=AUTOTUNE)

    silence_label = label_map["_silence_"]
    num_silence = max(len(examples) // 10, 100)
    ds_silence = _silence_logmels(num_silence, silence_label, background)

    ds = ds_real.concatenate(ds_silence)

    os.makedirs(CACHE_DIR, exist_ok=True)
    cache_path = str(CACHE_DIR / f"{split_name}_{len(label_map)}c.cache")
    ds = ds.cache(cache_path)

    if augment:
        ds = ds.map(_spec_augment, num_parallel_calls=AUTOTUNE)

    # 2) Shuffle do tf.data com buffer grande, DEPOIS do cache.
    #    Como os exemplos já vêm pré-embaralhados, mesmo um buffer
    #    moderado agora mistura classes de verdade.
    if shuffle:
        ds = ds.shuffle(buffer_size=min(len(examples), 8000),
                        reshuffle_each_iteration=True)

    ds = ds.batch(batch_size).prefetch(AUTOTUNE)
    print(f"[{split_name}] {len(examples)} reais + {num_silence} silêncios "
          f"(augment={augment})")
    return ds


def get_datasets(vocab_size: int, batch_size: int = 128,
                 unknown_cap_ratio: float = 1.0):
    from src.vocab import get_vocab
    vocab = get_vocab(vocab_size)
    print(f"Vocabulário ({vocab_size}+especiais): {vocab}")

    print("Subamostrando _unknown_:")
    train_ex, val_ex, test_ex, label_map = split_examples(
        vocab, unknown_cap_ratio=unknown_cap_ratio,
    )
    print(f"Splits finais: train={len(train_ex)}, "
          f"val={len(val_ex)}, test={len(test_ex)}")

    background = load_background_noise()
    print(f"Ruído de fundo carregado: {background.shape[0] / SAMPLE_RATE:.1f}s")

    train_ds = build_dataset(train_ex, label_map, "train", background,
                             batch_size, shuffle=True, augment=True)
    val_ds = build_dataset(val_ex, label_map, "val", background,
                           batch_size, shuffle=False, augment=False)
    test_ds = build_dataset(test_ex, label_map, "test", background,
                            batch_size, shuffle=False, augment=False)

    return train_ds, val_ds, test_ds, label_map