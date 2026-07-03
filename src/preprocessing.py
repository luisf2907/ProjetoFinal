"""Pré-processamento de áudio: WAV -> log-mel spectrogram.

Os parâmetros abaixo devem ser idênticos aos usados no firmware do ESP32.
"""

import tensorflow as tf

# Parâmetros do experimento — NÃO MUDAR
SAMPLE_RATE = 16000
WINDOW_SIZE_MS = 1000
FRAME_LENGTH_MS = 30
FRAME_STEP_MS = 10
NUM_MEL_BINS = 40
LOWER_HZ = 20.0
UPPER_HZ = 4000.0

# Derivados (não tocar)
WINDOW_SAMPLES = int(SAMPLE_RATE * WINDOW_SIZE_MS / 1000)   # 16000
FRAME_LENGTH = int(SAMPLE_RATE * FRAME_LENGTH_MS / 1000)    # 480
FRAME_STEP = int(SAMPLE_RATE * FRAME_STEP_MS / 1000)        # 160
FFT_LENGTH = 512                                            # próxima potência de 2 >= 480
EXPECTED_FRAMES = 1 + (WINDOW_SAMPLES - FRAME_LENGTH) // FRAME_STEP  # 98


def load_wav(path):
    """Lê um arquivo WAV e retorna waveform float32 normalizado em [-1, 1]."""
    audio_binary = tf.io.read_file(path)
    waveform, sr = tf.audio.decode_wav(audio_binary, desired_channels=1)
    waveform = tf.squeeze(waveform, axis=-1)
    return waveform


def pad_or_trim(waveform):
    """Garante exatamente WINDOW_SAMPLES amostras (1 segundo a 16kHz)."""
    length = tf.shape(waveform)[0]
    waveform = waveform[:WINDOW_SAMPLES]
    pad_amount = tf.maximum(0, WINDOW_SAMPLES - length)
    waveform = tf.pad(waveform, [[0, pad_amount]])
    return waveform


def audio_to_logmel(waveform):
    """
    Converte waveform (16000,) → log-mel spectrogram (98, 40).
    Essa é a feature de entrada do modelo.
    """
    waveform = pad_or_trim(waveform)

    # STFT → magnitude spectrogram
    stft = tf.signal.stft(
        waveform,
        frame_length=FRAME_LENGTH,
        frame_step=FRAME_STEP,
        fft_length=FFT_LENGTH,
        window_fn=tf.signal.hann_window,
    )
    spectrogram = tf.abs(stft)

    # Mel filterbank
    num_spec_bins = spectrogram.shape[-1]
    mel_matrix = tf.signal.linear_to_mel_weight_matrix(
        num_mel_bins=NUM_MEL_BINS,
        num_spectrogram_bins=num_spec_bins,
        sample_rate=SAMPLE_RATE,
        lower_edge_hertz=LOWER_HZ,
        upper_edge_hertz=UPPER_HZ,
    )
    mel = tf.matmul(spectrogram, mel_matrix)

    # Log (com epsilon pra evitar log(0))
    log_mel = tf.math.log(mel + 1e-6)

    return log_mel  # shape: (98, 40)