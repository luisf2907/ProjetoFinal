"""Definição dos vocabulários por nível do experimento."""

# 5 palavras: as direcionais clássicas + 'go'
VOCAB_5 = ["yes", "no", "up", "down", "go"]

# 10 palavras: adiciona mais direcionais e controles
VOCAB_10 = VOCAB_5 + ["left", "right", "on", "off", "stop"]

# 20 palavras: adiciona os dígitos 0-9
VOCAB_20 = VOCAB_10 + ["zero", "one", "two", "three", "four",
                       "five", "six", "seven", "eight", "nine"]

# 35 palavras: todas as classes do Speech Commands v2
VOCAB_35 = VOCAB_20 + ["bed", "bird", "cat", "dog", "happy", "house",
                       "marvin", "sheila", "tree", "wow",
                       "backward", "forward", "follow", "learn", "visual"]

# Classes especiais que sempre entram em qualquer vocabulário
SPECIAL_CLASSES = ["_silence_", "_unknown_"]


def get_vocab(size: int) -> list[str]:
    """Retorna o vocabulário do tamanho pedido (5, 10, 20 ou 35)."""
    mapping = {5: VOCAB_5, 10: VOCAB_10, 20: VOCAB_20, 35: VOCAB_35}
    if size not in mapping:
        raise ValueError(f"Tamanho inválido: {size}. Use 5, 10, 20 ou 35.")
    return mapping[size] + SPECIAL_CLASSES