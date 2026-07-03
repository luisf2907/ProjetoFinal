"""Script de treino do baseline FP32 — DS-CNN sobre Speech Commands v2."""

import os
import tensorflow as tf

# ---- Reprodutibilidade (fixa tf, numpy e random de uma vez) ----
SEED = 42
tf.keras.utils.set_random_seed(SEED)
# ----------------------------------------------------------------

from src.data import get_datasets
from src.model import build_ds_cnn

# ---- Configuração ----
VOCAB_SIZE = 35          # mude para 5, 10, 20 ou 35
EPOCHS = 100
BATCH_SIZE = 128
LEARNING_RATE = 5e-4     # reduzida de 1e-3 para estabilizar vocabulários grandes
UNKNOWN_CAP_RATIO = 1.0
OUTPUT_DIR = "models"
# ----------------------

os.makedirs(OUTPUT_DIR, exist_ok=True)

print(f"\n=== Treino baseline FP32: {VOCAB_SIZE} palavras (seed={SEED}) ===\n")

# 1. Pipeline de dados (augmentation só no treino, _unknown_ subamostrado)
train_ds, val_ds, test_ds, label_map = get_datasets(
    vocab_size=VOCAB_SIZE,
    batch_size=BATCH_SIZE,
    unknown_cap_ratio=UNKNOWN_CAP_RATIO,
)
num_classes = len(label_map)
print(f"\nNúmero total de classes (palavras + especiais): {num_classes}")
print(f"Label map: {label_map}\n")

# 2. Modelo
model = build_ds_cnn(num_classes=num_classes)
model.summary()

model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=LEARNING_RATE),
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"],
)

# 3. Callbacks — todos monitorando val_accuracy com mode='max'
output_path = f"{OUTPUT_DIR}/baseline_fp32_{VOCAB_SIZE}w.keras"
callbacks = [
    tf.keras.callbacks.ReduceLROnPlateau(
        monitor="val_accuracy", patience=3, factor=0.5, min_lr=1e-5,
        mode="max", verbose=1,
    ),
    tf.keras.callbacks.EarlyStopping(
        monitor="val_accuracy", patience=16, mode="max",
        restore_best_weights=True, verbose=1,
    ),
    tf.keras.callbacks.ModelCheckpoint(
        output_path, monitor="val_accuracy", mode="max",
        save_best_only=True, verbose=1,
    ),
]

# 4. Treino
print(f"\n=== Iniciando treino ({EPOCHS} epochs máx) ===\n")
history = model.fit(
    train_ds,
    validation_data=val_ds,
    epochs=EPOCHS,
    callbacks=callbacks,
)

# 5. Avaliação final no test set
print("\n=== Avaliação no test set ===")
test_loss, test_acc = model.evaluate(test_ds, verbose=2)

# 6. Diagnóstico (registro interno — gap treino/val)
final_train_acc = history.history["accuracy"][-1]
final_val_acc = history.history["val_accuracy"][-1]
best_val_acc = max(history.history["val_accuracy"])
best_epoch = history.history["val_accuracy"].index(best_val_acc) + 1

print("\n=== Resumo ===")
print(f"Test accuracy:        {test_acc:.4f} ({test_acc*100:.2f}%)")
print(f"Test loss:            {test_loss:.4f}")
print(f"Best val accuracy:    {best_val_acc:.4f} (epoch {best_epoch})")
print(f"Train acc (última):   {final_train_acc:.4f}")
print(f"Val acc (última):     {final_val_acc:.4f}")
print(f"Gap treino-val final: {(final_train_acc - final_val_acc)*100:.1f} pp")
print(f"Total params:         {model.count_params()}")
print(f"\nModelo salvo em: {output_path}")