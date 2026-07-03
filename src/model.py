"""Arquitetura DS-CNN (Zhang et al. 2017, 'Hello Edge')."""

import tensorflow as tf
from tensorflow.keras import layers, Model


def build_ds_cnn(num_classes: int, input_shape=(98, 40, 1), filters: int = 64) -> Model:
    """
    DS-CNN small (Zhang et al. 2017). 'filters' parametriza a largura da rede,
    permitindo variantes estreitas (escalonamento de largura). filters=64 = baseline.
    """
    inputs = layers.Input(shape=input_shape)

    # Convolução inicial
    x = layers.Conv2D(filters, kernel_size=(10, 4), strides=(2, 2),
                      padding='same', use_bias=False)(inputs)
    x = layers.BatchNormalization()(x)
    x = layers.ReLU()(x)

    # 4 blocos depthwise-separable
    for _ in range(4):
        x = layers.DepthwiseConv2D(kernel_size=(3, 3), padding='same',
                                   use_bias=False)(x)
        x = layers.BatchNormalization()(x)
        x = layers.ReLU()(x)
        x = layers.Conv2D(filters, kernel_size=(1, 1), use_bias=False)(x)
        x = layers.BatchNormalization()(x)
        x = layers.ReLU()(x)

    # Cabeça com dropout reforçado
    x = layers.Dropout(0.2)(x)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dropout(0.5)(x)
    outputs = layers.Dense(num_classes, activation='softmax')(x)

    return Model(inputs, outputs, name=f"ds_cnn_{num_classes}c_{filters}f")