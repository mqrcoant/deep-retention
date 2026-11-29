"""Definición del perceptrón multicapa (propuesta §4)."""

from __future__ import annotations

import numpy as np

from . import config as C


def pesos_de_clase(y) -> dict[int, float]:
    """class_weight = N / (2·N_k). Con 20,4 % de fuga ≈ {0: 0,63, 1: 2,45}."""
    y = np.asarray(y)
    n = len(y)
    return {k: n / (2 * (y == k).sum()) for k in (0, 1)}


def construir_mlp(n_entradas: int):
    """MLP 128 → 64 → 1 con BatchNorm, Dropout y salida sigmoide."""
    import keras  # import diferido: finance/app no necesitan TensorFlow
    from keras import layers

    h = C.MLP
    m = keras.Sequential(name="deep_retention_mlp")
    m.add(keras.Input(shape=(n_entradas,)))
    for i, (unidades, drop) in enumerate(zip(h["capas"], h["dropout"], strict=True)):
        m.add(layers.Dense(unidades, activation="relu"))
        if i == 0 and h["batch_norm_primera"]:
            m.add(layers.BatchNormalization())
        m.add(layers.Dropout(drop))
    m.add(layers.Dense(1, activation="sigmoid"))
    m.compile(
        optimizer=keras.optimizers.Adam(h["learning_rate"]),
        loss="binary_crossentropy",
        metrics=[
            keras.metrics.AUC(name="roc_auc"),
            keras.metrics.AUC(curve="PR", name="pr_auc"),
        ],
    )
    return m
