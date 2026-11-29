"""Entrenamiento: ÚNICO módulo que entrena. Ejecutar con `python -m deep_retention.train`.

Pasos (propuesta §3–§5). Cada uno escribe en models/ y nada más:
  1. data.cargar() → data.particionar()                       (70/15/15 estratificado)
  2. preprocessing.construir_preprocesador().fit(train)       → preprocesador.joblib
  3. model.construir_mlp(17) + class_weight + EarlyStopping(val_loss, 15,
     restore_best_weights) + ReduceLROnPlateau                → modelo.keras
  4. Platt: LogisticRegression sobre logit(p_val)             → calibrador.joblib
  5. Líneas base (regresión logística, HistGradientBoosting) con el mismo preprocesador
  6. evaluate.metricas(test) para red, red calibrada y bases  → metricas.json
"""

from __future__ import annotations

import json

import joblib
import keras
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression

from . import config as C
from . import data, evaluate, model, preprocessing
from .inference import cargar_artefactos, transformar_logit


def fijar_semillas(seed: int = C.SEED) -> None:
    """Fija las semillas de Python, NumPy y TensorFlow antes de construir la red."""
    keras.utils.set_random_seed(seed)  # fija random, numpy y tensorflow


def main() -> None:
    """Entrena con train, calibra con val y evalúa test una vez al final."""
    fijar_semillas()
    conjuntos = data.particionar(data.cargar())
    tr, va, te = (conjuntos[nombre] for nombre in ("train", "val", "test"))
    preprocesador = preprocessing.construir_preprocesador()
    x_train = preprocesador.fit_transform(data.matriz_modelo(tr)).astype(np.float32)
    x_val = preprocesador.transform(data.matriz_modelo(va)).astype(np.float32)
    y_train, y_val = tr[C.TARGET].to_numpy(), va[C.TARGET].to_numpy()

    red = model.construir_mlp(x_train.shape[1])
    h = C.MLP
    historial = red.fit(
        x_train,
        y_train,
        validation_data=(x_val, y_val),
        class_weight=model.pesos_de_clase(y_train),
        batch_size=h["batch_size"],
        epochs=h["epochs_max"],
        callbacks=[
            keras.callbacks.EarlyStopping(
                monitor="val_loss",
                patience=h["early_stopping_patience"],
                restore_best_weights=True,
            ),
            keras.callbacks.ReduceLROnPlateau(
                monitor="val_loss",
                patience=h["reduce_lr_patience"],
                factor=h["reduce_lr_factor"],
            ),
        ],
        verbose=2,
    )
    p_val = np.asarray(red(x_val, training=False)).ravel()
    calibrador = LogisticRegression(random_state=C.SEED)
    calibrador.fit(transformar_logit(p_val), y_val)

    bases = {
        "regresion_logistica": LogisticRegression(random_state=C.SEED),
        "hist_gradient_boosting": HistGradientBoostingClassifier(random_state=C.SEED),
    }
    for base in bases.values():
        base.fit(x_train, y_train)

    # Test permanece fuera de todos los ajustes, incluida la calibración y las bases.
    x_test = preprocesador.transform(data.matriz_modelo(te)).astype(np.float32)
    y_test = te[C.TARGET].to_numpy()
    p_cruda = np.asarray(red(x_test, training=False)).ravel()
    p_calibrada = calibrador.predict_proba(transformar_logit(p_cruda))[:, 1]
    resultados = {
        "entrenamiento": {
            "semilla": C.SEED,
            "filas": {nombre: len(df) for nombre, df in conjuntos.items()},
            "columnas_modelo": list(preprocesador.feature_names_in_),
            "n_entradas": x_train.shape[1],
            "epocas": len(historial.history["loss"]),
            "mejor_epoca": int(np.argmin(historial.history["val_loss"])) + 1,
            "pr_auc_definicion": "average_precision",
        },
        "red": evaluate.metricas(y_test, p_cruda),
        "red_calibrada": evaluate.metricas(y_test, p_calibrada),
        **{
            nombre: evaluate.metricas(y_test, base.predict_proba(x_test)[:, 1])
            for nombre, base in bases.items()
        },
    }
    C.MODELS_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(preprocesador, C.PREPROCESSOR_PATH)
    red.save(C.MODEL_PATH)
    joblib.dump(calibrador, C.CALIBRATOR_PATH)
    C.METRICS_PATH.write_text(
        json.dumps(resultados, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    cargar_artefactos.cache_clear()
    print(C.METRICS_PATH.read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
