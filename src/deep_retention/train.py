"""Entrenamiento: ÚNICO módulo que entrena. Ejecutar con `python -m deep_retention.train`.

Pasos (propuesta §3–§5): artefactos en models/ y predicciones de test en reports/:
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
from . import data, evaluate, inference, model, preprocessing
from .inference import cargar_artefactos, transformar_logit


def fijar_semillas(seed: int = C.SEED) -> None:
    """Fija las semillas de Python, NumPy y TensorFlow antes de construir la red."""
    keras.utils.set_random_seed(seed)  # fija random, numpy y tensorflow


def construir_logistica() -> LogisticRegression:
    """Base original compartida: random_state fijo y demás defaults de sklearn 1.7.2.

    class_weight=None, max_iter=100, solver=lbfgs y C=1.0, idénticos al Hito 1.
    Se reutiliza al entrenar y al reconstruir, sin duplicar configuración en bootstrap.
    """
    return LogisticRegression(random_state=C.SEED)


def validar_fidelidad(y, p: np.ndarray) -> dict[str, float]:
    """Exige que las cuatro métricas coincidan antes de publicar las predicciones."""
    originales = json.loads(C.METRICS_PATH.read_text(encoding="utf-8"))["regresion_logistica"]
    calculadas = evaluate.metricas(y, p)
    diferencias = {nombre: valor - originales[nombre] for nombre, valor in calculadas.items()}
    if any(abs(delta) > C.FIDELIDAD_TOLERANCIA for delta in diferencias.values()):
        raise ValueError(
            f"Fidelidad de logística rechazada; no se guardaron predicciones: {diferencias}"
        )
    return diferencias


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
        "regresion_logistica": construir_logistica(),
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
    import pandas as pd

    C.REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({
        C.ID_COL: te[C.ID_COL].to_numpy(),
        "p_logistica": bases["regresion_logistica"].predict_proba(x_test)[:, 1],
        "p_hist_gradient_boosting": bases["hist_gradient_boosting"].predict_proba(x_test)[:, 1],
        "p_red_calibrada": inference.predecir(te).to_numpy(),
    }).to_parquet(C.PREDICCIONES_TEST_PATH, index=False)
    print(C.METRICS_PATH.read_text(encoding="utf-8"))


def reconstruir_logistica() -> None:
    """Reconstruye solo la base del protocolo original, sin tocar los artefactos guardados."""
    import pandas as pd

    conjuntos = data.particionar(data.cargar())
    pre = joblib.load(C.PREPROCESSOR_PATH)
    tr, te = conjuntos["train"], conjuntos["test"]
    base = construir_logistica()
    base.fit(pre.transform(data.matriz_modelo(tr)).astype(np.float32), tr[C.TARGET].to_numpy())
    p = base.predict_proba(pre.transform(data.matriz_modelo(te)).astype(np.float32))[:, 1]
    diferencias = validar_fidelidad(te[C.TARGET], p)
    C.REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({C.ID_COL: te[C.ID_COL].to_numpy(), "p_logistica": p,
                  "p_red_calibrada": inference.predecir(te).to_numpy()}).to_parquet(
        C.PREDICCIONES_TEST_PATH,
        index=False,
    )
    print(json.dumps({"fidelidad_aceptada": True, "diferencias": diferencias,
                      "tolerancia": C.FIDELIDAD_TOLERANCIA}, indent=2))


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--solo-logistica", action="store_true")
    if parser.parse_args().solo_logistica:
        reconstruir_logistica()
    else:
        main()
