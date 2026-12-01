"""Inferencia calibrada sin entrenamiento; la app usa este módulo y finance."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from functools import lru_cache
from numbers import Real
from typing import Any

import joblib
import numpy as np
import pandas as pd
from numpy.typing import ArrayLike, NDArray
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression

from . import config as C
from .data import cargar, matriz_modelo, particionar


def cargar_clientes() -> pd.DataFrame:
    """Carga la cartera validada y marca es_test usando el split original, sin ajustar nada."""
    df = cargar()
    df["es_test"] = df.index.isin(particionar(df)["test"].index)
    return df


@dataclass(frozen=True)
class Artefactos:
    """Red, transformación y calibrador ajustados durante el entrenamiento."""

    modelo: Any
    preprocesador: ColumnTransformer
    calibrador: LogisticRegression


@lru_cache(maxsize=1)
def cargar_artefactos() -> Artefactos:
    """Carga una vez los tres archivos; cache_clear() permite recargarlos al reentrenar."""
    for ruta in (C.MODEL_PATH, C.PREPROCESSOR_PATH, C.CALIBRATOR_PATH):
        if not ruta.is_file():
            raise FileNotFoundError(
                f"Falta el artefacto {ruta.name}. Ejecuta python -m deep_retention.train."
            )
    import keras  # diferido: importar inference o validar un cliente no carga TensorFlow

    return Artefactos(
        modelo=keras.models.load_model(C.MODEL_PATH, compile=False),
        preprocesador=joblib.load(C.PREPROCESSOR_PATH),
        calibrador=joblib.load(C.CALIBRATOR_PATH),
    )


def transformar_logit(p: ArrayLike) -> NDArray[np.float64]:
    """Convierte probabilidades en una columna de logits finitos para Platt.

    El recorte numérico es idéntico durante calibración e inferencia, incluso en 0 y 1.
    """
    epsilon = np.finfo(np.float64).eps
    p = np.clip(np.asarray(p, dtype=np.float64), epsilon, 1 - epsilon)
    return (np.log(p) - np.log1p(-p)).reshape(-1, 1)


def _errores_entrada(df: pd.DataFrame) -> list[str]:
    requeridas = [col for col in C.FEATURE_COLS if col != "saldo_cero"]
    faltan = [col for col in requeridas if col not in df.columns]
    if faltan:
        return [f"Falta el campo {col}." for col in faltan]
    errores = []
    numericas = C.NUM_COLS + ["NumOfProducts", "HasCrCard", "IsActiveMember"]
    for col in numericas:
        valores = df[col]
        if not valores.map(lambda valor: isinstance(valor, Real)).all():
            errores.append(f"{col} debe ser numérico y finito.")
            continue
        valores = valores.astype(float)
        if not np.isfinite(valores).all():
            errores.append(f"{col} debe ser numérico y finito.")
            continue
        if (valores < 0).any() or (col in C.CLIENTE_POSITIVOS and (valores == 0).any()):
            limite = "positivo" if col in C.CLIENTE_POSITIVOS else "mayor o igual que cero"
            errores.append(f"{col} debe ser {limite}.")
        if col in C.CLIENTE_ENTEROS and (valores % 1 != 0).any():
            errores.append(f"{col} debe ser entero.")
    for col, categorias in C.CLIENTE_CATEGORIAS.items():
        if not df[col].isin(categorias).all():
            errores.append(f"{col} debe ser uno de: {', '.join(map(str, categorias))}.")
    return errores


def validar_cliente(cliente: Mapping[str, object]) -> list[str]:
    """Devuelve errores legibles; no exige ID ni campos ajenos al modelo."""
    return _errores_entrada(pd.DataFrame([dict(cliente)]))


def predecir(df: pd.DataFrame) -> pd.Series:
    """Devuelve p_fuga calibrada, conservando el orden y el índice de los clientes.

    Deriva saldo_cero del saldo actual e ignora columnas de contexto, incluida Complain.
    Rechaza entradas incompletas o fuera de dominio antes de cargar los artefactos.
    """
    if not df.columns.is_unique:
        raise ValueError("Las columnas de clientes no pueden estar duplicadas.")
    errores = _errores_entrada(df)
    if errores:
        raise ValueError(" ".join(errores))
    if df.empty:
        return pd.Series(index=df.index, dtype=float, name="p_fuga")
    clientes = df.assign(saldo_cero=(df["Balance"] == 0).astype(int))
    artefactos = cargar_artefactos()
    x = artefactos.preprocesador.transform(matriz_modelo(clientes)).astype(np.float32)
    p = predecir_matriz(x)
    return pd.Series(p, index=df.index, name="p_fuga")


def predecir_matriz(x_transformada: ArrayLike) -> NDArray[np.float64]:
    """Predice la misma probabilidad calibrada desde las entradas ya transformadas.

    Entrada de SHAP: admite perturbaciones numéricas del fondo, sin ajustar ni derivar
    variables de nuevo. Requiere la anchura y el orden del preprocesador guardado.
    """
    x = np.asarray(x_transformada, dtype=np.float32)
    if x.ndim != 2 or x.shape[1] != C.N_ENTRADAS or not np.isfinite(x).all():
        raise ValueError(f"Se requiere una matriz finita con {C.N_ENTRADAS} columnas.")
    if not len(x):
        return np.empty(0, dtype=float)
    artefactos = cargar_artefactos()
    p_cruda = np.asarray(artefactos.modelo(x, training=False)).ravel()
    return artefactos.calibrador.predict_proba(transformar_logit(p_cruda))[:, 1]
